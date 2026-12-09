//! Phase 5A: Interprocedural read-only `js-str=bytes` specialization for `&[u8]` parameters.
//!
//! Under `OptimizerMode::On` + `js-str=bytes`, any immutable `&[u8]` parameter whose callee
//! body only reads length, indexes bytes, subslices, iterates, compares bytes, checks ASCII,
//! copies bytes out, converts back via `from_utf8_unchecked`, or forwards to other read-only
//! ByteStr callees can stay a JS byte string across calls — eliminating `$rt_bstr_bytes(s)`
//! `Uint8Array` allocations at parser/lexer boundaries (e.g. `marked`'s 25 block/inline helpers).
//!
//! # Two-Stage Soundness Architecture
//! 1. **Greatest-fixpoint callee safety** (`safe_full`, `safe_sub`): runs the exact
//!    `byte_view_analysis::analyze_with` engine (over scratch `opt::slice_iter`-canonicalized
//!    bodies, treating slice phis conservatively as `VarSlice`) to find the maximal closed set of
//!    `(callee, param_idx)` pairs whose parameters survive without escaping or mutating.
//! 2. **Least-fixpoint caller provenance**: runs `byte_view_analysis::analyze_with` across all
//!    lowered callers to propagate `&str`-backed `ByteView`s and lattice-join required modes
//!    (`Full ⊔ Full = Full`, `Full ⊔ Sub = Sub`).
//! 3. **In-place vs 1-clone (`$n*`) selection**:
//!    - Private non-addr-taken callees where 100% of direct call sites pass ByteViews specialize
//!      **in-place** (zero clones, zero code bloat).
//!    - Mixed-caller or exported/addr-taken callees receive at most **one** private clone with a
//!      fresh synthetic `ItemId` (`plan.synthetic_items`), and ONLY the exact ByteStr call sites
//!      are retargeted via `AbiPlan::add_site_retarget` (applied before `rewrite_callee_with` so
//!      block/op indices match 1-to-1).
//! 4. **Fail-closed Phase C verification**: `lower/js/function.rs` and `lower/js/call.rs` verify
//!    every `ByteStrParam` param and argument survived `byte_view_analysis` with the exact mode,
//!    declining cleanly into `physical_cost` rejection or lane retry if any mismatch ever occurs.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlockId, RCallee, ValueId};
use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::origin::OriginId;
use rcgjs_object::jir::semantic::{BodySemantic, DefinitionId, ItemId, TypeId};
use rcgjs_object::jir::types::{IntWidth, TypeKind, TypeTable};
use rcgjs_object::object::ItemKind;

use crate::item::{JsName, LinkItem, Linkage};
use crate::lower::js::byte_view_analysis::{analyze_with, is_immutable_byte_slice_pub};
use crate::lower::js::{ByteView, ByteViewMode};
use crate::opts::Opts;
use crate::plan::abi_flat::{ByteStrParam, FlatParam, FlatReturnMode, FlatSig, PlannedAbi};
use crate::plan::names::NamePool;

/// Read-only program inputs handed to [`augment_plan`].
pub(crate) struct BstrAugmentCx<'a, F> {
    pub table: &'a BTreeMap<JsName, LinkItem>,
    pub funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub opts: &'a Opts,
    pub excluded: &'a BTreeSet<ItemId>,
    pub ineligible: &'a BTreeSet<ItemId>,
    pub pinned_by_tracked_caller: &'a BTreeSet<ItemId>,
    pub fat_str: bool,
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

struct ConsistencySolution {
    selected: SelectedMap,
    in_place_set: BTreeSet<ItemId>,
    all_sites_by_callee: BTreeMap<ItemId, Vec<DirectCallSite>>,
    canon_matches: BTreeMap<(JsName, CallSiteKey), ItemId>,
    clone_matches: BTreeMap<(ItemId, CallSiteKey), ItemId>,
}

/// Augments `plan` with interprocedural read-only `ByteStrParam` specializations under
/// `OptimizerMode::On` + `js-str=bytes`.
pub(crate) fn augment_plan<F: std::borrow::Borrow<Func> + Sync>(
    cx: BstrAugmentCx<'_, F>,
    pool: &mut NamePool,
    plan: &mut PlannedAbi,
) {
    if !cx.opts.is_optimized() || cx.fat_str || crate::link::is_chunked(cx.opts, cx.table) {
        return;
    }

    let mut planner = BstrPlanner::new(cx, plan);
    if planner.cands.is_empty() {
        return;
    }
    planner.probe_funcs();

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
    name_to_item: BTreeMap<JsName, ItemId>,
    interns_map: BTreeMap<JsName, &'a Interns>,
    abi_clone_by_source: BTreeMap<JsName, JsName>,
    cands: BTreeMap<ItemId, Candidate<'a>>,
    probed: BTreeMap<JsName, ProbedFunc>,
}

impl<'a, F: std::borrow::Borrow<Func> + Sync> BstrPlanner<'a, F> {
    fn new(cx: BstrAugmentCx<'a, F>, plan: &PlannedAbi) -> Self {
        let mut planner = Self {
            cx,
            name_to_item: BTreeMap::new(),
            interns_map: BTreeMap::new(),
            abi_clone_by_source: BTreeMap::new(),
            cands: BTreeMap::new(),
            probed: BTreeMap::new(),
        };
        planner.collect_candidates(plan);
        planner
    }

    /// 1. Collect all lowered candidate callees that take at least one immutable `&[u8]` param.
    fn collect_candidates(&mut self, plan: &PlannedAbi) {
        self.interns_map = self
            .cx
            .table
            .iter()
            .filter_map(|(name, item)| Some((name.clone(), item.jir.interns()?)))
            .collect();
        for (name, res) in self.cx.funcs {
            if let Ok(func) = res {
                self.name_to_item.insert(name.clone(), func.borrow().item);
            }
        }
        self.abi_clone_by_source = plan
            .clones()
            .iter()
            .map(|(clone, source)| (source.clone(), clone.clone()))
            .collect();

        for (name, res) in self.cx.funcs {
            let Ok(func) = res else { continue };
            let func: &'a Func = func.borrow();
            if self.cx.excluded.contains(&func.item) || func.blocks.is_empty() {
                continue;
            }
            if func.sig.abi.spread.is_some() || func.sig.abi.caller_location {
                continue;
            }
            let Some(link_item) = self.cx.table.get(name) else {
                continue;
            };
            if link_item.kind == ItemKind::Import {
                continue;
            }
            let Some(interns) = link_item.jir.interns() else {
                continue;
            };
            let semantic = link_item.jir.body().and_then(|b| b.semantic());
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
            let Some(usize_ty) = find_usize_ty(types) else {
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

    /// Pre-run the lane's intra-procedural probe optimizer on every candidate and direct caller,
    /// stamping each direct call to a candidate with its original `(block, op_idx)` in `op.origin`.
    fn probe_funcs(&mut self) {
        let mut probe_opts = self.cx.opts.clone();
        probe_opts.link.optimizer = probe_opts.link.optimizer.enabled();
        let mut work: Vec<(&JsName, &Func, &Interns)> = Vec::new();
        for (name, res) in self.cx.funcs {
            let Ok(func) = res else { continue };
            let func: &Func = func.borrow();
            let Some(&interns) = self.interns_map.get(name) else {
                continue;
            };
            let is_cand = self.cands.contains_key(&func.item);
            let calls_cand = func.blocks.iter().any(|b| {
                b.all_ops().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            callee: RCallee::Direct { item, .. },
                            semantic,
                            ..
                        } if !semantic.is_host() && self.cands.contains_key(item)
                    )
                })
            });
            if !is_cand && !calls_cand {
                continue;
            }
            work.push((name, func, interns));
        }
        // Probe largest functions first so dynamic work-stealing avoids tail-straggler stalls.
        work.sort_by(|a, b| {
            b.1.blocks
                .len()
                .cmp(&a.1.blocks.len())
                .then_with(|| a.0.cmp(b.0))
        });
        let cands = &self.cands;
        let probed_entries = crate::par::map(&work, |&(name, func, interns)| {
            let mut scratch = func.clone();
            let orig_sites = stamp_candidate_call_sites(&mut scratch, cands);
            let mut stats = crate::opt::OptStats::default();
            if crate::opt::optimize_for_probe(
                &mut scratch,
                &interns.types,
                interns,
                &probe_opts,
                &mut stats,
            )
            .is_err()
            {
                // Fall back to stamped un-optimized copy + slice_iter if probe opt declined.
                scratch = func.clone();
                let _ = stamp_candidate_call_sites(&mut scratch, cands);
                let _ = crate::opt::slice_iter::run(&mut scratch, &interns.types);
            }
            let probe_plan =
                crate::lower::fuse::plan(&scratch, None, &interns.types, interns, &probe_opts);
            (
                name.clone(),
                ProbedFunc {
                    scratch,
                    probe_plan,
                    orig_sites,
                },
            )
        });
        for (name, probed) in probed_entries {
            self.probed.insert(name, probed);
        }
    }

    /// 2. Phase 1: Greatest fixpoint for callee safety (`ByteStrSafety`), propagated along the
    ///    reverse candidate callgraph via a deterministic `BTreeSet` worklist.
    fn solve_callee_safety_gfp(&self) -> SafetyMap {
        let mut safety: SafetyMap = BTreeMap::new();
        let mut cand_callers_of: BTreeMap<ItemId, BTreeSet<ItemId>> = BTreeMap::new();
        let mut dirty: BTreeSet<ItemId> = BTreeSet::new();
        for cand in self.cands.values() {
            for &(pos, _) in &cand.byte_slice_params {
                safety.insert((cand.item, pos), ByteStrSafety::Both);
            }
            dirty.insert(cand.item);
            let cand_scratch = &self.probed[&cand.name].scratch;
            for block in &cand_scratch.blocks {
                for op in block.all_ops() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        semantic,
                        ..
                    } = &op.kind
                    {
                        if !semantic.is_host() && self.cands.contains_key(item) {
                            cand_callers_of.entry(*item).or_default().insert(cand.item);
                        }
                    }
                }
            }
        }

        while let Some(cand_item) = dirty.pop_first() {
            let cand = &self.cands[&cand_item];
            let cand_probed = &self.probed[&cand.name];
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

    /// 3. Phase 2: Least fixpoint for caller provenance & mode (`Full` vs `Sub`), using a
    ///    deterministic `BTreeSet` dirty worklist so each caller is re-analyzed only when its own
    ///    incoming parameter demand changes.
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

        let mut dirty: BTreeSet<JsName> = self.probed.keys().cloned().collect();
        while let Some(caller_name) = dirty.pop_first() {
            let Some(probed_caller) = self.probed.get(&caller_name) else {
                continue;
            };
            let caller_func = &probed_caller.scratch;
            if caller_func.sig.abi.caller_location {
                continue;
            }
            let Some(&caller_interns) = self.interns_map.get(&caller_name) else {
                continue;
            };
            let caller_seeds: Vec<(usize, ByteStrParam)> = (0..caller_func.params().len())
                .filter_map(|pos| {
                    demand
                        .get(&(caller_func.item, pos))
                        .map(|&mode| (pos, mode))
                })
                .collect();
            let views = analyze_with(
                caller_func,
                Some(&probed_caller.probe_plan),
                &caller_interns.types,
                caller_interns,
                &caller_seeds,
                false,
                &accepts_safe,
            );
            if views.is_empty() {
                continue;
            }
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
                    let Some(callee_cand) = self.cands.get(callee) else {
                        continue;
                    };
                    let mut callee_changed = false;
                    for (arg_idx, &arg) in args.iter().enumerate() {
                        let Some(bv) = views.get(&arg) else {
                            continue;
                        };
                        let key = (*callee, arg_idx);
                        let Some(&param_safety) = safety.get(&key) else {
                            continue;
                        };
                        let Some(desired) = param_safety.select_for_view(bv.mode()) else {
                            continue;
                        };
                        match demand.get_mut(&key) {
                            Some(cur) => {
                                let joined = cur.join(desired);
                                let next = if joined == ByteStrParam::Sub
                                    && !param_safety.supports_sub()
                                {
                                    ByteStrParam::Full
                                } else {
                                    joined
                                };
                                if next != *cur {
                                    *cur = next;
                                    callee_changed = true;
                                }
                            }
                            None => {
                                demand.insert(key, desired);
                                callee_changed = true;
                            }
                        }
                    }
                    if callee_changed {
                        dirty.insert(callee_cand.name.clone());
                    }
                }
            }
        }

        let mut selected: SelectedMap = BTreeMap::new();
        for ((item, pos), mode) in demand {
            selected.entry(item).or_default().insert(pos, mode);
        }
        selected
    }

    /// 4. Phase 3: Consistency fixpoint over selected callees, in-place vs clone decisions, and
    ///    matched call sites.
    fn solve_consistency_fixpoint(&self, mut selected: SelectedMap) -> ConsistencySolution {
        let all_sites_by_callee = self.collect_all_direct_sites();
        let mut in_place_set: BTreeSet<ItemId>;
        let mut canon_matches: BTreeMap<(JsName, CallSiteKey), ItemId> = BTreeMap::new();
        let mut clone_matches: BTreeMap<(ItemId, CallSiteKey), ItemId> = BTreeMap::new();

        loop {
            // 4a. Re-verify every selected callee's body under ONLY `selected` callees.
            let sel_snap = selected.clone();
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
                sel_snap.get(item)?.get(&arg_idx).copied()
            };

            let mut to_remove_params: Vec<(ItemId, usize)> = Vec::new();
            for (&item, params) in &sel_snap {
                let cand = &self.cands[&item];
                let cand_probed = &self.probed[&cand.name];
                let cand_scratch = &cand_probed.scratch;
                let seeds: Vec<(usize, ByteStrParam)> =
                    params.iter().map(|(&p, &m)| (p, m)).collect();
                let views = analyze_with(
                    cand_scratch,
                    Some(&cand_probed.probe_plan),
                    &cand.interns.types,
                    cand.interns,
                    &seeds,
                    false,
                    &accepts_sel,
                );
                for &(pos, mode) in &seeds {
                    let param = cand_scratch.params()[pos];
                    let expected = match mode {
                        ByteStrParam::Full => ByteViewMode::FullSlice,
                        ByteStrParam::Sub => ByteViewMode::VarSlice,
                    };
                    if views.get(&param).map(|v| v.mode()) != Some(expected) {
                        to_remove_params.push((item, pos));
                    }
                }
            }
            if !to_remove_params.is_empty() {
                for (item, pos) in to_remove_params {
                    if let Some(map) = selected.get_mut(&item) {
                        map.remove(&pos);
                        if map.is_empty() {
                            selected.remove(&item);
                        }
                    }
                }
                continue;
            }

            // 4b. Compute matched call sites in canonical bodies (no seeded params) AND in
            // specialized bodies (with `selected[caller]` seeded).
            canon_matches.clear();
            clone_matches.clear();
            let mut matched_by_callee_canon: BTreeMap<ItemId, BTreeSet<(JsName, CallSiteKey)>> =
                BTreeMap::new();
            let mut matched_by_callee_spec: BTreeMap<ItemId, BTreeSet<(ItemId, CallSiteKey)>> =
                BTreeMap::new();

            for (caller_name, probed_caller) in &self.probed {
                let caller_func = &probed_caller.scratch;
                if caller_func.sig.abi.caller_location {
                    continue;
                }
                let Some(&caller_interns) = self.interns_map.get(caller_name) else {
                    continue;
                };
                let canon_views = analyze_with(
                    caller_func,
                    Some(&probed_caller.probe_plan),
                    &caller_interns.types,
                    caller_interns,
                    &[],
                    false,
                    &accepts_sel,
                );
                for (site, callee) in collect_matched_sites(probed_caller, &canon_views, &selected)
                {
                    canon_matches.insert((caller_name.clone(), site), callee);
                    matched_by_callee_canon
                        .entry(callee)
                        .or_default()
                        .insert((caller_name.clone(), site));
                }

                if let Some(caller_params) = selected.get(&caller_func.item) {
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
                    for (site, callee) in
                        collect_matched_sites(probed_caller, &spec_views, &selected)
                    {
                        clone_matches.insert((caller_func.item, site), callee);
                        matched_by_callee_spec
                            .entry(callee)
                            .or_default()
                            .insert((caller_func.item, site));
                    }
                }
            }

            // 4c. Maximal in-place set (greatest fixpoint).
            in_place_set = self.solve_in_place_gfp(
                &selected,
                &all_sites_by_callee,
                &matched_by_callee_canon,
                &matched_by_callee_spec,
            );

            // 4d. Prune any selected callee that is neither in-place nor has >= 1 matched site.
            let mut drop_callees = Vec::new();
            for &callee in selected.keys() {
                if in_place_set.contains(&callee) {
                    continue;
                }
                let has_canon_match = matched_by_callee_canon
                    .get(&callee)
                    .is_some_and(|s| !s.is_empty());
                let has_spec_match = matched_by_callee_spec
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

            // 4e. Re-verify every selected callee under the exact sites Phase C will retarget
            // (`in_place_set` or `clone_matches`), pruning any parameter whose byte-view
            // survival depended on an unmatched call to a cloned callee.
            let mut drop_params: Vec<(ItemId, usize)> = Vec::new();
            for (&item, params) in &selected {
                let cand = &self.cands[&item];
                let cand_probed = &self.probed[&cand.name];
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
                let seeds: Vec<(usize, ByteStrParam)> =
                    params.iter().map(|(&p, &m)| (p, m)).collect();
                let views = analyze_with(
                    cand_scratch,
                    Some(&cand_probed.probe_plan),
                    &cand.interns.types,
                    cand.interns,
                    &seeds,
                    false,
                    &accepts_actual,
                );
                for &(pos, mode) in &seeds {
                    let param = cand_scratch.params()[pos];
                    let expected = match mode {
                        ByteStrParam::Full => ByteViewMode::FullSlice,
                        ByteStrParam::Sub => ByteViewMode::VarSlice,
                    };
                    if views.get(&param).map(|v| v.mode()) != Some(expected) {
                        drop_params.push((item, pos));
                    }
                }
            }
            if !drop_params.is_empty() {
                for (item, pos) in drop_params {
                    if let Some(map) = selected.get_mut(&item) {
                        map.remove(&pos);
                        if map.is_empty() {
                            selected.remove(&item);
                        }
                    }
                }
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
                    rcgjs_object::jir::semantic::StandardOperation::SliceSort
                        | rcgjs_object::jir::semantic::StandardOperation::SliceSortCmp
                )
                || operation.is_typed_heap()
                || operation.is_str()
    )
}

fn find_usize_ty(table: &TypeTable) -> Option<TypeId> {
    table.descriptors().iter().find_map(|d| {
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
