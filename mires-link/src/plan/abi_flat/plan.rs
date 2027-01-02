//! Whole-program flat direct-call ABI planning ([`AbiPlan`], [`plan_excluding`]).

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::OnceLock;

use crate::analysis::effects::{Purity, Summaries};
use crate::analysis::param_use::{self, ParamKind, ParamUse, WriteAccess, WrittenFields};
use crate::analysis::reach::InterceptedOpPolicy;
use crate::analysis::refs;
use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::{JsName, LinkItem, Linkage};
use crate::jir::decline::{BoundaryDecline, Decline, LowerDecline, OpClass};
use crate::jir::repr::{
    AbiRewritten, Carrier, CarrierPolicy, Func, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm,
    Root, ThrowingOpMut, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BodySemantic, CallSemantic, CastKind, ConstTree, DropGlue, GlobalReference, ItemId,
    StandardOperation, TypeId, UnaryOp,
};
use crate::jir::summary::{self, ItemClass};
use crate::jir::types::{
    AdtKind, BoundaryKind, NominalAbi, PinnedBoundary, PointerForm, RepresentationCandidate,
    TypeKind, TypeTable,
};
use crate::lower::js::emit::spill_name;
use crate::opt::candidates;
use crate::opts::Opts;
use crate::plan::bstr_abi::{self, BstrAugmentCx};
use crate::plan::names::{synthesized_static_item, NamePool};
use crate::ptr_key::TypeTableKey;
use mires_object::ident::push_json_string as push_string;

use super::rewrite::{
    rewrite_callee_with_dynamic_witness, rewrite_calls_with_dynamic_witness, unbox_scalar_ref_cells,
};
use super::shapes::{
    build_opt_direct_owned_map, build_ref_pointees, by_value_opt_ref_result_shape,
    by_value_ref_result_shape, find_direct_rc_ty, find_u32_type,
    flat_param_fallback_without_closure_flat, flat_param_with_opaque_and_opt,
    flat_result_with_opaque, has_store_view_ty, is_flattenable_direct_ref,
    niche_payload_needs_clone, niche_product_result_shape_with_opaque,
    opt_direct_ref_shape_with_opaque, recursive_shape_with_opaque, scalar_leaf_op,
    scalar_leaf_result, sentinel_result_shape_with_opaque, shape_agrees_with_ref_check,
    signature_shape, slice_param_with_u32, slice_result_shape_with_opaque,
    tagged_result_shape_with_opaque, ByValueOptRefResultShape, ClosureNode, FlatParam,
    FlatParamKind, FlatResult, FlatResultKind, FlatReturnMode, FlatSig, LaneComponent,
    NicheProductResultShape, OptDirectOwnedMap, OptDirectRefShape, ParamAccess, ProductNode,
    SentinelResultShape,
};
use super::zero_offset::{specialize_zero_offset_slices, ZeroOffsetContext, ZeroOffsetLayoutMode};

/// Canonical terminal reason why an item was left on the baseline calling convention.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AbiReason {
    NoPhysicalShape,
    NoDirectCaller,
    ResultUnused,
    ResultCarrier,
    ResultUse,
    HotnessEvidenceMissing,
    SpeedGrowthBudget,
    PlanRetry,
    PhysicalMeasurement,
    SummaryItem,
    SummaryMissing,
    SummaryBodyUnavailable,
    SummaryInternsUnavailable,
    /// Compiler-wide [`Decline`] or summary-validation code mapped onto the physical report's
    /// terminal-state contract.
    Terminal(String),
}

impl AbiReason {
    /// Maps a compiler-wide [`Decline`] or summary-validation code onto its terminal [`AbiReason`].
    pub(crate) fn from_code(code: &str) -> Self {
        match code {
            "not-considered.no-physical-shape" => Self::NoPhysicalShape,
            "not-considered.no-direct-caller" => Self::NoDirectCaller,
            "not-considered.result-unused" => Self::ResultUnused,
            "legality.result-carrier" => Self::ResultCarrier,
            "boundary.result-use" => Self::ResultUse,
            "cost.hotness-evidence-missing" => Self::HotnessEvidenceMissing,
            "cost.speed-growth-budget" => Self::SpeedGrowthBudget,
            "validation.plan-retry" => Self::PlanRetry,
            "validation.physical-measurement" => Self::PhysicalMeasurement,
            "validation.summary-item" => Self::SummaryItem,
            "validation.summary-missing" => Self::SummaryMissing,
            "validation.summary-body-unavailable" => Self::SummaryBodyUnavailable,
            "validation.summary-interns-unavailable" => Self::SummaryInternsUnavailable,
            other => Self::Terminal(terminal_reason(other)),
        }
    }

    /// Returns the exact sidecar/report string for this reason.
    pub fn as_str(&self) -> &str {
        match self {
            Self::NoPhysicalShape => "not-considered.no-physical-shape",
            Self::NoDirectCaller => "not-considered.no-direct-caller",
            Self::ResultUnused => "not-considered.result-unused",
            Self::ResultCarrier => "legality.result-carrier",
            Self::ResultUse => "boundary.result-use",
            Self::HotnessEvidenceMissing => "cost.hotness-evidence-missing",
            Self::SpeedGrowthBudget => "cost.speed-growth-budget",
            Self::PlanRetry => "validation.plan-retry",
            Self::PhysicalMeasurement => "validation.physical-measurement",
            Self::SummaryItem => "validation.summary-item",
            Self::SummaryMissing => "validation.summary-missing",
            Self::SummaryBodyUnavailable => "validation.summary-body-unavailable",
            Self::SummaryInternsUnavailable => "validation.summary-interns-unavailable",
            Self::Terminal(s) => s.as_str(),
        }
    }
}

/// Exclusive physical ABI planner outcome for one item: selected with a concrete shape, or
/// rejected with an optional candidate shape and typed [`AbiReason`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AbiDecision {
    Selected {
        shape: String,
    },
    Rejected {
        shape: Option<String>,
        reason: AbiReason,
    },
}

impl AbiDecision {
    /// Whether this item was selected for a flattened calling convention.
    #[inline]
    pub const fn is_selected(&self) -> bool {
        matches!(self, Self::Selected { .. })
    }

    /// The selected or candidate physical signature shape, if any.
    #[cfg(test)]
    #[inline]
    pub fn shape(&self) -> Option<&str> {
        match self {
            Self::Selected { shape } => Some(shape.as_str()),
            Self::Rejected { shape, .. } => shape.as_deref(),
        }
    }

    /// The typed rejection reason when [`Self::Rejected`], or `None` when [`Self::Selected`].
    #[cfg(test)]
    #[inline]
    pub const fn reason(&self) -> Option<&AbiReason> {
        match self {
            Self::Selected { .. } => None,
            Self::Rejected { reason, .. } => Some(reason),
        }
    }

    fn reject_preserving_shape(self, reason: AbiReason) -> Self {
        let shape = match self {
            Self::Selected { shape } => Some(shape),
            Self::Rejected { shape, .. } => shape,
        };
        Self::Rejected { shape, reason }
    }
}

/// One aggregate-bearing item's recorded [`AbiDecision`] and [`CrossCrateEvidence`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AbiDecisionRecord {
    pub item: JsName,
    pub decision: AbiDecision,
    pub cross_crate: CrossCrateEvidence,
}

/// Availability and validation state of a callee's physical summary, replacing the correlated
/// `(summary_available, summary_validated)` booleans so an unavailable summary cannot be marked
/// validated.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SummaryEvidence {
    #[default]
    Unavailable,
    Unvalidated,
    Validated,
}

/// Summary and caller evidence consumed by one physical ABI decision.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CrossCrateEvidence {
    summary: SummaryEvidence,
    pub body_decoded: bool,
    pub caller_count: u32,
    pub crosses_crate: bool,
    pub producer_crate: Option<String>,
    pub caller_crates: Vec<String>,
}

impl CrossCrateEvidence {
    /// Whether this item carried a physical summary.
    #[cfg(test)]
    pub const fn is_summary_available(&self) -> bool {
        !matches!(self.summary, SummaryEvidence::Unavailable)
    }

    /// Whether this item's physical summary passed [`summary::PhysicalSummary::validate`].
    pub const fn is_summary_validated(&self) -> bool {
        matches!(self.summary, SummaryEvidence::Validated)
    }

    pub(crate) fn mark_summary_available(&mut self) {
        if matches!(self.summary, SummaryEvidence::Unavailable) {
            self.summary = SummaryEvidence::Unvalidated;
        }
    }

    /// Marks this evidence as backed by a validated physical summary, requiring the unforgeable
    /// [`summary::ValidatedPhysicalSummary`] proof token.
    pub(crate) fn mark_validated(&mut self, _proof: summary::ValidatedPhysicalSummary<'_>) {
        self.summary = SummaryEvidence::Validated;
    }
}

/// Pre-finalization flat ABI plan builder (phase typestate before spill-register and sentinel name
/// allocation).
///
/// Consumed by value in [`PlannedAbi::finalize_generated_names`] to produce a finalized
/// [`AbiPlan`] whose `spill_names` and `sentinel_err` are guaranteed to match `flat`.
#[derive(Clone, Debug, Default)]
pub(crate) struct PlannedAbi {
    flat: BTreeMap<ItemId, FlatSig>,
    names: BTreeMap<ItemId, JsName>,
    declined: BTreeMap<JsName, Decline>,
    decisions: BTreeMap<JsName, AbiDecisionRecord>,
    touched: BTreeSet<JsName>,
    clones: BTreeMap<JsName, JsName>,
    pub(super) synthetic_items: BTreeMap<JsName, ItemId>,
    site_retargets: BTreeMap<JsName, BTreeMap<(RBlockId, usize), ItemId>>,
    call_retargets: BTreeMap<JsName, crate::lower::CallRetargets>,
    callers: BTreeMap<ItemId, BTreeSet<JsName>>,
    /// Internal `#[track_caller]` items in `flat` whose dead trailing `$loc` parameter is
    /// stripped as part of ABI rewriting (and whose direct call sites are marked `NotTracked`).
    stripped_caller_loc: BTreeSet<ItemId>,
}

impl PlannedAbi {
    pub(crate) fn is_empty(&self) -> bool {
        self.flat.is_empty()
    }

    pub(crate) fn flat_map(&self) -> &BTreeMap<ItemId, FlatSig> {
        &self.flat
    }

    pub(crate) fn clones(&self) -> &BTreeMap<JsName, JsName> {
        &self.clones
    }

    pub(crate) fn target_name(&self, item: ItemId) -> Option<&JsName> {
        self.names.get(&item)
    }

    pub(crate) fn caller_site_retargets(
        &self,
        caller: &JsName,
    ) -> Option<&BTreeMap<(RBlockId, usize), ItemId>> {
        self.site_retargets.get(caller)
    }

    pub(crate) fn has_slice_result(&self) -> bool {
        self.flat
            .values()
            .any(|sig| sig.result.as_ref().is_some_and(FlatResult::is_slice))
    }

    fn needs_sentinel_err(&self) -> bool {
        self.flat.values().any(|sig| {
            sig.result
                .as_ref()
                .is_some_and(|r| r.sentinel().is_some() || r.niche_product().is_some())
        })
    }

    /// Transactionally registers an in-place (or pre-existing ABI-clone) ByteStr specialization
    /// for `callee`, updating `decisions`, `names`, `flat`, and `touched`. Returns the target body
    /// name receiving the specialized signature.
    pub(crate) fn register_in_place_bstr(
        &mut self,
        callee: ItemId,
        source_name: &JsName,
        mut sig: FlatSig,
    ) -> JsName {
        sig.recompute_spill();
        self.select(source_name, &sig);
        let target_name = self
            .names
            .entry(callee)
            .or_insert_with(|| source_name.clone())
            .clone();
        self.flat.insert(callee, sig);
        self.touched.insert(target_name.clone());
        target_name
    }

    /// Transactionally registers a newly cloned ByteStr specialization for `source_item`, updating
    /// `decisions` (if `source_item` wasn't already flat), `clones`, `synthetic_items`, `names`,
    /// `flat`, and `touched`.
    pub(crate) fn register_clone_bstr(
        &mut self,
        source_item: ItemId,
        source_name: &JsName,
        clone_name: JsName,
        synth_id: ItemId,
        mut sig: FlatSig,
    ) {
        sig.recompute_spill();
        if !self.flat.contains_key(&source_item) {
            self.select(source_name, &sig);
        }
        self.clones.insert(clone_name.clone(), source_name.clone());
        self.synthetic_items.insert(clone_name.clone(), synth_id);
        self.names.insert(synth_id, clone_name.clone());
        self.flat.insert(synth_id, sig);
        self.touched.insert(clone_name);
    }

    /// Transactionally registers a newly cloned zero-offset slice specialization for `base_item`,
    /// inheriting canonical source mapping, existing per-site retargets, and caller-group coupling
    /// from `base_target_name`.
    pub(super) fn register_clone_zero_offset(
        &mut self,
        base_item: ItemId,
        base_target_name: &JsName,
        clone_name: JsName,
        synth_id: ItemId,
        mut sig: FlatSig,
    ) {
        sig.recompute_spill();
        let canonical_source = self
            .clones
            .get(base_target_name)
            .cloned()
            .unwrap_or_else(|| base_target_name.clone());
        if !self.flat.contains_key(&base_item) {
            self.select(&canonical_source, &sig);
        }
        self.clones.insert(clone_name.clone(), canonical_source);
        self.synthetic_items.insert(clone_name.clone(), synth_id);
        self.names.insert(synth_id, clone_name.clone());
        self.flat.insert(synth_id, sig);
        self.touched.insert(clone_name.clone());
        if let Some(base_sites) = self.site_retargets.get(base_target_name).cloned() {
            for &target_item in base_sites.values() {
                self.callers
                    .entry(target_item)
                    .or_default()
                    .insert(clone_name.clone());
            }
            self.site_retargets.insert(clone_name.clone(), base_sites);
        }
        if let Some(base_retargets) = self.call_retargets.get(base_target_name).cloned() {
            self.call_retargets
                .insert(clone_name.clone(), base_retargets);
        }
        for callers in self.callers.values_mut() {
            if callers.contains(base_target_name) {
                callers.insert(clone_name.clone());
            }
        }
    }

    /// Records `caller` as a direct caller of an in-place flattened `callee`.
    pub(crate) fn add_in_place_caller(&mut self, callee: ItemId, caller: JsName) {
        self.callers
            .entry(callee)
            .or_default()
            .insert(caller.clone());
        self.touched.insert(caller);
    }

    /// Transactionally registers a per-call-site retarget from `caller` at `(block, op_idx)` to
    /// synthetic clone `(synth_id, clone_name)`.
    pub(crate) fn add_site_retarget(
        &mut self,
        caller: JsName,
        block: RBlockId,
        op_idx: usize,
        synth_id: ItemId,
        clone_name: JsName,
    ) {
        self.site_retargets
            .entry(caller.clone())
            .or_default()
            .insert((block, op_idx), synth_id);
        self.call_retargets
            .entry(caller.clone())
            .or_default()
            .insert(synth_id, clone_name);
        self.callers
            .entry(synth_id)
            .or_default()
            .insert(caller.clone());
        self.touched.insert(caller);
    }

    /// Marks top-level slice parameter `param_pos` of `item` as zero-offset (`off === 0`).
    pub(super) fn mark_zero_offset_slice(&mut self, item: ItemId, param_pos: usize) -> bool {
        self.flat
            .get_mut(&item)
            .and_then(|sig| sig.params.get_mut(param_pos))
            .and_then(Option::as_mut)
            .is_some_and(FlatParam::set_off_zero_slice)
    }

    /// Marks top-level slice return of `item` as zero-offset (`off === 0`) and updates its derived
    /// spill count from 2 (`$r1=off, $r2=len`) to 1 (`$r1=len`).
    pub(super) fn mark_zero_offset_slice_result(&mut self, item: ItemId) -> bool {
        let Some(sig) = self.flat.get_mut(&item) else {
            return false;
        };
        let changed = sig
            .result
            .as_mut()
            .is_some_and(FlatResult::set_off_zero_slice);
        if changed {
            sig.recompute_spill();
        }
        changed
    }

    /// Narrows a direct slice leaf `field_idx` inside recursive parameter `param_pos` of `item`
    /// from `[Buffer, Offset, Length]` to `[Buffer, Length]`.
    pub(super) fn mark_zero_offset_recursive_field(
        &mut self,
        item: ItemId,
        param_pos: usize,
        field_idx: usize,
    ) -> bool {
        let Some(rec) = self
            .flat
            .get_mut(&item)
            .and_then(|sig| sig.params.get_mut(param_pos))
            .and_then(Option::as_mut)
            .and_then(FlatParam::recursive_mut)
        else {
            return false;
        };
        let ProductNode::Product { fields, .. } = &mut rec.root else {
            return false;
        };
        let Some(ProductNode::Leaf { components, .. }) = fields.get_mut(field_idx) else {
            return false;
        };
        if components.as_slice()
            == [
                LaneComponent::Buffer,
                LaneComponent::Offset,
                LaneComponent::Length,
            ]
        {
            *components = vec![LaneComponent::Buffer, LaneComponent::Length];
            return true;
        }
        false
    }

    /// Refreshes the sidecar decision shape for `item` after a post-pass signature update (e.g.
    /// zero-offset slice narrowing).
    pub(super) fn refresh_decision_for_item<F: Borrow<Func>>(
        &mut self,
        item: ItemId,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
    ) {
        let Some(target) = self.names.get(&item) else {
            return;
        };
        let source = self.clones.get(target).unwrap_or(target).clone();
        let is_synth = self.synthetic_items.values().any(|&id| id == item);
        let skip_decision = is_synth
            && funcs
                .get(&source)
                .and_then(|r| r.as_ref().ok())
                .is_some_and(|f| self.flat.contains_key(&f.borrow().item));
        if skip_decision {
            return;
        }
        if let Some(sig) = self.flat.get(&item).cloned() {
            self.select(&source, &sig);
        }
    }

    fn consider_mut(&mut self, name: &JsName, default_reason: AbiReason) -> &mut AbiDecisionRecord {
        self.decisions
            .entry(name.clone())
            .or_insert_with(|| AbiDecisionRecord {
                item: name.clone(),
                decision: AbiDecision::Rejected {
                    shape: None,
                    reason: default_reason,
                },
                cross_crate: CrossCrateEvidence::default(),
            })
    }

    fn record_evidence(&mut self, name: &JsName, evidence: CrossCrateEvidence) {
        self.consider_mut(name, AbiReason::NoPhysicalShape)
            .cross_crate = evidence;
    }

    fn record_callers_indexed(
        &mut self,
        index: &PartitionIndex<'_>,
        callee_entry: &FuncEntry<'_>,
        caller_indices: &[usize],
    ) {
        let Some(record) = self.decisions.get_mut(callee_entry.name) else {
            return;
        };
        let producer = callee_entry.item.map(|item| item.crate_name.as_str());
        let mut first_crate: Option<&str> = None;
        let mut multi_crates: Option<BTreeSet<&str>> = None;
        for &caller_idx in caller_indices {
            let Some(crate_name) = index.entries[caller_idx]
                .item
                .map(|item| item.crate_name.as_str())
            else {
                continue;
            };
            if let Some(set) = multi_crates.as_mut() {
                set.insert(crate_name);
            } else if let Some(first) = first_crate {
                if first != crate_name {
                    let mut set = BTreeSet::new();
                    set.insert(first);
                    set.insert(crate_name);
                    multi_crates = Some(set);
                }
            } else {
                first_crate = Some(crate_name);
            }
        }
        record.cross_crate.caller_count = caller_indices.len().min(u32::MAX as usize) as u32;
        if let Some(caller_crates) = multi_crates {
            record.cross_crate.crosses_crate =
                producer.is_some_and(|p| caller_crates.iter().any(|c| *c != p));
            record.cross_crate.caller_crates =
                caller_crates.into_iter().map(str::to_owned).collect();
        } else if let Some(single) = first_crate {
            record.cross_crate.crosses_crate = producer.is_some_and(|p| single != p);
            record.cross_crate.caller_crates = vec![single.to_owned()];
        } else {
            record.cross_crate.crosses_crate = false;
            record.cross_crate.caller_crates = Vec::new();
        }
    }

    fn summary_validated(&self, name: &JsName) -> bool {
        self.decisions
            .get(name)
            .is_some_and(|record| record.cross_crate.is_summary_validated())
    }

    fn record_reason(&mut self, name: &JsName, reason: AbiReason) {
        let record = self.consider_mut(name, reason.clone());
        let prev = std::mem::replace(
            &mut record.decision,
            AbiDecision::Rejected {
                shape: None,
                reason: AbiReason::NoPhysicalShape,
            },
        );
        record.decision = prev.reject_preserving_shape(reason);
    }

    fn decline(&mut self, name: JsName, decline: Decline) {
        self.record_reason(&name, AbiReason::from_code(decline.code()));
        self.declined.insert(name, decline);
    }

    fn select(&mut self, name: &JsName, sig: &FlatSig) {
        let record = self.consider_mut(name, AbiReason::NoPhysicalShape);
        record.decision = AbiDecision::Selected {
            shape: signature_shape(sig),
        };
    }

    /// Copies a canonical source's already selected direct-call and per-site targets to its
    /// private body, keeping `callers` and `touched` consistent for every inherited site target.
    pub(super) fn inherit_clone_retargets(&mut self) {
        for (clone, source) in self.clones.clone() {
            if let Some(retargets) = self.call_retargets.get(&source).cloned() {
                let entry = self.call_retargets.entry(clone.clone()).or_default();
                for (item, target) in retargets {
                    entry.entry(item).or_insert(target);
                }
            }
            if let Some(sites) = self.site_retargets.get(&source).cloned() {
                let entry = self.site_retargets.entry(clone.clone()).or_default();
                let mut added_any = false;
                for (site, target_item) in sites {
                    if let std::collections::btree_map::Entry::Vacant(vacant) = entry.entry(site) {
                        vacant.insert(target_item);
                        self.callers
                            .entry(target_item)
                            .or_default()
                            .insert(clone.clone());
                        added_any = true;
                    }
                }
                if added_any {
                    self.touched.insert(clone);
                }
            }
        }
    }

    /// Finalizes this pre-allocation plan into an immutable [`AbiPlan`], guaranteeing by
    /// construction that `spill_names.len() == max(sig.derived_spill())` and `sentinel_err` is
    /// allocated iff `needs_sentinel_err()`.
    pub(crate) fn finalize_generated_names(mut self, pool: &mut NamePool) -> AbiPlan {
        self.inherit_clone_retargets();
        let registers = self
            .flat
            .values()
            .map(FlatSig::derived_spill)
            .max()
            .unwrap_or(0);
        let mut name_collision = false;
        let spill_names = match allocate_spill_names_from_pool(registers, pool) {
            Some(names) => names,
            None => {
                name_collision = true;
                Vec::new()
            }
        };
        let sentinel_err = if !name_collision && self.needs_sentinel_err() {
            match pool.alloc_suffixed("$se") {
                Some(name) => Some(name),
                None => {
                    name_collision = true;
                    None
                }
            }
        } else {
            None
        };
        if !name_collision {
            debug_assert_eq!(spill_names.len(), registers as usize);
            debug_assert_eq!(sentinel_err.is_some(), self.needs_sentinel_err());
            let stripped_caller_loc: BTreeSet<ItemId> = self
                .stripped_caller_loc
                .into_iter()
                .filter(|id| self.flat.contains_key(id))
                .collect();
            return AbiPlan {
                flat: self.flat,
                names: self.names,
                declined: self.declined,
                decisions: self.decisions,
                touched: self.touched,
                spill_names,
                sentinel_err,
                clones: self.clones,
                synthetic_items: self.synthetic_items,
                site_retargets: self.site_retargets,
                call_retargets: self.call_retargets,
                callers: self.callers,
                stripped_caller_loc,
            };
        }
        let mut declined = self.declined;
        let mut decisions = self.decisions;
        let collision_decline = Decline::Boundary(BoundaryDecline::GeneratedNameCollision);
        let collision_reason = AbiReason::from_code(collision_decline.code());
        for name in self.names.into_values() {
            if let Some(record) = decisions.get_mut(&name) {
                let prev = std::mem::replace(
                    &mut record.decision,
                    AbiDecision::Rejected {
                        shape: None,
                        reason: collision_reason.clone(),
                    },
                );
                record.decision = prev.reject_preserving_shape(collision_reason.clone());
            }
            declined.insert(name, collision_decline.clone());
        }
        for record in decisions.values_mut() {
            if record.decision.is_selected() {
                let prev = std::mem::replace(
                    &mut record.decision,
                    AbiDecision::Rejected {
                        shape: None,
                        reason: collision_reason.clone(),
                    },
                );
                record.decision = prev.reject_preserving_shape(collision_reason.clone());
            }
        }
        AbiPlan {
            declined,
            decisions,
            ..AbiPlan::default()
        }
    }

    fn finalize_with_fixed_names(
        mut self,
        spill_prefix: &str,
        sentinel_err_name: &JsName,
    ) -> AbiPlan {
        self.inherit_clone_retargets();
        let registers = self
            .flat
            .values()
            .map(FlatSig::derived_spill)
            .max()
            .unwrap_or(0);
        let spill_names: Vec<JsName> = (1..=registers)
            .map(|register| JsName::new(format!("{spill_prefix}{register}")))
            .collect();
        let sentinel_err = self.needs_sentinel_err().then(|| sentinel_err_name.clone());
        debug_assert_eq!(spill_names.len(), registers as usize);
        debug_assert_eq!(sentinel_err.is_some(), self.needs_sentinel_err());
        let stripped_caller_loc: BTreeSet<ItemId> = self
            .stripped_caller_loc
            .into_iter()
            .filter(|id| self.flat.contains_key(id))
            .collect();
        AbiPlan {
            flat: self.flat,
            names: self.names,
            declined: self.declined,
            decisions: self.decisions,
            touched: self.touched,
            spill_names,
            sentinel_err,
            clones: self.clones,
            synthetic_items: self.synthetic_items,
            site_retargets: self.site_retargets,
            call_retargets: self.call_retargets,
            callers: self.callers,
            stripped_caller_loc,
        }
    }
}

/// The finalized whole-program flat ABI plan: every selected signature, recorded decision,
/// collision-free spill register binding, and optional sentinel error token.
///
/// Finalized plans maintain `self.registers() == self.spill_names().len() as u32` and
/// `self.sentinel_err.is_some() == self.needs_sentinel_err()`.
#[derive(Clone, Debug, Default)]
pub struct AbiPlan {
    pub(super) flat: BTreeMap<ItemId, FlatSig>,
    /// The JavaScript name of every item in `flat`, for the sidecar.
    pub(super) names: BTreeMap<ItemId, JsName>,
    pub(super) declined: BTreeMap<JsName, Decline>,
    pub(super) decisions: BTreeMap<JsName, AbiDecisionRecord>,
    /// Every item whose `Func` the plan rewrites: the flat callees and all of their callers.
    pub(super) touched: BTreeSet<JsName>,
    /// The name of each register, register 1 first. Allocated against the program's own names
    /// (see [`PlannedAbi::finalize_generated_names`]), so it is `$rN` only when nothing else is
    /// called that. Its length is the exact peak spill register count (`registers()`).
    pub(super) spill_names: Vec<JsName>,
    /// Collision-free module-scope sentinel object (`const $se = {};`) allocated iff at least
    /// one selected signature uses [`SentinelResultShape`] or [`NicheProductResultShape`].
    pub(super) sentinel_err: Option<JsName>,
    /// Private flat bodies that retain a canonical exported or indirect entry point.
    pub(super) clones: BTreeMap<JsName, JsName>,
    /// Synthetic `ItemId` assigned to mixed-caller private clones (e.g. `ByteStrParam` `$bs`
    /// clones) so the canonical body keeps its original `ItemId` while specific call sites target
    /// the specialized clone.
    pub(crate) synthetic_items: BTreeMap<JsName, ItemId>,
    /// Per-call-site `caller -> (block, op_idx) -> target_item` retargets applied at the start of
    /// [`AbiPlan::rewrite`] before `rewrite_callee_with` prepends entry ops.
    pub(super) site_retargets: BTreeMap<JsName, BTreeMap<(RBlockId, usize), ItemId>>,
    /// Direct callers retargeted from a canonical body to its private flat clone.
    pub(super) call_retargets: BTreeMap<JsName, crate::lower::CallRetargets>,
    /// Proven direct callers of each selected semantic item, used to keep exact-cost groups
    /// coupled where two ABI changes meet in one body.
    pub(super) callers: BTreeMap<ItemId, BTreeSet<JsName>>,
    /// Subset of `flat` keys whose dead trailing `$loc` parameter is stripped in place during
    /// ABI rewriting (always a subset of `flat.keys()`).
    pub(super) stripped_caller_loc: BTreeSet<ItemId>,
}

impl AbiPlan {
    /// Whether `item`'s dead trailing `$loc` parameter is stripped by this ABI plan.
    #[inline]
    pub(crate) fn is_stripped_caller_loc(&self, item: ItemId) -> bool {
        self.stripped_caller_loc.contains(&item)
    }

    /// Items in `flat` whose dead trailing `$loc` parameter is stripped by this ABI plan.
    #[inline]
    pub(crate) fn stripped_caller_loc_items(&self) -> &BTreeSet<ItemId> {
        &self.stripped_caller_loc
    }
    /// Whether the plan makes the program no promises, which is what a retry falls back to.
    pub fn is_empty(&self) -> bool {
        self.flat.is_empty()
    }

    /// Whether any flattened signature in this plan scalarizes a slice parameter (`buf`, `off`, `len`
    /// or zero-offset `buf`, `len`).
    pub(crate) fn has_slice_param(&self) -> bool {
        self.flat
            .values()
            .any(|sig| sig.params.iter().flatten().any(FlatParam::is_slice))
    }

    /// Whether any flattened signature in this plan specializes a slice parameter (top-level or
    /// recursive product leaf) or top-level slice return to zero-offset `(buf, len)`.
    pub(crate) fn has_off_zero_slice(&self) -> bool {
        self.flat.values().any(|sig| {
            sig.params.iter().flatten().any(|p| {
                p.is_off_zero_slice()
                    || p.recursive()
                        .is_some_and(|r| r.root.has_off_zero_slice_leaf())
            }) || sig
                .result
                .as_ref()
                .is_some_and(FlatResult::is_off_zero_slice)
        })
    }

    /// Whether any flattened signature in this plan specializes a read-only byte-string `&[u8]`.
    pub(crate) fn has_byte_str_abi(&self) -> bool {
        self.flat
            .values()
            .any(|sig| sig.params.iter().flatten().any(|p| p.byte_str().is_some()))
    }

    /// Whether any flattened signature in this plan passes or returns a 64-bit integer as `(lo, hi)`.
    pub(crate) fn has_i64_pair_abi(&self) -> bool {
        self.flat.values().any(|sig| {
            sig.params
                .iter()
                .flatten()
                .any(FlatParam::has_i64_pair_lanes)
                || sig.result.as_ref().is_some_and(FlatResult::is_i64_pair)
        })
    }

    /// Whether any flattened signature in this plan uses [`SentinelResultShape`].
    pub(crate) fn has_sentinel_result(&self) -> bool {
        self.flat
            .values()
            .any(|sig| sig.result.as_ref().is_some_and(|r| r.sentinel().is_some()))
    }

    /// Whether any flattened signature in this plan uses [`NicheProductResultShape`].
    pub(crate) fn has_niche_product_result(&self) -> bool {
        self.flat.values().any(|sig| {
            sig.result
                .as_ref()
                .is_some_and(|r| r.niche_product().is_some())
        })
    }

    /// Whether any flattened signature in this plan returns a top-level flat slice (`&[T]`/`&mut [T]`).
    pub(crate) fn has_slice_result(&self) -> bool {
        self.flat
            .values()
            .any(|sig| sig.result.as_ref().is_some_and(FlatResult::is_slice))
    }

    /// Whether any flattened signature in this plan returns a Phase-C recursive product.
    pub(crate) fn has_recursive_result(&self) -> bool {
        self.flat
            .values()
            .any(|sig| sig.result.as_ref().is_some_and(|r| r.recursive().is_some()))
    }

    /// The allocated module-scope sentinel binding (`$se`) for [`SentinelResultShape`], if active.
    pub fn sentinel_err_name(&self) -> Option<&JsName> {
        self.sentinel_err.as_ref()
    }

    pub(crate) fn uses_sentinel_err(&self) -> bool {
        self.sentinel_err.is_some()
    }

    pub(crate) fn clone_items(&self, table: &BTreeMap<JsName, LinkItem>) -> Vec<JsName> {
        self.clones
            .iter()
            .filter(|(_, source)| table.contains_key(*source))
            .map(|(clone, _)| clone.clone())
            .collect()
    }

    /// Number of allocated spill registers (`self.spill_names.len() as u32`).
    #[inline]
    pub fn registers(&self) -> u32 {
        self.spill_names.len() as u32
    }

    /// Read-only access to the flat signature map.
    pub(crate) fn flat_map(&self) -> &BTreeMap<ItemId, FlatSig> {
        &self.flat
    }

    /// The plan a retry falls back to: no callee flattened, nothing touched, but the refusals
    /// still recorded, so the sidecar says what was considered even on a run that kept none of it.
    pub fn emptied(&self) -> AbiPlan {
        let decisions = self
            .decisions
            .iter()
            .map(|(name, record)| {
                let mut record = record.clone();
                if record.decision.is_selected() {
                    record.decision = record
                        .decision
                        .reject_preserving_shape(AbiReason::PlanRetry);
                }
                (name.clone(), record)
            })
            .collect();
        AbiPlan {
            declined: self.declined.clone(),
            decisions,
            ..AbiPlan::default()
        }
    }

    /// Mints an [`AbiNoopWitness`] iff this plan performs zero ABI rewrites (`flat`,
    /// `site_retargets`, and `touched` are all empty).
    #[inline]
    #[must_use]
    pub(crate) fn noop_witness(&self) -> Option<AbiNoopWitness> {
        (self.flat.is_empty() && self.site_retargets.is_empty() && self.touched.is_empty())
            .then_some(AbiNoopWitness(()))
    }

    /// Mints an [`AbiNoopWitness`] for a single function `(name, item)` iff this plan neither
    /// rewrites its callee signature nor touches any call site in its body.
    #[inline]
    #[must_use]
    pub(crate) fn noop_witness_for(&self, name: &JsName, item: ItemId) -> Option<AbiNoopWitness> {
        let needs_rewrite = self.site_retargets.contains_key(name)
            || (self.names.get(&item) == Some(name) && self.flat.contains_key(&item))
            || self.touched.contains(name);
        (!needs_rewrite).then_some(AbiNoopWitness(()))
    }

    /// Constructs an empty [`AbiPlan`] paired with its [`AbiNoopWitness`] proof token.
    ///
    /// Used by linker rollback paths (`driver.rs` / `stage2.rs`) to prove that an aborted ABI
    /// group/partition has been reset to a no-op before advancing untouched `PreAbi` functions to
    /// `AbiRewritten`.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Wave B linker rollback constructor gating into_abi_rewritten_unchanged"
        )
    )]
    #[inline]
    #[must_use]
    pub(crate) fn empty_with_witness() -> (Self, AbiNoopWitness) {
        (Self::default(), AbiNoopWitness(()))
    }

    /// ABI-connected groups for exact economics, computed in O((V + E) α(V)) via union-find.
    ///
    /// Two signatures stay together when one calls the other or when they share a caller. The
    /// latter matters because result lanes and copy-back lanes share spill bindings in that body;
    /// pricing either side alone would omit their interaction.
    pub(crate) fn economic_groups(&self) -> Vec<BTreeSet<ItemId>> {
        let items: Vec<ItemId> = self.flat.keys().copied().collect();
        let n = items.len();
        if n == 0 {
            return Vec::new();
        }

        let mut parent: Vec<usize> = (0..n).collect();
        let find = |parent: &mut [usize], mut x: usize| -> usize {
            while parent[x] != x {
                let p = parent[x];
                parent[x] = parent[p];
                x = p;
            }
            x
        };
        let union = |parent: &mut [usize], a: usize, b: usize| {
            let ra = find(parent, a);
            let rb = find(parent, b);
            if ra != rb {
                if ra < rb {
                    parent[rb] = ra;
                } else {
                    parent[ra] = rb;
                }
            }
        };

        // Phase-C-only zero-spill non-clone signatures (`Slice`, `ByteStr`, `I64Pair`, `Tagged`,
        // `Recursive` with `derived_spill() == 0` and no sentinel) leave JIR-R untouched during
        // `rewrite_subset_verified` and share no spill registers, sentinel tokens, or unboxed
        // local cells with other callees. Keeping them as independent singleton economic groups
        // prevents hub callers from bridging unrelated JIR-rewriting subsystems into one mega-group.
        let independent_phase_c: Vec<bool> = items
            .iter()
            .map(|&item| {
                let is_clone = self
                    .names
                    .get(&item)
                    .is_some_and(|target| self.clones.contains_key(target));
                !is_clone
                    && !self.stripped_caller_loc.contains(&item)
                    && sig_is_phase_c_only_no_spill(&self.flat[&item])
            })
            .collect();

        // Map each coupled flat item's source and target JS names to its index so caller -> callee
        // edges resolve in O(log V).
        let mut by_name: BTreeMap<&JsName, Vec<usize>> = BTreeMap::new();
        for (idx, &item) in items.iter().enumerate() {
            if independent_phase_c[idx] {
                continue;
            }
            if let Some(target) = self.names.get(&item) {
                by_name.entry(target).or_default().push(idx);
                if let Some(source) = self.clones.get(target) {
                    by_name.entry(source).or_default().push(idx);
                }
            }
        }

        // Union coupled items sharing a caller (`caller_owner`) and caller -> callee pairs (`by_name`).
        let mut caller_owner: BTreeMap<&JsName, usize> = BTreeMap::new();
        for (idx, &item) in items.iter().enumerate() {
            if independent_phase_c[idx] {
                continue;
            }
            let Some(item_callers) = self.callers.get(&item) else {
                continue;
            };
            for caller in item_callers {
                if let Some(&prev) = caller_owner.get(caller) {
                    union(&mut parent, prev, idx);
                } else {
                    caller_owner.insert(caller, idx);
                }
                if let Some(owners) = by_name.get(caller) {
                    for &owner_idx in owners {
                        union(&mut parent, owner_idx, idx);
                    }
                }
            }
        }

        let mut components: BTreeMap<usize, BTreeSet<ItemId>> = BTreeMap::new();
        for (idx, &item) in items.iter().enumerate() {
            let root = find(&mut parent, idx);
            components.entry(root).or_default().insert(item);
        }
        components.into_values().collect()
    }

    /// The executable part of this plan restricted to `selected` semantic items.
    ///
    /// Leaves diagnostic `decisions` and `declined` maps empty so per-group economic screening
    /// never clones whole-program decision tables; callers needing full diagnostic maps use
    /// [`AbiPlan::with_economic_selection`].
    pub(crate) fn subset(&self, selected: &BTreeSet<ItemId>) -> AbiPlan {
        if selected.is_empty() {
            return AbiPlan::default();
        }
        let flat: BTreeMap<ItemId, FlatSig> = if selected.len().saturating_mul(4) < self.flat.len()
        {
            selected
                .iter()
                .filter_map(|item| self.flat.get(item).map(|sig| (*item, sig.clone())))
                .collect()
        } else {
            self.flat
                .iter()
                .filter(|(item, _)| selected.contains(item))
                .map(|(item, sig)| (*item, sig.clone()))
                .collect()
        };
        let names: BTreeMap<ItemId, JsName> = if selected.len().saturating_mul(4) < self.names.len()
        {
            selected
                .iter()
                .filter_map(|item| self.names.get(item).map(|name| (*item, name.clone())))
                .collect()
        } else {
            self.names
                .iter()
                .filter(|(item, _)| selected.contains(item))
                .map(|(item, name)| (*item, name.clone()))
                .collect()
        };
        let targets: BTreeSet<JsName> = names.values().cloned().collect();
        let clones: BTreeMap<JsName, JsName> = if self.clones.is_empty() {
            BTreeMap::new()
        } else if targets.len().saturating_mul(4) < self.clones.len() {
            targets
                .iter()
                .filter_map(|clone| {
                    self.clones
                        .get(clone)
                        .map(|source| (clone.clone(), source.clone()))
                })
                .collect()
        } else {
            self.clones
                .iter()
                .filter(|(clone, _)| targets.contains(*clone))
                .map(|(clone, source)| (clone.clone(), source.clone()))
                .collect()
        };
        let synthetic_items: BTreeMap<JsName, ItemId> = if self.synthetic_items.is_empty() {
            BTreeMap::new()
        } else if targets.len().saturating_mul(4) < self.synthetic_items.len() {
            targets
                .iter()
                .filter_map(|clone| {
                    self.synthetic_items
                        .get(clone)
                        .map(|&item| (clone.clone(), item))
                })
                .collect()
        } else {
            self.synthetic_items
                .iter()
                .filter(|(clone, _)| targets.contains(*clone))
                .map(|(clone, item)| (clone.clone(), *item))
                .collect()
        };
        let callers: BTreeMap<ItemId, BTreeSet<JsName>> = if self.callers.is_empty() {
            BTreeMap::new()
        } else if selected.len().saturating_mul(4) < self.callers.len() {
            selected
                .iter()
                .filter_map(|item| {
                    self.callers
                        .get(item)
                        .map(|item_callers| (*item, item_callers.clone()))
                })
                .collect()
        } else {
            self.callers
                .iter()
                .filter(|(item, _)| selected.contains(item))
                .map(|(item, item_callers)| (*item, item_callers.clone()))
                .collect()
        };
        let mut touched = targets;
        touched.extend(callers.values().flatten().cloned());
        let site_retargets: BTreeMap<JsName, BTreeMap<(RBlockId, usize), ItemId>> =
            if self.site_retargets.is_empty() {
                BTreeMap::new()
            } else if touched.len().saturating_mul(4) < self.site_retargets.len() {
                touched
                    .iter()
                    .filter_map(|caller| {
                        let sites = self.site_retargets.get(caller)?;
                        let retained: BTreeMap<(RBlockId, usize), ItemId> = sites
                            .iter()
                            .filter(|(_, item)| selected.contains(item))
                            .map(|(&site, &item)| (site, item))
                            .collect();
                        (!retained.is_empty()).then(|| (caller.clone(), retained))
                    })
                    .collect()
            } else {
                self.site_retargets
                    .iter()
                    .filter(|(caller, _)| touched.contains(*caller))
                    .filter_map(|(caller, sites)| {
                        let retained: BTreeMap<(RBlockId, usize), ItemId> = sites
                            .iter()
                            .filter(|(_, item)| selected.contains(item))
                            .map(|(&site, &item)| (site, item))
                            .collect();
                        (!retained.is_empty()).then(|| (caller.clone(), retained))
                    })
                    .collect()
            };
        let retain_call_retargets = |retargets: &crate::lower::CallRetargets| {
            if selected.len().saturating_mul(4) < retargets.len() {
                selected
                    .iter()
                    .filter_map(|item| retargets.get(item).map(|target| (*item, target.clone())))
                    .collect::<crate::lower::CallRetargets>()
            } else {
                retargets
                    .iter()
                    .filter(|(item, _)| selected.contains(item))
                    .map(|(item, target)| (*item, target.clone()))
                    .collect::<crate::lower::CallRetargets>()
            }
        };
        let call_retargets: BTreeMap<JsName, crate::lower::CallRetargets> =
            if self.call_retargets.is_empty() {
                BTreeMap::new()
            } else if touched.len().saturating_mul(4) < self.call_retargets.len() {
                touched
                    .iter()
                    .filter_map(|caller| {
                        let retargets = self.call_retargets.get(caller)?;
                        let retained = retain_call_retargets(retargets);
                        (!retained.is_empty()).then(|| (caller.clone(), retained))
                    })
                    .collect()
            } else {
                self.call_retargets
                    .iter()
                    .filter(|(caller, _)| touched.contains(*caller))
                    .filter_map(|(caller, retargets)| {
                        let retained = retain_call_retargets(retargets);
                        (!retained.is_empty()).then(|| (caller.clone(), retained))
                    })
                    .collect()
            };
        let registers = flat.values().map(FlatSig::derived_spill).max().unwrap_or(0);
        let spill_names = self
            .spill_names
            .iter()
            .take(registers as usize)
            .cloned()
            .collect();
        let has_sentinel = flat.values().any(|sig| {
            sig.result
                .as_ref()
                .is_some_and(|r| r.sentinel().is_some() || r.niche_product().is_some())
        });
        let sentinel_err = has_sentinel.then(|| self.sentinel_err.clone()).flatten();
        let stripped_caller_loc: BTreeSet<ItemId> = if self.stripped_caller_loc.is_empty() {
            BTreeSet::new()
        } else {
            self.stripped_caller_loc
                .iter()
                .copied()
                .filter(|id| flat.contains_key(id))
                .collect()
        };
        AbiPlan {
            flat,
            names,
            declined: BTreeMap::new(),
            decisions: BTreeMap::new(),
            touched,
            spill_names,
            sentinel_err,
            clones,
            synthetic_items,
            site_retargets,
            call_retargets,
            callers,
            stripped_caller_loc,
        }
    }

    /// Like [`Self::subset`], also copying [`Self::decisions`] strictly for the source names of
    /// `selected` items so partial economic screening preserves exact rejection [`AbiReason`]s.
    pub(crate) fn subset_with_decisions(&self, selected: &BTreeSet<ItemId>) -> AbiPlan {
        let mut plan = self.subset(selected);
        if self.decisions.is_empty() || plan.flat.is_empty() {
            return plan;
        }
        let mut sources: BTreeSet<&JsName> = BTreeSet::new();
        for &item in plan.flat.keys() {
            if let Some(src) = self.source_name(item) {
                sources.insert(src);
            }
        }
        for src in sources {
            if let Some(rec) = self.decisions.get(src) {
                plan.decisions.insert(src.clone(), rec.clone());
            }
        }
        plan
    }

    /// Applies the accepted economic groups and records one terminal reason for every rejected
    /// legal signature while retaining all summary and boundary evidence.
    pub(crate) fn with_economic_selection(
        &self,
        selected: &BTreeSet<ItemId>,
        reasons: &BTreeMap<ItemId, AbiReason>,
    ) -> AbiPlan {
        let mut plan = self.subset(selected);
        plan.declined = self.declined.clone();
        let mut by_source: BTreeMap<JsName, Vec<ItemId>> = BTreeMap::new();
        for &item in self.flat.keys() {
            if let Some(source) = self.source_name(item) {
                by_source.entry(source.clone()).or_default().push(item);
            }
        }
        plan.decisions = self
            .decisions
            .iter()
            .map(|(name, record)| {
                let mut record = record.clone();
                if record.decision.is_selected() {
                    let items = by_source
                        .get(name)
                        .expect("every selected decision has a flat signature");
                    if !items.iter().any(|item| selected.contains(item)) {
                        let first = items[0];
                        let reason = reasons
                            .get(&first)
                            .cloned()
                            .unwrap_or(AbiReason::PhysicalMeasurement);
                        record.decision = record.decision.reject_preserving_shape(reason);
                    }
                }
                (name.clone(), record)
            })
            .collect();
        plan
    }

    pub(crate) fn source_name(&self, item: ItemId) -> Option<&JsName> {
        let target = self.names.get(&item)?;
        Some(self.clones.get(target).unwrap_or(target))
    }

    #[cfg(test)]
    pub(super) fn select(&mut self, name: &JsName, sig: &FlatSig) {
        let record = self
            .decisions
            .entry(name.clone())
            .or_insert_with(|| AbiDecisionRecord {
                item: name.clone(),
                decision: AbiDecision::Rejected {
                    shape: None,
                    reason: AbiReason::NoPhysicalShape,
                },
                cross_crate: CrossCrateEvidence::default(),
            });
        record.decision = AbiDecision::Selected {
            shape: signature_shape(sig),
        };
    }

    /// Whether the plan changes `name`'s own signature or a call it makes.
    pub fn touches(&self, name: &JsName) -> bool {
        self.touched.contains(name)
    }

    /// Direct caller names recorded for flattened semantic item `item`.
    pub(crate) fn item_callers(&self, item: ItemId) -> Option<&BTreeSet<JsName>> {
        self.callers.get(&item)
    }

    /// All item names whose `Func` this plan rewrites.
    pub(crate) fn touched_names(&self) -> &BTreeSet<JsName> {
        &self.touched
    }

    /// All target body names assigned to flattened semantic items.
    pub(crate) fn target_names(&self) -> impl Iterator<Item = &JsName> {
        self.names.values()
    }

    /// All caller names with direct-call retargets to private clones.
    pub(crate) fn retargeted_callers(&self) -> impl Iterator<Item = &JsName> {
        self.call_retargets.keys()
    }

    /// All caller names with per-call-site retargets.
    pub(crate) fn site_retargeted_callers(&self) -> impl Iterator<Item = &JsName> {
        self.site_retargets.keys()
    }

    /// The names the registers were allocated, register 1 first.
    pub fn spill_names(&self) -> &[JsName] {
        &self.spill_names
    }

    /// The selected signature of a direct call.
    pub(crate) fn call_signature(&self, item: ItemId) -> Option<&FlatSig> {
        self.flat.get(&item)
    }

    /// The selected signature when `name` is the body whose physical declaration changes.
    pub(crate) fn target_signature(&self, name: &JsName, item: ItemId) -> Option<&FlatSig> {
        (self.names.get(&item) == Some(name))
            .then(|| self.flat.get(&item))
            .flatten()
    }

    #[cfg(test)]
    pub(crate) fn for_target_test(item: ItemId, name: JsName, sig: FlatSig) -> Self {
        let mut plan = Self::default();
        plan.insert_test_target(item, name, sig);
        plan
    }

    #[cfg(test)]
    pub(crate) fn insert_test_target(&mut self, item: ItemId, name: JsName, sig: FlatSig) {
        let needed_spills = sig.derived_spill().max(sig.spill) as usize;
        while self.spill_names.len() < needed_spills {
            let idx = self.spill_names.len() + 1;
            self.spill_names.push(JsName::new(format!("$r{idx}")));
        }
        self.select(&name, &sig);
        self.flat.insert(item, sig);
        self.names.insert(item, name);
    }

    #[cfg(test)]
    pub(crate) fn add_test_callers(
        &mut self,
        item: ItemId,
        callers: impl IntoIterator<Item = JsName>,
    ) {
        let entry = self.callers.entry(item).or_default();
        for caller in callers {
            self.touched.insert(caller.clone());
            entry.insert(caller);
        }
    }

    pub(crate) fn decision(&self, name: &JsName) -> Option<&AbiDecision> {
        self.decisions.get(name).map(|record| &record.decision)
    }

    pub(crate) fn drop_reason_counts(&self) -> BTreeMap<&str, usize> {
        let mut counts = BTreeMap::new();
        for record in self.decisions.values() {
            if let AbiDecision::Rejected { reason, .. } = &record.decision {
                *counts.entry(reason.as_str()).or_insert(0) += 1;
            }
        }
        counts
    }

    #[cfg(test)]
    pub(crate) fn with_sentinel_err_test(mut self, name: JsName) -> Self {
        self.sentinel_err = Some(name);
        self
    }

    /// Direct-call retargets selected for `caller`.
    pub(crate) fn call_retargets(&self, caller: &JsName) -> &crate::lower::CallRetargets {
        self.call_retargets
            .get(caller)
            .unwrap_or(crate::lower::EMPTY_CALL_RETARGETS)
    }

    /// The private clone names and their canonical sources.
    pub(crate) fn clones(&self) -> &BTreeMap<JsName, JsName> {
        &self.clones
    }

    /// Adds the non-emitting placeholders and verified JIR functions for private flat clones.
    pub(crate) fn install_clones<S>(
        &self,
        table: &mut BTreeMap<JsName, LinkItem>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    ) {
        for (clone, source) in &self.clones {
            let Some(item) = table.get(source).cloned() else {
                continue;
            };
            let mut cloned_item = crate::plan::native_types::clone_link_item(item, clone);
            if let Some(&synth_id) = self.synthetic_items.get(clone) {
                cloned_item.jir.set_body_item_id(synth_id);
            }
            table.insert(clone.clone(), cloned_item);
            let Some(func) = funcs.get(source).cloned() else {
                continue;
            };
            let func = match (func, self.synthetic_items.get(clone)) {
                (Ok(f), Some(&synth_id)) => Ok(f.with_item(synth_id)),
                (other, _) => other,
            };
            funcs.insert(clone.clone(), func);
        }
    }

    /// The synthesized spill-register items, one module-scope `let` each, plus the optional
    /// sentinel error token (`const $se = {};`).
    pub fn spill_items(&self) -> Vec<LinkItem> {
        let mut items: Vec<LinkItem> = self
            .spill_names
            .iter()
            .cloned()
            .map(synthesize_spill_register_item)
            .collect();
        if let Some(name) = self.sentinel_err.clone() {
            items.push(synthesize_sentinel_err_item(name));
        }
        items
    }

    pub(crate) fn allocate_global_spill_and_sentinel(
        table: &BTreeMap<JsName, LinkItem>,
    ) -> (String, JsName) {
        let default_spill_range = (
            std::ops::Bound::Included("$r0"),
            std::ops::Bound::Excluded("$r:"),
        );
        let default_spill_collides = table.range::<str, _>(default_spill_range).next().is_some()
            || table.values().any(|item| {
                item.refs
                    .range::<str, _>(default_spill_range)
                    .next()
                    .is_some()
            });
        let default_se_collides =
            table.contains_key("$se") || table.values().any(|item| item.refs.contains("$se"));
        if !default_spill_collides && !default_se_collides {
            return ("$r".to_owned(), JsName::new("$se".to_owned()));
        }
        let mut pool = NamePool::from_table(table);
        let spill_base = if default_spill_collides {
            pool.alloc_unused_prefix("$r0_")
        } else {
            "$r".to_owned()
        };
        let sentinel_err = pool
            .alloc_suffixed("$se")
            .unwrap_or_else(|| JsName::new(pool.alloc_unused_prefix("$se_")));
        (spill_base, sentinel_err)
    }

    pub(crate) fn synthesize_global_spills_and_sentinel(
        spill_base: &str,
        max_spills: u32,
        sentinel_err: Option<&JsName>,
    ) -> Vec<LinkItem> {
        let mut items: Vec<LinkItem> = (1..=max_spills)
            .map(|register| {
                synthesize_spill_register_item(JsName::new(format!("{spill_base}{register}")))
            })
            .collect();
        if let Some(name) = sentinel_err {
            items.push(synthesize_sentinel_err_item(name.clone()));
        }
        items
    }

    /// The sidecar's `abi` block, or `None` when there was nothing to plan.
    pub fn json(&self, applied: bool) -> Option<String> {
        Self::json_merged([self], applied)
    }

    /// Aggregates one or more surviving partition [`AbiPlan`]s into the canonical `abi` JSON
    /// block (`registers` = max across plans, `flat` and `declined` deterministically sorted).
    pub fn json_merged<'a>(
        plans: impl IntoIterator<Item = &'a Self>,
        applied: bool,
    ) -> Option<String> {
        let mut registers = 0u32;
        let mut flat: BTreeMap<&'a str, (&'a FlatSig, bool)> = BTreeMap::new();
        let mut declined: BTreeMap<&'a JsName, &'a Decline> = BTreeMap::new();
        for plan in plans {
            registers = registers.max(plan.registers());
            for (item, sig) in &plan.flat {
                if let Some(name) = plan.names.get(item) {
                    let is_clone = plan.clones.contains_key(name);
                    flat.entry(name.as_str()).or_insert((sig, is_clone));
                }
            }
            for (name, decline) in &plan.declined {
                declined.entry(name).or_insert(decline);
            }
        }
        declined.retain(|name, _| !flat.contains_key(name.as_str()));
        if flat.is_empty() && declined.is_empty() {
            return None;
        }
        let mut out = String::new();
        let _ = write!(
            out,
            "{{\"applied\":{applied},\"registers\":{registers},\"flat\":["
        );
        for (index, (name, (sig, is_clone))) in flat.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push_str("{\"item\":");
            push_string(&mut out, name);
            out.push_str(",\"params\":[");
            for (position, param) in sig.params.iter().enumerate() {
                if position > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{}", param.as_ref().map_or(0, FlatParam::fields));
            }
            let _ = write!(
                out,
                "],\"result\":{},\"spill\":{},\"canonical_wrapper\":{}}}",
                sig.result.as_ref().map_or(0, FlatResult::fields),
                sig.spill,
                is_clone,
            );
        }
        out.push_str("],\"declined\":[");
        for (index, (name, decline)) in declined.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push_str("{\"item\":");
            push_string(&mut out, name.as_str());
            out.push_str(",\"reason\":");
            push_string(&mut out, decline.code());
            out.push('}');
        }
        out.push_str("]}");
        Some(out)
    }

    /// Materializes this plan's private flat clones into `clone_items` and `funcs` without cloning
    /// untouched entries of `source_table` or `source_funcs`.
    pub(crate) fn install_clones_into<S>(
        &self,
        source_table: &BTreeMap<JsName, LinkItem>,
        source_funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        clone_items: &mut BTreeMap<JsName, LinkItem>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    ) {
        for (clone, source) in &self.clones {
            let Some(item) = source_table.get(source).cloned() else {
                continue;
            };
            let mut cloned_item = crate::plan::native_types::clone_link_item(item, clone);
            if let Some(&synth_id) = self.synthetic_items.get(clone) {
                cloned_item.jir.set_body_item_id(synth_id);
            }
            clone_items.insert(clone.clone(), cloned_item);
            let Some(func) = source_funcs.get(source).cloned() else {
                continue;
            };
            let func = match (func, self.synthetic_items.get(clone)) {
                (Ok(f), Some(&synth_id)) => Ok(f.with_item(synth_id)),
                (other, _) => other,
            };
            funcs.insert(clone.clone(), func);
        }
    }

    fn apply_rewrite_to_func(
        &self,
        name: &JsName,
        func: &mut Func,
        interns: &crate::jir::interns::Interns,
        emit_dynamic_witness: bool,
    ) {
        let sites = self.site_retargets.get(name);
        let callee_sig = (self.names.get(&func.item) == Some(name))
            .then(|| self.flat.get(&func.item))
            .flatten();
        let is_touched = self.touched.contains(name);
        let types = &interns.types;
        // Apply per-call-site retargets (mixed-caller ByteStr clones) BEFORE
        // `rewrite_callee_with` prepends entry ops into block 0, so
        // `(block_id, op_idx)` indices match `plan_excluding` 1-to-1.
        if let Some(sites) = sites {
            for (block_id, block) in func.blocks.iter_enumerated_mut() {
                for (op_idx, mut op) in block.all_ops_mut().enumerate() {
                    if let Some(&target_item) = sites.get(&(block_id, op_idx)) {
                        if let Some(ThrowingOpMut::Call {
                            callee: RCallee::Direct { item, .. },
                            ..
                        }) = op.as_throwing_mut()
                        {
                            *item = target_item;
                        }
                    }
                }
            }
        }
        if let Some(sig) = callee_sig {
            if self.stripped_caller_loc.contains(&func.item) {
                strip_unused_trailing_loc_param(func);
            }
            rewrite_callee_with_dynamic_witness(
                func,
                sig,
                Some(types),
                Some(interns),
                emit_dynamic_witness,
            );
        }
        if is_touched {
            rewrite_calls_with_dynamic_witness(
                func,
                self,
                Some(types),
                Some(interns),
                emit_dynamic_witness,
            );
            unbox_scalar_ref_cells(func, types);
        }
    }

    fn verify_rewritten_func(
        &self,
        name: &JsName,
        pre_func: &Func,
        interns: &crate::jir::interns::Interns,
    ) -> bool {
        if self.noop_witness_for(name, pre_func.item).is_some() {
            return true;
        }
        let mut rewritten = pre_func.clone();
        self.apply_rewrite_to_func(name, &mut rewritten, interns, false);
        let policy = infer_carrier_policy(pre_func);
        if rewritten
            .verify_stage_with_interns::<AbiRewritten>(interns, policy)
            .is_ok()
        {
            return true;
        }
        // In production every input is a `VerifiedFunc<PreAbi>`; only incomplete synthetic
        // unit-test fixtures can fail `PreAbi` verification before rewriting.
        pre_func
            .verify_stage_with_interns::<PreAbi>(interns, policy)
            .is_err()
    }

    fn items_touching_func(&self, name: &JsName) -> BTreeSet<ItemId> {
        let mut touching = BTreeSet::new();
        for (&item, target) in &self.names {
            if target == name {
                touching.insert(item);
            }
        }
        for (&item, item_callers) in &self.callers {
            if item_callers.contains(name) {
                touching.insert(item);
            }
        }
        if let Some(sites) = self.site_retargets.get(name) {
            touching.extend(sites.values().copied());
        }
        if let Some(retargets) = self.call_retargets.get(name) {
            touching.extend(retargets.keys().copied());
        }
        touching
    }

    /// Verifies every function rewritten by `self` and isolates any failing item(s) instead of
    /// letting one failing rewrite poison an entire connected economic group during Phase B2
    /// physical screening.
    ///
    /// Fail-closed: any surviving `OptDirectRef` item that calls a dropped item is dropped
    /// transitively so cross-function `Option<T>` vs `Option<&T>` signatures remain sound.
    pub(crate) fn prune_unverifiable_items<F: Borrow<Func> + Sync>(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
    ) -> AbiPlan {
        if self.is_empty() {
            return self.clone();
        }
        let mut dropped: BTreeSet<ItemId> = BTreeSet::new();
        let mut current = self.clone();

        for _round in 0..8 {
            let mut work: Vec<(JsName, Option<JsName>)> = Vec::new();
            let mut seen_non_clones: BTreeSet<JsName> = BTreeSet::new();
            seen_non_clones.extend(current.touched.iter().cloned());
            seen_non_clones.extend(current.call_retargets.keys().cloned());
            seen_non_clones.extend(current.site_retargets.keys().cloned());
            seen_non_clones.extend(current.names.values().cloned());
            for clone in current.clones.keys() {
                seen_non_clones.remove(clone);
            }
            for name in seen_non_clones {
                work.push((name, None));
            }
            for (clone, source) in &current.clones {
                work.push((clone.clone(), Some(source.clone())));
            }

            let check_one = |plan: &AbiPlan, name: &JsName, source: Option<&JsName>| -> bool {
                let lookup_name = source.unwrap_or(name);
                let Some(entry) = funcs.get(lookup_name) else {
                    return true;
                };
                let Ok(pre_f) = entry else {
                    return !plan.touches(name);
                };
                let Some(interns) = table.get(lookup_name).and_then(|it| it.jir.interns()) else {
                    return false;
                };
                if source.is_some() {
                    if let Some(&synth_id) = plan.synthetic_items.get(name) {
                        let mut clone_pre = pre_f.borrow().clone();
                        clone_pre.item = synth_id;
                        return plan.verify_rewritten_func(name, &clone_pre, interns);
                    }
                }
                plan.verify_rewritten_func(name, pre_f.borrow(), interns)
            };

            let failed: Vec<(JsName, Option<JsName>)> = if work.len() >= 64
                && crate::par::num_threads() > 1
            {
                let mut ordered = work;
                ordered.sort_by(|(na, sa), (nb, sb)| {
                    let blocks = |n: &JsName, s: &Option<JsName>| {
                        funcs
                            .get(s.as_ref().unwrap_or(n))
                            .and_then(|e| e.as_ref().ok())
                            .map_or(0, |f| f.borrow().blocks.len())
                    };
                    blocks(nb, sb).cmp(&blocks(na, sa)).then_with(|| na.cmp(nb))
                });
                let mut out: Vec<(JsName, Option<JsName>)> = crate::par::map(&ordered, |(n, s)| {
                    (!check_one(&current, n, s.as_ref())).then(|| (n.clone(), s.clone()))
                })
                .into_iter()
                .flatten()
                .collect();
                out.sort();
                out
            } else {
                work.into_iter()
                    .filter(|(n, s)| !check_one(&current, n, s.as_ref()))
                    .collect()
            };

            if failed.is_empty() {
                break;
            }

            let mut round_dropped: BTreeSet<ItemId> = BTreeSet::new();
            for (bad_name, bad_source) in &failed {
                let touching = current.items_touching_func(bad_name);
                if touching.len() <= 1 {
                    round_dropped.extend(touching);
                    continue;
                }
                // Pinpoint individual culprit items touching `bad_name` in isolation so healthy
                // sibling callees called by `bad_name` survive.
                let mut isolated: BTreeSet<ItemId> = BTreeSet::new();
                for &cand_item in &touching {
                    let single = current.subset(&BTreeSet::from([cand_item]));
                    if !check_one(&single, bad_name, bad_source.as_ref()) {
                        isolated.insert(cand_item);
                    }
                }
                if !isolated.is_empty() {
                    round_dropped.extend(isolated);
                    continue;
                }
                // Pairwise interaction: greedily remove touching items in deterministic order
                // until `bad_name` verifies (or fail closed and drop all touching items).
                let mut remaining = touching.clone();
                let mut resolved = false;
                for &cand_item in &touching {
                    remaining.remove(&cand_item);
                    round_dropped.insert(cand_item);
                    let probe = current.subset(&remaining);
                    if check_one(&probe, bad_name, bad_source.as_ref()) {
                        resolved = true;
                        break;
                    }
                }
                if !resolved {
                    round_dropped.extend(touching);
                }
            }

            // Close over cross-function `OptDirectRef` callers whose in-place `Option<T>` retype
            // depends on a dropped `OptDirectRef` callee.
            loop {
                let before = round_dropped.len();
                for (&caller_item, sig) in &current.flat {
                    if round_dropped.contains(&caller_item)
                        || !sig
                            .params
                            .iter()
                            .flatten()
                            .any(FlatParam::is_opt_direct_ref)
                    {
                        continue;
                    }
                    let Some(caller_name) = current.names.get(&caller_item) else {
                        continue;
                    };
                    let caller_source = current.clones.get(caller_name);
                    let calls_dropped = round_dropped.iter().any(|dropped_id| {
                        current.callers.get(dropped_id).is_some_and(|cs| {
                            cs.contains(caller_name)
                                || caller_source.is_some_and(|src| cs.contains(src))
                        })
                    });
                    if calls_dropped {
                        round_dropped.insert(caller_item);
                    }
                }
                if round_dropped.len() == before {
                    break;
                }
            }

            if round_dropped.is_empty() {
                break;
            }
            dropped.extend(round_dropped);
            let surviving: BTreeSet<ItemId> = self
                .flat
                .keys()
                .copied()
                .filter(|id| !dropped.contains(id))
                .collect();
            if surviving.is_empty() {
                break;
            }
            current = self.subset(&surviving);
        }

        if dropped.is_empty() {
            return self.clone();
        }
        let surviving: BTreeSet<ItemId> = self
            .flat
            .keys()
            .copied()
            .filter(|id| !dropped.contains(id))
            .collect();
        let reasons: BTreeMap<ItemId, AbiReason> = dropped
            .into_iter()
            .map(|id| (id, AbiReason::PhysicalMeasurement))
            .collect();
        self.with_economic_selection(&surviving, &reasons)
    }

    fn rewrite_entries<'a>(
        &self,
        funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        emit_dynamic_witness: bool,
        lookup_interns: impl Fn(&JsName) -> Option<&'a crate::jir::interns::Interns> + Sync,
    ) -> BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> {
        if let Some(noop) = self.noop_witness() {
            return funcs
                .into_iter()
                .map(|(name, entry)| (name, entry.map(|vf| noop.advance_unchanged(vf))))
                .collect();
        }
        let mut out: BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> =
            BTreeMap::new();
        let mut to_rewrite: Vec<(JsName, VerifiedFunc<PreAbi>)> = Vec::new();
        for (name, entry) in funcs {
            let vf = match entry {
                Ok(vf) => vf,
                Err(decline) => {
                    out.insert(name, Err(decline));
                    continue;
                }
            };
            if let Some(noop) = self.noop_witness_for(&name, vf.item) {
                out.insert(name, Ok(noop.advance_unchanged(vf)));
            } else {
                to_rewrite.push((name, vf));
            }
        }
        let rewrite_one = |(name, vf): (JsName, VerifiedFunc<PreAbi>)| {
            let Some(interns) = lookup_interns(&name) else {
                return (
                    name,
                    Err(Decline::Lower(LowerDecline::Other {
                        op: OpClass::Region,
                        detail: "plan/abi_flat: missing type table for rewritten function"
                            .to_owned(),
                    })),
                );
            };
            let verified = vf
                .try_rewrite_to_abi_with_interns(interns, |func| {
                    self.apply_rewrite_to_func(&name, func, interns, emit_dynamic_witness);
                })
                .map(|(verified, ())| verified)
                .map_err(|err| {
                    Decline::Lower(LowerDecline::Other {
                        op: OpClass::Region,
                        detail: format!("plan/abi_flat: {err}"),
                    })
                });
            (name, verified)
        };
        if to_rewrite.len() >= 64 && crate::par::num_threads() > 1 {
            to_rewrite.sort_by(|(na, fa), (nb, fb)| {
                fb.blocks
                    .len()
                    .cmp(&fa.blocks.len())
                    .then_with(|| na.cmp(nb))
            });
            for (name, verified) in crate::par::map_owned(to_rewrite, rewrite_one) {
                out.insert(name, verified);
            }
        } else {
            for entry in to_rewrite {
                let (name, verified) = rewrite_one(entry);
                out.insert(name, verified);
            }
        }
        out
    }

    /// Rewrites every flat callee and caller present in `funcs`, resolving type tables from
    /// `clone_items` first and `source_table` otherwise, advancing [`PreAbi`] to [`AbiRewritten`].
    pub(crate) fn rewrite_subset_verified(
        &self,
        funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        source_table: &BTreeMap<JsName, LinkItem>,
        clone_items: &BTreeMap<JsName, LinkItem>,
    ) -> BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> {
        self.rewrite_entries(funcs, false, |name| {
            clone_items
                .get(name)
                .or_else(|| source_table.get(name))
                .and_then(|item| item.jir.interns())
        })
    }

    /// Rewrites every flat callee's signature and every caller's calls, advancing every verified
    /// function from [`PreAbi`] to [`AbiRewritten`] so physical ABI rewriting can never run twice
    /// and Phase C can never lower an un-rewritten function.
    pub fn rewrite_verified(
        &self,
        funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        table: &BTreeMap<JsName, LinkItem>,
    ) -> BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> {
        self.rewrite_entries(funcs, crate::opt::dynamic_witness::enabled(), |name| {
            table.get(name).and_then(|item| item.jir.interns())
        })
    }
}

/// Proof token witnessing that physical ABI rewriting is a no-op (either for an empty [`AbiPlan`]
/// via [`AbiPlan::noop_witness`] / [`AbiPlan::empty_with_witness`] or for an individual untouched
/// function via [`AbiPlan::noop_witness_for`]), authorizing advancement from
/// [`VerifiedFunc<PreAbi>`] to [`VerifiedFunc<AbiRewritten>`] without re-running the verifier.
///
/// Direct construction outside `plan::abi_flat::plan` is impossible because the inner field is
/// private.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct AbiNoopWitness(());

impl AbiNoopWitness {
    /// Advances an unmodified [`PreAbi`] function to [`AbiRewritten`] under this proof token.
    #[inline]
    #[must_use]
    pub(crate) fn advance_unchanged(
        self,
        func: VerifiedFunc<PreAbi>,
    ) -> VerifiedFunc<AbiRewritten> {
        func.into_abi_rewritten_unchanged()
    }
}

/// Validates the eager physical summary against the decoded body before a planner may consume it.
///
/// Under witness verification (`full_verify == true`), recomputes the normalized semantic hash and
/// full physical summary facts. In production linking over checksummed objects, validates the
/// header (`format`, `item`, `semantic_hash`, and function-body kind) in O(1).
fn physical_evidence_for_item<'a>(
    item: Option<&'a LinkItem>,
    full_verify: bool,
) -> (
    CrossCrateEvidence,
    Result<summary::ValidatedPhysicalSummary<'a>, AbiReason>,
) {
    let Some(item) = item else {
        return (CrossCrateEvidence::default(), Err(AbiReason::SummaryItem));
    };
    let mut evidence = CrossCrateEvidence {
        body_decoded: item.jir.has_body_or_header(),
        producer_crate: Some(item.crate_name.clone()),
        ..CrossCrateEvidence::default()
    };
    let Some(index) = item.jir.summary() else {
        return (evidence, Err(AbiReason::SummaryMissing));
    };
    let Some(physical) = index.physical() else {
        return (evidence, Err(AbiReason::SummaryMissing));
    };
    evidence.mark_summary_available();
    let Some(body_ref) = item.jir.body_ref() else {
        return (evidence, Err(AbiReason::SummaryBodyUnavailable));
    };
    let Some(interns) = item.jir.interns() else {
        return (evidence, Err(AbiReason::SummaryInternsUnavailable));
    };
    let validation = if full_verify {
        match body_ref {
            crate::item::BodyRef::Decoded(body) => {
                let semantic_hash = summary::semantic_hash(body, interns);
                physical.validate(body, &interns.types, semantic_hash)
            }
            crate::item::BodyRef::EvictedFn(_) => match item.jir.decode_body_ephemeral() {
                Ok(Some(body)) => {
                    let semantic_hash = summary::semantic_hash(&body, interns);
                    physical.validate(&body, &interns.types, semantic_hash)
                }
                _ => return (evidence, Err(AbiReason::SummaryBodyUnavailable)),
            },
        }
    } else {
        let Some(summary_hash) = index.semantic_hash() else {
            return (evidence, Err(AbiReason::SummaryMissing));
        };
        match body_ref {
            crate::item::BodyRef::Decoded(body) => physical.validate_header(body, summary_hash),
            crate::item::BodyRef::EvictedFn(header) => {
                physical.validate_fn_header(header.item, summary_hash)
            }
        }
    };
    match validation {
        Ok(validated) => {
            evidence.mark_validated(validated);
            (evidence, Ok(validated))
        }
        Err(validation) => (evidence, Err(AbiReason::from_code(validation.code()))),
    }
}

/// Per-`TypeTable` lazy cache of whole-table scans (`u32` type and reference-pointee index),
/// shared across all functions in the partition originating from the same CGU/interns.
pub(super) struct CachedTypeTable<'a> {
    pub(super) interns: &'a crate::jir::interns::Interns,
    pub(super) table: &'a TypeTable,
    u32_ty: OnceLock<Option<TypeId>>,
    ref_pointees: OnceLock<LookupSet<TypeId>>,
    opt_direct_owned: OnceLock<OptDirectOwnedMap>,
}

impl<'a> CachedTypeTable<'a> {
    fn new(interns: &'a crate::jir::interns::Interns) -> Self {
        Self {
            interns,
            table: &interns.types,
            u32_ty: OnceLock::new(),
            ref_pointees: OnceLock::new(),
            opt_direct_owned: OnceLock::new(),
        }
    }

    #[inline]
    pub(super) fn u32_ty(&self) -> Option<TypeId> {
        *self.u32_ty.get_or_init(|| find_u32_type(self.table))
    }

    #[inline]
    pub(super) fn has_store_view_ty(&self, field: TypeId) -> bool {
        has_store_view_ty(self.table, field, || {
            self.ref_pointees
                .get_or_init(|| build_ref_pointees(self.table))
        })
    }

    #[inline]
    pub(super) fn opt_direct_owned_map(&self) -> &OptDirectOwnedMap {
        self.opt_direct_owned
            .get_or_init(|| build_opt_direct_owned_map(self.table))
    }
}

/// Pre-resolved function entry in canonical `BTreeMap<JsName, _>` order.
pub(super) struct FuncEntry<'a> {
    pub(super) name: &'a JsName,
    pub(super) func: Result<&'a Func, &'a Decline>,
    pub(super) item: Option<&'a LinkItem>,
    pub(super) table_idx: Option<usize>,
}

/// Partition-scoped O(1) index avoiding repeated `BTreeMap<JsName, LinkItem>` lookups into the
/// whole-program item table across `physical_summaries`, `scan_refs`, `potential_params`,
/// `candidates`, `solve`, and `zero_offset`.
pub(super) struct PartitionIndex<'a> {
    pub(super) entries: Vec<FuncEntry<'a>>,
    pub(super) tables: Vec<CachedTypeTable<'a>>,
    pub(super) item_to_entry: LookupMap<ItemId, usize>,
    pub(super) name_to_entry: LookupMap<&'a str, usize>,
}

impl<'a> PartitionIndex<'a> {
    fn build<F: Borrow<Func>>(
        table: &'a BTreeMap<JsName, LinkItem>,
        funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    ) -> Self {
        let mut entries = Vec::with_capacity(funcs.len());
        let mut tables: Vec<CachedTypeTable<'a>> = Vec::new();
        let mut table_key_to_idx: LookupMap<TypeTableKey<'a>, usize> = LookupMap::new();
        let mut item_to_entry: LookupMap<ItemId, usize> = LookupMap::with_capacity(funcs.len());
        let mut name_to_entry: LookupMap<&'a str, usize> = LookupMap::with_capacity(funcs.len());

        for (name, res) in funcs {
            let entry_idx = entries.len();
            let func = res.as_ref().map(Borrow::borrow);
            let item = table.get(name);
            let table_idx = item.and_then(|it| it.jir.interns()).map(|interns| {
                let key = TypeTableKey::of(&interns.types);
                *table_key_to_idx.entry(key).or_insert_with(|| {
                    let idx = tables.len();
                    tables.push(CachedTypeTable::new(interns));
                    idx
                })
            });
            if let Ok(f) = func {
                item_to_entry.insert(f.item, entry_idx);
            }
            name_to_entry.insert(name.as_str(), entry_idx);
            entries.push(FuncEntry {
                name,
                func,
                item,
                table_idx,
            });
        }
        Self {
            entries,
            tables,
            item_to_entry,
            name_to_entry,
        }
    }

    #[inline]
    pub(super) fn entry_types(&self, entry: &FuncEntry<'a>) -> Option<&'a TypeTable> {
        entry.table_idx.map(|i| self.tables[i].table)
    }

    #[inline]
    pub(super) fn entry_cached_table(&self, entry: &FuncEntry<'a>) -> Option<&CachedTypeTable<'a>> {
        entry.table_idx.map(|i| &self.tables[i])
    }
}

struct ProgramCallScan {
    non_call_named: BTreeSet<ItemId>,
    /// Caller indices into `PartitionIndex::entries`, automatically sorted and deduplicated in
    /// canonical `JsName` order because `entries` is ordered by `JsName`.
    callers: LookupMap<ItemId, Vec<usize>>,
    result_used: LookupSet<ItemId>,
    pinned_by_tracked_caller: BTreeSet<ItemId>,
    invoke_call_sites: LookupSet<ItemId>,
    ineligible: BTreeSet<ItemId>,
    /// Internal `#[track_caller]` items in scope whose trailing `$loc` parameter is provably
    /// dead independently of any other callee's `$loc` strip, so they can be stripped and
    /// flattened in place (including inside partition-local ThinLTO planning).
    dead_caller_loc: BTreeSet<ItemId>,
}

/// Plans the flat ABI while retaining the baseline signature of `excluded` items.
#[cfg(test)]
pub fn plan_excluding<F: Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    opts: &Opts,
    excluded: &BTreeSet<ItemId>,
) -> AbiPlan {
    plan_excluding_with_fat_str(table, funcs, opts, excluded, false, None, None)
}

/// Plans the flat ABI while retaining the baseline signature of `excluded` items and respecting
/// selective fat-slice `&str` promotion (`fat_str`), active native heap lowering (`heap`), and
/// committed opaque native types (`opaque_types`, e.g. native maps and their iterators).
#[cfg(test)]
pub fn plan_excluding_with_fat_str<F: Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    opts: &Opts,
    excluded: &BTreeSet<ItemId>,
    fat_str: bool,
    heap: Option<&crate::analysis::heap::HeapPlan>,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> AbiPlan {
    let op_policy = match heap {
        Some(heap) => InterceptedOpPolicy::from_heap(heap, fat_str),
        None => InterceptedOpPolicy::baseline().with_fat_str(fat_str),
    };
    AbiPlan::plan_with_effects(
        AbiPlan::input(table, funcs, opts, excluded, op_policy).with_opaque_types(opaque_types),
    )
}

/// Borrowed whole-program or partition-local inputs for flat-ABI planning.
pub(crate) struct AbiPlanInput<'a, F> {
    pub(crate) table: &'a BTreeMap<JsName, LinkItem>,
    pub(crate) funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub(crate) opts: &'a Opts,
    pub(crate) excluded: &'a BTreeSet<ItemId>,
    pub(crate) op_policy: InterceptedOpPolicy,
    pub(crate) opaque_types: Option<&'a BTreeSet<TypeId>>,
    pub(crate) precomputed_effects: Option<&'a Summaries>,
    pub(crate) host_str: bstr_abi::HostStrMask<'a>,
}

impl<'a, F> AbiPlanInput<'a, F> {
    pub(crate) fn with_opaque_types(mut self, opaque_types: Option<&'a BTreeSet<TypeId>>) -> Self {
        self.opaque_types = opaque_types;
        self
    }

    pub(crate) fn with_precomputed_effects(
        mut self,
        precomputed_effects: Option<&'a Summaries>,
    ) -> Self {
        self.precomputed_effects = precomputed_effects;
        self
    }

    pub(crate) fn with_host_str(mut self, host_str: bstr_abi::HostStrMask<'a>) -> Self {
        self.host_str = host_str;
        self
    }
}

/// Partition ownership and pre-allocated global spill/sentinel naming for
/// [`AbiPlan::plan_partition_local`].
pub(crate) struct PartitionAbiScope<'a> {
    pub(crate) partition_owned: &'a BTreeSet<JsName>,
    pub(crate) local_only_callees: &'a BTreeSet<JsName>,
    pub(crate) fixed_spill_prefix: &'a str,
    pub(crate) fixed_sentinel_err: &'a JsName,
}

enum PlanScope<'a> {
    WholeProgram,
    Partition {
        partition_owned: &'a BTreeSet<JsName>,
        local_only_callees: &'a BTreeSet<JsName>,
        fixed_spill_prefix: &'a str,
        fixed_sentinel_err: &'a JsName,
    },
}

impl AbiPlan {
    /// Builds baseline [`AbiPlanInput`] with optional opaque types, precomputed effects, and
    /// `HostStrMask` defaulted to empty/none.
    pub(crate) fn input<'a, F>(
        table: &'a BTreeMap<JsName, LinkItem>,
        funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
        opts: &'a Opts,
        excluded: &'a BTreeSet<ItemId>,
        op_policy: InterceptedOpPolicy,
    ) -> AbiPlanInput<'a, F> {
        AbiPlanInput {
            table,
            funcs,
            opts,
            excluded,
            op_policy,
            opaque_types: None,
            precomputed_effects: None,
            host_str: bstr_abi::HostStrMask::None,
        }
    }

    /// Builds a [`PartitionAbiScope`] for [`AbiPlan::plan_partition_local`].
    pub(crate) fn partition_scope<'a>(
        partition_owned: &'a BTreeSet<JsName>,
        local_only_callees: &'a BTreeSet<JsName>,
        fixed_spill_prefix: &'a str,
        fixed_sentinel_err: &'a JsName,
    ) -> PartitionAbiScope<'a> {
        PartitionAbiScope {
            partition_owned,
            local_only_callees,
            fixed_spill_prefix,
            fixed_sentinel_err,
        }
    }

    /// Plans the flat ABI, reusing precomputed whole-program `effects` summaries from Phase O when
    /// available instead of recomputing callgraph + effects from scratch.
    pub(crate) fn plan_with_effects<F: Borrow<Func> + Sync>(input: AbiPlanInput<'_, F>) -> AbiPlan {
        Self::plan_core(input, PlanScope::WholeProgram, false).0
    }

    pub(crate) fn plan_partition_local<F: Borrow<Func> + Sync>(
        input: AbiPlanInput<'_, F>,
        partition: PartitionAbiScope<'_>,
    ) -> AbiPlan {
        Self::plan_partition_local_with_meta(input, partition).candidate
    }

    /// Like [`Self::plan_partition_local`], also returning exact per-item scan hashes,
    /// local-caller/address-taken flags, and ABI-sensitive candidate sets for incremental
    /// [`crate::daemon::PartitionAbiMemCache`] reuse.
    pub(crate) fn plan_partition_local_with_meta<F: Borrow<Func> + Sync>(
        input: AbiPlanInput<'_, F>,
        partition: PartitionAbiScope<'_>,
    ) -> PartitionAbiPlanMeta {
        let AbiPlanInput {
            table,
            funcs: part_funcs,
            opts,
            excluded,
            op_policy,
            opaque_types,
            precomputed_effects,
            host_str,
        } = input;
        let PartitionAbiScope {
            partition_owned,
            local_only_callees,
            fixed_spill_prefix,
            fixed_sentinel_err,
        } = partition;
        if !crate::opt::pass_config::PassConfig::from_opts(opts).flat_abi() {
            return PartitionAbiPlanMeta::default();
        }
        let mut effective_excluded = excluded.clone();
        let mut owned_funcs: BTreeMap<JsName, Result<&Func, Decline>> = BTreeMap::new();
        for (name, res) in part_funcs {
            if partition_owned.contains(name) {
                owned_funcs.insert(
                    name.clone(),
                    res.as_ref().map(Borrow::borrow).map_err(Clone::clone),
                );
            } else if let Ok(func) = res {
                effective_excluded.insert(func.borrow().item);
            }
        }
        let (candidate, meta) = Self::plan_core(
            AbiPlanInput {
                table,
                funcs: &owned_funcs,
                opts,
                excluded: &effective_excluded,
                op_policy,
                opaque_types,
                precomputed_effects,
                host_str,
            },
            PlanScope::Partition {
                partition_owned,
                local_only_callees,
                fixed_spill_prefix,
                fixed_sentinel_err,
            },
            true,
        );
        let mut out = meta.unwrap_or_default();
        out.candidate = candidate;
        out
    }

    fn plan_core<F: Borrow<Func> + Sync>(
        input: AbiPlanInput<'_, F>,
        scope: PlanScope<'_>,
        capture_meta: bool,
    ) -> (AbiPlan, Option<PartitionAbiPlanMeta>) {
        let AbiPlanInput {
            table,
            funcs,
            opts,
            excluded,
            op_policy,
            opaque_types,
            precomputed_effects,
            host_str,
        } = input;
        if !crate::opt::pass_config::PassConfig::from_opts(opts).flat_abi() {
            return (
                AbiPlan::default(),
                capture_meta.then(PartitionAbiPlanMeta::default),
            );
        }
        let mut plan = PlannedAbi::default();
        let optimized = opts.is_optimized();
        let chunked = crate::link::is_chunked(opts, table);
        let allow_sentinel = optimized && !chunked;
        let index = PartitionIndex::build(table, funcs);

        let potential_params = crate::profile::time("abi_flat.potential_params", || {
            build_potential_params(&index, opaque_types, op_policy.native_rc())
        });
        crate::profile::time("abi_flat.physical_summaries", || {
            record_physical_summaries(
                &index,
                &potential_params,
                allow_sentinel,
                op_policy,
                opaque_types,
                &mut plan,
            );
        });
        let mut effective_excluded = excluded.clone();
        let mut scan_meta: Option<
            BTreeMap<JsName, (mires_object::jir::hash::Hash128, Vec<ItemId>)>,
        > = capture_meta.then(BTreeMap::new);
        let call_scan = crate::profile::time("abi_flat.scan_refs", || {
            scan_program_refs_and_callers(
                table,
                funcs,
                &index,
                opts,
                chunked,
                &mut effective_excluded,
                &mut plan,
                &scope,
                scan_meta.as_mut(),
            )
        });
        let owned_effects;
        let effects = match precomputed_effects {
            Some(summaries) => summaries,
            None => {
                owned_effects = match scope {
                    PlanScope::WholeProgram => compute_program_effects(table, funcs),
                    PlanScope::Partition { .. } => compute_partition_effects(table, funcs),
                };
                &owned_effects
            }
        };

        let mut candidates = crate::profile::time("abi_flat.candidates", || {
            let caller_indices: Vec<OnceLock<CallerResultIndex>> =
                (0..index.entries.len()).map(|_| OnceLock::new()).collect();
            build_candidates(
                &CandidateBuildCx {
                    index: &index,
                    caller_indices: &caller_indices,
                    opts,
                    chunked,
                    excluded: &effective_excluded,
                    allow_sentinel,
                    op_policy,
                    opaque_types,
                    call_scan: &call_scan,
                    potential_params: &potential_params,
                    effects,
                },
                &mut plan,
            )
        });
        let mut pool = crate::profile::time("abi_flat.solve", || {
            prune_isolated_tagged(&mut candidates, optimized);

            let flat = solve_params_and_written_masks(
                &index,
                &call_scan.callers,
                &call_scan.invoke_call_sites,
                effects,
                opaque_types,
                &mut candidates,
            );
            let mut pool = match scope {
                PlanScope::WholeProgram => NamePool::from_table(table),
                PlanScope::Partition {
                    partition_owned,
                    fixed_sentinel_err,
                    ..
                } => partition_name_pool(table, &index, partition_owned, fixed_sentinel_err),
            };
            materialize_flat_candidates(
                &index,
                candidates,
                &flat,
                &call_scan.callers,
                &call_scan.result_used,
                &call_scan.dead_caller_loc,
                &mut pool,
                &mut plan,
            );
            pool
        });

        // Specialize before finalizing names so clones inherit direct-call retargets.
        let bstr_abi_active = crate::opt::pass_config::PassConfig::from_opts(opts).bstr_abi()
            && optimized
            && !op_policy.fat_str()
            && !matches!(host_str, bstr_abi::HostStrMask::WholeProgram)
            && !chunked;
        if crate::opt::pass_config::PassConfig::from_opts(opts).bstr_abi() {
            crate::profile::time("abi_flat.bstr_abi", || {
                bstr_abi::augment_plan(
                    BstrAugmentCx {
                        table,
                        funcs,
                        opts,
                        excluded: &effective_excluded,
                        ineligible: &call_scan.ineligible,
                        pinned_by_tracked_caller: &call_scan.pinned_by_tracked_caller,
                        fat_str: op_policy.fat_str(),
                        host_str,
                    },
                    &mut pool,
                    &mut plan,
                );
            });
        }

        // Phase 3C: Whole-program zero-offset slice specialization (`off === 0`) when optimized.
        let zero_offset_state = if optimized {
            crate::profile::time("abi_flat.zero_offset", || {
                specialize_zero_offset_slices(
                    ZeroOffsetContext {
                        index: &index,
                        funcs,
                        excluded: &effective_excluded,
                        non_call_named: &call_scan.non_call_named,
                        ineligible: &call_scan.ineligible,
                        pinned_by_tracked_caller: &call_scan.pinned_by_tracked_caller,
                        native_vec_enabled: op_policy.all_global_vecs_are_native(),
                        layout: if chunked {
                            ZeroOffsetLayoutMode::Chunked
                        } else {
                            ZeroOffsetLayoutMode::SingleChunk {
                                slice_pooling_possible:
                                    crate::opt::pass_config::PassConfig::from_opts(opts)
                                        .hoist_consts(),
                                allow_mixed_clones: matches!(
                                    opts.profile(),
                                    Some(crate::opts::Profile::ReleaseSpeed)
                                ),
                            }
                        },
                    },
                    &mut pool,
                    &mut plan,
                    capture_meta,
                )
            })
        } else {
            None
        };

        let finalized = crate::profile::time("abi_flat.finalize", || match scope {
            PlanScope::WholeProgram => plan.finalize_generated_names(&mut pool),
            PlanScope::Partition {
                fixed_spill_prefix,
                fixed_sentinel_err,
                ..
            } => plan.finalize_with_fixed_names(fixed_spill_prefix, fixed_sentinel_err),
        });
        let finalized = if finalized.is_empty() {
            finalized
        } else {
            crate::profile::time("abi_flat.verify_isolate", || {
                finalized.prune_unverifiable_items(table, funcs)
            })
        };

        let meta = capture_meta.then(|| {
            build_partition_abi_plan_meta(
                table,
                &index,
                &potential_params,
                &call_scan,
                &finalized,
                allow_sentinel,
                optimized,
                bstr_abi_active,
                op_policy,
                opaque_types,
                scan_meta.unwrap_or_default(),
                zero_offset_state,
            )
        });
        (finalized, meta)
    }
}

/// Compact partition-level verification data enabling O(|changed|) incremental ABI reuse even when
/// edited functions are callers of flattened callees (not themselves flattened targets/clones or
/// site-retargeted callers).
#[derive(Clone, Debug, Default)]
pub(crate) struct PartitionAbiCallerCheck {
    /// Items that were `bstr_abi` candidates when `bstr_abi` ran (fail closed if an edited caller
    /// calls any of these).
    pub(crate) bstr_candidate_item_ids: BTreeSet<ItemId>,
    /// Potential flat params map consulted by `caller_accepts_result` (`field_only_value_indexed`
    /// / `slice_only_value_indexed`).
    pub(crate) potential_params: BTreeMap<ItemId, Vec<Option<FlatParam>>>,
    /// Candidate callees' evaluated `FlatResult` shapes (`(callee_name, shapes)`).
    pub(crate) potential_results: BTreeMap<ItemId, (JsName, Vec<FlatResult>)>,
    /// Candidate callees' `&mut Struct` (`ParamAccess::MutRef`) param shapes (`(callee_name, shapes)`)
    /// checked against edited callers' `TypeTable::has_store_view_ty`.
    pub(crate) mut_ref_shapes: BTreeMap<ItemId, (JsName, Vec<FlatParam>)>,
    /// Snapshot of `specialize_zero_offset_slices` GFP and mixed-clone state (when active).
    pub(crate) zero_offset_state: Option<super::zero_offset::ZeroOffsetSnapshotState>,
}

/// Pre-screening sensitivity and per-item scan metadata produced alongside a partition-local
/// [`AbiPlan`] for O(|changed|) incremental [`crate::daemon::PartitionAbiMemCache`] reuse.
#[derive(Default)]
pub(crate) struct PartitionAbiPlanMeta {
    pub(crate) candidate: AbiPlan,
    /// Owned items that are flattened targets, clone sources, ABI candidates, `SliceSort*`,
    /// `bstr_abi` candidates, or `site_retargeted_callers` (editing any of these fails closed).
    pub(crate) planned_or_candidate_names: BTreeSet<JsName>,
    /// `ItemId`s of every item in `planned_or_candidate_names` (plus uncalled candidates).
    pub(crate) planned_or_candidate_item_ids: BTreeSet<ItemId>,
    pub(crate) item_scan_facts: BTreeMap<JsName, (mires_object::jir::hash::Hash128, Vec<ItemId>)>,
    /// Per-caller digest of `caller_accepts_result` + `MutRef` `store_view_ty` checks for
    /// non-candidate items calling at least one item in `potential_results` or `mut_ref_shapes`.
    pub(crate) caller_result_hashes: BTreeMap<JsName, mires_object::jir::hash::Hash128>,
    pub(crate) caller_check: PartitionAbiCallerCheck,
}

fn hash_item_id_into(hasher: &mut mires_object::jir::hash::Hasher128, id: ItemId) {
    hasher.write(&id.definition.crate_id.to_le_bytes());
    hasher.write(&id.definition.local_hash.to_le_bytes());
    hasher.write(&id.instantiation.to_le_bytes());
}

fn hash_sorted_item_ids(hasher: &mut mires_object::jir::hash::Hasher128, ids: &[ItemId]) {
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    hasher.write(&(sorted.len() as u64).to_le_bytes());
    for id in sorted {
        hash_item_id_into(hasher, id);
    }
}

fn hash_func_scan_result(res: &FuncScanResult) -> mires_object::jir::hash::Hash128 {
    let mut hasher = mires_object::jir::hash::Hasher128::new();
    hasher.write(b"mires.abi_flat.scan.v3\0");
    let loc_tag = match res.caller_loc {
        CallerLocScan::NotTracked => 0u8,
        CallerLocScan::Live => 1u8,
        CallerLocScan::DeadCandidate => 2u8,
    };
    hasher.write(&[loc_tag]);
    hash_sorted_item_ids(&mut hasher, &res.named);
    hash_sorted_item_ids(&mut hasher, &res.dropped);
    hash_sorted_item_ids(&mut hasher, &res.callees);
    hash_sorted_item_ids(&mut hasher, &res.excluded);
    hash_sorted_item_ids(&mut hasher, &res.result_used);
    hash_sorted_item_ids(&mut hasher, &res.invoke_call_sites);
    hash_sorted_item_ids(&mut hasher, &res.unmodeled_refs);
    hash_sorted_item_ids(&mut hasher, &res.direct_loc_forward_callees);
    hasher.finish()
}

/// Returns `true` iff `ty` (after peeling) is a slice/str/byte-slice or reference/pointer to one,
/// or a `String`/`Vec<u8>` whose return could feed `zero_offset` or `bstr_abi` callers.
fn type_may_feed_slice_or_bstr_caller(types: &TypeTable, ty: TypeId) -> bool {
    let peeled = types.peeled(ty);
    let Some(desc) = types.get(peeled) else {
        return false;
    };
    if matches!(
        desc.candidate(),
        RepresentationCandidate::String | RepresentationCandidate::Vec
    ) {
        return true;
    }
    match &desc.kind {
        TypeKind::Slice(_) | TypeKind::Str => true,
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            let pt = types.peeled(*pointee);
            matches!(
                types.get(pt).map(|d| &d.kind),
                Some(TypeKind::Slice(_) | TypeKind::Str)
            )
        }
        _ => false,
    }
}

/// Checks whether a single owned function `func` has any flat/slice/byte-slice parameter, flat
/// or by-value-ref result, or slice/str/Vec param/return that could make it an `abi_flat` /
/// `bstr_abi` / `zero_offset` candidate, whether it qualifies as `aggregate` for
/// `record_physical_summaries`, and whether its returns satisfy `returns_baseline`.
pub(crate) fn classify_single_item_abi_candidacy(
    item: Option<&LinkItem>,
    func: &Func,
    interns: &crate::jir::interns::Interns,
    allow_sentinel: bool,
    allow_by_value_ref: bool,
    op_policy: InterceptedOpPolicy,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> (bool, bool, bool) {
    let types = &interns.types;
    let u32_ty = find_u32_type(types);
    let mut has_flat_or_slice_param = false;
    let mut has_bstr_or_slice_param = false;
    for &param in func.params() {
        let def = func.values[param];
        let ty = def.ty;
        if slice_param_with_u32(func, types, param, ty, opaque_types, || u32_ty).is_some()
            || plan_flat_param_with_opaque_and_opt(
                Some(func),
                types,
                Some(interns),
                ty,
                true,
                opaque_types,
                None,
                op_policy.native_rc(),
            )
            .is_some()
        {
            has_flat_or_slice_param = true;
        }
        if crate::lower::js::byte_view_analysis::is_immutable_byte_slice_pub(types, ty)
            || type_may_feed_slice_or_bstr_caller(types, ty)
        {
            has_bstr_or_slice_param = true;
        }
    }
    let item_intercepted_standard = matches!(
        item.and_then(|it| it.jir.semantic()),
        Some(BodySemantic::Standard(op)) if op_policy.is_intercepted_call_site(op)
    );
    let allow_sent = allow_sentinel && !item_intercepted_standard;
    let allow_bvr = allow_by_value_ref && !item_intercepted_standard;
    let has_flat_result = flat_result_with_opaque(types, func.sig.result, allow_sent, opaque_types)
        .is_some()
        || (allow_bvr
            && (by_value_opt_ref_result_shape(types, Some(interns), func.sig.result).is_some()
                || by_value_ref_result_shape(types, Some(interns), func.sig.result).is_some()));
    let has_slice_or_bstr_ret = type_may_feed_slice_or_bstr_caller(types, func.sig.result);
    let aggregate_body = item
        .and_then(|it| it.jir.summary())
        .is_some_and(|summary| summary.class().contains(ItemClass::AGGREGATE));
    let is_decision_aggregate = aggregate_body || has_flat_or_slice_param || has_flat_result;
    let is_candidate = has_flat_or_slice_param
        || has_flat_result
        || has_bstr_or_slice_param
        || has_slice_or_bstr_ret;
    let ret_baseline = returns_baseline(func, func.sig.result);
    (is_candidate, is_decision_aggregate, ret_baseline)
}

/// Scans a single owned function using the exact `scan_one_func` logic of `AbiPlan::plan_core`,
/// returning `(scan_facts_hash, sorted_deduped_direct_callees)`.
pub(crate) fn scan_single_item_abi_facts(
    name: &JsName,
    item: Option<&LinkItem>,
    func: &Func,
    interns: Option<&crate::jir::interns::Interns>,
    by_name: &LookupMap<&str, ItemId>,
) -> (mires_object::jir::hash::Hash128, Vec<ItemId>) {
    let entry = FuncEntry {
        name,
        item,
        func: Ok(func),
        table_idx: None,
    };
    let mut res = scan_one_func(&entry, func, interns, by_name);
    let hash = hash_func_scan_result(&res);
    res.callees.sort_unstable();
    res.callees.dedup();
    (hash, res.callees)
}

fn hash_caller_result_status(
    hasher: &mut mires_object::jir::hash::Hasher128,
    status: &CallerResultStatus,
) {
    match status {
        CallerResultStatus::Incompatible => hasher.write(&[0]),
        CallerResultStatus::Escaping => hasher.write(&[1]),
        CallerResultStatus::Unboxed(use_) => {
            hasher.write(&[2, u8::from(use_.read), u8::from(use_.hot_forward)]);
            hasher.write(&use_.forward_sites.to_le_bytes());
            hasher.write(&(use_.forwards.len() as u64).to_le_bytes());
            for &(item, pos) in &use_.forwards {
                hash_item_id_into(hasher, item);
                hasher.write(&(pos as u64).to_le_bytes());
            }
        }
    }
}

/// Computes the exact caller-only `caller_accepts_result` + `MutRef` `store_view_ty` verification
/// digest for one caller function against `caller_check`, returning `None` when the caller invokes
/// no item in `potential_results` or `mut_ref_shapes`.
#[expect(
    clippy::too_many_arguments,
    reason = "verifies exact caller-side flat-result and MutRef TypeTable agreement in O(|caller|)"
)]
pub(crate) fn compute_single_caller_result_profile_hash(
    table: &BTreeMap<JsName, LinkItem>,
    caller_item: Option<&LinkItem>,
    func: &Func,
    interns: &crate::jir::interns::Interns,
    allow_sentinel: bool,
    opaque_types: Option<&BTreeSet<TypeId>>,
    direct_callees: &[ItemId],
    caller_check: &PartitionAbiCallerCheck,
) -> Option<mires_object::jir::hash::Hash128> {
    let mut relevant_results: Vec<ItemId> = direct_callees
        .iter()
        .copied()
        .filter(|id| caller_check.potential_results.contains_key(id))
        .collect();
    let mut relevant_mut_refs: Vec<ItemId> = direct_callees
        .iter()
        .copied()
        .filter(|id| caller_check.mut_ref_shapes.contains_key(id))
        .collect();
    if relevant_results.is_empty() && relevant_mut_refs.is_empty() {
        return None;
    }
    relevant_results.sort_unstable();
    relevant_results.dedup();
    relevant_mut_refs.sort_unstable();
    relevant_mut_refs.dedup();

    let mut hasher = mires_object::jir::hash::Hasher128::new();
    hasher.write(b"mires.abi_flat.caller_profile.v1\0");

    if !relevant_results.is_empty() {
        let caller_index = CallerResultIndex::build(func);
        let mut pot_lookup: LookupMap<ItemId, Vec<Option<FlatParam>>> =
            LookupMap::with_capacity(caller_check.potential_params.len());
        for (&id, params) in &caller_check.potential_params {
            pot_lookup.insert(id, params.clone());
        }
        hasher.write(&(relevant_results.len() as u64).to_le_bytes());
        for callee_id in relevant_results {
            hash_item_id_into(&mut hasher, callee_id);
            let (callee_name, shapes) = &caller_check.potential_results[&callee_id];
            let same_table = table
                .get(callee_name)
                .and_then(|it| it.jir.interns())
                .is_some_and(|ci| std::ptr::eq(ci, interns));
            hasher.write(&(shapes.len() as u64).to_le_bytes());
            for shape in shapes {
                let status = if !same_table
                    && !caller_result_shape_agrees(
                        &interns.types,
                        Some(interns),
                        shape,
                        opaque_types,
                    ) {
                    CallerResultStatus::Incompatible
                } else {
                    caller_accepts_result_core(
                        caller_item,
                        func,
                        &interns.types,
                        &caller_index,
                        callee_id,
                        shape,
                        allow_sentinel,
                        &pot_lookup,
                    )
                };
                hash_caller_result_status(&mut hasher, &status);
            }
        }
    } else {
        hasher.write(&0u64.to_le_bytes());
    }

    if !relevant_mut_refs.is_empty() {
        let cached_tt = CachedTypeTable::new(interns);
        hasher.write(&(relevant_mut_refs.len() as u64).to_le_bytes());
        for callee_id in relevant_mut_refs {
            hash_item_id_into(&mut hasher, callee_id);
            let (callee_name, shapes) = &caller_check.mut_ref_shapes[&callee_id];
            let same_table = table
                .get(callee_name)
                .and_then(|it| it.jir.interns())
                .is_some_and(|ci| std::ptr::eq(ci, interns));
            hasher.write(&(shapes.len() as u64).to_le_bytes());
            for shape in shapes {
                let ok = shape_agrees_with_ref_check(
                    cached_tt.table,
                    shape,
                    true,
                    opaque_types,
                    same_table,
                    |field| cached_tt.has_store_view_ty(field),
                );
                hasher.write(&[u8::from(ok)]);
            }
        }
    } else {
        hasher.write(&0u64.to_le_bytes());
    }

    Some(hasher.finish())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper assembling pre-screening ABI sensitivity and caller-check metadata from plan_core state"
)]
fn build_partition_abi_plan_meta(
    table: &BTreeMap<JsName, LinkItem>,
    index: &PartitionIndex<'_>,
    potential_params: &LookupMap<ItemId, Vec<Option<FlatParam>>>,
    call_scan: &ProgramCallScan,
    candidate: &AbiPlan,
    allow_sentinel: bool,
    allow_by_value_ref: bool,
    bstr_abi_active: bool,
    op_policy: InterceptedOpPolicy,
    opaque_types: Option<&BTreeSet<TypeId>>,
    item_scan_facts: BTreeMap<JsName, (mires_object::jir::hash::Hash128, Vec<ItemId>)>,
    zero_offset_state: Option<super::zero_offset::ZeroOffsetSnapshotState>,
) -> PartitionAbiPlanMeta {
    let mut planned_or_candidate_names: BTreeSet<JsName> = BTreeSet::new();
    let mut planned_or_candidate_item_ids: BTreeSet<ItemId> = BTreeSet::new();
    let mut bstr_candidate_item_ids: BTreeSet<ItemId> = BTreeSet::new();
    let mut potential_results: BTreeMap<ItemId, (JsName, Vec<FlatResult>)> = BTreeMap::new();
    let mut mut_ref_shapes: BTreeMap<ItemId, (JsName, Vec<FlatParam>)> = BTreeMap::new();

    // Targets, clone sources, and callers with per-op `(RBlockId, usize)` site retargets fail
    // closed when edited. Callers with only whole-callee direct calls / `call_retargets` are
    // verified incrementally instead.
    for name in candidate.target_names() {
        planned_or_candidate_names.insert(name.clone());
    }
    for source in candidate.clones().values() {
        planned_or_candidate_names.insert(source.clone());
    }
    for caller in candidate.site_retargeted_callers() {
        planned_or_candidate_names.insert(caller.clone());
    }

    for entry in &index.entries {
        let Ok(func) = entry.func else {
            continue;
        };
        let has_local_caller = call_scan
            .callers
            .get(&func.item)
            .is_some_and(|c| !c.is_empty());

        let in_planned = planned_or_candidate_names.contains(entry.name);
        let has_pot = potential_params.contains_key(&func.item);
        let semantic = entry.item.and_then(|it| it.jir.semantic());
        let is_slice_sort = matches!(
            semantic,
            Some(BodySemantic::Standard(
                StandardOperation::SliceSort | StandardOperation::SliceSortCmp
            ))
        );
        let is_bstr_cand = bstr_abi_active
            && entry.table_idx.is_some_and(|tidx| {
                let types = index.tables[tidx].table;
                func.params().iter().any(|&p| {
                    let def = func.values[p];
                    def.carrier == Carrier::Baseline
                        && crate::lower::js::byte_view_analysis::is_immutable_byte_slice_pub(
                            types, def.ty,
                        )
                })
            });
        if is_bstr_cand {
            bstr_candidate_item_ids.insert(func.item);
        }

        let is_cand = has_pot
            || entry.table_idx.is_some_and(|tidx| {
                classify_single_item_abi_candidacy(
                    entry.item,
                    func,
                    index.tables[tidx].interns,
                    allow_sentinel,
                    allow_by_value_ref,
                    op_policy,
                    opaque_types,
                )
                .0
            });
        // An uncalled item with `potential_params` whose `evaluate_initial_candidate` did NOT
        // immediately decline on `Exported`/`NonCallReference` ran `finalize_pending_candidate`
        // over its body, so editing its body can change its `AbiDecisionRecord` — keep sensitive.
        let uncalled_body_inspected = has_pot
            && !matches!(
                candidate.declined.get(entry.name),
                Some(Decline::Boundary(
                    BoundaryDecline::Exported | BoundaryDecline::NonCallReference
                ))
            );

        if in_planned
            || (is_cand && has_local_caller)
            || uncalled_body_inspected
            || is_slice_sort
            || is_bstr_cand
        {
            planned_or_candidate_names.insert(entry.name.clone());
            planned_or_candidate_item_ids.insert(func.item);
        } else if is_cand {
            planned_or_candidate_item_ids.insert(func.item);
        }

        // Capture candidate flat-result shapes evaluated by `evaluate_result_candidate` so edited
        // callers of this item can verify exact `CallerResultStatus` invariance.
        if has_local_caller && !is_slice_sort {
            if let Some(tidx) = entry.table_idx {
                let cached_tt = &index.tables[tidx];
                let item_intercepted_standard = matches!(
                    semantic,
                    Some(BodySemantic::Standard(op)) if op_policy.is_intercepted_call_site(op)
                );
                let allow_sent = allow_sentinel && !item_intercepted_standard;
                let allow_bvr = allow_by_value_ref && !item_intercepted_standard;
                let mut shapes = Vec::new();
                if allow_bvr {
                    if let Some(opt_shape) = by_value_opt_ref_result_shape(
                        cached_tt.table,
                        Some(cached_tt.interns),
                        func.sig.result,
                    ) {
                        shapes.push(FlatResult::by_value_opt_ref(func.sig.result, opt_shape));
                    }
                }
                if let Some(res_shape) = flat_result_with_opaque(
                    cached_tt.table,
                    func.sig.result,
                    allow_sent,
                    opaque_types,
                )
                .or_else(|| {
                    allow_bvr
                        .then(|| {
                            by_value_ref_result_shape(
                                cached_tt.table,
                                Some(cached_tt.interns),
                                func.sig.result,
                            )
                        })
                        .flatten()
                }) {
                    shapes.push(res_shape);
                }
                if !shapes.is_empty() {
                    potential_results.insert(func.item, (entry.name.clone(), shapes));
                }
            }
        }

        if let Some(pot_vec) = potential_params.get(&func.item) {
            let mut_refs: Vec<FlatParam> = pot_vec
                .iter()
                .flatten()
                .filter(|p| {
                    matches!(
                        p.kind,
                        FlatParamKind::Aggregate {
                            access: ParamAccess::MutRef { .. },
                            ..
                        }
                    )
                })
                .cloned()
                .collect();
            if !mut_refs.is_empty() {
                mut_ref_shapes.insert(func.item, (entry.name.clone(), mut_refs));
            }
        }
    }

    let mut pot_params_map: BTreeMap<ItemId, Vec<Option<FlatParam>>> = BTreeMap::new();
    for (&item, params) in potential_params.sorted_entries() {
        pot_params_map.insert(item, params.clone());
    }

    let caller_check = PartitionAbiCallerCheck {
        bstr_candidate_item_ids,
        potential_params: pot_params_map,
        potential_results,
        mut_ref_shapes,
        zero_offset_state,
    };

    // Precompute `caller_result_hashes` ONLY for non-candidate items calling at least one item in
    // `potential_results` or `mut_ref_shapes`.
    let mut caller_result_hashes: BTreeMap<JsName, mires_object::jir::hash::Hash128> =
        BTreeMap::new();
    if !caller_check.potential_results.is_empty() || !caller_check.mut_ref_shapes.is_empty() {
        for entry in &index.entries {
            if planned_or_candidate_names.contains(entry.name) {
                continue;
            }
            let (Ok(func), Some(tidx)) = (entry.func, entry.table_idx) else {
                continue;
            };
            let Some((_, callees)) = item_scan_facts.get(entry.name) else {
                continue;
            };
            if let Some(h) = compute_single_caller_result_profile_hash(
                table,
                entry.item,
                func,
                index.tables[tidx].interns,
                allow_sentinel,
                opaque_types,
                callees,
                &caller_check,
            ) {
                caller_result_hashes.insert(entry.name.clone(), h);
            }
        }
    }

    PartitionAbiPlanMeta {
        candidate: AbiPlan::default(),
        planned_or_candidate_names,
        planned_or_candidate_item_ids,
        item_scan_facts,
        caller_result_hashes,
        caller_check,
    }
}

fn infer_carrier_policy(func: &Func) -> CarrierPolicy {
    let mut policy = CarrierPolicy::BASELINE;
    for def in &func.values {
        policy = policy.with(def.carrier);
    }
    policy
}

fn sig_is_phase_c_only_no_spill(sig: &FlatSig) -> bool {
    if sig.derived_spill() != 0 {
        return false;
    }
    let has_any_shape = sig.params.iter().any(Option::is_some) || sig.result.is_some();
    if !has_any_shape {
        return false;
    }
    let params_phase_c_only = sig.params.iter().flatten().all(|p| {
        matches!(
            p.kind,
            FlatParamKind::Slice { .. }
                | FlatParamKind::ByteStr { .. }
                | FlatParamKind::I64Pair
                | FlatParamKind::Tagged(_)
                | FlatParamKind::Recursive(_)
        )
    });
    let result_phase_c_only = match &sig.result {
        None => true,
        Some(res) => matches!(
            res.kind,
            FlatResultKind::I64Pair
                | FlatResultKind::Slice { .. }
                | FlatResultKind::Tagged(_)
                | FlatResultKind::Recursive(_)
        ),
    };
    params_phase_c_only && result_phase_c_only
}

/// Whether `ty` is a direct, non-`UnsafeCell`, non-clone single-JS-value `HostHandle` /
/// `#[js_opaque]` host wrapper eligible for immutable `FlatParamKind::DirectRef { mutable: false }`
/// parameter flattening and cell unboxing.
pub(super) fn is_direct_host_handle_ty(
    table: &TypeTable,
    interns: Option<&crate::jir::interns::Interns>,
    ty: TypeId,
) -> bool {
    let Some(outer) = table.get(ty) else {
        return false;
    };
    if !outer.layout.is_sized()
        || outer.layout.is_zst()
        || outer.js.is_indirect
        || outer.js.needs_clone
        || outer.js.crosses_transparent_union
        || outer.abi() == NominalAbi::C
        || outer.js.pointer_form().is_some()
    {
        return false;
    }
    let peeled = table.peeled(ty);
    let Some(peeled_desc) = table.get(peeled) else {
        return false;
    };
    if !peeled_desc.layout.is_sized()
        || peeled_desc.layout.is_zst()
        || peeled_desc.js.is_indirect
        || peeled_desc.js.needs_clone
        || peeled_desc.js.crosses_transparent_union
        || peeled_desc.abi() == NominalAbi::C
        || peeled_desc.js.pointer_form().is_some()
    {
        return false;
    }
    let has_host_boundary = outer.boundary() == PinnedBoundary::Host
        || (outer.boundary() == PinnedBoundary::None
            && peeled_desc.boundary() == PinnedBoundary::Host);
    if !has_host_boundary {
        return false;
    }
    let is_host_handle_bk = |bk: BoundaryKind| {
        matches!(
            bk,
            BoundaryKind::Opaque
                | BoundaryKind::HostAny
                | BoundaryKind::JsObject
                | BoundaryKind::JsString
                | BoundaryKind::JsArray
                | BoundaryKind::JsUint8Array
                | BoundaryKind::JsFn
                | BoundaryKind::Promise
                | BoundaryKind::TypedPromise
                | BoundaryKind::HostBox
                | BoundaryKind::DisposableCallback
                | BoundaryKind::JsCallback
        )
    };
    let bk_ok = is_host_handle_bk(outer.boundary_kind())
        || (outer.boundary_kind() == BoundaryKind::None
            && is_host_handle_bk(peeled_desc.boundary_kind()));
    if !bk_ok {
        return false;
    }
    // Structurally verify no `UnsafeCell`, union, opaque extern, or non-handle interior fields.
    let mut seen: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = vec![ty];
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let Some(desc) = table.get(cur) else {
            return false;
        };
        if desc.js.crosses_transparent_union
            || interns
                .is_some_and(|ins| crate::analysis::heap::is_unsafe_cell_descriptor(desc, ins))
        {
            return false;
        }
        match &desc.kind {
            TypeKind::Integer { .. } | TypeKind::Bool | TypeKind::Char | TypeKind::Float(_) => {}
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if fields.is_empty() && desc.js.transparent.is_some() {
                    return false;
                }
                for field in fields {
                    if !table.is_zst(field.ty) {
                        stack.push(field.ty);
                    }
                }
            }
            TypeKind::Tuple(elems) => {
                for &elem in elems {
                    if !table.is_zst(elem) {
                        stack.push(elem);
                    }
                }
            }
            _ => return false,
        }
    }
    true
}

fn is_plan_flattenable_direct_ref(
    table: &TypeTable,
    interns: Option<&crate::jir::interns::Interns>,
    ty: TypeId,
    mutable: bool,
    opaque_types: Option<&BTreeSet<TypeId>>,
    allow_native_rc: bool,
) -> bool {
    if is_flattenable_direct_ref(table, ty, opaque_types) {
        return true;
    }
    if mutable {
        return false;
    }
    (allow_native_rc && find_direct_rc_ty(table, ty).is_some())
        || is_direct_host_handle_ty(table, interns, ty)
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors shapes::flat_param_with_opaque_and_opt with interns and native-Rc policy"
)]
fn plan_flat_param_with_opaque_and_opt(
    func: Option<&Func>,
    table: &TypeTable,
    interns: Option<&crate::jir::interns::Interns>,
    ty: TypeId,
    written: bool,
    opaque_types: Option<&BTreeSet<TypeId>>,
    opt_owned_map: Option<&OptDirectOwnedMap>,
    allow_native_rc: bool,
) -> Option<FlatParam> {
    if let Some(shape) =
        flat_param_with_opaque_and_opt(func, table, ty, written, opaque_types, opt_owned_map)
    {
        return Some(shape);
    }
    let unpeeled_desc = table.get(ty)?;
    let (
        TypeKind::Reference {
            pointee,
            mutable: false,
        },
        PinnedBoundary::None,
        None,
    ) = (
        &unpeeled_desc.kind,
        unpeeled_desc.boundary(),
        unpeeled_desc.js.transparent,
    )
    else {
        return None;
    };
    if unpeeled_desc.js.pointer_form() == Some(PointerForm::Slot)
        && is_plan_flattenable_direct_ref(
            table,
            interns,
            *pointee,
            false,
            opaque_types,
            allow_native_rc,
        )
    {
        Some(FlatParam::direct_ref(*pointee, false))
    } else {
        None
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors shapes::shape_agrees_with_ref_check with interns and native-Rc policy"
)]
fn plan_shape_agrees_with_ref_check(
    types: &TypeTable,
    interns: Option<&crate::jir::interns::Interns>,
    shape: &FlatParam,
    check_copy_back: bool,
    opaque_types: Option<&BTreeSet<TypeId>>,
    allow_native_rc: bool,
    same_table_as_callee: bool,
    check_store_view: impl FnMut(TypeId) -> bool,
) -> bool {
    if !same_table_as_callee {
        if let FlatParamKind::DirectRef { mutable } = shape.kind {
            return is_plan_flattenable_direct_ref(
                types,
                interns,
                shape.ty,
                mutable,
                opaque_types,
                allow_native_rc,
            );
        }
    }
    shape_agrees_with_ref_check(
        types,
        shape,
        check_copy_back,
        opaque_types,
        same_table_as_callee,
        check_store_view,
    )
}

fn synthesize_spill_register_item(name: JsName) -> LinkItem {
    let js = format!("\nlet {};\n", name.as_str());
    synthesized_static_item(name, js, "flat direct-call ABI spill register")
}

fn synthesize_sentinel_err_item(name: JsName) -> LinkItem {
    let js = format!("\nconst {} = {{}};\n", name.as_str());
    synthesized_static_item(name, js, "flat direct-call ABI sentinel error token")
}

fn partition_name_pool(
    table: &BTreeMap<JsName, LinkItem>,
    index: &PartitionIndex<'_>,
    partition_owned: &BTreeSet<JsName>,
    fixed_sentinel_err: &JsName,
) -> NamePool {
    let mut reserved: LookupSet<&str> = LookupSet::with_capacity(partition_owned.len() * 4 + 8);
    reserved.insert(fixed_sentinel_err.as_str());
    let mut clone_prefix = String::new();
    for name in partition_owned {
        let name_str = name.as_str();
        reserved.insert(name_str);
        let item = index
            .name_to_entry
            .get(name_str)
            .and_then(|&idx| index.entries[idx].item)
            .or_else(|| table.get(name));
        if let Some(item) = item {
            for referenced in &item.refs {
                reserved.insert(referenced.as_str());
            }
        }
        // Guard against any existing global item literally sharing `<owned>$n1*`.
        clone_prefix.clear();
        clone_prefix.push_str(name_str);
        clone_prefix.push_str("$n1");
        for (existing, _) in table.range::<str, _>((
            std::ops::Bound::Included(clone_prefix.as_str()),
            std::ops::Bound::Unbounded,
        )) {
            if !existing.as_str().starts_with(clone_prefix.as_str()) {
                break;
            }
            reserved.insert(existing.as_str());
        }
    }
    // Every key in `reserved` is distinct and inserted into an empty `NamePool`, so the resulting
    // `BTreeSet<String>` inside `NamePool` is independent of insertion order.
    let mut pool = NamePool::default();
    for name in reserved.into_sorted_vec() {
        let _ = pool.alloc_suffixed(name);
    }
    pool
}

fn named_by_unlowered_in_scope(
    table: &BTreeMap<JsName, LinkItem>,
    index: &PartitionIndex<'_>,
    partition_owned: &BTreeSet<JsName>,
    by_name: &LookupMap<&str, ItemId>,
) -> Vec<ItemId> {
    let mut named = Vec::new();
    for name in partition_owned {
        let item = if let Some(&entry_idx) = index.name_to_entry.get(name.as_str()) {
            if index.entries[entry_idx].func.is_ok() {
                continue;
            }
            index.entries[entry_idx].item
        } else {
            table.get(name)
        };
        let Some(item) = item else {
            continue;
        };
        for referenced in &item.refs {
            if let Some(&id) = by_name.get(referenced.as_str()) {
                named.push(id);
            }
        }
    }
    named
}

fn record_physical_summaries(
    index: &PartitionIndex<'_>,
    potential_params: &LookupMap<ItemId, Vec<Option<FlatParam>>>,
    allow_sentinel: bool,
    op_policy: InterceptedOpPolicy,
    opaque_types: Option<&BTreeSet<TypeId>>,
    plan: &mut PlannedAbi,
) {
    // `enum_repr::apply` already specialized `TypeTable` and `ConstTree` in Phase B1 without
    // regenerating the pre-repr `ItemSummary::physical` facts. Using `validate_header` keeps
    // `MIRES_WITNESS_CHECK=1` byte-identical to shipped builds instead of falsely disqualifying
    // `enum_repr`-mutated items from `abi_flat`.
    let full_verify = false;
    let eval_one = |entry: &FuncEntry<'_>| {
        let item = entry.item;
        let aggregate_body = item
            .and_then(|item| item.jir.summary())
            .is_some_and(|summary| summary.class().contains(ItemClass::AGGREGATE));
        let aggregate = aggregate_body
            || entry.func.ok().is_some_and(|func| {
                if potential_params.contains_key(&func.item) {
                    return true;
                }
                let Some(cached_table) = index.entry_cached_table(entry) else {
                    return false;
                };
                let types = cached_table.table;
                // `potential_params` already checked all `Carrier::Baseline` params; only check
                // non-baseline carrier params here so `aggregate` classification is 100% identical.
                if func.params().iter().any(|&param| {
                    let def = func.values[param];
                    if def.carrier == Carrier::Baseline {
                        return false;
                    }
                    slice_param_with_u32(func, types, param, def.ty, opaque_types, || {
                        cached_table.u32_ty()
                    })
                    .is_some()
                        || plan_flat_param_with_opaque_and_opt(
                            Some(func),
                            types,
                            Some(cached_table.interns),
                            def.ty,
                            true,
                            opaque_types,
                            Some(cached_table.opt_direct_owned_map()),
                            op_policy.native_rc(),
                        )
                        .is_some()
                }) {
                    return true;
                }
                let item_intercepted_standard = matches!(
                    item.and_then(|item| item.jir.semantic()),
                    Some(BodySemantic::Standard(op)) if op_policy.is_intercepted_call_site(op)
                );
                flat_result_with_opaque(
                    types,
                    func.sig.result,
                    allow_sentinel && !item_intercepted_standard,
                    opaque_types,
                )
                .is_some()
            });
        if !aggregate {
            return None;
        }
        let (evidence, validation) = physical_evidence_for_item(item, full_verify);
        let reason = match entry.func {
            Ok(_) => validation.err(),
            Err(decline) => Some(AbiReason::from_code(decline.code())),
        };
        Some((evidence, reason))
    };
    let evaluated = if index.entries.len() > 32 && crate::par::num_threads() > 1 {
        crate::par::map(&index.entries, eval_one)
    } else {
        index.entries.iter().map(eval_one).collect()
    };
    for (entry, result) in index.entries.iter().zip(evaluated) {
        let Some((evidence, reason)) = result else {
            continue;
        };
        plan.record_evidence(entry.name, evidence);
        match reason {
            None => {
                plan.consider_mut(entry.name, AbiReason::NoPhysicalShape);
            }
            Some(reason) => plan.record_reason(entry.name, reason),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CallerLocScan {
    /// Function does not take a trailing `$loc` parameter (`!func.sig.abi.caller_location`).
    NotTracked,
    /// Function takes `$loc` and uses it directly (or cannot be proved dead).
    Live,
    /// Function takes `$loc`, its trailing `$loc` parameter is unused, and it has no local
    /// `caller_location` / `Assert` / non-direct `Forward` uses (eligible if all
    /// `direct_loc_forward_callees` are already `!caller_location`).
    DeadCandidate,
}

struct FuncScanResult {
    named: Vec<ItemId>,
    dropped: Vec<ItemId>,
    callees: Vec<ItemId>,
    excluded: Vec<ItemId>,
    result_used: Vec<ItemId>,
    invoke_call_sites: Vec<ItemId>,
    unmodeled_refs: Vec<ItemId>,
    caller_loc: CallerLocScan,
    direct_loc_forward_callees: Vec<ItemId>,
}

fn func_last_param_is_unused(func: &Func) -> bool {
    let Some(&last_param) = func.params().last() else {
        return false;
    };
    !func.blocks.iter().any(|block| {
        let mut used = false;
        for op in block.all_ops() {
            op.kind.for_each_use(|v| {
                if v == last_param {
                    used = true;
                }
            });
            if used {
                return true;
            }
        }
        block.term.for_each_use(|v| {
            if v == last_param {
                used = true;
            }
        });
        used
    })
}

fn strip_unused_trailing_loc_param(func: &mut Func) -> bool {
    if !func.sig.abi.caller_location
        || func.sig.abi.spread.is_some()
        || func.params().len() != func.sig.arguments.len() + 1
        || usize::from(func.sig.abi.parameters) != func.params().len()
        || !func_last_param_is_unused(func)
    {
        return false;
    }
    let Some(removed) = func.params_mut().pop() else {
        return false;
    };
    func.sig.abi.parameters = func.sig.abi.parameters.saturating_sub(1);
    func.sig.abi.caller_location = false;
    let mut values = std::mem::take(&mut func.values).into_vec();
    values.remove(removed.0 as usize);
    func.values = values.into();
    let remap_val = |v: ValueId| {
        if v.0 > removed.0 {
            ValueId(v.0 - 1)
        } else {
            v
        }
    };
    for block in &mut func.blocks {
        for p in &mut block.params {
            *p = remap_val(*p);
        }
        for mut op in block.all_ops_mut() {
            if let Some(res) = op.result_mut() {
                *res = remap_val(*res);
            }
            op.visit_values_mut(|v| *v = remap_val(*v));
        }
        block.term.visit_values_mut(|v| *v = remap_val(*v));
    }
    true
}

/// Conservatively matches any standard panic lang item name that `OpKind::Assert` can resolve
/// implicitly via `names_lang_fn`, preventing partition-local `$loc` stripping from dropping `$loc`
/// on a panic helper reachable from another partition's `OpKind::Assert`.
fn is_panic_lang_fn_name(name: &str) -> bool {
    let Some((stem, hash)) = name.rsplit_once("$h") else {
        return false;
    };
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    let leaf = stem.rsplit('$').next().unwrap_or(stem);
    leaf.starts_with("panic_")
}

fn scan_tree_vec(tree: &ConstTree, named: &mut Vec<ItemId>) {
    match tree {
        ConstTree::Global {
            target: GlobalReference::Function(target),
            ..
        } => {
            named.push(target.item);
        }
        ConstTree::Aggregate(fields)
        | ConstTree::Slice(fields)
        | ConstTree::Variant { fields, .. }
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => {
            for field in fields {
                scan_tree_vec(field, named);
            }
        }
        ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
            scan_tree_vec(inner, named);
        }
        _ => {}
    }
}

fn scan_type_vec(
    ty: TypeId,
    table: &TypeTable,
    named: &mut Vec<ItemId>,
    non_fn_cache: &mut [Option<TypeId>; 32],
) {
    let slot = (ty.0 as usize) & 31;
    if non_fn_cache[slot] == Some(ty) {
        return;
    }
    let Some(desc) = table.get(ty) else {
        return;
    };
    let peeled_desc = if desc.js.peeled == ty {
        desc
    } else {
        let Some(peeled) = table.get(desc.js.peeled) else {
            return;
        };
        peeled
    };
    match &peeled_desc.kind {
        TypeKind::FnDef {
            instance: Some(instance),
            ..
        } => {
            named.push(instance.item);
        }
        TypeKind::Closure {
            fn_pointer_shim: Some(shim),
            ..
        } => {
            named.push(shim.item);
        }
        _ => {
            non_fn_cache[slot] = Some(ty);
        }
    }
}

fn scan_closure_type_vec(
    ty: TypeId,
    table: &TypeTable,
    named: &mut Vec<ItemId>,
    non_fn_cache: &mut [Option<TypeId>; 32],
) {
    let peeled = table.peeled(ty);
    let definition = match table.get(peeled).map(|descriptor| &descriptor.kind) {
        Some(TypeKind::Closure { def, .. } | TypeKind::FnDef { def, .. }) => *def,
        _ => return,
    };
    named.push(ItemId {
        definition,
        instantiation: peeled.0,
    });
    scan_type_vec(ty, table, named, non_fn_cache);
}

fn is_rc_intercepted_standard_op(op: StandardOperation) -> bool {
    op.is_native_rc_or_weak()
        || matches!(
            op,
            StandardOperation::RcNew
                | StandardOperation::RcClone
                | StandardOperation::RcDeref
                | StandardOperation::RcDrop
                | StandardOperation::RcFromVec
                | StandardOperation::RcFromSliceCopy
                | StandardOperation::RcFromBox
                | StandardOperation::RcFromStr
                | StandardOperation::RcFromString
                | StandardOperation::RcSameAlloc
                | StandardOperation::RcPtrEq
                | StandardOperation::RcStrongCount
                | StandardOperation::RcGetMut
                | StandardOperation::RcMakeMut
                | StandardOperation::RcTryUnwrap
        )
}

fn scan_one_func(
    entry: &FuncEntry<'_>,
    func: &Func,
    interns: Option<&crate::jir::interns::Interns>,
    by_name: &LookupMap<&str, ItemId>,
) -> FuncScanResult {
    use mires_object::jir::origin::CallerLocation;

    let types = interns.map(|ins| &ins.types);
    let mut named = Vec::new();
    let mut dropped = Vec::new();
    let mut callees = Vec::new();
    let mut excluded = Vec::new();
    let mut result_used = Vec::new();
    let mut invoke_call_sites = Vec::new();
    let mut direct_loc_forward_callees = Vec::new();
    let mut non_fn_cache: [Option<TypeId>; 32] = [None; 32];
    let caller_tracks = func.sig.abi.caller_location;
    let last_param_unused = caller_tracks
        && func.sig.abi.spread.is_none()
        && func.params().len() == func.sig.arguments.len() + 1
        && usize::from(func.sig.abi.parameters) == func.params().len()
        && func_last_param_is_unused(func);
    let mut self_uses_caller_loc = caller_tracks && interns.is_none();

    for block in &func.blocks {
        for (op_index, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::Const(tree) => scan_tree_vec(tree, &mut named),
                OpKind::Cast { from, .. } => {
                    if let Some(types) = types {
                        scan_type_vec(*from, types, &mut named, &mut non_fn_cache);
                    }
                }
                OpKind::Intrinsic {
                    name: iname,
                    fallback,
                    types: ty_args,
                    track_caller,
                    ..
                } => {
                    if let Some(fallback) = fallback {
                        named.push(fallback.item);
                    }
                    if caller_tracks
                        && !matches!(track_caller, CallerLocation::Site(_))
                        && interns.is_none_or(|ins| ins.str(*iname) == Some("caller_location"))
                    {
                        self_uses_caller_loc = true;
                    }
                    if let Some(types) = types {
                        for &ty in ty_args {
                            scan_type_vec(ty, types, &mut named, &mut non_fn_cache);
                        }
                    }
                }
                OpKind::Assert { track_caller, .. } => {
                    if caller_tracks && !matches!(track_caller, CallerLocation::Site(_)) {
                        self_uses_caller_loc = true;
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    dropped.push(target.item);
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic: CallSemantic::Host(payload),
                    track_caller,
                } => {
                    if caller_tracks && matches!(track_caller, CallerLocation::Forward) {
                        self_uses_caller_loc = true;
                    }
                    if let RCallee::Direct { item, .. } = callee {
                        named.push(*item);
                    }
                    for (_, helper) in payload.helpers() {
                        named.push(helper.item);
                    }
                    if let Some(types) = types {
                        for &arg in args {
                            scan_closure_type_vec(
                                func.values[arg].ty,
                                types,
                                &mut named,
                                &mut non_fn_cache,
                            );
                        }
                    }
                }
                OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    args,
                    semantic,
                    track_caller,
                } => {
                    // Backend `str_op` (e.g. `SliceStartsWithU8`, `StrStartsWith`) tags call sites
                    // with `CallSemantic::Standard(op)` without tagging the callee's `BodySemantic`.
                    // Exclude every unconditionally call-site-intercepted standard op (except
                    // `SliceSort`/`SliceSortCmp`, whose closure capture param `abi_flat` flattens)
                    // so `abi_flat` never reshapes a callee that `byte_view` and `bstr_ops` expect
                    // to intercept at the call site.
                    let is_intercepted_std_site = matches!(
                        semantic,
                        CallSemantic::Standard(op)
                            if crate::lower::semantic_ops::fmt_kernel::is_format_machinery(*op)
                                || is_rc_intercepted_standard_op(*op)
                                || crate::analysis::reach::InterceptedOpPolicy::is_unconditionally_intercepted_call_site(*op)
                    );
                    let has_non_baseline_arg = args.iter().any(|&arg| {
                        func.values
                            .get(arg)
                            .is_some_and(|def| def.carrier != Carrier::Baseline)
                    });
                    if is_intercepted_std_site || has_non_baseline_arg {
                        excluded.push(*item);
                    }
                    if caller_tracks
                        && matches!(track_caller, CallerLocation::Forward | CallerLocation::None)
                    {
                        direct_loc_forward_callees.push(*item);
                    }
                    callees.push(*item);
                    if op.result.is_some() {
                        result_used.push(*item);
                    }
                    if block.is_invoke_op(op_index) {
                        invoke_call_sites.push(*item);
                    }
                }
                OpKind::Call { track_caller, .. }
                    if caller_tracks && matches!(track_caller, CallerLocation::Forward) =>
                {
                    self_uses_caller_loc = true;
                }
                _ => {}
            }
        }
    }

    callees.sort_unstable();
    callees.dedup();
    direct_loc_forward_callees.sort_unstable();
    direct_loc_forward_callees.dedup();

    // A summary reference without a matching direct call may depend on the original ABI.
    let mut unmodeled_refs = Vec::new();
    if let Some(item) = entry.item {
        for referenced in &item.refs {
            let Some(&id) = by_name.get(referenced.as_str()) else {
                continue;
            };
            if callees.binary_search(&id).is_err() {
                unmodeled_refs.push(id);
            }
        }
    }

    let caller_loc = if !caller_tracks {
        CallerLocScan::NotTracked
    } else if last_param_unused && !self_uses_caller_loc {
        CallerLocScan::DeadCandidate
    } else {
        CallerLocScan::Live
    };

    FuncScanResult {
        named,
        dropped,
        callees,
        excluded,
        result_used,
        invoke_call_sites,
        unmodeled_refs,
        caller_loc,
        direct_loc_forward_callees,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "program/partition reference and caller-location scan shared by whole-program and ThinLTO planning"
)]
fn scan_program_refs_and_callers<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    index: &PartitionIndex<'_>,
    opts: &Opts,
    chunked: bool,
    excluded: &mut BTreeSet<ItemId>,
    plan: &mut PlannedAbi,
    scope: &PlanScope<'_>,
    mut scan_meta: Option<&mut BTreeMap<JsName, (mires_object::jir::hash::Hash128, Vec<ItemId>)>>,
) -> ProgramCallScan {
    let lowered_entries: Vec<(usize, &Func)> = index
        .entries
        .iter()
        .enumerate()
        .filter_map(|(i, e)| Some((i, e.func.ok()?)))
        .collect();
    let mut by_name: LookupMap<&str, ItemId> = LookupMap::with_capacity(lowered_entries.len());
    for &(entry_idx, func) in &lowered_entries {
        by_name.insert(index.entries[entry_idx].name.as_str(), func.item);
    }

    let mut non_call_named: BTreeSet<ItemId> = BTreeSet::new();
    match scope {
        PlanScope::WholeProgram => {
            let btree_by_name: BTreeMap<&str, ItemId> = by_name
                .sorted_entries()
                .into_iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            non_call_named.extend(refs::named_by_unlowered(table, funcs, &btree_by_name));
        }
        PlanScope::Partition {
            partition_owned,
            local_only_callees,
            ..
        } => {
            non_call_named.extend(named_by_unlowered_in_scope(
                table,
                index,
                partition_owned,
                &by_name,
            ));
            // External partitions call non-local owned items via baseline ABI, so they must keep
            // their canonical bodies and may only receive partition-private flat clones.
            for &(entry_idx, func) in &lowered_entries {
                if !local_only_callees.contains(index.entries[entry_idx].name) {
                    non_call_named.insert(func.item);
                }
            }
        }
    }

    let per_func = if lowered_entries.len() > 32 && crate::par::num_threads() > 1 {
        crate::par::map(&lowered_entries, |&(entry_idx, func)| {
            let entry = &index.entries[entry_idx];
            let interns = index.entry_cached_table(entry).map(|t| t.interns);
            scan_one_func(entry, func, interns, &by_name)
        })
    } else {
        lowered_entries
            .iter()
            .map(|&(entry_idx, func)| {
                let entry = &index.entries[entry_idx];
                let interns = index.entry_cached_table(entry).map(|t| t.interns);
                scan_one_func(entry, func, interns, &by_name)
            })
            .collect()
    };

    // Callees known to NOT take a trailing `$loc` (`!func.sig.abi.caller_location`) bypass
    // `callee_takes_caller_location`'s arity check in `call/mod.rs::caller_location_argument`,
    // so a `#[track_caller]` caller does not need to pin their ABI (unlocking `I64Pair` / flat
    // ABI for internal callees such as `hashbrown::RawTable::entry` called from `#[track_caller]`
    // framework APIs). Unknown/external callees and live `#[track_caller]` callees remain pinned.
    let non_tracked_callees: LookupSet<ItemId> = lowered_entries
        .iter()
        .filter_map(|&(_, func)| (!func.sig.abi.caller_location).then_some(func.item))
        .collect();
    let mut callers: LookupMap<ItemId, Vec<usize>> =
        LookupMap::with_capacity(lowered_entries.len());
    let mut dropped: Vec<ItemId> = Vec::new();
    let mut result_used: LookupSet<ItemId> = LookupSet::new();
    let mut invoke_call_sites: LookupSet<ItemId> = LookupSet::new();
    let mut unmodeled_refs: Vec<ItemId> = Vec::new();
    let mut tracked_caller_callees: Vec<Vec<ItemId>> = Vec::new();
    let mut dead_loc_candidates: Vec<(usize, ItemId, Vec<ItemId>)> = Vec::new();

    for ((entry_idx, func), res) in lowered_entries.iter().copied().zip(per_func) {
        if let Some(meta) = scan_meta.as_deref_mut() {
            let hash = hash_func_scan_result(&res);
            let mut callees = res.callees.clone();
            callees.sort_unstable();
            callees.dedup();
            meta.insert(index.entries[entry_idx].name.clone(), (hash, callees));
        }
        non_call_named.extend(res.named);
        dropped.extend(res.dropped);
        excluded.extend(res.excluded);
        for &callee in &res.callees {
            callers.entry(callee).or_default().push(entry_idx);
        }
        if res.caller_loc != CallerLocScan::NotTracked {
            tracked_caller_callees.push(res.callees);
            if opts.is_optimized() && !chunked && res.caller_loc == CallerLocScan::DeadCandidate {
                dead_loc_candidates.push((entry_idx, func.item, res.direct_loc_forward_callees));
            }
        }
        result_used.extend(res.result_used);
        invoke_call_sites.extend(res.invoke_call_sites);
        unmodeled_refs.extend(res.unmodeled_refs);
    }

    for &(entry_idx, func) in &lowered_entries {
        if matches!(
            index.entries[entry_idx]
                .item
                .and_then(|item| item.jir.semantic()),
            Some(BodySemantic::Standard(op)) if is_rc_intercepted_standard_op(op)
        ) {
            excluded.insert(func.item);
        }
        if let Some(item_callers) = callers.get(&func.item) {
            plan.record_callers_indexed(index, &index.entries[entry_idx], item_callers);
        }
    }

    let mut ineligible = non_call_named.clone();
    ineligible.extend(dropped);
    ineligible.extend(excluded.iter().copied());
    ineligible.extend(unmodeled_refs);

    // Self-contained dead `$loc` candidates: every direct `Forward|None` call inside the body
    // already targets a `!caller_location` callee, so stripping `$loc` on any subset selected by
    // economic screening or ThinLTO rollback is independently sound.
    let mut dead_caller_loc: BTreeSet<ItemId> = BTreeSet::new();
    for (entry_idx, item_id, forward_callees) in dead_loc_candidates {
        if ineligible.contains(&item_id) {
            continue;
        }
        let entry = &index.entries[entry_idx];
        let Some(item) = entry.item else {
            continue;
        };
        if item.linkage != Linkage::internal()
            || item.linkage.is_root()
            || opts.roots().iter().any(|r| r == entry.name.as_str())
            || is_panic_lang_fn_name(entry.name.as_str())
        {
            continue;
        }
        if matches!(
            item.jir.semantic(),
            Some(
                BodySemantic::DropGlue { .. }
                    | BodySemantic::JsExport
                    | BodySemantic::JsExportUnchecked
                    | BodySemantic::JsExportOut
                    | BodySemantic::JsMarshalToJs
                    | BodySemantic::JsMarshalFromJs
                    | BodySemantic::JsCodecToJs
                    | BodySemantic::JsCodecFromJs,
            )
        ) || matches!(
            item.jir.semantic(),
            Some(BodySemantic::Standard(op)) if InterceptedOpPolicy::is_abi_flat_pinned(op)
        ) {
            continue;
        }
        if !callers.contains_key(&item_id) {
            continue;
        }
        if forward_callees
            .iter()
            .all(|callee| non_tracked_callees.contains(callee))
        {
            dead_caller_loc.insert(item_id);
        }
    }

    let mut pinned_by_tracked_caller: BTreeSet<ItemId> = BTreeSet::new();
    for callees in tracked_caller_callees {
        for callee in callees {
            if !non_tracked_callees.contains(&callee) && !dead_caller_loc.contains(&callee) {
                pinned_by_tracked_caller.insert(callee);
            }
        }
    }

    ProgramCallScan {
        non_call_named,
        callers,
        result_used,
        pinned_by_tracked_caller,
        invoke_call_sites,
        ineligible,
        dead_caller_loc,
    }
}

fn build_potential_params(
    index: &PartitionIndex<'_>,
    opaque_types: Option<&BTreeSet<TypeId>>,
    allow_native_rc: bool,
) -> LookupMap<ItemId, Vec<Option<FlatParam>>> {
    let lowered: Vec<(usize, &Func)> = index
        .entries
        .iter()
        .enumerate()
        .filter_map(|(i, e)| Some((i, e.func.ok()?)))
        .collect();
    let build_one = |&(entry_idx, func): &(usize, &Func)| {
        let cached_table = index.entry_cached_table(&index.entries[entry_idx])?;
        let types = cached_table.table;
        let mut any_some = false;
        // For `#[track_caller]` functions, ignore the trailing synthetic `$loc` parameter so
        // `shapes.len() == func.sig.arguments.len()` matches the post-strip user parameters.
        let user_params = if func.sig.abi.caller_location
            && func.params().len() == func.sig.arguments.len() + 1
        {
            &func.params()[..func.sig.arguments.len()]
        } else {
            func.params()
        };
        let shapes: Vec<Option<FlatParam>> = user_params
            .iter()
            .map(|&param| {
                let def = func.values[param];
                if def.carrier != Carrier::Baseline {
                    return None;
                }
                let ty = def.ty;
                let shape = slice_param_with_u32(func, types, param, ty, opaque_types, || {
                    cached_table.u32_ty()
                })
                .or_else(|| {
                    plan_flat_param_with_opaque_and_opt(
                        Some(func),
                        types,
                        Some(cached_table.interns),
                        ty,
                        true,
                        opaque_types,
                        Some(cached_table.opt_direct_owned_map()),
                        allow_native_rc,
                    )
                });
                any_some |= shape.is_some();
                shape
            })
            .collect();
        any_some.then_some((func.item, shapes))
    };
    let pairs: Vec<Option<(ItemId, Vec<Option<FlatParam>>)>> =
        if lowered.len() > 32 && crate::par::num_threads() > 1 {
            crate::par::map(&lowered, build_one)
        } else {
            lowered.iter().map(build_one).collect()
        };
    let mut out = LookupMap::with_capacity(lowered.len() / 2);
    for pair in pairs.into_iter().flatten() {
        out.insert(pair.0, pair.1);
    }
    out
}

fn compute_program_effects<F: Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
) -> Summaries {
    let interns = table
        .iter()
        .filter_map(|(name, item)| item.jir.interns().map(|interns| (name.clone(), interns)))
        .collect();
    let graph = crate::analysis::callgraph::build(funcs, &interns);
    let options = crate::analysis::effects::options_for_program(table, funcs);
    crate::analysis::effects::compute_with_options(funcs, &interns, &graph, options)
}

fn compute_partition_effects<F: Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
) -> Summaries {
    let interns = funcs
        .keys()
        .filter_map(|name| {
            table
                .get(name)
                .and_then(|item| item.jir.interns())
                .map(|interns| (name.clone(), interns))
        })
        .collect();
    let graph = crate::analysis::callgraph::build(funcs, &interns);
    let options = crate::analysis::effects::options_for_program(table, funcs);
    crate::analysis::effects::compute_with_options(funcs, &interns, &graph, options)
}

const TERM_SITE: u32 = u32::MAX;

/// Lazily constructed per-caller call-site and value-use index (flat CSR) so `caller_accepts_result`
/// and its alias/use checks run in O(uses of returned value) instead of rescanning the entire caller
/// body for every callee and every call site.
struct CallerResultIndex {
    calls_by_callee: LookupMap<ItemId, Vec<(RBlockId, Option<ValueId>)>>,
    use_offsets: Vec<u32>,
    use_sites: Vec<(RBlockId, u32)>,
}

impl CallerResultIndex {
    fn build(func: &Func) -> Self {
        let n_vals = func.values.len();
        let mut calls_by_callee: LookupMap<ItemId, Vec<(RBlockId, Option<ValueId>)>> =
            LookupMap::new();
        let mut use_offsets = vec![0u32; n_vals + 1];

        for (bi, block) in func.blocks.iter_enumerated() {
            for op in block.all_ops() {
                if let OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    semantic,
                    ..
                } = &op.kind
                {
                    if !semantic.is_host() {
                        calls_by_callee
                            .entry(*item)
                            .or_default()
                            .push((bi, op.result));
                    }
                }
                op.kind.for_each_use(|v| {
                    if let Some(slot) = use_offsets.get_mut(v.0 as usize + 1) {
                        *slot += 1;
                    }
                });
            }
            block.term.for_each_use(|v| {
                if let Some(slot) = use_offsets.get_mut(v.0 as usize + 1) {
                    *slot += 1;
                }
            });
        }

        for i in 1..=n_vals {
            use_offsets[i] += use_offsets[i - 1];
        }
        let total = use_offsets[n_vals] as usize;
        let mut use_sites = vec![(RBlockId(0), 0u32); total];
        let mut cursor = use_offsets[..n_vals].to_vec();
        for (bi, block) in func.blocks.iter_enumerated() {
            for (oi, op) in block.all_ops().enumerate() {
                let oi_u32 = oi as u32;
                op.kind.for_each_use(|v| {
                    if let Some(c) = cursor.get_mut(v.0 as usize) {
                        use_sites[*c as usize] = (bi, oi_u32);
                        *c += 1;
                    }
                });
            }
            block.term.for_each_use(|v| {
                if let Some(c) = cursor.get_mut(v.0 as usize) {
                    use_sites[*c as usize] = (bi, TERM_SITE);
                    *c += 1;
                }
            });
        }

        Self {
            calls_by_callee,
            use_offsets,
            use_sites,
        }
    }

    #[inline]
    fn uses_of(&self, v: ValueId) -> &[(RBlockId, u32)] {
        let idx = v.0 as usize;
        if idx + 1 < self.use_offsets.len() {
            let start = self.use_offsets[idx] as usize;
            let end = self.use_offsets[idx + 1] as usize;
            &self.use_sites[start..end]
        } else {
            &[]
        }
    }

    #[inline]
    fn calls_to(&self, callee: ItemId) -> &[(RBlockId, Option<ValueId>)] {
        self.calls_by_callee.get(&callee).map_or(&[], Vec::as_slice)
    }
}

/// Compact table-index deduplication set avoiding heap allocation for the common `<= 8` CGUs.
struct SmallTableSet {
    inline: [usize; 8],
    len: usize,
    spilled: Option<LookupSet<usize>>,
}

impl SmallTableSet {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [0; 8],
            len: 0,
            spilled: None,
        }
    }

    #[inline]
    fn with_one(first: usize) -> Self {
        let mut set = Self::new();
        set.inline[0] = first;
        set.len = 1;
        set
    }

    #[inline]
    fn insert(&mut self, idx: usize) -> bool {
        if let Some(spilled) = self.spilled.as_mut() {
            return spilled.insert(idx);
        }
        if self.inline[..self.len].contains(&idx) {
            return false;
        }
        if self.len < self.inline.len() {
            self.inline[self.len] = idx;
            self.len += 1;
            return true;
        }
        let mut set = LookupSet::new();
        for &v in &self.inline {
            set.insert(v);
        }
        let inserted = set.insert(idx);
        self.spilled = Some(set);
        inserted
    }
}

struct EvaluatedResult {
    result: Option<FlatResult>,
    forwards: BTreeSet<(ItemId, usize)>,
    forward_sites: u32,
    hot_forward: bool,
    reason: Option<AbiReason>,
}

struct CandidateBuildCx<'a> {
    index: &'a PartitionIndex<'a>,
    caller_indices: &'a [OnceLock<CallerResultIndex>],
    opts: &'a Opts,
    chunked: bool,
    excluded: &'a BTreeSet<ItemId>,
    allow_sentinel: bool,
    op_policy: InterceptedOpPolicy,
    opaque_types: Option<&'a BTreeSet<TypeId>>,
    call_scan: &'a ProgramCallScan,
    potential_params: &'a LookupMap<ItemId, Vec<Option<FlatParam>>>,
    effects: &'a Summaries,
}

fn evaluate_one_result_shape(
    cx: &CandidateBuildCx<'_>,
    func: &Func,
    callee_table_idx: usize,
    candidate: FlatResult,
) -> EvaluatedResult {
    let mut out = EvaluatedResult {
        result: None,
        forwards: BTreeSet::new(),
        forward_sites: 0,
        hot_forward: false,
        reason: None,
    };
    if !returns_baseline(func, candidate.ty) {
        out.reason = Some(AbiReason::ResultCarrier);
        return out;
    }
    let Some(direct_callers) = cx
        .call_scan
        .callers
        .get(&func.item)
        .filter(|list| !list.is_empty())
    else {
        out.reason = Some(AbiReason::NoDirectCaller);
        return out;
    };

    let mut observed_field = false;
    let plain_speed_result = cx.opts.is_optimized()
        && matches!(
            candidate.kind,
            FlatResultKind::Aggregate { .. }
                | FlatResultKind::Recursive(_)
                | FlatResultKind::Slice { .. }
        );
    let mut accepted_callers = 0usize;
    let mut rejected_callers = 0usize;
    let mut verified_tables = SmallTableSet::with_one(callee_table_idx);

    for &caller_idx in direct_callers {
        match caller_accepts_result(cx, caller_idx, func.item, &candidate, &mut verified_tables) {
            CallerResultStatus::Unboxed(observed) => {
                accepted_callers += 1;
                observed_field |= observed.read || !observed.forwards.is_empty();
                out.forwards.extend(observed.forwards);
                out.forward_sites += observed.forward_sites;
                out.hot_forward |= observed.hot_forward;
            }
            CallerResultStatus::Escaping
                if plain_speed_result && cx.index.entries[caller_idx].func.is_ok() =>
            {
                rejected_callers += 1;
            }
            CallerResultStatus::Escaping | CallerResultStatus::Incompatible => {
                out.reason = Some(AbiReason::ResultUse);
                return out;
            }
        }
    }
    if rejected_callers > 0 && accepted_callers < rejected_callers {
        out.reason = Some(AbiReason::ResultUse);
        return out;
    }
    if !observed_field {
        out.reason = Some(AbiReason::ResultUnused);
        return out;
    }
    out.result = Some(candidate);
    out
}

fn evaluate_result_candidate(
    cx: &CandidateBuildCx<'_>,
    func: &Func,
    types: &TypeTable,
    callee_table_idx: usize,
    allow_sentinel: bool,
    allow_by_value_ref: bool,
) -> EvaluatedResult {
    let callee_interns = Some(cx.index.tables[callee_table_idx].interns);
    // Prioritize zero-spill `ByValueOptRef` ahead of `NicheProduct` for `Option<&T>`, falling back
    // seamlessly to `NicheProduct` if any direct caller observes pointer identity or escapes `&T`.
    if allow_by_value_ref {
        if let Some(opt_shape) =
            by_value_opt_ref_result_shape(types, callee_interns, func.sig.result)
        {
            let opt_eval = evaluate_one_result_shape(
                cx,
                func,
                callee_table_idx,
                FlatResult::by_value_opt_ref(func.sig.result, opt_shape),
            );
            if opt_eval.result.is_some() {
                return opt_eval;
            }
        }
    }
    let candidate =
        flat_result_with_opaque(types, func.sig.result, allow_sentinel, cx.opaque_types).or_else(
            || {
                allow_by_value_ref
                    .then(|| by_value_ref_result_shape(types, callee_interns, func.sig.result))
                    .flatten()
            },
        );
    let Some(candidate) = candidate else {
        return EvaluatedResult {
            result: None,
            forwards: BTreeSet::new(),
            forward_sites: 0,
            hot_forward: false,
            reason: None,
        };
    };
    evaluate_one_result_shape(cx, func, callee_table_idx, candidate)
}

fn param_kinds_for_shapes(shapes: &[Option<FlatParam>]) -> Vec<Option<ParamKind>> {
    shapes
        .iter()
        .map(|shape| {
            shape.as_ref().and_then(|shape| match &shape.kind {
                FlatParamKind::I64Pair
                | FlatParamKind::ByteStr { .. }
                | FlatParamKind::ClosureFlat { .. }
                | FlatParamKind::DirectRef { .. }
                | FlatParamKind::OptDirectRef(_) => None,
                FlatParamKind::Slice { .. } => Some(ParamKind::Slice),
                FlatParamKind::MutEnum { .. } => Some(ParamKind::ByRefEnum),
                FlatParamKind::ScalarRef { .. } => Some(ParamKind::ByRefScalar),
                FlatParamKind::Aggregate { .. } if shape.by_ref() => Some(ParamKind::ByRef),
                FlatParamKind::Aggregate { .. }
                | FlatParamKind::Tagged(_)
                | FlatParamKind::Recursive(_) => Some(ParamKind::ByValue),
            })
        })
        .collect()
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ResultKindFlag {
    None,
    Aggregate,
    Other,
}

impl ResultKindFlag {
    fn of(result: Option<&FlatResult>) -> Self {
        match result {
            None => Self::None,
            Some(result) if result.is_aggregate() => Self::Aggregate,
            Some(_) => Self::Other,
        }
    }
}

#[inline]
pub(super) fn func_targets_entry(func: &Func) -> bool {
    let mut targeted = false;
    for block in &func.blocks {
        block.term.for_each_succ(|succ| {
            if succ == RBlockId(0) {
                targeted = true;
            }
        });
        if targeted {
            return true;
        }
    }
    false
}

/// Whether `ty` exposes a genuine raw pointer (such as `*const T`, `*mut T`, `NonNull<T>`, or a
/// transparent wrapper around one) rather than an owning heap smart pointer or container whose
/// internal `NonNull` is private allocator storage (`Rc`, `Arc`, `Box`, `Vec`, `String`).
pub(super) fn arg_may_carry_raw_pointer(types: &TypeTable, mut ty: TypeId) -> bool {
    for _ in 0..32 {
        let Some(desc) = types.get(ty) else {
            return true;
        };
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Box
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
                | RepresentationCandidate::Vec
                | RepresentationCandidate::String
        ) {
            return false;
        }
        if matches!(desc.kind, TypeKind::RawPointer { .. }) {
            return true;
        }
        let Some(tf) = types.transparent_field(ty) else {
            return false;
        };
        if tf.ty == ty {
            return true;
        }
        ty = tf.ty;
    }
    true
}

/// Whether a `CallSemantic::Standard(op)` call is provably read-only with respect to all
/// caller-reachable heap storage (never mutates containers, buffers, refcounts, borrow flags, or
/// arbitrary drop glue; may still diverge via OOB/bounds panics).
///
/// Strictly fails closed on every mutating, allocating-with-drop, refcount-mutating (`RcClone`,
/// `RcDrop`, `NativeRcClone`, `NativeRcDrop`, `NativeRcDowngrade`, `NativeWeakUpgrade`),
/// borrow-flag-mutating (`RefCellBorrow*`, `MutexLock`), or unknown operation.
fn is_read_only_standard_op_for_abi(op: StandardOperation) -> bool {
    use StandardOperation as Std;
    matches!(
        op,
        Std::VecLen
            | Std::VecCapacity
            | Std::VecIsEmpty
            | Std::VecAsSlice
            | Std::VecAsMutSlice
            | Std::VecIter
            | Std::VecIterMut
            | Std::VecIndex
            | Std::VecIndexMut
            | Std::VecRangeIndex
            | Std::VecRangeIndexMut
            | Std::NativeVecCapacity
            | Std::NativeVecAsPtr
            | Std::NativeVecAsMutPtr
            | Std::NativeVecAsSlice
            | Std::NativeVecAsMutSlice
            | Std::NativeRcDeref
            | Std::NativeRcStrongCount
            | Std::NativeRcWeakCount
            | Std::NativeRcIsUnique
            | Std::NativeRcAsPtr
            | Std::NativeRcDowncastUnchecked
            | Std::NativeWeakStrongCount
            | Std::NativeWeakWeakCount
            | Std::NativeWeakPtrEq
            | Std::NativeWeakAsPtr
            | Std::RcDeref
            | Std::RcStrongCount
            | Std::RcSameAlloc
            | Std::RcPtrEq
            | Std::StringLen
            | Std::StringCapacity
            | Std::StringAsStr
            | Std::NativeStrAsStr
            | Std::NativeStrLen
            | Std::NativeStrCapacity
            | Std::BstrEq
            | Std::BstrCmp
            | Std::BstrStartsWith
            | Std::BstrEndsWith
            | Std::BstrContains
            | Std::BstrFindChar
            | Std::BstrRfindChar
            | Std::BstrFindStr
            | Std::BstrRfindStr
            | Std::StrLen
            | Std::StrIsCharBoundary
            | Std::StrStartsWith
            | Std::StrEndsWith
            | Std::StrFind
            | Std::StrRFind
            | Std::StrContains
            | Std::StrIndex
            | Std::StrEq
            | Std::StrCmp
            | Std::StrStripPrefix
            | Std::StrStripSuffix
            | Std::StrTrim
            | Std::StrTrimStart
            | Std::StrTrimEnd
            | Std::StrGet
            | Std::StrPartialCmp
            | Std::StrIsAscii
            | Std::SliceIsAscii
            | Std::StrByteAt
            | Std::StrSliceUnchecked
            | Std::StrEqIgnoreAsciiCase
            | Std::StrTrimAscii
            | Std::StrTrimAsciiStart
            | Std::StrTrimAsciiEnd
            | Std::StrSplitOnce
            | Std::StrRsplitOnce
            | Std::StrChars
            | Std::CharsAsStr
            | Std::CharsSizeHint
            | Std::CharsCount
            | Std::StrEncodeUtf16
            | Std::EncodeUtf16SizeHint
            | Std::EncodeUtf16Count
            | Std::SliceContainsU8
            | Std::SliceStartsWithU8
            | Std::SliceEndsWithU8
            | Std::SliceStartsWithU16
            | Std::SliceEndsWithU16
            | Std::SliceEqU16
            | Std::SliceCmpU16
            | Std::SliceCmp
            | Std::PartialOrdLt
            | Std::TypeIdEq
            | Std::TypeIdPartialEq
            | Std::TypeIdPartialNe
            | Std::BTreeMapLen
            | Std::BTreeMapIsEmpty
            | Std::BTreeMapContainsKey
            | Std::BTreeMapGet
            | Std::BTreeMapIter
            | Std::BTreeMapIterSizeHint
            | Std::BTreeMapIterLen
            | Std::BTreeMapKeys
            | Std::BTreeMapKeysSizeHint
            | Std::BTreeMapKeysLen
            | Std::BTreeMapValues
            | Std::BTreeMapValuesSizeHint
            | Std::BTreeMapValuesLen
            | Std::BTreeMapIntoIterSizeHint
            | Std::BTreeMapIntoIterLen
            | Std::RefCellRefDeref
            | Std::RefCellRefMutDeref
            | Std::MutexIsPoisoned
            | Std::MutexGuardDeref
            | Std::RwLockIsPoisoned
            | Std::RwLockReadGuardDeref
            | Std::RwLockWriteGuardDeref
    )
}

/// Fail-closed check that `func` performs zero non-local memory writes on every path that can
/// continue execution, allowing diverging panic/bounds-check calls (`panic_bounds_check`,
/// `slice_index_fail`, `expect_failed`) as the final op of an `RTerm::Unreachable` block,
/// provably read-only `CallSemantic::Standard` ops (e.g. `NativeVecAsSlice`, `NativeRcDeref`),
/// and direct calls whose `EffectsSummaries` entry (local or cross-partition) is `<= Purity::Read`.
///
/// Soundness for `ScalarRef { Shared }` (`&T`, `T: Freeze`): a shared reference is never written
/// back on return or unwind, and a diverging call before `RTerm::Unreachable` never returns to
/// `func`, so `func` cannot observe any mutation through `&T` even if the diverging panic callee
/// carries `Purity::Effect` in the global effects summary.
fn callee_is_read_only_modulo_diverging_panics(
    cx: &CandidateBuildCx<'_>,
    interns: Option<&crate::jir::interns::Interns>,
    func: &Func,
) -> bool {
    if func.has_invoke() {
        return false;
    }
    for block in &func.blocks {
        let is_unreachable = matches!(block.term, RTerm::Unreachable);
        let last_op = block.plain_ops.len().saturating_sub(1);
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            match &op.kind {
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::VtableEq { .. } => {}
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::NativeMap(map_op)
                    if map_op.action.is_pure_no_heap()
                        || map_op.action.is_alloc()
                        || map_op.action.is_read_only() => {}
                OpKind::NativeRc(rc_op) if rc_op.is_read_only() || rc_op.is_alloc() => {}
                OpKind::NativeVec(nv_op) if !nv_op.effects().may_mutate_memory() => {}
                OpKind::SoaVec(soa_op) if !soa_op.effects().may_mutate_memory() => {}
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    if is_unreachable && op_idx == last_op {
                        continue;
                    }
                    let std_read_only = matches!(
                        semantic,
                        CallSemantic::Standard(std_op) if is_read_only_standard_op_for_abi(*std_op)
                    );
                    if std_read_only {
                        continue;
                    }
                    let direct_read_only = matches!(semantic, CallSemantic::Ordinary)
                        && matches!(
                            callee,
                            RCallee::Direct { item, link_name }
                                if cx
                                    .index
                                    .item_to_entry
                                    .get(item)
                                    .and_then(|&ei| cx.effects.usable(cx.index.entries[ei].name))
                                    .or_else(|| {
                                        interns.and_then(|ins| cx.effects.callee(ins, *link_name))
                                    })
                                    .is_some_and(|summary| summary.purity <= Purity::Read)
                        );
                    if !direct_read_only {
                        return false;
                    }
                }
                OpKind::SetField { .. }
                | OpKind::SetDiscriminant { .. }
                | OpKind::StoreThrough { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Drop { .. }
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_) => return false,
            }
        }
    }
    true
}

/// Applies copy-back/invoke/mutability filters to `shapes` and `result_flag` using precomputed
/// `uses`, and seeds per-field write masks on surviving `&mut` aggregate shapes. Returns whether
/// an aggregate result was cleared due to an invoke call site.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper threading candidate context, interns, type table, shapes, and param uses"
)]
fn filter_param_shapes(
    cx: &CandidateBuildCx<'_>,
    name: &JsName,
    interns: Option<&crate::jir::interns::Interns>,
    func: &Func,
    types: &TypeTable,
    shapes: &mut [Option<FlatParam>],
    mut result_flag: ResultKindFlag,
    uses: &[ParamUse],
) -> Result<bool, BoundaryDecline> {
    let read_only_callee = cx
        .effects
        .usable(name)
        .is_some_and(|summary| summary.purity <= Purity::Read)
        || callee_is_read_only_modulo_diverging_panics(cx, interns, func);
    let entry_targeted = func_targets_entry(func);
    let has_raw_ptr_arg = func
        .sig
        .arguments
        .iter()
        .any(|&arg_ty| arg_may_carry_raw_pointer(types, arg_ty));
    for (shape, use_) in shapes.iter_mut().zip(uses) {
        let mutated = matches!(
            use_,
            ParamUse::FieldOnly { access, .. } if access.is_mutated()
        );
        let unflattened_shared_scalar = shape
            .as_ref()
            .is_some_and(|shape| shape.is_scalar_ref() && !shape.mutable())
            && (!read_only_callee || mutated);
        let unflattened_shared_direct_ref = shape.as_ref().is_some_and(|shape| {
            (shape.is_direct_ref() && !shape.mutable()) || shape.is_opt_direct_ref()
        }) && has_raw_ptr_arg;
        let unflattened_loop_entry_by_ref = entry_targeted
            && shape.as_ref().is_some_and(|shape| {
                shape.is_scalar_ref()
                    || shape.is_mut_enum()
                    || shape.is_direct_ref()
                    || shape.is_opt_direct_ref()
            });
        if unflattened_shared_scalar
            || unflattened_shared_direct_ref
            || unflattened_loop_entry_by_ref
        {
            *shape = None;
        }
    }

    // Copy-back on a written `&mut T` defers writes until return, so a live unflattened raw
    // pointer or same-pointee reference parameter in the same callee could observe stale storage.
    loop {
        let mut changed = false;
        for i in 0..shapes.len() {
            let written = matches!(
                uses.get(i),
                Some(ParamUse::FieldOnly { access, .. }) if access.is_written()
            );
            let Some(pointee_ty) = shapes[i]
                .as_ref()
                .filter(|shape| shape.by_ref() && shape.mutable() && written)
                .map(|shape| types.peeled(shape.ty))
            else {
                continue;
            };
            let has_aliasing_unflattened =
                func.sig.arguments.iter().enumerate().any(|(j, &arg_ty)| {
                    if j == i || shapes.get(j).and_then(Option::as_ref).is_some() {
                        return false;
                    }
                    if arg_may_carry_raw_pointer(types, arg_ty) {
                        return true;
                    }
                    matches!(
                        types.get(types.peeled(arg_ty)).map(|d| &d.kind),
                        Some(TypeKind::Reference { pointee, .. })
                            if types.peeled(*pointee) == pointee_ty
                    )
                });
            if has_aliasing_unflattened {
                shapes[i] = None;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let copy_back_unsafe = !cx
        .effects
        .usable(name)
        .is_some_and(|summary| !summary.may_unwind)
        || cx.call_scan.invoke_call_sites.contains(&func.item);
    if copy_back_unsafe {
        let mut dropped_written_mut_ref = false;
        for (shape, use_) in shapes.iter_mut().zip(uses) {
            let local_or_non_deferrable_write = match use_ {
                ParamUse::FieldOnly {
                    access: WriteAccess::ForwardedOnly,
                    written_fields: WrittenFields::NONE,
                    whole_forwards,
                    ..
                } if !whole_forwards.is_empty()
                    && matches!(
                        shape.as_ref().map(|s| &s.kind),
                        Some(FlatParamKind::Aggregate {
                            access: ParamAccess::MutRef { .. },
                            ..
                        })
                    ) =>
                {
                    false
                }
                ParamUse::FieldOnly { access, .. } => access.is_written(),
                ParamUse::Escapes => false,
            };
            if shape
                .as_ref()
                .is_some_and(|shape| shape.by_ref() && shape.mutable())
                && local_or_non_deferrable_write
            {
                *shape = None;
                dropped_written_mut_ref = true;
            }
        }
        if dropped_written_mut_ref
            && shapes.iter().all(Option::is_none)
            && result_flag == ResultKindFlag::None
        {
            return Err(BoundaryDecline::ExceptionalCopyBack);
        }
    }

    let mut clear_result = false;
    if cx.call_scan.invoke_call_sites.contains(&func.item) {
        let mut dropped_for_invoke = false;
        for shape in shapes.iter_mut() {
            if shape.as_ref().is_some_and(FlatParam::is_mut_enum) {
                *shape = None;
                dropped_for_invoke = true;
            }
        }
        if result_flag == ResultKindFlag::Aggregate {
            result_flag = ResultKindFlag::None;
            clear_result = true;
            dropped_for_invoke = true;
        }
        if dropped_for_invoke
            && shapes.iter().all(Option::is_none)
            && result_flag == ResultKindFlag::None
        {
            return Err(BoundaryDecline::NonCallReference);
        }
    }

    for (shape, use_) in shapes.iter_mut().zip(uses) {
        let ParamUse::FieldOnly {
            access,
            written_fields,
            whole_forwards,
            ..
        } = use_
        else {
            continue;
        };
        if shape
            .as_ref()
            .is_some_and(|shape| shape.tagged().is_some() || shape.recursive().is_some())
            && access.is_mutated()
        {
            *shape = None;
            continue;
        }
        if let Some(shape) = shape {
            if matches!(
                shape.kind,
                FlatParamKind::Aggregate {
                    access: ParamAccess::MutRef { .. },
                    ..
                }
            ) && whole_forwards.is_empty()
            {
                if !access.is_written() {
                    shape.set_written_mask(0);
                } else {
                    match written_fields {
                        WrittenFields::Mask(mask) => shape.set_written_mask(*mask),
                        WrittenFields::All => shape.set_written(true),
                    }
                }
            } else {
                shape.set_written(access.is_written());
            }
        }
    }
    Ok(clear_result)
}

struct PendingCandidate<'a> {
    name: &'a JsName,
    item: Option<&'a LinkItem>,
    func: &'a Func,
    types: &'a TypeTable,
    table_idx: usize,
    shapes: Vec<Option<FlatParam>>,
    eval_res: EvaluatedResult,
    canonical: bool,
}

enum InitialCandidate<'a> {
    Skip,
    RejectReason(AbiReason),
    Decline(BoundaryDecline),
    Pending(Box<PendingCandidate<'a>>),
}

enum FinalizedPending {
    Decline(BoundaryDecline),
    Ready {
        shapes: Vec<Option<FlatParam>>,
        uses: Vec<ParamUse>,
        clear_result: bool,
        tagged_leaf_consumer: bool,
    },
}

fn evaluate_initial_candidate<'a>(
    cx: &CandidateBuildCx<'a>,
    entry_idx: usize,
) -> InitialCandidate<'a> {
    let entry = &cx.index.entries[entry_idx];
    let Ok(func) = entry.func else {
        return InitialCandidate::Skip;
    };
    let Some(table_idx) = entry.table_idx else {
        return InitialCandidate::Skip;
    };
    let types = cx.index.tables[table_idx].table;
    let item = entry.item;
    let semantic = item.and_then(|item| item.jir.semantic());

    let potential = cx.potential_params.get(&func.item);
    let compute_refusal = || {
        let refusal = refuses_with_dead_loc(
            item.map(|item| &item.linkage),
            semantic,
            func,
            cx.chunked,
            &cx.call_scan.ineligible,
            &cx.call_scan.dead_caller_loc,
        )
        .or_else(|| {
            cx.call_scan
                .pinned_by_tracked_caller
                .contains(&func.item)
                .then_some(BoundaryDecline::TrackedCaller)
        });
        let canonical = refusal.is_some_and(|reason| {
            matches!(
                reason,
                BoundaryDecline::Exported | BoundaryDecline::NonCallReference
            ) && canonical_clone_allowed(
                semantic,
                func,
                cx.chunked,
                cx.excluded.contains(&func.item),
                cx.call_scan.pinned_by_tracked_caller.contains(&func.item),
            ) && cx
                .call_scan
                .callers
                .get(&func.item)
                .is_some_and(|callers| !callers.is_empty())
        });
        (refusal, canonical)
    };

    // When `potential_params` is already present, a non-clonable refusal always declines regardless
    // of `evaluate_result_candidate`, so check refusal before scanning all callers for result uses.
    let precomputed_refusal = if potential.is_some() {
        let (refusal, canonical) = compute_refusal();
        if let Some(reason) = refusal.filter(|_| !canonical) {
            return InitialCandidate::Decline(reason);
        }
        Some(canonical)
    } else {
        None
    };
    let item_intercepted_standard = matches!(
        semantic,
        Some(BodySemantic::Standard(op)) if cx.op_policy.is_intercepted_call_site(op)
    );
    let slice_sort_allowed_param = match semantic {
        Some(BodySemantic::Standard(StandardOperation::SliceSort)) => Some(1usize),
        Some(BodySemantic::Standard(StandardOperation::SliceSortCmp)) => Some(0usize),
        _ => None,
    };
    if item_intercepted_standard && slice_sort_allowed_param.is_none() {
        return InitialCandidate::Decline(BoundaryDecline::NonCallReference);
    }
    let mut eval_res = if slice_sort_allowed_param.is_some() {
        EvaluatedResult {
            result: None,
            forwards: BTreeSet::new(),
            forward_sites: 0,
            hot_forward: false,
            reason: None,
        }
    } else {
        evaluate_result_candidate(
            cx,
            func,
            types,
            table_idx,
            cx.allow_sentinel && !item_intercepted_standard,
            cx.opts.is_optimized() && !item_intercepted_standard,
        )
    };
    let user_param_len = if cx.call_scan.dead_caller_loc.contains(&func.item) {
        func.sig.arguments.len()
    } else {
        func.params().len()
    };
    let mut shapes = potential
        .cloned()
        .unwrap_or_else(|| vec![None; user_param_len]);
    if let Some(allowed_pos) = slice_sort_allowed_param {
        let is_sort_cmp = matches!(
            semantic,
            Some(BodySemantic::Standard(StandardOperation::SliceSortCmp))
        );
        let n = shapes.len();
        let keep_elem_pair = is_sort_cmp
            && n >= 2
            && matches!(
                (&shapes[n - 2], &shapes[n - 1]),
                (Some(a), Some(b))
                    if a == b
                        && !types.is_indirect(a.ty)
                        && matches!(
                            a.kind,
                            FlatParamKind::ScalarRef {
                                access: super::shapes::ScalarRefAccess::Shared,
                            } | FlatParamKind::DirectRef { mutable: false }
                        )
            );
        for (idx, slot) in shapes.iter_mut().enumerate() {
            let keep_capture = idx == allowed_pos
                && (!is_sort_cmp || idx < n.saturating_sub(2))
                && slot.as_ref().is_some_and(|s| {
                    matches!(
                        s.kind,
                        FlatParamKind::Aggregate { .. }
                            | FlatParamKind::ScalarRef { .. }
                            | FlatParamKind::ClosureFlat { .. }
                    )
                });
            let keep_elem = keep_elem_pair && idx >= n - 2;
            if !keep_capture && !keep_elem {
                *slot = None;
            }
        }
        eval_res.result = None;
        eval_res.forwards.clear();
        if shapes.iter().all(Option::is_none) {
            return InitialCandidate::Skip;
        }
    } else if potential.is_none() && eval_res.result.is_none() {
        return match eval_res.reason {
            Some(reason) => InitialCandidate::RejectReason(reason),
            None => InitialCandidate::Skip,
        };
    }

    let canonical = match precomputed_refusal {
        Some(canonical) => canonical,
        None => {
            let (refusal, canonical) = compute_refusal();
            if let Some(reason) = refusal.filter(|_| !canonical) {
                return InitialCandidate::Decline(reason);
            }
            canonical
        }
    };

    InitialCandidate::Pending(Box::new(PendingCandidate {
        name: entry.name,
        item,
        func,
        types,
        table_idx,
        shapes,
        eval_res,
        canonical,
    }))
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ClosureTrack<'a> {
    /// Holds the outer Rust type of `node` (`&Closure`/`&mut Closure` if `by_ref.is_some()`,
    /// `Closure` if `by_ref.is_none()`, or `&Scalar` for `ScalarRef`).
    Node(&'a ClosureNode),
    /// Holds a dereferenced `Closure` aggregate value from a `by_ref: Some(_)` node.
    ClosureVal(&'a ClosureNode),
    /// Holds a reference (`BorrowView`) pointing to a `by_ref: None` closure node.
    BorrowedClosure(&'a ClosureNode),
    /// Holds a reference pointing to a `by_ref: Some(_)` closure or `ScalarRef` field (`&&T`).
    RefToRef(&'a ClosureNode),
    /// Holds a reference pointing to a `Value`/`Zst` leaf field (read-only `Deref` only).
    RefToValue,
}

fn walk_closure_borrow_path<'a>(
    start: ClosureTrack<'a>,
    path: &[Proj],
) -> Option<ClosureTrack<'a>> {
    // Track whether the current place is behind a pointer (requiring `Proj::Deref` before fields)
    // or directly an aggregate value (accepting `Proj::Field`).
    #[derive(Clone, Copy)]
    enum Place<'a> {
        Ptr(&'a ClosureNode),
        Val(&'a ClosureNode),
        PtrToRef(&'a ClosureNode),
        PtrToVal,
        LeafVal,
    }
    let mut cur = match start {
        ClosureTrack::Node(
            n @ ClosureNode::Closure {
                by_ref: Some(_), ..
            },
        ) => Place::Ptr(n),
        ClosureTrack::Node(n @ ClosureNode::Closure { by_ref: None, .. })
        | ClosureTrack::ClosureVal(n) => Place::Val(n),
        ClosureTrack::Node(n @ ClosureNode::ScalarRef { .. }) => Place::Ptr(n),
        ClosureTrack::BorrowedClosure(n) => Place::Ptr(n),
        ClosureTrack::RefToRef(n) => Place::PtrToRef(n),
        ClosureTrack::RefToValue => Place::PtrToVal,
        ClosureTrack::Node(ClosureNode::Value { .. } | ClosureNode::Zst { .. }) => Place::LeafVal,
    };
    for proj in path {
        cur = match (cur, proj) {
            (Place::Ptr(n @ ClosureNode::Closure { .. }), Proj::Deref) => Place::Val(n),
            (Place::Ptr(ClosureNode::ScalarRef { .. }), Proj::Deref) => Place::LeafVal,
            (Place::PtrToRef(n), Proj::Deref) => Place::Ptr(n),
            (Place::PtrToVal, Proj::Deref) => Place::LeafVal,
            (Place::Val(ClosureNode::Closure { upvars, .. }), Proj::Field { field, .. }) => {
                let child = upvars.get(*field as usize)?;
                match child {
                    ClosureNode::Closure { by_ref: None, .. } => Place::Val(child),
                    ClosureNode::Closure {
                        by_ref: Some(_), ..
                    }
                    | ClosureNode::ScalarRef { .. } => Place::Ptr(child),
                    ClosureNode::Value { .. } | ClosureNode::Zst { .. } => Place::LeafVal,
                }
            }
            _ => return None,
        };
    }
    // `BorrowView` takes the address of the place we landed on.
    match cur {
        Place::Val(
            n @ ClosureNode::Closure {
                by_ref: Some(_), ..
            },
        ) => Some(ClosureTrack::Node(n)),
        Place::Val(n @ ClosureNode::Closure { by_ref: None, .. }) => {
            Some(ClosureTrack::BorrowedClosure(n))
        }
        Place::Ptr(
            n @ ClosureNode::Closure {
                by_ref: Some(_), ..
            },
        )
        | Place::Ptr(n @ ClosureNode::ScalarRef { .. }) => Some(ClosureTrack::RefToRef(n)),
        Place::LeafVal => {
            // Reborrowing a `ScalarRef` via `[Proj::Deref]` yields the `ScalarRef` itself!
            if matches!(start, ClosureTrack::Node(ClosureNode::ScalarRef { .. }))
                && path == [Proj::Deref]
            {
                Some(start)
            } else {
                Some(ClosureTrack::RefToValue)
            }
        }
        _ => None,
    }
}

/// Strictly audits that a `FlatParamKind::ClosureFlat` parameter is read-only and non-escaping
/// through every nested closure and `ScalarRef` leaf, returning its direct-call `whole_forwards`.
fn audit_closure_flat_param<'a>(
    func: &Func,
    _table: &TypeTable,
    param: ValueId,
    root_node: &'a ClosureNode,
) -> Option<BTreeSet<(ItemId, usize)>> {
    let mut ops_by_val: BTreeMap<ValueId, Vec<(RBlockId, usize)>> = BTreeMap::new();
    let mut term_uses: BTreeSet<ValueId> = BTreeSet::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        block.term.for_each_use(|v| {
            term_uses.insert(v);
        });
        for (oi, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                let list = ops_by_val.entry(v).or_default();
                if list.last().copied() != Some((bi, oi)) {
                    list.push((bi, oi));
                }
            });
        }
    }

    let mut tracked: BTreeMap<ValueId, ClosureTrack<'a>> = BTreeMap::new();
    let mut queue: Vec<ValueId> = Vec::new();
    tracked.insert(param, ClosureTrack::Node(root_node));
    queue.push(param);
    let mut whole_forwards: BTreeSet<(ItemId, usize)> = BTreeSet::new();

    let record = |tracked: &mut BTreeMap<ValueId, ClosureTrack<'a>>,
                  queue: &mut Vec<ValueId>,
                  res: Option<ValueId>,
                  state: ClosureTrack<'a>|
     -> bool {
        let Some(res) = res else {
            return false;
        };
        match tracked.get(&res) {
            Some(&prev) => prev == state,
            None => {
                tracked.insert(res, state);
                queue.push(res);
                true
            }
        }
    };

    while let Some(v) = queue.pop() {
        if term_uses.contains(&v) {
            return None;
        }
        let state = tracked[&v];
        let Some(sites) = ops_by_val.get(&v) else {
            continue;
        };
        for &(bi, oi) in sites {
            let op = func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                    if !record(&mut tracked, &mut queue, op.result, state) {
                        return None;
                    }
                }
                OpKind::Drop {
                    root: Root::Value(root),
                    path,
                    glue: DropGlue::None,
                } if *root == v && path.is_empty() => {}
                OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    args,
                    semantic,
                    ..
                } if !semantic.is_host() && state == ClosureTrack::Node(root_node) => {
                    let mut matched = false;
                    for (pos, &arg) in args.iter().enumerate() {
                        if arg == v {
                            whole_forwards.insert((*item, pos));
                            matched = true;
                        }
                    }
                    if !matched {
                        return None;
                    }
                }
                OpKind::Deref(ptr) if *ptr == v => match state {
                    ClosureTrack::Node(ClosureNode::ScalarRef { .. })
                    | ClosureTrack::RefToValue => {}
                    ClosureTrack::Node(
                        n @ ClosureNode::Closure {
                            by_ref: Some(_), ..
                        },
                    ) => {
                        if !record(
                            &mut tracked,
                            &mut queue,
                            op.result,
                            ClosureTrack::ClosureVal(n),
                        ) {
                            return None;
                        }
                    }
                    ClosureTrack::BorrowedClosure(n) => {
                        if !record(&mut tracked, &mut queue, op.result, ClosureTrack::Node(n)) {
                            return None;
                        }
                    }
                    ClosureTrack::RefToRef(child) => {
                        if !record(
                            &mut tracked,
                            &mut queue,
                            op.result,
                            ClosureTrack::Node(child),
                        ) {
                            return None;
                        }
                    }
                    _ => return None,
                },
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v => {
                    let ClosureNode::Closure { upvars, .. } = (match state {
                        ClosureTrack::Node(n @ ClosureNode::Closure { by_ref: None, .. })
                        | ClosureTrack::ClosureVal(n @ ClosureNode::Closure { .. }) => n,
                        _ => return None,
                    }) else {
                        return None;
                    };
                    let child = upvars.get(*field as usize)?;
                    match child {
                        ClosureNode::Zst { .. } | ClosureNode::Value { .. } => {}
                        ClosureNode::ScalarRef { .. } | ClosureNode::Closure { .. } => {
                            if !record(
                                &mut tracked,
                                &mut queue,
                                op.result,
                                ClosureTrack::Node(child),
                            ) {
                                return None;
                            }
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(root),
                    path,
                    mutable,
                } if *root == v => {
                    // Reject mutable reborrow of an immutable `ScalarRef`.
                    if *mutable
                        && matches!(state, ClosureTrack::Node(ClosureNode::ScalarRef { .. }))
                    {
                        return None;
                    }
                    let next = walk_closure_borrow_path(state, path)?;
                    if !record(&mut tracked, &mut queue, op.result, next) {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    }

    Some(whole_forwards)
}

/// Reusable per-function value-use index for [`audit_direct_ref_param`] and
/// [`audit_opt_direct_ref_param`], separating non-edge terminator escapes (`Return`, `Throw`,
/// `Switch` scrutinee, `Invoke` unwind args, entry-block targets) from normal CFG block-param
/// edges (`Goto`, `Switch` arm targets, `Invoke` normal target).
struct RefAuditIndex {
    ops_by_val: BTreeMap<ValueId, Vec<(RBlockId, usize)>>,
    term_escapes: BTreeSet<ValueId>,
    edge_targets: BTreeMap<ValueId, Vec<ValueId>>,
}

impl RefAuditIndex {
    fn build(func: &Func) -> Self {
        let mut ops_by_val: BTreeMap<ValueId, Vec<(RBlockId, usize)>> = BTreeMap::new();
        let mut term_escapes: BTreeSet<ValueId> = BTreeSet::new();
        let mut edge_targets: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
        fn record_target(
            func: &Func,
            target: &crate::jir::repr::BlockTarget,
            is_unwind: bool,
            term_escapes: &mut BTreeSet<ValueId>,
            edge_targets: &mut BTreeMap<ValueId, Vec<ValueId>>,
        ) {
            if is_unwind || target.block == RBlockId(0) {
                term_escapes.extend(target.args.iter().copied());
                return;
            }
            let target_params = func
                .blocks
                .get(target.block)
                .map(|b| b.params.as_slice())
                .unwrap_or_default();
            for (pos, &arg) in target.args.iter().enumerate() {
                if let Some(&param) = target_params.get(pos) {
                    edge_targets.entry(arg).or_default().push(param);
                } else {
                    term_escapes.insert(arg);
                }
            }
        }
        for (bi, block) in func.blocks.iter_enumerated() {
            for (oi, op) in block.all_ops().enumerate() {
                op.kind.for_each_use(|v| {
                    let list = ops_by_val.entry(v).or_default();
                    if list.last().copied() != Some((bi, oi)) {
                        list.push((bi, oi));
                    }
                });
            }
            match &block.term {
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                    term_escapes.insert(*v);
                }
                RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
                RTerm::Goto(target) => {
                    record_target(func, target, false, &mut term_escapes, &mut edge_targets);
                }
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    term_escapes.insert(*scrut);
                    for case in cases {
                        record_target(
                            func,
                            &case.target,
                            false,
                            &mut term_escapes,
                            &mut edge_targets,
                        );
                    }
                    record_target(func, default, false, &mut term_escapes, &mut edge_targets);
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    record_target(func, normal, false, &mut term_escapes, &mut edge_targets);
                    record_target(func, unwind, true, &mut term_escapes, &mut edge_targets);
                }
            }
        }
        Self {
            ops_by_val,
            term_escapes,
            edge_targets,
        }
    }
}

/// Shared read-only context for [`audit_direct_ref_param`] and [`audit_opt_direct_ref_param`].
struct RefAuditCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    index: &'a PartitionIndex<'a>,
    audit_idx: &'a RefAuditIndex,
    opaque_types: Option<&'a BTreeSet<TypeId>>,
    opt_owned_map: &'a OptDirectOwnedMap,
}

/// Audits that a `Some(v)` aggregate wrapping a `DirectRef` value is only ever copied/moved,
/// no-op dropped, or forwarded directly into an `OptDirectRef` callee parameter.
fn audit_direct_ref_some_wrapper(
    cx: &RefAuditCx<'_>,
    agg_val: ValueId,
    whole_forwards: &mut BTreeSet<(ItemId, usize)>,
) -> bool {
    let mut tracked: BTreeSet<ValueId> = BTreeSet::from([agg_val]);
    let mut queue: Vec<ValueId> = vec![agg_val];
    while let Some(v) = queue.pop() {
        if cx.audit_idx.term_escapes.contains(&v) || cx.audit_idx.edge_targets.contains_key(&v) {
            return false;
        }
        let Some(sites) = cx.audit_idx.ops_by_val.get(&v) else {
            continue;
        };
        for &(bi, oi) in sites {
            let Some(op) = cx.func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                    let Some(res) = op.result else {
                        return false;
                    };
                    if tracked.insert(res) {
                        queue.push(res);
                    }
                }
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == v && path.is_empty() => {}
                OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    args,
                    semantic: CallSemantic::Ordinary,
                    ..
                } => {
                    let callee_is_std = cx
                        .index
                        .item_to_entry
                        .get(item)
                        .and_then(|&ei| cx.index.entries[ei].item)
                        .is_some_and(|it| {
                            matches!(it.jir.semantic(), Some(BodySemantic::Standard(_)))
                        });
                    if callee_is_std {
                        return false;
                    }
                    for (pos, arg) in args.iter().enumerate() {
                        if *arg == v {
                            whole_forwards.insert((*item, pos));
                        }
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
enum DirectRefTrack {
    /// Direct reference value (`&T` / `&mut T`), pointee = `pointee_ty`.
    Ref,
    /// Non-escaping `Copy` struct/tuple aggregate `agg_ty` carrying immutable `DirectRef` field(s)
    /// at bitmask `ref_fields_mask`.
    CopyAgg {
        agg_ty: TypeId,
        ref_fields_mask: u32,
    },
    /// Immutable borrow (`&Agg`) pointing to a tracked `CopyAgg`.
    BorrowedCopyAgg {
        agg_ty: TypeId,
        ref_fields_mask: u32,
    },
    /// `Copy` enum (such as `Option<Agg>`) carrying a tracked `CopyAgg` in `(some_variant, some_field)`.
    OptCopyAgg {
        enum_ty: TypeId,
        some_variant: u32,
        some_field: u32,
        agg_ty: TypeId,
        ref_fields_mask: u32,
    },
}

fn is_copy_agg_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.js.crosses_transparent_union
        || desc.boundary() != PinnedBoundary::None
        || desc.abi() == NominalAbi::C
    {
        return false;
    }
    match &desc.kind {
        TypeKind::Tuple(elems) => elems.len() <= 8,
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields.len() <= 8,
        _ => false,
    }
}

fn is_copy_enum_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    desc.layout.is_sized()
        && !desc.layout.is_zst()
        && !desc.layout.needs_drop()
        && !desc.js.crosses_transparent_union
        && desc.boundary() == PinnedBoundary::None
        && desc.abi() != NominalAbi::C
        && matches!(
            &desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            }
        )
}

fn is_readonly_rc_std_op(op: StandardOperation, args: &[ValueId], v: ValueId) -> bool {
    match op {
        StandardOperation::RcDeref
        | StandardOperation::RcGetMut
        | StandardOperation::RcClone
        | StandardOperation::RcStrongCount
        | StandardOperation::NativeRcDeref
        | StandardOperation::NativeRcClone
        | StandardOperation::NativeRcStrongCount
        | StandardOperation::NativeRcWeakCount
        | StandardOperation::NativeRcIsUnique
        | StandardOperation::NativeRcDowngrade
        | StandardOperation::NativeRcAsPtr
        | StandardOperation::NativeRcDowncastUnchecked => args.len() == 1 && args[0] == v,
        StandardOperation::RcSameAlloc | StandardOperation::RcPtrEq => {
            args.len() == 2 && (args[0] == v || args[1] == v)
        }
        _ => false,
    }
}

fn value_only_returns_in_terminators(func: &Func, v: ValueId) -> bool {
    let mut saw_return = false;
    for block in &func.blocks {
        match &block.term {
            RTerm::Return(Some(rv)) if *rv == v => {
                saw_return = true;
            }
            RTerm::Return(_) | RTerm::Unreachable => {}
            RTerm::Throw(Some(tv)) if *tv == v => return false,
            RTerm::Throw(_) => {}
            RTerm::Switch { scrut, .. } if *scrut == v => return false,
            RTerm::Goto(t) => {
                if t.block == RBlockId(0) && t.args.contains(&v) {
                    return false;
                }
            }
            RTerm::Switch { cases, default, .. } => {
                for c in cases {
                    if c.target.block == RBlockId(0) && c.target.args.contains(&v) {
                        return false;
                    }
                }
                if default.block == RBlockId(0) && default.args.contains(&v) {
                    return false;
                }
            }
            RTerm::Invoke { normal, unwind, .. } => {
                if (normal.block == RBlockId(0) && normal.args.contains(&v))
                    || unwind.args.contains(&v)
                {
                    return false;
                }
            }
        }
    }
    saw_return
}

const MAX_COPY_AGG_AUDIT_DEPTH: u8 = 6;

fn audit_copy_agg_callee(
    cx: &RefAuditCx<'_>,
    callee_item: ItemId,
    param_pos: usize,
    init_state: DirectRefTrack,
    pointee_ty: TypeId,
    depth: u8,
    visited: &mut BTreeSet<(ItemId, usize, DirectRefTrack)>,
) -> Option<Option<DirectRefTrack>> {
    if depth > MAX_COPY_AGG_AUDIT_DEPTH {
        return None;
    }
    let &entry_idx = cx.index.item_to_entry.get(&callee_item)?;
    let entry = &cx.index.entries[entry_idx];
    let callee_func = entry.func.ok()?;
    let table_idx = entry.table_idx?;
    let callee_table = cx.index.tables[table_idx].table;
    if entry
        .item
        .is_some_and(|it| matches!(it.jir.semantic(), Some(BodySemantic::Standard(_))))
    {
        return None;
    }
    if callee_func
        .sig
        .arguments
        .iter()
        .any(|&arg_ty| arg_may_carry_raw_pointer(callee_table, arg_ty))
    {
        return None;
    }
    let &param_val = callee_func.params().get(param_pos)?;
    let key = (callee_item, param_pos, init_state);
    if !visited.insert(key) {
        // Recursive back-edge: sound only if the callee's return type is a pure non-pointer
        // primitive scalar/unit that cannot carry the tracked reference/aggregate back out.
        let ret_is_pure_scalar = callee_table
            .get(callee_table.peeled(callee_func.sig.result))
            .is_some_and(|d| {
                d.layout.is_zst()
                    || matches!(
                        d.kind,
                        TypeKind::Bool
                            | TypeKind::Char
                            | TypeKind::Integer { .. }
                            | TypeKind::Float(_)
                    )
            });
        return ret_is_pure_scalar.then_some(None);
    }
    let callee_audit_idx = RefAuditIndex::build(callee_func);
    let callee_cx = RefAuditCx {
        func: callee_func,
        table: callee_table,
        index: cx.index,
        audit_idx: &callee_audit_idx,
        opaque_types: cx.opaque_types,
        opt_owned_map: cx.index.tables[table_idx].opt_direct_owned_map(),
    };
    let mut unused_forwards = BTreeSet::new();
    let res = audit_direct_ref_tracked(
        &callee_cx,
        param_val,
        init_state,
        pointee_ty,
        false,
        true,
        depth,
        visited,
        &mut unused_forwards,
    );
    visited.remove(&key);
    res
}

/// Audits that a `FlatParamKind::DirectRef` parameter (`&T` / `&mut T` with `PointerForm::Slot`)
/// never reassigns `*param`, never observes the slot's address/provenance, and never escapes; every
/// use must be `Deref`, `Copy`/`Move`, `Subtype` cast, a `[Proj::Deref]` (or transparent
/// single-field) reborrow, a no-op `Drop`, a read-only `rc_cell`/`NativeRc` operation when `T` is
/// a direct `Rc`/`Arc`, a non-escaping `Some(v)` forward to an `OptDirectRef` callee, a
/// non-escaping `Copy` struct/tuple aggregate (for immutable `!mutable` refs) whose field
/// consumers are strictly audited intra- and inter-procedurally, a normal CFG block param edge
/// (when `allow_term_block_params`), or an ordinary / `SliceSortCmp` direct-call forward closed
/// interprocedurally.
fn audit_direct_ref_param(
    cx: &RefAuditCx<'_>,
    param: ValueId,
    pointee_ty: TypeId,
    mutable: bool,
    allow_term_block_params: bool,
) -> Option<BTreeSet<(ItemId, usize)>> {
    let mut whole_forwards: BTreeSet<(ItemId, usize)> = BTreeSet::new();
    let mut visited: BTreeSet<(ItemId, usize, DirectRefTrack)> = BTreeSet::new();
    audit_direct_ref_tracked(
        cx,
        param,
        DirectRefTrack::Ref,
        pointee_ty,
        mutable,
        allow_term_block_params,
        0,
        &mut visited,
        &mut whole_forwards,
    )?;
    Some(whole_forwards)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single unified worklist auditing DirectRef and non-escaping Copy aggregate carriers fail-closed"
)]
fn audit_direct_ref_tracked(
    cx: &RefAuditCx<'_>,
    root_val: ValueId,
    root_state: DirectRefTrack,
    pointee_ty: TypeId,
    mutable: bool,
    allow_term_block_params: bool,
    depth: u8,
    visited: &mut BTreeSet<(ItemId, usize, DirectRefTrack)>,
    whole_forwards: &mut BTreeSet<(ItemId, usize)>,
) -> Option<Option<DirectRefTrack>> {
    let direct_rc_ty = find_direct_rc_ty(cx.table, pointee_ty);
    let is_rc = direct_rc_ty.is_some();
    let mut tracked: BTreeMap<ValueId, DirectRefTrack> = BTreeMap::new();
    let mut queue: Vec<ValueId> = Vec::new();
    let mut ret_carrier: Option<DirectRefTrack> = None;
    tracked.insert(root_val, root_state);
    queue.push(root_val);

    let record_state = |tracked: &mut BTreeMap<ValueId, DirectRefTrack>,
                        queue: &mut Vec<ValueId>,
                        res: ValueId,
                        next: DirectRefTrack|
     -> bool {
        match tracked.get(&res).copied() {
            None => {
                tracked.insert(res, next);
                queue.push(res);
                true
            }
            Some(prev) if prev == next => true,
            Some(DirectRefTrack::CopyAgg {
                agg_ty: prev_ty,
                ref_fields_mask: prev_mask,
            }) => {
                if let DirectRefTrack::CopyAgg {
                    agg_ty: next_ty,
                    ref_fields_mask: next_mask,
                } = next
                {
                    if prev_ty == next_ty {
                        let merged = prev_mask | next_mask;
                        if merged != prev_mask {
                            tracked.insert(
                                res,
                                DirectRefTrack::CopyAgg {
                                    agg_ty: prev_ty,
                                    ref_fields_mask: merged,
                                },
                            );
                            queue.push(res);
                        }
                        return true;
                    }
                }
                false
            }
            Some(_) => false,
        }
    };

    while let Some(v) = queue.pop() {
        let state = tracked[&v];
        if cx.audit_idx.term_escapes.contains(&v) {
            if depth == 0 {
                return None;
            }
            if !value_only_returns_in_terminators(cx.func, v) {
                return None;
            }
            match state {
                DirectRefTrack::Ref
                | DirectRefTrack::CopyAgg { .. }
                | DirectRefTrack::OptCopyAgg { .. } => {
                    if let Some(prev) = ret_carrier {
                        if prev != state {
                            return None;
                        }
                    } else {
                        ret_carrier = Some(state);
                    }
                }
                DirectRefTrack::BorrowedCopyAgg { .. } => return None,
            }
        }
        if let Some(targets) = cx.audit_idx.edge_targets.get(&v) {
            if !allow_term_block_params {
                return None;
            }
            for &target_param in targets {
                let tp_ty = cx.func.ty(target_param)?;
                let ty_ok = match state {
                    DirectRefTrack::Ref => cx.table.pointee(tp_ty) == Some(pointee_ty),
                    DirectRefTrack::CopyAgg { agg_ty, .. } => tp_ty == agg_ty,
                    DirectRefTrack::BorrowedCopyAgg { agg_ty, .. } => {
                        cx.table.pointee(tp_ty) == Some(agg_ty)
                    }
                    DirectRefTrack::OptCopyAgg { enum_ty, .. } => tp_ty == enum_ty,
                };
                if !ty_ok || !record_state(&mut tracked, &mut queue, target_param, state) {
                    return None;
                }
            }
        }
        let Some(sites) = cx.audit_idx.ops_by_val.get(&v) else {
            continue;
        };
        for &(bi, oi) in sites {
            let op = cx.func.blocks[bi].op(oi)?;
            match state {
                DirectRefTrack::Ref => match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                        let res = op.result?;
                        if !record_state(&mut tracked, &mut queue, res, DirectRefTrack::Ref) {
                            return None;
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        to,
                        ..
                    } if *src == v && cx.table.pointee(*to) == Some(pointee_ty) => {
                        let res = op.result?;
                        if !record_state(&mut tracked, &mut queue, res, DirectRefTrack::Ref) {
                            return None;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: borrow_mut,
                    } if *src == v => {
                        let ok = path.as_slice() == [Proj::Deref]
                            || (!*borrow_mut
                                && direct_rc_ty.is_some_and(|rc_ty| {
                                    rc_ty != pointee_ty
                                        && matches!(
                                            path.as_slice(),
                                            [Proj::Deref, Proj::Field { field: 0, ty }]
                                                if find_direct_rc_ty(cx.table, *ty) == Some(rc_ty)
                                        )
                                }));
                        if !ok {
                            return None;
                        }
                        let res = op.result?;
                        if !record_state(&mut tracked, &mut queue, res, DirectRefTrack::Ref) {
                            return None;
                        }
                    }
                    OpKind::Deref(ptr) if *ptr == v => {}
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == v && path.is_empty() => {}
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field: None,
                        fields,
                    } => {
                        if depth == 0 && fields.as_slice() == [v] {
                            if let Some(opt_shape) = opt_direct_ref_shape_with_opaque(
                                Some(cx.func),
                                cx.table,
                                *ty,
                                cx.opaque_types,
                                Some(cx.opt_owned_map),
                            ) {
                                if opt_shape.some_variant == *variant
                                    && opt_shape.pointee_ty == pointee_ty
                                {
                                    let res = op.result?;
                                    if !audit_direct_ref_some_wrapper(cx, res, whole_forwards) {
                                        return None;
                                    }
                                    continue;
                                }
                            }
                        }
                        // Non-escaping immutable `Copy` struct/tuple aggregate wrapping `&T`
                        // (e.g. `ContentMatch { schema: &Rc<Schema>, id: MatchId }`).
                        if mutable || *variant != 0 || !is_copy_agg_ty(cx.table, *ty) {
                            return None;
                        }
                        let mut ref_fields_mask = 0u32;
                        for (fi, &fval) in fields.iter().enumerate() {
                            if let Some(&fstate) = tracked.get(&fval) {
                                if fstate != DirectRefTrack::Ref {
                                    return None;
                                }
                                ref_fields_mask |= 1u32 << fi;
                            }
                        }
                        if ref_fields_mask == 0 {
                            return None;
                        }
                        let res = op.result?;
                        if !record_state(
                            &mut tracked,
                            &mut queue,
                            res,
                            DirectRefTrack::CopyAgg {
                                agg_ty: *ty,
                                ref_fields_mask,
                            },
                        ) {
                            return None;
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        args,
                        semantic,
                        ..
                    } => {
                        let callee_std = match semantic {
                            CallSemantic::Standard(std_op) => Some(*std_op),
                            _ => cx
                                .index
                                .item_to_entry
                                .get(item)
                                .and_then(|&ei| cx.index.entries[ei].item)
                                .and_then(|it| match it.jir.semantic() {
                                    Some(BodySemantic::Standard(std_op)) => Some(std_op),
                                    _ => None,
                                }),
                        };
                        if is_rc && callee_std.is_some_and(|op| is_readonly_rc_std_op(op, args, v))
                        {
                            continue;
                        }
                        if depth == 0 {
                            let allowed_forward = (matches!(semantic, CallSemantic::Ordinary)
                                && callee_std.is_none())
                                || callee_std == Some(StandardOperation::SliceSortCmp);
                            if !allowed_forward {
                                return None;
                            }
                            for (pos, arg) in args.iter().enumerate() {
                                if *arg == v {
                                    whole_forwards.insert((*item, pos));
                                }
                            }
                        } else {
                            if !matches!(semantic, CallSemantic::Ordinary) || callee_std.is_some() {
                                return None;
                            }
                            for (pos, arg) in args.iter().enumerate() {
                                if *arg == v {
                                    let ret = audit_copy_agg_callee(
                                        cx,
                                        *item,
                                        pos,
                                        DirectRefTrack::Ref,
                                        pointee_ty,
                                        depth + 1,
                                        visited,
                                    )?;
                                    if let (Some(ret_state), Some(res)) = (ret, op.result) {
                                        if !record_state(&mut tracked, &mut queue, res, ret_state) {
                                            return None;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => return None,
                },
                DirectRefTrack::CopyAgg {
                    agg_ty,
                    ref_fields_mask,
                } => match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                        let res = op.result?;
                        if !record_state(&mut tracked, &mut queue, res, state) {
                            return None;
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        to,
                        ..
                    } if *src == v && *to == agg_ty => {
                        let res = op.result?;
                        if !record_state(&mut tracked, &mut queue, res, state) {
                            return None;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == v && path.is_empty() => {}
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    } if *base == v => {
                        if *field < 32 && (ref_fields_mask & (1u32 << *field)) != 0 {
                            if let Some(res) = op.result {
                                if !record_state(&mut tracked, &mut queue, res, DirectRefTrack::Ref)
                                {
                                    return None;
                                }
                            }
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if *src == v => {
                        if path.is_empty() {
                            let res = op.result?;
                            if !record_state(
                                &mut tracked,
                                &mut queue,
                                res,
                                DirectRefTrack::BorrowedCopyAgg {
                                    agg_ty,
                                    ref_fields_mask,
                                },
                            ) {
                                return None;
                            }
                        } else if matches!(
                            path.as_slice(),
                            [Proj::Field { field, .. }]
                                if *field >= 32 || (ref_fields_mask & (1u32 << *field)) == 0
                        ) {
                            // Borrowing an unrelated sibling field cannot observe or mutate the
                            // `DirectRef` slot field.
                        } else {
                            return None;
                        }
                    }
                    OpKind::Aggregate {
                        ty: enum_ty,
                        variant,
                        active_field: None,
                        fields,
                    } if is_copy_enum_ty(cx.table, *enum_ty) => {
                        let mut matched_field: Option<u32> = None;
                        for (fi, &fval) in fields.iter().enumerate() {
                            if let Some(&fstate) = tracked.get(&fval) {
                                if fstate != state || matched_field.is_some() {
                                    return None;
                                }
                                matched_field = Some(fi as u32);
                            }
                        }
                        let some_field = matched_field?;
                        let res = op.result?;
                        if !record_state(
                            &mut tracked,
                            &mut queue,
                            res,
                            DirectRefTrack::OptCopyAgg {
                                enum_ty: *enum_ty,
                                some_variant: *variant,
                                some_field,
                                agg_ty,
                                ref_fields_mask,
                            },
                        ) {
                            return None;
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    } => {
                        for (pos, arg) in args.iter().enumerate() {
                            if *arg == v {
                                let ret = audit_copy_agg_callee(
                                    cx,
                                    *item,
                                    pos,
                                    state,
                                    pointee_ty,
                                    depth + 1,
                                    visited,
                                )?;
                                if let (Some(ret_state), Some(res)) = (ret, op.result) {
                                    if !record_state(&mut tracked, &mut queue, res, ret_state) {
                                        return None;
                                    }
                                }
                            }
                        }
                    }
                    _ => return None,
                },
                DirectRefTrack::BorrowedCopyAgg {
                    agg_ty,
                    ref_fields_mask,
                } => match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                        let res = op.result?;
                        if !record_state(&mut tracked, &mut queue, res, state) {
                            return None;
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        to,
                        ..
                    } if *src == v && cx.table.pointee(*to) == Some(agg_ty) => {
                        let res = op.result?;
                        if !record_state(&mut tracked, &mut queue, res, state) {
                            return None;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == v && path.is_empty() => {}
                    OpKind::Deref(ptr) if *ptr == v => {
                        if let Some(res) = op.result {
                            if !record_state(
                                &mut tracked,
                                &mut queue,
                                res,
                                DirectRefTrack::CopyAgg {
                                    agg_ty,
                                    ref_fields_mask,
                                },
                            ) {
                                return None;
                            }
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if *src == v => {
                        if path.as_slice() == [Proj::Deref] {
                            let res = op.result?;
                            if !record_state(&mut tracked, &mut queue, res, state) {
                                return None;
                            }
                        } else if matches!(
                            path.as_slice(),
                            [Proj::Deref, Proj::Field { field, .. }]
                                if *field >= 32 || (ref_fields_mask & (1u32 << *field)) == 0
                        ) {
                            // Unrelated sibling field borrow.
                        } else {
                            return None;
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    } => {
                        for (pos, arg) in args.iter().enumerate() {
                            if *arg == v {
                                let ret = audit_copy_agg_callee(
                                    cx,
                                    *item,
                                    pos,
                                    state,
                                    pointee_ty,
                                    depth + 1,
                                    visited,
                                )?;
                                if let (Some(ret_state), Some(res)) = (ret, op.result) {
                                    if !record_state(&mut tracked, &mut queue, res, ret_state) {
                                        return None;
                                    }
                                }
                            }
                        }
                    }
                    _ => return None,
                },
                DirectRefTrack::OptCopyAgg {
                    enum_ty,
                    some_variant,
                    some_field,
                    agg_ty,
                    ref_fields_mask,
                } => match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                        let res = op.result?;
                        if !record_state(&mut tracked, &mut queue, res, state) {
                            return None;
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        to,
                        ..
                    } if *src == v && *to == enum_ty => {
                        let res = op.result?;
                        if !record_state(&mut tracked, &mut queue, res, state) {
                            return None;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == v && path.is_empty() => {}
                    OpKind::Discriminant(base) if *base == v => {}
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } if *base == v => {
                        let var = variant.unwrap_or(0);
                        if var == some_variant && *field == some_field {
                            if let Some(res) = op.result {
                                if !record_state(
                                    &mut tracked,
                                    &mut queue,
                                    res,
                                    DirectRefTrack::CopyAgg {
                                        agg_ty,
                                        ref_fields_mask,
                                    },
                                ) {
                                    return None;
                                }
                            }
                        } else if op
                            .result
                            .and_then(|r| cx.func.ty(r))
                            .is_some_and(|t| cx.table.is_zst(t))
                        {
                            // ZST variant/field projection cannot observe the reference field.
                        } else {
                            return None;
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if *src == v
                        && matches!(
                            path.as_slice(),
                            [Proj::Downcast { variant }, Proj::Field { field, .. }]
                                if *variant == some_variant && *field == some_field
                        ) =>
                    {
                        let res = op.result?;
                        if !record_state(
                            &mut tracked,
                            &mut queue,
                            res,
                            DirectRefTrack::BorrowedCopyAgg {
                                agg_ty,
                                ref_fields_mask,
                            },
                        ) {
                            return None;
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    } => {
                        for (pos, arg) in args.iter().enumerate() {
                            if *arg == v {
                                let ret = audit_copy_agg_callee(
                                    cx,
                                    *item,
                                    pos,
                                    state,
                                    pointee_ty,
                                    depth + 1,
                                    visited,
                                )?;
                                if let (Some(ret_state), Some(res)) = (ret, op.result) {
                                    if !record_state(&mut tracked, &mut queue, res, ret_state) {
                                        return None;
                                    }
                                }
                            }
                        }
                    }
                    _ => return None,
                },
            }
        }
    }

    Some(ret_carrier)
}

/// Audits that a `FlatParamKind::OptDirectRef` (`Option<&T>`) parameter is only ever copied/moved,
/// no-op dropped, discriminant-tested, projected via `Field(some_variant, some_field)` into an
/// audited non-escaping `DirectRef` use closure (with `allow_term_block_params = false` so a
/// cell allocated for `Field` cannot alias across loop iterations), or forwarded directly to
/// another callee closed interprocedurally.
fn audit_opt_direct_ref_param(
    cx: &RefAuditCx<'_>,
    param: ValueId,
    shape: &OptDirectRefShape,
) -> Option<BTreeSet<(ItemId, usize)>> {
    let mut tracked: BTreeSet<ValueId> = BTreeSet::from([param]);
    let mut queue: Vec<ValueId> = vec![param];
    let mut whole_forwards: BTreeSet<(ItemId, usize)> = BTreeSet::new();

    while let Some(v) = queue.pop() {
        if cx.audit_idx.term_escapes.contains(&v) || cx.audit_idx.edge_targets.contains_key(&v) {
            return None;
        }
        let Some(sites) = cx.audit_idx.ops_by_val.get(&v) else {
            continue;
        };
        for &(bi, oi) in sites {
            let op = cx.func.blocks[bi].op(oi)?;
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                    let res = op.result?;
                    if tracked.insert(res) {
                        queue.push(res);
                    }
                }
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == v && path.is_empty() => {}
                OpKind::Discriminant(base) if *base == v => {}
                OpKind::Field {
                    base,
                    variant: Some(variant),
                    field,
                } if *base == v && *variant == shape.some_variant && *field == shape.some_field => {
                    if let Some(res) = op.result {
                        let ref_forwards =
                            audit_direct_ref_param(cx, res, shape.pointee_ty, false, false)?;
                        whole_forwards.extend(ref_forwards);
                    }
                }
                OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    args,
                    semantic: CallSemantic::Ordinary,
                    ..
                } => {
                    let callee_is_std = cx
                        .index
                        .item_to_entry
                        .get(item)
                        .and_then(|&ei| cx.index.entries[ei].item)
                        .is_some_and(|it| {
                            matches!(it.jir.semantic(), Some(BodySemantic::Standard(_)))
                        });
                    if callee_is_std {
                        return None;
                    }
                    for (pos, arg) in args.iter().enumerate() {
                        if *arg == v {
                            whole_forwards.insert((*item, pos));
                        }
                    }
                }
                _ => return None,
            }
        }
    }

    Some(whole_forwards)
}

fn finalize_pending_candidate(
    cx: &CandidateBuildCx<'_>,
    entry: &PendingCandidate<'_>,
    optimized: bool,
) -> FinalizedPending {
    let kinds = param_kinds_for_shapes(&entry.shapes);
    let mut uses = if kinds.iter().any(Option::is_some) {
        param_use::summarize(entry.func, entry.types, &kinds)
    } else {
        vec![ParamUse::escapes(); kinds.len()]
    };
    if optimized {
        if let Some((interns, escaping_slices)) =
            escaping_slice_probe_targets(entry.func, entry.item, &kinds, &uses)
        {
            let updates = probe_slice_params(
                entry.func,
                entry.types,
                interns,
                cx.opts,
                uses.len(),
                &escaping_slices,
            );
            for (pos, param_use) in updates {
                uses[pos] = param_use;
            }
        }
    }

    let mut shapes = entry.shapes.clone();
    let is_slice_sort_item = matches!(
        entry.item.and_then(|item| item.jir.semantic()),
        Some(BodySemantic::Standard(
            StandardOperation::SliceSort | StandardOperation::SliceSortCmp
        ))
    );
    let mut fallback_positions: Vec<usize> = Vec::new();
    for (pos, shape_opt) in shapes.iter_mut().enumerate() {
        let Some(FlatParam {
            kind: FlatParamKind::ClosureFlat { node, .. },
            ..
        }) = shape_opt.as_ref()
        else {
            continue;
        };
        let Some(&param_val) = entry.func.params().get(pos) else {
            *shape_opt = None;
            continue;
        };
        if let Some(whole_forwards) =
            audit_closure_flat_param(entry.func, entry.types, param_val, node)
        {
            let access = if whole_forwards.is_empty() {
                WriteAccess::ReadOnly
            } else {
                WriteAccess::ForwardedOnly
            };
            uses[pos] = ParamUse::field_only(
                access,
                WrittenFields::NONE,
                whole_forwards.clone(),
                whole_forwards,
            );
        } else {
            let fallback = flat_param_fallback_without_closure_flat(
                entry.types,
                entry.func.values[param_val].ty,
                true,
                cx.opaque_types,
            )
            .filter(|s| {
                !is_slice_sort_item
                    || matches!(
                        s.kind,
                        FlatParamKind::Aggregate { .. } | FlatParamKind::ScalarRef { .. }
                    )
            });
            *shape_opt = fallback;
            if shape_opt.is_some() {
                fallback_positions.push(pos);
            } else {
                uses[pos] = ParamUse::escapes();
            }
        }
    }
    if !fallback_positions.is_empty() {
        let mut fb_kinds = vec![None; shapes.len()];
        let all_kinds = param_kinds_for_shapes(&shapes);
        for &pos in &fallback_positions {
            fb_kinds[pos] = all_kinds[pos];
        }
        let fb_uses = param_use::summarize(entry.func, entry.types, &fb_kinds);
        for pos in fallback_positions {
            uses[pos] = fb_uses[pos].clone();
        }
    }

    // Audit `DirectRef` (`&T` / `&mut T`) and `OptDirectRef` (`Option<&T>` -> `Option<T>`) where
    // `T` is a committed `rc_direct` `Rc`/`Arc` or a `PointerForm::Thin` indirect reference:
    // require zero slot mutation (`StoreThrough` / `RcMakeMut` / `RcDrop` / `RawView`), zero
    // address observation, and only direct-call forwards closed interprocedurally.
    let needs_ref_audit = shapes.iter().flatten().any(|s| {
        matches!(
            s.kind,
            FlatParamKind::DirectRef { .. } | FlatParamKind::OptDirectRef(_)
        )
    });
    if needs_ref_audit {
        let audit_idx = RefAuditIndex::build(entry.func);
        let ref_cx = RefAuditCx {
            func: entry.func,
            table: entry.types,
            index: cx.index,
            audit_idx: &audit_idx,
            opaque_types: cx.opaque_types,
            opt_owned_map: cx.index.tables[entry.table_idx].opt_direct_owned_map(),
        };
        for (pos, shape_opt) in shapes.iter_mut().enumerate() {
            let Some(&param_val) = entry.func.params().get(pos) else {
                if shape_opt
                    .as_ref()
                    .is_some_and(|s| s.is_direct_ref() || s.is_opt_direct_ref())
                {
                    *shape_opt = None;
                    uses[pos] = ParamUse::escapes();
                }
                continue;
            };
            let audited = match shape_opt.as_ref().map(|s| (s.ty, &s.kind)) {
                Some((pointee_ty, FlatParamKind::DirectRef { mutable })) => {
                    audit_direct_ref_param(&ref_cx, param_val, pointee_ty, *mutable, true)
                }
                Some((_, FlatParamKind::OptDirectRef(opt_shape))) => {
                    audit_opt_direct_ref_param(&ref_cx, param_val, opt_shape)
                }
                _ => continue,
            };
            if let Some(whole_forwards) = audited {
                // Neither `DirectRef` nor `OptDirectRef` writes back to `*param`, so copy-back is
                // always empty and unwind-safe (`WriteAccess::ReadOnly`). Interprocedural forward
                // agreement is enforced by `close_over_forwards_fast`.
                uses[pos] = ParamUse::field_only(
                    WriteAccess::ReadOnly,
                    WrittenFields::NONE,
                    whole_forwards.clone(),
                    whole_forwards,
                );
            } else {
                *shape_opt = None;
                uses[pos] = ParamUse::escapes();
            }
        }
    }

    let result_flag = ResultKindFlag::of(entry.eval_res.result.as_ref());
    let clear_result = match filter_param_shapes(
        cx,
        entry.name,
        entry.item.and_then(|it| it.jir.interns()),
        entry.func,
        entry.types,
        &mut shapes,
        result_flag,
        &uses,
    ) {
        Ok(clear_result) => clear_result,
        Err(decline) => return FinalizedPending::Decline(decline),
    };

    let caller_slice = cx
        .call_scan
        .callers
        .get(&entry.func.item)
        .map(Vec::as_slice);
    let allow_native_rc = cx.op_policy.native_rc();
    if !all_callers_agree_initial(
        cx.index,
        entry.table_idx,
        caller_slice,
        &shapes,
        &uses,
        cx.opaque_types,
        allow_native_rc,
    ) {
        // Instead of declining the entire callee when one aggregate parameter's type is not
        // spelled in a caller table, drop only the disagreeing parameter shapes so independent
        // parameters (such as `I64Pair` `u64` hash arguments) still flatten cleanly.
        if is_slice_sort_item
            || !strip_disagreeing_shapes_initial(
                cx.index,
                entry.table_idx,
                caller_slice,
                &mut shapes,
                &mut uses,
                cx.opaque_types,
                allow_native_rc,
            )
            || (!shapes.iter().any(Option::is_some)
                && (clear_result || entry.eval_res.result.is_none()))
        {
            return FinalizedPending::Decline(BoundaryDecline::NonCallReference);
        }
    }
    if shapes.iter().any(Option::is_some) {
        strip_mismatched_call_arg_shapes(cx, entry.func, caller_slice, &mut shapes, &mut uses);
        if !shapes.iter().any(Option::is_some) && (clear_result || entry.eval_res.result.is_none())
        {
            return FinalizedPending::Decline(BoundaryDecline::NonCallReference);
        }
    }

    let has_tagged_param = shapes
        .iter()
        .flatten()
        .any(|shape| shape.tagged().is_some());
    let tagged_leaf_consumer = has_tagged_param
        && scalar_leaf_result(entry.types, entry.func.sig.result)
        && entry.func.blocks.iter().all(|block| {
            block
                .all_ops()
                .all(|op| scalar_leaf_op(entry.types, entry.func, op))
        });

    FinalizedPending::Ready {
        shapes,
        uses,
        clear_result,
        tagged_leaf_consumer,
    }
}

fn build_candidates(
    cx: &CandidateBuildCx<'_>,
    plan: &mut PlannedAbi,
) -> BTreeMap<ItemId, Candidate> {
    let optimized = cx.opts.is_optimized();

    let validated: Vec<(usize, &JsName, &Func)> = cx
        .index
        .entries
        .iter()
        .enumerate()
        .filter_map(|(idx, entry)| {
            let func = entry.func.ok()?;
            plan.summary_validated(entry.name)
                .then_some((idx, entry.name, func))
        })
        .collect();

    let initial_evals: Vec<InitialCandidate<'_>> =
        if validated.len() > 32 && crate::par::num_threads() > 1 {
            // Evaluate highest-caller-count items first so result-use scans across popular
            // callees do not create tail stragglers while merging in canonical `BTreeMap` order.
            let mut order: Vec<usize> = (0..validated.len()).collect();
            order.sort_by(|&a, &b| {
                let ca = cx
                    .call_scan
                    .callers
                    .get(&validated[a].2.item)
                    .map_or(0, Vec::len);
                let cb = cx
                    .call_scan
                    .callers
                    .get(&validated[b].2.item)
                    .map_or(0, Vec::len);
                cb.cmp(&ca).then_with(|| a.cmp(&b))
            });
            let mapped = crate::par::map(&order, |&pos| {
                (pos, evaluate_initial_candidate(cx, validated[pos].0))
            });
            let mut slots: Vec<Option<InitialCandidate<'_>>> =
                (0..validated.len()).map(|_| None).collect();
            for (pos, eval) in mapped {
                slots[pos] = Some(eval);
            }
            slots
                .into_iter()
                .map(|slot| slot.expect("invariant: every validated index evaluated"))
                .collect()
        } else {
            validated
                .iter()
                .map(|&(entry_idx, _, _)| evaluate_initial_candidate(cx, entry_idx))
                .collect()
        };

    let mut pending: Vec<PendingCandidate<'_>> = Vec::new();
    for ((_, name, _), eval) in validated.into_iter().zip(initial_evals) {
        match eval {
            InitialCandidate::Skip => {}
            InitialCandidate::RejectReason(reason) => plan.record_reason(name, reason),
            InitialCandidate::Decline(reason) => {
                plan.decline(name.clone(), Decline::Boundary(reason));
            }
            InitialCandidate::Pending(cand) => pending.push(*cand),
        }
    }

    if pending.is_empty() {
        return BTreeMap::new();
    }

    let finalized: Vec<FinalizedPending> = if (pending.len() > 32
        || (optimized && pending.len() > 1))
        && crate::par::num_threads() > 1
    {
        // Summarize, probe, and filter heaviest functions first so dynamic work-stealing
        // avoids tail-straggler stalls while merging in exact canonical `pending` order.
        let mut order: Vec<usize> = (0..pending.len()).collect();
        order.sort_by(|&a, &b| {
            pending[b]
                .func
                .blocks
                .len()
                .cmp(&pending[a].func.blocks.len())
                .then_with(|| a.cmp(&b))
        });
        let mapped = crate::par::map(&order, |&idx| {
            (
                idx,
                finalize_pending_candidate(cx, &pending[idx], optimized),
            )
        });
        let mut slots: Vec<Option<FinalizedPending>> = (0..pending.len()).map(|_| None).collect();
        for (idx, res) in mapped {
            slots[idx] = Some(res);
        }
        slots
            .into_iter()
            .map(|slot| slot.expect("invariant: every pending index finalized"))
            .collect()
    } else {
        pending
            .iter()
            .map(|entry| finalize_pending_candidate(cx, entry, optimized))
            .collect()
    };

    let mut candidates: BTreeMap<ItemId, Candidate> = BTreeMap::new();
    for (entry, result) in pending.into_iter().zip(finalized) {
        let PendingCandidate {
            name,
            func,
            types,
            mut eval_res,
            canonical,
            ..
        } = entry;
        match result {
            FinalizedPending::Decline(decline) => {
                plan.decline(name.clone(), Decline::Boundary(decline));
            }
            FinalizedPending::Ready {
                shapes,
                uses,
                clear_result,
                tagged_leaf_consumer,
            } => {
                if clear_result {
                    eval_res.result = None;
                    eval_res.forwards.clear();
                }
                candidates.insert(
                    func.item,
                    Candidate {
                        name: name.clone(),
                        returns_zst: types.is_zst(func.sig.result),
                        uses,
                        shapes,
                        result: eval_res.result,
                        result_forward: ResultForwardInfo {
                            forwards: eval_res.forwards,
                            sites: eval_res.forward_sites,
                            hot: eval_res.hot_forward,
                        },
                        tagged_leaf_consumer,
                        canonical,
                    },
                );
            }
        }
    }
    candidates
}

fn prune_isolated_tagged(candidates: &mut BTreeMap<ItemId, Candidate>, optimized: bool) {
    let tagged = tagged_chain_members(candidates);
    for (item, candidate) in candidates.iter_mut() {
        let keep_isolated_result = optimized && candidate.result_forward.forwards.is_empty();
        if candidate
            .result
            .as_ref()
            .is_some_and(|result| result.tagged().is_some())
            && !tagged.results.contains(item)
            && !keep_isolated_result
        {
            candidate.result = None;
            candidate.result_forward.forwards.clear();
        }
        for (position, shape) in candidate.shapes.iter_mut().enumerate() {
            if shape.as_ref().is_some_and(|shape| shape.tagged().is_some())
                && !tagged.params.contains(&(*item, position))
            {
                *shape = None;
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "materializes solved flat candidates alongside dead caller-location strips"
)]
fn materialize_flat_candidates(
    index: &PartitionIndex<'_>,
    candidates: BTreeMap<ItemId, Candidate>,
    flat: &LookupMap<ItemId, Vec<bool>>,
    callers: &LookupMap<ItemId, Vec<usize>>,
    result_used: &LookupSet<ItemId>,
    dead_caller_loc: &BTreeSet<ItemId>,
    pool: &mut NamePool,
    plan: &mut PlannedAbi,
) {
    for (item, mut candidate) in candidates {
        if !result_forwards_survive_fast(&candidate.result_forward.forwards, flat) {
            candidate.result = None;
        }
        let params: Vec<Option<FlatParam>> = candidate
            .shapes
            .into_iter()
            .zip(&flat[&item])
            .map(|(shape, keep)| shape.filter(|_| *keep))
            .collect();
        if params.iter().all(Option::is_none) && candidate.result.is_none() {
            plan.decline(
                candidate.name,
                Decline::Boundary(BoundaryDecline::ParamEscapes),
            );
            continue;
        }
        let probe = FlatSig::from_parts(params, FlatReturnMode::Canonical);
        let has_outs = !probe.out_fields().is_empty();
        let mode = match candidate.result {
            Some(result) => FlatReturnMode::Direct(result),
            None if has_outs && candidate.returns_zst && !result_used.contains(&item) => {
                FlatReturnMode::OutFieldPrimary
            }
            None => FlatReturnMode::Canonical,
        };
        let sig = FlatSig::from_parts(probe.params, mode);
        let caller_slice = callers.get(&item).map_or(&[][..], Vec::as_slice);
        let target = if candidate.canonical {
            let clone = match pool.alloc_native_version(candidate.name.as_str()) {
                Ok(clone) => clone,
                Err(decline) => {
                    plan.decline(candidate.name, decline);
                    continue;
                }
            };
            plan.clones.insert(clone.clone(), candidate.name.clone());
            for &caller_idx in caller_slice {
                let caller = index.entries[caller_idx].name;
                plan.call_retargets
                    .entry(caller.clone())
                    .or_default()
                    .insert(item, clone.clone());
            }
            clone
        } else {
            candidate.name.clone()
        };
        plan.touched.insert(target.clone());
        if !caller_slice.is_empty() {
            let mut caller_names = BTreeSet::new();
            for &caller_idx in caller_slice {
                let caller = index.entries[caller_idx].name.clone();
                plan.touched.insert(caller.clone());
                caller_names.insert(caller);
            }
            plan.callers.insert(item, caller_names);
        }
        plan.select(&candidate.name, &sig);
        plan.names.insert(item, target);
        plan.flat.insert(item, sig);
        if !candidate.canonical && dead_caller_loc.contains(&item) {
            plan.stripped_caller_loc.insert(item);
        }
    }
}

/// Maps the compiler-wide decline vocabulary onto the physical report's terminal-state contract.
pub(super) fn terminal_reason(reason: &str) -> String {
    let category = reason.split('.').next().unwrap_or_default();
    let terminal = match category {
        "selected" | "not-considered" | "legality" | "boundary" | "cost" | "lower"
        | "validation" => return reason.to_owned(),
        "body" | "type" | "observe" | "op" | "kernel" | "std" | "drop" | "format" | "iterator"
        | "async" => "legality",
        "encode" => "lower",
        _ => "validation",
    };
    format!("{terminal}.{reason}")
}

fn allocate_spill_names_from_pool(registers: u32, pool: &mut NamePool) -> Option<Vec<JsName>> {
    let mut names = Vec::with_capacity(registers as usize);
    for register in 1..=registers {
        names.push(pool.alloc_suffixed(&spill_name(register))?);
    }
    Some(names)
}

#[cfg(test)]
pub(super) fn allocate_spill_names(
    registers: u32,
    table: &BTreeMap<JsName, LinkItem>,
) -> Option<Vec<JsName>> {
    if registers == 0 {
        return Some(Vec::new());
    }
    let mut pool = NamePool::from_table(table);
    allocate_spill_names_from_pool(registers, &mut pool)
}

/// Direct-call result-forwarding targets and hotness stats for a [`Candidate`].
#[derive(Default)]
pub(super) struct ResultForwardInfo {
    /// Direct-call parameter lanes that must survive for the result to remain field-only.
    pub(super) forwards: BTreeSet<(ItemId, usize)>,
    /// Number of static producer-call sites whose result crosses one of those edges.
    pub(super) sites: u32,
    /// Whether any such producer call is in a cyclic CFG region.
    pub(super) hot: bool,
}

/// One callee the plan is still considering.
pub(super) struct Candidate {
    pub(super) name: JsName,
    pub(super) returns_zst: bool,
    pub(super) shapes: Vec<Option<FlatParam>>,
    pub(super) result: Option<FlatResult>,
    pub(super) result_forward: ResultForwardInfo,
    /// Whether this function consumes a tagged parameter without another call/product boundary.
    pub(super) tagged_leaf_consumer: bool,
    pub(super) uses: Vec<ParamUse>,
    pub(super) canonical: bool,
}

/// Tagged result and leaf-parameter sites belonging to a whole-value direct-call edge.
#[derive(Default)]
pub(super) struct TaggedChains {
    pub(super) results: BTreeSet<ItemId>,
    pub(super) params: BTreeSet<(ItemId, usize)>,
}

/// Finds the minimal tagged ABI subgraph rooted at a returned value forwarded into a call.
pub(super) fn tagged_chain_members(candidates: &BTreeMap<ItemId, Candidate>) -> TaggedChains {
    let mut eligible: BTreeSet<(ItemId, usize)> = candidates
        .iter()
        .flat_map(|(item, candidate)| {
            candidate
                .shapes
                .iter()
                .enumerate()
                .filter_map(move |(position, shape)| {
                    let ParamUse::FieldOnly {
                        access, forwards, ..
                    } = candidate.uses.get(position)?
                    else {
                        return None;
                    };
                    (shape.as_ref().is_some_and(|shape| shape.tagged().is_some())
                        && !access.is_mutated()
                        && (candidate.tagged_leaf_consumer || !forwards.is_empty()))
                    .then_some((*item, position))
                })
        })
        .collect();
    loop {
        let before = eligible.len();
        let snapshot = eligible.clone();
        eligible.retain(|(item, position)| {
            let candidate = &candidates[item];
            candidate.tagged_leaf_consumer
                || matches!(
                    &candidate.uses[*position],
                    ParamUse::FieldOnly { forwards, .. }
                        if !forwards.is_empty()
                            && forwards.iter().all(|target| snapshot.contains(target))
                )
        });
        if eligible.len() == before {
            break;
        }
    }

    let mut reaches_leaf: BTreeSet<(ItemId, usize)> = eligible
        .iter()
        .copied()
        .filter(|(item, _)| candidates[item].tagged_leaf_consumer)
        .collect();
    loop {
        let before = reaches_leaf.len();
        for key in &eligible {
            if let ParamUse::FieldOnly { forwards, .. } = &candidates[&key.0].uses[key.1] {
                if !forwards.is_empty()
                    && forwards.iter().all(|target| eligible.contains(target))
                    && forwards.iter().any(|target| reaches_leaf.contains(target))
                {
                    reaches_leaf.insert(*key);
                }
            }
        }
        if reaches_leaf.len() == before {
            break;
        }
    }

    let mut chains = TaggedChains::default();
    let mut pending = Vec::new();
    for (item, candidate) in candidates {
        if candidate
            .result
            .as_ref()
            .is_some_and(|result| result.tagged().is_some())
            && !candidate.result_forward.forwards.is_empty()
            && (candidate.result_forward.sites >= 2 || candidate.result_forward.hot)
            && candidate
                .result_forward
                .forwards
                .iter()
                .all(|target| reaches_leaf.contains(target))
        {
            chains.results.insert(*item);
            pending.extend(candidate.result_forward.forwards.iter().copied());
        }
    }

    while let Some((item, position)) = pending.pop() {
        let Some(candidate) = candidates.get(&item) else {
            continue;
        };
        if !reaches_leaf.contains(&(item, position)) || !chains.params.insert((item, position)) {
            continue;
        }
        if !candidate.tagged_leaf_consumer {
            if let ParamUse::FieldOnly { forwards, .. } = &candidate.uses[position] {
                pending.extend(forwards.iter().copied());
            }
        }
    }
    chains
}

/// Whether an exported or indirect canonical entry point may coexist with one private flat body.
fn canonical_clone_allowed(
    semantic: Option<BodySemantic>,
    func: &Func,
    chunked: bool,
    excluded: bool,
    tracked_caller: bool,
) -> bool {
    !chunked
        && !excluded
        && !tracked_caller
        && func.sig.abi.spread.is_none()
        && !func.sig.abi.caller_location
        && !matches!(
            semantic,
            Some(
                BodySemantic::DropGlue { .. }
                    | BodySemantic::JsExport
                    | BodySemantic::JsExportUnchecked
                    | BodySemantic::JsExportOut
                    | BodySemantic::JsMarshalToJs
                    | BodySemantic::JsMarshalFromJs
                    | BodySemantic::JsCodecToJs
                    | BodySemantic::JsCodecFromJs,
            )
        )
        && !matches!(
            semantic,
            Some(BodySemantic::Standard(operation))
                if InterceptedOpPolicy::is_abi_flat_pinned(operation)
                    || matches!(
                        operation,
                        StandardOperation::SliceSort | StandardOperation::SliceSortCmp
                    )
        )
}

/// Why the callee may not have its calling convention changed, or `None`.
pub(super) fn refuses(
    linkage: Option<&Linkage>,
    semantic: Option<BodySemantic>,
    func: &Func,
    chunked: bool,
    ineligible: &BTreeSet<ItemId>,
) -> Option<BoundaryDecline> {
    let empty_dead_loc = BTreeSet::new();
    refuses_with_dead_loc(
        linkage,
        semantic,
        func,
        chunked,
        ineligible,
        &empty_dead_loc,
    )
}

fn refuses_with_dead_loc(
    linkage: Option<&Linkage>,
    semantic: Option<BodySemantic>,
    func: &Func,
    chunked: bool,
    ineligible: &BTreeSet<ItemId>,
    dead_caller_loc: &BTreeSet<ItemId>,
) -> Option<BoundaryDecline> {
    if chunked {
        return Some(BoundaryDecline::Chunks);
    }
    if linkage? != &Linkage::internal() {
        return Some(BoundaryDecline::Exported);
    }
    if func.sig.abi.spread.is_some()
        || (func.sig.abi.caller_location && !dead_caller_loc.contains(&func.item))
    {
        return Some(BoundaryDecline::SpreadAbi);
    }
    if matches!(
        semantic,
        Some(
            BodySemantic::DropGlue { .. }
                | BodySemantic::JsExport
                | BodySemantic::JsExportUnchecked
                | BodySemantic::JsExportOut
                | BodySemantic::JsMarshalToJs
                | BodySemantic::JsMarshalFromJs
                | BodySemantic::JsCodecToJs
                | BodySemantic::JsCodecFromJs,
        )
    ) {
        return Some(BoundaryDecline::NonCallReference);
    }
    if matches!(
        semantic,
        Some(BodySemantic::Standard(operation))
            if InterceptedOpPolicy::is_abi_flat_pinned(operation)
    ) {
        return Some(BoundaryDecline::NonCallReference);
    }
    if ineligible.contains(&func.item) {
        return Some(BoundaryDecline::NonCallReference);
    }
    None
}

/// Identifies escaping `ParamKind::Slice` parameters eligible for scratch intra-procedural probing
/// (only on callees containing unlowered `slice::Iter` / `TakeWhile`-like `Aggregate`/`RawView`
/// ops).
fn escaping_slice_probe_targets<'a>(
    func: &Func,
    item: Option<&'a LinkItem>,
    kinds: &[Option<ParamKind>],
    uses: &[ParamUse],
) -> Option<(&'a crate::jir::interns::Interns, Vec<usize>)> {
    let escaping_slices: Vec<usize> = kinds
        .iter()
        .zip(uses.iter())
        .enumerate()
        .filter_map(|(pos, (kind, use_))| {
            (*kind == Some(ParamKind::Slice) && use_.is_escaping()).then_some(pos)
        })
        .collect();
    if escaping_slices.is_empty() {
        return None;
    }
    let has_iter_like_ops = func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::Aggregate { .. } | OpKind::RawView { .. } | OpKind::CellStore { .. }
            )
        })
    });
    if !has_iter_like_ops {
        return None;
    }
    let interns = item.and_then(|it| it.jir.interns())?;
    Some((interns, escaping_slices))
}

/// Probes a scratch clone with lightweight intra-procedural optimization (`slice_iter` + 1-round
/// PEA/DCE) for `escaping_slices`, returning any `(param_pos, ParamUse)` entries that stopped
/// escaping after probing.
fn probe_slice_params(
    func: &Func,
    types: &TypeTable,
    interns: &crate::jir::interns::Interns,
    opts: &Opts,
    kinds_len: usize,
    escaping_slices: &[usize],
) -> Vec<(usize, ParamUse)> {
    let mut scratch = func.clone();
    let mut stats = crate::opt::OptStats::default();
    if crate::opt::optimize_for_inline_probe(&mut scratch, types, interns, opts, &mut stats)
        .is_err()
    {
        scratch = func.clone();
        let _ = crate::opt::slice_iter::run(&mut scratch, types);
    }
    if scratch.params().len() != func.params().len() {
        return Vec::new();
    }
    let mut probe_kinds: Vec<Option<ParamKind>> = vec![None; kinds_len];
    for &pos in escaping_slices {
        probe_kinds[pos] = Some(ParamKind::Slice);
    }
    let probe_uses = param_use::summarize(&scratch, types, &probe_kinds);
    let mut updates = Vec::new();
    for &pos in escaping_slices {
        if let Some(probed) = probe_uses.get(pos) {
            if !probed.is_escaping() {
                updates.push((pos, probed.clone()));
            }
        }
    }
    updates
}

fn call_arg_matches_shape(
    caller_func: &Func,
    caller_types: &TypeTable,
    args: &[ValueId],
    pos: usize,
    callee_param_ty: TypeId,
    shape: &FlatParam,
    semantic: &CallSemantic,
) -> bool {
    if args.is_empty()
        && matches!(
            semantic,
            CallSemantic::Standard(StandardOperation::SliceSortCmp)
        )
    {
        return true;
    }
    let Some(&arg) = args.get(pos) else {
        return false;
    };
    let Some(def) = caller_func.values.get(arg) else {
        return false;
    };
    if def.carrier != Carrier::Baseline {
        return false;
    }
    if def.ty == callee_param_ty {
        return true;
    }
    if shape.by_ref() {
        // Allow only a verified reference to the exact same pointee (for example `&mut T` passed
        // to `&T`), strictly rejecting CHA-devirtualized `TypeKind::Dynamic` receivers and raw
        // pointers where `OpKind::Deref(arg)` would fail JIR-R verification.
        let Some(desc) = caller_types.get(def.ty) else {
            return false;
        };
        matches!(
            desc.kind,
            TypeKind::Reference { pointee, mutable }
                if pointee == shape.ty && (!shape.mutable() || mutable)
        ) && desc.boundary() == PinnedBoundary::None
            && desc.js.transparent.is_none()
    } else {
        false
    }
}

/// Drops any individual candidate parameter shape whose direct call-site argument type in at least
/// one caller does not match the flattened parameter's expected JIR-R operand type (for example a
/// CHA-devirtualized `TypeKind::Dynamic` receiver passed to a `&Closure` callee parameter).
fn strip_mismatched_call_arg_shapes(
    cx: &CandidateBuildCx<'_>,
    callee_func: &Func,
    callers: Option<&[usize]>,
    shapes: &mut [Option<FlatParam>],
    uses: &mut [ParamUse],
) {
    let Some(callers) = callers else {
        return;
    };
    for &caller_idx in callers {
        let entry = &cx.index.entries[caller_idx];
        let Ok(caller_func) = entry.func else {
            continue;
        };
        let Some(table_idx) = entry.table_idx else {
            continue;
        };
        let caller_types = cx.index.tables[table_idx].table;
        let caller_index =
            cx.caller_indices[caller_idx].get_or_init(|| CallerResultIndex::build(caller_func));
        let sites = caller_index.calls_to(callee_func.item);
        let mut prev_block: Option<RBlockId> = None;
        for &(block_id, _) in sites {
            if prev_block == Some(block_id) {
                continue;
            }
            prev_block = Some(block_id);
            for op in caller_func.blocks[block_id].all_ops() {
                let OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    args,
                    semantic,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                if *item != callee_func.item || semantic.is_host() {
                    continue;
                }
                for (pos, (shape_opt, use_)) in shapes.iter_mut().zip(uses.iter_mut()).enumerate() {
                    let Some(shape) = shape_opt.as_ref() else {
                        continue;
                    };
                    let Some(&callee_param_ty) = callee_func.sig.arguments.get(pos) else {
                        *shape_opt = None;
                        *use_ = ParamUse::escapes();
                        continue;
                    };
                    if !call_arg_matches_shape(
                        caller_func,
                        caller_types,
                        args,
                        pos,
                        callee_param_ty,
                        shape,
                        semantic,
                    ) {
                        *shape_opt = None;
                        *use_ = ParamUse::escapes();
                    }
                }
            }
        }
    }
}

/// Whether `cached` agrees on initial candidate shapes (deferring `store_view_ty` checks for
/// `&mut Struct` params that still have `whole_forwards` until interprocedural `written_mask`
/// propagation narrows them).
fn caller_types_agree_initial(
    cached: &CachedTypeTable<'_>,
    same_table_as_callee: bool,
    shapes: &[Option<FlatParam>],
    uses: &[ParamUse],
    opaque_types: Option<&BTreeSet<TypeId>>,
    allow_native_rc: bool,
) -> bool {
    shapes.iter().zip(uses).all(|(shape, use_)| {
        let Some(shape) = shape else { return true };
        let has_whole_forwards = matches!(
            use_,
            ParamUse::FieldOnly { whole_forwards, .. } if !whole_forwards.is_empty()
        );
        let defer_copy_back = matches!(
            shape.kind,
            FlatParamKind::Aggregate {
                access: ParamAccess::MutRef { .. },
                ..
            }
        ) && has_whole_forwards;
        plan_shape_agrees_with_ref_check(
            cached.table,
            Some(cached.interns),
            shape,
            !defer_copy_back,
            opaque_types,
            allow_native_rc,
            same_table_as_callee,
            |field| cached.has_store_view_ty(field),
        )
    })
}

/// Checks every caller's type table against `shapes`, deduplicating identical borrowed
/// `TypeTable` instances across callers from the same crate/CGU.
fn all_callers_agree_initial(
    index: &PartitionIndex<'_>,
    callee_table_idx: usize,
    callers: Option<&[usize]>,
    shapes: &[Option<FlatParam>],
    uses: &[ParamUse],
    opaque_types: Option<&BTreeSet<TypeId>>,
    allow_native_rc: bool,
) -> bool {
    let Some(callers) = callers else {
        return true;
    };
    let mut seen_tables = SmallTableSet::new();
    callers.iter().all(|&caller_idx| {
        let Some(table_idx) = index.entries[caller_idx].table_idx else {
            return false;
        };
        if !seen_tables.insert(table_idx) {
            return true;
        }
        caller_types_agree_initial(
            &index.tables[table_idx],
            table_idx == callee_table_idx,
            shapes,
            uses,
            opaque_types,
            allow_native_rc,
        )
    })
}

/// Drops any individual `shapes[i]` that disagrees with at least one caller's type table,
/// returning `false` if any caller lacks a type table (fail closed).
fn strip_disagreeing_shapes_initial(
    index: &PartitionIndex<'_>,
    callee_table_idx: usize,
    callers: Option<&[usize]>,
    shapes: &mut [Option<FlatParam>],
    uses: &mut [ParamUse],
    opaque_types: Option<&BTreeSet<TypeId>>,
    allow_native_rc: bool,
) -> bool {
    let Some(callers) = callers else {
        return true;
    };
    let mut seen_tables = SmallTableSet::new();
    for &caller_idx in callers {
        let Some(table_idx) = index.entries[caller_idx].table_idx else {
            return false;
        };
        if !seen_tables.insert(table_idx) {
            continue;
        }
        let cached = &index.tables[table_idx];
        let same_table = table_idx == callee_table_idx;
        for (shape_opt, use_) in shapes.iter_mut().zip(uses.iter_mut()) {
            let Some(shape) = shape_opt.as_ref() else {
                continue;
            };
            let has_whole_forwards = matches!(
                use_,
                ParamUse::FieldOnly { whole_forwards, .. } if !whole_forwards.is_empty()
            );
            let defer_copy_back = matches!(
                shape.kind,
                FlatParamKind::Aggregate {
                    access: ParamAccess::MutRef { .. },
                    ..
                }
            ) && has_whole_forwards;
            if !plan_shape_agrees_with_ref_check(
                cached.table,
                Some(cached.interns),
                shape,
                !defer_copy_back,
                opaque_types,
                allow_native_rc,
                same_table,
                |field| cached.has_store_view_ty(field),
            ) {
                *shape_opt = None;
                *use_ = ParamUse::escapes();
            }
        }
    }
    true
}

/// Closes parameter forwarding, narrows per-field `&mut Struct` `written_mask`s across direct-call
/// `whole_forwards`, and re-checks caller `store_view_ty` agreement on the narrowed masks.
fn solve_params_and_written_masks(
    index: &PartitionIndex<'_>,
    callers: &LookupMap<ItemId, Vec<usize>>,
    invoke_call_sites: &LookupSet<ItemId>,
    effects: &Summaries,
    opaque_types: Option<&BTreeSet<TypeId>>,
    candidates: &mut BTreeMap<ItemId, Candidate>,
) -> LookupMap<ItemId, Vec<bool>> {
    // Map each `SliceSortCmp` item to the `SliceSort` items that call it so we never flatten a
    // comparator whose `SliceSort` wrapper could not flatten its matching `is_less` parameter.
    let mut sort_cmp_callers: LookupMap<ItemId, Vec<ItemId>> = LookupMap::new();
    for entry in &index.entries {
        if !matches!(
            entry.item.and_then(|it| it.jir.semantic()),
            Some(BodySemantic::Standard(StandardOperation::SliceSort))
        ) {
            continue;
        }
        let Ok(func) = entry.func else { continue };
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
                    ..
                } = &op.kind
                {
                    let list = sort_cmp_callers.entry(*item).or_default();
                    if !list.contains(&func.item) {
                        list.push(func.item);
                    }
                }
            }
        }
    }

    loop {
        let flat = close_over_forwards_fast(candidates);
        propagate_mut_ref_written_masks(candidates, &flat);

        // Verify caller `store_view_ty` agreement on the narrowed `written_mask` of every
        // surviving `&mut Struct` parameter, drop any surviving written `&mut` on `copy_back_unsafe`
        // or `SliceSort`/`SliceSortCmp` callees, and keep `SliceSort`/`SliceSortCmp` comparator
        // flattening synchronized 1:1.
        let mut dropped = Vec::new();
        for (&item, candidate) in candidates.iter() {
            let entry_opt = index.item_to_entry.get(&item).map(|&ei| &index.entries[ei]);
            let semantic = entry_opt
                .and_then(|e| e.item)
                .and_then(|it| it.jir.semantic());
            let is_slice_sort = matches!(
                semantic,
                Some(BodySemantic::Standard(
                    StandardOperation::SliceSort | StandardOperation::SliceSortCmp
                ))
            );
            let copy_back_unsafe = !effects
                .usable(&candidate.name)
                .is_some_and(|summary| !summary.may_unwind)
                || invoke_call_sites.contains(&item);
            let item_callers = callers.get(&item);
            let callee_table_idx = entry_opt.and_then(|e| e.table_idx);
            for (pos, (shape_opt, &kept)) in candidate.shapes.iter().zip(&flat[&item]).enumerate() {
                if !kept {
                    continue;
                }
                let Some(shape) = shape_opt else { continue };
                if matches!(
                    semantic,
                    Some(BodySemantic::Standard(StandardOperation::SliceSortCmp))
                ) {
                    let n = candidate.shapes.len();
                    if pos == 0 && n >= 3 {
                        if let Some(sort_items) = sort_cmp_callers.get(&item) {
                            let all_sort_callers_flat = sort_items.iter().all(|sort_item| {
                                flat.get(sort_item)
                                    .and_then(|flags| flags.get(1))
                                    .copied()
                                    .unwrap_or(false)
                                    && candidates
                                        .get(sort_item)
                                        .and_then(|c| c.shapes.get(1))
                                        .and_then(Option::as_ref)
                                        .is_some_and(|s| s == shape)
                            });
                            if !all_sort_callers_flat {
                                dropped.push((item, pos));
                                continue;
                            }
                        }
                    } else if n >= 2 && pos >= n - 2 {
                        let other = if pos == n - 2 { n - 1 } else { n - 2 };
                        let pair_kept = flat[&item].get(other).copied().unwrap_or(false)
                            && candidate
                                .shapes
                                .get(other)
                                .and_then(Option::as_ref)
                                .is_some_and(|s| s == shape);
                        if !pair_kept {
                            dropped.push((item, pos));
                            continue;
                        }
                    }
                }
                let has_written_copy_back = matches!(
                    shape.kind,
                    FlatParamKind::Aggregate {
                        access: ParamAccess::MutRef { written_mask },
                        ..
                    } if written_mask != 0
                ) || matches!(
                    shape.kind,
                    FlatParamKind::ScalarRef {
                        access: super::shapes::ScalarRefAccess::MutWritten,
                    } | FlatParamKind::MutEnum { written: true, .. }
                );
                if has_written_copy_back && (copy_back_unsafe || is_slice_sort) {
                    dropped.push((item, pos));
                    continue;
                }
                if !matches!(
                    shape.kind,
                    FlatParamKind::Aggregate {
                        access: ParamAccess::MutRef { written_mask },
                        ..
                    } if written_mask != 0
                ) {
                    continue;
                }
                let Some(item_callers) = item_callers else {
                    continue;
                };
                let mut seen_tables = SmallTableSet::new();
                let ok = item_callers.iter().all(|&caller_idx| {
                    let Some(table_idx) = index.entries[caller_idx].table_idx else {
                        return false;
                    };
                    if !seen_tables.insert(table_idx) {
                        return true;
                    }
                    let cached = &index.tables[table_idx];
                    shape_agrees_with_ref_check(
                        cached.table,
                        shape,
                        true,
                        opaque_types,
                        callee_table_idx == Some(table_idx),
                        |field| cached.has_store_view_ty(field),
                    )
                });
                if !ok {
                    dropped.push((item, pos));
                }
            }
        }
        if dropped.is_empty() {
            return flat;
        }
        for (item, pos) in dropped {
            if let Some(candidate) = candidates.get_mut(&item) {
                candidate.shapes[pos] = None;
            }
        }
    }
}

/// Least fixpoint over `whole_forwards` computing the exact per-field `written_mask` of every
/// surviving `&mut Struct` (`Aggregate`) parameter.
fn propagate_mut_ref_written_masks(
    candidates: &mut BTreeMap<ItemId, Candidate>,
    flat: &LookupMap<ItemId, Vec<bool>>,
) {
    let mut masks: LookupMap<(ItemId, usize), u16> = LookupMap::new();
    let mut active_forwards: Vec<(ItemId, usize)> = Vec::new();
    for (&item, candidate) in candidates.iter() {
        let Some(kept_flags) = flat.get(&item) else {
            continue;
        };
        for (pos, (shape_opt, use_)) in candidate.shapes.iter().zip(&candidate.uses).enumerate() {
            if !kept_flags.get(pos).copied().unwrap_or(false) {
                continue;
            }
            let Some(shape) = shape_opt else { continue };
            let FlatParamKind::Aggregate { passed, .. } = &shape.kind else {
                continue;
            };
            let seed = match use_ {
                ParamUse::FieldOnly {
                    access,
                    written_fields,
                    whole_forwards,
                    ..
                } => {
                    if !whole_forwards.is_empty() {
                        active_forwards.push((item, pos));
                    }
                    if access.is_written() {
                        match written_fields {
                            WrittenFields::Mask(mask) => *mask,
                            WrittenFields::All => ParamAccess::all_written_mask(passed),
                        }
                    } else {
                        0
                    }
                }
                ParamUse::Escapes => 0,
            };
            masks.insert((item, pos), seed & ParamAccess::all_written_mask(passed));
        }
    }

    if !active_forwards.is_empty() {
        loop {
            let mut changed = false;
            for &(item, pos) in &active_forwards {
                let candidate = &candidates[&item];
                let Some(&cur_mask) = masks.get(&(item, pos)) else {
                    continue;
                };
                let ParamUse::FieldOnly { whole_forwards, .. } = &candidate.uses[pos] else {
                    continue;
                };
                let Some(shape) = candidate.shapes[pos].as_ref() else {
                    continue;
                };
                let FlatParamKind::Aggregate {
                    field_tys, passed, ..
                } = &shape.kind
                else {
                    continue;
                };
                let all_mask = ParamAccess::all_written_mask(passed);
                let mut next_mask = cur_mask;
                for &(callee, cpos) in whole_forwards {
                    let compatible_callee = candidates
                        .get(&callee)
                        .and_then(|c| c.shapes.get(cpos))
                        .and_then(Option::as_ref)
                        .is_some_and(|cs| {
                            cs.ty == shape.ty
                                && matches!(
                                    &cs.kind,
                                    FlatParamKind::Aggregate {
                                        field_tys: cf,
                                        ..
                                    } if cf == field_tys
                                )
                        });
                    if compatible_callee {
                        if let Some(&callee_mask) = masks.get(&(callee, cpos)) {
                            next_mask |= callee_mask & all_mask;
                        } else {
                            next_mask |= all_mask;
                        }
                    } else {
                        next_mask |= all_mask;
                    }
                }
                if next_mask != cur_mask {
                    masks.insert((item, pos), next_mask);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    for (&item, candidate) in candidates.iter_mut() {
        for (pos, shape_opt) in candidate.shapes.iter_mut().enumerate() {
            let Some(shape) = shape_opt else { continue };
            if matches!(
                shape.kind,
                FlatParamKind::Aggregate {
                    access: ParamAccess::MutRef { .. },
                    ..
                }
            ) {
                if let Some(&mask) = masks.get(&(item, pos)) {
                    shape.set_written_mask(mask);
                }
            }
        }
    }
}

enum CallerResultStatus {
    Unboxed(ResultUse),
    Escaping,
    Incompatible,
}

/// Verifies that `types` agrees with `result`'s shape when `types` comes from a different CGU
/// `TypeTable` than the callee.
fn caller_result_shape_agrees(
    types: &TypeTable,
    interns: Option<&crate::jir::interns::Interns>,
    result: &FlatResult,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> bool {
    match &result.kind {
        FlatResultKind::I64Pair => crate::lower::js::i64_pair::is_i64(types, result.ty),
        FlatResultKind::Sentinel(sentinel) => {
            sentinel_result_shape_with_opaque(types, result.ty, opaque_types).as_ref()
                == Some(sentinel)
        }
        FlatResultKind::NicheProduct(niche) => {
            niche_product_result_shape_with_opaque(types, result.ty, opaque_types).as_ref()
                == Some(niche)
        }
        FlatResultKind::Slice { .. } => {
            slice_result_shape_with_opaque(types, result.ty, opaque_types).is_some()
        }
        FlatResultKind::ByValueRef { pointee } => {
            by_value_ref_result_shape(types, interns, result.ty).is_some_and(
                |r| matches!(r.kind, FlatResultKind::ByValueRef { pointee: p } if p == *pointee),
            )
        }
        FlatResultKind::ByValueOptRef(shape) => {
            by_value_opt_ref_result_shape(types, interns, result.ty).as_ref() == Some(shape)
        }
        FlatResultKind::Tagged(tagged) => {
            tagged_result_shape_with_opaque(types, result.ty, opaque_types).as_ref() == Some(tagged)
        }
        FlatResultKind::Recursive(recursive) => {
            recursive_shape_with_opaque(types, result.ty, opaque_types).as_ref() == Some(recursive)
        }
        FlatResultKind::Aggregate { field_tys, .. } => {
            !opaque_types.is_some_and(|set| {
                set.contains(&result.ty) || set.contains(&types.peeled(result.ty))
            }) && candidates::scalar_shape(types, result.ty)
                .is_some_and(|shape| shape.fields == *field_tys)
                && candidates::field_reads_resolve(types, result.ty, 0, field_tys.len())
        }
    }
}

/// Whether `caller` can rebuild this result and every use of a result from `callee` is field-only.
fn caller_accepts_result(
    cx: &CandidateBuildCx<'_>,
    caller_idx: usize,
    callee: ItemId,
    result: &FlatResult,
    verified_tables: &mut SmallTableSet,
) -> CallerResultStatus {
    let entry = &cx.index.entries[caller_idx];
    let Some(table_idx) = entry.table_idx else {
        return CallerResultStatus::Incompatible;
    };
    let Ok(func) = entry.func else {
        return CallerResultStatus::Incompatible;
    };
    let types = cx.index.tables[table_idx].table;
    let interns = Some(cx.index.tables[table_idx].interns);

    if verified_tables.insert(table_idx)
        && !caller_result_shape_agrees(types, interns, result, cx.opaque_types)
    {
        return CallerResultStatus::Incompatible;
    }

    let caller_index = cx.caller_indices[caller_idx].get_or_init(|| CallerResultIndex::build(func));
    caller_accepts_result_core(
        entry.item,
        func,
        types,
        caller_index,
        callee,
        result,
        cx.allow_sentinel,
        cx.potential_params,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared core for caller_accepts_result and incremental caller-profile verification"
)]
fn caller_accepts_result_core(
    caller_item: Option<&LinkItem>,
    func: &Func,
    types: &TypeTable,
    caller_index: &CallerResultIndex,
    callee: ItemId,
    result: &FlatResult,
    allow_sentinel: bool,
    potential_params: &LookupMap<ItemId, Vec<Option<FlatParam>>>,
) -> CallerResultStatus {
    let call_sites = caller_index.calls_to(callee);

    match &result.kind {
        FlatResultKind::I64Pair => {
            if call_sites.is_empty() {
                return CallerResultStatus::Incompatible;
            }
            for &(_, res_opt) in call_sites {
                if let Some(value) = res_opt {
                    let Some(definition) = func.values.get(value) else {
                        return CallerResultStatus::Incompatible;
                    };
                    if definition.ty != result.ty || definition.carrier != Carrier::Baseline {
                        return CallerResultStatus::Incompatible;
                    }
                }
            }
            return CallerResultStatus::Unboxed(ResultUse {
                read: true,
                ..ResultUse::default()
            });
        }
        FlatResultKind::Sentinel(sentinel) => {
            let caller_returns_same_sentinel = func.sig.result == result.ty
                && !caller_item.is_some_and(|item| item.linkage.is_exported());
            let mut use_ = ResultUse::default();
            for &(_, res_opt) in call_sites {
                let Some(value) = res_opt else {
                    use_.read = true;
                    continue;
                };
                let Some(definition) = func.values.get(value) else {
                    return CallerResultStatus::Incompatible;
                };
                if definition.ty != result.ty || definition.carrier != Carrier::Baseline {
                    return CallerResultStatus::Incompatible;
                }
                if sentinel_result_site_unboxed(
                    func,
                    caller_index,
                    types,
                    value,
                    sentinel,
                    caller_returns_same_sentinel,
                ) {
                    use_.read = true;
                }
            }
            return CallerResultStatus::Unboxed(use_);
        }
        FlatResultKind::NicheProduct(niche) => {
            let caller_returns_same_niche = func.sig.result == result.ty
                && !caller_item.is_some_and(|item| item.linkage.is_exported());
            let mut use_ = ResultUse::default();
            for &(_, res_opt) in call_sites {
                let Some(value) = res_opt else {
                    use_.read = true;
                    continue;
                };
                let Some(definition) = func.values.get(value) else {
                    return CallerResultStatus::Incompatible;
                };
                if definition.ty != result.ty || definition.carrier != Carrier::Baseline {
                    return CallerResultStatus::Incompatible;
                }
                if niche_product_result_site_unboxed(
                    func,
                    caller_index,
                    types,
                    value,
                    niche,
                    caller_returns_same_niche,
                ) {
                    use_.read = true;
                }
            }
            return CallerResultStatus::Unboxed(use_);
        }
        FlatResultKind::ByValueRef { pointee } => {
            let mut use_ = ResultUse::default();
            for &(_, res_opt) in call_sites {
                let Some(value) = res_opt else {
                    use_.read = true;
                    continue;
                };
                let Some(definition) = func.values.get(value) else {
                    return CallerResultStatus::Incompatible;
                };
                if definition.ty != result.ty || definition.carrier != Carrier::Baseline {
                    return CallerResultStatus::Incompatible;
                }
                if !by_value_ref_site_ok(func, caller_index, value, result.ty, *pointee) {
                    return CallerResultStatus::Escaping;
                }
                use_.read = true;
            }
            return CallerResultStatus::Unboxed(use_);
        }
        FlatResultKind::ByValueOptRef(shape) => {
            let mut use_ = ResultUse::default();
            for &(_, res_opt) in call_sites {
                let Some(value) = res_opt else {
                    use_.read = true;
                    continue;
                };
                let Some(definition) = func.values.get(value) else {
                    return CallerResultStatus::Incompatible;
                };
                if definition.ty != result.ty || definition.carrier != Carrier::Baseline {
                    return CallerResultStatus::Incompatible;
                }
                if !by_value_opt_ref_site_ok(func, caller_index, types, value, *shape) {
                    return CallerResultStatus::Escaping;
                }
                use_.read = true;
            }
            return CallerResultStatus::Unboxed(use_);
        }
        FlatResultKind::Tagged(tagged) if allow_sentinel && tagged.is_small_virtual_enum(types) => {
            let caller_returns_same_tagged = func.sig.result == result.ty
                && !caller_item.is_some_and(|item| item.linkage.is_exported());
            let mut use_ = ResultUse::default();
            for &(_, res_opt) in call_sites {
                let Some(value) = res_opt else {
                    use_.read = true;
                    continue;
                };
                let Some(definition) = func.values.get(value) else {
                    return CallerResultStatus::Incompatible;
                };
                if definition.ty != result.ty || definition.carrier != Carrier::Baseline {
                    return CallerResultStatus::Incompatible;
                }
                if tagged_result_site_unboxed(
                    func,
                    caller_index,
                    types,
                    value,
                    tagged,
                    caller_returns_same_tagged,
                ) {
                    use_.read = true;
                }
            }
            return CallerResultStatus::Unboxed(use_);
        }
        FlatResultKind::Slice { .. }
        | FlatResultKind::Tagged(_)
        | FlatResultKind::Recursive(_)
        | FlatResultKind::Aggregate { .. } => {}
    }

    let mut loop_depths = None;
    let mut use_ = ResultUse::default();
    let mut escaped = false;
    for &(block_id, res_opt) in call_sites {
        let Some(value) = res_opt else { continue };
        let Some(definition) = func.values.get(value) else {
            return CallerResultStatus::Incompatible;
        };
        if definition.ty != result.ty || definition.carrier != Carrier::Baseline {
            return CallerResultStatus::Incompatible;
        }
        let observed = if result.is_slice() {
            slice_only_value_indexed(func, caller_index, types, value, result, potential_params)
        } else {
            field_only_value_indexed(func, caller_index, value, result, potential_params)
        };
        let Some(observed) = observed else {
            escaped = true;
            continue;
        };
        use_.read |= observed.read;
        if !observed.forwards.is_empty() {
            use_.forward_sites += 1;
            if !use_.hot_forward {
                let depths = loop_depths
                    .get_or_insert_with(|| crate::analysis::alloc_sites::loop_depths(func));
                use_.hot_forward = depths.get(block_id).is_some_and(|depth| *depth > 0);
            }
        }
        use_.forwards.extend(observed.forwards);
    }
    if escaped {
        CallerResultStatus::Escaping
    } else {
        CallerResultStatus::Unboxed(use_)
    }
}

/// Compact deterministic `ValueId` set that avoids heap allocations for the common `<= 4`
/// alias chain case and spills to a [`BTreeSet`] for larger sets.
enum AliasSet {
    Inline { items: [ValueId; 4], len: u8 },
    Spilled(BTreeSet<ValueId>),
}

impl AliasSet {
    #[inline]
    fn singleton(value: ValueId) -> Self {
        Self::Inline {
            items: [value, value, value, value],
            len: 1,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len as usize,
            Self::Spilled(set) => set.len(),
        }
    }

    #[inline]
    fn contains(&self, value: &ValueId) -> bool {
        match self {
            Self::Inline { items, len } => items[..*len as usize].contains(value),
            Self::Spilled(set) => set.contains(value),
        }
    }

    #[inline]
    fn insert(&mut self, value: ValueId) -> bool {
        match self {
            Self::Inline { items, len } => {
                let n = *len as usize;
                if items[..n].contains(&value) {
                    return false;
                }
                if n < items.len() {
                    items[n] = value;
                    *len += 1;
                    return true;
                }
                let mut set: BTreeSet<ValueId> = items.iter().copied().collect();
                let inserted = set.insert(value);
                *self = Self::Spilled(set);
                inserted
            }
            Self::Spilled(set) => set.insert(value),
        }
    }

    #[cfg(test)]
    #[inline]
    fn any(&self, mut pred: impl FnMut(ValueId) -> bool) -> bool {
        match self {
            Self::Inline { items, len } => items[..*len as usize].iter().copied().any(pred),
            Self::Spilled(set) => set.iter().copied().any(&mut pred),
        }
    }
}

/// Field-sensitive uses of one prospective result-lane value.
#[derive(Default)]
pub(super) struct ResultUse {
    pub(super) read: bool,
    pub(super) forwards: BTreeSet<(ItemId, usize)>,
    pub(super) forward_sites: u32,
    pub(super) hot_forward: bool,
}

/// Collects the transitive alias set of `value` through `Move` (and `Copy` when `!needs_clone`)
/// plus non-entry block parameters using the prebuilt `CallerResultIndex` in O(uses).
fn collect_block_param_aliases(
    func: &Func,
    caller_index: &CallerResultIndex,
    value: ValueId,
    allow_copy: bool,
) -> (AliasSet, Vec<ValueId>) {
    let mut aliases = AliasSet::singleton(value);
    let mut queue = Vec::with_capacity(4);
    queue.push(value);
    let mut head = 0usize;
    while head < queue.len() {
        let cur = queue[head];
        head += 1;
        for &(bi, site) in caller_index.uses_of(cur) {
            if site != TERM_SITE {
                let Some(op) = func.blocks[bi].op(site as usize) else {
                    continue;
                };
                let matches = match &op.kind {
                    OpKind::Move(src) => *src == cur,
                    OpKind::Copy(src) if allow_copy => *src == cur,
                    _ => false,
                };
                if matches {
                    if let Some(res) = op.result {
                        if aliases.insert(res) {
                            queue.push(res);
                        }
                    }
                }
            } else {
                func.blocks[bi].term.for_each_target(|target| {
                    if target.block == RBlockId(0) {
                        return;
                    }
                    let Some(target_block) = func.blocks.get(target.block) else {
                        return;
                    };
                    for (pos, arg) in target.args.iter().enumerate() {
                        if *arg == cur {
                            if let Some(&param) = target_block.params.get(pos) {
                                if aliases.insert(param) {
                                    queue.push(param);
                                }
                            }
                        }
                    }
                });
            }
        }
    }
    (aliases, queue)
}

fn check_unboxed_enum_term(
    func: &Func,
    term: &RTerm,
    aliases: &AliasSet,
    caller_returns_same: bool,
    saw_use: &mut bool,
) -> bool {
    match term {
        RTerm::Return(Some(v)) if aliases.contains(v) => {
            if !caller_returns_same {
                return false;
            }
            *saw_use = true;
            true
        }
        RTerm::Goto(_) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
            if let RTerm::Switch { scrut, .. } = term {
                if aliases.contains(scrut) {
                    return false;
                }
            }
            let mut ok = true;
            term.for_each_target(|target| {
                if !ok {
                    return;
                }
                let Some(target_block) = func.blocks.get(target.block) else {
                    if target.args.iter().any(|a| aliases.contains(a)) {
                        ok = false;
                    }
                    return;
                };
                for (pos, arg) in target.args.iter().enumerate() {
                    if aliases.contains(arg)
                        && (target.block == RBlockId(0)
                            || target_block
                                .params
                                .get(pos)
                                .is_none_or(|p| !aliases.contains(p)))
                    {
                        ok = false;
                        return;
                    }
                }
            });
            ok
        }
        RTerm::Throw(Some(v)) if aliases.contains(v) => false,
        _ => true,
    }
}

/// Whether `value` (returned by a `SentinelResult` direct call) is consumed without escaping.
fn sentinel_result_site_unboxed(
    func: &Func,
    caller_index: &CallerResultIndex,
    types: &TypeTable,
    value: ValueId,
    sentinel: &SentinelResultShape,
    caller_returns_same_sentinel: bool,
) -> bool {
    let payload_needs_clone = sentinel.payload_needs_clone(types);
    let (aliases, queue) =
        collect_block_param_aliases(func, caller_index, value, !payload_needs_clone);
    if queue.iter().any(|&alias| {
        func.values
            .get(alias)
            .is_none_or(|d| d.ty != sentinel.ty || d.carrier != Carrier::Baseline)
    }) {
        return false;
    }
    let mut saw_use = false;
    for &alias in &queue {
        for &(bi, site) in caller_index.uses_of(alias) {
            if site == TERM_SITE {
                if !check_unboxed_enum_term(
                    func,
                    &func.blocks[bi].term,
                    &aliases,
                    caller_returns_same_sentinel,
                    &mut saw_use,
                ) {
                    return false;
                }
                continue;
            }
            let Some(op) = func.blocks[bi].op(site as usize) else {
                continue;
            };
            match &op.kind {
                OpKind::Discriminant(base) if aliases.contains(base) => {
                    saw_use = true;
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } if aliases.contains(base) => {
                    let v = variant.unwrap_or(0);
                    let res_zst = op
                        .result
                        .and_then(|r| func.ty(r))
                        .is_some_and(|t| types.is_zst(t));
                    let valid = (v == sentinel.ok_variant
                        && (sentinel.ok_payload.field() == Some(*field) || res_zst))
                        || (v == sentinel.err_variant
                            && (sentinel.err_field.is_some_and(|(f, _)| f == *field) || res_zst));
                    if !valid {
                        return false;
                    }
                    saw_use = true;
                }
                OpKind::Move(src) if aliases.contains(src) => {}
                OpKind::Copy(src) if !payload_needs_clone && aliases.contains(src) => {}
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if aliases.contains(r) && path.is_empty() => {}
                _ => return false,
            }
        }
    }
    saw_use || aliases.len() == 1
}

/// Whether `value` and aliases made only by `Move`/`Copy` are consumed exclusively by field reads
/// or by-value forwards into compatible prospective flat parameters.
#[cfg(test)]
pub(super) fn field_only_value(
    func: &Func,
    value: ValueId,
    result: &FlatResult,
    potential_params: &BTreeMap<ItemId, Vec<Option<FlatParam>>>,
) -> Option<ResultUse> {
    let caller_index = CallerResultIndex::build(func);
    let fast_potential: LookupMap<ItemId, Vec<Option<FlatParam>>> = potential_params
        .iter()
        .map(|(&k, v)| (k, v.clone()))
        .collect();
    field_only_value_indexed(func, &caller_index, value, result, &fast_potential)
}

fn field_only_value_indexed(
    func: &Func,
    caller_index: &CallerResultIndex,
    value: ValueId,
    result: &FlatResult,
    potential_params: &LookupMap<ItemId, Vec<Option<FlatParam>>>,
) -> Option<ResultUse> {
    let mut aliases = AliasSet::singleton(value);
    let mut queue = Vec::with_capacity(4);
    queue.push(value);
    let mut head = 0usize;
    while head < queue.len() {
        let cur = queue[head];
        head += 1;
        for &(bi, site) in caller_index.uses_of(cur) {
            if site == TERM_SITE {
                continue;
            }
            let Some(op) = func.blocks[bi].op(site as usize) else {
                continue;
            };
            let source = match &op.kind {
                OpKind::Move(source) | OpKind::Copy(source) => *source,
                _ => continue,
            };
            if source == cur {
                let res = op.result?;
                if aliases.insert(res) {
                    queue.push(res);
                }
            }
        }
    }
    if queue.iter().any(|&alias| {
        func.values
            .get(alias)
            .is_none_or(|definition| definition.carrier != Carrier::Baseline)
    }) {
        return None;
    }

    let mut use_ = ResultUse::default();
    for &alias in &queue {
        for &(bi, site) in caller_index.uses_of(alias) {
            if site == TERM_SITE {
                return None;
            }
            let Some(op) = func.blocks[bi].op(site as usize) else {
                continue;
            };
            match &op.kind {
                OpKind::Field {
                    base,
                    variant,
                    field,
                } if aliases.contains(base) && result_accepts_field(result, *variant, *field) => {
                    use_.read = true;
                }
                OpKind::Discriminant(base)
                    if aliases.contains(base) && result.tagged().is_some() =>
                {
                    use_.read = true;
                }
                OpKind::Move(source) | OpKind::Copy(source) if aliases.contains(source) => {}
                OpKind::Drop {
                    glue: mires_object::jir::semantic::DropGlue::None,
                    ..
                } => {}
                OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    args,
                    semantic,
                    ..
                } if !semantic.is_host() => {
                    let mut forwarded = false;
                    for (position, argument) in args.iter().enumerate() {
                        if !aliases.contains(argument) {
                            continue;
                        }
                        let shape = potential_params.get(item)?.get(position)?.as_ref()?;
                        if !result.matches_by_value_param(shape) {
                            return None;
                        }
                        use_.forwards.insert((*item, position));
                        forwarded = true;
                    }
                    if !forwarded {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    }
    Some(use_)
}

/// Whether a tagged/fixed result lane plan can answer this semantic field projection.
fn result_accepts_field(result: &FlatResult, variant: Option<u32>, field: u32) -> bool {
    match &result.kind {
        FlatResultKind::Tagged(tagged) => tagged.fields.contains(&(variant.unwrap_or(0), field)),
        FlatResultKind::Recursive(recursive) => {
            variant.is_none() && recursive.fields.contains(&field)
        }
        FlatResultKind::Aggregate { field_tys, .. } => {
            variant.is_none() && (field as usize) < field_tys.len()
        }
        FlatResultKind::I64Pair
        | FlatResultKind::Sentinel(_)
        | FlatResultKind::NicheProduct(_)
        | FlatResultKind::Slice { .. }
        | FlatResultKind::ByValueRef { .. }
        | FlatResultKind::ByValueOptRef(_) => false,
    }
}

/// Whether `value: &T` is consumed strictly identity-free (only `Deref`, `Copy`, `Move`, `&*r`
/// reborrows, and no-op `Drop`, never escaping into terminators, calls, aggregates, or cells).
fn by_value_ref_site_ok(
    func: &Func,
    caller_index: &CallerResultIndex,
    value: ValueId,
    ref_ty: TypeId,
    pointee: TypeId,
) -> bool {
    let mut aliases = AliasSet::singleton(value);
    let mut queue = Vec::with_capacity(4);
    queue.push(value);
    let mut head = 0usize;
    while head < queue.len() {
        let cur = queue[head];
        head += 1;
        for &(bi, site) in caller_index.uses_of(cur) {
            if site == TERM_SITE {
                return false;
            }
            let Some(op) = func.blocks[bi].op(site as usize) else {
                continue;
            };
            let propagates = match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src == cur => true,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    mutable: false,
                } if *src == cur && path.as_slice() == [Proj::Deref] => true,
                _ => false,
            };
            if propagates {
                let Some(res) = op.result else {
                    return false;
                };
                if aliases.insert(res) {
                    queue.push(res);
                }
            }
        }
    }
    if queue.iter().any(|&alias| {
        func.values
            .get(alias)
            .is_none_or(|d| d.ty != ref_ty || d.carrier != Carrier::Baseline)
    }) {
        return false;
    }
    for &alias in &queue {
        for &(bi, site) in caller_index.uses_of(alias) {
            if site == TERM_SITE {
                return false;
            }
            let Some(op) = func.blocks[bi].op(site as usize) else {
                continue;
            };
            match &op.kind {
                OpKind::Deref(p) if aliases.contains(p) => {
                    if let Some(res) = op.result {
                        if func.values.get(res).is_none_or(|d| d.ty != pointee) {
                            return false;
                        }
                    }
                }
                OpKind::Copy(s) | OpKind::Move(s) if aliases.contains(s) => {}
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    mutable: false,
                } if aliases.contains(s) && path.as_slice() == [Proj::Deref] => {}
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if aliases.contains(r) && path.is_empty() => {}
                _ => return false,
            }
        }
    }
    true
}

/// Verifies that every non-entry block parameter in `aliases` receives strictly virtual incoming
/// edges (either already in `aliases` or a local `None` construct whose own uses stay strictly
/// virtual), guaranteeing Phase C `finish_virtual_carriers` never prunes or declines the call site.
fn by_value_opt_ref_joined_params_ok(
    func: &Func,
    caller_index: &CallerResultIndex,
    aliases: &AliasSet,
    shape: ByValueOptRefResultShape,
) -> bool {
    let mut joined_params: Vec<(RBlockId, usize)> = Vec::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        if bi == RBlockId(0) {
            continue;
        }
        for (pos, &param) in block.params.iter().enumerate() {
            if aliases.contains(&param) {
                joined_params.push((bi, pos));
            }
        }
    }
    if joined_params.is_empty() {
        return true;
    }
    let is_local_virtual_none = |arg: ValueId| -> bool {
        let Some(def) = func.values.get(arg) else {
            return false;
        };
        if def.ty != shape.ty || def.carrier != Carrier::Baseline {
            return false;
        }
        let Some(def_op) = func
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .find(|op| op.result == Some(arg))
        else {
            return false;
        };
        let is_none_ctor = match &def_op.kind {
            OpKind::Aggregate {
                ty,
                variant,
                active_field: None,
                fields,
            } => *ty == shape.ty && *variant == shape.none_variant && fields.is_empty(),
            OpKind::Const(ConstTree::Variant { variant, fields }) => {
                variant.as_u32() == shape.none_variant && fields.is_empty()
            }
            _ => false,
        };
        if !is_none_ctor {
            return false;
        }
        let arg_singleton = AliasSet::singleton(arg);
        for &(ubi, usite) in caller_index.uses_of(arg) {
            if usite == TERM_SITE {
                let term = &func.blocks[ubi].term;
                if let RTerm::Switch { scrut, .. } = term {
                    if *scrut == arg {
                        return false;
                    }
                }
                if matches!(term, RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) if *v == arg) {
                    return false;
                }
                let mut edges_ok = true;
                term.for_each_target(|target| {
                    if !edges_ok {
                        return;
                    }
                    let Some(target_block) = func.blocks.get(target.block) else {
                        if target.args.contains(&arg) {
                            edges_ok = false;
                        }
                        return;
                    };
                    for (pos, edge_arg) in target.args.iter().enumerate() {
                        if *edge_arg == arg
                            && (target.block == RBlockId(0)
                                || target_block
                                    .params
                                    .get(pos)
                                    .is_none_or(|p| !aliases.contains(p)))
                        {
                            edges_ok = false;
                            return;
                        }
                    }
                });
                if !edges_ok {
                    return false;
                }
            } else {
                let Some(uop) = func.blocks[ubi].op(usite as usize) else {
                    return false;
                };
                if !matches!(
                    &uop.kind,
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if arg_singleton.contains(r) && path.is_empty()
                ) {
                    return false;
                }
            }
        }
        true
    };

    for &(target_bi, param_pos) in &joined_params {
        let mut saw_edge = false;
        for block in &func.blocks {
            for (edge_block, edge_args) in block.term.edges() {
                if edge_block != target_bi {
                    continue;
                }
                saw_edge = true;
                let Some(&arg) = edge_args.get(param_pos) else {
                    return false;
                };
                if !aliases.contains(&arg) && !is_local_virtual_none(arg) {
                    return false;
                }
            }
        }
        if !saw_edge {
            return false;
        }
    }
    true
}

/// Whether `value: Option<&T>` (returned by a `ByValueOptRef` call) is consumed strictly without
/// escaping or observing reference identity (`Discriminant`, `Field(some_variant, some_field)`
/// whose unwrapped `&T` passes [`by_value_ref_site_ok`], `Copy`, `Move`, internal `Phi` joins
/// with local `None` constructs, and no-op `Drop`).
fn by_value_opt_ref_site_ok(
    func: &Func,
    caller_index: &CallerResultIndex,
    types: &TypeTable,
    value: ValueId,
    shape: ByValueOptRefResultShape,
) -> bool {
    let (aliases, queue) = collect_block_param_aliases(func, caller_index, value, true);
    if queue.iter().any(|&alias| {
        func.values
            .get(alias)
            .is_none_or(|d| d.ty != shape.ty || d.carrier != Carrier::Baseline)
    }) {
        return false;
    }
    if !by_value_opt_ref_joined_params_ok(func, caller_index, &aliases, shape) {
        return false;
    }
    let mut saw_term_use = false;
    for &alias in &queue {
        for &(bi, site) in caller_index.uses_of(alias) {
            if site == TERM_SITE {
                if !check_unboxed_enum_term(
                    func,
                    &func.blocks[bi].term,
                    &aliases,
                    false,
                    &mut saw_term_use,
                ) {
                    return false;
                }
                continue;
            }
            let Some(op) = func.blocks[bi].op(site as usize) else {
                continue;
            };
            match &op.kind {
                OpKind::Discriminant(base) if aliases.contains(base) => {}
                OpKind::Field {
                    base,
                    variant,
                    field,
                } if aliases.contains(base) => {
                    let v = variant.unwrap_or(0);
                    let res_zst = op
                        .result
                        .and_then(|r| func.ty(r))
                        .is_some_and(|t| types.is_zst(t));
                    if v == shape.some_variant && *field == shape.some_field && !res_zst {
                        let Some(unwrapped) = op.result else {
                            return false;
                        };
                        if !by_value_ref_site_ok(
                            func,
                            caller_index,
                            unwrapped,
                            shape.ref_ty,
                            shape.pointee,
                        ) {
                            return false;
                        }
                    } else if !((v == shape.some_variant || v == shape.none_variant) && res_zst) {
                        return false;
                    }
                }
                OpKind::Copy(s) | OpKind::Move(s) if aliases.contains(s) => {}
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if aliases.contains(r) && path.is_empty() => {}
                _ => return false,
            }
        }
    }
    true
}

#[cfg(test)]
pub(super) fn tagged_result_site_unboxed_for_test(
    func: &Func,
    types: &TypeTable,
    value: ValueId,
    tagged: &super::shapes::TaggedShape,
    caller_returns_same_tagged: bool,
) -> bool {
    let caller_index = CallerResultIndex::build(func);
    tagged_result_site_unboxed(
        func,
        &caller_index,
        types,
        value,
        tagged,
        caller_returns_same_tagged,
    )
}

/// Whether `value` (returned by a 2..=8-variant `TaggedShape` direct call) is consumed strictly
/// unboxed (discriminant switches, valid variant field reads, identity-free immutable field
/// borrows `if let Enum::V(ref x) = res`, `Move`/copy-safe `Copy`, block-param `Phi` joins,
/// no-op `Drop`, and tail `Return` passthrough when the caller returns the exact same
/// `TaggedShape`).
fn tagged_result_site_unboxed(
    func: &Func,
    caller_index: &CallerResultIndex,
    types: &TypeTable,
    value: ValueId,
    tagged: &super::shapes::TaggedShape,
    caller_returns_same_tagged: bool,
) -> bool {
    let payload_needs_clone = tagged.payload_needs_clone(types);
    let (aliases, queue) =
        collect_block_param_aliases(func, caller_index, value, !payload_needs_clone);
    if queue.iter().any(|&alias| {
        func.values
            .get(alias)
            .is_none_or(|d| d.ty != tagged.ty || d.carrier != Carrier::Baseline)
    }) {
        return false;
    }
    let mut saw_use = false;
    for &alias in &queue {
        for &(bi, site) in caller_index.uses_of(alias) {
            if site == TERM_SITE {
                if !check_unboxed_enum_term(
                    func,
                    &func.blocks[bi].term,
                    &aliases,
                    caller_returns_same_tagged,
                    &mut saw_use,
                ) {
                    return false;
                }
                continue;
            }
            let Some(op) = func.blocks[bi].op(site as usize) else {
                continue;
            };
            match &op.kind {
                OpKind::Discriminant(base) if aliases.contains(base) => {
                    saw_use = true;
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } if aliases.contains(base) => {
                    let v = variant.unwrap_or(0);
                    let res_zst = op
                        .result
                        .and_then(|r| func.ty(r))
                        .is_some_and(|t| types.is_zst(t));
                    if !res_zst && !tagged.fields.contains(&(v, *field)) {
                        return false;
                    }
                    saw_use = true;
                }
                OpKind::BorrowView {
                    root: Root::Value(base),
                    path,
                    mutable: false,
                } if aliases.contains(base) => {
                    let Some((v, f, field_ty)) = (match path.as_slice() {
                        [Proj::Downcast { variant }, Proj::Field { field, ty }] => {
                            Some((*variant, *field, *ty))
                        }
                        [Proj::Field { field, ty }] => Some((0, *field, *ty)),
                        _ => None,
                    }) else {
                        return false;
                    };
                    if types.is_zst(field_ty) || types.needs_clone(field_ty) {
                        return false;
                    }
                    if !tagged.fields.contains(&(v, f)) {
                        return false;
                    }
                    let Some(ref_val) = op.result else {
                        return false;
                    };
                    let Some(ref_ty) = func.ty(ref_val) else {
                        return false;
                    };
                    if !by_value_ref_site_ok(func, caller_index, ref_val, ref_ty, field_ty) {
                        return false;
                    }
                    saw_use = true;
                }
                OpKind::Move(src) if aliases.contains(src) => {}
                OpKind::Copy(src) if !payload_needs_clone && aliases.contains(src) => {}
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if aliases.contains(r) && path.is_empty() => {}
                _ => return false,
            }
        }
    }
    saw_use || aliases.len() == 1
}

/// Whether `value` (returned by a `NicheProduct` direct call) is consumed without escaping.
fn niche_product_result_site_unboxed(
    func: &Func,
    caller_index: &CallerResultIndex,
    types: &TypeTable,
    value: ValueId,
    niche: &NicheProductResultShape,
    caller_returns_same_niche: bool,
) -> bool {
    let payload_needs_clone = niche_payload_needs_clone(types, &niche.payload);
    let (aliases, queue) =
        collect_block_param_aliases(func, caller_index, value, !payload_needs_clone);
    if queue.iter().any(|&alias| {
        func.values
            .get(alias)
            .is_none_or(|d| d.ty != niche.ty || d.carrier != Carrier::Baseline)
    }) {
        return false;
    }
    let mut saw_use = false;
    for &alias in &queue {
        for &(bi, site) in caller_index.uses_of(alias) {
            if site == TERM_SITE {
                if !check_unboxed_enum_term(
                    func,
                    &func.blocks[bi].term,
                    &aliases,
                    caller_returns_same_niche,
                    &mut saw_use,
                ) {
                    return false;
                }
                continue;
            }
            let Some(op) = func.blocks[bi].op(site as usize) else {
                continue;
            };
            match &op.kind {
                OpKind::Discriminant(base) if aliases.contains(base) => {
                    saw_use = true;
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } if aliases.contains(base) => {
                    let v = variant.unwrap_or(0);
                    let res_zst = op
                        .result
                        .and_then(|r| func.ty(r))
                        .is_some_and(|t| types.is_zst(t));
                    let valid = (v == niche.some_variant
                        && (*field == niche.some_field || res_zst))
                        || (v == niche.none_variant && res_zst);
                    if !valid {
                        return false;
                    }
                    saw_use = true;
                }
                OpKind::Move(src) if aliases.contains(src) => {}
                OpKind::Copy(src) if !payload_needs_clone && aliases.contains(src) => {}
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if aliases.contains(r) && path.is_empty() => {}
                _ => return false,
            }
        }
    }
    saw_use || aliases.len() == 1
}

/// Whether `value` (returned by a `FlatResultKind::Slice` direct call) is consumed exclusively
/// through slice metadata/indexing/subslicing/raw element casts or forwarded into flat slice params.
fn slice_only_value_indexed(
    func: &Func,
    caller_index: &CallerResultIndex,
    types: &TypeTable,
    value: ValueId,
    result: &FlatResult,
    potential_params: &LookupMap<ItemId, Vec<Option<FlatParam>>>,
) -> Option<ResultUse> {
    let mut aliases = AliasSet::singleton(value);
    let mut queue = Vec::with_capacity(4);
    queue.push(value);
    let mut head = 0usize;
    while head < queue.len() {
        let cur = queue[head];
        head += 1;
        for &(bi, site) in caller_index.uses_of(cur) {
            if site == TERM_SITE {
                continue;
            }
            let Some(op) = func.blocks[bi].op(site as usize) else {
                continue;
            };
            let propagates = match &op.kind {
                OpKind::Move(src) | OpKind::Copy(src) if *src == cur => true,
                // Only whole-slice `[Proj::Deref]` reborrows alias `cur`; subslices
                // (`Proj::Subslice`) and `OpKind::SliceView` read `cur`'s `(buf, off, len)`
                // lanes directly without requiring `cur` to stay materialized if the derived
                // subslice escapes or crosses a block param.
                OpKind::BorrowView {
                    root: Root::Value(root),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(root),
                    path,
                    ..
                } if *root == cur && param_use::slice_path(path) && path.len() == 1 => true,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                    v,
                    to,
                    ..
                } if *v == cur && param_use::is_slice_ptr_ty(types, *to) => true,
                _ => false,
            };
            if propagates {
                let res = op.result?;
                if aliases.insert(res) {
                    queue.push(res);
                }
            }
        }
    }
    if queue.iter().any(|&alias| {
        func.values
            .get(alias)
            .is_none_or(|d| d.carrier != Carrier::Baseline)
    }) {
        return None;
    }

    let mut use_ = ResultUse::default();
    for &alias in &queue {
        for &(bi, site) in caller_index.uses_of(alias) {
            if site == TERM_SITE {
                return None;
            }
            let Some(op) = func.blocks[bi].op(site as usize) else {
                continue;
            };
            match &op.kind {
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } if aliases.contains(v) => {
                    use_.read = true;
                }
                OpKind::BorrowView {
                    root: Root::Value(root),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(root),
                    path,
                    ..
                } if aliases.contains(root) && param_use::slice_path(path) => {
                    use_.read = true;
                }
                OpKind::SliceView { ptr, .. } if aliases.contains(ptr) => {
                    use_.read = true;
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                    v,
                    to,
                    ..
                } if aliases.contains(v)
                    && (param_use::is_slice_ptr_ty(types, *to)
                        || param_use::is_sized_ptr_ty(types, *to)) =>
                {
                    use_.read = true;
                }
                OpKind::Move(src) | OpKind::Copy(src) if aliases.contains(src) => {}
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if aliases.contains(r) && path.is_empty() => {}
                OpKind::Call {
                    callee: RCallee::Direct { item, .. },
                    args,
                    semantic,
                    ..
                } if !semantic.is_host() => {
                    let mut forwarded = false;
                    for (position, argument) in args.iter().enumerate() {
                        if !aliases.contains(argument) {
                            continue;
                        }
                        let shape = potential_params.get(item)?.get(position)?.as_ref()?;
                        if !result.matches_by_value_param(shape) {
                            return None;
                        }
                        use_.forwards.insert((*item, position));
                        forwarded = true;
                    }
                    if !forwarded {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    }
    Some(use_)
}

/// Whether every whole-result forward still targets a parameter selected by the parameter SCC
/// fixed point.
#[cfg(test)]
pub(super) fn result_forwards_survive(
    forwards: &BTreeSet<(ItemId, usize)>,
    flat: &BTreeMap<ItemId, Vec<bool>>,
) -> bool {
    forwards.iter().all(|(callee, argument)| {
        flat.get(callee)
            .and_then(|params| params.get(*argument))
            .copied()
            .unwrap_or(false)
    })
}

fn result_forwards_survive_fast(
    forwards: &BTreeSet<(ItemId, usize)>,
    flat: &LookupMap<ItemId, Vec<bool>>,
) -> bool {
    forwards.iter().all(|(callee, argument)| {
        flat.get(callee)
            .and_then(|params| params.get(*argument))
            .copied()
            .unwrap_or(false)
    })
}

/// Every returned aggregate still has its baseline carrier before the ABI rewrite.
fn returns_baseline(func: &Func, ty: TypeId) -> bool {
    func.blocks.iter().all(|block| match block.term {
        RTerm::Return(Some(value)) => func.values.get(value).is_some_and(|definition| {
            definition.ty == ty && definition.carrier == Carrier::Baseline
        }),
        RTerm::Return(None) => false,
        _ => true,
    })
}

/// Closes the per-parameter summaries over the calls between them.
#[cfg(test)]
pub(super) fn close_over_forwards(
    candidates: &BTreeMap<ItemId, Candidate>,
) -> BTreeMap<ItemId, Vec<bool>> {
    let fast = close_over_forwards_fast(candidates);
    candidates
        .keys()
        .map(|&item| (item, fast[&item].clone()))
        .collect()
}

fn close_over_forwards_fast(
    candidates: &BTreeMap<ItemId, Candidate>,
) -> LookupMap<ItemId, Vec<bool>> {
    let mut flat: LookupMap<ItemId, Vec<bool>> = LookupMap::with_capacity(candidates.len());
    for (&item, candidate) in candidates {
        flat.insert(item, candidate.shapes.iter().map(Option::is_some).collect());
    }
    loop {
        let mut changed = false;
        for (item, candidate) in candidates {
            for (position, use_) in candidate.uses.iter().enumerate() {
                if !flat[item][position] {
                    continue;
                }
                if candidate.shapes[position]
                    .as_ref()
                    .is_some_and(FlatParam::is_i64_pair)
                {
                    continue;
                }
                let is_closure_flat = candidate.shapes[position]
                    .as_ref()
                    .is_some_and(FlatParam::is_closure_flat);
                let direct_ref_ty = candidate.shapes[position]
                    .as_ref()
                    .filter(|s| s.is_direct_ref())
                    .map(|s| s.ty);
                let opt_direct_ref_pair = candidate.shapes[position]
                    .as_ref()
                    .and_then(FlatParam::opt_direct_ref_shape)
                    .map(|s| (s.opt_owned_ty, s.pointee_ty));
                let keeps = matches!(
                    use_,
                    ParamUse::FieldOnly { forwards, .. }
                        if forwards.iter().all(|(callee, argument)| {
                            let callee_kept = flat.get(callee)
                                .and_then(|params| params.get(*argument))
                                .copied()
                                .unwrap_or(false);
                            if !callee_kept {
                                return false;
                            }
                            if is_closure_flat {
                                candidates
                                    .get(callee)
                                    .and_then(|c| c.shapes.get(*argument))
                                    .is_some_and(|cs| cs == &candidate.shapes[position])
                            } else if let Some(expected_ty) = direct_ref_ty {
                                candidates
                                    .get(callee)
                                    .and_then(|c| c.shapes.get(*argument))
                                    .and_then(Option::as_ref)
                                    .is_some_and(|cs| {
                                        (cs.is_direct_ref() && cs.ty == expected_ty)
                                            || cs
                                                .opt_direct_ref_shape()
                                                .is_some_and(|os| os.pointee_ty == expected_ty)
                                    })
                            } else if let Some((expected_opt_ty, expected_pointee_ty)) =
                                opt_direct_ref_pair
                            {
                                candidates
                                    .get(callee)
                                    .and_then(|c| c.shapes.get(*argument))
                                    .and_then(Option::as_ref)
                                    .is_some_and(|cs| {
                                        cs.opt_direct_ref_shape()
                                            .is_some_and(|os| os.opt_owned_ty == expected_opt_ty)
                                            || (cs.is_direct_ref()
                                                && cs.ty == expected_pointee_ty)
                                    })
                            } else {
                                true
                            }
                        })
                );
                if !keeps {
                    flat.get_mut(item).expect("a candidate")[position] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            return flat;
        }
    }
}

#[cfg(test)]
mod unit_tests {
    use std::sync::Arc;

    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemKind, ItemMap, LinkJir};
    use mires_object::jir::hash::Hash128;
    use mires_object::jir::interns::{Interns, StrId};
    use mires_object::jir::origin::OriginTable;
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, DefinitionId, FnBody, Local, LocalRole,
        Signature, Terminator,
    };
    use mires_object::jir::summary::{ItemClass, ItemSummary, PhysicalSummary};

    use super::*;

    fn sample_item(id: ItemId) -> LinkItem {
        let interns = Interns::new();
        let i32_ty = TypeId(3);
        let body = Body::Function(FnBody {
            item: id,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![i32_ty],
                result: i32_ty,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: i32_ty,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: i32_ty,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
        });
        let hash = summary::semantic_hash(&body, &interns);
        let physical = PhysicalSummary::of(&body, &interns.types, hash);
        let sum = ItemSummary::synthetic_available(JsName::from("f"), Some(id))
            .with_hashes(hash, hash)
            .with_physical(physical)
            .with_class(ItemClass::AGGREGATE);
        LinkItem {
            name: JsName::from("f"),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test_crate".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(sum, body, OriginTable::empty(StrId(0)), Arc::new(interns)),
        }
    }

    #[test]
    fn physical_evidence_fast_header_and_full_witness_modes_fail_closed() {
        let id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 7,
            },
            instantiation: 7,
        };
        let valid = sample_item(id);
        for full_verify in [false, true] {
            let (ev, res) = physical_evidence_for_item(Some(&valid), full_verify);
            assert!(res.is_ok(), "valid item must pass (full={full_verify})");
            assert!(ev.is_summary_validated());
            assert!(ev.is_summary_available());
            assert!(ev.body_decoded);
        }

        let mut bad_format = valid.clone();
        bad_format
            .jir
            .summary_mut()
            .and_then(ItemSummary::physical_mut)
            .expect("physical")
            .format += 1;
        for full_verify in [false, true] {
            let (ev, res) = physical_evidence_for_item(Some(&bad_format), full_verify);
            assert_eq!(
                res.expect_err("format mismatch must fail").as_str(),
                "validation.summary-format"
            );
            assert!(!ev.is_summary_validated());
        }

        let mut bad_hash = valid.clone();
        bad_hash
            .jir
            .summary_mut()
            .and_then(ItemSummary::physical_mut)
            .expect("physical")
            .semantic_hash = Hash128::of(b"corrupted");
        for full_verify in [false, true] {
            let (ev, res) = physical_evidence_for_item(Some(&bad_hash), full_verify);
            assert_eq!(
                res.expect_err("hash mismatch must fail").as_str(),
                "validation.summary-body"
            );
            assert!(!ev.is_summary_validated());
        }

        let mut overclaim = valid;
        overclaim
            .jir
            .summary_mut()
            .and_then(ItemSummary::physical_mut)
            .expect("physical")
            .parameters[0]
            .field_reads += 1;
        let (ev_full, res_full) = physical_evidence_for_item(Some(&overclaim), true);
        assert_eq!(
            res_full
                .expect_err("witness mode must catch fact mismatch")
                .as_str(),
            "validation.summary-facts"
        );
        assert!(!ev_full.is_summary_validated());
    }

    #[test]
    fn alias_set_matches_semantics_across_inline_and_spilled_states() {
        let mut set = AliasSet::singleton(ValueId(1));
        assert_eq!(set.len(), 1);
        assert!(set.contains(&ValueId(1)));
        assert!(!set.insert(ValueId(1)));
        for id in 2..=6 {
            assert!(set.insert(ValueId(id)));
        }
        assert_eq!(set.len(), 6);
        assert!(!set.insert(ValueId(4)));
        for id in 1..=6 {
            assert!(set.contains(&ValueId(id)));
        }
        assert!(!set.contains(&ValueId(99)));
        assert!(set.any(|v| v == ValueId(6)));
        assert!(!set.any(|v| v == ValueId(7)));
    }
}

#[cfg(test)]
mod partition_local_tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemKind, ItemMap, LinkJir};
    use mires_object::jir::interns::{Interns, StrId};
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId,
        Signature, Terminator, TypeId,
    };
    use mires_object::jir::summary::{ItemClass, ItemSummary};
    use mires_object::jir::types::{
        AdtKind, DropKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, JsFacts,
        JsShape, LayoutFacts, NominalAbi, PinnedBoundary, SpecializedEnumRepr, TypeDescriptor,
        TypeKind, VariantDescriptor, VariantIdx, WireEnumRepr,
    };

    use super::*;
    use crate::jir::repr::{FuncBuilder, OpKind, RCallee, RTerm};
    use crate::plan::abi_flat::shapes::{flat_param, flat_result};

    const U32: TypeId = TypeId(1);
    const PAIR: TypeId = TypeId(2);
    const DROP_RESULT: TypeId = TypeId(3);
    const NO_ORIGIN: OriginId = OriginId(0);

    fn item_id(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: n,
            },
            instantiation: u128::from(n),
        }
    }

    fn make_interns() -> Arc<Interns> {
        let mut interns = Interns::new();
        interns.types.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(U32),
        });
        interns.types.insert(TypeDescriptor {
            id: PAIR,
            name: None,
            kind: TypeKind::Tuple(vec![U32, U32]),
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::PositionalFields(IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 4,
                    },
                ])),
                ..JsFacts::plain(PAIR)
            },
        });
        let ok_name = interns.intern_str("Ok");
        let err_name = interns.intern_str("Err");
        let f0_name = interns.intern_str("0");
        interns.types.insert(TypeDescriptor {
            id: DROP_RESULT,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                args: vec![U32, U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: ok_name,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: U32,
                                offset: 4,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: err_name,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: U32,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: Some(VariantIdx(0)),
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap())
                .with_drop(DropKind::Structural),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(DROP_RESULT)
            },
        });
        interns.types.set_specialized_enum_repr(
            DROP_RESULT,
            SpecializedEnumRepr::IntTag { fieldless: false },
        );
        Arc::new(interns)
    }

    fn sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                ..AbiSignature::default()
            },
            arguments,
            result,
        }
    }

    fn make_link_item(
        name: &str,
        id: ItemId,
        signature: Signature,
        refs: &[&str],
        shared: &Arc<Interns>,
    ) -> LinkItem {
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature,
        });
        let hash = summary::semantic_hash(&body, shared);
        let physical = summary::PhysicalSummary::of(&body, &shared.types, hash);
        let sum = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_class(ItemClass::AGGREGATE);
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_decoded(sum, body, OriginTable::empty(StrId(0)), Arc::clone(shared)),
        }
    }

    /// `fn callee(p: (u32, u32)) -> (u32, u32) { (p.1, p.0) }`
    fn pair_swap_func(id: ItemId) -> Func {
        let mut b = FuncBuilder::new(id, sig(vec![PAIR], PAIR));
        let p = b.param(PAIR, NO_ORIGIN);
        let f0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let f1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p,
                variant: None,
                field: 1,
            },
            U32,
            NO_ORIGIN,
        );
        let out = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![f1, f0],
            },
            PAIR,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        b.finish()
    }

    /// `fn sentinel_fn(x: u32) -> Result<u32, u32> { Ok(x) }`
    fn sentinel_ok_func(id: ItemId) -> Func {
        let mut b = FuncBuilder::new(id, sig(vec![U32], DROP_RESULT));
        let x = b.param(U32, NO_ORIGIN);
        let ok = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: DROP_RESULT,
                variant: 0,
                active_field: None,
                fields: vec![x],
            },
            DROP_RESULT,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ok)));
        b.finish()
    }

    #[test]
    fn subset_fast_path_and_with_economic_selection_preserve_exact_semantics() {
        let interns = make_interns();
        let pair_sig = FlatSig::from_parts(
            vec![flat_param(&interns.types, PAIR, false)],
            FlatReturnMode::Direct(flat_result(&interns.types, PAIR).expect("pair result")),
        );
        let sentinel_sig = FlatSig::from_parts(
            vec![None],
            FlatReturnMode::Direct(
                flat_result_with_opaque(&interns.types, DROP_RESULT, true, None)
                    .expect("sentinel result"),
            ),
        );

        let mut planned = PlannedAbi::default();
        for i in 1..=20u64 {
            let id = item_id(i);
            let name = JsName::new(format!("f_{i:02}"));
            let caller = JsName::new(format!("caller_{i:02}"));
            let chosen_sig = if i == 2 {
                sentinel_sig.clone()
            } else {
                pair_sig.clone()
            };
            if i == 1 {
                let clone_name = JsName::new("f_01$n1".to_owned());
                planned.clones.insert(clone_name.clone(), name.clone());
                planned
                    .call_retargets
                    .entry(caller.clone())
                    .or_default()
                    .insert(id, clone_name.clone());
                planned.names.insert(id, clone_name.clone());
                planned.touched.insert(clone_name);
            } else {
                planned.names.insert(id, name.clone());
                planned.touched.insert(name.clone());
            }
            planned.flat.insert(id, chosen_sig.clone());
            planned.select(&name, &chosen_sig);
            planned.add_in_place_caller(id, caller);
        }
        planned.add_site_retarget(
            JsName::new("caller_03".to_owned()),
            RBlockId(0),
            2,
            item_id(3),
            JsName::new("f_03".to_owned()),
        );
        planned.decline(
            JsName::new("refused_item".to_owned()),
            Decline::Boundary(BoundaryDecline::ParamEscapes),
        );

        let mut pool = NamePool::default();
        let full = planned.finalize_generated_names(&mut pool);
        assert_eq!(full.flat.len(), 20);
        assert_eq!(full.registers(), 1);
        assert!(full.uses_sentinel_err());

        // Empty subset short-circuits cleanly.
        let empty = full.subset(&BTreeSet::new());
        assert!(empty.is_empty());
        assert!(empty.spill_items().is_empty());
        assert!(!empty.uses_sentinel_err());

        // Small subset (`len * 4 < flat.len()`) takes direct-lookup fast paths, omits sentinel
        // when item 2 is unselected, and skips cloning diagnostic `decisions`/`declined`.
        let small_ids = BTreeSet::from([item_id(1), item_id(3)]);
        let small = full.subset(&small_ids);
        assert_eq!(
            small.flat.keys().copied().collect::<Vec<_>>(),
            vec![item_id(1), item_id(3)]
        );
        assert_eq!(
            small.clones.get(&JsName::new("f_01$n1".to_owned())),
            Some(&JsName::new("f_01".to_owned()))
        );
        assert_eq!(
            small
                .call_retargets(&JsName::new("caller_01".to_owned()))
                .get(&item_id(1)),
            Some(&JsName::new("f_01$n1".to_owned()))
        );
        assert_eq!(
            small
                .site_retargets
                .get(&JsName::new("caller_03".to_owned()))
                .and_then(|m| m.get(&(RBlockId(0), 2))),
            Some(&item_id(3))
        );
        assert!(small.touches(&JsName::new("caller_01".to_owned())));
        assert!(small.touches(&JsName::new("caller_03".to_owned())));
        assert!(!small.touches(&JsName::new("caller_04".to_owned())));
        assert_eq!(small.registers(), 1);
        assert!(!small.uses_sentinel_err());
        assert!(small.decisions.is_empty());
        assert!(small.declined.is_empty());

        // `with_economic_selection` restores full `declined` and updates rejected `decisions`.
        let reasons = BTreeMap::from([(item_id(2), AbiReason::SpeedGrowthBudget)]);
        let chosen = full.with_economic_selection(&small_ids, &reasons);
        assert!(chosen
            .declined
            .contains_key(&JsName::new("refused_item".to_owned())));
        assert_eq!(
            chosen
                .decision(&JsName::new("f_01".to_owned()))
                .map(AbiDecision::is_selected),
            Some(true)
        );
        assert_eq!(
            chosen
                .decision(&JsName::new("f_02".to_owned()))
                .and_then(AbiDecision::reason),
            Some(&AbiReason::SpeedGrowthBudget)
        );
        assert_eq!(
            chosen
                .decision(&JsName::new("f_04".to_owned()))
                .and_then(AbiDecision::reason),
            Some(&AbiReason::PhysicalMeasurement)
        );
    }

    #[test]
    fn allocate_and_synthesize_global_spills_and_sentinel_match_spill_items() {
        let empty = BTreeMap::new();
        let (base, se) = AbiPlan::allocate_global_spill_and_sentinel(&empty);
        assert_eq!(base, "$r");
        assert_eq!(se.as_str(), "$se");

        // Non-digit `$r*` names (such as `$rt_add`) do not block default `$r1..$rK`.
        let mut with_rt = BTreeMap::new();
        with_rt.insert(
            JsName::new("$rt_add".to_owned()),
            synthesized_static_item(JsName::new("$rt_add".to_owned()), String::new(), "rt"),
        );
        let (base_rt, se_rt) = AbiPlan::allocate_global_spill_and_sentinel(&with_rt);
        assert_eq!(base_rt, "$r");
        assert_eq!(se_rt.as_str(), "$se");

        // Colliding `$r1` and `$se` shift to collision-free `$r0_` and `$se$1`.
        let mut colliding = BTreeMap::new();
        colliding.insert(
            JsName::new("$r1".to_owned()),
            synthesized_static_item(JsName::new("$r1".to_owned()), String::new(), "user"),
        );
        colliding.insert(
            JsName::new("$se".to_owned()),
            synthesized_static_item(JsName::new("$se".to_owned()), String::new(), "user"),
        );
        let (base_col, se_col) = AbiPlan::allocate_global_spill_and_sentinel(&colliding);
        assert_eq!(base_col, "$r0_");
        assert_eq!(se_col.as_str(), "$se$1");

        // Colliding `$r0_1` advances prefix again to `$r0_1_`.
        colliding.insert(
            JsName::new("$r0_1".to_owned()),
            synthesized_static_item(JsName::new("$r0_1".to_owned()), String::new(), "user"),
        );
        let (base_col2, _) = AbiPlan::allocate_global_spill_and_sentinel(&colliding);
        assert_eq!(base_col2, "$r0_1_");

        // `synthesize_global_spills_and_sentinel` matches `AbiPlan::spill_items()` identically.
        let plan = AbiPlan {
            spill_names: vec![
                JsName::new("$r0_1".to_owned()),
                JsName::new("$r0_2".to_owned()),
            ],
            sentinel_err: Some(JsName::new("$se$1".to_owned())),
            ..AbiPlan::default()
        };
        let from_plan = plan.spill_items();
        let from_synth = AbiPlan::synthesize_global_spills_and_sentinel(
            "$r0_",
            2,
            Some(&JsName::new("$se$1".to_owned())),
        );
        assert_eq!(from_plan.len(), from_synth.len());
        for (a, b) in from_plan.iter().zip(&from_synth) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.js, b.js);
            assert_eq!(a.linkage, b.linkage);
            assert_eq!(a.debug_path, b.debug_path);
        }

        let no_sentinel = AbiPlan::synthesize_global_spills_and_sentinel("$r", 1, None);
        assert_eq!(no_sentinel.len(), 1);
        assert_eq!(no_sentinel[0].name.as_str(), "$r1");
        assert_eq!(no_sentinel[0].js, "\nlet $r1;\n");
    }

    #[test]
    fn plan_partition_local_enforces_ownership_local_only_and_fixed_names() {
        let interns = make_interns();
        let local_id = item_id(1);
        let shared_id = item_id(2);
        let imported_id = item_id(3);
        let sentinel_id = item_id(4);
        let caller_id = item_id(5);

        let local_fn = pair_swap_func(local_id);
        let shared_fn = pair_swap_func(shared_id);
        let imported_fn = pair_swap_func(imported_id);
        let sentinel_fn = sentinel_ok_func(sentinel_id);

        // `caller(a: u32, b: u32) -> u32` calls local, shared, imported, and sentinel callees,
        // reading fields from each returned value so flat results are profitable.
        let mut cb = FuncBuilder::new(caller_id, sig(vec![U32, U32], U32));
        let a = cb.param(U32, NO_ORIGIN);
        let b_arg = cb.param(U32, NO_ORIGIN);
        let pair_val = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![a, b_arg],
            },
            PAIR,
            NO_ORIGIN,
        );
        let mut last_u32 = a;
        for (callee_id, link_name) in [
            (local_id, "local_callee"),
            (shared_id, "shared_callee"),
            (imported_id, "imported_callee"),
        ] {
            let res = cb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: callee_id,
                        link_name: StrId(0),
                    },
                    args: vec![pair_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                PAIR,
                NO_ORIGIN,
            );
            let _ = link_name;
            last_u32 = cb.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: res,
                    variant: None,
                    field: 0,
                },
                U32,
                NO_ORIGIN,
            );
        }
        let sent_res = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: sentinel_id,
                    link_name: StrId(0),
                },
                args: vec![last_u32],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            DROP_RESULT,
            NO_ORIGIN,
        );
        let _discr = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Discriminant(sent_res),
            U32,
            NO_ORIGIN,
        );
        let ok_val = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: sent_res,
                variant: Some(0),
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ok_val)));
        let caller_fn = cb.finish();

        let local_name = JsName::new("local_callee".to_owned());
        let shared_name = JsName::new("shared_callee".to_owned());
        let imported_name = JsName::new("imported_callee".to_owned());
        let sentinel_name = JsName::new("sentinel_callee".to_owned());
        let caller_name = JsName::new("caller".to_owned());

        let table = BTreeMap::from([
            (
                local_name.clone(),
                make_link_item(
                    "local_callee",
                    local_id,
                    local_fn.sig.clone(),
                    &[],
                    &interns,
                ),
            ),
            (
                shared_name.clone(),
                make_link_item(
                    "shared_callee",
                    shared_id,
                    shared_fn.sig.clone(),
                    &[],
                    &interns,
                ),
            ),
            (
                imported_name.clone(),
                make_link_item(
                    "imported_callee",
                    imported_id,
                    imported_fn.sig.clone(),
                    &[],
                    &interns,
                ),
            ),
            (
                sentinel_name.clone(),
                make_link_item(
                    "sentinel_callee",
                    sentinel_id,
                    sentinel_fn.sig.clone(),
                    &[],
                    &interns,
                ),
            ),
            (
                caller_name.clone(),
                make_link_item(
                    "caller",
                    caller_id,
                    caller_fn.sig.clone(),
                    &[
                        "local_callee",
                        "shared_callee",
                        "imported_callee",
                        "sentinel_callee",
                    ],
                    &interns,
                ),
            ),
        ]);

        let part_funcs = BTreeMap::from([
            (local_name.clone(), Ok(local_fn)),
            (shared_name.clone(), Ok(shared_fn)),
            (imported_name.clone(), Ok(imported_fn)),
            (sentinel_name.clone(), Ok(sentinel_fn)),
            (caller_name.clone(), Ok(caller_fn)),
        ]);

        // Partition owns local, shared, sentinel, caller — NOT imported.
        // Only local_callee and sentinel_callee are local-only (all program referrers in P).
        let partition_owned = BTreeSet::from([
            local_name.clone(),
            shared_name.clone(),
            sentinel_name.clone(),
            caller_name.clone(),
        ]);
        let local_only_callees = BTreeSet::from([local_name.clone(), sentinel_name]);
        let fixed_sentinel = JsName::new("$se$1".to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_flat_abi(true);

        let plan = AbiPlan::plan_partition_local(
            AbiPlan::input(
                &table,
                &part_funcs,
                &opts,
                &BTreeSet::new(),
                InterceptedOpPolicy::baseline(),
            ),
            AbiPlan::partition_scope(
                &partition_owned,
                &local_only_callees,
                "$r0_",
                &fixed_sentinel,
            ),
        );

        // 1. Local-only callee is rewritten in-place (not cloned).
        assert!(plan.call_signature(local_id).is_some());
        assert_eq!(plan.names.get(&local_id), Some(&local_name));
        assert!(plan.target_signature(&local_name, local_id).is_some());
        assert!(!plan.clones().values().any(|src| src == &local_name));

        // 2. Non-local owned callee keeps its canonical body untouched and gets a private clone.
        assert!(plan.call_signature(shared_id).is_some());
        let shared_clone = plan
            .names
            .get(&shared_id)
            .expect("shared callee private clone")
            .clone();
        assert_ne!(shared_clone, shared_name);
        assert!(plan.target_signature(&shared_name, shared_id).is_none());
        assert_eq!(plan.clones().get(&shared_clone), Some(&shared_name));
        assert_eq!(
            plan.call_retargets(&caller_name).get(&shared_id),
            Some(&shared_clone)
        );
        assert_eq!(plan.clone_items(&table), vec![shared_clone]);

        // 3. Non-owned import is never flattened or cloned.
        assert!(plan.call_signature(imported_id).is_none());
        assert!(!plan.clones().values().any(|src| src == &imported_name));
        assert!(!plan.touches(&imported_name));

        // 4. Fixed spill prefix & fixed sentinel name are honored verbatim and match global synth.
        assert!(plan.uses_sentinel_err());
        assert_eq!(plan.sentinel_err_name(), Some(&fixed_sentinel));
        assert_eq!(plan.registers(), 1);
        assert_eq!(plan.spill_names(), &[JsName::new("$r0_1".to_owned())]);
        let synth = AbiPlan::synthesize_global_spills_and_sentinel(
            "$r0_",
            plan.registers(),
            plan.sentinel_err_name(),
        );
        let plan_spills = plan.spill_items();
        assert_eq!(synth.len(), plan_spills.len());
        for (a, b) in synth.iter().zip(&plan_spills) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.js, b.js);
        }

        // 5. `AbiNoopWitness` is minted only for empty plans or untouched entries.
        assert!(plan.noop_witness().is_none());
        assert!(plan.noop_witness_for(&local_name, local_id).is_none());
        assert!(plan.noop_witness_for(&caller_name, caller_id).is_none());
        assert!(plan.noop_witness_for(&imported_name, imported_id).is_some());
        let (empty_plan, noop) = AbiPlan::empty_with_witness();
        assert!(empty_plan.noop_witness().is_some());
        let emptied = plan.emptied();
        assert!(emptied.noop_witness().is_some());
        let untouched_pre = part_funcs[&local_name]
            .as_ref()
            .expect("local ok")
            .clone()
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("local verifies");
        let advanced: VerifiedFunc<AbiRewritten> = noop.advance_unchanged(untouched_pre);
        assert_eq!(advanced.item, local_id);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies devirt Dynamic mismatch stripping, prune_unverifiable_items isolation, and Phase-C group separation"
    )]
    fn wave9a_devirt_dynamic_mismatch_partial_group_isolation_and_phase_c_groups() {
        use mires_object::jir::types::{PointerForm, StructMeta};

        // --- Part A: Devirtualized `TypeKind::Dynamic` arg strips ONLY the mismatched param ---
        let mut interns = Interns::new();
        let t_u32 = TypeId(1);
        let t_pair = TypeId(2);
        let t_closure = TypeId(3);
        let t_ref_closure = TypeId(4);
        let t_dyn = TypeId(5);
        let s_env = interns.intern_str("ClosureEnv");
        let s_x = interns.intern_str("x");
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_pair,
            name: None,
            kind: TypeKind::Tuple(vec![t_u32, t_u32]),
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::PositionalFields(IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_u32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: t_u32,
                        offset: 4,
                    },
                ])),
                ..JsFacts::plain(t_pair)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_closure,
            name: Some(s_env),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 700,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_env,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_x),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_closure)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_closure,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_closure,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ref_closure)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_dyn,
            name: None,
            kind: TypeKind::Dynamic {
                principal: None,
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
            js: JsFacts::plain(t_dyn),
        });
        let interns = Arc::new(interns);

        let callee_id = item_id(701);
        let caller_id = item_id(702);
        let callee_name = JsName::new("devirt_callee".to_owned());
        let caller_name = JsName::new("devirt_caller".to_owned());

        // `fn devirt_callee(env: &ClosureEnv, p: (u32, u32)) -> u32`
        let mut fb = FuncBuilder::new(callee_id, sig(vec![t_ref_closure, t_pair], t_u32));
        let p_env = fb.param(t_ref_closure, NO_ORIGIN);
        let p_pair = fb.param(t_pair, NO_ORIGIN);
        let env_val = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Deref(p_env),
            t_closure,
            NO_ORIGIN,
        );
        let _x = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: env_val,
                variant: None,
                field: 0,
            },
            t_u32,
            NO_ORIGIN,
        );
        let p0 = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p_pair,
                variant: None,
                field: 0,
            },
            t_u32,
            NO_ORIGIN,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p0)));
        let callee_fn = fb.finish();

        // `fn devirt_caller(dyn_env: dyn Fn, a: u32, b: u32) -> u32` passes `t_dyn` as arg 0!
        let mut cb = FuncBuilder::new(caller_id, sig(vec![t_dyn, t_u32, t_u32], t_u32));
        let dyn_p = cb.param(t_dyn, NO_ORIGIN);
        let a_p = cb.param(t_u32, NO_ORIGIN);
        let b_p = cb.param(t_u32, NO_ORIGIN);
        let pair_v = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_pair,
                variant: 0,
                active_field: None,
                fields: vec![a_p, b_p],
            },
            t_pair,
            NO_ORIGIN,
        );
        let res = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_id,
                    link_name: StrId(0),
                },
                args: vec![dyn_p, pair_v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
        let caller_fn = cb.finish();

        let devirt_table = BTreeMap::from([
            (
                callee_name.clone(),
                make_link_item(
                    "devirt_callee",
                    callee_id,
                    callee_fn.sig.clone(),
                    &[],
                    &interns,
                ),
            ),
            (
                caller_name.clone(),
                make_link_item(
                    "devirt_caller",
                    caller_id,
                    caller_fn.sig.clone(),
                    &["devirt_callee"],
                    &interns,
                ),
            ),
        ]);
        let devirt_funcs: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(callee_name, Ok(callee_fn)), (caller_name, Ok(caller_fn))]);
        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_flat_abi(true);
        let devirt_plan = AbiPlan::plan_with_effects(AbiPlan::input(
            &devirt_table,
            &devirt_funcs,
            &opts,
            &BTreeSet::new(),
            InterceptedOpPolicy::baseline(),
        ));
        let flat_sig = devirt_plan
            .call_signature(callee_id)
            .expect("callee with matching param 1 must survive Dynamic param 0 strip");
        assert!(
            flat_sig.params[0].is_none(),
            "param 0 receiving devirt TypeKind::Dynamic arg must be stripped"
        );
        assert!(
            flat_sig.params[1].is_some(),
            "matching param 1 (PAIR) must stay flattened"
        );

        // --- Part B: `prune_unverifiable_items` isolates 1 broken item in a shared-caller group ---
        let base_interns = make_interns();
        let good_id = item_id(710);
        let bad_id = item_id(711);
        let shared_caller_id = item_id(712);
        let good_name = JsName::new("good_callee".to_owned());
        let bad_name = JsName::new("bad_callee".to_owned());
        let shared_caller_name = JsName::new("shared_caller".to_owned());

        let good_fn = pair_swap_func(good_id);
        let bad_fn = pair_swap_func(bad_id);
        let mut scb = FuncBuilder::new(shared_caller_id, sig(vec![U32, U32], U32));
        let a = scb.param(U32, NO_ORIGIN);
        let b = scb.param(U32, NO_ORIGIN);
        let pv = scb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![a, b],
            },
            PAIR,
            NO_ORIGIN,
        );
        let rg = scb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: good_id,
                    link_name: StrId(0),
                },
                args: vec![pv],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            PAIR,
            NO_ORIGIN,
        );
        let rb = scb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: bad_id,
                    link_name: StrId(0),
                },
                args: vec![rg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            PAIR,
            NO_ORIGIN,
        );
        let out_u32 = scb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: rb,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        scb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out_u32)));
        let shared_caller_fn = scb.finish();

        let iso_table = BTreeMap::from([
            (
                good_name.clone(),
                make_link_item(
                    "good_callee",
                    good_id,
                    good_fn.sig.clone(),
                    &[],
                    &base_interns,
                ),
            ),
            (
                bad_name.clone(),
                make_link_item("bad_callee", bad_id, bad_fn.sig.clone(), &[], &base_interns),
            ),
            (
                shared_caller_name.clone(),
                make_link_item(
                    "shared_caller",
                    shared_caller_id,
                    shared_caller_fn.sig.clone(),
                    &["good_callee", "bad_callee"],
                    &base_interns,
                ),
            ),
        ]);
        let iso_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (good_name.clone(), Ok(good_fn)),
            (bad_name.clone(), Ok(bad_fn)),
            (shared_caller_name.clone(), Ok(shared_caller_fn)),
        ]);

        let valid_pair_sig = FlatSig::from_parts(
            vec![flat_param(&base_interns.types, PAIR, false)],
            FlatReturnMode::Direct(flat_result(&base_interns.types, PAIR).expect("pair res")),
        );
        // Deliberately invalid shape: ScalarRef(U32) on a non-ref PAIR parameter fails verification!
        let broken_sig = FlatSig::from_parts(
            vec![Some(FlatParam::scalar_ref(U32, false, false))],
            FlatReturnMode::Canonical,
        );
        let mut planned = PlannedAbi::default();
        planned.flat.insert(good_id, valid_pair_sig.clone());
        planned.names.insert(good_id, good_name.clone());
        planned.touched.insert(good_name.clone());
        planned.select(&good_name, &valid_pair_sig);
        planned.add_in_place_caller(good_id, shared_caller_name.clone());

        planned.flat.insert(bad_id, broken_sig.clone());
        planned.names.insert(bad_id, bad_name.clone());
        planned.touched.insert(bad_name.clone());
        planned.select(&bad_name, &broken_sig);
        planned.add_in_place_caller(bad_id, shared_caller_name.clone());
        planned.touched.insert(shared_caller_name);

        let mut pool = NamePool::default();
        let unpruned = planned.finalize_generated_names(&mut pool);
        let unpruned_groups = unpruned.economic_groups();
        assert_eq!(
            unpruned_groups.len(),
            1,
            "shared caller couples good_callee and bad_callee into one economic group"
        );
        assert_eq!(unpruned_groups[0].len(), 2);

        let pruned = unpruned.prune_unverifiable_items(&iso_table, &iso_funcs);
        assert!(
            pruned.call_signature(good_id).is_some(),
            "healthy peer in shared-caller group MUST survive when sibling fails verification"
        );
        assert_eq!(
            pruned.decision(&good_name).map(AbiDecision::is_selected),
            Some(true)
        );
        assert!(
            pruned.call_signature(bad_id).is_none(),
            "failing item must be isolated and dropped"
        );
        assert_eq!(
            pruned.decision(&bad_name).and_then(AbiDecision::reason),
            Some(&AbiReason::PhysicalMeasurement)
        );
        let verified_input: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = iso_funcs
            .into_iter()
            .map(|(k, r)| {
                let v = r.map(|f| {
                    f.into_verified_with_interns::<PreAbi>(&base_interns)
                        .expect("pre-abi verifies")
                });
                (k, v)
            })
            .collect();
        let rewritten =
            pruned.rewrite_subset_verified(verified_input, &iso_table, &BTreeMap::new());
        for (name, res) in &rewritten {
            assert!(
                res.is_ok(),
                "pruned plan must verify cleanly on {name}: {res:?}"
            );
        }

        // --- Part C: Phase-C-only zero-spill items do NOT bridge unrelated JIR-rewriting items ---
        let agg_a = item_id(720);
        let agg_b = item_id(721);
        let slice_mid = item_id(722);
        let slice_only_sig = FlatSig::from_parts(
            vec![Some(FlatParam {
                ty: U32,
                kind: FlatParamKind::Slice {
                    field_tys: vec![U32, U32, U32],
                    zero_offset: false,
                },
            })],
            FlatReturnMode::Canonical,
        );
        let mut sep = PlannedAbi::default();
        for (id, nm, s, callers) in [
            (agg_a, "agg_a", valid_pair_sig.clone(), vec!["hub_a"]),
            (agg_b, "agg_b", valid_pair_sig, vec!["hub_b"]),
            (
                slice_mid,
                "slice_mid",
                slice_only_sig,
                vec!["hub_a", "hub_b"],
            ),
        ] {
            let jn = JsName::new(nm.to_owned());
            sep.flat.insert(id, s.clone());
            sep.names.insert(id, jn.clone());
            sep.touched.insert(jn.clone());
            sep.select(&jn, &s);
            for c in callers {
                sep.add_in_place_caller(id, JsName::new(c.to_owned()));
            }
        }
        let mut sep_pool = NamePool::default();
        let sep_plan = sep.finalize_generated_names(&mut sep_pool);
        let sep_groups = sep_plan.economic_groups();
        assert_eq!(
            sep_groups.len(),
            3,
            "Phase-C-only zero-spill Slice callee must stay its own singleton group without bridging hub_a and hub_b: {sep_groups:?}"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies DirectRef inside 2-field Copy aggregate (ContentMatch pattern) and fail-closed negatives"
    )]
    fn wave9a_direct_ref_in_2field_copy_agg_and_interprocedural_audit() {
        use mires_object::jir::semantic::StandardOperation;
        use mires_object::jir::types::{HeapAllocator, PointerForm, StructCandidate, StructMeta};

        let mut interns = Interns::new();
        let t_u32 = TypeId(1);
        let t_schema = TypeId(2);
        let t_ref_schema = TypeId(3);
        let t_rc_schema = TypeId(4);
        let t_ref_rc = TypeId(5);
        let t_mut_rc = TypeId(6);
        let t_cm = TypeId(7);
        let t_ref_cm = TypeId(8);
        let t_opt_cm = TypeId(9);
        let t_cm_mut = TypeId(10);
        let t_raw_rc = TypeId(11);

        let s_schema = interns.intern_str("Schema");
        let s_rc = interns.intern_str("Rc");
        let s_cm = interns.intern_str("ContentMatch");
        let s_f_schema = interns.intern_str("schema");
        let s_f_id = interns.intern_str("id");
        let s_opt = interns.intern_str("Option");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_0 = interns.intern_str("0");
        let s_native_rc_deref = interns.intern_str("rc_deref");

        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_schema,
            name: Some(s_schema),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 800,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_schema,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f_id),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_schema)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_schema,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_schema,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ref_schema)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_rc_schema,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 801,
                },
                args: vec![t_schema],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                ..JsFacts::plain(t_rc_schema)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_rc,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_rc_schema,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(t_ref_rc)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_rc,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_rc_schema,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(t_mut_rc)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_raw_rc,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_rc_schema,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(t_raw_rc)
            },
        });
        let cm_fields = IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Name(s_f_schema),
                ty: t_ref_rc,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f_id),
                ty: t_u32,
                offset: 4,
            },
        ]);
        interns.types.insert(TypeDescriptor {
            id: t_cm,
            name: Some(s_cm),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 802,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_cm,
                    fields: cm_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_cm)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_cm,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_cm,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ref_cm)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_opt_cm,
            name: Some(s_opt),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 803,
                },
                args: vec![t_cm],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_0),
                                ty: t_cm,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(t_opt_cm)
            },
        });
        let cm_mut_fields = IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Name(s_f_schema),
                ty: t_mut_rc,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f_id),
                ty: t_u32,
                offset: 4,
            },
        ]);
        interns.types.insert(TypeDescriptor {
            id: t_cm_mut,
            name: Some(s_cm),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 804,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_cm,
                    fields: cm_mut_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(t_cm_mut)
            },
        });
        let interns = Arc::new(interns);

        let rc_deref_id = item_id(810);
        let valid_end_id = item_id(811);
        let match_nodes_id = item_id(812);
        let valid_content_id = item_id(813);
        let caller_id = item_id(814);

        let build_case = |valid_end_takes_raw_view: bool| -> AbiPlan {
            // `fn valid_end(cm: &ContentMatch) -> u32`
            let mut veb = FuncBuilder::new(valid_end_id, sig(vec![t_ref_cm], t_u32));
            let cm_ref = veb.param(t_ref_cm, NO_ORIGIN);
            let cm_val = veb.op(FuncBuilder::ENTRY, OpKind::Deref(cm_ref), t_cm, NO_ORIGIN);
            let sc_ref = veb.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: cm_val,
                    variant: None,
                    field: 0,
                },
                t_ref_rc,
                NO_ORIGIN,
            );
            if valid_end_takes_raw_view {
                let _raw = veb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: crate::jir::repr::Root::Value(sc_ref),
                        path: Vec::new(),
                        mutable: false,
                    },
                    t_raw_rc,
                    NO_ORIGIN,
                );
            } else {
                let _deref = veb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: rc_deref_id,
                            link_name: s_native_rc_deref,
                        },
                        args: vec![sc_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                    },
                    t_ref_schema,
                    NO_ORIGIN,
                );
            }
            let id_v = veb.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: cm_val,
                    variant: None,
                    field: 1,
                },
                t_u32,
                NO_ORIGIN,
            );
            veb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(id_v)));
            let valid_end_fn = veb.finish();

            // `fn match_nodes(cm: &ContentMatch, x: u32) -> Option<ContentMatch>`
            let mut mnb = FuncBuilder::new(match_nodes_id, sig(vec![t_ref_cm, t_u32], t_opt_cm));
            let mn_cm_ref = mnb.param(t_ref_cm, NO_ORIGIN);
            let mn_x = mnb.param(t_u32, NO_ORIGIN);
            let mn_cm_val = mnb.op(
                FuncBuilder::ENTRY,
                OpKind::Deref(mn_cm_ref),
                t_cm,
                NO_ORIGIN,
            );
            let mn_sc = mnb.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: mn_cm_val,
                    variant: None,
                    field: 0,
                },
                t_ref_rc,
                NO_ORIGIN,
            );
            let mn_next = mnb.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_cm,
                    variant: 0,
                    active_field: None,
                    fields: vec![mn_sc, mn_x],
                },
                t_cm,
                NO_ORIGIN,
            );
            let mn_some = mnb.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_opt_cm,
                    variant: 1,
                    active_field: None,
                    fields: vec![mn_next],
                },
                t_opt_cm,
                NO_ORIGIN,
            );
            mnb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(mn_some)));
            let match_nodes_fn = mnb.finish();

            // `fn valid_content(schema: &Rc<Schema>, x: u32) -> u32`
            let mut vcb = FuncBuilder::new(valid_content_id, sig(vec![t_ref_rc, t_u32], t_u32));
            let vc_sc = vcb.param(t_ref_rc, NO_ORIGIN);
            let vc_x = vcb.param(t_u32, NO_ORIGIN);
            let vc_cm = vcb.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_cm,
                    variant: 0,
                    active_field: None,
                    fields: vec![vc_sc, vc_x],
                },
                t_cm,
                NO_ORIGIN,
            );
            let vc_cm_ref = vcb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: crate::jir::repr::Root::Value(vc_cm),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_cm,
                NO_ORIGIN,
            );
            let vc_opt = vcb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: match_nodes_id,
                        link_name: StrId(0),
                    },
                    args: vec![vc_cm_ref, vc_x],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_opt_cm,
                NO_ORIGIN,
            );
            let vc_cm2 = vcb.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: vc_opt,
                    variant: Some(1),
                    field: 0,
                },
                t_cm,
                NO_ORIGIN,
            );
            let vc_cm2_ref = vcb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: crate::jir::repr::Root::Value(vc_cm2),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_cm,
                NO_ORIGIN,
            );
            let vc_res = vcb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: valid_end_id,
                        link_name: StrId(0),
                    },
                    args: vec![vc_cm2_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_u32,
                NO_ORIGIN,
            );
            vcb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(vc_res)));
            let valid_content_fn = vcb.finish();

            // `fn caller(rc: Rc<Schema>, x: u32) -> u32`
            let mut cb = FuncBuilder::new(caller_id, sig(vec![t_rc_schema, t_u32], t_u32));
            let c_rc = cb.param(t_rc_schema, NO_ORIGIN);
            let c_x = cb.param(t_u32, NO_ORIGIN);
            let rc_cell = cb.cell(t_rc_schema, true, NO_ORIGIN);
            cb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(rc_cell), NO_ORIGIN);
            cb.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore {
                    cell: rc_cell,
                    v: c_rc,
                },
                NO_ORIGIN,
            );
            let rc_ref = cb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: crate::jir::repr::Root::Cell(rc_cell),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_rc,
                NO_ORIGIN,
            );
            let c_res = cb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: valid_content_id,
                        link_name: StrId(0),
                    },
                    args: vec![rc_ref, c_x],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_u32,
                NO_ORIGIN,
            );
            cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c_res)));
            let caller_fn = cb.finish();

            let table = BTreeMap::from([
                (
                    JsName::new("valid_end".to_owned()),
                    make_link_item(
                        "valid_end",
                        valid_end_id,
                        valid_end_fn.sig.clone(),
                        &[],
                        &interns,
                    ),
                ),
                (
                    JsName::new("match_nodes".to_owned()),
                    make_link_item(
                        "match_nodes",
                        match_nodes_id,
                        match_nodes_fn.sig.clone(),
                        &[],
                        &interns,
                    ),
                ),
                (
                    JsName::new("valid_content".to_owned()),
                    make_link_item(
                        "valid_content",
                        valid_content_id,
                        valid_content_fn.sig.clone(),
                        &["match_nodes", "valid_end"],
                        &interns,
                    ),
                ),
                (
                    JsName::new("caller".to_owned()),
                    make_link_item(
                        "caller",
                        caller_id,
                        caller_fn.sig.clone(),
                        &["valid_content"],
                        &interns,
                    ),
                ),
            ]);
            let funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
                (JsName::new("valid_end".to_owned()), Ok(valid_end_fn)),
                (JsName::new("match_nodes".to_owned()), Ok(match_nodes_fn)),
                (
                    JsName::new("valid_content".to_owned()),
                    Ok(valid_content_fn),
                ),
                (JsName::new("caller".to_owned()), Ok(caller_fn)),
            ]);
            let opts = crate::opts::Opts::default()
                .with_optimized()
                .with_flat_abi(true);
            AbiPlan::plan_with_effects(AbiPlan::input(
                &table,
                &funcs,
                &opts,
                &BTreeSet::new(),
                InterceptedOpPolicy::all_intercepted(),
            ))
        };

        // Positive: ContentMatch { schema: &Rc<Schema>, id } across match_nodes -> valid_end!
        let pos_plan = build_case(false);
        assert_eq!(
            pos_plan
                .call_signature(valid_content_id)
                .and_then(|s| s.params[0].as_ref())
                .map(|p| &p.kind),
            Some(&FlatParamKind::DirectRef { mutable: false }),
            "valid_content(&Rc<Schema>) packing into non-escaping 2-field Copy ContentMatch must get DirectRef"
        );

        // Negative 1: Callee taking RawView on cm.schema must fail closed!
        let neg_raw = build_case(true);
        assert_ne!(
            neg_raw
                .call_signature(valid_content_id)
                .and_then(|s| s.params[0].as_ref())
                .map(|p| &p.kind),
            Some(&FlatParamKind::DirectRef { mutable: false }),
            "SOUNDNESS: callee RawView on Copy aggregate's ref field must reject DirectRef"
        );

        // Negative 2: Returning ContentMatch { schema, id } from top-level function escapes -> reject!
        let esc_id = item_id(820);
        let esc_caller_id = item_id(821);
        let mut eb = FuncBuilder::new(esc_id, sig(vec![t_ref_rc, t_u32], t_cm));
        let e_sc = eb.param(t_ref_rc, NO_ORIGIN);
        let e_x = eb.param(t_u32, NO_ORIGIN);
        let e_cm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_cm,
                variant: 0,
                active_field: None,
                fields: vec![e_sc, e_x],
            },
            t_cm,
            NO_ORIGIN,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(e_cm)));
        let esc_fn = eb.finish();

        let mut ecb = FuncBuilder::new(esc_caller_id, sig(vec![t_rc_schema, t_u32], t_u32));
        let ec_rc = ecb.param(t_rc_schema, NO_ORIGIN);
        let ec_x = ecb.param(t_u32, NO_ORIGIN);
        let ec_cell = ecb.cell(t_rc_schema, true, NO_ORIGIN);
        ecb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(ec_cell), NO_ORIGIN);
        ecb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: ec_cell,
                v: ec_rc,
            },
            NO_ORIGIN,
        );
        let ec_ref = ecb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: crate::jir::repr::Root::Cell(ec_cell),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_rc,
            NO_ORIGIN,
        );
        let ec_cm = ecb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: esc_id,
                    link_name: StrId(0),
                },
                args: vec![ec_ref, ec_x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_cm,
            NO_ORIGIN,
        );
        let ec_id = ecb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: ec_cm,
                variant: None,
                field: 1,
            },
            t_u32,
            NO_ORIGIN,
        );
        ecb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ec_id)));
        let esc_caller_fn = ecb.finish();
        let esc_table = BTreeMap::from([
            (
                JsName::new("esc_fn".to_owned()),
                make_link_item("esc_fn", esc_id, esc_fn.sig.clone(), &[], &interns),
            ),
            (
                JsName::new("esc_caller".to_owned()),
                make_link_item(
                    "esc_caller",
                    esc_caller_id,
                    esc_caller_fn.sig.clone(),
                    &["esc_fn"],
                    &interns,
                ),
            ),
        ]);
        let esc_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (JsName::new("esc_fn".to_owned()), Ok(esc_fn)),
            (JsName::new("esc_caller".to_owned()), Ok(esc_caller_fn)),
        ]);
        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_flat_abi(true);
        let esc_plan = AbiPlan::plan_with_effects(AbiPlan::input(
            &esc_table,
            &esc_funcs,
            &opts,
            &BTreeSet::new(),
            InterceptedOpPolicy::all_intercepted(),
        ));
        assert_ne!(
            esc_plan
                .call_signature(esc_id)
                .and_then(|s| s.params[0].as_ref())
                .map(|p| &p.kind),
            Some(&FlatParamKind::DirectRef { mutable: false }),
            "SOUNDNESS: returning Copy aggregate containing DirectRef param must fail closed"
        );

        // Negative 3: Mutable `&mut Rc<Schema>` packed into Copy aggregate must fail closed.
        let mut_id = item_id(825);
        let mut mb = FuncBuilder::new(mut_id, sig(vec![t_mut_rc, t_u32], t_u32));
        let m_sc = mb.param(t_mut_rc, NO_ORIGIN);
        let m_x = mb.param(t_u32, NO_ORIGIN);
        let m_cm = mb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_cm_mut,
                variant: 0,
                active_field: None,
                fields: vec![m_sc, m_x],
            },
            t_cm_mut,
            NO_ORIGIN,
        );
        let m_out = mb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: m_cm,
                variant: None,
                field: 1,
            },
            t_u32,
            NO_ORIGIN,
        );
        mb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(m_out)));
        let mut_fn = mb.finish();
        let mut_table = BTreeMap::from([(
            JsName::new("mut_fn".to_owned()),
            make_link_item("mut_fn", mut_id, mut_fn.sig.clone(), &[], &interns),
        )]);
        let mut_funcs: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(JsName::new("mut_fn".to_owned()), Ok(mut_fn))]);
        let mut_plan = AbiPlan::plan_with_effects(AbiPlan::input(
            &mut_table,
            &mut_funcs,
            &opts,
            &BTreeSet::new(),
            InterceptedOpPolicy::all_intercepted(),
        ));
        assert!(
            mut_plan.call_signature(mut_id).is_none(),
            "SOUNDNESS: mutable &mut Rc<T> in Copy aggregate must fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies DirectRef for NativeRc and HostHandle/Opaque including rewrite unboxing and fail-closed guards"
    )]
    fn wave9a_direct_ref_native_rc_and_host_handle_with_unboxing() {
        use mires_object::jir::semantic::StandardOperation;
        use mires_object::jir::types::{
            HeapAllocator, PointerForm, StructBoundaryKind, StructCandidate, StructMeta,
        };

        let mut interns = Interns::new();
        let t_u32 = TypeId(1);
        let t_item = TypeId(2);
        let t_ref_item = TypeId(3);
        let t_rc_item = TypeId(4);
        let t_ref_rc = TypeId(5);
        let t_dom = TypeId(6);
        let t_ref_dom = TypeId(7);
        let t_mut_dom = TypeId(8);
        let t_ucell = TypeId(9);
        let t_unsafe_dom = TypeId(10);
        let t_ref_unsafe_dom = TypeId(11);

        let s_item = interns.intern_str("LayoutItem");
        let s_rc = interns.intern_str("Rc");
        let s_dom = interns.intern_str("DomElement");
        let s_ucell = interns.intern_str("UnsafeCell");
        let s_udom = interns.intern_str("UnsafeDom");
        let s_f = interns.intern_str("f");
        let s_rc_deref = interns.intern_str("rc_deref");
        let s_rc_drop = interns.intern_str("rc_drop");

        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_item,
            name: Some(s_item),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 850,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_item,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_item)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_item,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_item,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ref_item)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_rc_item,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 851,
                },
                args: vec![t_item],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                ..JsFacts::plain(t_rc_item)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_rc,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_rc_item,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(t_ref_rc)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_dom,
            name: Some(s_dom),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 852,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_dom,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::Opaque,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                ..JsFacts::plain(t_dom)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_dom,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_dom,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(t_ref_dom)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_dom,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_dom,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(t_mut_dom)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ucell,
            name: Some(s_ucell),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 853,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_ucell,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_ucell),
        });
        interns.types.insert(TypeDescriptor {
            id: t_unsafe_dom,
            name: Some(s_udom),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 854,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_udom,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f),
                        ty: t_ucell,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::Opaque,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                ..JsFacts::plain(t_unsafe_dom)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_unsafe_dom,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_unsafe_dom,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(t_ref_unsafe_dom)
            },
        });
        let interns = Arc::new(interns);
        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_flat_abi(true);

        // --- Part A: &Rc<LayoutItem> with NativeRcDeref under all_intercepted vs baseline ---
        let rc_cmp_id = item_id(860);
        let rc_caller_id = item_id(861);
        let rc_deref_id = item_id(862);
        let build_rc_plan = |policy: InterceptedOpPolicy, with_drop_op: bool| -> AbiPlan {
            let mut b = FuncBuilder::new(rc_cmp_id, sig(vec![t_ref_rc, t_ref_rc], t_u32));
            let a = b.param(t_ref_rc, NO_ORIGIN);
            let c = b.param(t_ref_rc, NO_ORIGIN);
            let op_sem = if with_drop_op {
                CallSemantic::Standard(StandardOperation::NativeRcDrop)
            } else {
                CallSemantic::Standard(StandardOperation::NativeRcDeref)
            };
            let op_sym = if with_drop_op { s_rc_drop } else { s_rc_deref };
            let ra = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: rc_deref_id,
                        link_name: op_sym,
                    },
                    args: vec![a],
                    track_caller: CallerLocation::None,
                    semantic: op_sem.clone(),
                },
                t_ref_item,
                NO_ORIGIN,
            );
            let _rb = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: rc_deref_id,
                        link_name: op_sym,
                    },
                    args: vec![c],
                    track_caller: CallerLocation::None,
                    semantic: op_sem,
                },
                t_ref_item,
                NO_ORIGIN,
            );
            let item_v = b.op(FuncBuilder::ENTRY, OpKind::Deref(ra), t_item, NO_ORIGIN);
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: item_v,
                    variant: None,
                    field: 0,
                },
                t_u32,
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            let cmp_fn = b.finish();

            let mut cb = FuncBuilder::new(rc_caller_id, sig(vec![t_rc_item, t_rc_item], t_u32));
            let x = cb.param(t_rc_item, NO_ORIGIN);
            let y = cb.param(t_rc_item, NO_ORIGIN);
            let cx = cb.cell(t_rc_item, true, NO_ORIGIN);
            let cy = cb.cell(t_rc_item, true, NO_ORIGIN);
            cb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cx), NO_ORIGIN);
            cb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cy), NO_ORIGIN);
            cb.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell: cx, v: x },
                NO_ORIGIN,
            );
            cb.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell: cy, v: y },
                NO_ORIGIN,
            );
            let rx = cb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: crate::jir::repr::Root::Cell(cx),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_rc,
                NO_ORIGIN,
            );
            let ry = cb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: crate::jir::repr::Root::Cell(cy),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_rc,
                NO_ORIGIN,
            );
            let res = cb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: rc_cmp_id,
                        link_name: StrId(0),
                    },
                    args: vec![rx, ry],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_u32,
                NO_ORIGIN,
            );
            cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            let caller_fn = cb.finish();

            let table = BTreeMap::from([
                (
                    JsName::new("cmp_rc".to_owned()),
                    make_link_item("cmp_rc", rc_cmp_id, cmp_fn.sig.clone(), &[], &interns),
                ),
                (
                    JsName::new("rc_caller".to_owned()),
                    make_link_item(
                        "rc_caller",
                        rc_caller_id,
                        caller_fn.sig.clone(),
                        &["cmp_rc"],
                        &interns,
                    ),
                ),
            ]);
            let funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
                (JsName::new("cmp_rc".to_owned()), Ok(cmp_fn)),
                (JsName::new("rc_caller".to_owned()), Ok(caller_fn)),
            ]);
            AbiPlan::plan_with_effects(AbiPlan::input(
                &table,
                &funcs,
                &opts,
                &BTreeSet::new(),
                policy,
            ))
        };

        let rc_plan = build_rc_plan(InterceptedOpPolicy::all_intercepted(), false);
        let rc_sig = rc_plan
            .call_signature(rc_cmp_id)
            .expect("&Rc<T> comparator must get DirectRef under NATIVE_RC policy");
        assert_eq!(
            rc_sig.params[0].as_ref().map(|p| &p.kind),
            Some(&FlatParamKind::DirectRef { mutable: false })
        );
        assert_eq!(
            rc_sig.params[1].as_ref().map(|p| &p.kind),
            Some(&FlatParamKind::DirectRef { mutable: false })
        );
        // SOUNDNESS: NativeRc* standard-op callees (`NativeRcStrongCount`, etc.) MUST NEVER be
        // flattened by `abi_flat`, or Phase C `native_rc.rs` call-site interception would miss
        // the rewritten `Rc<T>` argument and fall back to the dead baseline stub.
        let rc_strong_id = item_id(863);
        let rc_strong_caller_id = item_id(864);
        let mut sb = FuncBuilder::new(rc_strong_id, sig(vec![t_ref_rc], t_u32));
        let sp = sb.param(t_ref_rc, NO_ORIGIN);
        let _sd = sb.op(FuncBuilder::ENTRY, OpKind::Deref(sp), t_rc_item, NO_ORIGIN);
        let s_one = sb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            t_u32,
            NO_ORIGIN,
        );
        sb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s_one)));
        let rc_strong_fn = sb.finish();
        let mut scb = FuncBuilder::new(rc_strong_caller_id, sig(vec![t_rc_item], t_u32));
        let sx = scb.param(t_rc_item, NO_ORIGIN);
        let scx = scb.cell(t_rc_item, true, NO_ORIGIN);
        scb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(scx), NO_ORIGIN);
        scb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell: scx, v: sx },
            NO_ORIGIN,
        );
        let srx = scb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: crate::jir::repr::Root::Cell(scx),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_rc,
            NO_ORIGIN,
        );
        let sres = scb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: rc_strong_id,
                    link_name: s_rc_deref,
                },
                args: vec![srx],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeRcStrongCount),
            },
            t_u32,
            NO_ORIGIN,
        );
        scb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sres)));
        let rc_strong_caller_fn = scb.finish();
        let rc_strong_table = BTreeMap::from([
            (
                JsName::new("mires_rc_strong_count".to_owned()),
                make_link_item(
                    "mires_rc_strong_count",
                    rc_strong_id,
                    rc_strong_fn.sig.clone(),
                    &[],
                    &interns,
                ),
            ),
            (
                JsName::new("rc_strong_caller".to_owned()),
                make_link_item(
                    "rc_strong_caller",
                    rc_strong_caller_id,
                    rc_strong_caller_fn.sig.clone(),
                    &["mires_rc_strong_count"],
                    &interns,
                ),
            ),
        ]);
        let rc_strong_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (
                JsName::new("mires_rc_strong_count".to_owned()),
                Ok(rc_strong_fn),
            ),
            (
                JsName::new("rc_strong_caller".to_owned()),
                Ok(rc_strong_caller_fn),
            ),
        ]);
        let rc_strong_plan = AbiPlan::plan_with_effects(AbiPlan::input(
            &rc_strong_table,
            &rc_strong_funcs,
            &opts,
            &BTreeSet::new(),
            InterceptedOpPolicy::all_intercepted(),
        ));
        assert!(
            rc_strong_plan.call_signature(rc_strong_id).is_none(),
            "SOUNDNESS: NativeRcStrongCount standard-op callee must stay unflattened for Phase-C interception"
        );
        assert!(
            build_rc_plan(InterceptedOpPolicy::baseline(), false)
                .call_signature(rc_cmp_id)
                .is_none(),
            "baseline policy without NATIVE_RC or opaque_types must keep &Rc<T> fail-closed"
        );
        assert!(
            build_rc_plan(InterceptedOpPolicy::all_intercepted(), true)
                .call_signature(rc_cmp_id)
                .is_none(),
            "SOUNDNESS: non-readonly NativeRcDrop on &Rc<T> must reject DirectRef"
        );

        // --- Part B: &DomElement (`HostHandle`/`Opaque`) gets DirectRef AND unboxes entry cells ---
        let dom_cmp_id = item_id(870);
        let dom_caller_id = item_id(871);
        let dom_cmp_name = JsName::new("cmp_dom".to_owned());
        let dom_caller_name = JsName::new("dom_caller".to_owned());

        let mut db = FuncBuilder::new(dom_cmp_id, sig(vec![t_ref_dom, t_ref_dom], t_u32));
        let da = db.param(t_ref_dom, NO_ORIGIN);
        let dc = db.param(t_ref_dom, NO_ORIGIN);
        let _va = db.op(FuncBuilder::ENTRY, OpKind::Deref(da), t_dom, NO_ORIGIN);
        let _vc = db.op(FuncBuilder::ENTRY, OpKind::Deref(dc), t_dom, NO_ORIGIN);
        let zero = db.op(
            FuncBuilder::ENTRY,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            NO_ORIGIN,
        );
        db.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(zero)));
        let dom_cmp_fn = db.finish();

        let mut dcb = FuncBuilder::new(dom_caller_id, sig(vec![t_dom, t_dom], t_u32));
        let dx = dcb.param(t_dom, NO_ORIGIN);
        let dy = dcb.param(t_dom, NO_ORIGIN);
        let dcx = dcb.cell(t_dom, true, NO_ORIGIN);
        let dcy = dcb.cell(t_dom, true, NO_ORIGIN);
        dcb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(dcx), NO_ORIGIN);
        dcb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(dcy), NO_ORIGIN);
        dcb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell: dcx, v: dx },
            NO_ORIGIN,
        );
        dcb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell: dcy, v: dy },
            NO_ORIGIN,
        );
        let drx = dcb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: crate::jir::repr::Root::Cell(dcx),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_dom,
            NO_ORIGIN,
        );
        let dry = dcb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: crate::jir::repr::Root::Cell(dcy),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_dom,
            NO_ORIGIN,
        );
        let dres = dcb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dom_cmp_id,
                    link_name: StrId(0),
                },
                args: vec![drx, dry],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        dcb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(dres)));
        let dom_caller_fn = dcb.finish();

        let dom_table = BTreeMap::from([
            (
                dom_cmp_name.clone(),
                make_link_item("cmp_dom", dom_cmp_id, dom_cmp_fn.sig.clone(), &[], &interns),
            ),
            (
                dom_caller_name.clone(),
                make_link_item(
                    "dom_caller",
                    dom_caller_id,
                    dom_caller_fn.sig.clone(),
                    &["cmp_dom"],
                    &interns,
                ),
            ),
        ]);
        let dom_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (dom_cmp_name.clone(), Ok(dom_cmp_fn)),
            (dom_caller_name, Ok(dom_caller_fn)),
        ]);
        let dom_plan = AbiPlan::plan_with_effects(AbiPlan::input(
            &dom_table,
            &dom_funcs,
            &opts,
            &BTreeSet::new(),
            InterceptedOpPolicy::baseline(),
        ));
        let dom_sig = dom_plan
            .call_signature(dom_cmp_id)
            .expect("&DomElement HostHandle/Opaque must get DirectRef");
        assert_eq!(
            dom_sig.params[0].as_ref().map(|p| &p.kind),
            Some(&FlatParamKind::DirectRef { mutable: false })
        );
        assert_eq!(
            dom_sig.params[1].as_ref().map(|p| &p.kind),
            Some(&FlatParamKind::DirectRef { mutable: false })
        );

        let verified_dom: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = dom_funcs
            .into_iter()
            .map(|(k, r)| {
                (
                    k,
                    r.map(|f| {
                        f.into_verified_with_interns::<PreAbi>(&interns)
                            .expect("pre-abi verifies")
                    }),
                )
            })
            .collect();
        let rewritten_dom =
            dom_plan.rewrite_subset_verified(verified_dom, &dom_table, &BTreeMap::new());
        let rw_cmp = rewritten_dom[&dom_cmp_name]
            .as_ref()
            .expect("rewritten cmp_dom must verify");
        assert!(
            rw_cmp.as_func().cells.iter().all(|cell| !cell.boxed),
            "HostHandle/Opaque DirectRef entry cells must be unboxed by try_unbox_scalar_ref_cell"
        );

        // Negatives: `&mut DomElement` and `&UnsafeDom` (UnsafeCell) must fail closed!
        assert!(!is_direct_host_handle_ty(
            &interns.types,
            Some(&interns),
            t_unsafe_dom
        ));
        assert!(
            plan_flat_param_with_opaque_and_opt(
                None,
                &interns.types,
                Some(&interns),
                t_mut_dom,
                false,
                None,
                None,
                false,
            )
            .is_none(),
            "SOUNDNESS: &mut DomElement must not get DirectRef"
        );
        assert!(
            plan_flat_param_with_opaque_and_opt(
                None,
                &interns.types,
                Some(&interns),
                t_ref_unsafe_dom,
                false,
                None,
                None,
                false,
            )
            .is_none(),
            "SOUNDNESS: UnsafeCell-containing HostHandle must not get DirectRef"
        );
    }
}
