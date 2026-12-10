//! Whole-program flat direct-call ABI planning ([`AbiPlan`], [`plan_excluding`]).

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::analysis::effects::{Purity, Summaries};
use crate::analysis::param_use::{self, ParamKind, ParamUse, WrittenFields};
use crate::analysis::reach::InterceptedOpPolicy;
use crate::analysis::refs::{self, RefScan};
use crate::analysis::type_escape::TypeTableKey;
use crate::item::{JsName, LinkItem, Linkage};
use crate::jir::decline::{BoundaryDecline, Decline, LowerDecline, OpClass};
use crate::jir::repr::{
    AbiRewritten, Carrier, Func, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm, Root,
    ThrowingOpMut, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BodySemantic, CallSemantic, CastKind, DropGlue, ItemId, TypeId, UnaryOp,
};
use crate::jir::summary::{self, ItemClass};
use crate::jir::types::{TypeKind, TypeTable};
use crate::lower::js::emit::spill_name;
use crate::opt::candidates;
use crate::opts::Opts;
use crate::plan::bstr_abi::{self, BstrAugmentCx};
use crate::plan::names::{synthesized_static_item, NamePool};
use rcgjs_object::ident::push_json_string as push_string;

use super::rewrite::{rewrite_callee_with, rewrite_calls, unbox_scalar_ref_cells};
use super::shapes::{
    flat_param_with_opaque, flat_result_with_opaque, niche_payload_needs_clone,
    niche_product_result_shape_with_opaque, recursive_shape_with_opaque, scalar_leaf_op,
    scalar_leaf_result, sentinel_result_shape, shape_agrees_with_opaque, signature_shape,
    slice_param, slice_result_shape, tagged_shape_with_opaque, FlatParam, FlatParamKind,
    FlatResult, FlatResultKind, FlatReturnMode, FlatSig, LaneComponent, NicheProductResultShape,
    ParamAccess, ProductNode, SentinelResultShape,
};
use super::zero_offset::{specialize_zero_offset_slices, ZeroOffsetContext};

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
    #[cfg(test)]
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

/// Summary and caller evidence consumed by one physical ABI decision.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CrossCrateEvidence {
    pub summary_available: bool,
    summary_validated: bool,
    pub body_decoded: bool,
    pub caller_count: u32,
    pub crosses_crate: bool,
    pub producer_crate: Option<String>,
    pub caller_crates: Vec<String>,
}

impl CrossCrateEvidence {
    /// Whether this item's physical summary passed [`summary::PhysicalSummary::validate`].
    pub const fn is_summary_validated(&self) -> bool {
        self.summary_validated
    }

    /// Marks this evidence as backed by a validated physical summary, requiring the unforgeable
    /// [`summary::ValidatedPhysicalSummary`] proof token.
    pub(crate) fn mark_validated(&mut self, _proof: summary::ValidatedPhysicalSummary<'_>) {
        self.summary_validated = true;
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

    fn record_callers(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        name: &JsName,
        callers: &BTreeSet<JsName>,
    ) {
        let Some(record) = self.decisions.get_mut(name) else {
            return;
        };
        let producer = table.get(name).map(|item| item.crate_name.as_str());
        let caller_crates: BTreeSet<&str> = callers
            .iter()
            .filter_map(|caller| table.get(caller))
            .map(|item| item.crate_name.as_str())
            .collect();
        record.cross_crate.caller_count = callers.len().min(u32::MAX as usize) as u32;
        record.cross_crate.crosses_crate =
            producer.is_some_and(|producer| caller_crates.iter().any(|caller| *caller != producer));
        record.cross_crate.caller_crates = caller_crates.into_iter().map(str::to_owned).collect();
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

    /// Copies a canonical source's already selected direct-call targets to its private body.
    pub(super) fn inherit_clone_retargets(&mut self) {
        for (clone, source) in self.clones.clone() {
            let Some(retargets) = self.call_retargets.get(&source).cloned() else {
                continue;
            };
            let entry = self.call_retargets.entry(clone).or_default();
            for (item, target) in retargets {
                entry.entry(item).or_insert(target);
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
}

impl AbiPlan {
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
            sig.params.iter().flatten().any(FlatParam::is_i64_pair)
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

        // Map each flat item's source and target JS names to its index so caller -> callee edges
        // resolve in O(log V).
        let mut by_name: BTreeMap<&JsName, Vec<usize>> = BTreeMap::new();
        for (idx, &item) in items.iter().enumerate() {
            if let Some(target) = self.names.get(&item) {
                by_name.entry(target).or_default().push(idx);
                if let Some(source) = self.clones.get(target) {
                    by_name.entry(source).or_default().push(idx);
                }
            }
        }

        // Union items sharing a caller (`caller_owner`) and caller -> callee pairs (`by_name`).
        let mut caller_owner: BTreeMap<&JsName, usize> = BTreeMap::new();
        for (idx, &item) in items.iter().enumerate() {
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
    pub(crate) fn subset(&self, selected: &BTreeSet<ItemId>) -> AbiPlan {
        let flat: BTreeMap<ItemId, FlatSig> = self
            .flat
            .iter()
            .filter(|(item, _)| selected.contains(item))
            .map(|(item, sig)| (*item, sig.clone()))
            .collect();
        let names: BTreeMap<ItemId, JsName> = self
            .names
            .iter()
            .filter(|(item, _)| selected.contains(item))
            .map(|(item, name)| (*item, name.clone()))
            .collect();
        let targets: BTreeSet<JsName> = names.values().cloned().collect();
        let clones = self
            .clones
            .iter()
            .filter(|(clone, _)| targets.contains(*clone))
            .map(|(clone, source)| (clone.clone(), source.clone()))
            .collect();
        let synthetic_items = self
            .synthetic_items
            .iter()
            .filter(|(clone, _)| targets.contains(*clone))
            .map(|(clone, item)| (clone.clone(), *item))
            .collect();
        let site_retargets = self
            .site_retargets
            .iter()
            .filter_map(|(caller, sites)| {
                let retained: BTreeMap<(RBlockId, usize), ItemId> = sites
                    .iter()
                    .filter(|(_, item)| selected.contains(item))
                    .map(|(&site, &item)| (site, item))
                    .collect();
                (!retained.is_empty()).then(|| (caller.clone(), retained))
            })
            .collect();
        let call_retargets = self
            .call_retargets
            .iter()
            .filter_map(|(caller, retargets)| {
                let retained: crate::lower::CallRetargets = retargets
                    .iter()
                    .filter(|(item, _)| selected.contains(item))
                    .map(|(item, target)| (*item, target.clone()))
                    .collect();
                (!retained.is_empty()).then(|| (caller.clone(), retained))
            })
            .collect();
        let callers: BTreeMap<ItemId, BTreeSet<JsName>> = self
            .callers
            .iter()
            .filter(|(item, _)| selected.contains(item))
            .map(|(item, callers)| (*item, callers.clone()))
            .collect();
        let mut touched = targets;
        touched.extend(callers.values().flatten().cloned());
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
        AbiPlan {
            flat,
            names,
            declined: self.declined.clone(),
            decisions: self.decisions.clone(),
            touched,
            spill_names,
            sentinel_err,
            clones,
            synthetic_items,
            site_retargets,
            call_retargets,
            callers,
        }
    }

    /// Applies the accepted economic groups and records one terminal reason for every rejected
    /// legal signature while retaining all summary and boundary evidence.
    pub(crate) fn with_economic_selection(
        &self,
        selected: &BTreeSet<ItemId>,
        reasons: &BTreeMap<ItemId, AbiReason>,
    ) -> AbiPlan {
        let mut plan = self.subset(selected);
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

    #[cfg(test)]
    pub(crate) fn decision(&self, name: &JsName) -> Option<&AbiDecision> {
        self.decisions.get(name).map(|record| &record.decision)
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
            .map(|name| {
                synthesized_static_item(
                    name.clone(),
                    format!("\nlet {};\n", name.as_str()),
                    "flat direct-call ABI spill register",
                )
            })
            .collect();
        if let Some(name) = self.sentinel_err.clone() {
            items.push(synthesized_static_item(
                name.clone(),
                format!("\nconst {} = {{}};\n", name.as_str()),
                "flat direct-call ABI sentinel error token",
            ));
        }
        items
    }

    /// The sidecar's `abi` block, or `None` when there was nothing to plan.
    pub fn json(&self, applied: bool) -> Option<String> {
        if self.flat.is_empty() && self.declined.is_empty() {
            return None;
        }
        let mut rows: Vec<(&JsName, &FlatSig)> = self
            .flat
            .iter()
            .filter_map(|(item, sig)| Some((self.names.get(item)?, sig)))
            .collect();
        rows.sort_by(|a, b| a.0.as_str().cmp(b.0.as_str()));
        let mut out = String::new();
        let _ = write!(
            out,
            "{{\"applied\":{applied},\"registers\":{},\"flat\":[",
            self.registers()
        );
        for (index, (name, sig)) in rows.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push_str("{\"item\":");
            push_string(&mut out, name.as_str());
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
                self.clones.contains_key(*name),
            );
        }
        out.push_str("],\"declined\":[");
        for (index, (name, decline)) in self.declined.iter().enumerate() {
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

    fn rewrite_entries<'a>(
        &self,
        funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        lookup_types: impl Fn(&JsName) -> Option<&'a TypeTable> + Sync,
    ) -> BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>> {
        if self.flat.is_empty() {
            return funcs
                .into_iter()
                .map(|(name, entry)| (name, entry.map(VerifiedFunc::into_abi_rewritten_unchanged)))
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
            let needs_rewrite = self.site_retargets.contains_key(&name)
                || (self.names.get(&vf.item) == Some(&name) && self.flat.contains_key(&vf.item))
                || self.touched.contains(&name);
            if needs_rewrite {
                to_rewrite.push((name, vf));
            } else {
                out.insert(name, Ok(vf.into_abi_rewritten_unchanged()));
            }
        }
        let rewrite_one = |(name, vf): (JsName, VerifiedFunc<PreAbi>)| {
            let sites = self.site_retargets.get(&name);
            let callee_sig = (self.names.get(&vf.item) == Some(&name))
                .then(|| self.flat.get(&vf.item))
                .flatten();
            let is_touched = self.touched.contains(&name);
            let Some(types) = lookup_types(&name) else {
                return (
                    name,
                    Err(Decline::Lower(LowerDecline::Other {
                        op: OpClass::Region,
                        detail: "plan/abi_flat: missing type table for rewritten function"
                            .to_owned(),
                    })),
                );
            };
            let carriers = vf.carrier_policy();
            let verified = vf
                .try_rewrite_to_abi(types, carriers, |func| {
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
                        rewrite_callee_with(func, sig, Some(types));
                    }
                    if is_touched {
                        rewrite_calls(func, self, Some(types));
                        unbox_scalar_ref_cells(func, types);
                    }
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
        self.rewrite_entries(funcs, |name| {
            clone_items
                .get(name)
                .or_else(|| source_table.get(name))
                .and_then(|item| item.jir.interns())
                .map(|interns| &interns.types)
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
        self.rewrite_entries(funcs, |name| type_table(table, name))
    }
}

/// The type table of the object `name` was read from.
pub(super) fn type_table<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    name: &JsName,
) -> Option<&'a TypeTable> {
    table
        .get(name)
        .and_then(|item| item.jir.interns())
        .map(|interns| &interns.types)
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
    evidence.summary_available = true;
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

struct ProgramCallScan {
    scan: RefScan,
    callers: BTreeMap<ItemId, BTreeSet<JsName>>,
    result_used: BTreeSet<ItemId>,
    pinned_by_tracked_caller: BTreeSet<ItemId>,
    invoke_call_sites: BTreeSet<ItemId>,
    ineligible: BTreeSet<ItemId>,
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
        None => InterceptedOpPolicy {
            fat_str,
            ..InterceptedOpPolicy::baseline()
        },
    };
    AbiPlan::plan_with_effects(table, funcs, opts, excluded, op_policy, opaque_types, None)
}

impl AbiPlan {
    /// Plans the flat ABI, reusing precomputed whole-program `effects` summaries from Phase O when
    /// available instead of recomputing callgraph + effects from scratch.
    pub(crate) fn plan_with_effects<F: Borrow<Func> + Sync>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        opts: &Opts,
        excluded: &BTreeSet<ItemId>,
        op_policy: InterceptedOpPolicy,
        opaque_types: Option<&BTreeSet<TypeId>>,
        precomputed_effects: Option<&Summaries>,
    ) -> AbiPlan {
        if !opts.link.flat_abi || !opts.applies(crate::opts::OptimizerPass::Sroa) {
            return AbiPlan::default();
        }
        let mut plan = PlannedAbi::default();
        let optimized = opts.is_optimized();
        let chunked = crate::link::is_chunked(opts, table);
        let allow_sentinel = optimized && !chunked;

        crate::profile::time("abi_flat.physical_summaries", || {
            record_physical_summaries(
                table,
                funcs,
                allow_sentinel,
                op_policy,
                opaque_types,
                &mut plan,
            );
        });
        let mut effective_excluded = excluded.clone();
        let call_scan = crate::profile::time("abi_flat.scan_refs", || {
            scan_program_refs_and_callers(table, funcs, &mut effective_excluded, &mut plan)
        });
        let potential_params = crate::profile::time("abi_flat.potential_params", || {
            build_potential_params(table, funcs, opaque_types)
        });
        let owned_effects;
        let effects = match precomputed_effects {
            Some(summaries) => summaries,
            None => {
                owned_effects = compute_program_effects(table, funcs);
                &owned_effects
            }
        };

        let mut candidates = crate::profile::time("abi_flat.candidates", || {
            build_candidates(
                &CandidateBuildCx {
                    table,
                    funcs,
                    opts,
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
                table,
                &call_scan.callers,
                opaque_types,
                &mut candidates,
            );
            let mut pool = NamePool::from_table(table);
            materialize_flat_candidates(
                candidates,
                &flat,
                &call_scan.callers,
                &call_scan.result_used,
                &mut pool,
                &mut plan,
            );
            pool
        });

        // Phase 5A: Interprocedural read-only ByteStr `&[u8]` physical specialization under
        // `OptimizerMode::On` + `js-str=bytes`. Runs before `finalize_generated_names` so ByteStr
        // clones inherit any regular `abi_flat` direct-call retargets automatically.
        crate::profile::time("abi_flat.bstr_abi", || {
            bstr_abi::augment_plan(
                BstrAugmentCx {
                    table,
                    funcs,
                    opts,
                    excluded: &effective_excluded,
                    ineligible: &call_scan.ineligible,
                    pinned_by_tracked_caller: &call_scan.pinned_by_tracked_caller,
                    fat_str: op_policy.fat_str,
                },
                &mut pool,
                &mut plan,
            );
        });

        // Phase 3C: Whole-program zero-offset slice specialization (`off === 0`) when optimized.
        if optimized {
            crate::profile::time("abi_flat.zero_offset", || {
                specialize_zero_offset_slices(
                    ZeroOffsetContext {
                        table,
                        funcs,
                        excluded: &effective_excluded,
                        non_call_named: &call_scan.scan.named,
                        ineligible: &call_scan.ineligible,
                        pinned_by_tracked_caller: &call_scan.pinned_by_tracked_caller,
                        chunked,
                        native_vec_enabled: op_policy.native_vec,
                    },
                    &mut plan,
                );
            });
        }

        crate::profile::time("abi_flat.finalize", || {
            plan.finalize_generated_names(&mut pool)
        })
    }
}

fn record_physical_summaries<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    allow_sentinel: bool,
    op_policy: InterceptedOpPolicy,
    opaque_types: Option<&BTreeSet<TypeId>>,
    plan: &mut PlannedAbi,
) {
    let full_verify = crate::opt::witness::enabled();
    let entries: Vec<(&JsName, Result<&Func, &Decline>)> = funcs
        .iter()
        .map(|(name, res)| (name, res.as_ref().map(Borrow::borrow)))
        .collect();
    let eval_one = |&(name, func): &(&JsName, Result<&Func, &Decline>)| {
        let item = table.get(name);
        let aggregate_body = item
            .and_then(|item| item.jir.summary())
            .is_some_and(|summary| summary.class().contains(ItemClass::AGGREGATE));
        let aggregate = aggregate_body
            || func.ok().is_some_and(|func| {
                let Some(types) = item
                    .and_then(|item| item.jir.interns())
                    .map(|interns| &interns.types)
                else {
                    return false;
                };
                if func.params().iter().any(|param| {
                    let ty = func.values[*param].ty;
                    slice_param(func, types, *param, ty).is_some()
                        || flat_param_with_opaque(Some(func), types, ty, true, opaque_types)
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
        let reason = match func {
            Ok(_) => validation.err(),
            Err(decline) => Some(AbiReason::from_code(decline.code())),
        };
        Some((evidence, reason))
    };
    let evaluated = if entries.len() > 32 && crate::par::num_threads() > 1 {
        crate::par::map(&entries, eval_one)
    } else {
        entries.iter().map(eval_one).collect()
    };
    for ((name, _), result) in entries.into_iter().zip(evaluated) {
        let Some((evidence, reason)) = result else {
            continue;
        };
        plan.record_evidence(name, evidence);
        match reason {
            None => {
                plan.consider_mut(name, AbiReason::NoPhysicalShape);
            }
            Some(reason) => plan.record_reason(name, reason),
        }
    }
}

struct FuncScanResult {
    scan: RefScan,
    callees: Vec<ItemId>,
    excluded: Vec<ItemId>,
    result_used: Vec<ItemId>,
    invoke_call_sites: Vec<ItemId>,
    unmodeled_refs: Vec<ItemId>,
    caller_location: bool,
}

fn scan_one_func(
    name: &JsName,
    func: &Func,
    table: &BTreeMap<JsName, LinkItem>,
    by_name: &BTreeMap<&str, ItemId>,
) -> FuncScanResult {
    let link_item = table.get(name);
    let types = link_item
        .and_then(|item| item.jir.interns())
        .map(|interns| &interns.types);
    let mut scan = RefScan::default();
    let mut callees = Vec::new();
    let mut excluded = Vec::new();
    let mut result_used = Vec::new();
    let mut invoke_call_sites = Vec::new();

    for block in &func.blocks {
        for (op_index, op) in block.all_ops().enumerate() {
            refs::scan_op(func, op, types, &mut scan);
            if let OpKind::Call {
                callee: RCallee::Direct { item, .. },
                args,
                semantic,
                ..
            } = &op.kind
            {
                if semantic.is_host() {
                    continue;
                }
                let is_fmt_site = matches!(
                    semantic,
                    CallSemantic::Standard(op)
                        if crate::lower::semantic_ops::fmt_kernel::is_format_machinery(*op)
                );
                let has_non_baseline_arg = args.iter().any(|&arg| {
                    func.values
                        .get(arg)
                        .is_some_and(|def| def.carrier != Carrier::Baseline)
                });
                if is_fmt_site || has_non_baseline_arg {
                    excluded.push(*item);
                }
                callees.push(*item);
                if op.result.is_some() {
                    result_used.push(*item);
                }
                if block.is_invoke_op(op_index) {
                    invoke_call_sites.push(*item);
                }
            }
        }
    }

    callees.sort_unstable();
    callees.dedup();

    // A lowered item whose baseline text names a candidate without a modeled JIR direct call
    // keeps that candidate ineligible so the two lowerings cannot disagree.
    let mut unmodeled_refs = Vec::new();
    if let Some(item) = link_item {
        for referenced in &item.refs {
            let Some(id) = by_name.get(referenced.as_str()) else {
                continue;
            };
            if callees.binary_search(id).is_err() {
                unmodeled_refs.push(*id);
            }
        }
    }

    FuncScanResult {
        scan,
        callees,
        excluded,
        result_used,
        invoke_call_sites,
        unmodeled_refs,
        caller_location: func.sig.abi.caller_location,
    }
}

fn scan_program_refs_and_callers<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    excluded: &mut BTreeSet<ItemId>,
    plan: &mut PlannedAbi,
) -> ProgramCallScan {
    let entries: Vec<(&JsName, &Func)> = funcs
        .iter()
        .filter_map(|(name, func)| Some((name, func.as_ref().ok()?.borrow())))
        .collect();
    let lowered: BTreeMap<ItemId, &JsName> = entries
        .iter()
        .map(|&(name, func)| (func.item, name))
        .collect();
    let by_name: BTreeMap<&str, ItemId> = lowered
        .iter()
        .map(|(item, name)| (name.as_str(), *item))
        .collect();

    let mut scan = RefScan::default();
    scan.named
        .extend(refs::named_by_unlowered(table, funcs, &by_name));

    let per_func = if entries.len() > 32 && crate::par::num_threads() > 1 {
        crate::par::map(&entries, |&(name, func)| {
            scan_one_func(name, func, table, &by_name)
        })
    } else {
        entries
            .iter()
            .map(|&(name, func)| scan_one_func(name, func, table, &by_name))
            .collect()
    };

    let mut callers: BTreeMap<ItemId, BTreeSet<JsName>> = BTreeMap::new();
    let mut result_used: BTreeSet<ItemId> = BTreeSet::new();
    let mut pinned_by_tracked_caller: BTreeSet<ItemId> = BTreeSet::new();
    let mut invoke_call_sites: BTreeSet<ItemId> = BTreeSet::new();
    let mut unmodeled_refs: BTreeSet<ItemId> = BTreeSet::new();

    for ((name, _), res) in entries.into_iter().zip(per_func) {
        scan.named.extend(res.scan.named);
        scan.dropped.extend(res.scan.dropped);
        for (ty, targets) in res.scan.fn_pointer_targets {
            scan.fn_pointer_targets
                .entry(ty)
                .or_default()
                .extend(targets);
        }
        excluded.extend(res.excluded);
        for callee in &res.callees {
            callers.entry(*callee).or_default().insert(name.clone());
        }
        if res.caller_location {
            pinned_by_tracked_caller.extend(res.callees);
        }
        result_used.extend(res.result_used);
        invoke_call_sites.extend(res.invoke_call_sites);
        unmodeled_refs.extend(res.unmodeled_refs);
    }

    for (item, item_callers) in &callers {
        if let Some(name) = lowered.get(item) {
            plan.record_callers(table, name, item_callers);
        }
    }

    let mut ineligible = scan.ineligible();
    ineligible.extend(excluded.iter().copied());
    ineligible.extend(unmodeled_refs);

    ProgramCallScan {
        scan,
        callers,
        result_used,
        pinned_by_tracked_caller,
        invoke_call_sites,
        ineligible,
    }
}

fn build_potential_params<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> BTreeMap<ItemId, Vec<Option<FlatParam>>> {
    let entries: Vec<(&JsName, &Func)> = funcs
        .iter()
        .filter_map(|(name, func)| Some((name, func.as_ref().ok()?.borrow())))
        .collect();
    let build_one = |&(name, func): &(&JsName, &Func)| {
        let types = type_table(table, name)?;
        let mut any_some = false;
        let shapes: Vec<Option<FlatParam>> = func
            .params()
            .iter()
            .map(|param| {
                if func.values[*param].carrier != Carrier::Baseline {
                    return None;
                }
                let ty = func.values[*param].ty;
                let shape = slice_param(func, types, *param, ty)
                    .or_else(|| flat_param_with_opaque(Some(func), types, ty, true, opaque_types));
                any_some |= shape.is_some();
                shape
            })
            .collect();
        any_some.then_some((func.item, shapes))
    };
    if entries.len() > 32 && crate::par::num_threads() > 1 {
        crate::par::map(&entries, build_one)
            .into_iter()
            .flatten()
            .collect()
    } else {
        entries.iter().filter_map(build_one).collect()
    }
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

struct EvaluatedResult {
    result: Option<FlatResult>,
    forwards: BTreeSet<(ItemId, usize)>,
    forward_sites: u32,
    hot_forward: bool,
    reason: Option<AbiReason>,
}

struct CandidateBuildCx<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    opts: &'a Opts,
    excluded: &'a BTreeSet<ItemId>,
    allow_sentinel: bool,
    op_policy: InterceptedOpPolicy,
    opaque_types: Option<&'a BTreeSet<TypeId>>,
    call_scan: &'a ProgramCallScan,
    potential_params: &'a BTreeMap<ItemId, Vec<Option<FlatParam>>>,
    effects: &'a Summaries,
}

fn evaluate_result_candidate<F: Borrow<Func>>(
    cx: &CandidateBuildCx<'_, F>,
    func: &Func,
    types: &TypeTable,
    allow_sentinel: bool,
) -> EvaluatedResult {
    let mut out = EvaluatedResult {
        result: None,
        forwards: BTreeSet::new(),
        forward_sites: 0,
        hot_forward: false,
        reason: None,
    };
    let Some(candidate) =
        flat_result_with_opaque(types, func.sig.result, allow_sentinel, cx.opaque_types)
    else {
        return out;
    };
    if !returns_baseline(func, candidate.ty) {
        out.reason = Some(AbiReason::ResultCarrier);
        return out;
    }
    let Some(direct_callers) = cx
        .call_scan
        .callers
        .get(&func.item)
        .filter(|set| !set.is_empty())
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

    for caller in direct_callers {
        match caller_accepts_result(
            cx.table,
            cx.funcs,
            caller,
            func.item,
            &candidate,
            cx.potential_params,
            cx.opaque_types,
        ) {
            CallerResultStatus::Unboxed(observed) => {
                accepted_callers += 1;
                observed_field |= observed.read || !observed.forwards.is_empty();
                out.forwards.extend(observed.forwards);
                out.forward_sites += observed.forward_sites;
                out.hot_forward |= observed.hot_forward;
            }
            CallerResultStatus::Escaping
                if plain_speed_result && cx.funcs.get(caller).is_some_and(Result::is_ok) =>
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

fn param_kinds_for_shapes(shapes: &[Option<FlatParam>]) -> Vec<Option<ParamKind>> {
    shapes
        .iter()
        .map(|shape| {
            shape.as_ref().and_then(|shape| match &shape.kind {
                FlatParamKind::I64Pair | FlatParamKind::ByteStr { .. } => None,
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

/// Applies copy-back/invoke/mutability filters to `shapes` and `result_flag` using precomputed
/// `uses`, and seeds per-field write masks on surviving `&mut` aggregate shapes. Returns whether
/// an aggregate result was cleared due to an invoke call site.
fn filter_param_shapes<F: Borrow<Func>>(
    cx: &CandidateBuildCx<'_, F>,
    name: &JsName,
    func: &Func,
    types: &TypeTable,
    shapes: &mut [Option<FlatParam>],
    mut result_flag: ResultKindFlag,
    uses: &[ParamUse],
) -> Result<bool, BoundaryDecline> {
    let read_only_callee = cx
        .effects
        .usable(name)
        .is_some_and(|summary| summary.purity <= Purity::Read);
    let entry_targeted = func
        .blocks
        .iter()
        .any(|block| block.term.successors().contains(&RBlockId(0)));
    for (shape, use_) in shapes.iter_mut().zip(uses) {
        let mutated = matches!(
            use_,
            ParamUse::FieldOnly { access, .. } if access.is_mutated()
        );
        let unflattened_shared_scalar = shape
            .as_ref()
            .is_some_and(|shape| shape.is_scalar_ref() && !shape.mutable())
            && (!read_only_callee || mutated);
        let unflattened_loop_entry_by_ref = entry_targeted
            && shape
                .as_ref()
                .is_some_and(|shape| shape.is_scalar_ref() || shape.is_mut_enum());
        if unflattened_shared_scalar || unflattened_loop_entry_by_ref {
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
                    match types.get(types.peeled(arg_ty)).map(|d| &d.kind) {
                        Some(TypeKind::RawPointer { .. }) => true,
                        Some(TypeKind::Reference { pointee, .. }) => {
                            types.peeled(*pointee) == pointee_ty
                        }
                        _ => false,
                    }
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
            let written = matches!(
                use_,
                ParamUse::FieldOnly { access, .. } if access.is_written()
            );
            if shape
                .as_ref()
                .is_some_and(|shape| shape.by_ref() && shape.mutable())
                && written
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

fn evaluate_initial_candidate<'a, F: Borrow<Func>>(
    cx: &CandidateBuildCx<'a, F>,
    name: &'a JsName,
    func: &'a Func,
    chunked: bool,
) -> InitialCandidate<'a> {
    let item = cx.table.get(name);
    let Some(types) = item
        .and_then(|item| item.jir.interns())
        .map(|interns| &interns.types)
    else {
        return InitialCandidate::Skip;
    };
    let semantic = item.and_then(|item| item.jir.semantic());
    let item_intercepted_standard = matches!(
        semantic,
        Some(BodySemantic::Standard(op)) if cx.op_policy.is_intercepted_call_site(op)
    );

    let eval_res = evaluate_result_candidate(
        cx,
        func,
        types,
        cx.allow_sentinel && !item_intercepted_standard,
    );
    let potential = cx.potential_params.get(&func.item);
    if potential.is_none() && eval_res.result.is_none() {
        return match eval_res.reason {
            Some(reason) => InitialCandidate::RejectReason(reason),
            None => InitialCandidate::Skip,
        };
    }

    let refusal = refuses(
        item.map(|item| &item.linkage),
        semantic,
        func,
        chunked,
        &cx.call_scan.ineligible,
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
            chunked,
            cx.excluded.contains(&func.item),
            cx.call_scan.pinned_by_tracked_caller.contains(&func.item),
        ) && cx
            .call_scan
            .callers
            .get(&func.item)
            .is_some_and(|callers| !callers.is_empty())
    });
    if let Some(reason) = refusal.filter(|_| !canonical) {
        return InitialCandidate::Decline(reason);
    }

    let shapes = potential
        .cloned()
        .unwrap_or_else(|| vec![None; func.params().len()]);
    InitialCandidate::Pending(Box::new(PendingCandidate {
        name,
        item,
        func,
        types,
        shapes,
        eval_res,
        canonical,
    }))
}

fn finalize_pending_candidate<F: Borrow<Func>>(
    cx: &CandidateBuildCx<'_, F>,
    entry: &PendingCandidate<'_>,
    optimized: bool,
) -> FinalizedPending {
    let kinds = param_kinds_for_shapes(&entry.shapes);
    let mut uses = param_use::summarize(entry.func, entry.types, &kinds);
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
    let result_flag = ResultKindFlag::of(entry.eval_res.result.as_ref());
    let clear_result = match filter_param_shapes(
        cx,
        entry.name,
        entry.func,
        entry.types,
        &mut shapes,
        result_flag,
        &uses,
    ) {
        Ok(clear_result) => clear_result,
        Err(decline) => return FinalizedPending::Decline(decline),
    };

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

    if !all_callers_agree_initial(
        cx.table,
        cx.call_scan.callers.get(&entry.func.item),
        &shapes,
        &uses,
        cx.opaque_types,
    ) {
        return FinalizedPending::Decline(BoundaryDecline::NonCallReference);
    }

    FinalizedPending::Ready {
        shapes,
        uses,
        clear_result,
        tagged_leaf_consumer,
    }
}

fn build_candidates<F: Borrow<Func> + Sync>(
    cx: &CandidateBuildCx<'_, F>,
    plan: &mut PlannedAbi,
) -> BTreeMap<ItemId, Candidate> {
    let chunked = crate::link::is_chunked(cx.opts, cx.table);
    let optimized = cx.opts.is_optimized();

    let validated: Vec<(&JsName, &Func)> = cx
        .funcs
        .iter()
        .filter_map(|(name, func)| {
            let func = func.as_ref().ok()?.borrow();
            plan.summary_validated(name).then_some((name, func))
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
                    .get(&validated[a].1.item)
                    .map_or(0, BTreeSet::len);
                let cb = cx
                    .call_scan
                    .callers
                    .get(&validated[b].1.item)
                    .map_or(0, BTreeSet::len);
                cb.cmp(&ca).then_with(|| a.cmp(&b))
            });
            let mapped = crate::par::map(&order, |&idx| {
                let (name, func) = validated[idx];
                (idx, evaluate_initial_candidate(cx, name, func, chunked))
            });
            let mut slots: Vec<Option<InitialCandidate<'_>>> =
                (0..validated.len()).map(|_| None).collect();
            for (idx, eval) in mapped {
                slots[idx] = Some(eval);
            }
            slots
                .into_iter()
                .map(|slot| slot.expect("invariant: every validated index evaluated"))
                .collect()
        } else {
            validated
                .iter()
                .map(|&(name, func)| evaluate_initial_candidate(cx, name, func, chunked))
                .collect()
        };

    let mut pending: Vec<PendingCandidate<'_>> = Vec::new();
    for ((name, _), eval) in validated.into_iter().zip(initial_evals) {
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
                        result_forwards: eval_res.forwards,
                        result_forward_sites: eval_res.forward_sites,
                        result_hot_forward: eval_res.hot_forward,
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
        let keep_isolated_result = optimized && candidate.result_forwards.is_empty();
        if candidate
            .result
            .as_ref()
            .is_some_and(|result| result.tagged().is_some())
            && !tagged.results.contains(item)
            && !keep_isolated_result
        {
            candidate.result = None;
            candidate.result_forwards.clear();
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

fn materialize_flat_candidates(
    candidates: BTreeMap<ItemId, Candidate>,
    flat: &BTreeMap<ItemId, Vec<bool>>,
    callers: &BTreeMap<ItemId, BTreeSet<JsName>>,
    result_used: &BTreeSet<ItemId>,
    pool: &mut NamePool,
    plan: &mut PlannedAbi,
) {
    for (item, mut candidate) in candidates {
        if !result_forwards_survive(&candidate.result_forwards, flat) {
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
        let target = if candidate.canonical {
            let clone = match pool.alloc_native_version(candidate.name.as_str()) {
                Ok(clone) => clone,
                Err(decline) => {
                    plan.decline(candidate.name, decline);
                    continue;
                }
            };
            plan.clones.insert(clone.clone(), candidate.name.clone());
            for caller in callers.get(&item).into_iter().flatten() {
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
        plan.touched
            .extend(callers.get(&item).into_iter().flatten().cloned());
        if let Some(item_callers) = callers.get(&item) {
            plan.callers.insert(item, item_callers.clone());
        }
        plan.select(&candidate.name, &sig);
        plan.names.insert(item, target);
        plan.flat.insert(item, sig);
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

/// One callee the plan is still considering.
pub(super) struct Candidate {
    pub(super) name: JsName,
    pub(super) returns_zst: bool,
    pub(super) shapes: Vec<Option<FlatParam>>,
    pub(super) result: Option<FlatResult>,
    /// Direct-call parameter lanes that must survive for the result to remain field-only.
    pub(super) result_forwards: BTreeSet<(ItemId, usize)>,
    /// Number of static producer-call sites whose result crosses one of those edges.
    pub(super) result_forward_sites: u32,
    /// Whether any such producer call is in a cyclic CFG region.
    pub(super) result_hot_forward: bool,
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
            && !candidate.result_forwards.is_empty()
            && (candidate.result_forward_sites >= 2 || candidate.result_hot_forward)
            && candidate
                .result_forwards
                .iter()
                .all(|target| reaches_leaf.contains(target))
        {
            chains.results.insert(*item);
            pending.extend(candidate.result_forwards.iter().copied());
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
    if chunked {
        return Some(BoundaryDecline::Chunks);
    }
    if linkage? != &Linkage::internal() {
        return Some(BoundaryDecline::Exported);
    }
    if func.sig.abi.spread.is_some() || func.sig.abi.caller_location {
        return Some(BoundaryDecline::SpreadAbi);
    }
    if matches!(
        semantic,
        Some(
            BodySemantic::DropGlue { .. }
                | BodySemantic::JsExport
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
        block
            .all_ops()
            .any(|op| matches!(op.kind, OpKind::Aggregate { .. } | OpKind::RawView { .. }))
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

/// Whether `types` agrees on initial candidate shapes (deferring `store_view_ty` checks for
/// `&mut Struct` params that still have `whole_forwards` until interprocedural `written_mask`
/// propagation narrows them).
fn caller_types_agree_initial(
    types: &TypeTable,
    shapes: &[Option<FlatParam>],
    uses: &[ParamUse],
    opaque_types: Option<&BTreeSet<TypeId>>,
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
        shape_agrees_with_opaque(types, shape, !defer_copy_back, opaque_types)
    })
}

/// Checks every caller's type table against `shapes`, deduplicating identical borrowed
/// `TypeTable` instances across callers from the same crate/CGU.
fn all_callers_agree_initial(
    table: &BTreeMap<JsName, LinkItem>,
    callers: Option<&BTreeSet<JsName>>,
    shapes: &[Option<FlatParam>],
    uses: &[ParamUse],
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> bool {
    let Some(callers) = callers else {
        return true;
    };
    let mut seen_tables: BTreeSet<TypeTableKey> = BTreeSet::new();
    callers.iter().all(|caller| {
        let Some(types) = type_table(table, caller) else {
            return false;
        };
        if !seen_tables.insert(TypeTableKey::of(types)) {
            return true;
        }
        caller_types_agree_initial(types, shapes, uses, opaque_types)
    })
}

/// Closes parameter forwarding, narrows per-field `&mut Struct` `written_mask`s across direct-call
/// `whole_forwards`, and re-checks caller `store_view_ty` agreement on the narrowed masks.
fn solve_params_and_written_masks(
    table: &BTreeMap<JsName, LinkItem>,
    callers: &BTreeMap<ItemId, BTreeSet<JsName>>,
    opaque_types: Option<&BTreeSet<TypeId>>,
    candidates: &mut BTreeMap<ItemId, Candidate>,
) -> BTreeMap<ItemId, Vec<bool>> {
    loop {
        let flat = close_over_forwards(candidates);
        propagate_mut_ref_written_masks(candidates, &flat);

        // Verify caller `store_view_ty` agreement on the narrowed `written_mask` of every
        // surviving `&mut Struct` parameter; drop any failing parameter and re-close if needed.
        let mut dropped = Vec::new();
        for (&item, candidate) in candidates.iter() {
            let Some(item_callers) = callers.get(&item) else {
                continue;
            };
            for (pos, (shape_opt, &kept)) in candidate.shapes.iter().zip(&flat[&item]).enumerate() {
                if !kept {
                    continue;
                }
                let Some(shape) = shape_opt else { continue };
                if !matches!(
                    shape.kind,
                    FlatParamKind::Aggregate {
                        access: ParamAccess::MutRef { written_mask },
                        ..
                    } if written_mask != 0
                ) {
                    continue;
                }
                let mut seen_tables: BTreeSet<TypeTableKey> = BTreeSet::new();
                let ok = item_callers.iter().all(|caller| {
                    let Some(types) = type_table(table, caller) else {
                        return false;
                    };
                    if !seen_tables.insert(TypeTableKey::of(types)) {
                        return true;
                    }
                    shape_agrees_with_opaque(types, shape, true, opaque_types)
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
    flat: &BTreeMap<ItemId, Vec<bool>>,
) {
    let mut masks: BTreeMap<(ItemId, usize), u16> = BTreeMap::new();
    for (&item, candidate) in candidates.iter() {
        for (pos, (shape_opt, use_)) in candidate.shapes.iter().zip(&candidate.uses).enumerate() {
            if !flat
                .get(&item)
                .and_then(|v| v.get(pos))
                .copied()
                .unwrap_or(false)
            {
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
                    ..
                } if access.is_written() => match written_fields {
                    WrittenFields::Mask(mask) => *mask,
                    WrittenFields::All => ParamAccess::all_written_mask(passed),
                },
                ParamUse::FieldOnly { .. } | ParamUse::Escapes => 0,
            };
            masks.insert((item, pos), seed & ParamAccess::all_written_mask(passed));
        }
    }

    loop {
        let mut changed = false;
        for (&item, candidate) in candidates.iter() {
            for (pos, (shape_opt, use_)) in candidate.shapes.iter().zip(&candidate.uses).enumerate()
            {
                let Some(&cur_mask) = masks.get(&(item, pos)) else {
                    continue;
                };
                let ParamUse::FieldOnly { whole_forwards, .. } = use_ else {
                    continue;
                };
                if whole_forwards.is_empty() {
                    continue;
                }
                let Some(shape) = shape_opt else { continue };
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
        }
        if !changed {
            break;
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

/// Whether `caller` can rebuild this result and every use of a result from `callee` is field-only.
fn caller_accepts_result<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    caller: &JsName,
    callee: ItemId,
    result: &FlatResult,
    potential_params: &BTreeMap<ItemId, Vec<Option<FlatParam>>>,
    opaque_types: Option<&BTreeSet<TypeId>>,
) -> CallerResultStatus {
    let Some(types) = type_table(table, caller) else {
        return CallerResultStatus::Incompatible;
    };
    let Some(Ok(func)) = funcs.get(caller) else {
        return CallerResultStatus::Incompatible;
    };
    let func: &Func = func.borrow();
    match &result.kind {
        FlatResultKind::I64Pair => {
            if !crate::lower::js::i64_pair::is_i64(types, result.ty) {
                return CallerResultStatus::Incompatible;
            }
            let mut saw_call = false;
            for block in &func.blocks {
                for op in block.all_ops() {
                    let OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        semantic,
                        ..
                    } = &op.kind
                    else {
                        continue;
                    };
                    if semantic.is_host() || *item != callee {
                        continue;
                    }
                    saw_call = true;
                    if let Some(value) = op.result {
                        let Some(definition) = func.values.get(value) else {
                            return CallerResultStatus::Incompatible;
                        };
                        if definition.ty != result.ty || definition.carrier != Carrier::Baseline {
                            return CallerResultStatus::Incompatible;
                        }
                    }
                }
            }
            return if saw_call {
                CallerResultStatus::Unboxed(ResultUse {
                    read: true,
                    ..ResultUse::default()
                })
            } else {
                CallerResultStatus::Incompatible
            };
        }
        FlatResultKind::Sentinel(sentinel) => {
            if sentinel_result_shape(types, result.ty).as_ref() != Some(sentinel) {
                return CallerResultStatus::Incompatible;
            }
            let caller_returns_same_sentinel = func.sig.result == result.ty
                && sentinel_result_shape(types, func.sig.result).as_ref() == Some(sentinel)
                && !table
                    .get(caller)
                    .is_some_and(|item| item.linkage.is_exported());
            let mut use_ = ResultUse::default();
            for block in &func.blocks {
                for op in block.all_ops() {
                    let OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        semantic,
                        ..
                    } = &op.kind
                    else {
                        continue;
                    };
                    if semantic.is_host() || *item != callee {
                        continue;
                    }
                    let Some(value) = op.result else {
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
                        types,
                        value,
                        sentinel,
                        caller_returns_same_sentinel,
                    ) {
                        use_.read = true;
                    }
                }
            }
            return CallerResultStatus::Unboxed(use_);
        }
        FlatResultKind::NicheProduct(niche) => {
            if niche_product_result_shape_with_opaque(types, result.ty, opaque_types).as_ref()
                != Some(niche)
            {
                return CallerResultStatus::Incompatible;
            }
            let caller_returns_same_niche = func.sig.result == result.ty
                && niche_product_result_shape_with_opaque(types, func.sig.result, opaque_types)
                    .as_ref()
                    == Some(niche)
                && !table
                    .get(caller)
                    .is_some_and(|item| item.linkage.is_exported());
            let mut use_ = ResultUse::default();
            for block in &func.blocks {
                for op in block.all_ops() {
                    let OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        semantic,
                        ..
                    } = &op.kind
                    else {
                        continue;
                    };
                    if semantic.is_host() || *item != callee {
                        continue;
                    }
                    let Some(value) = op.result else {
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
                        types,
                        value,
                        niche,
                        caller_returns_same_niche,
                    ) {
                        use_.read = true;
                    }
                }
            }
            return CallerResultStatus::Unboxed(use_);
        }
        FlatResultKind::Slice { .. } => {
            if slice_result_shape(types, result.ty).is_none() {
                return CallerResultStatus::Incompatible;
            }
        }
        FlatResultKind::Tagged(tagged) => {
            if tagged_shape_with_opaque(types, result.ty, opaque_types).as_ref() != Some(tagged) {
                return CallerResultStatus::Incompatible;
            }
        }
        FlatResultKind::Recursive(recursive) => {
            if recursive_shape_with_opaque(types, result.ty, opaque_types).as_ref()
                != Some(recursive)
            {
                return CallerResultStatus::Incompatible;
            }
        }
        FlatResultKind::Aggregate { field_tys, .. } => {
            let agrees = !opaque_types.is_some_and(|set| {
                set.contains(&result.ty) || set.contains(&types.peeled(result.ty))
            }) && candidates::scalar_shape(types, result.ty)
                .is_some_and(|shape| shape.fields == *field_tys)
                && candidates::field_reads_resolve(types, result.ty, 0, field_tys.len());
            if !agrees {
                return CallerResultStatus::Incompatible;
            }
        }
    }

    let mut loop_depths = None;
    let mut use_ = ResultUse::default();
    let mut escaped = false;
    for (block_id, block) in func.blocks.iter_enumerated() {
        for op in block.all_ops() {
            let OpKind::Call {
                callee: RCallee::Direct { item, .. },
                semantic,
                ..
            } = &op.kind
            else {
                continue;
            };
            if semantic.is_host() || *item != callee {
                continue;
            }
            let Some(value) = op.result else { continue };
            let Some(definition) = func.values.get(value) else {
                return CallerResultStatus::Incompatible;
            };
            if definition.ty != result.ty || definition.carrier != Carrier::Baseline {
                return CallerResultStatus::Incompatible;
            }
            let observed = if result.is_slice() {
                slice_only_value(func, types, value, result, potential_params)
            } else {
                field_only_value(func, value, result, potential_params)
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

    #[inline]
    fn any(&self, mut pred: impl FnMut(ValueId) -> bool) -> bool {
        match self {
            Self::Inline { items, len } => items[..*len as usize].iter().copied().any(pred),
            Self::Spilled(set) => set.iter().copied().any(&mut pred),
        }
    }
}

#[inline]
fn op_uses_any(op: &crate::jir::repr::Op, aliases: &AliasSet) -> bool {
    let mut found = false;
    op.kind.for_each_use(|used| {
        if !found && aliases.contains(&used) {
            found = true;
        }
    });
    found
}

#[inline]
fn term_uses_any(term: &RTerm, aliases: &AliasSet) -> bool {
    let mut found = false;
    term.for_each_use(|used| {
        if !found && aliases.contains(&used) {
            found = true;
        }
    });
    found
}

/// Field-sensitive uses of one prospective result-lane value.
#[derive(Default)]
pub(super) struct ResultUse {
    pub(super) read: bool,
    pub(super) forwards: BTreeSet<(ItemId, usize)>,
    pub(super) forward_sites: u32,
    pub(super) hot_forward: bool,
}

/// Whether `value` (returned by a `SentinelResult` direct call) is consumed without escaping.
fn sentinel_result_site_unboxed(
    func: &Func,
    types: &TypeTable,
    value: crate::jir::repr::ValueId,
    sentinel: &SentinelResultShape,
    caller_returns_same_sentinel: bool,
) -> bool {
    let payload_needs_clone = sentinel
        .ok_field
        .is_some_and(|(_, ty)| types.needs_clone(ty))
        || sentinel
            .err_field
            .is_some_and(|(_, ty)| types.needs_clone(ty));
    let mut aliases = AliasSet::singleton(value);
    loop {
        let before = aliases.len();
        for block in &func.blocks {
            for op in block.all_ops() {
                let source = match &op.kind {
                    OpKind::Move(src) => *src,
                    OpKind::Copy(src) if !payload_needs_clone => *src,
                    _ => continue,
                };
                if aliases.contains(&source) {
                    if let Some(res) = op.result {
                        aliases.insert(res);
                    }
                }
            }
            for (target, args) in block.term.edges() {
                if target == RBlockId(0) {
                    continue;
                }
                let Some(target_block) = func.blocks.get(target) else {
                    continue;
                };
                for (pos, arg) in args.iter().enumerate() {
                    if aliases.contains(arg) {
                        if let Some(&param) = target_block.params.get(pos) {
                            aliases.insert(param);
                        }
                    }
                }
            }
        }
        if aliases.len() == before {
            break;
        }
    }
    if aliases.any(|alias| {
        func.values
            .get(alias)
            .is_none_or(|d| d.ty != sentinel.ty || d.carrier != Carrier::Baseline)
    }) {
        return false;
    }
    let mut saw_use = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            if !op_uses_any(op, &aliases) {
                continue;
            }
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
                        && (sentinel.ok_field.is_some_and(|(f, _)| f == *field) || res_zst))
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
                    root: crate::jir::repr::Root::Value(r),
                    path,
                    glue: crate::jir::semantic::DropGlue::None,
                } if aliases.contains(r) && path.is_empty() => {}
                _ => return false,
            }
        }
        match &block.term {
            RTerm::Return(Some(v)) if aliases.contains(v) => {
                if !caller_returns_same_sentinel {
                    return false;
                }
                saw_use = true;
            }
            RTerm::Goto(_) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
                if let RTerm::Switch { scrut, .. } = &block.term {
                    if aliases.contains(scrut) {
                        return false;
                    }
                }
                for (target, args) in block.term.edges() {
                    let Some(target_block) = func.blocks.get(target) else {
                        if args.iter().any(|a| aliases.contains(a)) {
                            return false;
                        }
                        continue;
                    };
                    for (pos, arg) in args.iter().enumerate() {
                        if aliases.contains(arg)
                            && (target == RBlockId(0)
                                || target_block
                                    .params
                                    .get(pos)
                                    .is_none_or(|p| !aliases.contains(p)))
                        {
                            return false;
                        }
                    }
                }
            }
            RTerm::Throw(Some(v)) if aliases.contains(v) => return false,
            _ => {}
        }
    }
    saw_use || aliases.len() == 1
}

/// Whether `value` and aliases made only by `Move`/`Copy` are consumed exclusively by field reads
/// or by-value forwards into compatible prospective flat parameters.
pub(super) fn field_only_value(
    func: &Func,
    value: crate::jir::repr::ValueId,
    result: &FlatResult,
    potential_params: &BTreeMap<ItemId, Vec<Option<FlatParam>>>,
) -> Option<ResultUse> {
    let mut aliases = AliasSet::singleton(value);
    loop {
        let before = aliases.len();
        for block in &func.blocks {
            for op in block.all_ops() {
                let source = match &op.kind {
                    OpKind::Move(source) | OpKind::Copy(source) => *source,
                    _ => continue,
                };
                if aliases.contains(&source) {
                    aliases.insert(op.result?);
                }
            }
        }
        if aliases.len() == before {
            break;
        }
    }
    if aliases.any(|alias| {
        func.values
            .get(alias)
            .is_none_or(|definition| definition.carrier != Carrier::Baseline)
    }) {
        return None;
    }

    let mut use_ = ResultUse::default();
    for block in &func.blocks {
        for op in block.all_ops() {
            if !op_uses_any(op, &aliases) {
                continue;
            }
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
        if term_uses_any(&block.term, &aliases) {
            return None;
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
        | FlatResultKind::Slice { .. } => false,
    }
}

/// Whether `value` (returned by a `NicheProduct` direct call) is consumed without escaping.
fn niche_product_result_site_unboxed(
    func: &Func,
    types: &TypeTable,
    value: ValueId,
    niche: &NicheProductResultShape,
    caller_returns_same_niche: bool,
) -> bool {
    let payload_needs_clone = niche_payload_needs_clone(types, &niche.payload);
    let mut aliases = AliasSet::singleton(value);
    loop {
        let before = aliases.len();
        for block in &func.blocks {
            for op in block.all_ops() {
                let source = match &op.kind {
                    OpKind::Move(src) => *src,
                    OpKind::Copy(src) if !payload_needs_clone => *src,
                    _ => continue,
                };
                if aliases.contains(&source) {
                    if let Some(res) = op.result {
                        aliases.insert(res);
                    }
                }
            }
            for (target, args) in block.term.edges() {
                if target == RBlockId(0) {
                    continue;
                }
                let Some(target_block) = func.blocks.get(target) else {
                    continue;
                };
                for (pos, arg) in args.iter().enumerate() {
                    if aliases.contains(arg) {
                        if let Some(&param) = target_block.params.get(pos) {
                            aliases.insert(param);
                        }
                    }
                }
            }
        }
        if aliases.len() == before {
            break;
        }
    }
    if aliases.any(|alias| {
        func.values
            .get(alias)
            .is_none_or(|d| d.ty != niche.ty || d.carrier != Carrier::Baseline)
    }) {
        return false;
    }
    let mut saw_use = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            if !op_uses_any(op, &aliases) {
                continue;
            }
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
        match &block.term {
            RTerm::Return(Some(v)) if aliases.contains(v) => {
                if !caller_returns_same_niche {
                    return false;
                }
                saw_use = true;
            }
            RTerm::Goto(_) | RTerm::Switch { .. } | RTerm::Invoke { .. } => {
                if let RTerm::Switch { scrut, .. } = &block.term {
                    if aliases.contains(scrut) {
                        return false;
                    }
                }
                for (target, args) in block.term.edges() {
                    let Some(target_block) = func.blocks.get(target) else {
                        if args.iter().any(|a| aliases.contains(a)) {
                            return false;
                        }
                        continue;
                    };
                    for (pos, arg) in args.iter().enumerate() {
                        if aliases.contains(arg)
                            && (target == RBlockId(0)
                                || target_block
                                    .params
                                    .get(pos)
                                    .is_none_or(|p| !aliases.contains(p)))
                        {
                            return false;
                        }
                    }
                }
            }
            RTerm::Throw(Some(v)) if aliases.contains(v) => return false,
            _ => {}
        }
    }
    saw_use || aliases.len() == 1
}

/// Whether `value` (returned by a `FlatResultKind::Slice` direct call) is consumed exclusively
/// through slice metadata/indexing/subslicing/raw element casts or forwarded into flat slice params.
fn slice_only_value(
    func: &Func,
    types: &TypeTable,
    value: ValueId,
    result: &FlatResult,
    potential_params: &BTreeMap<ItemId, Vec<Option<FlatParam>>>,
) -> Option<ResultUse> {
    let mut aliases = AliasSet::singleton(value);
    loop {
        let before = aliases.len();
        for block in &func.blocks {
            for op in block.all_ops() {
                let propagates = match &op.kind {
                    OpKind::Move(src) | OpKind::Copy(src) if aliases.contains(src) => true,
                    OpKind::SliceView { ptr, .. } if aliases.contains(ptr) => true,
                    OpKind::BorrowView {
                        root: Root::Value(root),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(root),
                        path,
                        ..
                    } if aliases.contains(root)
                        && param_use::slice_path(path)
                        && (path.len() == 1
                            || path.iter().any(|p| matches!(p, Proj::Subslice { .. }))) =>
                    {
                        true
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                        v,
                        to,
                        ..
                    } if aliases.contains(v) && param_use::is_slice_ptr_ty(types, *to) => true,
                    _ => false,
                };
                if propagates {
                    aliases.insert(op.result?);
                }
            }
        }
        if aliases.len() == before {
            break;
        }
    }
    if aliases.any(|alias| {
        func.values
            .get(alias)
            .is_none_or(|d| d.carrier != Carrier::Baseline)
    }) {
        return None;
    }

    let mut use_ = ResultUse::default();
    for block in &func.blocks {
        for op in block.all_ops() {
            if !op_uses_any(op, &aliases) {
                continue;
            }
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
        if term_uses_any(&block.term, &aliases) {
            return None;
        }
    }
    Some(use_)
}

/// Whether every whole-result forward still targets a parameter selected by the parameter SCC
/// fixed point.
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
pub(super) fn close_over_forwards(
    candidates: &BTreeMap<ItemId, Candidate>,
) -> BTreeMap<ItemId, Vec<bool>> {
    let mut flat: BTreeMap<ItemId, Vec<bool>> = candidates
        .iter()
        .map(|(item, candidate)| {
            (
                *item,
                candidate.shapes.iter().map(Option::is_some).collect(),
            )
        })
        .collect();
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
                let keeps = matches!(
                    use_,
                    ParamUse::FieldOnly { forwards, .. }
                        if forwards.iter().all(|(callee, argument)| {
                            flat.get(callee)
                                .and_then(|params| params.get(*argument))
                                .copied()
                                .unwrap_or(false)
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

    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::{ItemKind, ItemMap, LinkJir};
    use rcgjs_object::jir::hash::Hash128;
    use rcgjs_object::jir::interns::{Interns, StrId};
    use rcgjs_object::jir::origin::OriginTable;
    use rcgjs_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, DefinitionId, FnBody, Local, LocalRole,
        Signature, Terminator,
    };
    use rcgjs_object::jir::summary::{ItemClass, ItemSummary, PhysicalSummary};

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
            assert!(ev.summary_available);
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
