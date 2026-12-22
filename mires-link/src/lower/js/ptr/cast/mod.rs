//! Core pointer cast matrix: ZST erasure, slice/array/scalar pointer casts, byte-pointer
//! unscaling, and identity-free `raw_array_to_ref` lowering.

mod emit;
mod erased_stage1;
mod erased_stage2;
mod erased_stage3_4;
mod repr;
mod same_width;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use mires_jsast::jsast::Expr;
use mires_object::jir::semantic::ItemId;
use mires_object::jir::types::TypeId;

#[cfg(test)]
pub(crate) use erased_stage1::compute_erased_cast_targets;
pub(super) use erased_stage1::{scan_stage1_chunk, trace_transmuted_fn_input_with};
pub(super) use erased_stage2::verify_stage2_chunk_specs;
pub(crate) use erased_stage3_4::compute_erased_cast_facts;
pub(super) use erased_stage3_4::{run_erased_cast_stage3_with, solve_erased_cast_stage4};
pub(super) use repr::{
    direct_reprs_differ_at, live_writeback_proxy_with_action, pointee_reprs_differ, type_fp,
    wrap_read_arrow_live_writeback,
};

/// The depth at which a cast stops peeling and reports (`ptr.rs::CAST_DEPTH`).
pub(super) const CAST_DEPTH: u32 = 16;

/// Whole-program ZST-erasure facts computed across all reachable JIR functions.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ErasedCastFacts {
    /// Peeled non-ZST target pointee types cast out of ZST pointers (`*const/mut Z -> *const/mut T`).
    pub erased_cast_targets: BTreeSet<TypeId>,
    /// Peeled ZST pointee types `Z` proven never to perform pointer arithmetic, slice
    /// construction, address exposure, comparison, or unsafe un-erasure across the program.
    pub non_arith_zst_erasers: BTreeSet<TypeId>,
    /// ADT field slots `(peeled_adt_ty, variant, ptr_field_idx)` of ZST-pointer type proven across
    /// all live JIR functions to carry single-element erased pointers paired exclusively with
    /// verified transmuted `FnDef`s.
    pub safe_erased_adt_fields: BTreeSet<AdtFieldKey>,
    /// Per-callee safe `(adt_field_key, callee_item)` pairs where `adt_field_key` passed Stage 2
    /// whole-program pairing verification and `callee_item` independently passed Stage 3 + Stage 4
    /// single-element verification.
    pub(crate) safe_erased_adt_callees: BTreeSet<(AdtFieldKey, ItemId)>,
    /// Stage-2-verified paired `fn_fidx` for every `AdtFieldKey` appearing in
    /// `safe_erased_adt_callees`, ensuring construction sites inspect ONLY the proven paired
    /// function-pointer field.
    pub(crate) adt_key_fn_fidx: BTreeMap<AdtFieldKey, u32>,
}

impl ErasedCastFacts {
    #[inline]
    pub(crate) fn has_safe_erased_adts(&self) -> bool {
        !self.safe_erased_adt_fields.is_empty() || !self.safe_erased_adt_callees.is_empty()
    }

    #[inline]
    pub(crate) fn is_safe_adt_field_for_callee(
        &self,
        key: AdtFieldKey,
        callee: Option<ItemId>,
    ) -> bool {
        self.safe_erased_adt_fields.contains(&key)
            || callee.is_some_and(|id| self.safe_erased_adt_callees.contains(&(key, id)))
    }
}

/// Identifies a single ZST-pointer field slot `(peeled_adt_ty, variant, ptr_field_idx)`.
pub(crate) type AdtFieldKey = (TypeId, u32, u32);

/// A local `OpKind::Aggregate` sink for a ZST-erased pointer: `(key, paired_concrete_callee)`.
pub(super) type AdtFieldSink = (AdtFieldKey, Option<ItemId>);

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct CandidateSpec {
    pub(super) adt_ty: TypeId,
    pub(super) variant: u32,
    pub(super) ptr_fidx: u32,
    pub(super) fn_fidx: u32,
    pub(super) zst_pointee: TypeId,
    pub(super) param_idx: usize,
}

impl CandidateSpec {
    pub(super) fn key(self) -> AdtFieldKey {
        (self.adt_ty, self.variant, self.ptr_fidx)
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct RecordedCallee {
    pub(super) item: Option<ItemId>,
    pub(super) param_idx: usize,
    pub(super) ref_pointee: TypeId,
    pub(super) ref_pointee_is_zst: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CandidateDiscovery {
    Unique(CandidateSpec),
    Conflict,
}

impl CandidateDiscovery {
    pub(super) fn merge(&mut self, other: Self) {
        match (*self, other) {
            (Self::Unique(a), Self::Unique(b)) if a == b => {}
            _ => *self = Self::Conflict,
        }
    }
}

#[derive(Default)]
pub(super) struct Stage1Chunk {
    pub(super) erased_cast_targets: BTreeSet<TypeId>,
    pub(super) ref_to_arith_raw_types: BTreeSet<TypeId>,
    pub(super) ref_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) zst_to_ref_deps: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) erased_ref_deps: Vec<(TypeId, TypeId, BTreeSet<AdtFieldSink>)>,
    pub(super) candidate_zsts: BTreeSet<TypeId>,
    pub(super) disqualified_zsts: BTreeSet<TypeId>,
    pub(super) zst_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) ref_to_zst_deps: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) adt_candidates: BTreeMap<AdtFieldKey, CandidateDiscovery>,
}

pub(super) struct ActiveCandidates {
    pub(super) by_adt: BTreeMap<TypeId, Vec<CandidateSpec>>,
}

#[derive(Default)]
pub(super) struct Stage2SpecChunk {
    pub(super) disqualified_specs: BTreeSet<CandidateSpec>,
    pub(super) recorded_callees: BTreeMap<CandidateSpec, BTreeSet<RecordedCallee>>,
    pub(super) disqualified_opaque_adts: BTreeSet<TypeId>,
}

#[derive(Default)]
pub(super) struct Stage3Outputs {
    pub(super) ref_to_field_deps: BTreeMap<TypeId, BTreeSet<AdtFieldKey>>,
    pub(super) zst_to_field_deps: BTreeMap<TypeId, BTreeSet<AdtFieldKey>>,
    pub(super) erased_field_deps: Vec<(AdtFieldKey, TypeId, BTreeSet<AdtFieldSink>)>,
    pub(super) active_callees: BTreeSet<(AdtFieldKey, ItemId)>,
    pub(super) disqualified_callees: BTreeSet<(AdtFieldKey, ItemId)>,
    pub(super) ref_to_callee_deps: BTreeMap<TypeId, BTreeSet<(AdtFieldKey, ItemId)>>,
    pub(super) zst_to_callee_deps: BTreeMap<TypeId, BTreeSet<(AdtFieldKey, ItemId)>>,
    pub(super) erased_callee_deps: Vec<((AdtFieldKey, ItemId), TypeId, BTreeSet<AdtFieldSink>)>,
}

pub(super) struct Stage4Inputs {
    pub(super) erased_cast_targets: BTreeSet<TypeId>,
    pub(super) ref_to_arith_raw_types: BTreeSet<TypeId>,
    pub(super) ref_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) zst_to_ref_deps: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) erased_ref_deps: Vec<(TypeId, TypeId, BTreeSet<AdtFieldSink>)>,
    pub(super) candidate_zsts: BTreeSet<TypeId>,
    pub(super) disqualified_zsts: BTreeSet<TypeId>,
    pub(super) zst_rev_edges: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) ref_to_zst_deps: BTreeMap<TypeId, BTreeSet<TypeId>>,
    pub(super) active_keys: BTreeSet<AdtFieldKey>,
    pub(super) active_fn_fields: BTreeMap<AdtFieldKey, u32>,
    pub(super) disqualified_fields: BTreeSet<AdtFieldKey>,
    pub(super) ref_to_field_deps: BTreeMap<TypeId, BTreeSet<AdtFieldKey>>,
    pub(super) zst_to_field_deps: BTreeMap<TypeId, BTreeSet<AdtFieldKey>>,
    pub(super) erased_field_deps: Vec<(AdtFieldKey, TypeId, BTreeSet<AdtFieldSink>)>,
    pub(super) active_callees: BTreeSet<(AdtFieldKey, ItemId)>,
    pub(super) disqualified_callees: BTreeSet<(AdtFieldKey, ItemId)>,
    pub(super) ref_to_callee_deps: BTreeMap<TypeId, BTreeSet<(AdtFieldKey, ItemId)>>,
    pub(super) zst_to_callee_deps: BTreeMap<TypeId, BTreeSet<(AdtFieldKey, ItemId)>>,
    pub(super) erased_callee_deps: Vec<((AdtFieldKey, ItemId), TypeId, BTreeSet<AdtFieldSink>)>,
}

/// Arguments to [`JsCx::cast_pointer_sized`].
struct PointerCast {
    from_pointee: TypeId,
    to_pointee: TypeId,
    from: TypeId,
    to: TypeId,
    value: Expr,
    depth: u32,
    materialization: CastMaterialization,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CastMaterialization {
    AllowDeferred,
    Materialized,
    /// Inside a callback arrow (e.g. `pod_view` read/write closure): forbids deferred elision and
    /// outer-function mutable temporaries so the arrow stays pure and re-entrant.
    Callback,
}

impl CastMaterialization {
    fn nested(self) -> Self {
        match self {
            Self::Callback => Self::Callback,
            Self::AllowDeferred | Self::Materialized => Self::Materialized,
        }
    }
}

pub(super) enum ThinPtrConv {
    /// Source and target representations are already identical.
    Identity,
    /// Runtime conversion expression.
    Convert(Expr),
    /// Conversion unsupported (any speculative zombie was rolled back).
    Unsupported,
}
