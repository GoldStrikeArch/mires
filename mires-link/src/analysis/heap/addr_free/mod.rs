//! Whole-program inter-procedural address-free reference/pointer parameter analysis.
//!
//! Proves which function parameters (and `StandardOperation` call arguments) never observe their
//! pointer address, identity, ordering, alignment, pointer-arithmetic offset, or enclosing
//! `_boxes` parent-slot metadata—allowing `lower/js/place.rs` to elide `__rt._track_field` /
//! `__rt._track_elem` and field-address metadata on hot borrows while preserving exact linear
//! sub-object/element addresses everywhere addresses are actually observed.

mod collector;
mod solver;
mod std_op;
#[cfg(test)]
mod tests;
mod types;

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jir::semantic::DefinitionId;
use mires_object::jir::types::TypeId;

use crate::item::JsName;

use super::boxes::FieldRefCallDep;
pub(crate) use super::boxes::{path_uses_value, target_is_dynamic};

pub(crate) use collector::{
    collect_fmt_placeholder_formatters_for_val, local_view_is_addr_free, LocalAddrFreeOracle,
};
#[cfg(test)]
pub(super) use solver::compute_addr_free_ref_params;
pub(super) use solver::{
    compute_addr_free_ref_params_with_vtables, extract_func_addr_free_ref_param_summaries,
    extract_func_offset0_only_param_summaries, extract_vtable_addr_free_param_summaries,
    solve_addr_free_ref_params_from_summaries_with_vtables,
    solve_offset0_only_params_from_summaries,
};
#[cfg(test)]
pub(super) use std_op::{
    host_intrinsic_addr_free_arg_mode, host_intrinsic_addr_free_arg_mode_for_ty,
};
pub(crate) use std_op::{
    is_ever_intercepted_std_op, std_op_addr_free_arg_mode, std_op_deep_param0_addr_mode,
};
#[cfg(test)]
pub(super) use types::ty_may_contain_tracked_ref;
pub(crate) use types::{
    aggregate_track_state, is_addr_free_intrinsic, is_addr_free_same_raw_ptr_cast,
    is_array_to_slice_coercion, is_raw_ptr_or_non_null, is_ref_or_raw_ptr,
    is_select_unpredictable_branch, is_shared_dyn_ref_ty, peel_single_field_struct,
    projected_place_ty, same_repr_pointee, shared_dyn_unsize_target,
    single_field_ref_to_raw_wrapper, ty_may_contain_ptr, AddrTrackState,
};

/// Single-argument address-observation classification for direct calls and [`StandardOperation`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StdOpArgAddrMode {
    /// Argument is never address-observed, never escapes, and never flows into the return value.
    NoAddrNoRet,
    /// Argument is never address-observed or escaped, though it (or an inline projection /
    /// by-value aggregate carrying it) may flow into the return value.
    NoAddrMayRet,
    /// Fail closed: argument may observe address/identity, perform pointer arithmetic, or escape.
    MayObserveOrEscape,
}

/// Virtual parameter bit (`63`) in [`AddrFreeRefParams`] recording that pre-ABI `param 0` (a
/// reference/pointer whose pointee may contain pointers, e.g. `&mut Guard` in `drop_in_place` or
/// `&Guard` in `Deref::deref`) is **deeply** address-free: neither `param 0` nor any
/// reference/pointer loaded through `*param 0` can ever observe its address or escape.
///
/// Ordinary function parameters occupy bits `0..DEEP_PARAM0_SLOT` (`0..63`), so slot `63` flows
/// through ThinLTO `partition_facts` bitmasks with zero wire-format changes.
pub(crate) const DEEP_PARAM0_SLOT: usize = 63;

/// Vtable bitmask flag proving every method in a concrete vtable is `NoAddrNoRet` on `param 0`.
pub(crate) const UNSIZE_VTABLE_DIRECT_BIT: u8 = 1 << 0;

/// Vtable bitmask flag proving every method in a concrete vtable is `NoAddrNoRet` on
/// `DEEP_PARAM0_SLOT` (`63`).
pub(crate) const UNSIZE_VTABLE_DEEP_BIT: u8 = 1 << 1;

/// Concrete `&T -> &dyn Trait` unsize-vtable obligation collected during per-function summary
/// extraction and resolved across partitions during the whole-program fixpoint.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct AddrFreeUnsizeDep {
    pub(super) concrete: TypeId,
    pub(super) peeled: TypeId,
    pub(super) principal: DefinitionId,
    pub(super) is_deep: bool,
}

/// Partition-serializable per-parameter address-free summary (direct call dependencies plus
/// concrete unsize-vtable obligations).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct AddrFreeParamSummary {
    pub(super) param_idx: u8,
    pub(super) deps_may_ret: Vec<FieldRefCallDep>,
    pub(super) deps_no_ret: Option<Vec<FieldRefCallDep>>,
    pub(super) unsize_deps_may_ret: Vec<AddrFreeUnsizeDep>,
    pub(super) unsize_deps_no_ret: Option<Vec<AddrFreeUnsizeDep>>,
}

/// Canonical lookup key `(concrete_type, trait_principal)` for concrete unsize vtable summaries.
pub(super) type UnsizeVtableKey = (TypeId, Option<DefinitionId>);

/// Direct-call dependency for [`Offset0ParamSummary`]: caller's offset-0-only pointer parameter
/// is passed to `callee` at `arg_idx`.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct Offset0CallDep {
    pub(super) callee: JsName,
    pub(super) arg_idx: u8,
}

/// Partition-serializable per-parameter summary proving a pointer parameter only undergoes
/// offset-0 single-element derefs / loads / stores / `atomic_*` intrinsics (zero pointer
/// arithmetic, zero slice formation, zero address observation, zero escape).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Offset0ParamSummary {
    pub(super) param_idx: u8,
    pub(super) writes: bool,
    pub(super) deps: Vec<Offset0CallDep>,
}

/// Solved whole-program address-free function parameters, concrete unsize vtables,
/// offset-0-only pointer parameters, and discovered stdlib crate IDs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct SolvedAddrFreeRefParams {
    pub(super) params: AddrFreeRefParams,
    pub(super) unsize_vtables: BTreeMap<UnsizeVtableKey, u8>,
    pub(super) offset0_only_read: BTreeMap<JsName, u64>,
    pub(super) offset0_only_rw: BTreeMap<JsName, u64>,
    pub(super) std_crate_ids: BTreeSet<u64>,
}

/// Whole-program inter-procedural summary of reference/pointer parameters (`0..63`, plus virtual
/// deep-pointee `param 0` slot `63`) proven never to observe their pointer address, identity,
/// ordering, arithmetic offset, or parent `_boxes` metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AddrFreeRefParams {
    /// Bitmask of parameters proven address-free AND never flowing into the return value.
    pub no_addr_no_ret: BTreeMap<JsName, u64>,
    /// Bitmask of parameters proven address-free internally, though they may flow into the return.
    pub no_addr_may_ret: BTreeMap<JsName, u64>,
}

impl AddrFreeRefParams {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.no_addr_no_ret.is_empty() && self.no_addr_may_ret.is_empty()
    }

    /// Queries the address-observation mode for `callee` at pre-ABI parameter index `arg_idx`.
    #[inline]
    pub(crate) fn lookup(&self, callee: &str, arg_idx: usize) -> StdOpArgAddrMode {
        if arg_idx >= 64 {
            return StdOpArgAddrMode::MayObserveOrEscape;
        }
        let bit = 1u64 << arg_idx;
        if (self.no_addr_no_ret.get(callee).copied().unwrap_or(0) & bit) != 0 {
            StdOpArgAddrMode::NoAddrNoRet
        } else if (self.no_addr_may_ret.get(callee).copied().unwrap_or(0) & bit) != 0 {
            StdOpArgAddrMode::NoAddrMayRet
        } else {
            StdOpArgAddrMode::MayObserveOrEscape
        }
    }
}
