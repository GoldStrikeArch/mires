//! Whole-program heap & box-tracking analysis (Tier A typed native heap).
//!
//! Computes two conservative whole-program facts over items reachable from the link roots:
//! 1. **Tier A typed-heap legality and raw-alloc reachability** (`typed_heap_enabled`,
//!    `raw_alloc_reachable`, `non_rc_raw_alloc_reachable`):
//!    - `typed_heap_enabled` holds when `opts.is_optimized()` and the program uses the
//!      default allocator (`AllocatorProvider::Default`), provided no reachable non-hook code
//!      mixes Tier-A buffers with raw `__rust_dealloc`/`__rust_realloc` or Tier-A-incompatible
//!      byte-to-non-scalar pointer retyping (`unscale` / `unscale_uninit` / `unscale_1_ind` /
//!      `retype`). Purely scalar byte views (`!elide_scale_scalar`), wide `scale` copies
//!      (e.g. `swap_nonoverlapping`), and self-contained raw-alloc ADTs (e.g. `hashbrown`'s
//!      `RawTableInner`) do NOT disable Tier A or `native_vec`/`native_string`.
//!    - When `typed_heap_enabled` holds, calls to the 5 typed-heap `Global` hooks
//!      (`mires_typed_alloc`, `mires_typed_realloc`, `mires_typed_dealloc`, `mires_box_new`,
//!      `mires_typed_dealloc_raw`) are lowered directly at call sites without entering their
//!      fallback bodies. Reachability therefore excludes edges into those fallback bodies when
//!      determining whether any remaining live code calls raw `__rust_alloc`/`__rust_dealloc`
//!      (e.g. `Rc<[T]>` or direct user `alloc::alloc::alloc`).
//! 2. **Per-type `_boxes` tracking set** (`any_boxed`, `boxed_defs`, `boxed_non_adt_keys`,
//!    `all_non_adt_boxed`, `all_adts_boxed`):
//!    - Tracks which indirect aggregate types can ever have their bare JS object passed to
//!      `__rt.box`, unsized to `dyn Trait`, or inspected through `_boxes` (`unref`,
//!      `tail_ref`/`tail_slice`).
//!    - Every indirect type NOT in this set lowers writes through direct stores (zero
//!      `_blk_get`, zero `_boxes` WeakMap lookup/insert).

pub(crate) mod addr_free;
pub(crate) mod array_identity;
mod boxes;
pub(crate) mod chunk_shape;
mod containers;
mod isolation;
pub(crate) mod native_rc;
pub(crate) mod partition_facts;
mod unboxed_box;

#[cfg(test)]
#[expect(
    clippy::too_many_lines,
    reason = "unit tests build multi-item heap-plan fixtures inline"
)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ops::ControlFlow;
use std::sync::{Arc, OnceLock};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{
    Func, NativeRcAction, NativeRcPointeeShape, NativeVecAction, OpKind, Proj, RCallee, Root,
};
use mires_object::item::AllocatorProvider;
use mires_object::jir::hash::Hasher128;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, StandardOperation,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, FloatWidth, IntWidth, RepresentationCandidate,
    TypeId, TypeKind, TypeTable,
};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::{
    build_vtable_ref_map, collect_std_crate_ids, collect_unsize_vtables_with, reachable_blocks,
    ByteViewPlan,
};
use crate::analysis::ptr_world::{
    analyze_ptr_world, verify_ptr_world_plan, witness_check_enabled, PtrSkipContext, PtrWorldPlan,
    PtrWorldSolveConfig,
};
use crate::analysis::reach::{self, InterceptedOpPolicy, ReachPolicy};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::native_types::NativeBody;
use crate::plan::pod_flat::PodFlatPlan;
use crate::ptr_key::{InternsKey, TypeTableKey};

pub use boxes::direct_ref_copy_one_casts_with_plans;
pub use containers::{
    drop_targets_native_string, drop_targets_noop_native_vec,
    drop_targets_noop_native_vec_for_heap, drop_targets_noop_native_vec_with_rcfree,
    filter_ptr_world_escaped_fields, filter_smi_u32_fields_post_ssa,
    filter_split_i64_fields_post_ssa, global_vec_elem_ty, is_direct_global_vec_ty,
    is_global_vec_drop_glue, is_global_vec_ty, is_noop_global_vec_drop_glue,
    is_noop_global_vec_drop_glue_with_rcfree, is_string_drop_glue,
    is_trivial_copy_primitive_vec_elem, is_unsafe_cell_descriptor, is_vec_len_field,
    native_vec_drop_glue_elem, native_vec_ta_kind, peeled_typed_array_kind,
    ta_zero_is_numeric_zero, ty_effectively_needs_drop, ty_effectively_needs_drop_for_heap,
    view_final_struct_field, NoopVecDropPolicy,
};
pub(crate) use native_rc::NativeRcHookTarget;
pub use native_rc::{is_global_rc_or_arc_ty, is_global_weak_ty};
pub use unboxed_box::drop_targets_unboxed_box;
pub(crate) use unboxed_box::{
    eligible_unboxed_box_ty, is_drop_free_unboxed_box_ty, trace_box_new_to_global_box,
};

use array_identity::{compute_identity_free_array_params, compute_windowed_chunk_slice_params};
pub(crate) use array_identity::{
    compute_windowed_chunk_slice_params_post_abi, compute_windowed_chunk_slice_params_post_abi_with,
};
pub(crate) use boxes::BoxScanAcc;
use boxes::{
    compute_safe_field_ref_params, scan_func_for_boxes_with_tails, zst_key_of, BoxFinalizeCtx,
    BoxScanEnv,
};
use containers::{
    bare_eligible_vec_ty, collect_adt_contained_smi_vecs, collect_embedded_arr_vecs,
    collect_embedded_smi_vecs, collect_unowned_vec_consumers, collect_vec_internals_uses,
    func_uses_string_internals, rc_alloc_slice_item_tys, scan_func_dyn_drop_facts,
    scan_func_for_bare_arr_vecs_cached, scan_func_for_packed_arr_vecs_cached,
    scan_func_for_smi_arr_vecs_cached, scan_func_for_smi_stack_vecs, scan_static_dyn_drop_facts,
    scan_vtable_dyn_drop_fact, solve_noop_drop_dyn_principals, DynDropFuncFacts, DynDropSolveEnv,
    DynDropVtableFact, EmbeddedArrVecCache, EmbeddedSmiVecCache,
};
pub(crate) use containers::{
    is_raw_vec_drop_glue, ty_drop_is_std_container_only, vec_item_ty, vec_method_intercept,
    VecMethodIntercept,
};
pub(crate) use isolation::leaf_unsized_tail_ty;
use isolation::{
    func_has_unsized_dyn_byte_access, scan_func_for_conversion_hooks_and_addr_taken,
    verify_tier_a_isolation, ConversionHookFlags, TierAIsolation,
};
pub(crate) use native_rc::{build_drop_glue_map, native_rc_drop_item_elem_tys};
use native_rc::{
    classify_native_rc_call_target, classify_native_rc_hook_item, close_disqualified_rcs,
    close_intrusive_native_rc, close_native_rc_plan, hook_target_is_native_rc,
    native_rc_drop_elem_tys, native_rc_env_enabled, pointee_is_native_rc_eligible,
    record_addr_taken_rc_hooks, scan_const_tree_for_native_rc,
    scan_func_for_native_rc_disqualifiers, NativeRcAuditAcc, NativeRcPlan,
};
pub(crate) use unboxed_box::is_global_box_ty;
use unboxed_box::{
    collect_embedded_global_boxes, scan_func_for_unboxed_boxes_cached, solve_unboxed_box_types,
    solve_unboxed_box_types_with_ptr_world, EmbeddedGlobalBoxCache, UnboxedBoxMeta,
    UnboxedBoxScanOut,
};

/// Per-link `MIRES_NATIVE_VEC` kill-switch (enabled by default; `MIRES_NATIVE_VEC=0` disables).
pub(crate) fn native_vec_env_enabled() -> bool {
    crate::env::read_bool_knob(crate::env::EnvKnob::NativeVec) != Some(false)
}

/// Per-link `MIRES_NATIVE_STRING` kill-switch (enabled by default; `MIRES_NATIVE_STRING=0` disables).
pub(crate) fn native_string_env_enabled() -> bool {
    crate::env::read_bool_knob(crate::env::EnvKnob::NativeString) != Some(false)
}

/// Per-link `MIRES_UNBOXED_BOX` kill-switch (enabled by default; `MIRES_UNBOXED_BOX=0` disables).
pub(crate) fn unboxed_box_env_enabled() -> bool {
    crate::env::read_bool_knob(crate::env::EnvKnob::UnboxedBox) != Some(false)
}

pub(super) fn debug_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| crate::env::knob_enabled(crate::env::EnvKnob::HeapDebug))
}

pub(super) fn debug_verbose() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        crate::env::read_knob(crate::env::EnvKnob::HeapDebug)
            .as_deref()
            .map(str::trim)
            == Some("2")
    })
}

/// Canonical finite-or-all set replacing correlated `(bool, BTreeSet<T>)` pairs where
/// [`Self::All`] absorbs every element and makes saturated-with-stale-items states unrepresentable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrackedSet<T> {
    Exact(BTreeSet<T>),
    All,
}

impl<T> Default for TrackedSet<T> {
    #[inline]
    fn default() -> Self {
        Self::Exact(BTreeSet::new())
    }
}

impl<T> TrackedSet<T> {
    /// Constructs an empty exact set.
    #[inline]
    pub const fn empty() -> Self {
        Self::Exact(BTreeSet::new())
    }

    /// Constructs the saturated all-elements set.
    #[inline]
    pub const fn all() -> Self {
        Self::All
    }

    /// Returns `true` iff this set is saturated to [`Self::All`].
    #[inline]
    pub const fn is_all(&self) -> bool {
        matches!(self, Self::All)
    }

    /// Returns `true` iff this set is [`Self::Exact`] with zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Exact(set) if set.is_empty())
    }

    /// Saturates this set to [`Self::All`], releasing any finite backing storage.
    #[inline]
    pub fn mark_all(&mut self) {
        *self = Self::All;
    }

    /// Returns the finite element set when [`Self::Exact`], or `None` when [`Self::All`].
    #[inline]
    pub fn exact(&self) -> Option<&BTreeSet<T>> {
        match self {
            Self::Exact(set) => Some(set),
            Self::All => None,
        }
    }

    /// Returns a mutable reference to the finite element set when [`Self::Exact`], or `None` when
    /// [`Self::All`].
    #[inline]
    pub fn exact_mut(&mut self) -> Option<&mut BTreeSet<T>> {
        match self {
            Self::Exact(set) => Some(set),
            Self::All => None,
        }
    }

    /// Number of tracked exact elements (`0` when [`Self::All`]), useful for debug summaries.
    #[inline]
    pub fn exact_len(&self) -> usize {
        match self {
            Self::Exact(set) => set.len(),
            Self::All => 0,
        }
    }
}

impl<T: Ord> TrackedSet<T> {
    /// Builds a [`TrackedSet`] from a legacy `(all, exact)` pair.
    #[inline]
    pub fn from_parts(all: bool, exact: BTreeSet<T>) -> Self {
        if all {
            Self::All
        } else {
            Self::Exact(exact)
        }
    }

    /// Returns `true` iff `self` is [`Self::All`] or contains `v`.
    #[inline]
    pub fn contains(&self, v: &T) -> bool {
        match self {
            Self::All => true,
            Self::Exact(set) => set.contains(v),
        }
    }

    /// Inserts `v` when still finite; no-op returning `false` once saturated to [`Self::All`].
    #[inline]
    pub fn insert(&mut self, v: T) -> bool {
        match self {
            Self::All => false,
            Self::Exact(set) => set.insert(v),
        }
    }

    /// Extends this set with an iterator of elements when still finite.
    #[inline]
    pub fn extend_exact<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        if let Self::Exact(set) = self {
            set.extend(iter);
        }
    }

    /// Consuming union of `other` into `self`, saturating to [`Self::All`] if either side is `All`.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        match (&mut *self, other) {
            (Self::All, _) => {}
            (_, Self::All) => *self = Self::All,
            (Self::Exact(dst), Self::Exact(src)) => dst.extend(src),
        }
    }

    /// Unions `other` into `self`, saturating to [`Self::All`] if either side is `All`.
    #[inline]
    pub fn union_with(&mut self, other: &Self)
    where
        T: Clone,
    {
        match (&mut *self, other) {
            (Self::All, _) => {}
            (_, Self::All) => *self = Self::All,
            (Self::Exact(dst), Self::Exact(src)) => dst.extend(src.iter().cloned()),
        }
    }
}

/// Shallow, lifetime-independent structural key for elements of non-ADT indirect aggregates
/// (tuples) tracked in `_boxes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum NonAdtElemKey {
    Adt(DefinitionId),
    Int(bool, IntWidth),
    Float(FloatWidth),
    Bool,
    Char,
    Str,
    Ref,
    Raw,
    Array(u64),
    Slice,
    Tuple(usize),
    Closure(DefinitionId),
    Coroutine(DefinitionId),
    CoroutineClosure(DefinitionId),
    Other,
}

/// Structural key for non-ADT indirect types tracked in `_boxes`, preventing a boxed tuple or
/// closure of one shape from conservatively poisoning unrelated tuple `Vec`s in the same crate.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum NonAdtBoxKey {
    Tuple(Vec<NonAdtElemKey>),
    Closure(DefinitionId),
    Coroutine(DefinitionId),
    CoroutineClosure(DefinitionId),
    Other,
}

/// Structural key for a zero-sized pointee type (`()`, a ZST ADT like `Global` / `PhantomData` /
/// user marker structs, or `[T; 0]`), canonical across crate/object boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ZstKey {
    Unit,
    Adt(DefinitionId),
    Array0,
    Other,
}

/// Canonical raw-allocator (`__rust_alloc*`/`__rust_realloc`/`__rust_dealloc`) reachability
/// state replacing the correlated `(raw_alloc_reachable, non_rc_raw_alloc_reachable)` booleans
/// where `(false, true)` was impossible.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RawAllocReach {
    /// No reachable non-hook code calls raw `__rust_alloc*`/`__rust_realloc`/`__rust_dealloc`.
    #[default]
    None,
    /// Only `alloc::rc` / `alloc::sync` unsized allocations reach raw allocators.
    RcSyncOnly,
    /// General (non-`Rc`/`Arc`) user or library code reaches raw allocators.
    General,
}

impl RawAllocReach {
    /// Constructs a canonical [`RawAllocReach`] from legacy boolean flags.
    #[inline]
    pub const fn from_flags(raw_alloc_reachable: bool, non_rc_raw_alloc_reachable: bool) -> Self {
        if non_rc_raw_alloc_reachable {
            Self::General
        } else if raw_alloc_reachable {
            Self::RcSyncOnly
        } else {
            Self::None
        }
    }

    /// Returns `true` iff any raw allocator call is reachable (`RcSyncOnly | General`).
    #[inline]
    pub const fn any(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns `true` iff general non-`Rc`/`Arc` code reaches raw allocators (`General`).
    #[inline]
    pub const fn non_rc(self) -> bool {
        matches!(self, Self::General)
    }

    /// Records a reachable raw allocator site (upgrading `None -> RcSyncOnly -> General`).
    #[inline]
    pub fn record(&mut self, from_non_rc: bool) {
        if from_non_rc {
            *self = Self::General;
        } else if matches!(self, Self::None) {
            *self = Self::RcSyncOnly;
        }
    }

    /// Joins two raw-allocator reachability states (`None < RcSyncOnly < General`).
    #[inline]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::General, _) | (_, Self::General) => Self::General,
            (Self::RcSyncOnly, _) | (_, Self::RcSyncOnly) => Self::RcSyncOnly,
            (Self::None, Self::None) => Self::None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TypedHeapMode {
    /// Tier-A typed heap disabled (`dev` builds, custom allocators, or unsafe byte retyping /
    /// raw byte derefs alongside unisolated non-RC raw allocations).
    #[default]
    Off,
    /// Tier-A typed heap with `_blk` registration so raw `__rust_dealloc`/`__rust_realloc`
    /// and `Vec::from_raw_parts` remain sound while typed `Vec<u8>`/`Box<T>` still use
    /// `Uint8Array`/typed arrays.
    BlkRegistered,
    /// Full Tier-A unregistered typed heap (`typed_heap_enabled && !non_rc_raw_alloc_reachable`).
    Unregistered,
}

impl TypedHeapMode {
    /// Returns `true` iff any Tier-A typed-heap lowering mode (`BlkRegistered | Unregistered`) is active.
    #[inline]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Returns `true` iff full unregistered Tier-A typed heap is active.
    #[inline]
    pub const fn is_unregistered(self) -> bool {
        matches!(self, Self::Unregistered)
    }

    /// Returns `true` iff `_blk`-registered Tier-A typed heap is active.
    #[inline]
    pub const fn is_blk_registered(self) -> bool {
        matches!(self, Self::BlkRegistered)
    }
}

/// Compact whole-program / partition heap reachability flag summary shared by monolithic
/// [`HeapReachState`] / [`ReachOutcome`] and dense partition reachability in `partition_facts`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct HeapReachFlags {
    pub(super) raw_alloc_reach: RawAllocReach,
    bits: u16,
}

impl HeapReachFlags {
    pub(super) const STRING_INTERNALLY_ACCESSED: u16 = 1 << 0;
    pub(super) const VEC_INTERNALLY_ACCESSED: u16 = 1 << 1;
    pub(super) const NATIVE_VEC_FROM_RAW_PARTS: u16 = 1 << 2;
    pub(super) const NATIVE_STR_INTO_BYTES: u16 = 1 << 3;
    pub(super) const NATIVE_STR_FROM_VEC: u16 = 1 << 4;
    pub(super) const NATIVE_STR_CAPACITY: u16 = 1 << 5;
    pub(super) const RC_RETYPE_REACHABLE: u16 = 1 << 6;
    pub(super) const HAS_FALLBACK_FN: u16 = 1 << 7;
    pub(super) const HAS_FALLBACK_BYTE_RETYPE: u16 = 1 << 8;
    pub(super) const HAS_NON_RC_FALLBACK_RAW_ALLOC: u16 = 1 << 9;
    pub(super) const HAS_FALLBACK_BOXES: u16 = 1 << 10;
    pub(super) const HAS_INT_TO_PTR: u16 = 1 << 11;
    pub(super) const W2_PTR_MASK_OR_BITOP: u16 = 1 << 12;
    pub(super) const W2_OVER_ALIGNED: u16 = 1 << 13;
    pub(super) const W2_MIXED_SCALAR_RETYPE: u16 = 1 << 14;
    pub(super) const ANY_BYTE_RETYPE_CANDIDATE: u16 = 1 << 15;

    #[inline]
    pub(super) const fn has(self, mask: u16) -> bool {
        (self.bits & mask) != 0
    }

    #[inline]
    pub(super) const fn bits(self) -> u16 {
        self.bits
    }

    #[inline]
    pub(super) const fn from_bits(bits: u16, raw_alloc_reach: RawAllocReach) -> Self {
        Self {
            raw_alloc_reach,
            bits,
        }
    }

    #[inline]
    pub(super) fn set(&mut self, mask: u16) {
        self.bits |= mask;
    }

    #[inline]
    pub(super) fn set_if(&mut self, mask: u16, cond: bool) {
        if cond {
            self.bits |= mask;
        }
    }

    #[inline]
    pub(super) fn merge(&mut self, other: Self) {
        self.raw_alloc_reach = self.raw_alloc_reach.join(other.raw_alloc_reach);
        self.bits |= other.bits;
    }

    #[inline]
    pub(super) fn merge_world2(&mut self, w2: World2FuncFlags) {
        self.set_if(Self::W2_PTR_MASK_OR_BITOP, w2.has_ptr_mask_or_bitop);
        self.set_if(Self::W2_OVER_ALIGNED, w2.has_over_aligned);
        self.set_if(Self::W2_MIXED_SCALAR_RETYPE, w2.has_mixed_scalar_retype);
    }

    #[inline]
    pub(super) const fn string_capacity_observed(self) -> bool {
        self.has(Self::NATIVE_STR_CAPACITY | Self::NATIVE_STR_INTO_BYTES | Self::HAS_FALLBACK_FN)
    }

    #[inline]
    pub(super) const fn effective_has_int_to_ptr(self) -> bool {
        self.has(Self::HAS_INT_TO_PTR | Self::HAS_FALLBACK_FN)
    }

    #[inline]
    pub(super) const fn world2_demand(self, default_allocator: bool) -> World2Demand {
        World2Demand {
            default_allocator,
            raw_alloc_non_rc: self.raw_alloc_reach.non_rc(),
            has_int_to_ptr: self.effective_has_int_to_ptr(),
            func_flags: World2FuncFlags {
                has_ptr_mask_or_bitop: self.has(Self::W2_PTR_MASK_OR_BITOP),
                has_over_aligned: self.has(Self::W2_OVER_ALIGNED),
                has_mixed_scalar_retype: self.has(Self::W2_MIXED_SCALAR_RETYPE),
            },
        }
    }
}

/// Per-function MIR/JIR semantic flags for World-2 mixed-region / raw-memory auto-routing.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct World2FuncFlags {
    pub(crate) has_ptr_mask_or_bitop: bool,
    pub(crate) has_over_aligned: bool,
    pub(crate) has_mixed_scalar_retype: bool,
}

impl World2FuncFlags {
    #[inline]
    pub(super) fn merge(&mut self, other: Self) {
        self.has_ptr_mask_or_bitop |= other.has_ptr_mask_or_bitop;
        self.has_over_aligned |= other.has_over_aligned;
        self.has_mixed_scalar_retype |= other.has_mixed_scalar_retype;
    }

    #[inline]
    pub(super) const fn is_all(self) -> bool {
        self.has_ptr_mask_or_bitop && self.has_over_aligned && self.has_mixed_scalar_retype
    }
}

/// Whole-program MIR/JIR semantic demand driving automatic [`World2Mode`] selection.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct World2Demand {
    pub(crate) default_allocator: bool,
    pub(crate) raw_alloc_non_rc: bool,
    pub(crate) has_int_to_ptr: bool,
    pub(crate) func_flags: World2FuncFlags,
}

/// Whole-program World-2 linear ArrayBuffer / mixed-region heap mode.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum World2Mode {
    /// Pure World-1 managed heap (zero `13_world2_heap.js` footprint).
    #[default]
    Off,
    /// World-2 active: `all_raw: false` marks mixed-region / raw-memory workloads;
    /// `all_raw: true` activates the fixed-length linear `ArrayBuffer` heap via
    /// `__rt.w2_set_all_raw(true)` at module init.
    Active { all_raw: bool },
}

impl World2Mode {
    pub(crate) fn compute(demand: World2Demand) -> Self {
        if let Some(val) = crate::env::read_knob(crate::env::EnvKnob::World2Raw) {
            let trimmed = val.trim();
            match crate::env::parse_env_bool(trimmed) {
                Some(true) => return Self::Active { all_raw: true },
                Some(false) => return Self::Off,
                None if trimmed.eq_ignore_ascii_case("pod") => {
                    return Self::Active { all_raw: false };
                }
                None => {}
            }
        }
        if !demand.default_allocator {
            return Self::Off;
        }
        let raw_alloc_hazard = demand.raw_alloc_non_rc
            && (demand.has_int_to_ptr
                || demand.func_flags.has_over_aligned
                || demand.func_flags.has_mixed_scalar_retype);
        if raw_alloc_hazard || demand.func_flags.has_ptr_mask_or_bitop {
            Self::Active { all_raw: false }
        } else {
            Self::Off
        }
    }

    #[inline]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Active { all_raw: false } => 1,
            Self::Active { all_raw: true } => 2,
        }
    }

    #[inline]
    pub const fn is_all_raw(self) -> bool {
        matches!(self, Self::Active { all_raw: true })
    }
}

/// Compact bitflags for boolean mode gates on [`HeapPlan`] and [`HeapFacadeKey`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HeapPlanFlags(u8);

impl HeapPlanFlags {
    /// Universal native `{ s, cap }` `String` lowering active.
    pub(in crate::analysis::heap) const NATIVE_STRING: u8 = 1 << 0;
    /// Any reachable code can observe `String::capacity()`.
    pub(in crate::analysis::heap) const STRING_CAPACITY_OBSERVED: u8 = 1 << 1;
    /// Universal flat `Vec<T, Global>` lowering enabled (subject to per-type disqualification).
    pub(in crate::analysis::heap) const NATIVE_VEC: u8 = 1 << 2;
    /// Whole-program lossless UTF-16 JS-string carrier active.
    pub(in crate::analysis::heap) const UTF16_STR: u8 = 1 << 3;
    /// Reachable non-hook code emits `__rt.retype_rc`.
    pub(in crate::analysis::heap) const RC_RETYPE_REACHABLE: u8 = 1 << 4;
    /// Whole-program `&str` provenance analysis promoted `&str` to `{ $b, $o, $l }` fat slices.
    pub(in crate::analysis::heap) const FAT_STR: u8 = 1 << 5;
    /// Universal GC-native `Rc<T, Global>` / `Arc<T, Global>` / `Weak<T, Global>` lowering active
    /// (subject to per-type disqualification).
    pub(in crate::analysis::heap) const NATIVE_RC: u8 = 1 << 6;
    /// Whether any reachable function constructs an escaping raw pointer to a struct/tuple field
    /// slot (so raw-pointer entry parameters may carry string `$o` or `$f`/`$bo` metadata).
    pub(in crate::analysis::heap) const ESCAPING_FIELD_SLOT_PTRS: u8 = 1 << 7;
    /// Bitmask of every defined flag bit (used to fail closed on corrupt cache payloads).
    pub(crate) const KNOWN_MASK: u8 = Self::NATIVE_STRING
        | Self::STRING_CAPACITY_OBSERVED
        | Self::NATIVE_VEC
        | Self::UTF16_STR
        | Self::RC_RETYPE_REACHABLE
        | Self::FAT_STR
        | Self::NATIVE_RC
        | Self::ESCAPING_FIELD_SLOT_PTRS;

    #[inline]
    pub(in crate::analysis::heap) const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    pub(in crate::analysis::heap) const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    #[inline]
    pub(crate) const fn bits(self) -> u8 {
        self.0
    }

    #[inline]
    #[expect(
        clippy::bad_bit_mask,
        reason = "all 8 HeapPlanFlags bits are currently assigned; retains checked validation if widened"
    )]
    pub(crate) const fn from_checked_bits(bits: u8) -> Option<Self> {
        if (bits & !Self::KNOWN_MASK) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    #[inline]
    pub(in crate::analysis::heap) const fn has(self, mask: u8) -> bool {
        (self.0 & mask) != 0
    }

    #[inline]
    pub(in crate::analysis::heap) const fn with(mut self, mask: u8, enabled: bool) -> Self {
        if enabled {
            self.0 |= mask;
        } else {
            self.0 &= !mask;
        }
        self
    }

    #[inline]
    pub(in crate::analysis::heap) fn set_to(&mut self, mask: u8, enabled: bool) {
        if enabled {
            self.0 |= mask;
        } else {
            self.0 &= !mask;
        }
    }
}

/// Whole-program heap and `_boxes` tracking plan passed into JIR-to-JS lowering.
///
/// Fields are sealed to `analysis::heap` so external consumers read derived queries and apply
/// explicit typed transitions instead of mutating raw fields independently.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeapPlan {
    pub(in crate::analysis::heap) typed_heap_mode: TypedHeapMode,
    pub(in crate::analysis::heap) world2_mode: World2Mode,
    /// Native container, UTF-16 string, `retype_rc`, and `fat_str` mode flags.
    pub(in crate::analysis::heap) flags: HeapPlanFlags,
    /// Canonical raw-allocator (`__rust_alloc*`/`__rust_realloc`/`__rust_dealloc`) reachability.
    pub(in crate::analysis::heap) raw_alloc_reach: RawAllocReach,
    /// ADT `DefinitionId`s whose bare JS objects can be looked up in `_boxes` (or `All` when
    /// opaque/declined items may box arbitrary ADTs).
    pub(in crate::analysis::heap) boxed_defs: TrackedSet<DefinitionId>,
    /// Non-ADT structural shapes (tuples, closures, coroutines) tracked in `_boxes` (or `All` when
    /// opaque/declined items may box arbitrary non-ADTs).
    pub(in crate::analysis::heap) boxed_non_adt_keys: TrackedSet<NonAdtBoxKey>,
    /// ADT `DefinitionId`s whose non-transparent fields have raw pointers taken (`&raw const (*p).f`),
    /// requiring whole-element slot writes to overwrite in place via `_put` without needing `_boxes`
    /// tracking on `Vec::push`.
    pub(in crate::analysis::heap) raw_field_projected_defs: BTreeSet<DefinitionId>,
    /// Non-ADT structural shapes (tuples, closures, coroutines) whose fields/elements have raw
    /// pointers taken, requiring in-place overwrite via `_put` without `_boxes` tracking.
    pub(in crate::analysis::heap) raw_field_projected_non_adt_keys: BTreeSet<NonAdtBoxKey>,
    /// ADT `DefinitionId`s boxed via `__rt.box(obj)` or written through raw pointers that are also
    /// mutated via slot/reference writes (e.g. `Cell<Vec<T>>::set`, `Cell<String>::replace`),
    /// requiring in-place overwrite via [`HeapPlan::needs_in_place_overwrite`] without enabling
    /// WeakMap `_boxes` or `_track_field`/`_track_elem` tracking.
    pub(in crate::analysis::heap) slot_mutated_boxed_defs: BTreeSet<DefinitionId>,
    /// Internal multi-field struct `(peeled_struct_ty, field_idx)` `u32` fields stored as
    /// signed `Int32` (V8 Smi) under `ReleaseSpeed`.
    pub(in crate::analysis::heap) smi_u32_fields: BTreeSet<(TypeId, u32)>,
    /// Internal struct `(peeled_struct_ty, field_idx)` `i64`/`u64` fields split into `(f$lo, f$hi)`
    /// signed-`Int32` properties on the JS struct object.
    pub(in crate::analysis::heap) split_i64_fields: BTreeSet<(TypeId, u32)>,
    /// Global non-ZST, non-TypedArray `Vec<T, Global>` types (`table.peeled(vec_ty)`) whose
    /// `v.buf` is proven to stay a dense `PACKED_ELEMENTS` JS `Array` with `v.buf.length === v.len`
    /// everywhere (never observes `.capacity()`, raw pointers `as_ptr`/`as_mut_ptr`,
    /// `from_raw_parts`, `grow_one`, direct `.len` mutation, or `Const`/`Static` frozen `_nv_ea`).
    pub(in crate::analysis::heap) packed_arr_vec_types: BTreeSet<TypeId>,
    /// Global `Vec<i32, Global>` / `Vec<u32, Global>` types stored inside recursive or `Rc`/`Arc`-
    /// shared ADTs and cloned via `Vec::clone`/`[T]::to_vec`, promoted to dense `PACKED_SMI` JS
    /// `Array` storage instead of `Int32Array`/`Uint32Array` (eliminating TypedArray overhead on
    /// small copy-on-write node chunks while keeping bulk/streaming numeric `Vec`s on TypedArrays).
    pub(in crate::analysis::heap) smi_arr_vec_types: BTreeSet<TypeId>,
    /// Strict fail-closed subset of `packed_arr_vec_types ∪ smi_arr_vec_types` whose `{ buf, len }`
    /// JS object wrapper is erased completely to a bare JS `Array` (`arr` with `arr.length`).
    pub(in crate::analysis::heap) bare_arr_vec_types: BTreeSet<TypeId>,
    /// Unpeeled `Box<T, Global>` types proven safe to represent as bare indirect JS objects `T`
    /// (zero `{ $b: [val], $o: 0 }` wrapper; `Option<Box<T>>` lowers to `T | null`).
    pub(in crate::analysis::heap) unboxed_box_types: BTreeSet<TypeId>,
    /// Per-function bitmask (bits `0..64`) of parameters proven never to observe pointer identity
    /// (`===`, `ptr_eq`, `addr`, `offset_from`, `unwindow`, `dealloc`, `transmute`, or escape via
    /// return/global/opaque call). Used by `ptr.rs::all_array_refs_identity_free` so `&[E; N]`
    /// chunk views passed into pure leaf helpers (e.g. `#[inline(never)]` SIMD/ASCII kernels)
    /// can use zero-Proxy `TypedArray.prototype.subarray` instead of `__rt.array_ref`.
    pub(in crate::analysis::heap) identity_free_array_params: BTreeMap<JsName, u64>,
    /// Inter-procedural reference/pointer parameters proven never to observe pointer address,
    /// identity, ordering, arithmetic offset, or parent `_boxes` metadata.
    pub(in crate::analysis::heap) addr_free_ref_params: AddrFreeRefParams,
    /// Solved concrete unsize-vtable address-free bitmasks keyed by `(concrete_ty, principal)`.
    pub(in crate::analysis::heap) unsize_vtables: BTreeMap<(TypeId, Option<DefinitionId>), u8>,
    /// Discovered stdlib (`core`/`alloc`/`std`) crate IDs for `core::fmt::rt::ArgumentType`.
    pub(in crate::analysis::heap) std_crate_ids: BTreeSet<u64>,
    /// ZST field types (`ZstKey`) that both cross a `&Z -> *const Z` / `&raw` boundary and have
    /// their pointer address/provenance observed, requiring `place.rs::step_field` to preserve
    /// their enclosing container's byte-offset address via `__rt.box` + `__rt.scale` (or `All`
    /// under conservative fallbacks).
    pub(in crate::analysis::heap) observed_zst_fields: TrackedSet<ZstKey>,
    /// Optional extended per-type container, box-tracking, raw-alloc isolation, and per-component
    /// pointer-world plan data. Queries fail closed when absent (`None`).
    pub(in crate::analysis::heap) ext: Option<Arc<HeapPlanExt>>,
}

/// Post-ThinLTO facade-observable projection of [`HeapPlan`] persisted in `ProgramB1Meta` and
/// restored on 100%-hit `WholeProgramB1` links so link-time boundary facades and reports match
/// cold builds exactly even when post-O whole-program B1 passes upgrade `HeapPlan` relative to
/// Stage 1.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct HeapB1FacadeSnapshot {
    pub(crate) typed_heap_mode: TypedHeapMode,
    pub(crate) world2_mode: World2Mode,
    pub(crate) flags: u8,
    pub(crate) boxed_defs: TrackedSet<DefinitionId>,
    pub(crate) boxed_non_adt_keys: TrackedSet<NonAdtBoxKey>,
}

impl HeapB1FacadeSnapshot {
    pub(crate) fn hash_into(&self, h: &mut Hasher128) {
        let typed_tag = match self.typed_heap_mode {
            TypedHeapMode::Off => 0u8,
            TypedHeapMode::BlkRegistered => 1u8,
            TypedHeapMode::Unregistered => 2u8,
        };
        h.write(&[typed_tag, self.world2_mode.tag(), self.flags]);
        match &self.boxed_defs {
            TrackedSet::All => h.write(&[1]),
            TrackedSet::Exact(set) => {
                h.write(&[0]);
                h.write(&(set.len() as u64).to_le_bytes());
                for def in set {
                    h.write(&def.crate_id.to_le_bytes());
                    h.write(&def.local_hash.to_le_bytes());
                }
            }
        }
        match &self.boxed_non_adt_keys {
            TrackedSet::All => h.write(&[1]),
            TrackedSet::Exact(set) => {
                h.write(&[0]);
                h.write(&(set.len() as u64).to_le_bytes());
                for key in set {
                    hash_non_adt_box_key(key, h);
                }
            }
        }
    }
}

fn hash_non_adt_elem_key(elem: NonAdtElemKey, h: &mut Hasher128) {
    match elem {
        NonAdtElemKey::Adt(def) => {
            h.write(&[0]);
            h.write(&def.crate_id.to_le_bytes());
            h.write(&def.local_hash.to_le_bytes());
        }
        NonAdtElemKey::Int(signed, width) => {
            h.write(&[1, u8::from(signed), width.bytes()]);
        }
        NonAdtElemKey::Float(width) => {
            h.write(&[2, width.bytes()]);
        }
        NonAdtElemKey::Bool => h.write(&[3]),
        NonAdtElemKey::Char => h.write(&[4]),
        NonAdtElemKey::Str => h.write(&[5]),
        NonAdtElemKey::Ref => h.write(&[6]),
        NonAdtElemKey::Raw => h.write(&[7]),
        NonAdtElemKey::Array(len) => {
            h.write(&[8]);
            h.write(&len.to_le_bytes());
        }
        NonAdtElemKey::Slice => h.write(&[9]),
        NonAdtElemKey::Tuple(arity) => {
            h.write(&[10]);
            h.write(&(arity as u64).to_le_bytes());
        }
        NonAdtElemKey::Closure(def) => {
            h.write(&[11]);
            h.write(&def.crate_id.to_le_bytes());
            h.write(&def.local_hash.to_le_bytes());
        }
        NonAdtElemKey::Coroutine(def) => {
            h.write(&[12]);
            h.write(&def.crate_id.to_le_bytes());
            h.write(&def.local_hash.to_le_bytes());
        }
        NonAdtElemKey::CoroutineClosure(def) => {
            h.write(&[13]);
            h.write(&def.crate_id.to_le_bytes());
            h.write(&def.local_hash.to_le_bytes());
        }
        NonAdtElemKey::Other => h.write(&[14]),
    }
}

fn hash_non_adt_box_key(key: &NonAdtBoxKey, h: &mut Hasher128) {
    match key {
        NonAdtBoxKey::Tuple(elems) => {
            h.write(&[0]);
            h.write(&(elems.len() as u64).to_le_bytes());
            for &elem in elems {
                hash_non_adt_elem_key(elem, h);
            }
        }
        NonAdtBoxKey::Closure(def) => {
            h.write(&[1]);
            h.write(&def.crate_id.to_le_bytes());
            h.write(&def.local_hash.to_le_bytes());
        }
        NonAdtBoxKey::Coroutine(def) => {
            h.write(&[2]);
            h.write(&def.crate_id.to_le_bytes());
            h.write(&def.local_hash.to_le_bytes());
        }
        NonAdtBoxKey::CoroutineClosure(def) => {
            h.write(&[3]);
            h.write(&def.crate_id.to_le_bytes());
            h.write(&def.local_hash.to_le_bytes());
        }
        NonAdtBoxKey::Other => h.write(&[4]),
    }
}

/// Summary-only Stage 1 inputs for constructing a conservative [`HeapPlan`] without body decoding.
#[derive(Clone, Copy, Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Stage 1 summary input carrying independent mode flags across link/analysis boundary"
)]
pub(crate) struct ThinSummaryHeapInput {
    pub(crate) typed_heap_mode: TypedHeapMode,
    pub(crate) native_vec_enabled: bool,
    pub(crate) native_string_enabled: bool,
    pub(crate) raw_alloc_reach: RawAllocReach,
    pub(crate) any_boxed: bool,
    pub(crate) fat_str: bool,
}

/// Single-source-of-truth cache-observable projection of [`HeapPlan`].
///
/// Built exclusively by [`HeapPlan::cache_observable`] using exhaustive struct destructuring
/// (no `..` wildcard), so adding any field to [`HeapPlan`] is a compile error until it is
/// classified here or explicitly ignored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapFacadeKey<'a> {
    pub typed_heap_mode: TypedHeapMode,
    pub world2_mode: World2Mode,
    pub flags: HeapPlanFlags,
    pub raw_alloc_reach: RawAllocReach,
    pub any_boxed: bool,
    pub boxed_defs: &'a TrackedSet<DefinitionId>,
    pub boxed_non_adt_keys: &'a TrackedSet<NonAdtBoxKey>,
    pub raw_field_projected_defs: &'a BTreeSet<DefinitionId>,
    pub raw_field_projected_non_adt_keys: &'a BTreeSet<NonAdtBoxKey>,
    pub slot_mutated_boxed_defs: &'a BTreeSet<DefinitionId>,
    pub observed_zst_fields: &'a TrackedSet<ZstKey>,
    pub packed_arr_vec_types: &'a BTreeSet<TypeId>,
    pub smi_arr_vec_types: &'a BTreeSet<TypeId>,
    pub bare_arr_vec_types: &'a BTreeSet<TypeId>,
    pub unboxed_box_types: &'a BTreeSet<TypeId>,
    pub smi_u32_fields: &'a BTreeSet<(TypeId, u32)>,
    pub split_i64_fields: &'a BTreeSet<(TypeId, u32)>,
    pub addr_free_ref_params: &'a AddrFreeRefParams,
    pub unsize_vtables: &'a BTreeMap<(TypeId, Option<DefinitionId>), u8>,
    pub std_crate_ids: &'a BTreeSet<u64>,
    pub(crate) ext: Option<&'a HeapPlanExt>,
}

impl HeapFacadeKey<'_> {
    /// Hashes the global scalar/mode facade fields into `h` for Stage 1 partition cache keys.
    ///
    /// Narrow per-partition slices of the collection fields (`boxed_defs`, `packed_arr_vec_types`,
    /// `smi_u32_fields`, `addr_free_ref_params`, `unsize_vtables`, `std_crate_ids`, `ext`, etc.)
    /// are hashed separately by [`partition_facts::hash_partition_heap_slice`] so unrelated crates
    /// never bust narrow partition keys.
    pub fn hash_into(&self, h: &mut Hasher128) {
        let Self {
            typed_heap_mode,
            world2_mode,
            flags,
            raw_alloc_reach,
            any_boxed,
            boxed_defs,
            boxed_non_adt_keys,
            observed_zst_fields,
            raw_field_projected_defs: _,
            raw_field_projected_non_adt_keys: _,
            slot_mutated_boxed_defs: _,
            packed_arr_vec_types: _,
            smi_arr_vec_types: _,
            bare_arr_vec_types: _,
            unboxed_box_types: _,
            smi_u32_fields: _,
            split_i64_fields: _,
            addr_free_ref_params: _,
            unsize_vtables: _,
            std_crate_ids: _,
            ext: _,
        } = self;
        let typed_mode_tag = match typed_heap_mode {
            TypedHeapMode::Off => 0u8,
            TypedHeapMode::BlkRegistered => 1u8,
            TypedHeapMode::Unregistered => 2u8,
        };
        h.write(&[
            typed_mode_tag,
            world2_mode.tag(),
            u8::from(typed_heap_mode.is_unregistered()),
            u8::from(flags.has(HeapPlanFlags::NATIVE_VEC)),
            u8::from(flags.has(HeapPlanFlags::NATIVE_STRING)),
            u8::from(flags.has(HeapPlanFlags::NATIVE_RC)),
            u8::from(flags.has(HeapPlanFlags::STRING_CAPACITY_OBSERVED)),
            u8::from(flags.has(HeapPlanFlags::UTF16_STR)),
            u8::from(flags.has(HeapPlanFlags::RC_RETYPE_REACHABLE)),
            u8::from(raw_alloc_reach.any()),
            u8::from(raw_alloc_reach.non_rc()),
            u8::from(*any_boxed),
            u8::from(boxed_defs.is_all()),
            u8::from(boxed_non_adt_keys.is_all()),
            u8::from(observed_zst_fields.is_all()),
            u8::from(flags.has(HeapPlanFlags::FAT_STR)),
            u8::from(flags.has(HeapPlanFlags::ESCAPING_FIELD_SLOT_PTRS)),
        ]);
    }
}

/// Extended per-type container, box-tracking, raw-alloc isolation, and per-component pointer-world
/// plan data owned directly by [`HeapPlan`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct HeapPlanExt {
    pub(crate) vec_internally_accessed: TrackedSet<TypeId>,
    pub(crate) vec_from_raw_disqualified: TrackedSet<TypeId>,
    pub(crate) rc_retyped: TrackedSet<TypeId>,
    pub(crate) boxed_array_elems: TrackedSet<NonAdtElemKey>,
    pub(crate) isolated_raw_alloc_needs_byte_slice_ref: bool,
    pub(crate) ptr_world: Option<PtrWorldPlan>,
    pub(crate) native_rc: NativeRcPlan,
    /// Unpeeled global `Rc<T>` / `Arc<T>` / `Weak<T>` handle `TypeId`s eligible for intrusive
    /// `{ $rc, $wc, ...fields }` representation (zero `$v` wrapper object). Empty (fail closed)
    /// by default.
    pub(crate) intrusive_native_rc_types: BTreeSet<TypeId>,
    /// Peeled payload struct `T` `TypeId`s corresponding 1-to-1 with `intrusive_native_rc_types`.
    /// Empty (fail closed) by default.
    pub(crate) intrusive_native_rc_pointees: BTreeSet<TypeId>,
    /// Closed-world CHA `dyn Trait` principals whose every reachable concrete vtable has zero
    /// observable drop side effects under this plan. Empty (fail closed) by default.
    pub(crate) noop_drop_dyn_principals: BTreeSet<DefinitionId>,
    /// Closed-world CHA monomorphized `dyn Trait<Args> + Auto` `TypeId`s whose every reachable
    /// concrete implementor has zero observable drop side effects under this plan. Empty (fail
    /// closed) by default.
    pub(crate) noop_drop_dyn_tys: BTreeSet<TypeId>,
}

/// Whole-program inter-procedural summary of reference/pointer parameters (`0..64`) proven never
/// to observe their pointer address, identity, ordering, arithmetic offset, or parent `_boxes`
/// metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AddrFreeRefParams {
    inner: addr_free::AddrFreeRefParams,
    pub(crate) offset0_only_read: BTreeMap<JsName, u64>,
    pub(crate) offset0_only_rw: BTreeMap<JsName, u64>,
}

impl std::ops::Deref for AddrFreeRefParams {
    type Target = addr_free::AddrFreeRefParams;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl std::ops::DerefMut for AddrFreeRefParams {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl AddrFreeRefParams {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            inner: addr_free::AddrFreeRefParams {
                no_addr_no_ret: BTreeMap::new(),
                no_addr_may_ret: BTreeMap::new(),
            },
            offset0_only_read: BTreeMap::new(),
            offset0_only_rw: BTreeMap::new(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
            && self.offset0_only_read.is_empty()
            && self.offset0_only_rw.is_empty()
    }

    #[inline]
    pub(crate) fn lookup(&self, callee: &str, arg_idx: usize) -> addr_free::StdOpArgAddrMode {
        self.inner.lookup(callee, arg_idx)
    }

    /// Queries whether `(callee, arg_idx)` is proven to perform only offset-0 single-element
    /// accesses (`Some(false)` = read-only, `Some(true)` = read/write, `None` = fail closed).
    #[inline]
    pub(crate) fn lookup_offset0_only(&self, callee: &str, arg_idx: usize) -> Option<bool> {
        if arg_idx >= 64 {
            return None;
        }
        let bit = 1u64 << arg_idx;
        if (self.offset0_only_read.get(callee).copied().unwrap_or(0) & bit) != 0 {
            Some(false)
        } else if (self.offset0_only_rw.get(callee).copied().unwrap_or(0) & bit) != 0 {
            Some(true)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn from_parts(
        inner: addr_free::AddrFreeRefParams,
        offset0_only_read: BTreeMap<JsName, u64>,
        offset0_only_rw: BTreeMap<JsName, u64>,
    ) -> Self {
        Self {
            inner,
            offset0_only_read,
            offset0_only_rw,
        }
    }
}

impl From<addr_free::AddrFreeRefParams> for AddrFreeRefParams {
    fn from(raw: addr_free::AddrFreeRefParams) -> Self {
        Self {
            inner: raw,
            offset0_only_read: BTreeMap::new(),
            offset0_only_rw: BTreeMap::new(),
        }
    }
}

/// Conservative default heap plan (Tier A off, all indirect writes keep `_put` / `_boxes`,
/// extended per-type facts absent so every `ext()` query fails closed).
pub static DEFAULT_HEAP_PLAN: HeapPlan = HeapPlan {
    typed_heap_mode: TypedHeapMode::Off,
    world2_mode: World2Mode::Off,
    flags: HeapPlanFlags::from_bits(HeapPlanFlags::STRING_CAPACITY_OBSERVED),
    raw_alloc_reach: RawAllocReach::General,
    boxed_defs: TrackedSet::all(),
    boxed_non_adt_keys: TrackedSet::all(),
    raw_field_projected_defs: BTreeSet::new(),
    raw_field_projected_non_adt_keys: BTreeSet::new(),
    slot_mutated_boxed_defs: BTreeSet::new(),
    smi_u32_fields: BTreeSet::new(),
    split_i64_fields: BTreeSet::new(),
    packed_arr_vec_types: BTreeSet::new(),
    smi_arr_vec_types: BTreeSet::new(),
    bare_arr_vec_types: BTreeSet::new(),
    unboxed_box_types: BTreeSet::new(),
    identity_free_array_params: BTreeMap::new(),
    addr_free_ref_params: AddrFreeRefParams::empty(),
    unsize_vtables: BTreeMap::new(),
    std_crate_ids: BTreeSet::new(),
    observed_zst_fields: TrackedSet::all(),
    ext: None,
};

impl Default for HeapPlan {
    /// Conservative default used by standalone unit tests: Tier A off, all indirect writes keep
    /// standard `_put` / `_boxes` behavior.
    fn default() -> Self {
        DEFAULT_HEAP_PLAN.clone()
    }
}

pub(super) fn non_adt_elem_key(table: &TypeTable, ty: TypeId) -> NonAdtElemKey {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Adt { def, .. }) => NonAdtElemKey::Adt(*def),
        Some(TypeKind::Integer { signed, width }) => NonAdtElemKey::Int(*signed, *width),
        Some(TypeKind::Float(width)) => NonAdtElemKey::Float(*width),
        Some(TypeKind::Bool) => NonAdtElemKey::Bool,
        Some(TypeKind::Char) => NonAdtElemKey::Char,
        Some(TypeKind::Str) => NonAdtElemKey::Str,
        Some(TypeKind::Reference { .. }) => NonAdtElemKey::Ref,
        Some(TypeKind::RawPointer { .. }) => NonAdtElemKey::Raw,
        Some(TypeKind::Array { length, .. }) => NonAdtElemKey::Array(*length),
        Some(TypeKind::Slice(_)) => NonAdtElemKey::Slice,
        Some(TypeKind::Tuple(elems)) => NonAdtElemKey::Tuple(elems.len()),
        Some(TypeKind::Closure { def, .. }) => NonAdtElemKey::Closure(*def),
        Some(TypeKind::Coroutine(coro)) => NonAdtElemKey::Coroutine(coro.def),
        Some(TypeKind::CoroutineClosure { def, .. }) => NonAdtElemKey::CoroutineClosure(*def),
        _ => NonAdtElemKey::Other,
    }
}

pub(super) fn non_adt_box_key(table: &TypeTable, peeled: TypeId) -> Option<NonAdtBoxKey> {
    match table.get(peeled).map(|d| &d.kind)? {
        TypeKind::Tuple(elems) => Some(NonAdtBoxKey::Tuple(
            elems.iter().map(|e| non_adt_elem_key(table, *e)).collect(),
        )),
        TypeKind::Closure { def, .. } => Some(NonAdtBoxKey::Closure(*def)),
        TypeKind::Coroutine(coro) => Some(NonAdtBoxKey::Coroutine(coro.def)),
        TypeKind::CoroutineClosure { def, .. } => Some(NonAdtBoxKey::CoroutineClosure(*def)),
        _ => Some(NonAdtBoxKey::Other),
    }
}

impl HeapPlan {
    /// Conservative plan with explicit `fat_str` (used by unoptimized `dev` builds).
    #[inline]
    pub fn conservative_with_fat_str(fat_str: bool) -> Self {
        let mut plan = Self::default();
        plan.flags.set_to(HeapPlanFlags::FAT_STR, fat_str);
        plan.flags
            .set_to(HeapPlanFlags::ESCAPING_FIELD_SLOT_PTRS, true);
        plan
    }

    /// Constructs a conservative [`HeapPlan`] from Stage 1 S2 thin summaries without body decoding.
    pub(crate) fn from_thin_summary(input: ThinSummaryHeapInput) -> Self {
        let boxed_defs = if input.any_boxed {
            TrackedSet::all()
        } else {
            TrackedSet::empty()
        };
        let boxed_non_adt_keys = if input.any_boxed {
            TrackedSet::all()
        } else {
            TrackedSet::empty()
        };
        let ext = input.typed_heap_mode.is_enabled().then(|| {
            Arc::new(HeapPlanExt {
                vec_internally_accessed: if input.native_vec_enabled {
                    TrackedSet::empty()
                } else {
                    TrackedSet::all()
                },
                vec_from_raw_disqualified: TrackedSet::empty(),
                rc_retyped: TrackedSet::empty(),
                boxed_array_elems: if input.any_boxed {
                    TrackedSet::all()
                } else {
                    TrackedSet::empty()
                },
                isolated_raw_alloc_needs_byte_slice_ref: false,
                ptr_world: None,
                native_rc: NativeRcPlan::conservative(),
                intrusive_native_rc_types: BTreeSet::new(),
                intrusive_native_rc_pointees: BTreeSet::new(),
                noop_drop_dyn_principals: BTreeSet::new(),
                noop_drop_dyn_tys: BTreeSet::new(),
            })
        });
        let flags = HeapPlanFlags::from_bits(HeapPlanFlags::STRING_CAPACITY_OBSERVED)
            .with(HeapPlanFlags::NATIVE_VEC, input.native_vec_enabled)
            .with(HeapPlanFlags::NATIVE_STRING, input.native_string_enabled)
            .with(HeapPlanFlags::FAT_STR, input.fat_str)
            .with(HeapPlanFlags::ESCAPING_FIELD_SLOT_PTRS, input.any_boxed);
        Self {
            typed_heap_mode: input.typed_heap_mode,
            flags,
            raw_alloc_reach: input.raw_alloc_reach,
            boxed_defs,
            boxed_non_adt_keys,
            ext,
            ..Self::default()
        }
    }

    /// Captures the post-ThinLTO facade-observable fields of this [`HeapPlan`] for atomic
    /// `WholeProgramB1` cache persistence in `ProgramB1Meta`.
    pub(crate) fn b1_facade_snapshot(&self) -> HeapB1FacadeSnapshot {
        HeapB1FacadeSnapshot {
            typed_heap_mode: self.typed_heap_mode,
            world2_mode: self.world2_mode,
            flags: self.flags.bits(),
            boxed_defs: self.boxed_defs.clone(),
            boxed_non_adt_keys: self.boxed_non_adt_keys.clone(),
        }
    }

    /// Restores post-ThinLTO facade-observable fields from a verified `ProgramB1Meta` hit.
    pub(crate) fn apply_b1_facade_snapshot(&mut self, snap: HeapB1FacadeSnapshot) {
        self.typed_heap_mode = snap.typed_heap_mode;
        self.world2_mode = snap.world2_mode;
        self.flags = HeapPlanFlags::from_bits(snap.flags);
        self.boxed_defs = snap.boxed_defs;
        self.boxed_non_adt_keys = snap.boxed_non_adt_keys;
    }

    /// Single-source-of-truth cache-observable facade projection of this [`HeapPlan`].
    ///
    /// Uses exhaustive struct destructuring (no `..`) so adding any new field to [`HeapPlan`] is a
    /// compile error until classified as cache-observable or explicitly ignored.
    pub fn cache_observable(&self) -> HeapFacadeKey<'_> {
        let Self {
            typed_heap_mode,
            world2_mode,
            flags,
            raw_alloc_reach,
            boxed_defs,
            boxed_non_adt_keys,
            raw_field_projected_defs,
            raw_field_projected_non_adt_keys,
            slot_mutated_boxed_defs,
            smi_u32_fields,
            split_i64_fields,
            packed_arr_vec_types,
            smi_arr_vec_types,
            bare_arr_vec_types,
            unboxed_box_types,
            // Recomputed deterministically per partition (or whole-program under `program_b1_key`)
            // in Stage 2 after Phase O; never populated in Stage 1's `plan.heap`.
            identity_free_array_params: _,
            addr_free_ref_params,
            unsize_vtables,
            std_crate_ids,
            observed_zst_fields,
            ext,
        } = self;
        HeapFacadeKey {
            typed_heap_mode: *typed_heap_mode,
            world2_mode: *world2_mode,
            flags: *flags,
            raw_alloc_reach: *raw_alloc_reach,
            any_boxed: self.any_boxed(),
            boxed_defs,
            boxed_non_adt_keys,
            raw_field_projected_defs,
            raw_field_projected_non_adt_keys,
            slot_mutated_boxed_defs,
            observed_zst_fields,
            packed_arr_vec_types,
            smi_arr_vec_types,
            bare_arr_vec_types,
            unboxed_box_types,
            smi_u32_fields,
            split_i64_fields,
            addr_free_ref_params,
            unsize_vtables,
            std_crate_ids,
            ext: ext.as_deref(),
        }
    }

    /// Computes a deterministic 128-bit digest of every observable field of this [`HeapPlan`]
    /// (including `ext` and `ptr_world`) for daemon-RAM snapshot validation.
    pub(crate) fn content_digest(&self) -> mires_object::jir::hash::Hash128 {
        use std::hash::Hash;

        struct Adapter<'a>(&'a mut Hasher128);
        impl std::hash::Hasher for Adapter<'_> {
            fn write(&mut self, bytes: &[u8]) {
                self.0.write(bytes);
            }
            fn finish(&self) -> u64 {
                0
            }
        }
        fn hash_tracked_defs(set: &TrackedSet<DefinitionId>, h: &mut Hasher128) {
            match set {
                TrackedSet::All => h.write(&[1]),
                TrackedSet::Exact(s) => {
                    h.write(&[0]);
                    h.write(&(s.len() as u64).to_le_bytes());
                    for def in s {
                        h.write(&def.crate_id.to_le_bytes());
                        h.write(&def.local_hash.to_le_bytes());
                    }
                }
            }
        }
        fn hash_tracked_tys(set: &TrackedSet<TypeId>, h: &mut Hasher128) {
            match set {
                TrackedSet::All => h.write(&[1]),
                TrackedSet::Exact(s) => {
                    h.write(&[0]);
                    h.write(&(s.len() as u64).to_le_bytes());
                    for ty in s {
                        h.write(&ty.0.to_le_bytes());
                    }
                }
            }
        }
        fn hash_ty_set(s: &BTreeSet<TypeId>, h: &mut Hasher128) {
            h.write(&(s.len() as u64).to_le_bytes());
            for ty in s {
                h.write(&ty.0.to_le_bytes());
            }
        }
        fn hash_field_set(s: &BTreeSet<(TypeId, u32)>, h: &mut Hasher128) {
            h.write(&(s.len() as u64).to_le_bytes());
            for &(ty, f) in s {
                h.write(&ty.0.to_le_bytes());
                h.write(&f.to_le_bytes());
            }
        }

        let mut h = Hasher128::new();
        h.write(b"mires.heap_plan.content_digest.v1\0");
        let obs = self.cache_observable();
        obs.hash_into(&mut h);
        hash_tracked_defs(obs.boxed_defs, &mut h);
        match obs.boxed_non_adt_keys {
            TrackedSet::All => h.write(&[1]),
            TrackedSet::Exact(s) => {
                h.write(&[0]);
                h.write(&(s.len() as u64).to_le_bytes());
                for k in s {
                    hash_non_adt_box_key(k, &mut h);
                }
            }
        }
        h.write(&(obs.raw_field_projected_defs.len() as u64).to_le_bytes());
        for def in obs.raw_field_projected_defs {
            h.write(&def.crate_id.to_le_bytes());
            h.write(&def.local_hash.to_le_bytes());
        }
        h.write(&(obs.raw_field_projected_non_adt_keys.len() as u64).to_le_bytes());
        for k in obs.raw_field_projected_non_adt_keys {
            hash_non_adt_box_key(k, &mut h);
        }
        h.write(&(obs.slot_mutated_boxed_defs.len() as u64).to_le_bytes());
        for def in obs.slot_mutated_boxed_defs {
            h.write(&def.crate_id.to_le_bytes());
            h.write(&def.local_hash.to_le_bytes());
        }
        match obs.observed_zst_fields {
            TrackedSet::All => h.write(&[1]),
            TrackedSet::Exact(s) => {
                h.write(&[0]);
                h.write(&(s.len() as u64).to_le_bytes());
                for k in s {
                    match *k {
                        ZstKey::Unit => h.write(&[0]),
                        ZstKey::Adt(def) => {
                            h.write(&[1]);
                            h.write(&def.crate_id.to_le_bytes());
                            h.write(&def.local_hash.to_le_bytes());
                        }
                        ZstKey::Array0 => h.write(&[2]),
                        ZstKey::Other => h.write(&[3]),
                    }
                }
            }
        }
        hash_ty_set(obs.packed_arr_vec_types, &mut h);
        hash_ty_set(obs.smi_arr_vec_types, &mut h);
        hash_ty_set(obs.bare_arr_vec_types, &mut h);
        hash_ty_set(obs.unboxed_box_types, &mut h);
        hash_field_set(obs.smi_u32_fields, &mut h);
        hash_field_set(obs.split_i64_fields, &mut h);
        h.write(&(self.identity_free_array_params.len() as u64).to_le_bytes());
        for (name, &mask) in &self.identity_free_array_params {
            h.write(&(name.as_str().len() as u64).to_le_bytes());
            h.write(name.as_str().as_bytes());
            h.write(&mask.to_le_bytes());
        }
        h.write(&(obs.addr_free_ref_params.inner.no_addr_no_ret.len() as u64).to_le_bytes());
        for (name, &mask) in &obs.addr_free_ref_params.inner.no_addr_no_ret {
            h.write(&(name.as_str().len() as u64).to_le_bytes());
            h.write(name.as_str().as_bytes());
            h.write(&mask.to_le_bytes());
        }
        h.write(&(obs.addr_free_ref_params.inner.no_addr_may_ret.len() as u64).to_le_bytes());
        for (name, &mask) in &obs.addr_free_ref_params.inner.no_addr_may_ret {
            h.write(&(name.as_str().len() as u64).to_le_bytes());
            h.write(name.as_str().as_bytes());
            h.write(&mask.to_le_bytes());
        }
        h.write(&(obs.addr_free_ref_params.offset0_only_read.len() as u64).to_le_bytes());
        for (name, &mask) in &obs.addr_free_ref_params.offset0_only_read {
            h.write(&(name.as_str().len() as u64).to_le_bytes());
            h.write(name.as_str().as_bytes());
            h.write(&mask.to_le_bytes());
        }
        h.write(&(obs.addr_free_ref_params.offset0_only_rw.len() as u64).to_le_bytes());
        for (name, &mask) in &obs.addr_free_ref_params.offset0_only_rw {
            h.write(&(name.as_str().len() as u64).to_le_bytes());
            h.write(name.as_str().as_bytes());
            h.write(&mask.to_le_bytes());
        }
        h.write(&(obs.unsize_vtables.len() as u64).to_le_bytes());
        for (&(ty, principal), &mask) in obs.unsize_vtables {
            h.write(&ty.0.to_le_bytes());
            match principal {
                Some(def) => {
                    h.write(&[1]);
                    h.write(&def.crate_id.to_le_bytes());
                    h.write(&def.local_hash.to_le_bytes());
                }
                None => h.write(&[0]),
            }
            h.write(&[mask]);
        }
        h.write(&(obs.std_crate_ids.len() as u64).to_le_bytes());
        for &cid in obs.std_crate_ids {
            h.write(&cid.to_le_bytes());
        }
        match obs.ext {
            None => h.write(&[0]),
            Some(ext) => {
                h.write(&[1, u8::from(ext.isolated_raw_alloc_needs_byte_slice_ref)]);
                hash_tracked_tys(&ext.vec_internally_accessed, &mut h);
                hash_tracked_tys(&ext.vec_from_raw_disqualified, &mut h);
                hash_tracked_tys(&ext.rc_retyped, &mut h);
                hash_tracked_tys(&ext.native_rc.disqualified_pointees, &mut h);
                match &ext.boxed_array_elems {
                    TrackedSet::All => h.write(&[1]),
                    TrackedSet::Exact(s) => {
                        h.write(&[0]);
                        h.write(&(s.len() as u64).to_le_bytes());
                        for &el in s {
                            hash_non_adt_elem_key(el, &mut h);
                        }
                    }
                }
                match &ext.ptr_world {
                    None => h.write(&[0]),
                    Some(pw) => {
                        h.write(&[
                            1,
                            u8::from(pw.u16_pure_world1),
                            u8::from(pw.any_world2_linear),
                        ]);
                        h.write(&pw.opaque_component.0.to_le_bytes());
                        h.write(&(pw.escaped_raw_byte_structs.len() as u64).to_le_bytes());
                        for def in &pw.escaped_raw_byte_structs {
                            h.write(&def.crate_id.to_le_bytes());
                            h.write(&def.local_hash.to_le_bytes());
                        }
                        h.write(&(pw.components.len() as u64).to_le_bytes());
                        for c in &pw.components {
                            c.world.hash(&mut Adapter(&mut h));
                            c.byte_view.hash(&mut Adapter(&mut h));
                            h.write(&[
                                u8::from(c.may_be_raw_alloc),
                                u8::from(c.has_int_to_ptr),
                                u8::from(c.touches_raw_bytes),
                                u8::from(c.scalar_only_raw_alloc),
                            ]);
                        }
                        h.write(&(pw.node_to_component.len() as u64).to_le_bytes());
                        for (node, cid) in &pw.node_to_component {
                            node.hash(&mut Adapter(&mut h));
                            h.write(&cid.0.to_le_bytes());
                        }
                        h.write(&(pw.item_summaries.len() as u64).to_le_bytes());
                        for (id, (arity, c)) in &pw.item_summaries {
                            h.write(&id.definition.crate_id.to_le_bytes());
                            h.write(&id.definition.local_hash.to_le_bytes());
                            h.write(&id.instantiation.to_le_bytes());
                            h.write(&arity.to_le_bytes());
                            c.world.hash(&mut Adapter(&mut h));
                            c.byte_view.hash(&mut Adapter(&mut h));
                            h.write(&[
                                u8::from(c.may_be_raw_alloc),
                                u8::from(c.has_int_to_ptr),
                                u8::from(c.touches_raw_bytes),
                                u8::from(c.scalar_only_raw_alloc),
                            ]);
                        }
                    }
                }
            }
        }
        h.finish()
    }

    /// Whether any reachable non-hook item reaches raw `__rust_alloc*`/`__rust_realloc`/`__rust_dealloc`.
    #[inline]
    pub const fn raw_alloc_reachable(&self) -> bool {
        self.raw_alloc_reach.any()
    }

    /// Whether any reachable non-hook item outside `alloc::rc`/`alloc::sync` reaches raw allocators.
    #[inline]
    pub const fn non_rc_raw_alloc_reachable(&self) -> bool {
        self.raw_alloc_reach.non_rc()
    }

    /// Canonical [`TypedHeapMode`] for this plan.
    #[inline]
    pub const fn typed_heap_mode(&self) -> TypedHeapMode {
        self.typed_heap_mode
    }

    /// Derived Tier-A unregistered typed-heap gate (`self.typed_heap_mode.is_unregistered()`).
    #[inline]
    pub const fn typed_heap_enabled(&self) -> bool {
        self.typed_heap_mode.is_unregistered()
    }

    /// Whether any Tier-A typed-heap mode (`BlkRegistered` or `Unregistered`) is active on this plan.
    #[inline]
    pub const fn has_typed_heap(&self) -> bool {
        self.typed_heap_mode.is_enabled()
    }

    /// Whether full unregistered Tier-A typed heap is active on this plan.
    #[inline]
    pub const fn is_unregistered_typed_heap(&self) -> bool {
        self.typed_heap_mode.is_unregistered()
    }

    /// Whether `_blk`-registered Tier-A typed heap is active on this plan.
    #[inline]
    pub const fn is_blk_registered_typed_heap(&self) -> bool {
        self.typed_heap_mode.is_blk_registered()
    }

    /// Whole-program World-2 linear ArrayBuffer / mixed-region heap mode.
    #[inline]
    pub const fn world2_mode(&self) -> World2Mode {
        self.world2_mode
    }

    /// Whether universal native `{ s, cap }` `String` lowering is active.
    #[inline]
    pub const fn native_string_enabled(&self) -> bool {
        self.flags.has(HeapPlanFlags::NATIVE_STRING)
    }

    /// Whether any reachable code can observe `String::capacity()`.
    #[inline]
    pub const fn string_capacity_observed(&self) -> bool {
        self.flags.has(HeapPlanFlags::STRING_CAPACITY_OBSERVED)
    }

    /// Whether universal flat `Vec<T, Global>` lowering is enabled (subject to per-type [`Self::is_native_vec_ty`]).
    #[inline]
    pub const fn native_vec_enabled(&self) -> bool {
        self.flags.has(HeapPlanFlags::NATIVE_VEC)
    }

    /// Whether universal GC-native `Rc`/`Arc`/`Weak` lowering is enabled globally.
    #[inline]
    pub const fn native_rc_enabled(&self) -> bool {
        self.flags.has(HeapPlanFlags::NATIVE_RC)
    }

    /// Whether `ty` is a global-allocator `Rc<T, Global>` or `Arc<T, Global>` lowered to NativeRc.
    pub fn is_native_rc_ty(&self, table: &TypeTable, ty: TypeId) -> bool {
        if !self.native_rc_enabled() {
            return false;
        }
        let Some(ext) = self.ext() else {
            return false;
        };
        if ext.rc_retyped.contains(&ty) {
            return false;
        }
        let Some(parts) = native_rc::global_rc_or_arc_parts(table, ty) else {
            return false;
        };
        pointee_is_native_rc_eligible(
            table,
            parts.pointee_ty,
            self.fat_str(),
            self.utf16_str_enabled(),
        )
    }

    /// Whether `ty` is a global-allocator `rc::Weak<T, Global>` or `sync::Weak<T, Global>` lowered
    /// to NativeWeak.
    pub fn is_native_weak_ty(&self, table: &TypeTable, ty: TypeId) -> bool {
        if !self.native_rc_enabled() {
            return false;
        }
        let Some(ext) = self.ext() else {
            return false;
        };
        if ext.rc_retyped.contains(&ty) {
            return false;
        }
        let Some(parts) = native_rc::global_weak_parts(table, ty) else {
            return false;
        };
        if !self.std_crate_ids.is_empty() && !self.std_crate_ids.contains(&parts.crate_id) {
            return false;
        }
        pointee_is_native_rc_eligible(
            table,
            parts.pointee_ty,
            self.fat_str(),
            self.utf16_str_enabled(),
        )
    }

    /// Extracts the pointee `T` of a `NativeRc` or `NativeWeak` type (`Rc<T>`, `Arc<T>`, `Weak<T>`).
    pub fn native_rc_or_weak_pointee(&self, table: &TypeTable, ty: TypeId) -> Option<TypeId> {
        if !self.native_rc_enabled() {
            return None;
        }
        let ext = self.ext()?;
        if ext.rc_retyped.contains(&ty) {
            return None;
        }
        let (pointee_ty, _) =
            native_rc::global_rc_or_weak_pointee_and_inner(table, ty, &self.std_crate_ids)?;
        pointee_is_native_rc_eligible(table, pointee_ty, self.fat_str(), self.utf16_str_enabled())
            .then_some(pointee_ty)
    }

    /// Whether `peeled_struct_ty` has any field split by `split_i64_fields`.
    #[inline]
    pub(crate) fn has_split_i64_field(&self, peeled_struct_ty: TypeId) -> bool {
        !self.split_i64_fields.is_empty()
            && self
                .split_i64_fields
                .range((peeled_struct_ty, 0)..=(peeled_struct_ty, u32::MAX))
                .next()
                .is_some()
    }

    /// Whether unpeeled `handle_ty` (`Rc<T>`, `Arc<T>`, or `Weak<T>`) uses intrusive
    /// `{ $rc, $wc, ...fields }` `NativeRc` layout (embedding `$rc` and `$wc` directly onto the
    /// indirect payload struct object with zero `$v` wrapper).
    ///
    /// Fails closed (`false`) when `NativeRc` is disabled, [`HeapPlanExt`] is absent, `handle_ty`
    /// is disqualified, or the payload struct has split `i64`/`u64` fields.
    pub fn is_intrusive_native_rc(&self, table: &TypeTable, handle_ty: TypeId) -> bool {
        if !self.native_rc_enabled() {
            return false;
        }
        let Some(ext) = self.ext() else {
            return false;
        };
        if ext.intrusive_native_rc_types.is_empty()
            || !ext.intrusive_native_rc_types.contains(&handle_ty)
            || ext.rc_retyped.contains(&handle_ty)
        {
            return false;
        }
        let Some(pointee_ty) = self.native_rc_or_weak_pointee(table, handle_ty) else {
            return false;
        };
        let peeled = table.peeled(pointee_ty);
        peeled == pointee_ty
            && ext.intrusive_native_rc_pointees.contains(&peeled)
            && !self.has_split_i64_field(peeled)
    }

    /// Whether `pointee_ty` (payload `T` of a `NativeRc`/`NativeWeak`) uses intrusive
    /// `{ $rc, $wc, ...fields }` layout.
    ///
    /// Fails closed (`false`) when `NativeRc` is disabled, [`HeapPlanExt`] is absent, `pointee_ty`
    /// is transparent-wrapped, or `T` has split `i64`/`u64` fields.
    pub fn is_intrusive_native_rc_pointee(&self, table: &TypeTable, pointee_ty: TypeId) -> bool {
        if !self.native_rc_enabled() {
            return false;
        }
        let Some(ext) = self.ext() else {
            return false;
        };
        if ext.intrusive_native_rc_pointees.is_empty() {
            return false;
        }
        let peeled = table.peeled(pointee_ty);
        peeled == pointee_ty
            && ext.intrusive_native_rc_pointees.contains(&peeled)
            && !self.has_split_i64_field(peeled)
    }

    /// Whether lossless UTF-16 JS-string carrier lowering is active.
    #[inline]
    pub const fn utf16_str_enabled(&self) -> bool {
        self.flags.has(HeapPlanFlags::UTF16_STR)
    }

    /// Whether any reachable non-hook code emits `__rt.retype_rc`.
    #[inline]
    pub const fn rc_retype_reachable(&self) -> bool {
        self.flags.has(HeapPlanFlags::RC_RETYPE_REACHABLE)
    }

    /// Whether `StandardOperation::RcAllocSlice` / `ArcAllocSlice` may lower to unregistered
    /// `{ strong, weak, value: TypedArray }` records (`Unregistered` typed heap with zero
    /// reachable `retype_rc` / `Rc::from_raw` recovery casts).
    #[inline]
    pub const fn rc_alloc_slice_enabled(&self) -> bool {
        self.typed_heap_enabled() && !self.rc_retype_reachable()
    }

    /// Whether whole-program `&str` provenance analysis promoted `&str` to `{ $b, $o, $l }` fat slices.
    #[inline]
    pub const fn fat_str(&self) -> bool {
        self.flags.has(HeapPlanFlags::FAT_STR)
    }

    /// Whether any reachable function forms an escaping raw pointer to a struct/tuple field slot.
    #[inline]
    pub const fn has_escaping_field_slot_ptrs(&self) -> bool {
        self.flags.has(HeapPlanFlags::ESCAPING_FIELD_SLOT_PTRS)
    }

    /// Whether ANY indirect ADT or non-ADT aggregate type in the program can be looked up in `_boxes`.
    #[inline]
    pub fn any_boxed(&self) -> bool {
        !self.boxed_defs.is_empty()
            || !self.boxed_non_adt_keys.is_empty()
            || self
                .ext()
                .is_some_and(|ext| !ext.boxed_array_elems.is_empty())
    }

    /// Tracked set of ADT `DefinitionId`s whose bare JS objects can be looked up in `_boxes`.
    #[inline]
    pub fn boxed_defs(&self) -> &TrackedSet<DefinitionId> {
        &self.boxed_defs
    }

    /// Tracked set of non-ADT structural shapes tracked in `_boxes`.
    #[cfg(test)]
    #[inline]
    pub fn boxed_non_adt_keys(&self) -> &TrackedSet<NonAdtBoxKey> {
        &self.boxed_non_adt_keys
    }

    /// Tracked set of observed ZST field keys requiring container byte-offset preservation.
    #[cfg(test)]
    #[inline]
    pub fn observed_zst_fields(&self) -> &TrackedSet<ZstKey> {
        &self.observed_zst_fields
    }

    /// Internal multi-field struct `(peeled_struct_ty, field_idx)` `u32` Smi fields.
    #[inline]
    pub fn smi_u32_fields(&self) -> &BTreeSet<(TypeId, u32)> {
        &self.smi_u32_fields
    }

    /// Internal struct `(peeled_struct_ty, field_idx)` split `i64`/`u64` fields.
    #[inline]
    pub fn split_i64_fields(&self) -> &BTreeSet<(TypeId, u32)> {
        &self.split_i64_fields
    }

    /// Global non-ZST, non-TypedArray `Vec<T, Global>` types using dense `PACKED_ELEMENTS` JS Arrays.
    #[inline]
    pub fn packed_arr_vec_types(&self) -> &BTreeSet<TypeId> {
        &self.packed_arr_vec_types
    }

    /// Global `Vec<i32, Global>` / `Vec<u32, Global>` types promoted to dense `PACKED_SMI` JS Arrays.
    #[inline]
    pub fn smi_arr_vec_types(&self) -> &BTreeSet<TypeId> {
        &self.smi_arr_vec_types
    }

    /// Strict fail-closed subset of `packed_arr_vec_types ∪ smi_arr_vec_types` lowered directly
    /// to bare JS `Array`s (`arr`) without a `{ buf, len }` wrapper.
    #[cfg(test)]
    #[inline]
    pub fn bare_arr_vec_types(&self) -> &BTreeSet<TypeId> {
        &self.bare_arr_vec_types
    }

    /// Unpeeled `Box<T, Global>` types lowered as bare `T` (`Option<Box<T>>` -> `T | null`).
    #[inline]
    pub fn unboxed_box_types(&self) -> &BTreeSet<TypeId> {
        &self.unboxed_box_types
    }

    /// Per-function bitmask (bits `0..64`) of identity-free array parameters.
    #[inline]
    pub fn identity_free_array_params(&self) -> &BTreeMap<JsName, u64> {
        &self.identity_free_array_params
    }

    /// Inter-procedural address-free and offset-0-only reference/pointer parameter summaries.
    #[inline]
    pub fn addr_free_ref_params(&self) -> &AddrFreeRefParams {
        &self.addr_free_ref_params
    }

    /// Discovered stdlib (`core`/`alloc`/`std`) crate IDs for `core::fmt::rt::ArgumentType`.
    #[inline]
    pub fn std_crate_ids(&self) -> &BTreeSet<u64> {
        &self.std_crate_ids
    }

    /// True iff every method in the concrete vtable for `(concrete | peeled, Some(principal))`
    /// is proven `NoAddrNoRet` on `param 0` (`is_deep == false`) or `DEEP_PARAM0_SLOT`
    /// (`is_deep == true`).
    #[inline]
    pub(crate) fn lookup_unsize(
        &self,
        concrete: TypeId,
        peeled: TypeId,
        principal: DefinitionId,
        is_deep: bool,
    ) -> bool {
        let bit = if is_deep {
            addr_free::UNSIZE_VTABLE_DEEP_BIT
        } else {
            addr_free::UNSIZE_VTABLE_DIRECT_BIT
        };
        if let Some(&mask) = self.unsize_vtables.get(&(concrete, Some(principal))) {
            return (mask & bit) != 0;
        }
        if peeled != concrete {
            if let Some(&mask) = self.unsize_vtables.get(&(peeled, Some(principal))) {
                return (mask & bit) != 0;
            }
        }
        false
    }

    /// Whether closed-world CHA proved every reachable concrete vtable for `dyn` trait `principal`
    /// has zero observable drop side effects under this plan. Fails closed (`false`) when
    /// [`HeapPlanExt`] is absent or `principal` was not proven drop-free.
    #[inline]
    pub fn is_noop_drop_dyn_principal(&self, principal: DefinitionId) -> bool {
        self.ext()
            .is_some_and(|ext| ext.noop_drop_dyn_principals.contains(&principal))
    }

    /// Whether closed-world CHA proved every reachable concrete implementor of the specific
    /// monomorphized trait object `dyn_ty` (or its bare principal `DefinitionId`) has zero
    /// observable drop side effects under this plan. Fails closed (`false`) when [`HeapPlanExt`]
    /// is absent or `dyn_ty` was not proven drop-free.
    #[inline]
    pub fn is_noop_drop_dyn_ty(&self, table: &TypeTable, dyn_ty: TypeId) -> bool {
        let Some(ext) = self.ext() else {
            return false;
        };
        let peeled = table.peeled(dyn_ty);
        if ext.noop_drop_dyn_tys.contains(&peeled) {
            return true;
        }
        matches!(
            table.get(peeled).map(|d| &d.kind),
            Some(TypeKind::Dynamic {
                principal: Some(key),
                ..
            }) if self.is_noop_drop_dyn_principal(key.def)
        )
    }

    fn clear_noop_drop_dyn_principals(&mut self) {
        if let Some(ext) = self.ext.as_mut() {
            if !ext.noop_drop_dyn_principals.is_empty() || !ext.noop_drop_dyn_tys.is_empty() {
                let ext = Arc::make_mut(ext);
                ext.noop_drop_dyn_principals.clear();
                ext.noop_drop_dyn_tys.clear();
            }
        }
    }

    /// Enables or disables lossless UTF-16 JS-string carrier lowering.
    #[inline]
    pub fn set_utf16_str_enabled(&mut self, enabled: bool) {
        self.flags.set_to(HeapPlanFlags::UTF16_STR, enabled);
    }

    /// Disables lossless UTF-16 JS-string carrier lowering.
    #[inline]
    pub fn disable_utf16_str(&mut self) {
        self.flags.set_to(HeapPlanFlags::UTF16_STR, false);
    }

    /// Clamps `(native_string_enabled, native_vec_enabled)` to pre-`repr.bodies` locked modes.
    #[inline]
    pub fn clamp_native_container_modes(&mut self, allow_string: bool, allow_vec: bool) {
        if !allow_string {
            self.flags.set_to(HeapPlanFlags::NATIVE_STRING, false);
            self.clear_noop_drop_dyn_principals();
        }
        if !allow_vec {
            self.flags.set_to(HeapPlanFlags::NATIVE_VEC, false);
            self.clear_noop_drop_dyn_principals();
        }
    }

    /// Disables universal native `String` lowering (e.g. when a fat-str bridge fails closed).
    #[inline]
    pub fn disable_native_string(&mut self) {
        self.flags.set_to(HeapPlanFlags::NATIVE_STRING, false);
        self.clear_noop_drop_dyn_principals();
    }

    /// Returns a copy with `native_vec_enabled` disabled (for non-RC raw-alloc drop queries).
    #[inline]
    pub fn without_native_vec(&self) -> Self {
        let mut copy = self.clone();
        copy.flags.set_to(HeapPlanFlags::NATIVE_VEC, false);
        copy.clear_noop_drop_dyn_principals();
        copy
    }

    /// Returns a copy with both Tier-A typed heap and native `Vec`/`Rc` disabled (used when Stage 1
    /// exact isolation defers drop pruning to whole-program post-O refresh).
    #[inline]
    pub fn without_typed_heap_or_native_vec(&self) -> Self {
        let mut copy = self.clone();
        copy.flags.set_to(HeapPlanFlags::NATIVE_VEC, false);
        copy.flags.set_to(HeapPlanFlags::NATIVE_RC, false);
        copy.typed_heap_mode = TypedHeapMode::Off;
        copy.clear_noop_drop_dyn_principals();
        copy
    }

    /// Updates the whole-program `fat_str` mode flag.
    #[inline]
    pub fn set_fat_str(&mut self, fat_str: bool) {
        self.flags.set_to(HeapPlanFlags::FAT_STR, fat_str);
        if fat_str {
            self.clear_noop_drop_dyn_principals();
        }
    }

    /// Replaces the post-SSA filtered `smi_u32_fields` set.
    #[inline]
    pub fn set_smi_u32_fields(&mut self, fields: BTreeSet<(TypeId, u32)>) {
        self.smi_u32_fields = fields;
    }

    /// Replaces the post-SSA filtered `split_i64_fields` set.
    #[inline]
    pub fn set_split_i64_fields(&mut self, fields: BTreeSet<(TypeId, u32)>) {
        self.split_i64_fields = fields;
    }

    /// Replaces the per-function `identity_free_array_params` map.
    #[inline]
    pub fn set_identity_free_array_params(&mut self, params: BTreeMap<JsName, u64>) {
        self.identity_free_array_params = params;
    }

    /// Whether taking `&` or `&raw` of a zero-sized field of type `ty` inside a bare indirect
    /// aggregate must box its enclosing container (`__rt.box`) and preserve its byte offset.
    pub fn zst_field_needs_addr(&self, table: &TypeTable, ty: TypeId) -> bool {
        if matches!(
            table.get(table.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Array { element, length: 0 }) if !table.is_zst(*element)
        ) {
            return true;
        }
        self.observed_zst_fields.contains(&zst_key_of(table, ty))
    }

    /// Whether storing a value of indirect type `ty` into a slot must register it in `_boxes`.
    pub fn needs_box_tracking(&self, table: &TypeTable, ty: TypeId) -> bool {
        if !self.any_boxed() {
            return false;
        }
        // Bare `NativeVec` values lower directly to raw JS `Array`s whose moves share the array
        // handle without deep-cloning; they are already proven unboxed/address-unobserved by
        // `bare_arr_vec_types` and must never enter `_boxes` (where `__rt.overwrite` on an
        // enclosing struct such as `HashMap` would mutate the moved-out array in place).
        if self.is_bare_arr_vec(table, ty) {
            return false;
        }
        let peeled = table.peeled(ty);
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt { def, .. }) => self.boxed_defs.contains(def),
            Some(TypeKind::Array { .. }) => false,
            _ => non_adt_box_key(table, peeled)
                .is_none_or(|key| self.boxed_non_adt_keys.contains(&key)),
        }
    }

    /// Whether projecting an indirect field/element of type `ty` must record parent-slot metadata
    /// in `_boxes` (`__rt._track_field` / `__rt._track_elem`). Returns `false` only when neither
    /// `ty` nor any by-value sub-object inside `ty` can ever have its `_boxes` entry consulted.
    pub fn ty_needs_field_box_tracking(&self, table: &TypeTable, ty: TypeId) -> bool {
        if !self.any_boxed() {
            return false;
        }
        let mut seen = BTreeSet::new();
        let mut stack = vec![ty];
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            let peeled = table.peeled(cur);
            if table.unsized_tail(peeled).is_some() {
                return true;
            }
            let cur_desc = table.get(cur);
            let Some(peeled_desc) = table.get(peeled) else {
                return true;
            };
            if table.is_zst(peeled)
                && !matches!(
                    peeled_desc.kind,
                    TypeKind::Opaque | TypeKind::Foreign(_) | TypeKind::Dynamic { .. }
                )
            {
                continue;
            }
            // Bare `NativeVec` fields (`Vec<T>` lowered to a bare JS `Array`) are proven unboxed
            // per `TypeId` and moved by handle without deep cloning; skip before the unparameterized
            // `boxed_defs` check so boxing an unrelated `Vec<U>` cannot register a bare `Vec<T>`
            // in `_boxes` and cause `__rt.overwrite` to mutate moved-out storage in place.
            if self.is_bare_arr_vec(table, cur) {
                continue;
            }
            // Only indirect slot-pointee types can ever have a `_boxes` entry or require
            // parent-slot `_track_field` / `_track_elem` metadata on themselves (lockstep with
            // `boxes::BoxedSet::record`). Checking unparameterized `DefinitionId` on direct,
            // niche-specialized, or transparent monomorphizations (e.g. `NullNiche Option<Rc<T>>`,
            // `Option<Box<T>>`, `SentinelNiche Option<u32>`, `Cell<u32>`, `Box<T, Global>`)
            // would falsely taint unrelated wrappers whenever another indirect instantiation of
            // the same generic ADT (`Option<BigStruct>`, `Box<T, CustomAlloc>`) is boxed.
            let is_slot_indirect =
                table.is_indirect(peeled) && value::is_slot_pointee(table, peeled);
            if is_slot_indirect {
                if let Some(TypeKind::Adt { def, .. }) = cur_desc.map(|d| &d.kind) {
                    if self.boxed_defs.contains(def) || self.raw_field_projected_defs.contains(def)
                    {
                        return true;
                    }
                }
                if let TypeKind::Adt { def, .. } = &peeled_desc.kind {
                    if self.boxed_defs.contains(def) || self.raw_field_projected_defs.contains(def)
                    {
                        return true;
                    }
                }
            }
            let bk = cur_desc.map_or(peeled_desc.boundary_kind(), |d| d.boundary_kind());
            let cand = cur_desc.map_or(peeled_desc.candidate(), |d| d.candidate());
            // `Box<T, A>` owns an independent heap allocation for `T`, never an inline sub-object
            // of the enclosing struct (including when `Box<T, Global>` peels to `*const T` or is
            // unboxed). Check before `peeled_desc` because `Box<T, Global>` peels to `RawPointer`.
            // For custom allocators `A`, retain the allocator field `args[1]`.
            if cand == RepresentationCandidate::Box {
                let alloc = cur_desc.map_or(peeled_desc.allocator(), |d| d.allocator());
                if alloc == AllocatorIdentity::Global {
                    continue;
                }
                let args = cur_desc
                    .and_then(|d| match &d.kind {
                        TypeKind::Adt { args, .. } => Some(args),
                        _ => None,
                    })
                    .or(match &peeled_desc.kind {
                        TypeKind::Adt { args, .. } => Some(args),
                        _ => None,
                    });
                let Some(args) = args else {
                    return true;
                };
                if let Some(&alloc_ty) = args.get(1) {
                    stack.push(alloc_ty);
                    continue;
                }
                return true;
            }
            if self.is_native_rc_ty(table, cur) || self.is_native_weak_ty(table, cur) {
                continue;
            }
            match &peeled_desc.kind {
                TypeKind::Adt {
                    kind: AdtKind::Opaque,
                    ..
                } => return true,
                TypeKind::Adt { def, args, .. } => {
                    if is_slot_indirect
                        && (self.boxed_defs.contains(def)
                            || self.raw_field_projected_defs.contains(def))
                    {
                        return true;
                    }
                    // Skip internal Rust storage fields of native JS containers (`Map`/`Set`/
                    // `BTreeMap`/`String`/`Vec`): those private backing fields (`Vec`s / `RawVec`
                    // / `BTree` `Root`) are never exposed as JS sub-objects, and calling
                    // `_track_field` on a native JS `Map`/`Set` pollutes its hidden class with an
                    // own Symbol property. Retain public `BuildHasher` / custom allocator type
                    // args in case an uncommitted container's `hasher()`/`allocator()` is boxed.
                    if matches!(bk, BoundaryKind::HostHashMap | BoundaryKind::HostHashSet)
                        || (cand == RepresentationCandidate::String && self.native_string_enabled())
                        || (cand == RepresentationCandidate::Vec
                            && self.is_native_vec_ty(table, cur))
                    {
                        continue;
                    }
                    if matches!(bk, BoundaryKind::StdHashMap | BoundaryKind::BTreeMap)
                        || cand == RepresentationCandidate::BTreeMap
                    {
                        if let Some(&extra_ty) = args.get(2) {
                            stack.push(extra_ty);
                        }
                        continue;
                    }
                    if matches!(bk, BoundaryKind::StdHashSet | BoundaryKind::BTreeSet) {
                        if let Some(&extra_ty) = args.get(1) {
                            stack.push(extra_ty);
                        }
                        continue;
                    }
                    // When `RefCell<T>` itself is neither boxed nor raw-field-projected, its
                    // private `BorrowFlagCell` borrow counter never consults `_boxes` or exposes
                    // field addresses; only its payload `T` can contain tracked sub-objects.
                    if cand == RepresentationCandidate::RefCell {
                        let Some(&payload_ty) = args.first() else {
                            return true;
                        };
                        stack.push(payload_ty);
                        continue;
                    }
                }
                TypeKind::Array { element, .. } => {
                    if !table.is_zst(*element) {
                        let elem_key = non_adt_elem_key(table, *element);
                        let array_key_boxed = non_adt_box_key(table, peeled).is_none_or(|key| {
                            self.boxed_non_adt_keys.contains(&key)
                                || self.raw_field_projected_non_adt_keys.contains(&key)
                        });
                        if self
                            .ext()
                            .is_none_or(|ext| ext.boxed_array_elems.contains(&elem_key))
                            || array_key_boxed
                        {
                            return true;
                        }
                    }
                }
                TypeKind::Tuple(_)
                | TypeKind::Closure { .. }
                | TypeKind::Coroutine(_)
                | TypeKind::CoroutineClosure { .. }
                    if non_adt_box_key(table, peeled).is_none_or(|key| {
                        self.boxed_non_adt_keys.contains(&key)
                            || self.raw_field_projected_non_adt_keys.contains(&key)
                    }) =>
                {
                    return true;
                }
                TypeKind::Str => {
                    if self.fat_str() {
                        return true;
                    }
                    continue;
                }
                TypeKind::Slice(element) => {
                    if !table.is_zst(*element)
                        && self.ext().is_none_or(|ext| {
                            ext.boxed_array_elems
                                .contains(&non_adt_elem_key(table, *element))
                        })
                    {
                        return true;
                    }
                }
                TypeKind::Dynamic { .. } | TypeKind::Opaque | TypeKind::Foreign(_) => return true,
                _ => {}
            }
            let Some(desc) = cur_desc else {
                continue;
            };
            match &desc.kind {
                TypeKind::Tuple(elements) => {
                    stack.extend(elements.iter().rev().copied());
                }
                TypeKind::Array { element, .. }
                | TypeKind::Slice(element)
                | TypeKind::Pattern(element) => stack.push(*element),
                TypeKind::Adt { kind, .. } => match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        stack.extend(fields.iter().rev().map(|f| f.ty));
                    }
                    AdtKind::Enum { variants, .. } => {
                        for variant in variants.iter().rev() {
                            stack.extend(variant.fields.iter().rev().map(|f| f.ty));
                        }
                    }
                    AdtKind::Opaque => {}
                },
                TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                    stack.extend(upvars.iter().rev().copied());
                }
                TypeKind::Coroutine(coro) => {
                    stack.extend(coro.saved_locals.iter().rev().map(|s| s.ty));
                    stack.extend(coro.upvars.iter().rev().copied());
                }
                _ => {}
            }
        }
        false
    }

    /// Whether whole-element slot writes to `ty` must overwrite the existing JS object in place
    /// via `_put` because a raw pointer to one of its non-transparent fields/elements was taken
    /// or a boxed wrapper for `ty` may be overwritten via a slot/reference write.
    pub fn needs_in_place_overwrite(&self, table: &TypeTable, ty: TypeId) -> bool {
        if self.raw_field_projected_defs.is_empty()
            && self.slot_mutated_boxed_defs.is_empty()
            && self.raw_field_projected_non_adt_keys.is_empty()
        {
            return false;
        }
        let peeled = table.peeled(ty);
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt { def, .. }) => {
                self.raw_field_projected_defs.contains(def)
                    || self.slot_mutated_boxed_defs.contains(def)
            }
            Some(TypeKind::Array { .. }) => false,
            _ => non_adt_box_key(table, peeled)
                .is_none_or(|key| self.raw_field_projected_non_adt_keys.contains(&key)),
        }
    }

    #[inline]
    pub(crate) fn ext(&self) -> Option<&HeapPlanExt> {
        self.ext.as_deref()
    }

    pub(crate) fn set_ext(&mut self, ext: HeapPlanExt) {
        self.ext = Some(Arc::new(ext));
    }

    pub(crate) fn set_ptr_world(&mut self, plan: PtrWorldPlan) {
        let mut ext = self.ext.as_deref().cloned().unwrap_or_default();
        ext.ptr_world = Some(plan);
        self.ext = Some(Arc::new(ext));
    }

    /// Copies the solved address-free, unsize-vtable, offset-0-only, and std-crate maps from
    /// `other` without clobbering `self`'s attached [`HeapPlanExt`].
    pub fn copy_addr_free_maps_from(&mut self, other: &HeapPlan) {
        self.addr_free_ref_params = other.addr_free_ref_params.clone();
        self.unsize_vtables = other.unsize_vtables.clone();
        self.std_crate_ids = other.std_crate_ids.clone();
    }

    /// Combined tracked set of disqualified `Vec<T, Global>` types (`vec_internally_accessed` ∪
    /// `vec_from_raw_disqualified`), failing closed to [`TrackedSet::All`] when [`HeapPlanExt`]
    /// is absent.
    pub(crate) fn disqualified_vecs(&self) -> TrackedSet<TypeId> {
        let Some(ext) = self.ext() else {
            return TrackedSet::All;
        };
        let mut combined = ext.vec_internally_accessed.clone();
        combined.union_with(&ext.vec_from_raw_disqualified);
        combined
    }

    /// Per-`TypeId` `NativeVec` gate: `true` only when `native_vec_enabled` is active, extended
    /// per-type facts are present, and `vec_ty` (peeled `Vec<T, Global>`) is neither internally
    /// accessed nor disqualified by a raw-alloc `Vec::from_raw_parts` call.
    ///
    /// Fails closed (`false`) whenever [`HeapPlanExt`] is absent.
    pub fn is_native_vec_ty(&self, table: &TypeTable, vec_ty: TypeId) -> bool {
        if !self.native_vec_enabled() {
            return false;
        }
        let Some(ext) = self.ext() else {
            return false;
        };
        let peeled = table.peeled(vec_ty);
        !ext.vec_internally_accessed.contains(&peeled)
            && !ext.vec_from_raw_disqualified.contains(&peeled)
    }

    /// Whether any specific `Vec<T, Global>` type may be disqualified while `native_vec_enabled`
    /// stays active for other `Vec` types. Fails closed (`true`) when [`HeapPlanExt`] is absent.
    #[inline]
    pub fn has_disqualified_vecs(&self) -> bool {
        self.ext().is_none_or(|e| {
            !e.vec_internally_accessed.is_empty() || !e.vec_from_raw_disqualified.is_empty()
        })
    }

    /// Whether `native_vec_enabled()` is active AND zero `Vec<T, Global>` types were per-type
    /// disqualified (for whole-program gates that do not inspect a specific `Vec` `TypeId`).
    #[inline]
    pub fn all_global_vecs_are_native(&self) -> bool {
        self.native_vec_enabled() && !self.has_disqualified_vecs()
    }

    /// Resolves the authoritative [`crate::plan::vec_repr::VecTier`] for `vec_ty` (peeling
    /// transparent wrappers) under this heap plan and optional [`crate::plan::soa_vec::SoaPlan`].
    #[inline]
    pub fn vec_tier<'a>(
        &self,
        table: &TypeTable,
        soa: Option<&'a crate::plan::soa_vec::SoaPlan>,
        vec_ty: TypeId,
    ) -> crate::plan::vec_repr::VecTier<'a> {
        crate::plan::vec_repr::VecTier::resolve(table, self, soa, vec_ty)
    }

    /// Whether any `Vec<T, Global>` failed Tier-A-only `from_raw_parts` verification (requiring
    /// `TypedDealloc`/`TypedRealloc` to check `_blk` ownership dynamically). Fails closed (`true`)
    /// when [`HeapPlanExt`] is absent.
    #[inline]
    pub fn has_vec_from_raw_disqualified(&self) -> bool {
        self.ext()
            .is_none_or(|e| !e.vec_from_raw_disqualified.is_empty())
    }

    /// Per-`TypeId` `Rc<[T]>`/`Arc<[T]>` retype gate (`pointee_ty` is peeled `RcInner<[T]>` or
    /// leaf `[T]`/`str`). Fails closed (`true`) when [`HeapPlanExt`] is absent.
    #[inline]
    pub fn is_rc_retyped(&self, pointee_ty: TypeId) -> bool {
        self.ext()
            .is_none_or(|e| e.rc_retyped.contains(&pointee_ty))
    }

    /// Whether non-RC raw allocations were isolated under `!byte_views.raw_byte_derefs()`,
    /// requiring `byte_slice_ref` / `read_array` guards on raw-allocating components.
    ///
    /// Fails closed to `self.typed_heap_enabled()` when [`HeapPlanExt`] is absent (so unregistered
    /// Tier-A plans without extended facts keep raw-alloc guards while `Off`/`DEFAULT_HEAP_PLAN`
    /// does not falsely claim isolated raw allocations).
    #[inline]
    pub fn isolated_raw_alloc_needs_byte_slice_ref(&self) -> bool {
        self.ext().map_or(self.typed_heap_enabled(), |e| {
            e.isolated_raw_alloc_needs_byte_slice_ref
        })
    }

    /// Whole-program solved per-component pointer-world plan, if computed.
    #[inline]
    pub fn ptr_world(&self) -> Option<&PtrWorldPlan> {
        self.ext().and_then(|e| e.ptr_world.as_ref())
    }

    /// Component-scoped non-RC raw-allocation isolation query for `ty`: returns `true` when
    /// either no non-RC raw allocations are reachable globally OR [`PtrWorldPlan`] proves `ty`
    /// is isolated from all raw-alloc, World-2, raw-byte, and opaque components.
    pub fn type_is_free_of_non_rc_raw_alloc(&self, table: &TypeTable, ty: TypeId) -> bool {
        if !self.non_rc_raw_alloc_reachable() {
            return true;
        }
        self.ptr_world()
            .is_some_and(|pw| pw.type_is_free_of_raw_alloc(table, ty))
    }

    /// Component-scoped raw-allocation isolation query for `u16` / `[u16]` / `Vec<u16>`: returns
    /// `true` when either no raw allocations are reachable globally OR [`PtrWorldPlan`] proves
    /// every `u16`-touching component is pure `World1Managed` + `ProxyFreeElideScalar`.
    #[inline]
    pub fn u16_is_free_of_raw_alloc(&self) -> bool {
        if !self.raw_alloc_reachable() {
            return true;
        }
        self.ptr_world()
            .is_some_and(PtrWorldPlan::u16_component_is_pure_world1)
    }

    /// Per-type `_boxes` tracking predicate covering ADTs, non-ADT aggregates, arrays, and
    /// `PodFlat` structs/tuples. Fails closed (`true`) on indirect types when [`HeapPlanExt`] is
    /// absent.
    pub fn ty_needs_box_tracking(&self, table: &TypeTable, ty: TypeId) -> bool {
        let peeled = table.peeled(ty);
        if !table.is_indirect(peeled) {
            return false;
        }
        if !self.any_boxed() {
            let Some(ext) = self.ext() else {
                return true;
            };
            if ext.boxed_array_elems.is_empty() {
                return false;
            }
        }
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Array { element, .. }) => {
                let arr_boxed = self.ext().is_none_or(|ext| {
                    ext.boxed_array_elems
                        .contains(&non_adt_elem_key(table, *element))
                });
                arr_boxed || self.ty_needs_box_tracking(table, *element)
            }
            _ => {
                if self.needs_box_tracking(table, peeled) {
                    return true;
                }
                self.ext().is_none_or(|ext| {
                    ext.boxed_array_elems
                        .contains(&non_adt_elem_key(table, peeled))
                })
            }
        }
    }

    /// Whether `vec_ty` (a non-ZST `Vec<T, Global>`) is proven safe for dense `PACKED_ELEMENTS`
    /// or `PACKED_SMI_ELEMENTS` JS Array storage (`v.buf.length === v.len`, push via
    /// `v.buf.push(x)`, pop via `v.buf.pop()`).
    pub fn is_packed_arr_vec(&self, table: &TypeTable, vec_ty: TypeId) -> bool {
        let peeled = table.peeled(vec_ty);
        self.is_native_vec_ty(table, vec_ty)
            && (self.packed_arr_vec_types.contains(&peeled)
                || self.smi_arr_vec_types.contains(&peeled))
    }

    /// Whether `vec_ty` (`Vec<i32, Global>` or `Vec<u32, Global>`) is promoted to a dense
    /// `PACKED_SMI` JS `Array` instead of an `Int32Array` / `Uint32Array`.
    pub fn is_smi_arr_vec(&self, table: &TypeTable, vec_ty: TypeId) -> bool {
        self.is_native_vec_ty(table, vec_ty)
            && self.smi_arr_vec_types.contains(&table.peeled(vec_ty))
    }

    /// Whether `vec_ty` (a `packed_arr_vec_types` or `smi_arr_vec_types` `Vec<T, Global>`) has its
    /// `{ buf, len }` JS object wrapper erased completely to a bare JS `Array` (`arr`).
    pub fn is_bare_arr_vec(&self, table: &TypeTable, vec_ty: TypeId) -> bool {
        let peeled = table.peeled(vec_ty);
        self.is_packed_arr_vec(table, vec_ty) && self.bare_arr_vec_types.contains(&peeled)
    }

    /// Whether unpeeled `ty` (`Box<T, Global>`) is represented as bare `T` without a 1-element
    /// `{ $b: [val], $o: 0 }` slot wrapper.
    ///
    /// Matches **unpeeled** `ty` (never `table.peeled(ty)`) so raw pointers, `NonNull<T>`, and
    /// `Unique<T>` sharing the same peeled pointer type are never conflated.
    #[inline]
    pub fn is_unboxed_box_ty(&self, table: &TypeTable, ty: TypeId) -> bool {
        self.typed_heap_mode.is_unregistered()
            && !self.unboxed_box_types.is_empty()
            && self.unboxed_box_types.contains(&ty)
            && is_global_box_ty(table, ty)
    }

    /// Whether any Tier-A native heap/string/vec/rc lowering mode is enabled.
    pub(crate) fn any_native_enabled(&self) -> bool {
        self.has_typed_heap()
            || self.native_string_enabled()
            || self.native_vec_enabled()
            || self.native_rc_enabled()
    }

    /// Whether `item` is a no-op `String` or `Vec<T, Global>` drop glue bypassed under this plan.
    pub(crate) fn skips_drop_glue(&self, item: Option<&LinkItem>) -> bool {
        if self.native_string_enabled() && is_string_drop_glue(item) {
            return true;
        }
        if self.native_vec_enabled() {
            if let Some(item) = item {
                if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
                    if let Some(interns) = item.jir.interns() {
                        let table = &interns.types;
                        return is_direct_global_vec_ty(table, ty)
                            && self.is_native_vec_ty(table, ty)
                            && !ty_effectively_needs_drop_for_heap(
                                table,
                                ty,
                                self,
                                &BTreeSet::new(),
                            );
                    }
                }
            }
        }
        false
    }

    /// Whether any global `Rc<T>` / `Arc<T>` / `Weak<T>` for `pointee_ty` (anywhere in the
    /// program, including sibling CGUs) was disqualified from `NativeRc`.
    pub fn is_native_rc_pointee_disqualified(&self, table: &TypeTable, pointee_ty: TypeId) -> bool {
        if !self.native_rc_enabled() {
            return true;
        }
        let Some(ext) = self.ext() else {
            return true;
        };
        let peeled_pt = table.peeled(pointee_ty);
        if ext.native_rc.disqualified_pointees.contains(&pointee_ty)
            || ext.native_rc.disqualified_pointees.contains(&peeled_pt)
        {
            return true;
        }
        if ext.rc_retyped.is_all() {
            return true;
        }
        let Some(exact) = ext.rc_retyped.exact() else {
            return true;
        };
        if exact.is_empty() {
            return false;
        }
        for desc in table.iter() {
            if !exact.contains(&desc.id) {
                continue;
            }
            if let Some((pt, _)) =
                native_rc::global_rc_or_weak_pointee_and_inner(table, desc.id, &self.std_crate_ids)
            {
                if pt == pointee_ty || table.peeled(pt) == peeled_pt {
                    return true;
                }
            }
        }
        false
    }

    /// Whether a `NativeRc*`/`NativeWeak*` hook call target is intercepted under this plan.
    pub(crate) fn is_native_rc_hook_target_active(
        &self,
        table: &TypeTable,
        target: NativeRcHookTarget,
    ) -> bool {
        let Some(ext) = self.ext() else {
            return false;
        };
        if let NativeRcHookTarget::Pointee(pt) = target {
            if self.is_native_rc_pointee_disqualified(table, pt) {
                return false;
            }
        }
        hook_target_is_native_rc(
            table,
            target,
            self.fat_str(),
            self.utf16_str_enabled(),
            &self.std_crate_ids,
            ext.rc_retyped.exact(),
        )
    }

    /// Whether `item` is a hook or no-op drop glue bypassed under this plan's enabled modes.
    pub(crate) fn skips_hook(&self, item: Option<&LinkItem>) -> bool {
        let policy = InterceptedOpPolicy::from_heap(self, self.fat_str());
        if let Some(op) = item_std_op(item) {
            if policy.is_dead_hook_item(op) {
                if crate::analysis::ptr_world::is_vec_op_for_heap(op) {
                    if let Some(vty) = vec_item_ty(item) {
                        if let Some(interns) = item.and_then(|i| i.jir.interns()) {
                            return self.is_native_vec_ty(&interns.types, vty);
                        }
                    }
                    return !self.has_disqualified_vecs();
                }
                if op.is_native_rc_or_weak() {
                    let Some((_, target)) = classify_native_rc_hook_item(item) else {
                        return false;
                    };
                    let Some(interns) = item.and_then(|i| i.jir.interns()) else {
                        return false;
                    };
                    return self.is_native_rc_hook_target_active(&interns.types, target);
                }
                if matches!(
                    op,
                    StandardOperation::RcAllocSlice | StandardOperation::ArcAllocSlice
                ) {
                    if let Some((rc_inner, tail_leaf)) = rc_alloc_slice_item_tys(item) {
                        return !self.is_rc_retyped(rc_inner)
                            && tail_leaf.is_none_or(|t| !self.is_rc_retyped(t));
                    }
                    return !self.rc_retype_reachable();
                }
                return true;
            }
        }
        self.skips_drop_glue(item)
    }
}

#[cfg(test)]
impl HeapPlan {
    /// Clean Tier-A `Unregistered` test plan with native `String`/`Vec`, zero raw allocs, zero
    /// `_boxes` tracking, and empty extended disqualifications (`Some(HeapPlanExt::default())`).
    pub fn test_unregistered() -> Self {
        Self {
            typed_heap_mode: TypedHeapMode::Unregistered,
            world2_mode: World2Mode::Off,
            flags: HeapPlanFlags::from_bits(
                HeapPlanFlags::NATIVE_STRING | HeapPlanFlags::NATIVE_VEC | HeapPlanFlags::NATIVE_RC,
            ),
            raw_alloc_reach: RawAllocReach::None,
            boxed_defs: TrackedSet::empty(),
            boxed_non_adt_keys: TrackedSet::empty(),
            raw_field_projected_defs: BTreeSet::new(),
            raw_field_projected_non_adt_keys: BTreeSet::new(),
            slot_mutated_boxed_defs: BTreeSet::new(),
            smi_u32_fields: BTreeSet::new(),
            split_i64_fields: BTreeSet::new(),
            packed_arr_vec_types: BTreeSet::new(),
            smi_arr_vec_types: BTreeSet::new(),
            bare_arr_vec_types: BTreeSet::new(),
            unboxed_box_types: BTreeSet::new(),
            identity_free_array_params: BTreeMap::new(),
            addr_free_ref_params: AddrFreeRefParams::empty(),
            unsize_vtables: BTreeMap::new(),
            std_crate_ids: BTreeSet::new(),
            observed_zst_fields: TrackedSet::empty(),
            ext: Some(Arc::new(HeapPlanExt::default())),
        }
    }

    fn ensure_test_ext(&mut self) -> &mut HeapPlanExt {
        let default_arrays_boxed = self.boxed_defs.is_all() || self.boxed_non_adt_keys.is_all();
        let rc_retyped = if self.rc_retype_reachable() {
            TrackedSet::all()
        } else {
            TrackedSet::empty()
        };
        let arc = self.ext.get_or_insert_with(|| {
            Arc::new(HeapPlanExt {
                boxed_array_elems: if default_arrays_boxed {
                    TrackedSet::all()
                } else {
                    TrackedSet::empty()
                },
                rc_retyped,
                ..HeapPlanExt::default()
            })
        });
        Arc::make_mut(arc)
    }

    pub fn with_typed_heap_mode(mut self, mode: TypedHeapMode) -> Self {
        self.typed_heap_mode = mode;
        if mode.is_enabled() {
            self.ensure_test_ext();
        }
        self
    }

    pub fn with_world2_mode(mut self, mode: World2Mode) -> Self {
        self.world2_mode = mode;
        self
    }

    pub fn with_native_string(mut self, enabled: bool) -> Self {
        self.flags.set_to(HeapPlanFlags::NATIVE_STRING, enabled);
        self
    }

    pub fn with_string_capacity_observed(mut self, observed: bool) -> Self {
        self.flags
            .set_to(HeapPlanFlags::STRING_CAPACITY_OBSERVED, observed);
        self
    }

    pub fn with_native_vec(mut self, enabled: bool) -> Self {
        self.flags.set_to(HeapPlanFlags::NATIVE_VEC, enabled);
        if enabled {
            self.ensure_test_ext();
        }
        self
    }

    /// Builder helper for tests.
    pub fn with_native_rc(mut self, enabled: bool) -> Self {
        self.flags.set_to(HeapPlanFlags::NATIVE_RC, enabled);
        if enabled {
            self.ensure_test_ext();
        }
        self
    }

    /// Builder helper for tests configuring intrusive `NativeRc` handles and payload pointees.
    pub fn with_intrusive_native_rc(
        mut self,
        handles: BTreeSet<TypeId>,
        pointees: BTreeSet<TypeId>,
    ) -> Self {
        self.flags.set_to(HeapPlanFlags::NATIVE_RC, true);
        let ext = self.ensure_test_ext();
        ext.intrusive_native_rc_types = handles;
        ext.intrusive_native_rc_pointees = pointees;
        self
    }

    /// Builder helper for tests overriding the per-family [`NativeRcPlan`].
    #[cfg(test)]
    pub(crate) fn with_native_rc_plan(mut self, plan: NativeRcPlan) -> Self {
        self.flags.set_to(HeapPlanFlags::NATIVE_RC, true);
        let ext = self.ensure_test_ext();
        ext.native_rc = plan;
        self
    }

    pub fn with_rc_retype_reachable(mut self, reachable: bool) -> Self {
        self.flags
            .set_to(HeapPlanFlags::RC_RETYPE_REACHABLE, reachable);
        if let Some(arc) = self.ext.as_mut() {
            let ext = Arc::make_mut(arc);
            if reachable {
                ext.rc_retyped.mark_all();
            } else {
                ext.rc_retyped = TrackedSet::empty();
            }
        }
        self
    }

    pub fn with_raw_alloc_reach(mut self, reach: RawAllocReach) -> Self {
        self.raw_alloc_reach = reach;
        self
    }

    pub fn with_fat_str(mut self, fat_str: bool) -> Self {
        self.flags.set_to(HeapPlanFlags::FAT_STR, fat_str);
        self
    }

    pub fn with_no_boxes(mut self) -> Self {
        self.boxed_defs = TrackedSet::empty();
        self.boxed_non_adt_keys = TrackedSet::empty();
        self.ensure_test_ext().boxed_array_elems = TrackedSet::empty();
        self
    }

    pub fn with_boxed_defs(mut self, defs: TrackedSet<DefinitionId>) -> Self {
        self.boxed_defs = defs;
        self
    }

    pub fn with_boxed_non_adt_keys(mut self, keys: TrackedSet<NonAdtBoxKey>) -> Self {
        self.boxed_non_adt_keys = keys;
        self
    }

    pub fn with_raw_field_projected_defs(mut self, defs: BTreeSet<DefinitionId>) -> Self {
        self.raw_field_projected_defs = defs;
        self
    }

    pub fn with_slot_mutated_boxed_defs(mut self, defs: BTreeSet<DefinitionId>) -> Self {
        self.slot_mutated_boxed_defs = defs;
        self
    }

    pub fn with_observed_zst_fields(mut self, zsts: TrackedSet<ZstKey>) -> Self {
        self.observed_zst_fields = zsts;
        self
    }

    pub fn with_packed_arr_vec_types(mut self, types: BTreeSet<TypeId>) -> Self {
        self.packed_arr_vec_types = types;
        self
    }

    pub fn with_smi_arr_vec_types(mut self, types: BTreeSet<TypeId>) -> Self {
        self.smi_arr_vec_types = types;
        self
    }

    pub fn with_bare_arr_vec_types(mut self, types: BTreeSet<TypeId>) -> Self {
        self.bare_arr_vec_types = types;
        self
    }

    #[cfg(test)]
    pub fn with_vec_internally_accessed(mut self, types: BTreeSet<TypeId>) -> Self {
        self.ensure_test_ext().vec_internally_accessed = TrackedSet::from_parts(false, types);
        self
    }

    #[cfg(test)]
    pub fn with_utf16_str(mut self, enabled: bool) -> Self {
        self.set_utf16_str_enabled(enabled);
        self
    }

    pub fn with_unboxed_box_types(mut self, types: BTreeSet<TypeId>) -> Self {
        self.unboxed_box_types = types;
        self
    }

    pub fn with_smi_u32_fields(mut self, fields: BTreeSet<(TypeId, u32)>) -> Self {
        self.smi_u32_fields = fields;
        self
    }

    pub fn with_split_i64_fields(mut self, fields: BTreeSet<(TypeId, u32)>) -> Self {
        self.split_i64_fields = fields;
        self
    }

    pub fn with_addr_free_ref_params(mut self, params: AddrFreeRefParams) -> Self {
        self.addr_free_ref_params = params;
        self
    }

    pub fn with_clean_ext(mut self) -> Self {
        self.ext = Some(Arc::new(HeapPlanExt::default()));
        self
    }
}

struct FilterReprPolicy<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    live: &'a BTreeSet<JsName>,
    heap: &'a HeapPlan,
    op_policy: InterceptedOpPolicy,
    drop_glue_by_ty: BTreeMap<TypeId, JsName>,
}

impl<F> FilterReprPolicy<'_, F> {
    fn enqueue_drop_glue_for_ty(
        &self,
        ty_table: &TypeTable,
        ty: TypeId,
        enqueue: &mut dyn FnMut(JsName),
    ) {
        let peeled = ty_table.peeled(ty);
        for lookup_ty in [ty, peeled] {
            if let Some(glue) = self.drop_glue_by_ty.get(&lookup_ty) {
                if let Some(live_name) = self.live.get(glue.as_str()) {
                    enqueue(live_name.clone());
                }
            }
        }
    }

    fn enqueue_skipped_rc_drop_item_glues(
        &self,
        item: Option<&LinkItem>,
        enqueue: &mut dyn FnMut(JsName),
    ) {
        let Some(item) = item else {
            return;
        };
        if let Some((pointee, slice_elem)) = native_rc_drop_item_elem_tys(item) {
            if let Some(interns) = item.jir.interns() {
                self.enqueue_drop_glue_for_ty(&interns.types, pointee, enqueue);
                if let Some(elem) = slice_elem {
                    self.enqueue_drop_glue_for_ty(&interns.types, elem, enqueue);
                }
            }
        }
    }
}

impl<F: std::borrow::Borrow<Func>> ReachPolicy<JsName> for FilterReprPolicy<'_, F> {
    fn expand(&mut self, name: &JsName, enqueue: &mut dyn FnMut(JsName)) {
        let Some(item) = self.table.get(name) else {
            return;
        };
        let skip_self = item_std_op(Some(item)).is_some_and(|op| {
            if op.is_native_rc_or_weak() || crate::analysis::ptr_world::is_vec_op_for_heap(op) {
                self.heap.skips_hook(Some(item))
            } else {
                self.op_policy.skips_hook_in_reachability(op)
            }
        });
        if skip_self || self.heap.skips_drop_glue(Some(item)) {
            self.enqueue_skipped_rc_drop_item_glues(Some(item), enqueue);
            return;
        }
        let func_opt = self
            .funcs
            .get(name)
            .and_then(|r| r.as_ref().ok())
            .map(std::borrow::Borrow::borrow);
        if let (Some(func), Some(interns)) = (func_opt, item.jir.interns()) {
            let dead_fallbacks = dead_inline_intrinsic_fallbacks(func, interns);
            let vec_drop_is_native = self.op_policy.native_vec()
                && is_global_vec_drop_glue(Some(item))
                && containers::vec_item_ty(Some(item))
                    .is_some_and(|vt| self.heap.is_native_vec_ty(&interns.types, vt));
            let (callees, skipped_rc_drops) = jir_callees(
                func,
                interns,
                self.op_policy,
                |vt| !self.heap.is_native_vec_ty(&interns.types, vt),
                |target| {
                    self.heap
                        .is_native_rc_hook_target_active(&interns.types, target)
                },
            );
            for dropped_ty in skipped_rc_drops {
                self.enqueue_drop_glue_for_ty(&interns.types, dropped_ty, enqueue);
            }
            for callee in callees {
                let target_item = self.table.get(callee);
                if vec_drop_is_native && is_raw_vec_drop_glue(target_item) {
                    continue;
                }
                if self.heap.skips_hook(target_item) {
                    self.enqueue_skipped_rc_drop_item_glues(target_item, enqueue);
                    continue;
                }
                if let Some(live_name) = self.live.get(callee) {
                    enqueue(live_name.clone());
                }
            }
            for r in &item.refs {
                if dead_fallbacks.contains(r.as_str()) {
                    continue;
                }
                if !self.live.contains(r) {
                    continue;
                }
                let target_item = self.table.get(r);
                if self.heap.skips_hook(target_item) {
                    self.enqueue_skipped_rc_drop_item_glues(target_item, enqueue);
                    continue;
                }
                if vec_drop_is_native && is_raw_vec_drop_glue(target_item) {
                    continue;
                }
                if self.op_policy.typed_heap()
                    && (is_global_alloc_impl_item_opt(target_item)
                        || is_raw_alloc_shim_name(r.as_str()))
                    && !is_rc_or_sync_item(item)
                    && !is_global_alloc_impl_item(item)
                {
                    continue;
                }
                enqueue(r.clone());
            }
        } else {
            for r in &item.refs {
                if !self.live.contains(r) {
                    continue;
                }
                let target_item = self.table.get(r);
                if self.heap.skips_hook(target_item) {
                    self.enqueue_skipped_rc_drop_item_glues(target_item, enqueue);
                    continue;
                }
                enqueue(r.clone());
            }
        }
    }
}

/// Filters `live` down to items reachable when intercepted Tier A typed-heap / native-`String` /
/// native-`Vec` / native-`Rc` / fast-`str` fallback hooks are excluded, so dead hook bodies (e.g.
/// `mires_str_push` calling `Vec<u8>::push` or `mires_rc_drop` touching `RcInner`) do not pin
/// fallback machinery alive in the representation planner's dependency graph.
pub fn filter_live_for_repr<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
) -> BTreeSet<JsName> {
    if !heap.any_native_enabled() {
        return live.clone();
    }

    let seeds: Vec<JsName> = live
        .iter()
        .filter(|name| {
            let Some(item) = table.get(*name) else {
                return false;
            };
            (item.linkage.is_root()
                || item.linkage.is_exported()
                || opts.roots().iter().any(|r| r == name.as_str()))
                && !heap.skips_hook(Some(item))
        })
        .cloned()
        .collect();
    if seeds.is_empty() {
        // Standalone test graphs with no root/exported flags: strip only the hook items.
        return live
            .iter()
            .filter(|name| !heap.skips_hook(table.get(*name)))
            .cloned()
            .collect();
    }

    let skip_fast_str_hooks = heap.typed_heap_enabled() && (!heap.fat_str() || opts.is_optimized());
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str())
        .with_skip_fast_str_hooks(skip_fast_str_hooks);
    let drop_glue_by_ty = build_drop_glue_map(table);
    let mut policy = FilterReprPolicy {
        table,
        funcs,
        live,
        heap,
        op_policy,
        drop_glue_by_ty,
    };
    reach::walk_reachable(seeds, &mut policy)
}

/// Computes the conservative whole-program [`HeapPlan`] over items reachable from program roots.
#[cfg(test)]
pub fn analyze_reachable<F: std::borrow::Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    byte_views: ByteViewPlan,
) -> HeapPlan {
    analyze_reachable_with_str_prov(table, funcs, native_bodies, opts, byte_views, false, false)
}

/// Computes the conservative whole-program [`HeapPlan`] over items reachable from program roots,
/// respecting selective fat-slice `&str` promotion (`fat_str`, assuming conservative `String`
/// provenance observation whenever `fat_str` is set).
#[cfg(test)]
#[expect(dead_code, reason = "convenience wrapper for unit tests")]
pub fn analyze_reachable_with_fat_str<F: std::borrow::Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    byte_views: ByteViewPlan,
    fat_str: bool,
) -> HeapPlan {
    analyze_reachable_with_str_prov(
        table,
        funcs,
        native_bodies,
        opts,
        byte_views,
        fat_str,
        fat_str,
    )
}

/// Result of whole-program heap analysis: the [`HeapPlan`] consumed by JIR lowering plus
/// `plain_box_only` (every remaining `__rt.box(x)` site can lower directly to `{ $b: [x], $o: 0 }`),
/// inter-procedural `windowed_chunk_slice_params`, and `has_int_to_ptr`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeapAnalysis {
    pub plan: HeapPlan,
    /// Computed 3-state Tier-A typed-heap eligibility (`Off` / `BlkRegistered` / `Unregistered`).
    ///
    /// Propagated onto `plan.typed_heap_mode`, while `plan.typed_heap_enabled` stays `true` only
    /// for `Unregistered` so unregistered-only consumers (`export_boundary`, `reach`,
    /// `prune_drops`, `needs_byte_slice_ref`) remain sound under `BlkRegistered`.
    pub typed_heap_mode: TypedHeapMode,
    pub plain_box_only: bool,
    /// Per-function bitmask (bits `0..64`) of `&[[E; N]]` / `&mut [[E; N]]` chunk-slice
    /// parameters proven safe to receive windowed `{ $b, $o, $l, $w: N }` records directly.
    pub windowed_chunk_slice_params: BTreeMap<JsName, u64>,
    /// Whether any reachable code can forge a pointer from an integer (`PointerWithExposedProvenance`,
    /// int-to-ptr `Transmute`, int+ptr `Union` punning, direct `__rt.resolve_addr`, or opaque/fallback
    /// items), requiring `NativeStrFromVec` to resolve numeric raw pointers via `__rt.resolve_addr`.
    pub has_int_to_ptr: bool,
}

/// Computes the conservative whole-program [`HeapPlan`] over items reachable from program roots,
/// decoupling universal native `{ s, cap }` `String` and fast `core::str` hooks from `fat_str`
/// whenever `&str` provenance analysis proves owned `String` pointer identity is unobserved
/// (`!string_provenance_observed`).
#[cfg(test)]
pub fn analyze_reachable_with_str_prov<F: std::borrow::Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    byte_views: ByteViewPlan,
    fat_str: bool,
    string_provenance_observed: bool,
) -> HeapPlan {
    analyze_reachable_with_str_prov_ex(
        table,
        funcs,
        native_bodies,
        opts,
        byte_views,
        fat_str,
        string_provenance_observed,
    )
    .plan
}

/// Borrowed whole-program inputs for [`analyze_reachable_with_str_prov_and_pod_flat_ex`] and
/// `run_exact_tier_a_isolation`.
pub struct HeapAnalysisInput<'a, F> {
    pub table: &'a BTreeMap<JsName, LinkItem>,
    pub funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub native_bodies: &'a BTreeMap<JsName, NativeBody>,
    pub opts: &'a Opts,
    pub byte_views: ByteViewPlan,
    pub fat_str: bool,
    pub string_provenance_observed: bool,
    pub pod_flat: Option<&'a PodFlatPlan>,
}

impl<F> Clone for HeapAnalysisInput<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> Copy for HeapAnalysisInput<'_, F> {}

/// Computes the whole-program [`HeapAnalysis`]: the [`HeapPlan`] consumed by JIR lowering plus
/// whether every remaining `__rt.box(x)` call in the reachable program can safely lower to
/// `{ $b: [x], $o: 0 }`.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "compatibility wrapper preserved for heap unit tests without PodFlatPlan"
    )
)]
pub fn analyze_reachable_with_str_prov_ex<F: std::borrow::Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    byte_views: ByteViewPlan,
    fat_str: bool,
    string_provenance_observed: bool,
) -> HeapAnalysis {
    analyze_reachable_with_str_prov_and_pod_flat_ex(HeapAnalysisInput {
        table,
        funcs,
        native_bodies,
        opts,
        byte_views,
        fat_str,
        string_provenance_observed,
        pod_flat: None,
    })
}

/// Controls optional whole-program side analyses run by
/// [`analyze_reachable_with_str_prov_and_pod_flat_with_extras`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum HeapAnalysisExtras {
    /// Run every whole-program side analysis (`addr_free_ref_params`,
    /// `identity_free_array_params`, and `windowed_chunk_slice_params`).
    #[default]
    Full,
    /// ThinLTO post-Phase-O refresh mode: skips `addr_free_ref_params` (restored verbatim from
    /// Stage 1's `ThinLtoPlan::heap` via [`HeapPlan::copy_addr_free_maps_from`]) and skips
    /// `identity_free_array_params` / `windowed_chunk_slice_params` (computed on post-O functions
    /// in ThinLTO Stage 2 Step 3b-1b).
    PostOThinLto,
}

/// Computes the whole-program [`HeapAnalysis`], threading selected [`PodFlatPlan`] flat byte
/// structs/tuples into Tier-A isolation, box tracking, and array/chunk-slice analyses.
pub fn analyze_reachable_with_str_prov_and_pod_flat_ex<F: std::borrow::Borrow<Func> + Sync>(
    input: HeapAnalysisInput<'_, F>,
) -> HeapAnalysis {
    analyze_reachable_with_str_prov_and_pod_flat_with_extras(input, HeapAnalysisExtras::Full)
}

/// Like [`analyze_reachable_with_str_prov_and_pod_flat_ex`], with explicit control over optional
/// whole-program side analyses via [`HeapAnalysisExtras`].
pub fn analyze_reachable_with_str_prov_and_pod_flat_with_extras<
    F: std::borrow::Borrow<Func> + Sync,
>(
    input: HeapAnalysisInput<'_, F>,
    extras: HeapAnalysisExtras,
) -> HeapAnalysis {
    analyze_reachable_with_str_prov_and_pod_flat_cached(input, extras, None, None)
}

/// Like [`analyze_reachable_with_str_prov_and_pod_flat_with_extras`], reusing per-function
/// fixpoint and post-convergence scan results from `ram_cache` on warm incremental edits.
#[expect(
    clippy::too_many_lines,
    reason = "whole-program heap analysis orchestrator combining reachability fixpoint, post-convergence scans, and mode finalization"
)]
pub(crate) fn analyze_reachable_with_str_prov_and_pod_flat_cached<
    F: std::borrow::Borrow<Func> + Sync,
>(
    input: HeapAnalysisInput<'_, F>,
    extras: HeapAnalysisExtras,
    ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
) -> HeapAnalysis {
    let HeapAnalysisInput {
        table,
        funcs,
        native_bodies,
        opts,
        byte_views,
        fat_str,
        string_provenance_observed,
        pod_flat,
    } = input;
    let allocator_provider = table
        .values()
        .fold(AllocatorProvider::Unknown, |acc, item| {
            acc.merge(item.allocator_provider)
        });
    let default_allocator = allocator_provider == AllocatorProvider::Default;
    let default_opt = opts.is_optimized() && default_allocator;
    let mut typed_heap_enabled = default_opt;
    let mut skip_rc_alloc_slice = typed_heap_enabled;
    let mut skip_native_string =
        default_opt && (!fat_str || !string_provenance_observed) && native_string_env_enabled();
    let mut skip_native_vec = typed_heap_enabled && native_vec_env_enabled();
    let mut skip_native_rc = typed_heap_enabled && native_rc_env_enabled();
    let mut disqualified_vecs: BTreeSet<TypeId> = BTreeSet::new();
    let mut disqualified_rcs: BTreeSet<TypeId> = BTreeSet::new();
    let mut retyped_rc_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut observed_tier_a_byte_retype = false;
    let vtables = build_vtable_ref_map(table);
    let drop_glue_by_ty = build_drop_glue_map(table);
    let std_crate_ids = collect_std_crate_ids(table);

    loop {
        let skip_fast_str_hooks = typed_heap_enabled;
        let policy = InterceptedOpPolicy::baseline()
            .with_flag(InterceptedOpPolicy::TYPED_HEAP, typed_heap_enabled)
            .with_flag(InterceptedOpPolicy::RC_ALLOC_SLICE, skip_rc_alloc_slice)
            .with_flag(InterceptedOpPolicy::NATIVE_STRING, skip_native_string)
            .with_flag(InterceptedOpPolicy::NATIVE_VEC, skip_native_vec)
            .with_flag(InterceptedOpPolicy::NATIVE_RC, skip_native_rc)
            .with_flag(InterceptedOpPolicy::FAT_STR, fat_str)
            .with_flag(
                InterceptedOpPolicy::SKIP_FAST_STR_HOOKS,
                skip_fast_str_hooks,
            );
        let mut reach = run_reachability(ReachInputs {
            table,
            funcs,
            native_bodies,
            vtables: &vtables,
            drop_glue_by_ty: &drop_glue_by_ty,
            std_crate_ids: &std_crate_ids,
            opts,
            byte_views,
            op_policy: policy,
            disqualified_vecs: &disqualified_vecs,
            disqualified_rcs: &disqualified_rcs,
            retyped_rc_types: &retyped_rc_types,
            ram_cache,
            digests,
        });
        let isolation = if typed_heap_enabled {
            let iso =
                verify_tier_a_isolation(table, funcs, opts, byte_views, policy, &reach, pod_flat);
            observed_tier_a_byte_retype |= iso.byte_buf_retyped_on_tier_a;
            iso
        } else {
            TierAIsolation {
                non_rc_raw_alloc_reachable: reach.flags.raw_alloc_reach.non_rc(),
                byte_buf_retyped_on_tier_a: observed_tier_a_byte_retype
                    || reach.flags.has(HeapReachFlags::HAS_FALLBACK_BYTE_RETYPE),
                isolated_raw_alloc_needs_byte_slice_ref: false,
                vec_from_raw_disqualified: TrackedSet::empty(),
                debug_reason: None,
            }
        };
        let eff_non_rc_raw_alloc = isolation.non_rc_raw_alloc_reachable;
        let mut next_disqualified_vecs = disqualified_vecs.clone();
        if let Some(exact) = reach.vec_internally_accessed.exact() {
            next_disqualified_vecs.extend(exact.iter().copied());
        }
        if let Some(exact) = isolation.vec_from_raw_disqualified.exact() {
            next_disqualified_vecs.extend(exact.iter().copied());
        }
        let unowned_vec_conflict = next_disqualified_vecs
            .iter()
            .any(|v| reach.unowned_vec_consumers.contains(v));
        let all_vecs_disqualified = reach.vec_internally_accessed.is_all()
            || isolation.vec_from_raw_disqualified.is_all()
            || unowned_vec_conflict;

        let mut next_disqualified_rcs = disqualified_rcs.clone();
        if let Some(exact) = reach.native_rc_disqualified.exact() {
            next_disqualified_rcs.extend(exact.iter().copied());
        }
        let all_rcs_disqualified = reach.native_rc_disqualified.is_all()
            || reach.flags.has(HeapReachFlags::HAS_FALLBACK_FN);

        let mut next_retyped_rc = retyped_rc_types.clone();
        if let Some(exact) = reach.rc_retyped.exact() {
            next_retyped_rc.extend(exact.iter().copied());
        }
        let all_rc_retyped =
            reach.rc_retyped.is_all() || reach.flags.has(HeapReachFlags::HAS_FALLBACK_FN);

        let next_typed =
            typed_heap_enabled && !eff_non_rc_raw_alloc && !isolation.byte_buf_retyped_on_tier_a;
        let next_rc_alloc_slice = next_typed && skip_rc_alloc_slice && !all_rc_retyped;
        let next_vec =
            next_typed && skip_native_vec && !all_vecs_disqualified && !eff_non_rc_raw_alloc;
        let next_native_rc = next_typed && skip_native_rc && !all_rcs_disqualified;
        let next_string =
            skip_native_string && !reach.flags.has(HeapReachFlags::STRING_INTERNALLY_ACCESSED);

        if next_typed == typed_heap_enabled
            && next_rc_alloc_slice == skip_rc_alloc_slice
            && next_string == skip_native_string
            && next_vec == skip_native_vec
            && next_native_rc == skip_native_rc
            && next_disqualified_vecs == disqualified_vecs
            && next_disqualified_rcs == disqualified_rcs
            && next_retyped_rc == retyped_rc_types
        {
            let typed_heap_mode = if next_typed {
                TypedHeapMode::Unregistered
            } else if default_opt
                && eff_non_rc_raw_alloc
                && !isolation.byte_buf_retyped_on_tier_a
                && !byte_views.raw_byte_derefs()
            {
                TypedHeapMode::BlkRegistered
            } else {
                TypedHeapMode::Off
            };
            if debug_enabled() {
                eprintln!(
                    "[heap] typed={} typed_mode={:?} nvec={} nstr={} nrc={} raw_alloc={} non_rc_raw={} raw_non_rc_pre_iso={} retype_block={} str_int={} vec_int={} vec_int_tys={} vec_from_raw_disq={} rc_disq={} rc_retype_tys={} str_into_bytes={} str_from_vec={} vec_from_raw={} bv_raw={} bv_elide_scalar={} fat_str={} str_prov_obs={} reason={:?}",
                    typed_heap_enabled,
                    typed_heap_mode,
                    next_vec,
                    next_string,
                    next_native_rc,
                    reach.flags.raw_alloc_reach.any(),
                    eff_non_rc_raw_alloc,
                    reach.flags.raw_alloc_reach.non_rc(),
                    isolation.byte_buf_retyped_on_tier_a,
                    reach.flags.has(HeapReachFlags::STRING_INTERNALLY_ACCESSED),
                    all_vecs_disqualified,
                    reach.vec_internally_accessed.exact_len(),
                    isolation.vec_from_raw_disqualified.exact_len(),
                    next_disqualified_rcs.len(),
                    next_retyped_rc.len(),
                    reach.flags.has(HeapReachFlags::NATIVE_STR_INTO_BYTES),
                    reach.flags.has(HeapReachFlags::NATIVE_STR_FROM_VEC),
                    reach.flags.has(HeapReachFlags::NATIVE_VEC_FROM_RAW_PARTS),
                    byte_views.raw_byte_derefs(),
                    byte_views.elide_scale_scalar(),
                    fat_str,
                    string_provenance_observed,
                    isolation.debug_reason,
                );
            }
            let (identity_free_array_params, windowed_chunk_slice_params) =
                if matches!(extras, HeapAnalysisExtras::Full)
                    && opts.is_optimized()
                    && !byte_views.raw_byte_derefs()
                {
                    (
                        compute_identity_free_array_params(
                            table,
                            funcs,
                            &reach.reachable_jir,
                            pod_flat,
                        ),
                        compute_windowed_chunk_slice_params(
                            table,
                            funcs,
                            &reach.reachable_jir,
                            pod_flat,
                        ),
                    )
                } else {
                    (BTreeMap::new(), BTreeMap::new())
                };
            reach.finish_post_convergence_scans(PostConvergenceScanInput {
                table,
                funcs,
                op_policy: policy,
                pod_flat,
                compute_addr_free: matches!(extras, HeapAnalysisExtras::Full),
                ram_cache,
                digests,
            });
            let reachable_all = reach.reachable_all.clone();
            let component_scoped_unboxed_inputs = if unboxed_box_env_enabled()
                && typed_heap_mode.is_unregistered()
                && reach.flags.raw_alloc_reach == RawAllocReach::RcSyncOnly
                && !eff_non_rc_raw_alloc
                && !reach.flags.has(HeapReachFlags::HAS_FALLBACK_FN)
                && !reach.flags.has(HeapReachFlags::NATIVE_VEC_FROM_RAW_PARTS)
                && isolation.vec_from_raw_disqualified.is_empty()
            {
                Some((
                    reach.unboxed_box_candidates.clone(),
                    reach.unboxed_box_disqualified.clone(),
                ))
            } else {
                None
            };
            let mut analysis = reach.finalize_plan(FinalizePlanInput {
                flags: FinalizePlanFlags::empty()
                    .with(FinalizePlanFlags::DEFAULT_ALLOCATOR, default_allocator)
                    .with(
                        FinalizePlanFlags::EFF_NON_RC_RAW_ALLOC,
                        eff_non_rc_raw_alloc,
                    )
                    .with(FinalizePlanFlags::NATIVE_STRING, next_string)
                    .with(FinalizePlanFlags::NATIVE_VEC, next_vec)
                    .with(FinalizePlanFlags::NATIVE_RC, next_native_rc)
                    .with(
                        FinalizePlanFlags::ALL_VECS_INTERNALLY_ACCESSED,
                        all_vecs_disqualified,
                    )
                    .with(FinalizePlanFlags::ALL_RC_RETYPED, all_rc_retyped)
                    .with(
                        FinalizePlanFlags::ISOLATED_RAW_ALLOC_NEEDS_BYTE_SLICE_REF,
                        isolation.isolated_raw_alloc_needs_byte_slice_ref,
                    ),
                typed_heap_mode,
                vec_from_raw_disqualified: isolation.vec_from_raw_disqualified,
            });
            let root_set: BTreeSet<JsName> = reach::root_seeds(table, opts.roots(), false)
                .into_iter()
                .collect();
            let ptr_config = PtrWorldSolveConfig::from_modes(
                default_allocator,
                opts.is_optimized(),
                analysis.plan.world2_mode,
                byte_views.mode(),
                analysis.plan.raw_alloc_reachable(),
                analysis.has_int_to_ptr,
            );
            let ptr_world = analyze_ptr_world(
                table,
                funcs,
                &reachable_all,
                &root_set,
                &PtrSkipContext::from_heap(&analysis.plan),
                ptr_config,
            );
            if witness_check_enabled() {
                verify_ptr_world_plan(&ptr_world, table, funcs, &reachable_all, &analysis.plan)
                    .expect("invariant: ptr_world witness check failed");
            }
            if analysis.plan.world2_mode == World2Mode::Off && ptr_world.should_auto_enable_world2()
            {
                analysis.plan.world2_mode = World2Mode::Active { all_raw: false };
            }
            if let Some((cands, disq)) = component_scoped_unboxed_inputs {
                let mut seen_tables: BTreeSet<TypeTableKey<'_>> = BTreeSet::new();
                let mut type_tables: Vec<&TypeTable> = Vec::new();
                for name in &reachable_all {
                    if let Some(types) = table
                        .get(name)
                        .and_then(|it| it.jir.interns())
                        .map(|i| &i.types)
                    {
                        if seen_tables.insert(TypeTableKey::of(types)) {
                            type_tables.push(types);
                        }
                    }
                }
                analysis.plan.unboxed_box_types = solve_unboxed_box_types_with_ptr_world(
                    &cands,
                    &disq,
                    &analysis.plan.boxed_defs,
                    &analysis.plan.raw_field_projected_defs,
                    &analysis.plan.slot_mutated_boxed_defs,
                    &ptr_world,
                    &type_tables,
                );
            }
            analysis.plan.set_ptr_world(ptr_world);
            if debug_enabled() {
                eprintln!("[heap.w2] world2_mode={:?}", analysis.plan.world2_mode);
            }
            analysis.plan.identity_free_array_params = identity_free_array_params;
            analysis.windowed_chunk_slice_params = windowed_chunk_slice_params;
            return analysis;
        }
        if debug_enabled()
            && (next_typed != typed_heap_enabled
                || next_string != skip_native_string
                || next_vec != skip_native_vec)
        {
            eprintln!(
                "[heap.drop] typed:{}->{} nvec:{}->{} nstr:{}->{} raw_non_rc_pre_iso={} eff_non_rc={} retype={} str_int={} vec_int={} reason={:?}",
                typed_heap_enabled,
                next_typed,
                skip_native_vec,
                next_vec,
                skip_native_string,
                next_string,
                reach.flags.raw_alloc_reach.non_rc(),
                eff_non_rc_raw_alloc,
                isolation.byte_buf_retyped_on_tier_a,
                reach.flags.has(HeapReachFlags::STRING_INTERNALLY_ACCESSED),
                all_vecs_disqualified,
                isolation.debug_reason,
            );
        }
        typed_heap_enabled = next_typed;
        skip_rc_alloc_slice = next_rc_alloc_slice;
        skip_native_string = next_string;
        skip_native_vec = next_vec;
        skip_native_rc = next_native_rc;
        disqualified_vecs = next_disqualified_vecs;
        disqualified_rcs = next_disqualified_rcs;
        retyped_rc_types = next_retyped_rc;
    }
}

/// Runs exact whole-program Tier-A allocator and byte-retype isolation verification
/// ([`verify_tier_a_isolation`]) over `input.table` + `input.funcs` and returns
/// `(eff_non_rc_raw_alloc, byte_buf_retyped_on_tier_a)` for feeding into
/// [`partition_facts::solve_heap_and_byte_views_from_partition_facts`].
pub(crate) fn run_exact_tier_a_isolation<F: std::borrow::Borrow<Func> + Sync>(
    input: HeapAnalysisInput<'_, F>,
) -> (bool, bool) {
    let HeapAnalysisInput {
        table,
        funcs,
        native_bodies,
        opts,
        byte_views,
        fat_str,
        string_provenance_observed,
        pod_flat,
    } = input;
    let mut skip_rc_alloc_slice = true;
    let mut skip_native_string =
        (!fat_str || !string_provenance_observed) && native_string_env_enabled();
    let mut skip_native_vec = native_vec_env_enabled();
    let mut skip_native_rc = native_rc_env_enabled();
    let mut disqualified_vecs: BTreeSet<TypeId> = BTreeSet::new();
    let mut disqualified_rcs: BTreeSet<TypeId> = BTreeSet::new();
    let mut retyped_rc_types: BTreeSet<TypeId> = BTreeSet::new();
    let vtables = build_vtable_ref_map(table);
    let drop_glue_by_ty = build_drop_glue_map(table);
    let std_crate_ids = collect_std_crate_ids(table);
    loop {
        let policy = InterceptedOpPolicy::baseline()
            .with_flag(InterceptedOpPolicy::TYPED_HEAP, true)
            .with_flag(InterceptedOpPolicy::RC_ALLOC_SLICE, skip_rc_alloc_slice)
            .with_flag(InterceptedOpPolicy::NATIVE_STRING, skip_native_string)
            .with_flag(InterceptedOpPolicy::NATIVE_VEC, skip_native_vec)
            .with_flag(InterceptedOpPolicy::NATIVE_RC, skip_native_rc)
            .with_flag(InterceptedOpPolicy::FAT_STR, fat_str)
            .with_flag(InterceptedOpPolicy::SKIP_FAST_STR_HOOKS, true);
        let reach = run_reachability(ReachInputs {
            table,
            funcs,
            native_bodies,
            vtables: &vtables,
            drop_glue_by_ty: &drop_glue_by_ty,
            std_crate_ids: &std_crate_ids,
            opts,
            byte_views,
            op_policy: policy,
            disqualified_vecs: &disqualified_vecs,
            disqualified_rcs: &disqualified_rcs,
            retyped_rc_types: &retyped_rc_types,
            ram_cache: None,
            digests: None,
        });
        let iso = verify_tier_a_isolation(table, funcs, opts, byte_views, policy, &reach, pod_flat);
        let mut next_disq_vecs = disqualified_vecs.clone();
        if let Some(exact) = reach.vec_internally_accessed.exact() {
            next_disq_vecs.extend(exact.iter().copied());
        }
        if let Some(exact) = iso.vec_from_raw_disqualified.exact() {
            next_disq_vecs.extend(exact.iter().copied());
        }
        let all_vecs_disq = reach.vec_internally_accessed.is_all()
            || iso.vec_from_raw_disqualified.is_all()
            || next_disq_vecs
                .iter()
                .any(|v| reach.unowned_vec_consumers.contains(v));
        let mut next_disq_rcs = disqualified_rcs.clone();
        if let Some(exact) = reach.native_rc_disqualified.exact() {
            next_disq_rcs.extend(exact.iter().copied());
        }
        let all_rcs_disq = reach.native_rc_disqualified.is_all()
            || reach.flags.has(HeapReachFlags::HAS_FALLBACK_FN);
        let mut next_rc = retyped_rc_types.clone();
        if let Some(exact) = reach.rc_retyped.exact() {
            next_rc.extend(exact.iter().copied());
        }
        let all_rc_retyped =
            reach.rc_retyped.is_all() || reach.flags.has(HeapReachFlags::HAS_FALLBACK_FN);

        let next_typed = !iso.non_rc_raw_alloc_reachable && !iso.byte_buf_retyped_on_tier_a;
        let next_rc_alloc_slice = next_typed && skip_rc_alloc_slice && !all_rc_retyped;
        let next_vec =
            next_typed && skip_native_vec && !all_vecs_disq && !iso.non_rc_raw_alloc_reachable;
        let next_native_rc = next_typed && skip_native_rc && !all_rcs_disq;
        let next_string =
            skip_native_string && !reach.flags.has(HeapReachFlags::STRING_INTERNALLY_ACCESSED);
        if !next_typed
            || (next_rc_alloc_slice == skip_rc_alloc_slice
                && next_vec == skip_native_vec
                && next_native_rc == skip_native_rc
                && next_string == skip_native_string
                && next_disq_vecs == disqualified_vecs
                && next_disq_rcs == disqualified_rcs
                && next_rc == retyped_rc_types)
        {
            return (
                iso.non_rc_raw_alloc_reachable,
                iso.byte_buf_retyped_on_tier_a,
            );
        }
        skip_rc_alloc_slice = next_rc_alloc_slice;
        skip_native_vec = next_vec;
        skip_native_rc = next_native_rc;
        skip_native_string = next_string;
        disqualified_vecs = next_disq_vecs;
        disqualified_rcs = next_disq_rcs;
        retyped_rc_types = next_rc;
    }
}

/// Two-colour reachability worklist distinguishing items reached solely inside `alloc::rc` /
/// `alloc::sync` (`from_non_rc = false`) from items reached from general / user code
/// (`from_non_rc = true`).
pub(super) struct TwoColorBfs {
    visited_rc: BTreeSet<JsName>,
    visited_non_rc: BTreeSet<JsName>,
    queue: VecDeque<(JsName, bool)>,
}

impl TwoColorBfs {
    pub(super) fn new(seeds: impl IntoIterator<Item = JsName>) -> Self {
        let mut bfs = Self {
            visited_rc: BTreeSet::new(),
            visited_non_rc: BTreeSet::new(),
            queue: VecDeque::new(),
        };
        for seed in seeds {
            bfs.enqueue(&seed, true);
        }
        bfs
    }

    pub(super) fn enqueue(&mut self, callee: &JsName, from_non_rc: bool) {
        if from_non_rc {
            if self.visited_non_rc.insert(callee.clone()) {
                self.queue.push_back((callee.clone(), true));
            }
        } else if !self.visited_non_rc.contains(callee) && self.visited_rc.insert(callee.clone()) {
            self.queue.push_back((callee.clone(), false));
        }
    }

    fn drain_wave(&mut self) -> VecDeque<(JsName, bool)> {
        std::mem::take(&mut self.queue)
    }
}

struct HeapReachState<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &'a BTreeMap<JsName, NativeBody>,
    vtables: &'a BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &'a JsName>,
    drop_glue_by_ty: &'a BTreeMap<TypeId, JsName>,
    std_crate_ids: &'a BTreeSet<u64>,
    byte_views: ByteViewPlan,
    op_policy: InterceptedOpPolicy,
    disqualified_vecs: &'a BTreeSet<TypeId>,
    disqualified_rcs: &'a BTreeSet<TypeId>,
    retyped_rc_types: &'a BTreeSet<TypeId>,
    bfs: TwoColorBfs,
    flags: HeapReachFlags,
    box_acc: BoxScanAcc,
    vec_internally_accessed: TrackedSet<TypeId>,
    unowned_vec_consumers: BTreeSet<TypeId>,
    native_rc_acc: NativeRcAuditAcc,
    native_rc_disqualified: TrackedSet<TypeId>,
    native_rc_plan: NativeRcPlan,
    intrusive_native_rc_types: BTreeSet<TypeId>,
    intrusive_native_rc_pointees: BTreeSet<TypeId>,
    rc_retyped: TrackedSet<TypeId>,
    reachable_all: BTreeSet<JsName>,
    reachable_jir: BTreeSet<JsName>,
    reachable_non_rc_jir: BTreeSet<JsName>,
    addr_taken_items: BTreeSet<JsName>,
    packed_arr_candidates: BTreeSet<TypeId>,
    packed_arr_disqualified: TrackedSet<TypeId>,
    smi_arr_adt_contained: BTreeSet<TypeId>,
    smi_arr_cloned: BTreeSet<TypeId>,
    smi_arr_stack_pushed: BTreeSet<TypeId>,
    smi_arr_stack_popped: BTreeSet<TypeId>,
    smi_arr_stack_bulk: BTreeSet<TypeId>,
    smi_arr_disqualified: TrackedSet<TypeId>,
    bare_arr_disqualified: TrackedSet<TypeId>,
    unboxed_box_candidates: BTreeMap<TypeId, UnboxedBoxMeta>,
    unboxed_box_disqualified: TrackedSet<TypeId>,
    dyn_drop_func_facts: DynDropFuncFacts,
    dyn_drop_vtables: Vec<(JsName, DynDropVtableFact<JsName>)>,
    solved_addr_free: addr_free::SolvedAddrFreeRefParams,
    scanned_funcs: BTreeSet<JsName>,
}

pub(super) struct ReachOutcome {
    byte_views: ByteViewPlan,
    typed_heap_enabled: bool,
    fat_str: bool,
    pub(super) flags: HeapReachFlags,
    box_acc: BoxScanAcc,
    vec_internally_accessed: TrackedSet<TypeId>,
    unowned_vec_consumers: BTreeSet<TypeId>,
    native_rc_disqualified: TrackedSet<TypeId>,
    native_rc_plan: NativeRcPlan,
    intrusive_native_rc_types: BTreeSet<TypeId>,
    intrusive_native_rc_pointees: BTreeSet<TypeId>,
    rc_retyped: TrackedSet<TypeId>,
    reachable_all: BTreeSet<JsName>,
    pub(super) reachable_jir: BTreeSet<JsName>,
    pub(super) reachable_non_rc_jir: BTreeSet<JsName>,
    pub(super) addr_taken_items: BTreeSet<JsName>,
    visited_vtables: Vec<(
        (TypeId, Option<mires_object::jir::semantic::TraitRefKey>),
        JsName,
    )>,
    packed_arr_candidates: BTreeSet<TypeId>,
    packed_arr_disqualified: TrackedSet<TypeId>,
    smi_arr_adt_contained: BTreeSet<TypeId>,
    smi_arr_cloned: BTreeSet<TypeId>,
    smi_arr_stack_pushed: BTreeSet<TypeId>,
    smi_arr_stack_popped: BTreeSet<TypeId>,
    smi_arr_stack_bulk: BTreeSet<TypeId>,
    smi_arr_disqualified: TrackedSet<TypeId>,
    bare_arr_disqualified: TrackedSet<TypeId>,
    unboxed_box_candidates: BTreeMap<TypeId, UnboxedBoxMeta>,
    unboxed_box_disqualified: TrackedSet<TypeId>,
    dyn_drop_func_facts: DynDropFuncFacts,
    dyn_drop_vtables: Vec<(JsName, DynDropVtableFact<JsName>)>,
    solved_addr_free: addr_free::SolvedAddrFreeRefParams,
}

struct PostConvergenceScanInput<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    op_policy: InterceptedOpPolicy,
    pod_flat: Option<&'a PodFlatPlan>,
    compute_addr_free: bool,
    ram_cache: Option<&'a crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&'a crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
}

#[derive(Clone, Copy, Default)]
struct FinalizePlanFlags(u8);

impl FinalizePlanFlags {
    const DEFAULT_ALLOCATOR: u8 = 1 << 0;
    const EFF_NON_RC_RAW_ALLOC: u8 = 1 << 1;
    const NATIVE_STRING: u8 = 1 << 2;
    const NATIVE_VEC: u8 = 1 << 3;
    const ALL_VECS_INTERNALLY_ACCESSED: u8 = 1 << 4;
    const ALL_RC_RETYPED: u8 = 1 << 5;
    const ISOLATED_RAW_ALLOC_NEEDS_BYTE_SLICE_REF: u8 = 1 << 6;
    const NATIVE_RC: u8 = 1 << 7;

    const fn empty() -> Self {
        Self(0)
    }

    const fn with(mut self, mask: u8, enabled: bool) -> Self {
        if enabled {
            self.0 |= mask;
        }
        self
    }

    const fn has(self, mask: u8) -> bool {
        (self.0 & mask) != 0
    }
}

struct FinalizePlanInput {
    flags: FinalizePlanFlags,
    typed_heap_mode: TypedHeapMode,
    vec_from_raw_disqualified: TrackedSet<TypeId>,
}

impl ReachOutcome {
    fn finalize_plan(mut self, input: FinalizePlanInput) -> HeapAnalysis {
        let FinalizePlanInput {
            flags,
            typed_heap_mode,
            vec_from_raw_disqualified,
        } = input;
        let default_allocator = flags.has(FinalizePlanFlags::DEFAULT_ALLOCATOR);
        let eff_non_rc_raw_alloc = flags.has(FinalizePlanFlags::EFF_NON_RC_RAW_ALLOC);
        let native_string_enabled = flags.has(FinalizePlanFlags::NATIVE_STRING);
        let native_vec_enabled = flags.has(FinalizePlanFlags::NATIVE_VEC);
        let native_rc_enabled = flags.has(FinalizePlanFlags::NATIVE_RC);
        let all_vecs_internally_accessed =
            flags.has(FinalizePlanFlags::ALL_VECS_INTERNALLY_ACCESSED);
        let all_rc_retyped = flags.has(FinalizePlanFlags::ALL_RC_RETYPED);
        let isolated_raw_alloc_needs_byte_slice_ref =
            flags.has(FinalizePlanFlags::ISOLATED_RAW_ALLOC_NEEDS_BYTE_SLICE_REF);
        let has_fallback_fn = self.flags.has(HeapReachFlags::HAS_FALLBACK_FN);
        let effective_raw_alloc =
            RawAllocReach::from_flags(self.flags.raw_alloc_reach.any(), eff_non_rc_raw_alloc);
        let boxes = self.box_acc.finalize(BoxFinalizeCtx {
            typed_heap_enabled: self.typed_heap_enabled,
            raw_alloc_reach: effective_raw_alloc,
            byte_views: self.byte_views,
            has_fallback_fn,
        });
        if all_vecs_internally_accessed {
            self.vec_internally_accessed.mark_all();
        }
        if all_rc_retyped || has_fallback_fn {
            self.rc_retyped.mark_all();
        }
        let packed_arr_vec_types = if native_vec_enabled && !self.packed_arr_disqualified.is_all() {
            self.packed_arr_candidates
                .into_iter()
                .filter(|ty| {
                    !self.packed_arr_disqualified.contains(ty)
                        && !self.vec_internally_accessed.contains(ty)
                        && !vec_from_raw_disqualified.contains(ty)
                })
                .collect()
        } else {
            BTreeSet::new()
        };
        let smi_arr_vec_types = if native_vec_enabled
            && self.byte_views.proxy_free()
            && !has_fallback_fn
            && !self.smi_arr_disqualified.is_all()
        {
            let mut eligible: BTreeSet<TypeId> = self
                .smi_arr_adt_contained
                .into_iter()
                .filter(|ty| self.smi_arr_cloned.contains(ty))
                .collect();
            for ty in self.smi_arr_stack_pushed {
                if self.smi_arr_stack_popped.contains(&ty) && !self.smi_arr_stack_bulk.contains(&ty)
                {
                    eligible.insert(ty);
                }
            }
            eligible
                .into_iter()
                .filter(|ty| {
                    !self.smi_arr_disqualified.contains(ty)
                        && !self.vec_internally_accessed.contains(ty)
                        && !vec_from_raw_disqualified.contains(ty)
                })
                .collect()
        } else {
            BTreeSet::new()
        };
        let bare_arr_vec_types =
            if native_vec_enabled && !has_fallback_fn && !self.bare_arr_disqualified.is_all() {
                packed_arr_vec_types
                    .iter()
                    .chain(smi_arr_vec_types.iter())
                    .copied()
                    .filter(|ty| !self.bare_arr_disqualified.contains(ty))
                    .collect()
            } else {
                BTreeSet::new()
            };
        let unboxed_box_types = if unboxed_box_env_enabled()
            && typed_heap_mode.is_unregistered()
            && !effective_raw_alloc.any()
            && !has_fallback_fn
            && !self.flags.has(HeapReachFlags::NATIVE_VEC_FROM_RAW_PARTS)
            && vec_from_raw_disqualified.is_empty()
        {
            solve_unboxed_box_types(
                &self.unboxed_box_candidates,
                &self.unboxed_box_disqualified,
                &boxes.boxed_defs,
                &boxes.raw_field_projected_defs,
                &boxes.slot_mutated_boxed_defs,
            )
        } else {
            BTreeSet::new()
        };
        let has_int_to_ptr = self.flags.effective_has_int_to_ptr();
        let world2_mode = World2Mode::compute(self.flags.world2_demand(default_allocator));
        debug_assert_eq!(self.typed_heap_enabled, typed_heap_mode.is_unregistered());
        // Compute `rc_retype_reachable` strictly from genuine `retype_rc` hits BEFORE merging
        // per-type disqualified `NativeRc`/`NativeWeak` handles into `ext.rc_retyped` (their key
        // spaces are disjoint: handles vs `RcInner`/slice tails).
        let rc_retype_reachable = !self.rc_retyped.is_empty();
        if native_rc_enabled {
            self.rc_retyped.merge(self.native_rc_disqualified);
        }
        let final_native_rc_plan = if native_rc_enabled {
            self.native_rc_plan
        } else {
            NativeRcPlan::conservative()
        };
        let (intrusive_native_rc_types, intrusive_native_rc_pointees) =
            if native_rc_enabled && !has_fallback_fn && !self.byte_views.raw_byte_derefs() {
                (
                    self.intrusive_native_rc_types,
                    self.intrusive_native_rc_pointees,
                )
            } else {
                (BTreeSet::new(), BTreeSet::new())
            };
        let (noop_drop_dyn_principals, noop_drop_dyn_tys) = {
            let vtable_refs: Vec<(JsName, &DynDropVtableFact<JsName>)> = self
                .dyn_drop_vtables
                .iter()
                .map(|(n, f)| (n.clone(), f))
                .collect();
            solve_noop_drop_dyn_principals(
                &DynDropSolveEnv {
                    has_fallback_fn,
                    native_string_enabled,
                    native_vec_enabled: native_vec_enabled
                        && !self.vec_internally_accessed.is_all(),
                    vec_internally_accessed: &self.vec_internally_accessed,
                    vec_from_raw_disqualified: &vec_from_raw_disqualified,
                    unregistered_box_enabled: typed_heap_mode.is_unregistered()
                        && !effective_raw_alloc.non_rc(),
                    native_rc_enabled,
                    rc_retyped: &self.rc_retyped,
                    native_rc_plan: &final_native_rc_plan,
                    fat_str: self.fat_str,
                },
                &[&self.dyn_drop_func_facts],
                &vtable_refs,
            )
        };
        let addr_free::SolvedAddrFreeRefParams {
            params,
            unsize_vtables,
            offset0_only_read,
            offset0_only_rw,
            std_crate_ids,
        } = self.solved_addr_free;
        let addr_free_ref_params =
            AddrFreeRefParams::from_parts(params, offset0_only_read, offset0_only_rw);
        let plan_flags = HeapPlanFlags::empty()
            .with(HeapPlanFlags::NATIVE_STRING, native_string_enabled)
            .with(
                HeapPlanFlags::STRING_CAPACITY_OBSERVED,
                self.flags.string_capacity_observed(),
            )
            .with(HeapPlanFlags::NATIVE_VEC, native_vec_enabled)
            .with(HeapPlanFlags::NATIVE_RC, native_rc_enabled)
            .with(HeapPlanFlags::RC_RETYPE_REACHABLE, rc_retype_reachable)
            .with(HeapPlanFlags::FAT_STR, self.fat_str)
            .with(
                HeapPlanFlags::ESCAPING_FIELD_SLOT_PTRS,
                boxes.has_escaping_field_slot_ptrs || has_fallback_fn,
            );
        let mut plan = HeapPlan {
            typed_heap_mode,
            world2_mode,
            flags: plan_flags,
            raw_alloc_reach: effective_raw_alloc,
            boxed_defs: boxes.boxed_defs,
            boxed_non_adt_keys: boxes.boxed_non_adt_keys,
            raw_field_projected_defs: boxes.raw_field_projected_defs,
            raw_field_projected_non_adt_keys: boxes.raw_field_projected_non_adt_keys,
            slot_mutated_boxed_defs: boxes.slot_mutated_boxed_defs,
            smi_u32_fields: BTreeSet::new(),
            split_i64_fields: BTreeSet::new(),
            packed_arr_vec_types,
            smi_arr_vec_types,
            bare_arr_vec_types,
            unboxed_box_types,
            identity_free_array_params: BTreeMap::new(),
            addr_free_ref_params,
            unsize_vtables,
            std_crate_ids,
            observed_zst_fields: boxes.observed_zst_fields,
            ext: None,
        };
        plan.set_ext(HeapPlanExt {
            vec_internally_accessed: self.vec_internally_accessed,
            vec_from_raw_disqualified,
            rc_retyped: self.rc_retyped,
            boxed_array_elems: boxes.boxed_array_elems,
            isolated_raw_alloc_needs_byte_slice_ref,
            ptr_world: None,
            native_rc: final_native_rc_plan,
            intrusive_native_rc_types,
            intrusive_native_rc_pointees,
            noop_drop_dyn_principals,
            noop_drop_dyn_tys,
        });
        HeapAnalysis {
            plan,
            typed_heap_mode,
            plain_box_only: boxes.plain_box_only,
            windowed_chunk_slice_params: BTreeMap::new(),
            has_int_to_ptr,
        }
    }
}

#[derive(Clone, Copy)]
struct ItemReachRole {
    next_non_rc: bool,
    in_rc_or_sync: bool,
    in_alloc_global_impl: bool,
}

impl<'a, F: std::borrow::Borrow<Func>> HeapReachState<'a, F> {
    fn item_vec_disqualified(&self, item: Option<&LinkItem>) -> bool {
        !self.disqualified_vecs.is_empty()
            && vec_item_ty(item).is_some_and(|vt| self.disqualified_vecs.contains(&vt))
    }

    fn item_rc_retyped(&self, item: Option<&LinkItem>) -> bool {
        !self.retyped_rc_types.is_empty()
            && rc_alloc_slice_item_tys(item).is_some_and(|(rc_in, tail)| {
                self.retyped_rc_types.contains(&rc_in)
                    || tail.is_some_and(|t| self.retyped_rc_types.contains(&t))
            })
    }

    fn skips_hook_item(&self, item: Option<&LinkItem>, policy: InterceptedOpPolicy) -> bool {
        let Some(op) = item_std_op(item) else {
            return false;
        };
        if !policy.is_dead_hook_item(op) {
            return false;
        }
        if crate::analysis::ptr_world::is_vec_op_for_heap(op) && self.item_vec_disqualified(item) {
            return false;
        }
        if op.is_native_rc_or_weak() {
            let Some((_, target)) = classify_native_rc_hook_item(item) else {
                return false;
            };
            let Some(interns) = item.and_then(|i| i.jir.interns()) else {
                return false;
            };
            return hook_target_is_native_rc(
                &interns.types,
                target,
                policy.fat_str(),
                false,
                self.std_crate_ids,
                Some(self.disqualified_rcs),
            );
        }
        !(matches!(
            op,
            StandardOperation::RcAllocSlice | StandardOperation::ArcAllocSlice
        ) && self.item_rc_retyped(item))
    }

    fn enqueue_rc_drop_glues(&mut self, ty_table: &TypeTable, ty: TypeId) {
        let peeled = ty_table.peeled(ty);
        for lookup_ty in [ty, peeled] {
            if let Some(glue) = self.drop_glue_by_ty.get(&lookup_ty) {
                self.bfs.enqueue(glue, true);
            }
        }
    }

    fn enqueue_skipped_rc_drop_item_glues(&mut self, item: &LinkItem) {
        if let Some((pointee, slice_elem)) = native_rc_drop_item_elem_tys(item) {
            if let Some(interns) = item.jir.interns() {
                self.enqueue_rc_drop_glues(&interns.types, pointee);
                if let Some(elem) = slice_elem {
                    self.enqueue_rc_drop_glues(&interns.types, elem);
                }
            }
        }
    }

    fn skips_vec_drop(&self, item: Option<&LinkItem>) -> bool {
        self.op_policy.native_vec()
            && is_noop_global_vec_drop_glue(
                item,
                self.op_policy.native_string(),
                self.op_policy.native_vec(),
            )
            && !self.item_vec_disqualified(item)
    }

    fn visit_native_body(&mut self, body: &NativeBody, from_non_rc: bool) {
        for ident in reach::native_body_idents(body) {
            if ident == "resolve_addr" {
                self.flags.set(HeapReachFlags::HAS_INT_TO_PTR);
            }
            if ident == "ptr_mask" || ident == "ptr_bitop" {
                self.flags.set(HeapReachFlags::W2_PTR_MASK_OR_BITOP);
            }
            if let Some((key, _)) = self.table.get_key_value(ident.as_str()) {
                self.addr_taken_items.insert(key.clone());
                self.bfs.enqueue(key, from_non_rc);
            }
        }
    }

    fn apply_jir_reach_edges(
        &mut self,
        name: &JsName,
        item: &LinkItem,
        interns: &Interns,
        edges: JirReachEdges<'_>,
        role: ItemReachRole,
    ) {
        let ItemReachRole {
            next_non_rc,
            in_rc_or_sync,
            in_alloc_global_impl,
        } = role;
        self.reachable_jir.insert(name.clone());
        if next_non_rc {
            self.reachable_non_rc_jir.insert(name.clone());
        }
        // Traverse callees from JIR so we skip dead fallback bodies of intercepted hooks when
        // enabled.
        for dropped_ty in edges.skipped_rc_drops {
            self.enqueue_rc_drop_glues(&interns.types, dropped_ty);
        }
        for callee in edges.callees {
            let target_entry = self.table.get_key_value(callee);
            let target_item = target_entry.map(|(_, v)| v);
            if self.op_policy.native_string() && is_string_drop_glue(target_item) {
                continue;
            }
            if self.skips_vec_drop(target_item) {
                continue;
            }
            if is_raw_alloc_shim_name(callee) {
                self.flags.raw_alloc_reach.record(next_non_rc);
            }
            if let Some((key, _)) = target_entry {
                self.bfs.enqueue(key, next_non_rc);
            }
        }
        for rname in edges.inlined_refs {
            if let Some((key, ref_item)) = self.table.get_key_value(rname) {
                if self.skips_hook_item(Some(ref_item), self.op_policy) {
                    self.enqueue_skipped_rc_drop_item_glues(ref_item);
                    continue;
                }
                if self.op_policy.native_string() && is_string_drop_glue(Some(ref_item)) {
                    continue;
                }
                if self.skips_vec_drop(Some(ref_item)) {
                    continue;
                }
                self.bfs.enqueue(key, next_non_rc);
            }
        }
        // Also follow non-call references (vtables, statics, fn pointers, drop glue) recorded
        // on the item, excluding intercepted fallback hook symbols and dead MIR fallbacks of
        // natively-lowered intrinsics (e.g. `typed_swap_nonoverlapping`).
        for r in &item.refs {
            if edges.dead_fallbacks.contains(r.as_str()) {
                continue;
            }
            let Some(ref_item) = self.table.get(r) else {
                continue;
            };
            if self.skips_hook_item(Some(ref_item), self.op_policy) {
                self.enqueue_skipped_rc_drop_item_glues(ref_item);
                continue;
            }
            if self.op_policy.native_string() && is_string_drop_glue(Some(ref_item)) {
                continue;
            }
            if self.skips_vec_drop(Some(ref_item))
                || (self.op_policy.native_vec()
                    && is_global_vec_drop_glue(Some(item))
                    && !self.item_vec_disqualified(Some(item))
                    && is_raw_vec_drop_glue(Some(ref_item)))
            {
                continue;
            }
            if self.op_policy.typed_heap()
                && is_global_alloc_impl_item(ref_item)
                && !in_rc_or_sync
                && !in_alloc_global_impl
            {
                // Only follow `Global::alloc_impl_*` / `grow_impl_*` / `shrink_impl_*` if
                // actually referenced in the JIR body (already covered by `jir_callees`).
                continue;
            }
            if self.op_policy.typed_heap() && is_raw_alloc_shim_name(r.as_str()) {
                // Only count raw alloc shims that actually appear in `jir_callees` (avoid
                // stale item.refs from dead branches / pruned hooks).
                continue;
            }
            self.bfs.enqueue(r, next_non_rc);
        }
    }

    fn visit_fallback_item(&mut self, name: &JsName, item: &LinkItem, next_non_rc: bool) {
        // Weak `getrandom` fallbacks only fill an existing byte buffer via
        // `__rt.js_getrandom_bytes` and never allocate, free, retype, or touch Rust heap/array
        // internals; do not poison `HAS_FALLBACK_FN` or `packed_arr_disqualified`.
        if crate::link::compile::is_weak_getrandom_fallback(item) {
            return;
        }
        // Non-JIR or declined item: scan JS conservatively.
        if self.scanned_funcs.insert(name.clone()) {
            if item.kind == ItemKind::Fn {
                self.flags.set(HeapReachFlags::HAS_FALLBACK_FN);
                if item.js.contains("__rt.unscale(")
                    || item.js.contains("__rt.unscale_uninit(")
                    || item.js.contains("__rt.unscale_1_ind(")
                    || item.js.contains("__rt.pod_unbyte_view(")
                    || item.js.contains("__rt.retype(")
                {
                    self.flags.set(HeapReachFlags::HAS_FALLBACK_BYTE_RETYPE);
                }
                if item.js.contains("__rt.nstr_into_vec(")
                    || item.js.contains("mires_str_into_bytes")
                    || item
                        .refs
                        .iter()
                        .any(|r| r.as_str().contains("mires_str_into_bytes"))
                {
                    self.flags.set(HeapReachFlags::NATIVE_STR_INTO_BYTES);
                }
                if item.js.contains("mires_str_from_vec_unchecked")
                    || item
                        .refs
                        .iter()
                        .any(|r| r.as_str().contains("mires_str_from_vec_unchecked"))
                {
                    self.flags.set(HeapReachFlags::NATIVE_STR_FROM_VEC);
                }
                if item.js.contains("mires_str_capacity")
                    || item
                        .refs
                        .iter()
                        .any(|r| r.as_str().contains("mires_str_capacity"))
                {
                    self.flags.set(HeapReachFlags::NATIVE_STR_CAPACITY);
                }
                if item.js.contains("__rt.nv_from_raw_parts(")
                    || item.js.contains("mires_vec_from_raw_parts")
                    || item
                        .refs
                        .iter()
                        .any(|r| r.as_str().contains("mires_vec_from_raw_parts"))
                {
                    self.flags.set(HeapReachFlags::NATIVE_VEC_FROM_RAW_PARTS);
                }
                if item.js.contains("__rt.retype_rc(") {
                    self.rc_retyped.mark_all();
                }
            }
            if item.js.contains("__rt.resolve_addr(") {
                self.flags.set(HeapReachFlags::HAS_INT_TO_PTR);
            }
            if item.js.contains("__rt.ptr_mask(") || item.js.contains("__rt.ptr_bitop(") {
                self.flags.set(HeapReachFlags::W2_PTR_MASK_OR_BITOP);
            }
            if item.js.contains("__rt.alloc(")
                || item.js.contains("__rt.alloc_zeroed(")
                || item.js.contains("__rt.realloc(")
                || item.js.contains("__rt.dealloc(")
            {
                self.flags.raw_alloc_reach.record(next_non_rc);
                if next_non_rc {
                    self.flags
                        .set(HeapReachFlags::HAS_NON_RC_FALLBACK_RAW_ALLOC);
                }
            }
            if item.js.contains("__rt.box(")
                || item.js.contains("__rt.unref(")
                || item.js.contains("__rt.tail_ref(")
                || item.js.contains("__rt.tail_slice(")
            {
                self.box_acc.mark_all_boxed();
            }
            if self.op_policy.native_string()
                && item.kind == ItemKind::Fn
                && (item.debug_path.contains("alloc::string")
                    || item.name.as_str().contains("alloc$string$")
                    || item.js.contains(".vec"))
            {
                if debug_verbose() {
                    eprintln!(
                        "[heap.str_int.fb] name={} path={}",
                        item.name.as_str(),
                        item.debug_path
                    );
                }
                self.flags.set(HeapReachFlags::STRING_INTERNALLY_ACCESSED);
            }
            if self.op_policy.typed_heap() {
                match item.kind {
                    ItemKind::Fn => {
                        self.unboxed_box_disqualified.mark_all();
                    }
                    ItemKind::Static => {
                        if let (Some(static_body), Some(interns)) = (
                            item.jir.body().and_then(|b| b.as_static()),
                            item.jir.interns(),
                        ) {
                            if let Some(set) = self.unboxed_box_disqualified.exact_mut() {
                                collect_embedded_global_boxes(&interns.types, static_body.ty, set);
                            }
                        } else {
                            self.unboxed_box_disqualified.mark_all();
                        }
                    }
                    ItemKind::Vtable => {
                        if let (Some(vt), Some(interns)) = (
                            item.jir.body().and_then(|b| b.as_vtable()),
                            item.jir.interns(),
                        ) {
                            if is_global_box_ty(&interns.types, vt.concrete) {
                                self.unboxed_box_disqualified.insert(vt.concrete);
                            }
                        }
                    }
                    ItemKind::Alloc | ItemKind::Const | ItemKind::Import => {}
                }
            }
            if self.op_policy.native_vec() {
                if item.kind == ItemKind::Fn {
                    self.packed_arr_disqualified.mark_all();
                    self.smi_arr_disqualified.mark_all();
                    self.bare_arr_disqualified.mark_all();
                    if item.debug_path.contains("alloc::vec")
                        || item.name.as_str().contains("alloc$vec$")
                        || item.js.contains(".buf")
                    {
                        if debug_verbose() {
                            eprintln!(
                                "[heap.vec_int.fb] name={} path={}",
                                item.name.as_str(),
                                item.debug_path
                            );
                        }
                        self.vec_internally_accessed.mark_all();
                    }
                } else if item.kind == ItemKind::Static {
                    if let (Some(static_body), Some(interns)) = (
                        item.jir.body().and_then(|b| b.as_static()),
                        item.jir.interns(),
                    ) {
                        if let Some(set) = self.packed_arr_disqualified.exact_mut() {
                            collect_embedded_arr_vecs(&interns.types, interns, static_body.ty, set);
                        }
                        if let Some(set) = self.smi_arr_disqualified.exact_mut() {
                            collect_embedded_smi_vecs(&interns.types, interns, static_body.ty, set);
                        }
                    } else if item.js.contains("_nv_ea") || item.js.contains(".buf") {
                        self.packed_arr_disqualified.mark_all();
                        self.smi_arr_disqualified.mark_all();
                        self.bare_arr_disqualified.mark_all();
                    }
                } else if item.kind == ItemKind::Vtable {
                    if let (Some(vt), Some(interns)) = (
                        item.jir.body().and_then(|b| b.as_vtable()),
                        item.jir.interns(),
                    ) {
                        if let Some(vec_ty) =
                            bare_eligible_vec_ty(&interns.types, interns, vt.concrete)
                        {
                            self.bare_arr_disqualified.insert(vec_ty);
                        }
                    }
                }
            }
            if self.op_policy.native_rc() {
                match item.kind {
                    ItemKind::Fn => {
                        self.native_rc_acc.mark_all();
                    }
                    ItemKind::Static => {
                        if let (Some(static_body), Some(interns)) = (
                            item.jir.body().and_then(|b| b.as_static()),
                            item.jir.interns(),
                        ) {
                            scan_const_tree_for_native_rc(
                                &static_body.init,
                                static_body.ty,
                                &interns.types,
                                self.std_crate_ids,
                                item.name.as_str(),
                                Some(interns),
                                &mut self.native_rc_acc,
                            );
                        } else {
                            self.native_rc_acc.mark_all();
                        }
                    }
                    ItemKind::Vtable | ItemKind::Alloc | ItemKind::Const | ItemKind::Import => {}
                }
            }
            match item.kind {
                ItemKind::Static => {
                    self.dyn_drop_func_facts
                        .merge(scan_static_dyn_drop_facts(item));
                }
                ItemKind::Vtable => {
                    self.dyn_drop_vtables
                        .push((name.clone(), scan_vtable_dyn_drop_fact(item)));
                }
                ItemKind::Fn | ItemKind::Alloc | ItemKind::Const | ItemKind::Import => {}
            }
        }
        let fallback_policy = self.op_policy.with_typed_heap(false);
        for r in &item.refs {
            let Some(ref_item) = self.table.get(r) else {
                continue;
            };
            self.addr_taken_items.insert(r.clone());
            if self.skips_hook_item(Some(ref_item), fallback_policy) {
                self.enqueue_skipped_rc_drop_item_glues(ref_item);
                continue;
            }
            if self.op_policy.native_string() && is_string_drop_glue(Some(ref_item)) {
                continue;
            }
            if self.skips_vec_drop(Some(ref_item)) {
                continue;
            }
            self.bfs.enqueue(r, next_non_rc);
        }
    }

    /// Runs ONLY the per-function scans whose outputs feed the fixpoint loop condition or
    /// `verify_tier_a_isolation` (conversion hooks / `addr_taken_items`, unsized dyn byte access,
    /// `String` internals, `Vec` internals / unowned consumers, and `NativeRc` layout-escape
    /// disqualifiers). All remaining whole-program scans (`box_acc`, `safe_field_ref_params`,
    /// `addr_free`, `packed_arr`, `smi_arr`, `bare_arr`, `unboxed_box`, `int_to_ptr`,
    /// `world2_flags`, `dyn_drop_func_facts`) run once after convergence via
    /// [`ReachOutcome::finish_post_convergence_scans`].
    fn scan_fixpoint_jir_items(
        &mut self,
        ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
        digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
    ) {
        if !self.reachable_jir.is_empty() {
            let jir_items: Vec<(&JsName, &LinkItem, &Func, &Interns)> = self
                .reachable_jir
                .iter()
                .filter_map(|name| {
                    let item = self.table.get(name)?;
                    let func: &Func =
                        std::borrow::Borrow::borrow(self.funcs.get(name)?.as_ref().ok()?);
                    let interns = item.jir.interns()?;
                    Some((name, item, func, interns))
                })
                .collect();
            let skip_native_string = self.op_policy.native_string();
            let skip_native_vec = self.op_policy.native_vec();
            let skip_native_rc = self.op_policy.native_rc();
            let table = self.table;
            let std_crate_ids = self.std_crate_ids;
            let disqualified_vecs = self.disqualified_vecs;

            let cache_ctx = if debug_verbose() {
                None
            } else {
                ram_cache.zip(digests)
            };
            if let Some((cache, d)) = cache_ctx {
                use crate::link::thin_lto::stage2::post_o_cache::{
                    combine_hash, CachedHeapFixpointFnScan,
                };
                use mires_object::jir::hash::Hash128;

                let env_hash = {
                    let mut h = Hasher128::new();
                    h.write(b"mires.heap.fixpoint_env.v1\0");
                    h.write(&[u8::from(skip_native_string), u8::from(skip_native_vec)]);
                    h.write(&(table.len() as u64).to_le_bytes());
                    for (name, item) in table {
                        h.write(&(name.as_str().len() as u64).to_le_bytes());
                        h.write(name.as_str().as_bytes());
                        let conv_tag = match item_std_op(Some(item)) {
                            Some(StandardOperation::NativeVecFromRawParts) => 1u8,
                            Some(StandardOperation::NativeStrIntoBytes) => 2,
                            Some(StandardOperation::NativeStrFromVec) => 3,
                            Some(StandardOperation::NativeStrCapacity) => 4,
                            _ => 0,
                        };
                        h.write(&[conv_tag]);
                    }
                    h.finish()
                };
                let keys: Vec<Option<Hash128>> = jir_items
                    .iter()
                    .map(|&(name, _, _, _)| {
                        d.exact_of(name)
                            .map(|fh| combine_hash(b"mires.heap.fixpoint.fn.v1\0", fh, env_hash))
                    })
                    .collect();
                let probe_keys: Vec<Hash128> = keys.iter().copied().flatten().collect();
                let cached_hits = cache.get_heap_fixpoint_fn_batch(&probe_keys);
                let mut hit_iter = cached_hits.into_iter();
                let mut hit_entries: Vec<std::sync::Arc<CachedHeapFixpointFnScan>> = Vec::new();
                let mut misses: Vec<(usize, Option<Hash128>)> = Vec::new();
                for (idx, key_opt) in keys.into_iter().enumerate() {
                    let hit = key_opt.and_then(|_| hit_iter.next().flatten());
                    if let Some(entry) = hit {
                        hit_entries.push(entry);
                    } else {
                        misses.push((idx, key_opt));
                    }
                }
                let mut pending_chunks: Vec<FixpointScanChunk> = Vec::new();
                if !misses.is_empty() {
                    let jir_ref = &jir_items;
                    let scan_one = |&(idx, key_opt): &(usize, Option<Hash128>)| {
                        let (_, item, func, interns) = jir_ref[idx];
                        let mut local = FixpointScanChunk::default();
                        scan_fixpoint_item_into_chunk(
                            FixpointItemScanCtx {
                                item,
                                func,
                                interns,
                                table,
                                std_crate_ids,
                                disqualified_vecs,
                                skip_native_string,
                                skip_native_vec,
                                skip_native_rc: false,
                            },
                            &mut local,
                        );
                        (key_opt, local)
                    };
                    let scanned: Vec<(Option<Hash128>, FixpointScanChunk)> =
                        if misses.len() > 16 && crate::par::num_threads() > 1 {
                            crate::par::map(&misses, scan_one)
                        } else {
                            misses.iter().map(scan_one).collect()
                        };
                    let mut to_insert: Vec<(Hash128, std::sync::Arc<CachedHeapFixpointFnScan>)> =
                        Vec::with_capacity(scanned.len());
                    for (key_opt, local) in scanned {
                        if let Some(k) = key_opt {
                            let arc = std::sync::Arc::new(CachedHeapFixpointFnScan {
                                flags_bits: local.flags.bits(),
                                raw_alloc_reach: local.flags.raw_alloc_reach,
                                vec_internally_accessed: local.vec_internally_accessed,
                                unowned_vec_consumers: local.unowned_vec_consumers,
                                hook_bits: local.hooks.bits(),
                                rc_retyped_types: local.hooks.rc_retyped_types,
                                addr_taken_items: local.addr_taken_items,
                            });
                            hit_entries.push(std::sync::Arc::clone(&arc));
                            to_insert.push((k, arc));
                        } else {
                            pending_chunks.push(local);
                        }
                    }
                    if !to_insert.is_empty() {
                        cache.insert_heap_fixpoint_fn_batch(to_insert);
                    }
                }
                let rc_partials: Vec<NativeRcAuditAcc> = if skip_native_rc {
                    let n_chunks = (crate::par::num_threads() * 4).clamp(1, jir_items.len().max(1));
                    let chunk_size = jir_items.len().div_ceil(n_chunks);
                    let chunks: Vec<std::ops::Range<usize>> = (0..jir_items.len())
                        .step_by(chunk_size)
                        .map(|start| start..(start + chunk_size).min(jir_items.len()))
                        .collect();
                    let jir_ref = &jir_items;
                    crate::par::map(&chunks, |range| {
                        let mut acc = NativeRcAuditAcc::default();
                        for &(_, item, func, interns) in &jir_ref[range.clone()] {
                            scan_func_for_native_rc_disqualifiers(
                                item,
                                func,
                                interns,
                                table,
                                std_crate_ids,
                                skip_native_vec,
                                skip_native_string,
                                disqualified_vecs,
                                &mut acc,
                            );
                        }
                        acc
                    })
                } else {
                    Vec::new()
                };
                drop(jir_items);
                for acc in rc_partials {
                    self.native_rc_acc.merge(acc);
                }
                for entry in hit_entries {
                    self.flags.merge(HeapReachFlags::from_bits(
                        entry.flags_bits,
                        entry.raw_alloc_reach,
                    ));
                    let mut hooks = ConversionHookFlags::default();
                    hooks.set_bits(entry.hook_bits);
                    self.flags.set_if(
                        HeapReachFlags::NATIVE_VEC_FROM_RAW_PARTS,
                        hooks.has(ConversionHookFlags::NATIVE_VEC_FROM_RAW_PARTS),
                    );
                    self.flags.set_if(
                        HeapReachFlags::NATIVE_STR_INTO_BYTES,
                        hooks.has(ConversionHookFlags::NATIVE_STR_INTO_BYTES),
                    );
                    self.flags.set_if(
                        HeapReachFlags::NATIVE_STR_FROM_VEC,
                        hooks.has(ConversionHookFlags::NATIVE_STR_FROM_VEC),
                    );
                    self.flags.set_if(
                        HeapReachFlags::NATIVE_STR_CAPACITY,
                        hooks.has(ConversionHookFlags::NATIVE_STR_CAPACITY),
                    );
                    match &entry.vec_internally_accessed {
                        TrackedSet::All => self.vec_internally_accessed.mark_all(),
                        TrackedSet::Exact(set) => {
                            if !set.is_empty() {
                                self.vec_internally_accessed
                                    .extend_exact(set.iter().copied());
                            }
                        }
                    }
                    if !entry.unowned_vec_consumers.is_empty() {
                        self.unowned_vec_consumers
                            .extend(entry.unowned_vec_consumers.iter().copied());
                    }
                    if !entry.rc_retyped_types.is_empty() {
                        self.rc_retyped
                            .extend_exact(entry.rc_retyped_types.iter().copied());
                    }
                    if !entry.addr_taken_items.is_empty() {
                        self.addr_taken_items
                            .extend(entry.addr_taken_items.iter().cloned());
                    }
                }
                for chunk in pending_chunks {
                    self.merge_fixpoint_scan_chunk(chunk);
                }
            } else {
                let n_chunks = (crate::par::num_threads() * 4).clamp(1, jir_items.len().max(1));
                let chunk_size = jir_items.len().div_ceil(n_chunks);
                let chunks: Vec<std::ops::Range<usize>> = (0..jir_items.len())
                    .step_by(chunk_size)
                    .map(|start| start..(start + chunk_size).min(jir_items.len()))
                    .collect();
                let jir_ref = &jir_items;
                let partials: Vec<FixpointScanChunk> = crate::par::map(&chunks, |range| {
                    let mut local = FixpointScanChunk::default();
                    for &(_, item, func, interns) in &jir_ref[range.clone()] {
                        scan_fixpoint_item_into_chunk(
                            FixpointItemScanCtx {
                                item,
                                func,
                                interns,
                                table,
                                std_crate_ids,
                                disqualified_vecs,
                                skip_native_string,
                                skip_native_vec,
                                skip_native_rc,
                            },
                            &mut local,
                        );
                    }
                    local
                });
                drop(jir_items);
                for partial in partials {
                    self.merge_fixpoint_scan_chunk(partial);
                }
            }
        }

        self.finish_native_rc_closure();
    }

    fn finish_native_rc_closure(&mut self) {
        if !self.op_policy.native_rc() {
            return;
        }
        let mut seen_interns: HashMap<InternsKey<'_>, &Interns> = HashMap::new();
        for rname in &self.reachable_all {
            if let Some(interns) = self.table.get(rname).and_then(|i| i.jir.interns()) {
                seen_interns
                    .entry(InternsKey::of(interns))
                    .or_insert(interns);
            }
        }
        let unique_interns: Vec<&Interns> = seen_interns.into_values().collect();
        let unique_tables: Vec<&TypeTable> = unique_interns.iter().map(|i| &i.types).collect();
        record_addr_taken_rc_hooks(
            &mut self.native_rc_acc,
            &self.addr_taken_items,
            self.table,
            self.std_crate_ids,
        );
        self.native_rc_disqualified = close_disqualified_rcs(
            &self.native_rc_acc,
            &unique_tables,
            self.op_policy.fat_str(),
            false,
            self.std_crate_ids,
        );
        let has_fallback_fn = self.flags.has(HeapReachFlags::HAS_FALLBACK_FN);
        self.native_rc_plan = close_native_rc_plan(
            &self.native_rc_acc,
            &self.native_rc_disqualified,
            &unique_tables,
            self.op_policy.fat_str(),
            false,
            self.std_crate_ids,
            has_fallback_fn,
        );
        let (intrusive_handles, intrusive_pointees) = close_intrusive_native_rc(
            &self.native_rc_acc,
            &unique_interns,
            &self.native_rc_disqualified,
            &self.native_rc_plan,
            self.op_policy.fat_str(),
            false,
            self.std_crate_ids,
            has_fallback_fn || self.byte_views.raw_byte_derefs(),
        );
        self.intrusive_native_rc_types = intrusive_handles;
        self.intrusive_native_rc_pointees = intrusive_pointees;
    }

    fn merge_fixpoint_scan_chunk(&mut self, partial: FixpointScanChunk) {
        self.flags.merge(partial.flags);
        self.flags.set_if(
            HeapReachFlags::NATIVE_VEC_FROM_RAW_PARTS,
            partial
                .hooks
                .has(ConversionHookFlags::NATIVE_VEC_FROM_RAW_PARTS),
        );
        self.flags.set_if(
            HeapReachFlags::NATIVE_STR_INTO_BYTES,
            partial
                .hooks
                .has(ConversionHookFlags::NATIVE_STR_INTO_BYTES),
        );
        self.flags.set_if(
            HeapReachFlags::NATIVE_STR_FROM_VEC,
            partial.hooks.has(ConversionHookFlags::NATIVE_STR_FROM_VEC),
        );
        self.flags.set_if(
            HeapReachFlags::NATIVE_STR_CAPACITY,
            partial.hooks.has(ConversionHookFlags::NATIVE_STR_CAPACITY),
        );
        self.vec_internally_accessed
            .merge(partial.vec_internally_accessed);
        self.unowned_vec_consumers
            .extend(partial.unowned_vec_consumers);
        self.native_rc_acc.merge(partial.native_rc_acc);
        self.rc_retyped.extend_exact(partial.hooks.rc_retyped_types);
        self.addr_taken_items.extend(partial.addr_taken_items);
    }

    fn into_outcome(self) -> ReachOutcome {
        let visited_vtables = self
            .vtables
            .iter()
            .filter(|&(_, &vname)| {
                self.bfs.visited_rc.contains(vname) || self.bfs.visited_non_rc.contains(vname)
            })
            .map(|(&key, &vname)| (key, vname.clone()))
            .collect();
        ReachOutcome {
            byte_views: self.byte_views,
            typed_heap_enabled: self.op_policy.typed_heap(),
            fat_str: self.op_policy.fat_str(),
            flags: self.flags,
            box_acc: self.box_acc,
            vec_internally_accessed: self.vec_internally_accessed,
            unowned_vec_consumers: self.unowned_vec_consumers,
            native_rc_disqualified: self.native_rc_disqualified,
            native_rc_plan: self.native_rc_plan,
            intrusive_native_rc_types: self.intrusive_native_rc_types,
            intrusive_native_rc_pointees: self.intrusive_native_rc_pointees,
            rc_retyped: self.rc_retyped,
            reachable_all: self.reachable_all,
            reachable_jir: self.reachable_jir,
            reachable_non_rc_jir: self.reachable_non_rc_jir,
            addr_taken_items: self.addr_taken_items,
            visited_vtables,
            packed_arr_candidates: self.packed_arr_candidates,
            packed_arr_disqualified: self.packed_arr_disqualified,
            smi_arr_adt_contained: self.smi_arr_adt_contained,
            smi_arr_cloned: self.smi_arr_cloned,
            smi_arr_stack_pushed: self.smi_arr_stack_pushed,
            smi_arr_stack_popped: self.smi_arr_stack_popped,
            smi_arr_stack_bulk: self.smi_arr_stack_bulk,
            smi_arr_disqualified: self.smi_arr_disqualified,
            bare_arr_disqualified: self.bare_arr_disqualified,
            unboxed_box_candidates: self.unboxed_box_candidates,
            unboxed_box_disqualified: self.unboxed_box_disqualified,
            dyn_drop_func_facts: self.dyn_drop_func_facts,
            dyn_drop_vtables: self.dyn_drop_vtables,
            solved_addr_free: self.solved_addr_free,
        }
    }
}

impl ReachOutcome {
    /// Runs the post-convergence whole-program scans (`box_acc`, `safe_field_ref_params`,
    /// `addr_free`, `packed_arr`, `smi_arr`, `bare_arr`, `unboxed_box`, `int_to_ptr`,
    /// `world2_flags`) once after the heap mode fixpoint has converged.
    #[expect(
        clippy::too_many_lines,
        reason = "batched post-convergence per-function scan with daemon RAM cache lookup and deterministic merge"
    )]
    fn finish_post_convergence_scans<F: std::borrow::Borrow<Func>>(
        &mut self,
        input: PostConvergenceScanInput<'_, F>,
    ) {
        if self.reachable_jir.is_empty() {
            return;
        }
        let PostConvergenceScanInput {
            table,
            funcs,
            op_policy,
            pod_flat,
            compute_addr_free,
            ram_cache,
            digests,
        } = input;
        let jir_items: Vec<(&JsName, &LinkItem, &Func, &Interns)> = self
            .reachable_jir
            .iter()
            .filter_map(|name| {
                let item = table.get(name)?;
                let func: &Func = std::borrow::Borrow::borrow(funcs.get(name)?.as_ref().ok()?);
                let interns = item.jir.interns()?;
                Some((name, item, func, interns))
            })
            .collect();
        let mut tail_ptr_maps: HashMap<TypeTableKey<'_>, HashMap<TypeId, TypeId>> = HashMap::new();
        for &(_, _, _, interns) in &jir_items {
            let key = TypeTableKey::of(&interns.types);
            tail_ptr_maps.entry(key).or_insert_with(|| {
                let ty_table = &interns.types;
                let mut map = HashMap::new();
                for desc in ty_table.iter() {
                    if let Some(pt) = value::pointee_of(ty_table, desc.id) {
                        if ty_table.unsized_tail(pt).is_some() {
                            map.insert(desc.id, pt);
                        }
                    }
                }
                if op_policy.native_vec() {
                    collect_adt_contained_smi_vecs(
                        ty_table,
                        interns,
                        &mut self.smi_arr_adt_contained,
                    );
                }
                map
            });
        }
        let safe_field_ref_params = compute_safe_field_ref_params(&jir_items);
        if compute_addr_free {
            let reachable_vtables: Vec<((TypeId, Option<DefinitionId>), &LinkItem)> = self
                .visited_vtables
                .iter()
                .filter_map(|((ty, key), vname)| {
                    table.get(vname).map(|item| {
                        (
                            (*ty, key.map(mires_object::jir::semantic::TraitRefKey::def)),
                            item,
                        )
                    })
                })
                .collect();
            let std_crate_ids = collect_std_crate_ids(table);
            self.solved_addr_free = addr_free::compute_addr_free_ref_params_with_vtables(
                &jir_items,
                &reachable_vtables,
                &std_crate_ids,
            );
        }
        let skip_native_vec = op_policy.native_vec();
        let typed_heap_enabled = op_policy.typed_heap();

        if let (Some(cache), Some(d)) = (ram_cache, digests) {
            if !debug_verbose() {
                use crate::link::thin_lto::stage2::post_o_cache::{
                    combine_hash, hash_pod_flat_plan, CachedHeapPostConvFnScan,
                };
                use mires_object::jir::hash::Hash128;

                let env_hash = {
                    let mut h = Hasher128::new();
                    h.write(b"mires.heap.post_conv_env.v1\0");
                    h.write(&[u8::from(skip_native_vec), u8::from(typed_heap_enabled)]);
                    match pod_flat {
                        Some(pf) => {
                            h.write(&[1]);
                            hash_pod_flat_plan(&mut h, pf);
                        }
                        None => h.write(&[0]),
                    }
                    let mask_bits = |mask: crate::analysis::vocab::ParamMask<_>| -> u64 {
                        let mut bits = 0u64;
                        for i in 0..64usize {
                            if mask.contains(i) {
                                bits |= 1u64 << i;
                            }
                        }
                        bits
                    };
                    h.write(&(safe_field_ref_params.no_raw_no_ret.len() as u64).to_le_bytes());
                    for (name, &mask) in &safe_field_ref_params.no_raw_no_ret {
                        h.write(&(name.as_str().len() as u64).to_le_bytes());
                        h.write(name.as_str().as_bytes());
                        h.write(&mask_bits(mask).to_le_bytes());
                    }
                    h.write(&(safe_field_ref_params.no_raw_may_ret.len() as u64).to_le_bytes());
                    for (name, &mask) in &safe_field_ref_params.no_raw_may_ret {
                        h.write(&(name.as_str().len() as u64).to_le_bytes());
                        h.write(name.as_str().as_bytes());
                        h.write(&mask_bits(mask).to_le_bytes());
                    }
                    h.finish()
                };
                let keys: Vec<Option<Hash128>> = jir_items
                    .iter()
                    .map(|&(name, _, _, _)| {
                        d.exact_of(name)
                            .map(|fh| combine_hash(b"mires.heap.post_conv.fn.v1\0", fh, env_hash))
                    })
                    .collect();
                let probe_keys: Vec<Hash128> = keys.iter().copied().flatten().collect();
                let cached_hits = cache.get_heap_post_conv_fn_batch(&probe_keys);
                let mut hit_iter = cached_hits.into_iter();
                let mut hit_entries: Vec<std::sync::Arc<CachedHeapPostConvFnScan>> = Vec::new();
                let mut misses: Vec<(usize, Option<Hash128>)> = Vec::new();
                for (idx, key_opt) in keys.into_iter().enumerate() {
                    let hit = key_opt.and_then(|_| hit_iter.next().flatten());
                    if let Some(entry) = hit {
                        hit_entries.push(entry);
                    } else {
                        misses.push((idx, key_opt));
                    }
                }
                let scanned_misses: Vec<(Option<Hash128>, PostConvScanChunk<'_>)> =
                    if !misses.is_empty() {
                        let jir_ref = &jir_items;
                        let tail_ref = &tail_ptr_maps;
                        let safe_refs = &safe_field_ref_params;
                        let scan_one = |&(idx, key_opt): &(usize, Option<Hash128>)| {
                            let (_, item, func, interns) = jir_ref[idx];
                            let mut local = PostConvScanChunk::default();
                            let is_drop_glue =
                                matches!(item.jir.semantic(), Some(BodySemantic::DropGlue { .. }));
                            let tail_key = TypeTableKey::of(&interns.types);
                            scan_func_for_boxes_with_tails(
                                BoxScanEnv {
                                    func,
                                    table: &interns.types,
                                    interns,
                                    is_drop_glue,
                                    tail_ptrs: tail_ref.get(&tail_key),
                                    pod_flat,
                                },
                                Some(safe_refs),
                                &mut local.box_acc,
                            );
                            scan_post_conv_item_into_chunk(
                                PostConvItemScanCtx {
                                    item,
                                    func,
                                    interns,
                                    skip_native_vec,
                                    typed_heap_enabled,
                                    pod_flat,
                                },
                                &mut local,
                            );
                            (key_opt, local)
                        };
                        if misses.len() > 16 && crate::par::num_threads() > 1 {
                            crate::par::map(&misses, scan_one)
                        } else {
                            misses.iter().map(scan_one).collect()
                        }
                    } else {
                        Vec::new()
                    };
                let mut to_insert: Vec<(Hash128, std::sync::Arc<CachedHeapPostConvFnScan>)> =
                    Vec::with_capacity(scanned_misses.len());
                for (key_opt, local) in scanned_misses {
                    let unboxed_cands: BTreeMap<TypeId, (DefinitionId, Vec<TypeId>)> = local
                        .unboxed_box_candidates
                        .iter()
                        .map(|(&ty, meta)| (ty, (meta.pointee_def, meta.inner_boxes.clone())))
                        .collect();
                    let arc = std::sync::Arc::new(CachedHeapPostConvFnScan {
                        box_acc: local.box_acc,
                        has_int_to_ptr: local.flags.has(HeapReachFlags::HAS_INT_TO_PTR),
                        world2_flags: local.world2_flags,
                        packed_arr_candidates: local.packed_arr_candidates,
                        packed_arr_disqualified: local.packed_arr_disqualified,
                        smi_arr_cloned: local.smi_arr_cloned,
                        smi_arr_stack_pushed: local.smi_arr_stack_pushed,
                        smi_arr_stack_popped: local.smi_arr_stack_popped,
                        smi_arr_stack_bulk: local.smi_arr_stack_bulk,
                        smi_arr_disqualified: local.smi_arr_disqualified,
                        bare_arr_disqualified: local.bare_arr_disqualified,
                        unboxed_box_candidates: unboxed_cands,
                        unboxed_box_disqualified: local.unboxed_box_disqualified,
                    });
                    if let Some(k) = key_opt {
                        to_insert.push((k, std::sync::Arc::clone(&arc)));
                    }
                    hit_entries.push(arc);
                }
                if !to_insert.is_empty() {
                    cache.insert_heap_post_conv_fn_batch(to_insert);
                }
                let dyn_drop_partials: Vec<DynDropFuncFacts> = if jir_items.len() > 16
                    && crate::par::num_threads() > 1
                {
                    let n_chunks = (crate::par::num_threads() * 4).clamp(1, jir_items.len().max(1));
                    let chunk_size = jir_items.len().div_ceil(n_chunks);
                    let chunks: Vec<std::ops::Range<usize>> = (0..jir_items.len())
                        .step_by(chunk_size)
                        .map(|start| start..(start + chunk_size).min(jir_items.len()))
                        .collect();
                    let jir_ref = &jir_items;
                    crate::par::map(&chunks, |range| {
                        let mut acc = DynDropFuncFacts::default();
                        for &(_, item, func, interns) in &jir_ref[range.clone()] {
                            acc.merge(scan_func_dyn_drop_facts(item, func, interns));
                        }
                        acc
                    })
                } else {
                    let mut acc = DynDropFuncFacts::default();
                    for &(_, item, func, interns) in &jir_items {
                        acc.merge(scan_func_dyn_drop_facts(item, func, interns));
                    }
                    vec![acc]
                };
                for acc in dyn_drop_partials {
                    self.dyn_drop_func_facts.merge(acc);
                }
                drop(tail_ptr_maps);
                drop(jir_items);
                for entry in hit_entries {
                    self.box_acc.merge_ref(&entry.box_acc);
                    if entry.has_int_to_ptr {
                        self.flags.set(HeapReachFlags::HAS_INT_TO_PTR);
                    }
                    self.flags.merge_world2(entry.world2_flags);
                    if !entry.packed_arr_candidates.is_empty() {
                        self.packed_arr_candidates
                            .extend(entry.packed_arr_candidates.iter().copied());
                    }
                    if !entry.packed_arr_disqualified.is_empty() {
                        self.packed_arr_disqualified
                            .extend_exact(entry.packed_arr_disqualified.iter().copied());
                    }
                    if !entry.smi_arr_cloned.is_empty() {
                        self.smi_arr_cloned
                            .extend(entry.smi_arr_cloned.iter().copied());
                    }
                    if !entry.smi_arr_stack_pushed.is_empty() {
                        self.smi_arr_stack_pushed
                            .extend(entry.smi_arr_stack_pushed.iter().copied());
                    }
                    if !entry.smi_arr_stack_popped.is_empty() {
                        self.smi_arr_stack_popped
                            .extend(entry.smi_arr_stack_popped.iter().copied());
                    }
                    if !entry.smi_arr_stack_bulk.is_empty() {
                        self.smi_arr_stack_bulk
                            .extend(entry.smi_arr_stack_bulk.iter().copied());
                    }
                    if !entry.smi_arr_disqualified.is_empty() {
                        self.smi_arr_disqualified
                            .extend_exact(entry.smi_arr_disqualified.iter().copied());
                    }
                    if !entry.bare_arr_disqualified.is_empty() {
                        self.bare_arr_disqualified
                            .extend_exact(entry.bare_arr_disqualified.iter().copied());
                    }
                    for (&box_ty, (pointee_def, inner_boxes)) in &entry.unboxed_box_candidates {
                        self.unboxed_box_candidates
                            .entry(box_ty)
                            .or_insert_with(|| UnboxedBoxMeta {
                                pointee_def: *pointee_def,
                                inner_boxes: inner_boxes.clone(),
                            });
                    }
                    if !entry.unboxed_box_disqualified.is_empty() {
                        self.unboxed_box_disqualified
                            .extend_exact(entry.unboxed_box_disqualified.iter().copied());
                    }
                }
                return;
            }
        }

        let n_chunks = (crate::par::num_threads() * 4).clamp(1, jir_items.len().max(1));
        let chunk_size = jir_items.len().div_ceil(n_chunks);
        let chunks: Vec<std::ops::Range<usize>> = (0..jir_items.len())
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(jir_items.len()))
            .collect();
        let jir_ref = &jir_items;
        let tail_ref = &tail_ptr_maps;
        let safe_refs = &safe_field_ref_params;
        let partials: Vec<PostConvScanChunk<'_>> = crate::par::map(&chunks, |range| {
            let mut local = PostConvScanChunk::default();
            for &(_, item, func, interns) in &jir_ref[range.clone()] {
                let is_drop_glue =
                    matches!(item.jir.semantic(), Some(BodySemantic::DropGlue { .. }));
                let tail_key = TypeTableKey::of(&interns.types);
                scan_func_for_boxes_with_tails(
                    BoxScanEnv {
                        func,
                        table: &interns.types,
                        interns,
                        is_drop_glue,
                        tail_ptrs: tail_ref.get(&tail_key),
                        pod_flat,
                    },
                    Some(safe_refs),
                    &mut local.box_acc,
                );
                scan_post_conv_item_into_chunk(
                    PostConvItemScanCtx {
                        item,
                        func,
                        interns,
                        skip_native_vec,
                        typed_heap_enabled,
                        pod_flat,
                    },
                    &mut local,
                );
            }
            local
        });
        for partial in partials {
            self.merge_post_conv_scan_chunk(partial);
        }
    }

    fn merge_post_conv_scan_chunk(&mut self, partial: PostConvScanChunk<'_>) {
        self.box_acc.merge(partial.box_acc);
        self.flags.merge(partial.flags);
        self.flags.merge_world2(partial.world2_flags);
        self.packed_arr_candidates
            .extend(partial.packed_arr_candidates);
        self.packed_arr_disqualified
            .extend_exact(partial.packed_arr_disqualified);
        self.smi_arr_cloned.extend(partial.smi_arr_cloned);
        self.smi_arr_stack_pushed
            .extend(partial.smi_arr_stack_pushed);
        self.smi_arr_stack_popped
            .extend(partial.smi_arr_stack_popped);
        self.smi_arr_stack_bulk.extend(partial.smi_arr_stack_bulk);
        self.smi_arr_disqualified
            .extend_exact(partial.smi_arr_disqualified);
        let _ = partial.has_react_memo_anchor;
        self.bare_arr_disqualified
            .extend_exact(partial.bare_arr_disqualified);
        for (box_ty, meta) in partial.unboxed_box_candidates {
            self.unboxed_box_candidates.entry(box_ty).or_insert(meta);
        }
        self.unboxed_box_disqualified
            .extend_exact(partial.unboxed_box_disqualified);
        self.dyn_drop_func_facts.merge(partial.dyn_drop_func_facts);
    }
}

#[derive(Default)]
struct FixpointScanChunk {
    flags: HeapReachFlags,
    vec_internally_accessed: TrackedSet<TypeId>,
    unowned_vec_consumers: BTreeSet<TypeId>,
    native_rc_acc: NativeRcAuditAcc,
    hooks: ConversionHookFlags,
    addr_taken_items: BTreeSet<JsName>,
}

struct FixpointItemScanCtx<'a, 's> {
    item: &'a LinkItem,
    func: &'a Func,
    interns: &'a Interns,
    table: &'a BTreeMap<JsName, LinkItem>,
    std_crate_ids: &'s BTreeSet<u64>,
    disqualified_vecs: &'a BTreeSet<TypeId>,
    skip_native_string: bool,
    skip_native_vec: bool,
    skip_native_rc: bool,
}

fn scan_fixpoint_item_into_chunk(ctx: FixpointItemScanCtx<'_, '_>, local: &mut FixpointScanChunk) {
    scan_func_for_conversion_hooks_and_addr_taken(
        ctx.func,
        ctx.interns,
        ctx.table,
        &mut local.hooks,
        &mut local.addr_taken_items,
    );
    if !local.flags.has(HeapReachFlags::HAS_FALLBACK_BYTE_RETYPE)
        && func_has_unsized_dyn_byte_access(ctx.func, &ctx.interns.types, ctx.interns)
    {
        local.flags.set(HeapReachFlags::HAS_FALLBACK_BYTE_RETYPE);
    }
    if ctx.skip_native_string
        && !matches!(
            item_std_op(Some(ctx.item)),
            Some(
                StandardOperation::BoxNew
                    | StandardOperation::TypedAlloc
                    | StandardOperation::TypedRealloc
                    | StandardOperation::TypedDealloc
            )
        )
    {
        if debug_verbose() {
            if let Some(reason) =
                containers::describe_string_internals_use(ctx.func, &ctx.interns.types, ctx.interns)
            {
                eprintln!(
                    "[heap.str_int.jir] name={} path={} reason={reason}",
                    ctx.item.name.as_str(),
                    ctx.item.debug_path
                );
                local.flags.set(HeapReachFlags::STRING_INTERNALLY_ACCESSED);
            }
        } else if func_uses_string_internals(ctx.func, &ctx.interns.types, ctx.interns) {
            local.flags.set(HeapReachFlags::STRING_INTERNALLY_ACCESSED);
        }
    }
    if ctx.skip_native_vec {
        let before_len = local.vec_internally_accessed.exact_len();
        let before_all = local.vec_internally_accessed.is_all();
        collect_vec_internals_uses(
            ctx.func,
            &ctx.interns.types,
            ctx.interns,
            &mut local.vec_internally_accessed,
        );
        if debug_verbose()
            && (local.vec_internally_accessed.exact_len() > before_len
                || local.vec_internally_accessed.is_all() != before_all)
        {
            if let Some(reason) =
                containers::describe_vec_internals_use(ctx.func, &ctx.interns.types, ctx.interns)
            {
                eprintln!(
                    "[heap.vec_int.jir] name={} path={} reason={reason}",
                    ctx.item.name.as_str(),
                    ctx.item.debug_path
                );
            }
        }
        collect_unowned_vec_consumers(
            ctx.item,
            ctx.func,
            &ctx.interns.types,
            ctx.interns,
            &mut local.unowned_vec_consumers,
        );
    }
    if ctx.skip_native_rc {
        scan_func_for_native_rc_disqualifiers(
            ctx.item,
            ctx.func,
            ctx.interns,
            ctx.table,
            ctx.std_crate_ids,
            ctx.skip_native_vec,
            ctx.skip_native_string,
            ctx.disqualified_vecs,
            &mut local.native_rc_acc,
        );
    }
}

#[derive(Default)]
struct PostConvScanChunk<'a> {
    box_acc: BoxScanAcc,
    flags: HeapReachFlags,
    world2_flags: World2FuncFlags,
    packed_arr_candidates: BTreeSet<TypeId>,
    packed_arr_disqualified: BTreeSet<TypeId>,
    smi_arr_cloned: BTreeSet<TypeId>,
    smi_arr_stack_pushed: BTreeSet<TypeId>,
    smi_arr_stack_popped: BTreeSet<TypeId>,
    smi_arr_stack_bulk: BTreeSet<TypeId>,
    smi_arr_disqualified: BTreeSet<TypeId>,
    bare_arr_disqualified: BTreeSet<TypeId>,
    has_react_memo_anchor: bool,
    unboxed_box_candidates: BTreeMap<TypeId, UnboxedBoxMeta>,
    unboxed_box_disqualified: BTreeSet<TypeId>,
    dyn_drop_func_facts: DynDropFuncFacts,
    embedded_arr_vec_cache: EmbeddedArrVecCache<'a>,
    embedded_smi_vec_cache: EmbeddedSmiVecCache<'a>,
    embedded_box_cache: EmbeddedGlobalBoxCache<'a>,
}

struct PostConvItemScanCtx<'a> {
    item: &'a LinkItem,
    func: &'a Func,
    interns: &'a Interns,
    skip_native_vec: bool,
    typed_heap_enabled: bool,
    pod_flat: Option<&'a PodFlatPlan>,
}

fn scan_post_conv_item_into_chunk<'a>(
    ctx: PostConvItemScanCtx<'a>,
    local: &mut PostConvScanChunk<'a>,
) {
    local
        .dyn_drop_func_facts
        .merge(scan_func_dyn_drop_facts(ctx.item, ctx.func, ctx.interns));
    if !local.flags.has(HeapReachFlags::HAS_INT_TO_PTR)
        && scan_func_for_int_to_ptr(ctx.func, &ctx.interns.types, ctx.interns)
    {
        local.flags.set(HeapReachFlags::HAS_INT_TO_PTR);
    }
    if !local.world2_flags.is_all() {
        local.world2_flags.merge(scan_func_for_world2_flags(
            ctx.func,
            &ctx.interns.types,
            ctx.interns,
        ));
    }
    if ctx.skip_native_vec {
        scan_func_for_packed_arr_vecs_cached(
            ctx.func,
            &ctx.interns.types,
            ctx.interns,
            &mut local.packed_arr_candidates,
            &mut local.packed_arr_disqualified,
            &mut local.embedded_arr_vec_cache,
        );
        scan_func_for_smi_arr_vecs_cached(
            ctx.item,
            ctx.func,
            &ctx.interns.types,
            ctx.interns,
            &mut local.smi_arr_cloned,
            &mut local.smi_arr_disqualified,
            &mut local.embedded_smi_vec_cache,
        );
        scan_func_for_smi_stack_vecs(
            ctx.func,
            &ctx.interns.types,
            ctx.interns,
            &mut local.smi_arr_stack_pushed,
            &mut local.smi_arr_stack_popped,
            &mut local.smi_arr_stack_bulk,
        );
        scan_func_for_bare_arr_vecs_cached(
            ctx.item,
            ctx.func,
            &ctx.interns.types,
            ctx.interns,
            &mut local.bare_arr_disqualified,
            &mut local.has_react_memo_anchor,
            &mut local.embedded_arr_vec_cache,
            &mut local.embedded_smi_vec_cache,
        );
    }
    if ctx.typed_heap_enabled {
        scan_func_for_unboxed_boxes_cached(
            ctx.item,
            ctx.func,
            &ctx.interns.types,
            ctx.interns,
            ctx.pod_flat,
            &mut UnboxedBoxScanOut {
                candidates: &mut local.unboxed_box_candidates,
                disqualified: &mut local.unboxed_box_disqualified,
                cache: &mut local.embedded_box_cache,
            },
        );
    }
}

struct ReachInputs<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &'a BTreeMap<JsName, NativeBody>,
    vtables: &'a BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &'a JsName>,
    drop_glue_by_ty: &'a BTreeMap<TypeId, JsName>,
    std_crate_ids: &'a BTreeSet<u64>,
    opts: &'a Opts,
    byte_views: ByteViewPlan,
    op_policy: InterceptedOpPolicy,
    disqualified_vecs: &'a BTreeSet<TypeId>,
    disqualified_rcs: &'a BTreeSet<TypeId>,
    retyped_rc_types: &'a BTreeSet<TypeId>,
    ram_cache: Option<&'a crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
    digests: Option<&'a crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
}

struct JirReachEdges<'a> {
    callees: Vec<&'a str>,
    skipped_rc_drops: Vec<TypeId>,
    inlined_refs: BTreeSet<&'a str>,
    dead_fallbacks: BTreeSet<&'a str>,
}

#[derive(Clone, Copy)]
struct JirReachEdgeCtx<'a> {
    op_policy: InterceptedOpPolicy,
    disqualified_vecs: &'a BTreeSet<TypeId>,
    disqualified_rcs: &'a BTreeSet<TypeId>,
    std_crate_ids: &'a BTreeSet<u64>,
    vtables: &'a BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &'a JsName>,
}

fn extract_jir_reach_edges<'a>(
    func: &Func,
    interns: &'a Interns,
    ctx: JirReachEdgeCtx<'a>,
) -> JirReachEdges<'a> {
    let reached = reachable_blocks(func, &interns.types);
    let (callees, skipped_rc_drops) = jir_callees_with_reached(
        func,
        interns,
        &reached,
        ctx.op_policy,
        |vt| ctx.disqualified_vecs.contains(&vt),
        |target| {
            hook_target_is_native_rc(
                &interns.types,
                target,
                ctx.op_policy.fat_str(),
                false,
                ctx.std_crate_ids,
                Some(ctx.disqualified_rcs),
            )
        },
    );
    let mut inlined_refs: BTreeSet<&'a str> = BTreeSet::new();
    for &b_id in &reached {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    from,
                    to,
                    ..
                } => {
                    collect_unsize_vtables_with(
                        &interns.types,
                        *from,
                        *to,
                        &mut |concrete, principal| {
                            ctx.vtables.get(&(concrete, principal)).map(|n| n.as_str())
                        },
                        &mut inlined_refs,
                        0,
                    );
                    if let Some(desc) = interns.types.get(interns.types.peeled(*from)) {
                        match &desc.kind {
                            TypeKind::FnDef {
                                instance: Some(r), ..
                            }
                            | TypeKind::Closure {
                                fn_pointer_shim: Some(r),
                                ..
                            } => {
                                if let Some(s) = interns.str(r.link_name) {
                                    inlined_refs.insert(s);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                OpKind::Const(tree) => {
                    let _ = crate::analysis::std_index::visit_const_tree_refs(tree, &mut |r| {
                        let link = match r {
                            crate::analysis::std_index::ConstTreeRef::Global(
                                mires_object::jir::semantic::GlobalReference::Function(d),
                            ) => interns.str(d.link_name),
                            crate::analysis::std_index::ConstTreeRef::Global(
                                mires_object::jir::semantic::GlobalReference::Static(d),
                            )
                            | crate::analysis::std_index::ConstTreeRef::StaticAccess(d) => {
                                interns.str(d.link_name)
                            }
                            crate::analysis::std_index::ConstTreeRef::Vtable(v) => interns.str(v),
                            crate::analysis::std_index::ConstTreeRef::Global(
                                mires_object::jir::semantic::GlobalReference::Type(_),
                            ) => None,
                        };
                        if let Some(s) = link {
                            inlined_refs.insert(s);
                        }
                        std::ops::ControlFlow::<()>::Continue(())
                    });
                }
                OpKind::VtableEq { vtable, .. } => {
                    if let Some(s) = interns.str(*vtable) {
                        inlined_refs.insert(s);
                    }
                }
                _ => {}
            }
        }
    }
    let dead_fallbacks = dead_inline_intrinsic_fallbacks_with_reached(func, interns, &reached);
    JirReachEdges {
        callees,
        skipped_rc_drops,
        inlined_refs,
        dead_fallbacks,
    }
}

fn run_reachability<F: std::borrow::Borrow<Func>>(inputs: ReachInputs<'_, F>) -> ReachOutcome {
    let mut state = HeapReachState {
        table: inputs.table,
        funcs: inputs.funcs,
        native_bodies: inputs.native_bodies,
        vtables: inputs.vtables,
        drop_glue_by_ty: inputs.drop_glue_by_ty,
        std_crate_ids: inputs.std_crate_ids,
        byte_views: inputs.byte_views,
        op_policy: inputs.op_policy,
        disqualified_vecs: inputs.disqualified_vecs,
        disqualified_rcs: inputs.disqualified_rcs,
        retyped_rc_types: inputs.retyped_rc_types,
        bfs: TwoColorBfs::new(reach::root_seeds(inputs.table, inputs.opts.roots(), false)),
        flags: HeapReachFlags::default(),
        box_acc: BoxScanAcc::default(),
        vec_internally_accessed: TrackedSet::empty(),
        unowned_vec_consumers: BTreeSet::new(),
        native_rc_acc: NativeRcAuditAcc::default(),
        native_rc_disqualified: TrackedSet::empty(),
        native_rc_plan: NativeRcPlan::conservative(),
        intrusive_native_rc_types: BTreeSet::new(),
        intrusive_native_rc_pointees: BTreeSet::new(),
        rc_retyped: TrackedSet::empty(),
        reachable_all: BTreeSet::new(),
        reachable_jir: BTreeSet::new(),
        reachable_non_rc_jir: BTreeSet::new(),
        addr_taken_items: BTreeSet::new(),
        packed_arr_candidates: BTreeSet::new(),
        packed_arr_disqualified: TrackedSet::empty(),
        smi_arr_adt_contained: BTreeSet::new(),
        smi_arr_cloned: BTreeSet::new(),
        smi_arr_stack_pushed: BTreeSet::new(),
        smi_arr_stack_popped: BTreeSet::new(),
        smi_arr_stack_bulk: BTreeSet::new(),
        smi_arr_disqualified: TrackedSet::empty(),
        bare_arr_disqualified: TrackedSet::empty(),
        unboxed_box_candidates: BTreeMap::new(),
        unboxed_box_disqualified: TrackedSet::empty(),
        dyn_drop_func_facts: DynDropFuncFacts::default(),
        dyn_drop_vtables: Vec::new(),
        solved_addr_free: addr_free::SolvedAddrFreeRefParams::default(),
        scanned_funcs: BTreeSet::new(),
    };

    let pop_policy = state.op_policy.with_typed_heap(false);
    let par_enabled = crate::par::num_threads() > 1;
    loop {
        let wave = state.bfs.drain_wave();
        if wave.is_empty() {
            break;
        }
        // Pre-identify JIR items in this BFS wave so `extract_jir_reach_edges` runs in parallel
        // without changing FIFO traversal order.
        let mut jir_targets: Vec<(&Func, &Interns)> = Vec::new();
        for (name, _) in &wave {
            if state.native_bodies.contains_key(name) {
                continue;
            }
            let Some(item) = state.table.get(name) else {
                continue;
            };
            if item.kind == ItemKind::Alloc
                || state.skips_hook_item(Some(item), pop_policy)
                || (state.op_policy.native_string() && is_string_drop_glue(Some(item)))
                || state.skips_vec_drop(Some(item))
            {
                continue;
            }
            let func_opt = state
                .funcs
                .get(name)
                .and_then(|r| r.as_ref().ok())
                .map(std::borrow::Borrow::borrow);
            if let (Some(func), Some(interns)) = (func_opt, item.jir.interns()) {
                jir_targets.push((func, interns));
            }
        }
        let edge_ctx = JirReachEdgeCtx {
            op_policy: state.op_policy,
            disqualified_vecs: state.disqualified_vecs,
            disqualified_rcs: state.disqualified_rcs,
            std_crate_ids: state.std_crate_ids,
            vtables: state.vtables,
        };
        let mut extracted_edges = if par_enabled && jir_targets.len() >= 16 {
            crate::par::map(&jir_targets, |&(func, interns)| {
                extract_jir_reach_edges(func, interns, edge_ctx)
            })
        } else {
            jir_targets
                .iter()
                .map(|&(func, interns)| extract_jir_reach_edges(func, interns, edge_ctx))
                .collect()
        }
        .into_iter();

        for (name, from_non_rc) in wave {
            if let Some(body) = state.native_bodies.get(&name) {
                state.visit_native_body(body, from_non_rc);
                continue;
            }
            let Some(item) = state.table.get(&name) else {
                continue;
            };
            if item.kind == ItemKind::Alloc {
                if is_raw_alloc_shim_name(name.as_str()) {
                    state.flags.raw_alloc_reach.record(from_non_rc);
                }
                continue;
            }
            if state.skips_hook_item(Some(item), pop_policy) {
                state.enqueue_skipped_rc_drop_item_glues(item);
                continue;
            }
            if (state.op_policy.native_string() && is_string_drop_glue(Some(item)))
                || state.skips_vec_drop(Some(item))
            {
                continue;
            }
            state.reachable_all.insert(name.clone());

            let in_rc_or_sync = is_rc_or_sync_item(item);
            let in_alloc_global_impl = is_global_alloc_impl_item(item);
            let is_drop_glue = matches!(item.jir.semantic(), Some(BodySemantic::DropGlue { .. }));
            let next_non_rc = if in_rc_or_sync {
                false
            } else if in_alloc_global_impl || is_drop_glue {
                from_non_rc
            } else {
                true
            };

            let has_jir =
                state.funcs.get(&name).is_some_and(Result::is_ok) && item.jir.interns().is_some();
            if has_jir {
                let interns = item
                    .jir
                    .interns()
                    .expect("invariant: has_jir implies item.jir.interns() is Some");
                let edges = extracted_edges
                    .next()
                    .expect("invariant: wave JIR target count must match extracted edges");
                state.apply_jir_reach_edges(
                    &name,
                    item,
                    interns,
                    edges,
                    ItemReachRole {
                        next_non_rc,
                        in_rc_or_sync,
                        in_alloc_global_impl,
                    },
                );
            } else {
                state.visit_fallback_item(&name, item, next_non_rc);
            }
        }
        debug_assert!(extracted_edges.next().is_none());
    }

    // Run fixpoint-relevant per-function scans in parallel chunks over `reachable_jir`; heavy
    // post-convergence scans (`boxes`, `addr_free`, `packed_arr`, `unboxed_box`, `world2`) are
    // deferred until the outer heap mode fixpoint converges.
    state.scan_fixpoint_jir_items(inputs.ram_cache, inputs.digests);

    state.into_outcome()
}

pub(super) fn is_raw_alloc_shim_name(name: &str) -> bool {
    (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
        || name.contains("__rust_dealloc")
        || name.contains("__rust_realloc")
}

pub(super) fn is_rc_or_sync_item(item: &LinkItem) -> bool {
    let dp = item.debug_path.as_str();
    let name = item.name.as_str();
    dp.starts_with("alloc::rc::")
        || dp.starts_with("<alloc::rc::")
        || dp.starts_with("alloc::sync::")
        || dp.starts_with("<alloc::sync::")
        || dp.starts_with("alloc::rcs::")
        || dp.starts_with("<alloc::rcs::")
        || dp.starts_with("rcs::")
        || dp.starts_with("<rcs::")
        || dp.starts_with("std::rc::")
        || dp.starts_with("<std::rc::")
        || dp.starts_with("std::sync::Arc")
        || dp.starts_with("<std::sync::Arc")
        || dp.starts_with("std::sync::Weak")
        || dp.starts_with("<std::sync::Weak")
        || name.starts_with("alloc$rc$")
        || name.starts_with("alloc$sync$")
        || name.starts_with("alloc$rcs$")
}

pub(super) fn is_global_alloc_impl_item(item: &LinkItem) -> bool {
    let dp = item.debug_path.as_str();
    let name = item.name.as_str();
    dp.starts_with("alloc::alloc::")
        || dp.starts_with("<alloc::alloc::")
        || dp.starts_with("alloc::Global::")
        || dp.starts_with("<alloc::Global as ")
        || dp.starts_with("std::alloc::")
        || dp.starts_with("<std::alloc::")
        || name.starts_with("alloc$alloc$")
}

fn is_global_alloc_impl_item_opt(item: Option<&LinkItem>) -> bool {
    item.is_some_and(is_global_alloc_impl_item)
}

pub(super) fn item_std_op(item: Option<&LinkItem>) -> Option<StandardOperation> {
    item.and_then(reach::item_standard_op)
}

/// Walks a place projection path from `root`, invoking `on_field(container_ty, field_idx)` at
/// each [`Proj::Field`] step. Returns `(final_ty, stopped_early)`.
pub(super) fn walk_place_fields(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
    mut on_field: impl FnMut(TypeId, u32) -> ControlFlow<()>,
) -> (Option<TypeId>, bool) {
    let Some(mut cur) = func.root_ty(*root) else {
        return (None, false);
    };
    for proj in path {
        let peeled = table.peeled(cur);
        match proj {
            Proj::Deref => {
                let Some(pt) = value::pointee_of(table, peeled) else {
                    return (None, false);
                };
                cur = pt;
            }
            Proj::Downcast { .. } => {}
            Proj::Field { field, ty } => {
                if on_field(cur, *field).is_break() {
                    return (None, true);
                }
                cur = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let next = match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                        Some(*element)
                    }
                    _ => None,
                };
                let Some(next) = next else {
                    return (None, false);
                };
                cur = next;
            }
            Proj::Subslice { .. } => {}
        }
    }
    (Some(cur), false)
}

/// Peels pointer/ref/single-field-wrapper layers (`&T`, `&mut T`, `*const T`, `*mut T`,
/// `Box<T>`, `Unique<T>`, `NonNull<T>`, `Pin<P>`) down to the pointee `T`. Returns `None` if
/// `ty` is not a reference, raw pointer, or single-field wrapper around one (e.g. `usize` in
/// `NonNull::dangling()`).
pub(crate) fn peel_ptr_pointee(table: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..8 {
        let peeled = table.peeled(ty);
        match table.get(peeled).map(|d| &d.kind)? {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                return Some(table.peeled(*pointee));
            }
            TypeKind::Adt { kind, .. } => {
                let fields = match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        fields.as_slice()
                    }
                    AdtKind::Enum { variants, .. } if variants.len() == 1 => variants
                        [mires_object::jir::types::VariantIdx(0)]
                    .fields
                    .as_slice(),
                    AdtKind::Enum { .. } | AdtKind::Opaque => return None,
                };
                let mut non_zst = fields.iter().filter(|f| !table.is_zst(f.ty));
                let first = non_zst.next()?;
                if non_zst.next().is_some() {
                    return None;
                }
                ty = first.ty;
            }
            _ => return None,
        }
    }
    None
}

/// Whether `callee` is a dead fallback body (typed-heap/native-string/native-vec hook or
/// `String` / no-op `Vec` drop glue) that will never execute under `heap`.
pub fn is_dead_native_hook_item(heap: &HeapPlan, callee: &LinkItem) -> bool {
    heap.skips_hook(Some(callee))
}

fn jir_callees<'a>(
    func: &Func,
    interns: &'a Interns,
    policy: InterceptedOpPolicy,
    vec_disqualified: impl Fn(TypeId) -> bool,
    rc_hook_active: impl Fn(native_rc::NativeRcHookTarget) -> bool,
) -> (Vec<&'a str>, Vec<TypeId>) {
    let reached = reachable_blocks(func, &interns.types);
    jir_callees_with_reached(
        func,
        interns,
        &reached,
        policy,
        vec_disqualified,
        rc_hook_active,
    )
}

fn jir_callees_with_reached<'a>(
    func: &Func,
    interns: &'a Interns,
    reached: &BTreeSet<mires_jir_ssa::repr::RBlockId>,
    policy: InterceptedOpPolicy,
    vec_disqualified: impl Fn(TypeId) -> bool,
    rc_hook_active: impl Fn(native_rc::NativeRcHookTarget) -> bool,
) -> (Vec<&'a str>, Vec<TypeId>) {
    let mut out = Vec::new();
    let mut skipped_rc_drops = Vec::new();
    for &b_id in reached {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let CallSemantic::Standard(std_op) = *semantic {
                        if std_op.is_native_rc_or_weak() {
                            let active = policy.native_rc()
                                && classify_native_rc_call_target(
                                    func,
                                    &interns.types,
                                    op.result,
                                    std_op,
                                    args,
                                )
                                .is_some_and(&rc_hook_active);
                            if active {
                                if let Some((pointee, slice_elem)) = native_rc_drop_elem_tys(
                                    &interns.types,
                                    std_op,
                                    args.first().and_then(|&a| func.ty(a)),
                                ) {
                                    skipped_rc_drops.push(pointee);
                                    if let Some(elem) = slice_elem {
                                        skipped_rc_drops.push(elem);
                                    }
                                }
                                continue;
                            }
                        } else {
                            let intercepted_vec_method = vec_method_intercept(
                                func,
                                &interns.types,
                                interns,
                                op.result,
                                std_op,
                                args,
                            )
                            .is_some_and(|(peeled_vec, guard)| {
                                !vec_disqualified(peeled_vec)
                                    && match guard {
                                        VecMethodIntercept::NativeVec => policy.native_vec(),
                                        VecMethodIntercept::NativeVecAndString => {
                                            policy.native_vec() && policy.native_string()
                                        }
                                    }
                            });
                            if policy.skips_hook_in_reachability(std_op) || intercepted_vec_method {
                                continue;
                            }
                        }
                    }
                    match callee {
                        RCallee::Direct { link_name, .. } => {
                            if let Some(s) = interns.str(*link_name) {
                                out.push(s);
                            }
                        }
                        RCallee::Foreign { symbol, .. } => {
                            if let Some(s) = interns.str(*symbol) {
                                out.push(s);
                            }
                        }
                        _ => {}
                    }
                }
                OpKind::Drop {
                    root,
                    path,
                    glue: DropGlue::Direct(target),
                } => {
                    let link_name = &target.link_name;
                    if policy.native_string()
                        && drop_targets_native_string(func, &interns.types, root, path)
                    {
                        continue;
                    }
                    if policy.native_vec()
                        && drop_targets_noop_native_vec(
                            func,
                            &interns.types,
                            interns,
                            root,
                            path,
                            policy.native_string(),
                            policy.native_vec(),
                        )
                    {
                        continue;
                    }
                    if let Some(s) = interns.str(*link_name) {
                        out.push(s);
                    }
                }
                OpKind::Intrinsic {
                    name,
                    fallback: Some(d),
                    ..
                } if !interns
                    .str(*name)
                    .is_some_and(crate::analysis::byte_views::intrinsic_never_uses_fallback) =>
                {
                    if let Some(s) = interns.str(d.link_name) {
                        out.push(s);
                    }
                }
                OpKind::NativeRc(rc)
                    if matches!(
                        rc.action,
                        NativeRcAction::Drop { .. } | NativeRcAction::DecStrong { .. }
                    ) && !rc.meta.drop_is_noop =>
                {
                    skipped_rc_drops.push(rc.meta.pointee_ty);
                    if let NativeRcPointeeShape::Slice { elem_ty } = rc.meta.pointee {
                        skipped_rc_drops.push(elem_ty);
                    }
                }
                OpKind::NativeVec(nv)
                    if matches!(
                        nv.action,
                        NativeVecAction::Clear { .. }
                            | NativeVecAction::Truncate { .. }
                            | NativeVecAction::Insert { .. }
                            | NativeVecAction::Resize { .. }
                    ) && !nv.meta.drop_is_noop =>
                {
                    skipped_rc_drops.push(nv.meta.elem_ty);
                }
                _ => {}
            }
        }
    }
    (out, skipped_rc_drops)
}

/// Collects MIR fallback symbols belonging solely to natively-lowered intrinsics
/// (`intrinsic_never_uses_fallback`, such as `typed_swap_nonoverlapping`) or natively-intercepted
/// `Vec<T, Global>` method calls (`vec_method_intercept`, whose conditional call edge is already
/// carried by `jir_callees`) that are never called or referenced live anywhere else in `func`, so
/// stale `item.refs` cannot pull dead fallback bodies into heap reachability or Tier-A audits.
pub(super) fn dead_inline_intrinsic_fallbacks<'a>(
    func: &Func,
    interns: &'a Interns,
) -> BTreeSet<&'a str> {
    let reached = reachable_blocks(func, &interns.types);
    dead_inline_intrinsic_fallbacks_with_reached(func, interns, &reached)
}

fn dead_inline_intrinsic_fallbacks_with_reached<'a>(
    func: &Func,
    interns: &'a Interns,
    reached: &BTreeSet<mires_jir_ssa::repr::RBlockId>,
) -> BTreeSet<&'a str> {
    let mut dead: BTreeSet<&'a str> = BTreeSet::new();
    let mut live: BTreeSet<&'a str> = BTreeSet::new();
    let mut has_host = false;
    for (b_id, block) in func.blocks.iter_enumerated() {
        let is_reached = reached.contains(&b_id);
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Intrinsic {
                    name,
                    fallback: Some(d),
                    ..
                } => {
                    if let Some(s) = interns.str(d.link_name) {
                        if interns
                            .str(*name)
                            .is_some_and(crate::analysis::byte_views::intrinsic_never_uses_fallback)
                        {
                            dead.insert(s);
                        } else {
                            live.insert(s);
                        }
                    }
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    semantic,
                    ..
                } => {
                    if semantic.is_host() {
                        has_host = true;
                    }
                    if let Some(s) = interns.str(*link_name) {
                        let intercepted = is_reached
                            && matches!(semantic, CallSemantic::Standard(std_op)
                                if vec_method_intercept(
                                    func,
                                    &interns.types,
                                    interns,
                                    op.result,
                                    *std_op,
                                    args,
                                )
                                .is_some());
                        if intercepted {
                            dead.insert(s);
                        } else {
                            live.insert(s);
                        }
                    }
                }
                OpKind::Call { semantic, .. } if semantic.is_host() => {
                    has_host = true;
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    from,
                    ..
                } => {
                    if let Some(desc) = interns.types.get(interns.types.peeled(*from)) {
                        match &desc.kind {
                            TypeKind::FnDef {
                                instance: Some(r), ..
                            }
                            | TypeKind::Closure {
                                fn_pointer_shim: Some(r),
                                ..
                            } => {
                                if let Some(s) = interns.str(r.link_name) {
                                    live.insert(s);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    if let Some(s) = interns.str(target.link_name) {
                        live.insert(s);
                    }
                }
                OpKind::Const(tree) => {
                    crate::analysis::std_index::visit_const_fn_names(tree, interns, &mut |s| {
                        live.insert(s);
                    });
                }
                OpKind::Host { .. } => {
                    has_host = true;
                }
                _ => {}
            }
        }
    }
    if has_host {
        return BTreeSet::new();
    }
    dead.retain(|s| !live.contains(s));
    dead
}

fn ty_contains_ptr(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if depth > 8 {
        return true;
    }
    let peeled = table.peeled(ty);
    if table.is_zst(peeled) {
        return false;
    }
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. }) => {
            true
        }
        Some(
            TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Never
            | TypeKind::Str
            | TypeKind::FnDef { .. },
        ) => false,
        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
            ty_contains_ptr(table, *element, depth + 1)
        }
        Some(TypeKind::Tuple(elems)) => elems.iter().any(|e| ty_contains_ptr(table, *e, depth + 1)),
        Some(TypeKind::Adt { kind, .. }) => match kind {
            AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => fields
                .iter()
                .any(|f| ty_contains_ptr(table, f.ty, depth + 1)),
            AdtKind::Enum { variants, .. } => variants.iter().any(|v| {
                v.fields
                    .iter()
                    .any(|f| ty_contains_ptr(table, f.ty, depth + 1))
            }),
            AdtKind::Opaque => true,
        },
        Some(TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. }) => {
            upvars.iter().any(|u| ty_contains_ptr(table, *u, depth + 1))
        }
        Some(TypeKind::Pattern(base)) => ty_contains_ptr(table, *base, depth + 1),
        Some(
            TypeKind::Coroutine(_)
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_)
            | TypeKind::Opaque,
        )
        | None => true,
    }
}

fn collect_guaranteed_ptr_offsets(
    table: &TypeTable,
    ty: TypeId,
    base_off: u64,
    out: &mut BTreeSet<u64>,
    depth: u8,
) {
    if depth > 8 {
        return;
    }
    let peeled = table.peeled(ty);
    if table.is_zst(peeled) {
        return;
    }
    let Some(desc) = table.get(peeled) else {
        return;
    };
    match &desc.kind {
        TypeKind::Reference { .. } | TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. } => {
            out.insert(base_off);
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            for f in fields {
                if !table.is_zst(f.ty) {
                    if let Some(off) = base_off.checked_add(f.offset) {
                        collect_guaranteed_ptr_offsets(table, f.ty, off, out, depth + 1);
                    }
                }
            }
        }
        TypeKind::Tuple(elems)
        | TypeKind::Closure { upvars: elems, .. }
        | TypeKind::CoroutineClosure { upvars: elems, .. }
            if desc.aggregate_fields().len() == elems.len() =>
        {
            for f in desc.aggregate_fields() {
                if !table.is_zst(f.ty) {
                    if let Some(off) = base_off.checked_add(f.offset) {
                        collect_guaranteed_ptr_offsets(table, f.ty, off, out, depth + 1);
                    }
                }
            }
        }
        TypeKind::Array { element, length } if *length > 0 && *length <= 64 => {
            if ty_contains_ptr(table, *element, 0) {
                if let Some(es) = value::size_of(table, *element).filter(|&s| s > 0) {
                    for i in 0..*length {
                        if let Some(off) = i.checked_mul(es).and_then(|d| base_off.checked_add(d)) {
                            collect_guaranteed_ptr_offsets(table, *element, off, out, depth + 1);
                        }
                    }
                }
            }
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            let mut common: Option<BTreeSet<u64>> = None;
            for variant in variants {
                let mut live = variant
                    .fields
                    .iter()
                    .filter(|f| !table.is_zst(f.ty))
                    .peekable();
                if live.peek().is_none() {
                    continue;
                }
                let mut vset = BTreeSet::new();
                for f in live {
                    if let Some(off) = base_off.checked_add(f.offset) {
                        collect_guaranteed_ptr_offsets(table, f.ty, off, &mut vset, depth + 1);
                    }
                }
                common = Some(match common {
                    None => vset,
                    Some(prev) => prev.intersection(&vset).copied().collect(),
                });
            }
            if let Some(shared) = common {
                out.extend(shared);
            }
        }
        TypeKind::Pattern(base) => {
            collect_guaranteed_ptr_offsets(table, *base, base_off, out, depth + 1);
        }
        _ => {}
    }
}

fn collect_needed_ptr_offsets(
    table: &TypeTable,
    ty: TypeId,
    base_off: u64,
    out: &mut BTreeSet<u64>,
    depth: u8,
) -> bool {
    if depth > 8 {
        return false;
    }
    let peeled = table.peeled(ty);
    if table.is_zst(peeled) || !ty_contains_ptr(table, peeled, 0) {
        return true;
    }
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    match &desc.kind {
        TypeKind::Reference { .. } | TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. } => {
            out.insert(base_off);
            true
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
            ..
        } => {
            for f in fields {
                if !table.is_zst(f.ty) {
                    let Some(off) = base_off.checked_add(f.offset) else {
                        return false;
                    };
                    if !collect_needed_ptr_offsets(table, f.ty, off, out, depth + 1) {
                        return false;
                    }
                }
            }
            true
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            for variant in variants {
                for f in &variant.fields {
                    if !table.is_zst(f.ty) {
                        let Some(off) = base_off.checked_add(f.offset) else {
                            return false;
                        };
                        if !collect_needed_ptr_offsets(table, f.ty, off, out, depth + 1) {
                            return false;
                        }
                    }
                }
            }
            true
        }
        TypeKind::Tuple(elems)
        | TypeKind::Closure { upvars: elems, .. }
        | TypeKind::CoroutineClosure { upvars: elems, .. } => {
            if desc.aggregate_fields().len() != elems.len() {
                return false;
            }
            for f in desc.aggregate_fields() {
                if !table.is_zst(f.ty) {
                    let Some(off) = base_off.checked_add(f.offset) else {
                        return false;
                    };
                    if !collect_needed_ptr_offsets(table, f.ty, off, out, depth + 1) {
                        return false;
                    }
                }
            }
            true
        }
        TypeKind::Array { element, length } => {
            if *length > 64 {
                return false;
            }
            let Some(es) = value::size_of(table, *element).filter(|&s| s > 0) else {
                return false;
            };
            for i in 0..*length {
                let Some(off) = i.checked_mul(es).and_then(|d| base_off.checked_add(d)) else {
                    return false;
                };
                if !collect_needed_ptr_offsets(table, *element, off, out, depth + 1) {
                    return false;
                }
            }
            true
        }
        TypeKind::Pattern(base) => {
            collect_needed_ptr_offsets(table, *base, base_off, out, depth + 1)
        }
        _ => false,
    }
}

/// Whether reinterpreting `from_ty` as `to_ty` (via `PtrToPtr` or `Transmute`) can place a
/// non-pointer field (such as an integer or union byte range) into a pointer slot of `to_ty`.
fn may_reinterp_non_ptr_as_ptr(table: &TypeTable, from_ty: TypeId, to_ty: TypeId) -> bool {
    let from = table.peeled(from_ty);
    let to = table.peeled(to_ty);
    if from == to || !ty_contains_ptr(table, to, 0) {
        return false;
    }
    if !ty_contains_ptr(table, from, 0) {
        return true;
    }
    let mut needed = BTreeSet::new();
    if !collect_needed_ptr_offsets(table, to, 0, &mut needed, 0) {
        return true;
    }
    let mut guaranteed = BTreeSet::new();
    collect_guaranteed_ptr_offsets(table, from, 0, &mut guaranteed, 0);
    needed.into_iter().any(|off| !guaranteed.contains(&off))
}

fn union_has_int_and_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(TypeKind::Adt {
        kind: AdtKind::Union { fields, .. },
        ..
    }) = table.get(peeled).map(|d| &d.kind)
    else {
        return false;
    };
    let mut has_ptr = false;
    let mut has_non_ptr_non_zst = false;
    for f in fields {
        if table.is_zst(f.ty) {
            continue;
        }
        if ty_contains_ptr(table, f.ty, 0) {
            has_ptr = true;
        } else {
            has_non_ptr_non_zst = true;
        }
    }
    has_ptr && has_non_ptr_non_zst
}

fn build_val_defs(func: &Func) -> Vec<Option<&mires_jir_ssa::repr::Op>> {
    let mut defs = vec![None; func.values.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                defs[res.0 as usize] = Some(op);
            }
        }
    }
    defs
}

fn const_u64_of_value<'a>(
    func: &'a Func,
    table: &TypeTable,
    defs_cache: &mut Option<Vec<Option<&'a mires_jir_ssa::repr::Op>>>,
    mut v: mires_jir_ssa::repr::ValueId,
) -> Option<u64> {
    let defs = defs_cache.get_or_insert_with(|| build_val_defs(func));
    for _ in 0..8 {
        let def = defs.get(v.0 as usize).copied().flatten()?;
        match &def.kind {
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                return u64::try_from(*bits).ok();
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } => v = *src,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: src,
                from,
                ..
            } if table
                .int_info(table.peeled(*from))
                .is_some_and(|(signed, _)| !signed) =>
            {
                v = *src;
            }
            _ => return None,
        }
    }
    None
}

fn is_small_const_addr<'a>(
    func: &'a Func,
    table: &TypeTable,
    defs_cache: &mut Option<Vec<Option<&'a mires_jir_ssa::repr::Op>>>,
    v: mires_jir_ssa::repr::ValueId,
) -> bool {
    const_u64_of_value(func, table, defs_cache, v).is_some_and(|bits| bits < 4096)
}

fn ty_or_pointee_over_aligned(table: &TypeTable, ty: TypeId) -> bool {
    if table
        .get(ty)
        .and_then(|d| d.layout.align())
        .is_some_and(|a| a > 16)
    {
        return true;
    }
    if let Some(pt) = peel_ptr_pointee(table, ty) {
        if table
            .get(pt)
            .and_then(|d| d.layout.align())
            .is_some_and(|a| a > 16)
        {
            return true;
        }
    }
    false
}

/// Bit class (`0..=5`) for multi-byte scalar types (`u16/i16`, `u32/i32/char`, `u64/i64`,
/// `u128/i128`, `f32`, `f64`). Sign-only pairs (`u32`/`i32`) share a class so ordinary signedness
/// casts do not register as mixed-width/float reinterpretation.
fn multi_byte_scalar_class(table: &TypeTable, ty: TypeId) -> Option<u8> {
    match value::kind(table, table.peeled(ty)) {
        Some(TypeKind::Integer {
            width: IntWidth::W16,
            ..
        }) => Some(0),
        Some(
            TypeKind::Integer {
                width: IntWidth::W32,
                ..
            }
            | TypeKind::Char,
        ) => Some(1),
        Some(TypeKind::Integer {
            width: IntWidth::W64,
            ..
        }) => Some(2),
        Some(TypeKind::Integer {
            width: IntWidth::W128,
            ..
        }) => Some(3),
        Some(TypeKind::Float(FloatWidth::F32)) => Some(4),
        Some(TypeKind::Float(FloatWidth::F64)) => Some(5),
        _ => None,
    }
}

fn scalar_ptr_pointee(table: &TypeTable, ty: TypeId, is_transmute: bool) -> Option<TypeId> {
    let pt = value::pointee_of(table, ty)
        .or_else(|| is_transmute.then(|| peel_ptr_pointee(table, ty)).flatten())?;
    let peeled = table.peeled(pt);
    Some(match value::kind(table, peeled) {
        Some(TypeKind::Slice(elem)) => table.peeled(*elem),
        _ => peeled,
    })
}

fn classify_scalar_ptr_cast(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
    is_transmute: bool,
    byte_to_scalar_mask: &mut u8,
) -> bool {
    let (Some(from_pt), Some(to_pt)) = (
        scalar_ptr_pointee(table, from, is_transmute),
        scalar_ptr_pointee(table, to, is_transmute),
    ) else {
        return false;
    };
    let Some(to_class) = multi_byte_scalar_class(table, to_pt) else {
        return false;
    };
    if let Some(from_class) = multi_byte_scalar_class(table, from_pt) {
        return from_class != to_class;
    }
    if value::size_of(table, from_pt) == Some(1) && !table.is_indirect(from_pt) {
        *byte_to_scalar_mask |= 1u8 << to_class;
        return byte_to_scalar_mask.count_ones() >= 2;
    }
    false
}

fn raw_alloc_align_arg_index(name: &str) -> Option<usize> {
    if !is_raw_alloc_shim_name(name) {
        return None;
    }
    if name.contains("__rust_realloc") || name.contains("__rust_dealloc") {
        Some(2)
    } else {
        Some(1)
    }
}

/// Scans reachable ops in `func` for general World-2 semantic demands (`ptr_mask`/atomic pointer
/// bitops, `>16B` over-aligned types or raw allocations, and multi-width or int↔float scalar
/// pointer reinterpretation).
pub(super) fn scan_func_for_world2_flags(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> World2FuncFlags {
    let mut flags = World2FuncFlags::default();
    let mut defs_cache = None;
    let mut byte_to_scalar_mask = 0u8;

    for b_id in reachable_blocks(func, table) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        if !flags.has_over_aligned {
            for &param in &block.params {
                if ty_or_pointee_over_aligned(table, func.values[param].ty) {
                    flags.has_over_aligned = true;
                    break;
                }
            }
        }
        for op in block.all_ops() {
            if !flags.has_over_aligned
                && op
                    .result
                    .is_some_and(|r| ty_or_pointee_over_aligned(table, func.values[r].ty))
            {
                flags.has_over_aligned = true;
            }
            match &op.kind {
                OpKind::Intrinsic { name, types, .. } => {
                    let Some(iname) = interns.str(*name) else {
                        continue;
                    };
                    if !flags.has_ptr_mask_or_bitop {
                        if iname == "ptr_mask" {
                            flags.has_ptr_mask_or_bitop = true;
                        } else if let Some(rest) = iname.strip_prefix("atomic_") {
                            let stem = rest.split('_').next().unwrap_or(rest);
                            if matches!(stem, "and" | "nand" | "or" | "xor" | "xadd" | "xsub")
                                && types.first().is_some_and(|t| value::is_raw(table, *t))
                            {
                                flags.has_ptr_mask_or_bitop = true;
                            }
                        }
                    }
                    if !flags.has_mixed_scalar_retype
                        && matches!(iname, "transmute" | "transmute_unchecked")
                        && types.len() >= 2
                        && classify_scalar_ptr_cast(
                            table,
                            types[0],
                            types[1],
                            true,
                            &mut byte_to_scalar_mask,
                        )
                    {
                        flags.has_mixed_scalar_retype = true;
                    }
                }
                OpKind::Cast { kind, from, to, .. } => {
                    if !flags.has_over_aligned
                        && (ty_or_pointee_over_aligned(table, *from)
                            || ty_or_pointee_over_aligned(table, *to))
                    {
                        flags.has_over_aligned = true;
                    }
                    if !flags.has_mixed_scalar_retype
                        && matches!(
                            kind,
                            CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute
                        )
                        && classify_scalar_ptr_cast(
                            table,
                            *from,
                            *to,
                            *kind == CastKind::Transmute,
                            &mut byte_to_scalar_mask,
                        )
                    {
                        flags.has_mixed_scalar_retype = true;
                    }
                }
                OpKind::Aggregate { ty, .. } => {
                    if !flags.has_over_aligned && ty_or_pointee_over_aligned(table, *ty) {
                        flags.has_over_aligned = true;
                    }
                }
                OpKind::CellAlloc(cell)
                | OpKind::CellLoad(cell)
                | OpKind::CellStore { cell, .. } => {
                    if !flags.has_over_aligned
                        && func
                            .cells
                            .get(*cell)
                            .is_some_and(|c| ty_or_pointee_over_aligned(table, c.ty))
                    {
                        flags.has_over_aligned = true;
                    }
                }
                OpKind::BorrowView { root, .. }
                | OpKind::RawView { root, .. }
                | OpKind::Drop { root, .. } => {
                    if !flags.has_over_aligned
                        && func
                            .root_ty(*root)
                            .is_some_and(|root_ty| ty_or_pointee_over_aligned(table, root_ty))
                    {
                        flags.has_over_aligned = true;
                    }
                }
                OpKind::Call { callee, args, .. } => match callee {
                    RCallee::Runtime { member, .. } => {
                        if matches!(interns.str(*member), Some("ptr_mask" | "ptr_bitop")) {
                            flags.has_ptr_mask_or_bitop = true;
                        }
                    }
                    RCallee::Direct { link_name, .. } if !flags.has_over_aligned => {
                        if let Some(align_idx) =
                            interns.str(*link_name).and_then(raw_alloc_align_arg_index)
                        {
                            if args.get(align_idx).is_some_and(|a| {
                                const_u64_of_value(func, table, &mut defs_cache, *a)
                                    .is_some_and(|align| align > 16)
                            }) {
                                flags.has_over_aligned = true;
                            }
                        }
                    }
                    RCallee::Foreign { symbol, .. } if !flags.has_over_aligned => {
                        if let Some(align_idx) =
                            interns.str(*symbol).and_then(raw_alloc_align_arg_index)
                        {
                            if args.get(align_idx).is_some_and(|a| {
                                const_u64_of_value(func, table, &mut defs_cache, *a)
                                    .is_some_and(|align| align > 16)
                            }) {
                                flags.has_over_aligned = true;
                            }
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
            if flags.is_all() {
                return flags;
            }
        }
    }
    flags
}

/// Soundly detects whether any reachable operation in `func` can construct a pointer from an
/// integer (`>= 4096`), requiring `__rt.resolve_addr` when converting `Vec<u8>` to `String`.
pub(super) fn scan_func_for_int_to_ptr(func: &Func, table: &TypeTable, interns: &Interns) -> bool {
    let mut defs_cache = None;
    for b_id in reachable_blocks(func, table) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Cast {
                    kind: CastKind::PointerWithExposedProvenance,
                    v,
                    to,
                    ..
                } => {
                    if ty_contains_ptr(table, *to, 0)
                        && !is_small_const_addr(func, table, &mut defs_cache, *v)
                    {
                        return true;
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    from,
                    to,
                    ..
                } => {
                    if let (Some(from_pt), Some(to_pt)) = (
                        value::pointee_of(table, *from),
                        value::pointee_of(table, *to),
                    ) {
                        let unwrap_elem = |ty: TypeId| {
                            let p = table.peeled(ty);
                            match table.get(p).map(|d| &d.kind) {
                                Some(TypeKind::Slice(el)) => table.peeled(*el),
                                _ => p,
                            }
                        };
                        let from_el = unwrap_elem(from_pt);
                        let to_el = unwrap_elem(to_pt);
                        if !table.is_zst(from_el)
                            && value::size_of(table, from_el) != Some(1)
                            && may_reinterp_non_ptr_as_ptr(table, from_el, to_el)
                        {
                            return true;
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v,
                    from,
                    to,
                } => {
                    if may_reinterp_non_ptr_as_ptr(table, *from, *to)
                        && !is_small_const_addr(func, table, &mut defs_cache, *v)
                    {
                        return true;
                    }
                }
                OpKind::Intrinsic {
                    name, types, args, ..
                } => {
                    let Some(iname) = interns.str(*name) else {
                        continue;
                    };
                    if iname.contains("exposed_provenance") {
                        if !args
                            .first()
                            .is_some_and(|a| is_small_const_addr(func, table, &mut defs_cache, *a))
                        {
                            return true;
                        }
                    } else if matches!(iname, "transmute" | "transmute_unchecked")
                        && types.len() >= 2
                        && may_reinterp_non_ptr_as_ptr(table, types[0], types[1])
                        && !args
                            .first()
                            .is_some_and(|a| is_small_const_addr(func, table, &mut defs_cache, *a))
                    {
                        return true;
                    }
                }
                OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                    if *bits >= 4096
                        && op
                            .result
                            .is_some_and(|r| ty_contains_ptr(table, func.values[r].ty, 0))
                    {
                        return true;
                    }
                }
                OpKind::Call {
                    callee: RCallee::Runtime { member, .. },
                    ..
                } => {
                    if interns.str(*member) == Some("resolve_addr") {
                        return true;
                    }
                }
                OpKind::Call {
                    callee: RCallee::Foreign { symbol, .. },
                    ..
                } => {
                    let is_known_alloc = interns.str(*symbol).is_some_and(|s| {
                        is_raw_alloc_shim_name(s) || s.contains("__rust_alloc_error_handler")
                    });
                    if !is_known_alloc
                        && op
                            .result
                            .is_some_and(|r| ty_contains_ptr(table, func.values[r].ty, 0))
                    {
                        return true;
                    }
                }
                OpKind::Field { base, .. } => {
                    if union_has_int_and_ptr(table, func.values[*base].ty)
                        && op
                            .result
                            .is_some_and(|r| ty_contains_ptr(table, func.values[r].ty, 0))
                    {
                        return true;
                    }
                }
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                    let (_, stopped) =
                        walk_place_fields(func, table, root, path, |container, _| {
                            if union_has_int_and_ptr(table, container) {
                                ControlFlow::Break(())
                            } else {
                                ControlFlow::Continue(())
                            }
                        });
                    if stopped {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

#[cfg(test)]
mod w9_heap_tests {
    use super::*;
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::{Interns, StrId};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, DefinitionId, ItemId, Signature,
    };
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts, LayoutFacts,
        NominalAbi, PinnedBoundary, StructBoundaryKind, StructCandidate, StructMeta,
        TypeDescriptor, TypeId, TypeKind,
    };

    #[test]
    fn field_box_tracking_skips_native_map_set_internal_storage_and_fails_closed_on_boxed_hasher() {
        let mut interns = Interns::new();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let boxed_inner = TypeId(1);
        let boxed_def = DefinitionId {
            crate_id: 1,
            local_hash: 10,
        };
        let safe_hasher = TypeId(2);
        let boxed_hasher = TypeId(3);
        let boxed_hasher_def = DefinitionId {
            crate_id: 1,
            local_hash: 11,
        };
        let std_map_safe = TypeId(4);
        let std_map_boxed_hasher = TypeId(5);
        let host_map = TypeId(6);
        let wrapper_safe = TypeId(7);
        let wrapper_bad = TypeId(8);
        let s_inner = interns.intern_str("Inner");
        let s_hash = interns.intern_str("Hasher");
        let s_map = interns.intern_str("HashMap");
        let s_wrap = interns.intern_str("Graph");
        let f_inner = interns.intern_str("storage");
        let f_map = interns.intern_str("nodes");

        let mk_struct = |id: TypeId,
                         def: DefinitionId,
                         name: StrId,
                         args: Vec<TypeId>,
                         fields: Vec<(StrId, TypeId)>,
                         meta: StructMeta| {
            let mut fvec = IndexVec::new();
            for (k, ty) in fields {
                fvec.push(FieldDescriptor {
                    key: FieldKey::Name(k),
                    ty,
                    offset: 0,
                });
            }
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args,
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: fvec,
                        meta,
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
            }
        };

        interns.types.insert(mk_struct(
            boxed_inner,
            boxed_def,
            s_inner,
            vec![],
            vec![],
            StructMeta::default(),
        ));
        interns.types.insert(mk_struct(
            safe_hasher,
            DefinitionId {
                crate_id: 1,
                local_hash: 12,
            },
            s_hash,
            vec![],
            vec![],
            StructMeta::default(),
        ));
        interns.types.insert(mk_struct(
            boxed_hasher,
            boxed_hasher_def,
            s_hash,
            vec![],
            vec![],
            StructMeta::default(),
        ));
        // `StdHashMap` whose internal private storage field holds `boxed_inner`, with safe `S`.
        interns.types.insert(mk_struct(
            std_map_safe,
            DefinitionId {
                crate_id: 2,
                local_hash: 20,
            },
            s_map,
            vec![boxed_inner, boxed_inner, safe_hasher],
            vec![(f_inner, boxed_inner)],
            StructMeta {
                boundary_kind: StructBoundaryKind::StdHashMap,
                ..StructMeta::default()
            },
        ));
        // `StdHashMap` with a boxed custom hasher `S` (`args[2]`).
        interns.types.insert(mk_struct(
            std_map_boxed_hasher,
            DefinitionId {
                crate_id: 2,
                local_hash: 20,
            },
            s_map,
            vec![boxed_inner, boxed_inner, boxed_hasher],
            vec![(f_inner, boxed_inner)],
            StructMeta {
                boundary_kind: StructBoundaryKind::StdHashMap,
                ..StructMeta::default()
            },
        ));
        // `HostHashMap` whose internal field holds `boxed_inner`.
        interns.types.insert(mk_struct(
            host_map,
            DefinitionId {
                crate_id: 3,
                local_hash: 30,
            },
            s_map,
            vec![boxed_inner, boxed_inner],
            vec![(f_inner, boxed_inner)],
            StructMeta {
                boundary_kind: StructBoundaryKind::HostHashMap,
                ..StructMeta::default()
            },
        ));
        interns.types.insert(mk_struct(
            wrapper_safe,
            DefinitionId {
                crate_id: 1,
                local_hash: 40,
            },
            s_wrap,
            vec![],
            vec![(f_map, std_map_safe), (f_inner, host_map)],
            StructMeta::default(),
        ));
        interns.types.insert(mk_struct(
            wrapper_bad,
            DefinitionId {
                crate_id: 1,
                local_hash: 41,
            },
            s_wrap,
            vec![],
            vec![(f_map, std_map_boxed_hasher)],
            StructMeta::default(),
        ));

        let plan = HeapPlan {
            boxed_defs: TrackedSet::from_parts(
                false,
                BTreeSet::from([boxed_def, boxed_hasher_def]),
            ),
            boxed_non_adt_keys: TrackedSet::empty(),
            ..HeapPlan::default()
        };
        assert!(
            !plan.ty_needs_field_box_tracking(&interns.types, wrapper_safe),
            "Graph containing StdHashMap/HostHashMap with safe hasher must skip internal storage"
        );
        assert!(
            plan.ty_needs_field_box_tracking(&interns.types, wrapper_bad),
            "StdHashMap with boxed custom BuildHasher S must fail closed to tracked"
        );
        assert!(
            plan.ty_needs_field_box_tracking(&interns.types, boxed_inner),
            "directly boxed type must still report tracked"
        );
    }

    #[test]
    fn short_lived_u32_stack_vec_promotes_to_smi_arr_and_bulk_or_u8_stays_typed_array() {
        let mut interns = Interns::new();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let nz1 = std::num::NonZeroU64::new(1).unwrap();
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_u8 = TypeId(3);
        let t_vec_u32 = TypeId(4);
        let t_mut_vec_u32 = TypeId(5);
        let t_vec_u8 = TypeId(6);
        let t_mut_vec_u8 = TypeId(7);
        let s_vec = interns.intern_str("Vec");
        let s_push = interns.intern_str("push");
        let s_pop = interns.intern_str("pop");
        let s_resize = interns.intern_str("resize");

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, nz1),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, nz1),
            js: JsFacts::plain(t_u8),
        });
        for (vid, mid, elem) in [
            (t_vec_u32, t_mut_vec_u32, t_u32),
            (t_vec_u8, t_mut_vec_u8, t_u8),
        ] {
            interns.types.insert(TypeDescriptor {
                id: vid,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 1,
                    },
                    args: vec![elem],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, nz4),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(vid)
                },
            });
            interns.types.insert(TypeDescriptor {
                id: mid,
                name: None,
                kind: TypeKind::Reference {
                    pointee: vid,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts::plain(mid),
            });
        }

        let build_fn = |mut_vec_ty: TypeId, elem_ty: TypeId, with_bulk: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 50,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![mut_vec_ty, elem_ty],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let rv = b.param(mut_vec_ty, OriginId(0));
            let val = b.param(elem_ty, OriginId(0));
            let e = FuncBuilder::ENTRY;
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 2,
                            },
                            instantiation: 0,
                        },
                        link_name: s_push,
                    },
                    args: vec![rv, val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                },
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 3,
                            },
                            instantiation: 0,
                        },
                        link_name: s_pop,
                    },
                    args: vec![rv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecPop),
                },
                OriginId(0),
            );
            if with_bulk {
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 4,
                                },
                                instantiation: 0,
                            },
                            link_name: s_resize,
                        },
                        args: vec![rv, val, val],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecResize),
                    },
                    OriginId(0),
                );
            }
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };

        let check = |func: &Func, vec_ty: TypeId| {
            let (mut pushed, mut popped, mut bulk) =
                (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
            containers::scan_func_for_smi_stack_vecs(
                func,
                &interns.types,
                &interns,
                &mut pushed,
                &mut popped,
                &mut bulk,
            );
            pushed.contains(&vec_ty) && popped.contains(&vec_ty) && !bulk.contains(&vec_ty)
        };

        assert!(
            check(&build_fn(t_mut_vec_u32, t_u32, false), t_vec_u32),
            "stack-only Vec<u32> (push + pop, no bulk resize) must qualify for SMI array promotion"
        );
        assert!(
            !check(&build_fn(t_mut_vec_u32, t_u32, true), t_vec_u32),
            "bulk-resized Vec<u32> must stay Uint32Array"
        );
        assert!(
            !check(&build_fn(t_mut_vec_u8, t_u8, false), t_vec_u8),
            "Vec<u8> must stay Uint8Array"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds synthetic Box<T, Global>, custom-allocator Box, niche Option, and indirect Option descriptors to test field box tracking positive and fail-closed cases"
    )]
    fn field_box_tracking_skips_global_box_and_direct_option_and_fails_closed() {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::StrId;
        use mires_object::jir::types::{
            EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, HeapAllocator,
            IntWidth, JsFacts, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
            StructBoundaryKind, StructCandidate, StructMeta, TransparentField, TypeDescriptor,
            VariantDescriptor,
        };

        let mut interns = Interns::new();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let schema_def = DefinitionId {
            crate_id: 1,
            local_hash: 100,
        };
        let option_def = DefinitionId {
            crate_id: 2,
            local_hash: 200,
        };
        let box_def = DefinitionId {
            crate_id: 3,
            local_hash: 300,
        };
        let custom_alloc_def = DefinitionId {
            crate_id: 1,
            local_hash: 400,
        };
        let def_enum_def = DefinitionId {
            crate_id: 1,
            local_hash: 500,
        };
        let parent_def = DefinitionId {
            crate_id: 1,
            local_hash: 600,
        };

        let t_u32 = TypeId(1);
        let t_schema = TypeId(2);
        let t_raw_schema = TypeId(3);
        let t_box_schema_global = TypeId(4);
        let t_opt_box_niche = TypeId(5);
        let t_def_enum = TypeId(6);
        let t_opt_schema_niche = TypeId(7);
        let t_parent_opt_boxed = TypeId(8);
        let t_opt_u32_indirect = TypeId(9);
        let t_parent_opt_indirect = TypeId(10);
        let t_custom_alloc = TypeId(11);
        let t_box_custom_alloc = TypeId(12);
        let t_parent_custom_box = TypeId(13);

        let s_schema = interns.intern_str("Schema");
        let s_box = interns.intern_str("Box");
        let s_def = interns.intern_str("Def");
        let s_parent = interns.intern_str("Parent");
        let s_alloc = interns.intern_str("CustomAlloc");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let f_val = interns.intern_str("val");
        let f_ptr = interns.intern_str("ptr");
        let f_alloc = interns.intern_str("alloc");

        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_u32),
        });
        let mk_struct = |id: TypeId,
                         def: DefinitionId,
                         name: StrId,
                         args: Vec<TypeId>,
                         fields: Vec<(StrId, TypeId)>,
                         meta: StructMeta,
                         is_indirect: bool,
                         peeled: TypeId,
                         transparent: Option<TransparentField>| {
            let mut fvec = IndexVec::new();
            for (k, ty) in fields {
                fvec.push(FieldDescriptor {
                    key: FieldKey::Name(k),
                    ty,
                    offset: 0,
                });
            }
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def,
                    args,
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: fvec,
                        meta,
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    is_indirect,
                    peeled,
                    transparent,
                    ..JsFacts::plain(id)
                },
            }
        };
        let mk_option = |id: TypeId, payload: TypeId, is_indirect: bool| {
            let mut variants = IndexVec::new();
            variants.push(VariantDescriptor {
                name: s_none,
                logical_discr: 0,
                fields: IndexVec::new(),
            });
            let mut some_fields = IndexVec::new();
            some_fields.push(FieldDescriptor {
                key: FieldKey::Index(0),
                ty: payload,
                offset: 0,
            });
            variants.push(VariantDescriptor {
                name: s_some,
                logical_discr: 1,
                fields: some_fields,
            });
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: option_def,
                    args: vec![payload],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants,
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            boundary_kind: EnumBoundaryKind::Option,
                            ..EnumMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts {
                    is_indirect,
                    ..JsFacts::plain(id)
                },
            }
        };

        interns.types.insert(mk_struct(
            t_schema,
            schema_def,
            s_schema,
            vec![],
            vec![(f_val, t_u32)],
            StructMeta::default(),
            true,
            t_schema,
            None,
        ));
        interns.types.insert(TypeDescriptor {
            id: t_raw_schema,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_schema,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(t_raw_schema)
            },
        });
        // `Box<Schema, Global>` peels transparently to `*const Schema` (`!is_indirect`).
        interns.types.insert(mk_struct(
            t_box_schema_global,
            box_def,
            s_box,
            vec![t_schema],
            vec![(f_ptr, t_raw_schema)],
            StructMeta {
                candidate: StructCandidate::Box(HeapAllocator::Global),
                boundary_kind: StructBoundaryKind::Box(HeapAllocator::Global),
                ..StructMeta::default()
            },
            false,
            t_raw_schema,
            Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: t_raw_schema,
            }),
        ));
        // Direct NullNiche `Option<Box<Schema, Global>>` (`!is_indirect`).
        interns
            .types
            .insert(mk_option(t_opt_box_niche, t_box_schema_global, false));
        // `Def` holding `Option<Box<Schema, Global>>`.
        interns.types.insert(mk_struct(
            t_def_enum,
            def_enum_def,
            s_def,
            vec![],
            vec![(f_val, t_opt_box_niche)],
            StructMeta::default(),
            true,
            t_def_enum,
            None,
        ));
        // Direct NullNiche `Option<Schema>` (payload `Schema` IS indirect & boxed).
        interns
            .types
            .insert(mk_option(t_opt_schema_niche, t_schema, false));
        interns.types.insert(mk_struct(
            t_parent_opt_boxed,
            parent_def,
            s_parent,
            vec![],
            vec![(f_val, t_opt_schema_niche)],
            StructMeta::default(),
            true,
            t_parent_opt_boxed,
            None,
        ));
        // Indirect `Option<u32>` (`is_indirect == true`).
        interns
            .types
            .insert(mk_option(t_opt_u32_indirect, t_u32, true));
        interns.types.insert(mk_struct(
            t_parent_opt_indirect,
            parent_def,
            s_parent,
            vec![],
            vec![(f_val, t_opt_u32_indirect)],
            StructMeta::default(),
            true,
            t_parent_opt_indirect,
            None,
        ));
        // `Box<u32, CustomAlloc>` where `CustomAlloc` IS boxed.
        interns.types.insert(mk_struct(
            t_custom_alloc,
            custom_alloc_def,
            s_alloc,
            vec![],
            vec![(f_val, t_u32)],
            StructMeta::default(),
            true,
            t_custom_alloc,
            None,
        ));
        interns.types.insert(mk_struct(
            t_box_custom_alloc,
            box_def,
            s_box,
            vec![t_u32, t_custom_alloc],
            vec![(f_ptr, t_raw_schema), (f_alloc, t_custom_alloc)],
            StructMeta {
                candidate: StructCandidate::Box(HeapAllocator::Custom),
                boundary_kind: StructBoundaryKind::Box(HeapAllocator::Custom),
                ..StructMeta::default()
            },
            true,
            t_box_custom_alloc,
            None,
        ));
        interns.types.insert(mk_struct(
            t_parent_custom_box,
            parent_def,
            s_parent,
            vec![],
            vec![(f_val, t_box_custom_alloc)],
            StructMeta::default(),
            true,
            t_parent_custom_box,
            None,
        ));

        let plan = HeapPlan {
            boxed_defs: TrackedSet::from_parts(
                false,
                BTreeSet::from([schema_def, option_def, custom_alloc_def]),
            ),
            boxed_non_adt_keys: TrackedSet::empty(),
            ..HeapPlan::default()
        };

        assert!(
            !plan.ty_needs_field_box_tracking(&interns.types, t_def_enum),
            "Def holding direct NullNiche Option<Box<BoxedSchema, Global>> must NOT need field box tracking"
        );
        assert!(
            plan.ty_needs_field_box_tracking(&interns.types, t_parent_opt_boxed),
            "FAIL-CLOSED: direct NullNiche Option<BoxedSchema> MUST still descend into boxed payload Schema"
        );
        assert!(
            plan.ty_needs_field_box_tracking(&interns.types, t_parent_opt_indirect),
            "FAIL-CLOSED: indirect Option<u32> MUST still be tracked when Option def is in boxed_defs"
        );
        assert!(
            plan.ty_needs_field_box_tracking(&interns.types, t_parent_custom_box),
            "FAIL-CLOSED: Box<T, BoxedCustomAlloc> MUST still track embedded custom allocator arg"
        );
    }

    #[test]
    fn slot_mutated_identity_free_vec_requires_in_place_overwrite_without_field_box_tracking() {
        let mut interns = Interns::new();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let vec_def = DefinitionId {
            crate_id: 2,
            local_hash: 700,
        };
        let parent_def = DefinitionId {
            crate_id: 1,
            local_hash: 701,
        };
        let other_boxed_def = DefinitionId {
            crate_id: 1,
            local_hash: 702,
        };
        let t_u32 = TypeId(1);
        let t_vec = TypeId(2);
        let t_parent = TypeId(3);
        let s_vec = interns.intern_str("Vec");
        let s_parent = interns.intern_str("Parent");
        let f_items = interns.intern_str("items");

        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_vec,
            name: None,
            kind: TypeKind::Adt {
                def: vec_def,
                args: vec![t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_vec)
            },
        });
        let mut parent_fields = IndexVec::new();
        parent_fields.push(FieldDescriptor {
            key: FieldKey::Name(f_items),
            ty: t_vec,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: t_parent,
            name: None,
            kind: TypeKind::Adt {
                def: parent_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_parent,
                    fields: parent_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_parent)
            },
        });

        let mut acc = boxes::BoxScanAcc::default();
        acc.boxed.boxed_defs.insert(vec_def);
        acc.boxed.boxed_defs.insert(other_boxed_def);
        acc.needs_weakmap_box.insert(other_boxed_def);
        acc.slot_mutated.boxed_defs.insert(vec_def);
        acc.adt_inline_embeds.known.insert(vec_def, BTreeSet::new());
        acc.adt_inline_embeds
            .known
            .insert(other_boxed_def, BTreeSet::new());
        let fin = acc.finalize(boxes::BoxFinalizeCtx {
            typed_heap_enabled: true,
            raw_alloc_reach: RawAllocReach::None,
            byte_views: ByteViewPlan::proxy_free_elide_scalar(),
            has_fallback_fn: false,
        });
        assert!(!fin.plain_box_only);
        assert!(!fin.boxed_defs.contains(&vec_def));
        assert!(!fin.raw_field_projected_defs.contains(&vec_def));
        assert!(fin.slot_mutated_boxed_defs.contains(&vec_def));

        let plan = HeapPlan::test_unregistered()
            .with_boxed_defs(fin.boxed_defs)
            .with_raw_field_projected_defs(fin.raw_field_projected_defs)
            .with_slot_mutated_boxed_defs(fin.slot_mutated_boxed_defs);
        assert!(
            plan.any_boxed(),
            "unrelated boxed def keeps any_boxed() == true so ty_needs_field_box_tracking exercises full walk"
        );
        assert!(
            plan.needs_in_place_overwrite(&interns.types, t_vec),
            "identity-free slot_mutated Vec MUST require in-place overwrite"
        );
        assert!(
            !plan.needs_box_tracking(&interns.types, t_vec),
            "identity-free slot_mutated Vec must NOT require WeakMap _boxes tracking"
        );
        assert!(
            !plan.ty_needs_field_box_tracking(&interns.types, t_vec),
            "identity-free slot_mutated Vec must NOT enable _track_field/_track_elem"
        );
        assert!(
            !plan.ty_needs_field_box_tracking(&interns.types, t_parent),
            "struct holding identity-free slot_mutated Vec must NOT enable _track_field/_track_elem"
        );
        let without_slot_mut = plan.clone().with_slot_mutated_boxed_defs(BTreeSet::new());
        assert_ne!(
            plan.content_digest(),
            without_slot_mut.content_digest(),
            "content_digest must reflect slot_mutated_boxed_defs"
        );
        assert_ne!(
            plan.cache_observable(),
            without_slot_mut.cache_observable(),
            "cache_observable must reflect slot_mutated_boxed_defs"
        );
    }
}
