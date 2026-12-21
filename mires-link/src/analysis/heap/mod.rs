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
mod containers;
mod isolation;
pub(crate) mod partition_facts;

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
use mires_jir_ssa::repr::{Func, OpKind, Proj, RCallee, Root};
use mires_object::item::AllocatorProvider;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, StandardOperation,
};
use mires_object::jir::types::{AdtKind, FloatWidth, IntWidth, TypeId, TypeKind, TypeTable};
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
use crate::analysis::type_escape::{TrackedSet, TypeTableKey};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::native_types::NativeBody;
use crate::plan::pod_flat::PodFlatPlan;

pub use boxes::direct_ref_copy_one_casts_with_pod_flat;
pub use containers::{
    drop_targets_native_string, drop_targets_noop_native_vec,
    drop_targets_noop_native_vec_for_heap, drop_targets_noop_native_vec_with_rcfree,
    filter_ptr_world_escaped_fields, filter_smi_u32_fields_post_ssa,
    filter_split_i64_fields_post_ssa, global_vec_elem_ty, is_direct_global_vec_ty,
    is_global_vec_drop_glue, is_global_vec_ty, is_noop_global_vec_drop_glue,
    is_noop_global_vec_drop_glue_with_rcfree, is_string_drop_glue, is_unsafe_cell_descriptor,
    is_vec_len_field, native_vec_drop_glue_elem, native_vec_ta_kind, peeled_typed_array_kind,
    ta_zero_is_numeric_zero, ty_effectively_needs_drop, ty_effectively_needs_drop_for_heap,
    view_final_struct_field,
};

use array_identity::{compute_identity_free_array_params, compute_windowed_chunk_slice_params};
pub(crate) use array_identity::{
    compute_windowed_chunk_slice_params_post_abi, compute_windowed_chunk_slice_params_post_abi_with,
};
use boxes::{
    compute_safe_field_ref_params, scan_func_for_boxes_with_tails, zst_key_of, BoxFinalizeCtx,
    BoxScanAcc,
};
use containers::{
    collect_embedded_arr_vecs, collect_unowned_vec_consumers, collect_vec_internals_uses,
    func_uses_string_internals, rc_alloc_slice_item_tys, scan_func_for_packed_arr_vecs_cached,
    vec_resize_is_ta, EmbeddedArrVecCache,
};
pub(crate) use containers::{is_raw_vec_drop_glue, vec_item_ty};
pub(crate) use isolation::leaf_unsized_tail_ty;
use isolation::{
    func_has_unsized_dyn_byte_access, scan_func_for_conversion_hooks_and_addr_taken,
    verify_tier_a_isolation, ConversionHookFlags, TierAIsolation,
};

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
    /// Derives [`TypedHeapMode`] from the legacy `(typed_heap_enabled, non_rc_raw_alloc_reachable)`
    /// flags on [`HeapPlan`].
    #[inline]
    pub const fn from_flags(typed_heap_enabled: bool, non_rc_raw_alloc_reachable: bool) -> Self {
        if !typed_heap_enabled {
            Self::Off
        } else if non_rc_raw_alloc_reachable {
            Self::BlkRegistered
        } else {
            Self::Unregistered
        }
    }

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

/// Per-function MIR/JIR semantic flags for World-2 mixed-region / raw-memory auto-routing.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct World2FuncFlags {
    pub(super) has_ptr_mask_or_bitop: bool,
    pub(super) has_over_aligned: bool,
    pub(super) has_mixed_scalar_retype: bool,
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
    pub(crate) has_ptr_mask_or_bitop: bool,
    pub(crate) has_over_aligned: bool,
    pub(crate) has_mixed_scalar_retype: bool,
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
            && (demand.has_int_to_ptr || demand.has_over_aligned || demand.has_mixed_scalar_retype);
        if raw_alloc_hazard || demand.has_ptr_mask_or_bitop {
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

/// Whole-program heap and `_boxes` tracking plan passed into JIR-to-JS lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeapPlan {
    /// Mirrors `typed_heap_mode.is_unregistered()`.
    pub typed_heap_enabled: bool,
    pub typed_heap_mode: TypedHeapMode,
    pub world2_mode: World2Mode,
    /// Native strings require that no reachable code depend on the internal Vec layout.
    pub native_string_enabled: bool,
    /// Whether any reachable code can observe `String::capacity()` (directly or via `into_bytes` /
    /// fallback functions), requiring `NativeString` mutating ops to maintain `RawVec` amortized
    /// growth capacity on `s.cap`.
    pub string_capacity_observed: bool,
    /// Whether universal flat `Vec<T, Global>` (`{ buf, len }` / `{ buf, len, cap }`)
    /// is active (proven zero direct `.buf` / `Aggregate` / `Transmute` access to `Vec<T, Global>`
    /// internals and `!non_rc_raw_alloc_reachable`).
    pub native_vec_enabled: bool,
    /// Whether whole-program lossless UTF-16 JS-string carrier (`Vec<u16>`, `Box<[u16]>`,
    /// `Rc<[u16]>`, `&[u16]`) is active (proven zero raw-pointer/capacity/mutation escapes and
    /// profitable UTF-16 text bridging).
    pub utf16_str_enabled: bool,
    /// Whether any reachable non-hook code emits `__rt.retype_rc` (`Rc::from_raw`, `Arc::from_raw`,
    /// `Rc::<CStr>::from`, etc.), requiring `Rc`/`Arc` slice allocations to use contiguous
    /// `[hdr, ...]` `retype_rc` blocks rather than unregistered `{ strong, weak, value }` records.
    pub rc_retype_reachable: bool,
    /// Whether any reachable non-hook item reaches raw `__rust_alloc` / `__rust_alloc_zeroed` /
    /// `__rust_realloc` / `__rust_dealloc` (including `alloc::rc` / `alloc::sync` unsized allocs).
    pub raw_alloc_reachable: bool,
    /// Whether any reachable non-hook item outside `alloc::rc` / `alloc::sync` reaches raw
    /// `__rust_alloc` / `__rust_alloc_zeroed` / `__rust_realloc` / `__rust_dealloc`.
    pub non_rc_raw_alloc_reachable: bool,
    /// Whether ANY indirect type in the program can be looked up in `_boxes`.
    pub any_boxed: bool,
    /// Specific ADT `DefinitionId`s whose bare JS objects can be looked up in `_boxes`.
    pub boxed_defs: BTreeSet<DefinitionId>,
    /// Specific non-ADT structural shapes (tuples, closures, coroutines) tracked in `_boxes`.
    pub boxed_non_adt_keys: BTreeSet<NonAdtBoxKey>,
    /// Conservative fallback when opaque/declined items may box arbitrary non-ADTs.
    pub all_non_adt_boxed: bool,
    /// Conservative fallback when opaque/declined items may box arbitrary ADTs.
    pub all_adts_boxed: bool,
    /// ADT `DefinitionId`s whose non-transparent fields have raw pointers taken (`&raw const (*p).f`),
    /// requiring whole-element slot writes to overwrite in place via `_put` without needing `_boxes`
    /// tracking on `Vec::push`.
    pub raw_field_projected_defs: BTreeSet<DefinitionId>,
    /// Non-ADT structural shapes (tuples, closures, coroutines) whose fields/elements have raw
    /// pointers taken, requiring in-place overwrite via `_put` without `_boxes` tracking.
    pub raw_field_projected_non_adt_keys: BTreeSet<NonAdtBoxKey>,
    /// Internal multi-field struct `(peeled_struct_ty, field_idx)` `u32` fields stored as
    /// signed `Int32` (V8 Smi) under `ReleaseSpeed`.
    pub smi_u32_fields: BTreeSet<(TypeId, u32)>,
    /// Internal struct `(peeled_struct_ty, field_idx)` `i64`/`u64` fields split into `(f$lo, f$hi)`
    /// signed-`Int32` properties on the JS struct object.
    pub split_i64_fields: BTreeSet<(TypeId, u32)>,
    /// Global non-ZST, non-TypedArray `Vec<T, Global>` types (`table.peeled(vec_ty)`) whose
    /// `v.buf` is proven to stay a dense `PACKED_ELEMENTS` JS `Array` with `v.buf.length === v.len`
    /// everywhere (never observes `.capacity()`, raw pointers `as_ptr`/`as_mut_ptr`,
    /// `from_raw_parts`, `grow_one`, direct `.len` mutation, or `Const`/`Static` frozen `_nv_ea`).
    pub packed_arr_vec_types: BTreeSet<TypeId>,
    /// Whether whole-program `&str` provenance analysis promoted `&str` to `{ $b, $o, $l }` fat
    /// slices (when `string_provenance_observed` is false, `native_string_enabled` and fast
    /// fat-slice `str` hooks remain decoupled and active).
    pub fat_str: bool,
    /// Per-function bitmask (bits `0..64`) of parameters proven never to observe pointer identity
    /// (`===`, `ptr_eq`, `addr`, `offset_from`, `unwindow`, `dealloc`, `transmute`, or escape via
    /// return/global/opaque call). Used by `ptr.rs::all_array_refs_identity_free` so `&[E; N]`
    /// chunk views passed into pure leaf helpers (e.g. `#[inline(never)]` SIMD/ASCII kernels)
    /// can use zero-Proxy `TypedArray.prototype.subarray` instead of `__rt.array_ref`.
    pub identity_free_array_params: BTreeMap<JsName, u64>,
    /// Inter-procedural reference/pointer parameters proven never to observe pointer address,
    /// identity, ordering, arithmetic offset, or parent `_boxes` metadata.
    pub addr_free_ref_params: AddrFreeRefParams,
    /// ZST field types (`ZstKey`) that both cross a `&Z -> *const Z` / `&raw` boundary and have
    /// their pointer address/provenance observed, requiring `place.rs::step_field` to preserve
    /// their enclosing container's byte-offset address via `__rt.box` + `__rt.scale`.
    pub observed_zst_fields: BTreeSet<ZstKey>,
    /// Conservative fallback (e.g. `dev` / declined items) preserving container addresses for all
    /// ZST field projections.
    pub all_zst_fields_observed: bool,
}

/// Extended per-type container, box-tracking, raw-alloc isolation, and per-component pointer-world
/// plan data attached to [`HeapPlan`] without changing its public struct layout.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct HeapPlanExt {
    pub(crate) vec_internally_accessed_types: BTreeSet<TypeId>,
    pub(crate) all_vecs_internally_accessed: bool,
    pub(crate) vec_from_raw_disqualified_types: BTreeSet<TypeId>,
    pub(crate) all_vecs_from_raw_disqualified: bool,
    pub(crate) rc_retyped_types: BTreeSet<TypeId>,
    pub(crate) all_rc_retyped: bool,
    pub(crate) boxed_array_elems: BTreeSet<NonAdtElemKey>,
    pub(crate) all_arrays_boxed: bool,
    pub(crate) isolated_raw_alloc_needs_byte_slice_ref: bool,
    pub(crate) ptr_world: Option<PtrWorldPlan>,
}

/// Whole-program inter-procedural summary of reference/pointer parameters (`0..64`) proven never
/// to observe their pointer address, identity, ordering, arithmetic offset, or parent `_boxes`
/// metadata. Also carries optional extended [`HeapPlanExt`] metadata on [`HeapPlan`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AddrFreeRefParams {
    inner: addr_free::AddrFreeRefParams,
    pub(crate) unsize_vtables: BTreeMap<(TypeId, Option<DefinitionId>), u8>,
    pub(crate) offset0_only_read: BTreeMap<JsName, u64>,
    pub(crate) offset0_only_rw: BTreeMap<JsName, u64>,
    pub(crate) std_crate_ids: BTreeSet<u64>,
    pub(crate) ext: Option<Arc<HeapPlanExt>>,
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
            unsize_vtables: BTreeMap::new(),
            offset0_only_read: BTreeMap::new(),
            offset0_only_rw: BTreeMap::new(),
            std_crate_ids: BTreeSet::new(),
            ext: None,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
            && self.unsize_vtables.is_empty()
            && self.offset0_only_read.is_empty()
            && self.offset0_only_rw.is_empty()
            && self.std_crate_ids.is_empty()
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
    pub(crate) fn std_crate_ids(&self) -> &BTreeSet<u64> {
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
}

impl From<addr_free::AddrFreeRefParams> for AddrFreeRefParams {
    fn from(raw: addr_free::AddrFreeRefParams) -> Self {
        Self {
            inner: raw,
            unsize_vtables: BTreeMap::new(),
            offset0_only_read: BTreeMap::new(),
            offset0_only_rw: BTreeMap::new(),
            std_crate_ids: BTreeSet::new(),
            ext: None,
        }
    }
}

impl From<addr_free::SolvedAddrFreeRefParams> for AddrFreeRefParams {
    fn from(solved: addr_free::SolvedAddrFreeRefParams) -> Self {
        Self {
            inner: solved.params,
            unsize_vtables: solved.unsize_vtables,
            offset0_only_read: solved.offset0_only_read,
            offset0_only_rw: solved.offset0_only_rw,
            std_crate_ids: solved.std_crate_ids,
            ext: None,
        }
    }
}

/// Conservative default heap plan (Tier A off, all indirect writes keep `_put` / `_boxes`).
pub static DEFAULT_HEAP_PLAN: HeapPlan = HeapPlan {
    typed_heap_enabled: false,
    typed_heap_mode: TypedHeapMode::Off,
    world2_mode: World2Mode::Off,
    native_string_enabled: false,
    string_capacity_observed: true,
    native_vec_enabled: false,
    utf16_str_enabled: false,
    rc_retype_reachable: false,
    raw_alloc_reachable: true,
    non_rc_raw_alloc_reachable: true,
    any_boxed: true,
    boxed_defs: BTreeSet::new(),
    boxed_non_adt_keys: BTreeSet::new(),
    all_non_adt_boxed: true,
    all_adts_boxed: true,
    raw_field_projected_defs: BTreeSet::new(),
    raw_field_projected_non_adt_keys: BTreeSet::new(),
    smi_u32_fields: BTreeSet::new(),
    split_i64_fields: BTreeSet::new(),
    packed_arr_vec_types: BTreeSet::new(),
    fat_str: false,
    identity_free_array_params: BTreeMap::new(),
    addr_free_ref_params: AddrFreeRefParams::empty(),
    observed_zst_fields: BTreeSet::new(),
    all_zst_fields_observed: true,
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
    /// Canonical [`RawAllocReach`] summary for this plan.
    #[inline]
    pub const fn raw_alloc_reach(&self) -> RawAllocReach {
        RawAllocReach::from_flags(self.raw_alloc_reachable, self.non_rc_raw_alloc_reachable)
    }

    /// Canonical [`TypedHeapMode`] for this plan, falling back to legacy `(typed_heap_enabled,
    /// non_rc_raw_alloc_reachable)` flags when unit-test literals set only `typed_heap_enabled`.
    #[inline]
    pub const fn typed_heap_mode(&self) -> TypedHeapMode {
        match self.typed_heap_mode {
            TypedHeapMode::Off if self.typed_heap_enabled => {
                TypedHeapMode::from_flags(self.typed_heap_enabled, self.non_rc_raw_alloc_reachable)
            }
            mode => mode,
        }
    }

    /// Whether any Tier-A typed-heap mode (`BlkRegistered` or `Unregistered`) is active on this plan.
    #[inline]
    pub const fn has_typed_heap(&self) -> bool {
        self.typed_heap_mode().is_enabled()
    }

    /// Whether full unregistered Tier-A typed heap is active on this plan.
    #[inline]
    pub const fn is_unregistered_typed_heap(&self) -> bool {
        self.typed_heap_mode().is_unregistered()
    }

    /// Whether `_blk`-registered Tier-A typed heap is active on this plan.
    #[inline]
    pub const fn is_blk_registered_typed_heap(&self) -> bool {
        self.typed_heap_mode().is_blk_registered()
    }

    /// Whether `StandardOperation::RcAllocSlice` / `ArcAllocSlice` may lower to unregistered
    /// `{ strong, weak, value: TypedArray }` records (`Unregistered` typed heap with zero
    /// reachable `retype_rc` / `Rc::from_raw` recovery casts).
    #[inline]
    pub const fn rc_alloc_slice_enabled(&self) -> bool {
        self.typed_heap_enabled && !self.rc_retype_reachable
    }

    /// Whether any reachable non-hook item outside `alloc::rc`/`alloc::sync` reaches raw allocators.
    #[inline]
    pub const fn non_rc_raw_alloc_reachable(&self) -> bool {
        self.raw_alloc_reach().non_rc()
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
        self.all_zst_fields_observed || self.observed_zst_fields.contains(&zst_key_of(table, ty))
    }

    /// Whether storing a value of indirect type `ty` into a slot must register it in `_boxes`.
    pub fn needs_box_tracking(&self, table: &TypeTable, ty: TypeId) -> bool {
        if !self.any_boxed {
            return false;
        }
        let peeled = table.peeled(ty);
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt { def, .. }) => self.all_adts_boxed || self.boxed_defs.contains(def),
            Some(TypeKind::Array { .. }) => false,
            _ => {
                self.all_non_adt_boxed
                    || non_adt_box_key(table, peeled)
                        .is_none_or(|key| self.boxed_non_adt_keys.contains(&key))
            }
        }
    }

    /// Whether projecting an indirect field/element of type `ty` must record parent-slot metadata
    /// in `_boxes` (`__rt._track_field` / `__rt._track_elem`). Returns `false` only when neither
    /// `ty` nor any by-value sub-object inside `ty` can ever have its `_boxes` entry consulted.
    pub fn ty_needs_field_box_tracking(&self, table: &TypeTable, ty: TypeId) -> bool {
        if !self.any_boxed {
            return false;
        }
        if self.all_adts_boxed || self.all_non_adt_boxed {
            return true;
        }
        let mut needed = false;
        table.visit_types(
            ty,
            mires_object::jir::types::TypeWalk::ByValue,
            &mut |cur| {
                if needed {
                    return;
                }
                let peeled = table.peeled(cur);
                if table.unsized_tail(peeled).is_some() {
                    needed = true;
                    return;
                }
                match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Adt {
                        kind: mires_object::jir::types::AdtKind::Opaque,
                        ..
                    }) => {
                        needed = true;
                    }
                    Some(TypeKind::Adt { def, .. }) => {
                        if self.boxed_defs.contains(def)
                            || self.raw_field_projected_defs.contains(def)
                        {
                            needed = true;
                        }
                    }
                    Some(TypeKind::Array { element, .. }) => {
                        if !table.is_zst(*element) {
                            needed = true;
                        }
                    }
                    Some(
                        TypeKind::Tuple(_)
                        | TypeKind::Closure { .. }
                        | TypeKind::Coroutine(_)
                        | TypeKind::CoroutineClosure { .. },
                    ) if non_adt_box_key(table, peeled).is_none_or(|key| {
                        self.boxed_non_adt_keys.contains(&key)
                            || self.raw_field_projected_non_adt_keys.contains(&key)
                    }) =>
                    {
                        needed = true;
                    }
                    Some(
                        TypeKind::Dynamic { .. }
                        | TypeKind::Opaque
                        | TypeKind::Foreign(_)
                        | TypeKind::Slice(_)
                        | TypeKind::Str,
                    )
                    | None => {
                        needed = true;
                    }
                    _ => {}
                }
            },
        );
        needed
    }

    /// Whether whole-element slot writes to `ty` must overwrite the existing JS object in place
    /// via `_put` because a raw pointer to one of its non-transparent fields/elements was taken.
    pub fn needs_in_place_overwrite(&self, table: &TypeTable, ty: TypeId) -> bool {
        if self.raw_field_projected_defs.is_empty()
            && self.raw_field_projected_non_adt_keys.is_empty()
        {
            return false;
        }
        let peeled = table.peeled(ty);
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt { def, .. }) => self.raw_field_projected_defs.contains(def),
            Some(TypeKind::Array { .. }) => false,
            _ => non_adt_box_key(table, peeled)
                .is_none_or(|key| self.raw_field_projected_non_adt_keys.contains(&key)),
        }
    }

    #[inline]
    pub(crate) fn ext(&self) -> Option<&HeapPlanExt> {
        self.addr_free_ref_params.ext.as_deref()
    }

    pub(crate) fn set_ext(&mut self, ext: HeapPlanExt) {
        self.addr_free_ref_params.ext = Some(Arc::new(ext));
    }

    pub(crate) fn set_ptr_world(&mut self, plan: PtrWorldPlan) {
        let mut ext = self
            .addr_free_ref_params
            .ext
            .as_deref()
            .cloned()
            .unwrap_or_default();
        ext.ptr_world = Some(plan);
        self.addr_free_ref_params.ext = Some(Arc::new(ext));
    }

    /// Copies the solved address-free, unsize-vtable, offset-0-only, and std-crate maps from
    /// `other` without clobbering `self`'s attached [`HeapPlanExt`].
    pub fn copy_addr_free_maps_from(&mut self, other: &HeapPlan) {
        self.addr_free_ref_params.no_addr_no_ret =
            other.addr_free_ref_params.no_addr_no_ret.clone();
        self.addr_free_ref_params.no_addr_may_ret =
            other.addr_free_ref_params.no_addr_may_ret.clone();
        self.addr_free_ref_params.unsize_vtables =
            other.addr_free_ref_params.unsize_vtables.clone();
        self.addr_free_ref_params.offset0_only_read =
            other.addr_free_ref_params.offset0_only_read.clone();
        self.addr_free_ref_params.offset0_only_rw =
            other.addr_free_ref_params.offset0_only_rw.clone();
        self.addr_free_ref_params.std_crate_ids = other.addr_free_ref_params.std_crate_ids.clone();
    }

    /// Per-`TypeId` `NativeVec` gate: `true` when `native_vec_enabled` is active and `vec_ty`
    /// (peeled `Vec<T, Global>`) is neither internally accessed nor disqualified by a raw-alloc
    /// `Vec::from_raw_parts` call.
    pub fn is_native_vec_ty(&self, table: &TypeTable, vec_ty: TypeId) -> bool {
        if !self.native_vec_enabled {
            return false;
        }
        let Some(ext) = self.ext() else {
            return true;
        };
        if ext.all_vecs_internally_accessed || ext.all_vecs_from_raw_disqualified {
            return false;
        }
        let peeled = table.peeled(vec_ty);
        !ext.vec_internally_accessed_types.contains(&peeled)
            && !ext.vec_from_raw_disqualified_types.contains(&peeled)
    }

    /// Whether any specific `Vec<T, Global>` type is disqualified while `native_vec_enabled` stays
    /// active for other `Vec` types.
    #[inline]
    pub fn has_disqualified_vecs(&self) -> bool {
        self.ext().is_some_and(|e| {
            e.all_vecs_internally_accessed
                || e.all_vecs_from_raw_disqualified
                || !e.vec_internally_accessed_types.is_empty()
                || !e.vec_from_raw_disqualified_types.is_empty()
        })
    }

    /// Whether any `Vec<T, Global>` failed Tier-A-only `from_raw_parts` verification (requiring
    /// `TypedDealloc`/`TypedRealloc` to check `_blk` ownership dynamically).
    #[inline]
    pub fn has_vec_from_raw_disqualified(&self) -> bool {
        self.ext().is_some_and(|e| {
            e.all_vecs_from_raw_disqualified || !e.vec_from_raw_disqualified_types.is_empty()
        })
    }

    /// Per-`TypeId` `Rc<[T]>`/`Arc<[T]>` retype gate (`pointee_ty` is peeled `RcInner<[T]>` or
    /// leaf `[T]`/`str`).
    #[inline]
    pub fn is_rc_retyped(&self, pointee_ty: TypeId) -> bool {
        let Some(ext) = self.ext() else {
            return self.rc_retype_reachable;
        };
        ext.all_rc_retyped || ext.rc_retyped_types.contains(&pointee_ty)
    }

    /// Whether non-RC raw allocations were isolated under `!byte_views.raw_byte_derefs()`,
    /// requiring `byte_slice_ref` / `read_array` guards on raw-allocating components.
    #[inline]
    pub fn isolated_raw_alloc_needs_byte_slice_ref(&self) -> bool {
        self.ext()
            .is_some_and(|e| e.isolated_raw_alloc_needs_byte_slice_ref)
    }

    /// Whole-program solved per-component pointer-world plan, if computed.
    #[inline]
    pub fn ptr_world(&self) -> Option<&PtrWorldPlan> {
        self.ext().and_then(|e| e.ptr_world.as_ref())
    }

    /// Per-type `_boxes` tracking predicate covering ADTs, non-ADT aggregates, arrays, and
    /// `PodFlat` structs/tuples (replacing coarse `self.any_boxed` on array element stores).
    pub fn ty_needs_box_tracking(&self, table: &TypeTable, ty: TypeId) -> bool {
        let peeled = table.peeled(ty);
        if !table.is_indirect(peeled) {
            return false;
        }
        if !self.any_boxed {
            let Some(ext) = self.ext() else {
                return false;
            };
            if !ext.all_arrays_boxed && ext.boxed_array_elems.is_empty() {
                return false;
            }
        }
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Array { element, .. }) => {
                let arr_boxed = match self.ext() {
                    Some(ext) => {
                        ext.all_arrays_boxed
                            || ext
                                .boxed_array_elems
                                .contains(&non_adt_elem_key(table, *element))
                    }
                    None => self.all_non_adt_boxed || self.all_adts_boxed,
                };
                arr_boxed || self.ty_needs_box_tracking(table, *element)
            }
            _ => {
                if self.needs_box_tracking(table, peeled) {
                    return true;
                }
                if let Some(ext) = self.ext() {
                    if ext.all_arrays_boxed
                        || ext
                            .boxed_array_elems
                            .contains(&non_adt_elem_key(table, peeled))
                    {
                        return true;
                    }
                }
                false
            }
        }
    }

    /// Whether `vec_ty` (a non-ZST, non-TypedArray `Vec<T, Global>`) is proven safe for dense
    /// `PACKED_ELEMENTS` JS Array storage (`v.buf.length === v.len`, push via `v.buf.push(x)`,
    /// pop via `v.buf.pop()`).
    pub fn is_packed_arr_vec(&self, table: &TypeTable, vec_ty: TypeId) -> bool {
        self.is_native_vec_ty(table, vec_ty)
            && self.packed_arr_vec_types.contains(&table.peeled(vec_ty))
    }

    /// Whether any Tier-A native heap/string/vec lowering mode is enabled.
    fn any_native_enabled(&self) -> bool {
        self.has_typed_heap() || self.native_string_enabled || self.native_vec_enabled
    }

    /// Whether `item` is a no-op `String` or `Vec<T, Global>` drop glue bypassed under this plan.
    fn skips_drop_glue(&self, item: Option<&LinkItem>) -> bool {
        if self.native_string_enabled && is_string_drop_glue(item) {
            return true;
        }
        if self.native_vec_enabled {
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

    /// Whether `item` is a hook or no-op drop glue bypassed under this plan's enabled modes.
    pub(crate) fn skips_hook(&self, item: Option<&LinkItem>) -> bool {
        let policy = InterceptedOpPolicy::from_heap(self, self.fat_str);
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
                if matches!(
                    op,
                    StandardOperation::RcAllocSlice | StandardOperation::ArcAllocSlice
                ) {
                    if let Some((rc_inner, tail_leaf)) = rc_alloc_slice_item_tys(item) {
                        return !self.is_rc_retyped(rc_inner)
                            && tail_leaf.is_none_or(|t| !self.is_rc_retyped(t));
                    }
                    return !self.rc_retype_reachable;
                }
                return true;
            }
        }
        self.skips_drop_glue(item)
    }
}

struct FilterReprPolicy<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    live: &'a BTreeSet<JsName>,
    heap: &'a HeapPlan,
    op_policy: InterceptedOpPolicy,
}

impl<F: std::borrow::Borrow<Func>> ReachPolicy<JsName> for FilterReprPolicy<'_, F> {
    fn expand(&mut self, name: &JsName, enqueue: &mut dyn FnMut(JsName)) {
        let Some(item) = self.table.get(name) else {
            return;
        };
        if item_std_op(Some(item)).is_some_and(|op| self.op_policy.skips_hook_in_reachability(op))
            || self.heap.skips_drop_glue(Some(item))
        {
            return;
        }
        let func_opt = self
            .funcs
            .get(name)
            .and_then(|r| r.as_ref().ok())
            .map(std::borrow::Borrow::borrow);
        if let (Some(func), Some(interns)) = (func_opt, item.jir.interns()) {
            let dead_fallbacks = dead_inline_intrinsic_fallbacks(func, interns);
            let vec_drop_is_native = self.op_policy.native_vec
                && is_global_vec_drop_glue(Some(item))
                && containers::vec_item_ty(Some(item))
                    .is_some_and(|vt| self.heap.is_native_vec_ty(&interns.types, vt));
            for callee in jir_callees(func, interns, self.op_policy) {
                let target_item = self.table.get(callee);
                if vec_drop_is_native && is_raw_vec_drop_glue(target_item) {
                    continue;
                }
                if !self.heap.skips_hook(target_item) {
                    if let Some(live_name) = self.live.get(callee) {
                        enqueue(live_name.clone());
                    }
                }
            }
            for r in &item.refs {
                if dead_fallbacks.contains(r.as_str()) {
                    continue;
                }
                if !self.live.contains(r) || self.heap.skips_hook(self.table.get(r)) {
                    continue;
                }
                if vec_drop_is_native && is_raw_vec_drop_glue(self.table.get(r)) {
                    continue;
                }
                if self.op_policy.typed_heap
                    && (is_global_alloc_impl_item_opt(self.table.get(r))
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
                if self.live.contains(r) && !self.heap.skips_hook(self.table.get(r)) {
                    enqueue(r.clone());
                }
            }
        }
    }
}

/// Filters `live` down to items reachable when intercepted Tier A typed-heap / native-`String` /
/// fast-`str` fallback hooks are excluded, so dead hook bodies (e.g. `mires_str_push` calling
/// `Vec<u8>::push`) do not pin `RawVec` alive in the representation planner's dependency graph.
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
                || opts.roots.iter().any(|r| r == name.as_str()))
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

    let skip_fast_str_hooks = heap.typed_heap_enabled && (!heap.fat_str || opts.is_optimized());
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str)
        .with_skip_fast_str_hooks(skip_fast_str_hooks);
    let mut policy = FilterReprPolicy {
        table,
        funcs,
        live,
        heap,
        op_policy,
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
    analyze_reachable_with_str_prov_and_pod_flat_ex(
        table,
        funcs,
        native_bodies,
        opts,
        byte_views,
        fat_str,
        string_provenance_observed,
        None,
    )
}

/// Computes the whole-program [`HeapAnalysis`], threading selected [`PodFlatPlan`] flat byte
/// structs/tuples into Tier-A isolation, box tracking, and array/chunk-slice analyses.
#[expect(
    clippy::too_many_arguments,
    reason = "whole-program heap analysis entry threads program tables, options, byte-views, str provenance, and PodFlatPlan"
)]
pub fn analyze_reachable_with_str_prov_and_pod_flat_ex<F: std::borrow::Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    byte_views: ByteViewPlan,
    fat_str: bool,
    string_provenance_observed: bool,
    pod_flat: Option<&PodFlatPlan>,
) -> HeapAnalysis {
    let allocator_provider = table
        .values()
        .fold(AllocatorProvider::Unknown, |acc, item| {
            acc.merge(item.allocator_provider)
        });
    let default_allocator = allocator_provider == AllocatorProvider::Default;
    let default_opt = opts.is_optimized() && default_allocator;
    let mut typed_heap_enabled = default_opt;
    let mut skip_rc_alloc_slice = typed_heap_enabled;
    let mut skip_native_string = default_opt && (!fat_str || !string_provenance_observed);
    let mut skip_native_vec = typed_heap_enabled;
    let mut disqualified_vecs: BTreeSet<TypeId> = BTreeSet::new();
    let mut retyped_rc_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut observed_tier_a_byte_retype = false;

    loop {
        let skip_fast_str_hooks = typed_heap_enabled;
        let policy = InterceptedOpPolicy {
            typed_heap: typed_heap_enabled,
            rc_alloc_slice: skip_rc_alloc_slice,
            native_string: skip_native_string,
            native_vec: skip_native_vec,
            fat_str,
            skip_fast_str_hooks,
        };
        let reach = run_reachability(
            table,
            funcs,
            native_bodies,
            opts,
            byte_views,
            policy,
            pod_flat,
            &disqualified_vecs,
            &retyped_rc_types,
        );
        let isolation = if typed_heap_enabled {
            let iso =
                verify_tier_a_isolation(table, funcs, opts, byte_views, policy, &reach, pod_flat);
            observed_tier_a_byte_retype |= iso.byte_buf_retyped_on_tier_a;
            iso
        } else {
            TierAIsolation {
                non_rc_raw_alloc_reachable: reach.raw_alloc_reach.non_rc(),
                byte_buf_retyped_on_tier_a: observed_tier_a_byte_retype
                    || reach.has_fallback_byte_retype,
                isolated_raw_alloc_needs_byte_slice_ref: false,
                vec_from_raw_disqualified_types: BTreeSet::new(),
                all_vecs_from_raw_disqualified: false,
                debug_reason: None,
            }
        };
        let eff_non_rc_raw_alloc = isolation.non_rc_raw_alloc_reachable;
        let mut next_disqualified_vecs = disqualified_vecs.clone();
        next_disqualified_vecs.extend(reach.vec_internally_accessed_types.iter().copied());
        next_disqualified_vecs.extend(isolation.vec_from_raw_disqualified_types.iter().copied());
        let unowned_vec_conflict = next_disqualified_vecs
            .iter()
            .any(|v| reach.unowned_vec_consumers.contains(v));
        let all_vecs_disqualified = reach.all_vecs_internally_accessed
            || isolation.all_vecs_from_raw_disqualified
            || unowned_vec_conflict;

        let mut next_retyped_rc = retyped_rc_types.clone();
        next_retyped_rc.extend(reach.rc_retyped_types.iter().copied());
        let all_rc_retyped = reach.all_rc_retyped || reach.has_fallback_fn;

        let next_typed =
            typed_heap_enabled && !eff_non_rc_raw_alloc && !isolation.byte_buf_retyped_on_tier_a;
        let next_rc_alloc_slice = next_typed && skip_rc_alloc_slice && !all_rc_retyped;
        let next_vec =
            next_typed && skip_native_vec && !all_vecs_disqualified && !eff_non_rc_raw_alloc;
        let next_string = skip_native_string && !reach.string_internally_accessed;

        if next_typed == typed_heap_enabled
            && next_rc_alloc_slice == skip_rc_alloc_slice
            && next_string == skip_native_string
            && next_vec == skip_native_vec
            && next_disqualified_vecs == disqualified_vecs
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
                    "[heap] typed={} typed_mode={:?} nvec={} nstr={} raw_alloc={} non_rc_raw={} raw_non_rc_pre_iso={} retype_block={} str_int={} vec_int={} vec_int_tys={} vec_from_raw_disq={} rc_retype_tys={} str_into_bytes={} str_from_vec={} vec_from_raw={} bv_raw={} bv_elide_scalar={} fat_str={} str_prov_obs={} reason={:?}",
                    typed_heap_enabled,
                    typed_heap_mode,
                    next_vec,
                    next_string,
                    reach.raw_alloc_reach.any(),
                    eff_non_rc_raw_alloc,
                    reach.raw_alloc_reach.non_rc(),
                    isolation.byte_buf_retyped_on_tier_a,
                    reach.string_internally_accessed,
                    all_vecs_disqualified,
                    reach.vec_internally_accessed_types.len(),
                    isolation.vec_from_raw_disqualified_types.len(),
                    next_retyped_rc.len(),
                    reach.native_str_into_bytes_reachable,
                    reach.native_str_from_vec_reachable,
                    reach.native_vec_from_raw_parts_reachable,
                    byte_views.raw_byte_derefs(),
                    byte_views.elide_scale_scalar(),
                    fat_str,
                    string_provenance_observed,
                    isolation.debug_reason,
                );
            }
            let (identity_free_array_params, windowed_chunk_slice_params) =
                if opts.is_optimized() && !byte_views.raw_byte_derefs() {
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
            let reachable_all = reach.reachable_all.clone();
            let mut analysis = reach.finalize_plan(FinalizePlanInput {
                default_allocator,
                eff_non_rc_raw_alloc,
                native_string_enabled: next_string,
                native_vec_enabled: next_vec,
                typed_heap_mode,
                all_vecs_internally_accessed: all_vecs_disqualified,
                vec_from_raw_disqualified_types: isolation.vec_from_raw_disqualified_types,
                all_vecs_from_raw_disqualified: isolation.all_vecs_from_raw_disqualified,
                all_rc_retyped,
                isolated_raw_alloc_needs_byte_slice_ref: isolation
                    .isolated_raw_alloc_needs_byte_slice_ref,
            });
            let root_set: BTreeSet<JsName> = reach::root_seeds(table, &opts.roots, false)
                .into_iter()
                .collect();
            let ptr_config = PtrWorldSolveConfig::from_modes(
                default_allocator,
                opts.is_optimized(),
                analysis.plan.world2_mode,
                byte_views.mode(),
                analysis.plan.raw_alloc_reachable,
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
                reach.raw_alloc_reach.non_rc(),
                eff_non_rc_raw_alloc,
                isolation.byte_buf_retyped_on_tier_a,
                reach.string_internally_accessed,
                all_vecs_disqualified,
                isolation.debug_reason,
            );
        }
        typed_heap_enabled = next_typed;
        skip_rc_alloc_slice = next_rc_alloc_slice;
        skip_native_string = next_string;
        skip_native_vec = next_vec;
        disqualified_vecs = next_disqualified_vecs;
        retyped_rc_types = next_retyped_rc;
    }
}

/// Runs exact whole-program Tier-A allocator and byte-retype isolation verification
/// ([`verify_tier_a_isolation`]) over `table` + `funcs` and returns
/// `(eff_non_rc_raw_alloc, byte_buf_retyped_on_tier_a)` for feeding into
/// [`partition_facts::solve_heap_and_byte_views_from_partition_facts`].
#[expect(
    clippy::too_many_arguments,
    reason = "exact Tier-A isolation entry threads program tables, options, byte-views, str provenance, and PodFlatPlan"
)]
pub(crate) fn run_exact_tier_a_isolation<F: std::borrow::Borrow<Func> + Sync>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    byte_views: ByteViewPlan,
    fat_str: bool,
    string_provenance_observed: bool,
    pod_flat: Option<&PodFlatPlan>,
) -> (bool, bool) {
    let mut skip_rc_alloc_slice = true;
    let mut skip_native_string = !fat_str || !string_provenance_observed;
    let mut skip_native_vec = true;
    let mut disqualified_vecs: BTreeSet<TypeId> = BTreeSet::new();
    let mut retyped_rc_types: BTreeSet<TypeId> = BTreeSet::new();
    loop {
        let policy = InterceptedOpPolicy {
            typed_heap: true,
            rc_alloc_slice: skip_rc_alloc_slice,
            native_string: skip_native_string,
            native_vec: skip_native_vec,
            fat_str,
            skip_fast_str_hooks: true,
        };
        let reach = run_reachability(
            table,
            funcs,
            native_bodies,
            opts,
            byte_views,
            policy,
            pod_flat,
            &disqualified_vecs,
            &retyped_rc_types,
        );
        let iso = verify_tier_a_isolation(table, funcs, opts, byte_views, policy, &reach, pod_flat);
        let mut next_disq_vecs = disqualified_vecs.clone();
        next_disq_vecs.extend(reach.vec_internally_accessed_types.iter().copied());
        next_disq_vecs.extend(iso.vec_from_raw_disqualified_types.iter().copied());
        let all_vecs_disq = reach.all_vecs_internally_accessed
            || iso.all_vecs_from_raw_disqualified
            || next_disq_vecs
                .iter()
                .any(|v| reach.unowned_vec_consumers.contains(v));
        let mut next_rc = retyped_rc_types.clone();
        next_rc.extend(reach.rc_retyped_types.iter().copied());
        let all_rc_retyped = reach.all_rc_retyped || reach.has_fallback_fn;

        let next_typed = !iso.non_rc_raw_alloc_reachable && !iso.byte_buf_retyped_on_tier_a;
        let next_rc_alloc_slice = next_typed && skip_rc_alloc_slice && !all_rc_retyped;
        let next_vec =
            next_typed && skip_native_vec && !all_vecs_disq && !iso.non_rc_raw_alloc_reachable;
        let next_string = skip_native_string && !reach.string_internally_accessed;
        if !next_typed
            || (next_rc_alloc_slice == skip_rc_alloc_slice
                && next_vec == skip_native_vec
                && next_string == skip_native_string
                && next_disq_vecs == disqualified_vecs
                && next_rc == retyped_rc_types)
        {
            return (
                iso.non_rc_raw_alloc_reachable,
                iso.byte_buf_retyped_on_tier_a,
            );
        }
        skip_rc_alloc_slice = next_rc_alloc_slice;
        skip_native_vec = next_vec;
        skip_native_string = next_string;
        disqualified_vecs = next_disq_vecs;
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

    pub(super) fn pop(&mut self) -> Option<(JsName, bool)> {
        self.queue.pop_front()
    }
}

struct HeapReachState<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &'a BTreeMap<JsName, NativeBody>,
    vtables: BTreeMap<(TypeId, Option<DefinitionId>), &'a JsName>,
    byte_views: ByteViewPlan,
    op_policy: InterceptedOpPolicy,
    disqualified_vecs: &'a BTreeSet<TypeId>,
    retyped_rc_types: &'a BTreeSet<TypeId>,
    bfs: TwoColorBfs,
    raw_alloc_reach: RawAllocReach,
    box_acc: BoxScanAcc,
    string_internally_accessed: bool,
    vec_internally_accessed_types: BTreeSet<TypeId>,
    all_vecs_internally_accessed: bool,
    unowned_vec_consumers: BTreeSet<TypeId>,
    native_vec_from_raw_parts_reachable: bool,
    native_str_into_bytes_reachable: bool,
    native_str_from_vec_reachable: bool,
    native_str_capacity_reachable: bool,
    rc_retyped_types: BTreeSet<TypeId>,
    all_rc_retyped: bool,
    has_fallback_fn: bool,
    has_fallback_byte_retype: bool,
    has_non_rc_fallback_raw_alloc: bool,
    has_int_to_ptr: bool,
    world2_flags: World2FuncFlags,
    reachable_all: BTreeSet<JsName>,
    reachable_jir: BTreeSet<JsName>,
    reachable_non_rc_jir: BTreeSet<JsName>,
    addr_taken_items: BTreeSet<JsName>,
    packed_arr_candidates: BTreeSet<TypeId>,
    packed_arr_disqualified: TrackedSet<TypeId>,
    addr_free_ref_params: AddrFreeRefParams,
    scanned_funcs: BTreeSet<JsName>,
}

pub(super) struct ReachOutcome {
    byte_views: ByteViewPlan,
    typed_heap_enabled: bool,
    fat_str: bool,
    pub(super) raw_alloc_reach: RawAllocReach,
    box_acc: BoxScanAcc,
    string_internally_accessed: bool,
    vec_internally_accessed_types: BTreeSet<TypeId>,
    all_vecs_internally_accessed: bool,
    unowned_vec_consumers: BTreeSet<TypeId>,
    pub(super) native_vec_from_raw_parts_reachable: bool,
    native_str_into_bytes_reachable: bool,
    native_str_from_vec_reachable: bool,
    native_str_capacity_reachable: bool,
    rc_retyped_types: BTreeSet<TypeId>,
    all_rc_retyped: bool,
    pub(super) has_fallback_fn: bool,
    pub(super) has_fallback_byte_retype: bool,
    pub(super) has_non_rc_fallback_raw_alloc: bool,
    has_int_to_ptr: bool,
    world2_flags: World2FuncFlags,
    reachable_all: BTreeSet<JsName>,
    pub(super) reachable_jir: BTreeSet<JsName>,
    pub(super) reachable_non_rc_jir: BTreeSet<JsName>,
    pub(super) addr_taken_items: BTreeSet<JsName>,
    packed_arr_candidates: BTreeSet<TypeId>,
    packed_arr_disqualified: TrackedSet<TypeId>,
    addr_free_ref_params: AddrFreeRefParams,
}

struct FinalizePlanInput {
    default_allocator: bool,
    eff_non_rc_raw_alloc: bool,
    native_string_enabled: bool,
    native_vec_enabled: bool,
    typed_heap_mode: TypedHeapMode,
    all_vecs_internally_accessed: bool,
    vec_from_raw_disqualified_types: BTreeSet<TypeId>,
    all_vecs_from_raw_disqualified: bool,
    all_rc_retyped: bool,
    isolated_raw_alloc_needs_byte_slice_ref: bool,
}

impl ReachOutcome {
    fn finalize_plan(self, input: FinalizePlanInput) -> HeapAnalysis {
        let FinalizePlanInput {
            default_allocator,
            eff_non_rc_raw_alloc,
            native_string_enabled,
            native_vec_enabled,
            typed_heap_mode,
            all_vecs_internally_accessed,
            vec_from_raw_disqualified_types,
            all_vecs_from_raw_disqualified,
            all_rc_retyped,
            isolated_raw_alloc_needs_byte_slice_ref,
        } = input;
        let effective_raw_alloc =
            RawAllocReach::from_flags(self.raw_alloc_reach.any(), eff_non_rc_raw_alloc);
        let boxes = self.box_acc.finalize(BoxFinalizeCtx {
            typed_heap_enabled: self.typed_heap_enabled,
            raw_alloc_reach: effective_raw_alloc,
            byte_views: self.byte_views,
            has_fallback_fn: self.has_fallback_fn,
        });
        let packed_arr_vec_types = if native_vec_enabled && !self.packed_arr_disqualified.is_all() {
            self.packed_arr_candidates
                .into_iter()
                .filter(|ty| {
                    !self.packed_arr_disqualified.contains(ty)
                        && !self.vec_internally_accessed_types.contains(ty)
                        && !vec_from_raw_disqualified_types.contains(ty)
                })
                .collect()
        } else {
            BTreeSet::new()
        };
        let (all_adts_boxed, boxed_defs) = boxes.boxed_defs.into_parts();
        let (all_non_adt_boxed, boxed_non_adt_keys) = boxes.boxed_non_adt_keys.into_parts();
        let (all_arrays_boxed, boxed_array_elems) = boxes.boxed_array_elems.into_parts();
        let (all_zst_fields_observed, observed_zst_fields) = boxes.observed_zst_fields.into_parts();
        let has_int_to_ptr = self.has_int_to_ptr || self.has_fallback_fn;
        let world2_mode = World2Mode::compute(World2Demand {
            default_allocator,
            raw_alloc_non_rc: self.raw_alloc_reach.non_rc(),
            has_int_to_ptr,
            has_ptr_mask_or_bitop: self.world2_flags.has_ptr_mask_or_bitop,
            has_over_aligned: self.world2_flags.has_over_aligned,
            has_mixed_scalar_retype: self.world2_flags.has_mixed_scalar_retype,
        });
        debug_assert_eq!(self.typed_heap_enabled, typed_heap_mode.is_unregistered());
        let rc_retype_reachable =
            all_rc_retyped || !self.rc_retyped_types.is_empty() || self.has_fallback_fn;
        let mut plan = HeapPlan {
            typed_heap_enabled: typed_heap_mode.is_unregistered(),
            typed_heap_mode,
            world2_mode,
            native_string_enabled,
            string_capacity_observed: self.native_str_capacity_reachable
                || self.native_str_into_bytes_reachable
                || self.has_fallback_fn,
            native_vec_enabled,
            utf16_str_enabled: false,
            rc_retype_reachable,
            raw_alloc_reachable: effective_raw_alloc.any(),
            non_rc_raw_alloc_reachable: effective_raw_alloc.non_rc(),
            any_boxed: boxes.any_boxed,
            boxed_defs,
            boxed_non_adt_keys,
            all_non_adt_boxed,
            all_adts_boxed,
            raw_field_projected_defs: boxes.raw_field_projected_defs,
            raw_field_projected_non_adt_keys: boxes.raw_field_projected_non_adt_keys,
            smi_u32_fields: BTreeSet::new(),
            split_i64_fields: BTreeSet::new(),
            packed_arr_vec_types,
            fat_str: self.fat_str,
            identity_free_array_params: BTreeMap::new(),
            addr_free_ref_params: self.addr_free_ref_params,
            observed_zst_fields,
            all_zst_fields_observed,
        };
        plan.set_ext(HeapPlanExt {
            vec_internally_accessed_types: self.vec_internally_accessed_types,
            all_vecs_internally_accessed,
            vec_from_raw_disqualified_types,
            all_vecs_from_raw_disqualified,
            rc_retyped_types: self.rc_retyped_types,
            all_rc_retyped: all_rc_retyped || self.has_fallback_fn,
            boxed_array_elems,
            all_arrays_boxed,
            isolated_raw_alloc_needs_byte_slice_ref,
            ptr_world: None,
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

impl<'a, F> HeapReachState<'a, F> {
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
        if matches!(
            op,
            StandardOperation::RcAllocSlice | StandardOperation::ArcAllocSlice
        ) && self.item_rc_retyped(item)
        {
            return false;
        }
        true
    }

    fn skips_vec_drop(&self, item: Option<&LinkItem>) -> bool {
        self.op_policy.native_vec
            && is_noop_global_vec_drop_glue(
                item,
                self.op_policy.native_string,
                self.op_policy.native_vec,
            )
            && !self.item_vec_disqualified(item)
    }

    fn visit_native_body(&mut self, body: &NativeBody, from_non_rc: bool) {
        for ident in reach::native_body_idents(body) {
            if ident == "resolve_addr" {
                self.has_int_to_ptr = true;
            }
            if ident == "ptr_mask" || ident == "ptr_bitop" {
                self.world2_flags.has_ptr_mask_or_bitop = true;
            }
            if let Some((key, _)) = self.table.get_key_value(ident.as_str()) {
                self.addr_taken_items.insert(key.clone());
                self.bfs.enqueue(key, from_non_rc);
            }
        }
    }

    fn visit_jir_item(
        &mut self,
        name: &JsName,
        item: &LinkItem,
        func: &Func,
        interns: &Interns,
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
        for callee in jir_callees(func, interns, self.op_policy) {
            let target_entry = self.table.get_key_value(callee);
            let target_item = target_entry.map(|(_, v)| v);
            if self.op_policy.native_string && is_string_drop_glue(target_item) {
                continue;
            }
            if self.skips_vec_drop(target_item) {
                continue;
            }
            if is_raw_alloc_shim_name(callee) {
                self.raw_alloc_reach.record(next_non_rc);
            }
            if let Some((key, _)) = target_entry {
                self.bfs.enqueue(key, next_non_rc);
            }
        }
        // Follow any vtables, statics, or function references introduced by post-inline
        // `CastKind::PointerCoercion` (unsizing / fn-ptr reification) or `OpKind::Const` whose
        // pre-inline `item.refs` on the caller did not yet include them.
        let mut inlined_refs: BTreeSet<&str> = BTreeSet::new();
        for b_id in reachable_blocks(func, &interns.types) {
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
                                self.vtables.get(&(concrete, principal)).map(|n| n.as_str())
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
                                crate::analysis::std_index::ConstTreeRef::Vtable(v) => {
                                    interns.str(v)
                                }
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
        for rname in inlined_refs {
            if let Some((key, ref_item)) = self.table.get_key_value(rname) {
                if self.skips_hook_item(Some(ref_item), self.op_policy) {
                    continue;
                }
                if self.op_policy.native_string && is_string_drop_glue(Some(ref_item)) {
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
        let dead_fallbacks = dead_inline_intrinsic_fallbacks(func, interns);
        for r in &item.refs {
            if dead_fallbacks.contains(r.as_str()) {
                continue;
            }
            let Some(ref_item) = self.table.get(r) else {
                continue;
            };
            if self.skips_hook_item(Some(ref_item), self.op_policy) {
                continue;
            }
            if self.op_policy.native_string && is_string_drop_glue(Some(ref_item)) {
                continue;
            }
            if self.skips_vec_drop(Some(ref_item))
                || (self.op_policy.native_vec
                    && is_global_vec_drop_glue(Some(item))
                    && !self.item_vec_disqualified(Some(item))
                    && is_raw_vec_drop_glue(Some(ref_item)))
            {
                continue;
            }
            if self.op_policy.typed_heap
                && is_global_alloc_impl_item(ref_item)
                && !in_rc_or_sync
                && !in_alloc_global_impl
            {
                // Only follow `Global::alloc_impl_*` / `grow_impl_*` / `shrink_impl_*` if
                // actually referenced in the JIR body (already covered by `jir_callees`).
                continue;
            }
            if self.op_policy.typed_heap && is_raw_alloc_shim_name(r.as_str()) {
                // Only count raw alloc shims that actually appear in `jir_callees` (avoid
                // stale item.refs from dead branches / pruned hooks).
                continue;
            }
            self.bfs.enqueue(r, next_non_rc);
        }
    }

    fn visit_fallback_item(&mut self, name: &JsName, item: &LinkItem, next_non_rc: bool) {
        // Non-JIR or declined item: scan JS conservatively.
        if self.scanned_funcs.insert(name.clone()) {
            if item.kind == ItemKind::Fn {
                self.has_fallback_fn = true;
                if item.js.contains("__rt.unscale(")
                    || item.js.contains("__rt.unscale_uninit(")
                    || item.js.contains("__rt.unscale_1_ind(")
                    || item.js.contains("__rt.pod_unbyte_view(")
                    || item.js.contains("__rt.retype(")
                {
                    self.has_fallback_byte_retype = true;
                }
                if item.js.contains("__rt.nstr_into_vec(")
                    || item.js.contains("mires_str_into_bytes")
                    || item
                        .refs
                        .iter()
                        .any(|r| r.as_str().contains("mires_str_into_bytes"))
                {
                    self.native_str_into_bytes_reachable = true;
                }
                if item.js.contains("mires_str_from_vec_unchecked")
                    || item
                        .refs
                        .iter()
                        .any(|r| r.as_str().contains("mires_str_from_vec_unchecked"))
                {
                    self.native_str_from_vec_reachable = true;
                }
                if item.js.contains("mires_str_capacity")
                    || item
                        .refs
                        .iter()
                        .any(|r| r.as_str().contains("mires_str_capacity"))
                {
                    self.native_str_capacity_reachable = true;
                }
                if item.js.contains("__rt.nv_from_raw_parts(")
                    || item.js.contains("mires_vec_from_raw_parts")
                    || item
                        .refs
                        .iter()
                        .any(|r| r.as_str().contains("mires_vec_from_raw_parts"))
                {
                    self.native_vec_from_raw_parts_reachable = true;
                }
                if item.js.contains("__rt.retype_rc(") {
                    self.all_rc_retyped = true;
                }
            }
            if item.js.contains("__rt.resolve_addr(") {
                self.has_int_to_ptr = true;
            }
            if item.js.contains("__rt.ptr_mask(") || item.js.contains("__rt.ptr_bitop(") {
                self.world2_flags.has_ptr_mask_or_bitop = true;
            }
            if item.js.contains("__rt.alloc(")
                || item.js.contains("__rt.alloc_zeroed(")
                || item.js.contains("__rt.realloc(")
                || item.js.contains("__rt.dealloc(")
            {
                self.raw_alloc_reach.record(next_non_rc);
                if next_non_rc {
                    self.has_non_rc_fallback_raw_alloc = true;
                }
            }
            if item.js.contains("__rt.box(")
                || item.js.contains("__rt.unref(")
                || item.js.contains("__rt.tail_ref(")
                || item.js.contains("__rt.tail_slice(")
            {
                self.box_acc.mark_all_boxed();
            }
            if self.op_policy.native_string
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
                self.string_internally_accessed = true;
            }
            if self.op_policy.native_vec {
                if item.kind == ItemKind::Fn {
                    self.packed_arr_disqualified.saturate();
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
                        self.all_vecs_internally_accessed = true;
                    }
                } else if item.kind == ItemKind::Static {
                    if let (Some(static_body), Some(interns)) = (
                        item.jir.body().and_then(|b| b.as_static()),
                        item.jir.interns(),
                    ) {
                        if let TrackedSet::Specific(ref mut set) = self.packed_arr_disqualified {
                            collect_embedded_arr_vecs(&interns.types, interns, static_body.ty, set);
                        }
                    } else if item.js.contains("_nv_ea") || item.js.contains(".buf") {
                        self.packed_arr_disqualified.saturate();
                    }
                }
            }
        }
        let fallback_policy = self.op_policy.with_typed_heap(false);
        for r in &item.refs {
            let Some(ref_item) = self.table.get(r) else {
                continue;
            };
            self.addr_taken_items.insert(r.clone());
            if self.skips_hook_item(Some(ref_item), fallback_policy) {
                continue;
            }
            if self.op_policy.native_string && is_string_drop_glue(Some(ref_item)) {
                continue;
            }
            if self.skips_vec_drop(Some(ref_item)) {
                continue;
            }
            self.bfs.enqueue(r, next_non_rc);
        }
    }

    fn into_outcome(self) -> ReachOutcome {
        ReachOutcome {
            byte_views: self.byte_views,
            typed_heap_enabled: self.op_policy.typed_heap,
            fat_str: self.op_policy.fat_str,
            raw_alloc_reach: self.raw_alloc_reach,
            box_acc: self.box_acc,
            string_internally_accessed: self.string_internally_accessed,
            vec_internally_accessed_types: self.vec_internally_accessed_types,
            all_vecs_internally_accessed: self.all_vecs_internally_accessed,
            unowned_vec_consumers: self.unowned_vec_consumers,
            native_vec_from_raw_parts_reachable: self.native_vec_from_raw_parts_reachable,
            native_str_into_bytes_reachable: self.native_str_into_bytes_reachable,
            native_str_from_vec_reachable: self.native_str_from_vec_reachable,
            native_str_capacity_reachable: self.native_str_capacity_reachable,
            rc_retyped_types: self.rc_retyped_types,
            all_rc_retyped: self.all_rc_retyped,
            has_fallback_fn: self.has_fallback_fn,
            has_fallback_byte_retype: self.has_fallback_byte_retype,
            has_non_rc_fallback_raw_alloc: self.has_non_rc_fallback_raw_alloc,
            has_int_to_ptr: self.has_int_to_ptr,
            world2_flags: self.world2_flags,
            reachable_all: self.reachable_all,
            reachable_jir: self.reachable_jir,
            reachable_non_rc_jir: self.reachable_non_rc_jir,
            addr_taken_items: self.addr_taken_items,
            packed_arr_candidates: self.packed_arr_candidates,
            packed_arr_disqualified: self.packed_arr_disqualified,
            addr_free_ref_params: self.addr_free_ref_params,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "reachability walk threads per-type Vec/Rc disqualification sets"
)]
#[expect(
    clippy::too_many_lines,
    reason = "single-pass reachability walk combining alloc/string/vec/ref-escape facts"
)]
fn run_reachability<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    byte_views: ByteViewPlan,
    op_policy: InterceptedOpPolicy,
    pod_flat: Option<&PodFlatPlan>,
    disqualified_vecs: &BTreeSet<TypeId>,
    retyped_rc_types: &BTreeSet<TypeId>,
) -> ReachOutcome {
    let mut state = HeapReachState {
        table,
        funcs,
        native_bodies,
        vtables: build_vtable_ref_map(table),
        byte_views,
        op_policy,
        disqualified_vecs,
        retyped_rc_types,
        bfs: TwoColorBfs::new(reach::root_seeds(table, &opts.roots, false)),
        raw_alloc_reach: RawAllocReach::None,
        box_acc: BoxScanAcc::default(),
        string_internally_accessed: false,
        vec_internally_accessed_types: BTreeSet::new(),
        all_vecs_internally_accessed: false,
        unowned_vec_consumers: BTreeSet::new(),
        native_vec_from_raw_parts_reachable: false,
        native_str_into_bytes_reachable: false,
        native_str_from_vec_reachable: false,
        native_str_capacity_reachable: false,
        rc_retyped_types: BTreeSet::new(),
        all_rc_retyped: false,
        has_fallback_fn: false,
        has_fallback_byte_retype: false,
        has_non_rc_fallback_raw_alloc: false,
        has_int_to_ptr: false,
        world2_flags: World2FuncFlags::default(),
        reachable_all: BTreeSet::new(),
        reachable_jir: BTreeSet::new(),
        reachable_non_rc_jir: BTreeSet::new(),
        addr_taken_items: BTreeSet::new(),
        packed_arr_candidates: BTreeSet::new(),
        packed_arr_disqualified: TrackedSet::default(),
        addr_free_ref_params: AddrFreeRefParams::default(),
        scanned_funcs: BTreeSet::new(),
    };

    while let Some((name, from_non_rc)) = state.bfs.pop() {
        if let Some(body) = state.native_bodies.get(&name) {
            state.visit_native_body(body, from_non_rc);
            continue;
        }
        let Some(item) = state.table.get(&name) else {
            continue;
        };
        if item.kind == ItemKind::Alloc {
            if is_raw_alloc_shim_name(name.as_str()) {
                state.raw_alloc_reach.record(from_non_rc);
            }
            continue;
        }
        let pop_policy = state.op_policy.with_typed_heap(false);
        if state.skips_hook_item(Some(item), pop_policy)
            || (state.op_policy.native_string && is_string_drop_glue(Some(item)))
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

        let func_opt = state
            .funcs
            .get(&name)
            .and_then(|r| r.as_ref().ok())
            .map(std::borrow::Borrow::borrow);
        if let (Some(func), Some(interns)) = (func_opt, item.jir.interns()) {
            state.visit_jir_item(
                &name,
                item,
                func,
                interns,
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

    // Per-function box / conversion-hook / internal-access / packed-array scans are completely
    // independent of BFS reachability; run them in parallel chunks over `reachable_jir` with a
    // per-`TypeTable` unsized-tail pointer index built once per unique `TypeTable`.
    if !state.reachable_jir.is_empty() {
        let jir_items: Vec<(&JsName, &LinkItem, &Func, &Interns)> = state
            .reachable_jir
            .iter()
            .filter_map(|name| {
                let item = table.get(name)?;
                let func: &Func = funcs.get(name)?.as_ref().ok()?.borrow();
                let interns = item.jir.interns()?;
                Some((name, item, func, interns))
            })
            .collect();
        let mut tail_ptr_maps: HashMap<TypeTableKey, HashMap<TypeId, TypeId>> = HashMap::new();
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
                map
            });
        }
        #[derive(Default)]
        struct JirScanChunk {
            box_acc: BoxScanAcc,
            string_internally_accessed: bool,
            vec_internally_accessed_types: BTreeSet<TypeId>,
            all_vecs_internally_accessed: bool,
            unowned_vec_consumers: BTreeSet<TypeId>,
            hooks: ConversionHookFlags,
            has_int_to_ptr: bool,
            has_unsized_dyn_byte_access: bool,
            world2_flags: World2FuncFlags,
            addr_taken_items: BTreeSet<JsName>,
            packed_arr_candidates: BTreeSet<TypeId>,
            packed_arr_disqualified: BTreeSet<TypeId>,
            embedded_arr_vec_cache: EmbeddedArrVecCache,
        }
        let safe_field_ref_params = compute_safe_field_ref_params(&jir_items);
        let reachable_vtables: Vec<((TypeId, Option<DefinitionId>), &LinkItem)> = state
            .vtables
            .iter()
            .filter_map(|(&key, &vname)| {
                if state.bfs.visited_rc.contains(vname) || state.bfs.visited_non_rc.contains(vname)
                {
                    table.get(vname).map(|item| (key, item))
                } else {
                    None
                }
            })
            .collect();
        let std_crate_ids = collect_std_crate_ids(table);
        state.addr_free_ref_params =
            AddrFreeRefParams::from(addr_free::compute_addr_free_ref_params_with_vtables(
                &jir_items,
                &reachable_vtables,
                &std_crate_ids,
            ));
        let skip_native_string = state.op_policy.native_string;
        let skip_native_vec = state.op_policy.native_vec;
        let n_chunks = (crate::par::num_threads() * 4).clamp(1, jir_items.len().max(1));
        let chunk_size = jir_items.len().div_ceil(n_chunks);
        let chunks: Vec<std::ops::Range<usize>> = (0..jir_items.len())
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(jir_items.len()))
            .collect();
        let jir_ref = &jir_items;
        let tail_ref = &tail_ptr_maps;
        let safe_refs = &safe_field_ref_params;
        let partials: Vec<JirScanChunk> = crate::par::map(&chunks, |range| {
            let mut local = JirScanChunk::default();
            for &(_, item, func, interns) in &jir_ref[range.clone()] {
                let is_drop_glue =
                    matches!(item.jir.semantic(), Some(BodySemantic::DropGlue { .. }));
                let tail_key = TypeTableKey::of(&interns.types);
                let tail_map = tail_ref.get(&tail_key);
                scan_func_for_boxes_with_tails(
                    func,
                    &interns.types,
                    interns,
                    is_drop_glue,
                    tail_map,
                    Some(safe_refs),
                    pod_flat,
                    &mut local.box_acc,
                );
                scan_func_for_conversion_hooks_and_addr_taken(
                    func,
                    interns,
                    table,
                    &mut local.hooks,
                    &mut local.addr_taken_items,
                );
                if !local.has_int_to_ptr && scan_func_for_int_to_ptr(func, &interns.types, interns)
                {
                    local.has_int_to_ptr = true;
                }
                if !local.has_unsized_dyn_byte_access
                    && func_has_unsized_dyn_byte_access(func, &interns.types, interns)
                {
                    local.has_unsized_dyn_byte_access = true;
                }
                if !local.world2_flags.is_all() {
                    local.world2_flags.merge(scan_func_for_world2_flags(
                        func,
                        &interns.types,
                        interns,
                    ));
                }
                if skip_native_string
                    && !matches!(
                        item_std_op(Some(item)),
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
                            containers::describe_string_internals_use(func, &interns.types, interns)
                        {
                            eprintln!(
                                "[heap.str_int.jir] name={} path={} reason={reason}",
                                item.name.as_str(),
                                item.debug_path
                            );
                            local.string_internally_accessed = true;
                        }
                    } else if func_uses_string_internals(func, &interns.types, interns) {
                        local.string_internally_accessed = true;
                    }
                }
                if skip_native_vec {
                    let before = local.vec_internally_accessed_types.len();
                    let before_all = local.all_vecs_internally_accessed;
                    collect_vec_internals_uses(
                        func,
                        &interns.types,
                        interns,
                        &mut local.vec_internally_accessed_types,
                        &mut local.all_vecs_internally_accessed,
                    );
                    if debug_verbose()
                        && (local.vec_internally_accessed_types.len() > before
                            || local.all_vecs_internally_accessed != before_all)
                    {
                        if let Some(reason) =
                            containers::describe_vec_internals_use(func, &interns.types, interns)
                        {
                            eprintln!(
                                "[heap.vec_int.jir] name={} path={} reason={reason}",
                                item.name.as_str(),
                                item.debug_path
                            );
                        }
                    }
                    collect_unowned_vec_consumers(
                        item,
                        func,
                        &interns.types,
                        interns,
                        &mut local.unowned_vec_consumers,
                    );
                    scan_func_for_packed_arr_vecs_cached(
                        func,
                        &interns.types,
                        interns,
                        &mut local.packed_arr_candidates,
                        &mut local.packed_arr_disqualified,
                        &mut local.embedded_arr_vec_cache,
                    );
                }
            }
            local
        });
        for partial in partials {
            state.box_acc.merge(partial.box_acc);
            state.string_internally_accessed |= partial.string_internally_accessed;
            state
                .vec_internally_accessed_types
                .extend(partial.vec_internally_accessed_types);
            state.all_vecs_internally_accessed |= partial.all_vecs_internally_accessed;
            state
                .unowned_vec_consumers
                .extend(partial.unowned_vec_consumers);
            state.native_vec_from_raw_parts_reachable |= partial.hooks.native_vec_from_raw_parts;
            state.native_str_into_bytes_reachable |= partial.hooks.native_str_into_bytes;
            state.native_str_from_vec_reachable |= partial.hooks.native_str_from_vec;
            state.native_str_capacity_reachable |= partial.hooks.native_str_capacity;
            state
                .rc_retyped_types
                .extend(partial.hooks.rc_retyped_types);
            state.has_int_to_ptr |= partial.has_int_to_ptr;
            state.has_fallback_byte_retype |= partial.has_unsized_dyn_byte_access;
            state.world2_flags.merge(partial.world2_flags);
            state.addr_taken_items.extend(partial.addr_taken_items);
            state
                .packed_arr_candidates
                .extend(partial.packed_arr_candidates);
            state
                .packed_arr_disqualified
                .extend(partial.packed_arr_disqualified);
        }
    }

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
                    AdtKind::Enum { variants, .. } if variants.len() == 1 => {
                        variants[0].fields.as_slice()
                    }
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

fn jir_callees<'a>(func: &Func, interns: &'a Interns, policy: InterceptedOpPolicy) -> Vec<&'a str> {
    let mut out = Vec::new();
    for b_id in reachable_blocks(func, &interns.types) {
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
                        if policy.skips_hook_in_reachability(std_op)
                            || (policy.native_vec
                                && std_op == StandardOperation::VecResize
                                && vec_resize_is_ta(func, &interns.types, interns, args))
                        {
                            continue;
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
                    if policy.native_string
                        && drop_targets_native_string(func, &interns.types, root, path)
                    {
                        continue;
                    }
                    if policy.native_vec
                        && drop_targets_noop_native_vec(
                            func,
                            &interns.types,
                            interns,
                            root,
                            path,
                            policy.native_string,
                            policy.native_vec,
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
                _ => {}
            }
        }
    }
    out
}

/// Collects MIR fallback symbols belonging solely to natively-lowered intrinsics
/// (`intrinsic_never_uses_fallback`, such as `typed_swap_nonoverlapping`) that are never called
/// or referenced live anywhere else in `func`, so stale `item.refs` cannot pull dead fallback
/// bodies into heap reachability or Tier-A isolation audits.
pub(super) fn dead_inline_intrinsic_fallbacks<'a>(
    func: &Func,
    interns: &'a Interns,
) -> BTreeSet<&'a str> {
    let mut dead: BTreeSet<&'a str> = BTreeSet::new();
    let mut live: BTreeSet<&'a str> = BTreeSet::new();
    let mut has_host = false;
    for block in &func.blocks {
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
                    ..
                } => {
                    if let Some(s) = interns.str(*link_name) {
                        live.insert(s);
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
            if desc.js.fields.len() == elems.len() =>
        {
            for f in &desc.js.fields {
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
            if desc.js.fields.len() != elems.len() {
                return false;
            }
            for f in &desc.js.fields {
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
