//! Whole-program heap & box-tracking analysis for Phase 3 (Tier A typed native heap).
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
//!      (`rcgjs_typed_alloc`, `rcgjs_typed_realloc`, `rcgjs_typed_dealloc`, `rcgjs_box_new`,
//!      `rcgjs_typed_dealloc_raw`) are lowered directly at call sites without entering their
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

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::ControlFlow;
use std::sync::OnceLock;

use rcgjs_object::item::AllocatorProvider;
use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::repr::{
    Carrier, CellId, Func, OpKind, Proj, RBlockId, RTerm, Root, ValueId,
};
use rcgjs_object::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, Callee, CastKind, ConstTree, DefinitionId, DropGlue,
    GlobalReference, StandardOperation,
};
use rcgjs_object::jir::types::{
    AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, NominalForm, PinnedBoundary,
    RepresentationCandidate, TypeDescriptor, TypeId, TypeKind, TypeTable,
};
use rcgjs_object::object::ItemKind;

use crate::analysis::byte_views::{
    build_vtable_ref_map, collect_std_crate_ids, collect_unsize_vtables_with, reachable_blocks,
    ByteViewPlan,
};
use crate::analysis::reach::{self, ReachPolicy};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::native_types::NativeBody;

fn debug_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("RCGJS_HEAP_DEBUG").is_some())
}

/// Shallow, lifetime-independent structural key for elements of non-ADT indirect aggregates
/// (tuples) tracked in `_boxes`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum NonAdtElemKey {
    Adt(DefinitionId),
    Int(bool, u32),
    Float(u32),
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

/// Whole-program heap and `_boxes` tracking plan passed into JIR-to-JS lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeapPlan {
    /// Whether Tier A typed native heap lowering is active (`opts.is_optimized()`).
    pub typed_heap_enabled: bool,
    /// Whether universal native `{ s, cap }` `String` is active (`opts.is_optimized()` + `js-str=bytes`,
    /// proven zero direct `.vec` / `Aggregate` / `Transmute` access to `String` internals).
    pub native_string_enabled: bool,
    /// Whether universal flat `Vec<T, Global>` (`{ buf, len }` / `{ buf, len, cap }`)
    /// is active (proven zero direct `.buf` / `Aggregate` / `Transmute` access to `Vec<T, Global>`
    /// internals and `!non_rc_raw_alloc_reachable`).
    pub native_vec_enabled: bool,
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
    /// ZST field types (`ZstKey`) that both cross a `&Z -> *const Z` / `&raw` boundary and have
    /// their pointer address/provenance observed, requiring `place.rs::step_field` to preserve
    /// their enclosing container's byte-offset address via `__rt.box` + `__rt.scale`.
    pub observed_zst_fields: BTreeSet<ZstKey>,
    /// Conservative fallback (e.g. `dev` / declined items) preserving container addresses for all
    /// ZST field projections.
    pub all_zst_fields_observed: bool,
}

/// Conservative default heap plan (Tier A off, all indirect writes keep `_put` / `_boxes`).
pub static DEFAULT_HEAP_PLAN: HeapPlan = HeapPlan {
    typed_heap_enabled: false,
    native_string_enabled: false,
    native_vec_enabled: false,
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
    packed_arr_vec_types: BTreeSet::new(),
    fat_str: false,
    identity_free_array_params: BTreeMap::new(),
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

fn non_adt_elem_key(table: &TypeTable, ty: TypeId) -> NonAdtElemKey {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Adt { def, .. }) => NonAdtElemKey::Adt(*def),
        Some(TypeKind::Integer { signed, bits }) => NonAdtElemKey::Int(*signed, *bits),
        Some(TypeKind::Float { bits }) => NonAdtElemKey::Float(*bits),
        Some(TypeKind::Bool) => NonAdtElemKey::Bool,
        Some(TypeKind::Char) => NonAdtElemKey::Char,
        Some(TypeKind::Str) => NonAdtElemKey::Str,
        Some(TypeKind::Reference { .. }) => NonAdtElemKey::Ref,
        Some(TypeKind::RawPointer { .. }) => NonAdtElemKey::Raw,
        Some(TypeKind::Array { length, .. }) => NonAdtElemKey::Array(*length),
        Some(TypeKind::Slice(_)) => NonAdtElemKey::Slice,
        Some(TypeKind::Tuple(elems)) => NonAdtElemKey::Tuple(elems.len()),
        Some(TypeKind::Closure { def, .. }) => NonAdtElemKey::Closure(*def),
        Some(TypeKind::Coroutine { def, .. }) => NonAdtElemKey::Coroutine(*def),
        Some(TypeKind::CoroutineClosure { def, .. }) => NonAdtElemKey::CoroutineClosure(*def),
        _ => NonAdtElemKey::Other,
    }
}

fn non_adt_box_key(table: &TypeTable, peeled: TypeId) -> Option<NonAdtBoxKey> {
    match table.get(peeled).map(|d| &d.kind)? {
        TypeKind::Tuple(elems) => Some(NonAdtBoxKey::Tuple(
            elems.iter().map(|e| non_adt_elem_key(table, *e)).collect(),
        )),
        TypeKind::Closure { def, .. } => Some(NonAdtBoxKey::Closure(*def)),
        TypeKind::Coroutine { def, .. } => Some(NonAdtBoxKey::Coroutine(*def)),
        TypeKind::CoroutineClosure { def, .. } => Some(NonAdtBoxKey::CoroutineClosure(*def)),
        _ => Some(NonAdtBoxKey::Other),
    }
}

impl HeapPlan {
    /// Whether taking `&` or `&raw` of a zero-sized field of type `ty` inside a bare indirect
    /// aggregate must box its enclosing container (`__rt.box`) and preserve its byte offset.
    pub fn zst_field_needs_addr(&self, table: &TypeTable, ty: TypeId) -> bool {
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

    /// Whether `vec_ty` (a non-ZST, non-TypedArray `Vec<T, Global>`) is proven safe for dense
    /// `PACKED_ELEMENTS` JS Array storage (`v.buf.length === v.len`, push via `v.buf.push(x)`,
    /// pop via `v.buf.pop()`).
    pub fn is_packed_arr_vec(&self, table: &TypeTable, vec_ty: TypeId) -> bool {
        self.native_vec_enabled && self.packed_arr_vec_types.contains(&table.peeled(vec_ty))
    }

    /// Whether any Tier-A native heap/string/vec lowering mode is enabled.
    fn any_native_enabled(&self) -> bool {
        self.typed_heap_enabled || self.native_string_enabled || self.native_vec_enabled
    }

    /// Whether `item` is a hook or no-op drop glue bypassed under this plan's enabled modes.
    fn skips_hook(&self, item: Option<&LinkItem>) -> bool {
        (self.typed_heap_enabled && is_typed_heap_hook_item(item))
            || (self.native_string_enabled
                && (is_native_string_hook_item(item) || is_string_drop_glue(item)))
            || (self.native_vec_enabled
                && (is_native_vec_hook_item(item)
                    || is_noop_global_vec_drop_glue(
                        item,
                        self.native_string_enabled,
                        self.native_vec_enabled,
                    )))
    }
}

struct FilterReprPolicy<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<Func, Decline>>,
    live: &'a BTreeSet<JsName>,
    heap: &'a HeapPlan,
    skip_fast_str_hooks: bool,
}

impl ReachPolicy<JsName> for FilterReprPolicy<'_> {
    fn expand(&mut self, name: &JsName, enqueue: &mut dyn FnMut(JsName)) {
        let Some(item) = self.table.get(name) else {
            return;
        };
        if self.heap.skips_hook(Some(item))
            || (self.skip_fast_str_hooks && is_fast_str_hook_item(Some(item)))
            || reach::is_host_delegated_body(item, false)
        {
            return;
        }
        let mode = ReachMode {
            typed_heap_enabled: self.heap.typed_heap_enabled,
            skip_native_string: self.heap.native_string_enabled,
            skip_native_vec: self.heap.native_vec_enabled,
            skip_fast_str_hooks: self.skip_fast_str_hooks,
            fat_str: self.heap.fat_str,
        };
        let func_opt = self.funcs.get(name).and_then(|r| r.as_ref().ok());
        if let (Some(func), Some(interns)) = (func_opt, item.jir.interns()) {
            for callee in jir_callees(func, interns, mode) {
                let target_item = self.table.get(callee);
                if mode.skip_native_vec
                    && is_global_vec_drop_glue(Some(item))
                    && is_raw_vec_drop_glue(target_item)
                {
                    continue;
                }
                if !self.heap.skips_hook(target_item) {
                    if let Some(live_name) = self.live.get(callee) {
                        enqueue(live_name.clone());
                    }
                }
            }
            for r in &item.refs {
                if !self.live.contains(r) || self.heap.skips_hook(self.table.get(r)) {
                    continue;
                }
                if mode.skip_native_vec
                    && is_global_vec_drop_glue(Some(item))
                    && is_raw_vec_drop_glue(self.table.get(r))
                {
                    continue;
                }
                if mode.typed_heap_enabled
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
/// fast-`str` fallback hooks are excluded, so dead hook bodies (e.g. `rcgjs_str_push` calling
/// `Vec<u8>::push`) do not pin `RawVec` alive in the representation planner's dependency graph.
pub fn filter_live_for_repr(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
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
            (item.linkage.root
                || item.linkage.exported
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

    let skip_fast_str_hooks = heap.typed_heap_enabled
        && (!heap.fat_str || (opts.is_optimized() && crate::lower::bstr::enabled_for(opts)));
    let mut policy = FilterReprPolicy {
        table,
        funcs,
        live,
        heap,
        skip_fast_str_hooks,
    };
    reach::walk_reachable(seeds, &mut policy)
}

/// Computes the conservative whole-program [`HeapPlan`] over items reachable from program roots.
#[cfg(test)]
pub fn analyze_reachable(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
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
#[allow(dead_code, reason = "convenience wrapper for unit tests")]
pub fn analyze_reachable_with_fat_str(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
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
/// `plain_box_only`, which holds when every remaining `__rt.box(x)` site is proven never to
/// observe `_boxes` WeakMap tracking and can lower directly to `{ $b: [x], $o: 0 }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeapAnalysis {
    pub plan: HeapPlan,
    pub plain_box_only: bool,
}

/// Computes the conservative whole-program [`HeapPlan`] over items reachable from program roots,
/// decoupling universal native `{ s, cap }` `String` and fast `core::str` hooks from `fat_str`
/// whenever `&str` provenance analysis proves owned `String` pointer identity is unobserved
/// (`!string_provenance_observed`).
#[cfg(test)]
pub fn analyze_reachable_with_str_prov(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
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

/// Extended variant of [`analyze_reachable_with_str_prov`] that also reports whether every
/// remaining `__rt.box(x)` call in the reachable program can safely lower to `{ $b: [x], $o: 0 }`.
pub fn analyze_reachable_with_str_prov_ex(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    byte_views: ByteViewPlan,
    fat_str: bool,
    string_provenance_observed: bool,
) -> HeapAnalysis {
    let allocator_provider = table
        .values()
        .fold(AllocatorProvider::Unknown, |acc, item| {
            acc.merge(item.allocator_provider)
        });
    let default_opt = opts.is_optimized() && allocator_provider == AllocatorProvider::Default;
    let bstr_enabled = crate::lower::bstr::enabled_for(opts);
    let mut typed_heap_enabled = default_opt;
    let mut skip_native_string =
        default_opt && (!fat_str || !string_provenance_observed) && bstr_enabled;
    let mut skip_native_vec = typed_heap_enabled;

    loop {
        let skip_fast_str_hooks = typed_heap_enabled && (!fat_str || bstr_enabled);
        let mode = ReachMode {
            typed_heap_enabled,
            skip_native_string,
            skip_native_vec,
            skip_fast_str_hooks,
            fat_str,
        };
        let reach = run_reachability(table, funcs, native_bodies, opts, byte_views, mode);
        let isolation = if typed_heap_enabled {
            verify_tier_a_isolation(table, funcs, opts, byte_views, mode, &reach)
        } else {
            TierAIsolation {
                non_rc_raw_alloc_reachable: reach.raw_non_rc_raw_alloc_reachable,
                byte_buf_retyped_on_tier_a: false,
                debug_reason: None,
            }
        };
        let eff_non_rc_raw_alloc = isolation.non_rc_raw_alloc_reachable;
        // When non-Rc/Arc user code mixes Tier-A buffers with raw `__rust_dealloc`/`__rust_realloc`
        // (e.g. `Box::into_raw` freed via `alloc::alloc::dealloc`, or `Vec::from_raw_parts`) or
        // performs Tier-A-incompatible byte-to-non-scalar retyping on non-isolated buffers, keep
        // `Box` and `RawVec` allocations on the unified `_blocks`-registered heap.
        let next_typed =
            typed_heap_enabled && !eff_non_rc_raw_alloc && !isolation.byte_buf_retyped_on_tier_a;
        let next_vec = next_typed
            && skip_native_vec
            && !reach.vec_internally_accessed
            && !eff_non_rc_raw_alloc;
        // `native_string` (`{ s, cap }`) is decoupled from `typed_heap` / `native_vec`: it only
        // requires fail-closing when `!next_typed && !next_vec` if `String::into_bytes` would
        // synthesize an unregistered `RawVec` (`nstr_into_vec`), or if `String::from_utf8*` could
        // read an exposed numeric raw-alloc pointer (`non_rc_raw_alloc_reachable`).
        let next_string = skip_native_string
            && !reach.string_internally_accessed
            && (next_typed
                || next_vec
                || (!reach.native_str_into_bytes_reachable
                    && !(eff_non_rc_raw_alloc && reach.native_str_from_vec_reachable)));
        if next_typed == typed_heap_enabled
            && next_string == skip_native_string
            && next_vec == skip_native_vec
        {
            if debug_enabled() {
                eprintln!(
                    "[heap] typed={} nvec={} nstr={} raw_alloc={} non_rc_raw={} raw_non_rc_pre_iso={} retype_block={} str_int={} vec_int={} str_into_bytes={} str_from_vec={} vec_from_raw={} bv_raw={} bv_elide_scalar={} fat_str={} str_prov_obs={} reason={:?}",
                    typed_heap_enabled,
                    next_vec,
                    next_string,
                    reach.raw_alloc_reachable,
                    eff_non_rc_raw_alloc,
                    reach.raw_non_rc_raw_alloc_reachable,
                    isolation.byte_buf_retyped_on_tier_a,
                    reach.string_internally_accessed,
                    reach.vec_internally_accessed,
                    reach.native_str_into_bytes_reachable,
                    reach.native_str_from_vec_reachable,
                    reach.native_vec_from_raw_parts_reachable,
                    byte_views.raw_byte_derefs,
                    byte_views.elide_scale_scalar,
                    fat_str,
                    string_provenance_observed,
                    isolation.debug_reason,
                );
            }
            let identity_free_array_params = if opts.is_optimized() && !byte_views.raw_byte_derefs {
                compute_identity_free_array_params(table, funcs, &reach.reachable_jir)
            } else {
                BTreeMap::new()
            };
            let mut analysis = reach.finalize_plan(eff_non_rc_raw_alloc, next_string, next_vec);
            analysis.plan.identity_free_array_params = identity_free_array_params;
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
                reach.raw_non_rc_raw_alloc_reachable,
                eff_non_rc_raw_alloc,
                isolation.byte_buf_retyped_on_tier_a,
                reach.string_internally_accessed,
                reach.vec_internally_accessed,
                isolation.debug_reason,
            );
        }
        typed_heap_enabled = next_typed;
        skip_native_string = next_string;
        skip_native_vec = next_vec;
    }
}

/// Two-colour reachability worklist distinguishing items reached solely inside `alloc::rc` /
/// `alloc::sync` (`from_non_rc = false`) from items reached from general / user code
/// (`from_non_rc = true`).
struct TwoColorBfs {
    visited_rc: BTreeSet<JsName>,
    visited_non_rc: BTreeSet<JsName>,
    queue: VecDeque<(JsName, bool)>,
}

impl TwoColorBfs {
    fn new(seeds: impl IntoIterator<Item = JsName>) -> Self {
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

    fn enqueue(&mut self, callee: &JsName, from_non_rc: bool) {
        if from_non_rc {
            if self.visited_non_rc.insert(callee.clone()) {
                self.queue.push_back((callee.clone(), true));
            }
        } else if !self.visited_non_rc.contains(callee) && self.visited_rc.insert(callee.clone()) {
            self.queue.push_back((callee.clone(), false));
        }
    }

    fn pop(&mut self) -> Option<(JsName, bool)> {
        self.queue.pop_front()
    }
}

struct HeapReachState<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &'a BTreeMap<JsName, NativeBody>,
    vtables: BTreeMap<(TypeId, Option<DefinitionId>), &'a JsName>,
    byte_views: ByteViewPlan,
    typed_heap_enabled: bool,
    skip_native_string: bool,
    skip_native_vec: bool,
    skip_fast_str_hooks: bool,
    fat_str: bool,
    bfs: TwoColorBfs,
    raw_alloc_reachable: bool,
    non_rc_raw_alloc_reachable: bool,
    box_acc: BoxScanAcc,
    string_internally_accessed: bool,
    vec_internally_accessed: bool,
    native_vec_from_raw_parts_reachable: bool,
    native_str_into_bytes_reachable: bool,
    native_str_from_vec_reachable: bool,
    has_fallback_fn: bool,
    has_fallback_byte_retype: bool,
    has_non_rc_fallback_raw_alloc: bool,
    reachable_jir: BTreeSet<JsName>,
    reachable_non_rc_jir: BTreeSet<JsName>,
    addr_taken_items: BTreeSet<JsName>,
    packed_arr_candidates: BTreeSet<TypeId>,
    packed_arr_disqualified: BTreeSet<TypeId>,
    all_packed_arr_disqualified: bool,
    scanned_funcs: BTreeSet<JsName>,
}

struct ReachOutcome {
    byte_views: ByteViewPlan,
    typed_heap_enabled: bool,
    fat_str: bool,
    raw_alloc_reachable: bool,
    raw_non_rc_raw_alloc_reachable: bool,
    box_acc: BoxScanAcc,
    string_internally_accessed: bool,
    vec_internally_accessed: bool,
    native_vec_from_raw_parts_reachable: bool,
    native_str_into_bytes_reachable: bool,
    native_str_from_vec_reachable: bool,
    has_fallback_fn: bool,
    has_fallback_byte_retype: bool,
    has_non_rc_fallback_raw_alloc: bool,
    reachable_jir: BTreeSet<JsName>,
    reachable_non_rc_jir: BTreeSet<JsName>,
    addr_taken_items: BTreeSet<JsName>,
    packed_arr_candidates: BTreeSet<TypeId>,
    packed_arr_disqualified: BTreeSet<TypeId>,
    all_packed_arr_disqualified: bool,
}

impl ReachOutcome {
    fn finalize_plan(
        mut self,
        eff_non_rc_raw_alloc: bool,
        native_string_enabled: bool,
        native_vec_enabled: bool,
    ) -> HeapAnalysis {
        // Lockstep with `lower/js/mod.rs::is_direct_ref_copy_cast`: whenever direct ref-copy
        // elision is inactive, merge `copy_one_boxed` back into `boxed` so `__rt.box(...)` stays
        // tracked for those types.
        if !self.typed_heap_enabled
            || eff_non_rc_raw_alloc
            || self.byte_views.raw_byte_derefs
            || !self.byte_views.elide_scale_scalar
        {
            self.box_acc
                .needs_weakmap_box
                .extend(self.box_acc.copy_one_boxed.boxed_defs.iter().copied());
            self.box_acc.boxed.merge(self.box_acc.copy_one_boxed);
        }
        if self.raw_alloc_reachable {
            self.box_acc.boxed.merge(self.box_acc.tail_adts);
        }
        if self.box_acc.any_dyn_unref {
            self.box_acc.boxed.merge(self.box_acc.dyn_unsized);
        }
        // Close observed ZST pointer types backward along `*const Z1 -> *const Z2` casts.
        loop {
            let mut changed = false;
            for &(from_z, to_z) in &self.box_acc.zst_ptr_edges {
                if self.box_acc.observed_zst_ptrs.contains(&to_z)
                    && self.box_acc.observed_zst_ptrs.insert(from_z)
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if debug_enabled() && std::env::var("RCGJS_HEAP_DEBUG").is_ok_and(|v| v == "2") {
            eprintln!(
                "[heap.zst.dump] erased_keys={:?} obs_keys={:?} edges={:?}",
                self.box_acc
                    .zst_erased_refs
                    .iter()
                    .map(|(k, v)| (*k, v.boxed_defs.len()))
                    .collect::<Vec<_>>(),
                self.box_acc.observed_zst_ptrs,
                self.box_acc.zst_ptr_edges,
            );
        }
        let mut any_observed_zst_erasure = false;
        for (zkey, set) in std::mem::take(&mut self.box_acc.zst_erased_refs) {
            if self.box_acc.observed_zst_ptrs.contains(&zkey) {
                any_observed_zst_erasure = true;
                self.box_acc
                    .needs_weakmap_box
                    .extend(set.boxed_defs.iter().copied());
                self.box_acc.boxed.merge(set);
            }
        }
        let all_zst_fields_observed = self.has_fallback_fn
            || (self.box_acc.any_dyn_unref && self.box_acc.dyn_unsized_all_zsts);
        let mut observed_zst_fields: BTreeSet<ZstKey> = self
            .box_acc
            .observed_zst_ptrs
            .intersection(&self.box_acc.ref_to_raw_zst_ptrs)
            .copied()
            .collect();
        if self.box_acc.any_dyn_unref {
            observed_zst_fields.extend(self.box_acc.dyn_unsized_zsts.iter().copied());
        }
        for (zkey, set) in std::mem::take(&mut self.box_acc.zst_field_containers) {
            if all_zst_fields_observed || observed_zst_fields.contains(&zkey) {
                self.box_acc
                    .needs_weakmap_box
                    .extend(set.boxed_defs.iter().copied());
                self.box_acc.boxed.merge(set);
            }
        }
        // Close observed direct-field-slot pointer keys backward along ZST erasures and
        // pointer-to-pointer casts, then mark indirect containers whose borrowed direct fields
        // (`{ $b: container, $o: "field" }`) may have their address/ordering resolved via `_boxes`.
        for &(fkey, zkey) in &self.box_acc.slot_to_zst_edges {
            if self.box_acc.observed_zst_ptrs.contains(&zkey) {
                self.box_acc.observed_slot_ptrs.insert(fkey);
            }
        }
        loop {
            let mut changed = false;
            for &(from_k, to_k) in &self.box_acc.slot_ptr_edges {
                if self.box_acc.observed_slot_ptrs.contains(&to_k)
                    && self.box_acc.observed_slot_ptrs.insert(from_k)
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if debug_enabled() && std::env::var("RCGJS_HEAP_DEBUG").is_ok_and(|v| v == "2") {
            eprintln!(
                "[heap.slot.dump] obs={:?} ref2raw={:?} raw_field_proj={} field_slot_keys={:?}",
                self.box_acc.observed_slot_ptrs,
                self.box_acc.ref_to_raw_slot_ptrs,
                self.box_acc.raw_field_projected.boxed_defs.len(),
                self.box_acc
                    .field_slot_containers
                    .iter()
                    .map(|(k, v)| (*k, v.boxed_defs.len()))
                    .collect::<Vec<_>>(),
            );
        }
        for (fkey, set) in std::mem::take(&mut self.box_acc.field_slot_containers) {
            if self.box_acc.observed_slot_ptrs.contains(&fkey)
                && self.box_acc.ref_to_raw_slot_ptrs.contains(&fkey)
            {
                self.box_acc
                    .needs_weakmap_box
                    .extend(set.boxed_defs.iter().copied());
                self.box_acc.boxed.merge(set);
            }
        }
        self.box_acc
            .needs_weakmap_box
            .extend(self.box_acc.raw_field_projected.boxed_defs.iter().copied());

        let can_prune_identity_free_boxes = self.typed_heap_enabled
            && !eff_non_rc_raw_alloc
            && !self.raw_alloc_reachable
            && !self.byte_views.raw_byte_derefs
            && self.byte_views.elide_scale_scalar
            && !self.has_fallback_fn
            && !self.box_acc.any_dyn_unref
            && !any_observed_zst_erasure
            && !self.box_acc.boxed.all_adts_boxed
            && !self.box_acc.boxed.all_non_adt_boxed
            && self.box_acc.boxed.boxed_non_adt_keys.is_empty();
        let mut plain_box_only = false;
        if can_prune_identity_free_boxes {
            self.box_acc
                .boxed
                .boxed_defs
                .retain(|def| self.box_acc.needs_weakmap_box.contains(def));
            if self.box_acc.boxed.boxed_defs.is_empty() {
                plain_box_only = true;
            }
        }
        let any_boxed = self.box_acc.boxed.any_boxed();
        if debug_enabled() {
            eprintln!(
                "[heap.box] any_boxed={} plain_box_only={} all_adts={} all_non_adt={} boxed_defs={} dyn_unref={} zst_obs={} weakmap_defs={}",
                any_boxed,
                plain_box_only,
                self.box_acc.boxed.all_adts_boxed,
                self.box_acc.boxed.all_non_adt_boxed,
                self.box_acc.boxed.boxed_defs.len(),
                self.box_acc.any_dyn_unref,
                any_observed_zst_erasure,
                self.box_acc.needs_weakmap_box.len(),
            );
        }
        let packed_arr_vec_types = if native_vec_enabled && !self.all_packed_arr_disqualified {
            self.packed_arr_candidates
                .into_iter()
                .filter(|ty| !self.packed_arr_disqualified.contains(ty))
                .collect()
        } else {
            BTreeSet::new()
        };
        HeapAnalysis {
            plan: HeapPlan {
                typed_heap_enabled: self.typed_heap_enabled,
                native_string_enabled,
                native_vec_enabled,
                raw_alloc_reachable: self.raw_alloc_reachable,
                non_rc_raw_alloc_reachable: eff_non_rc_raw_alloc,
                any_boxed,
                boxed_defs: self.box_acc.boxed.boxed_defs,
                boxed_non_adt_keys: self.box_acc.boxed.boxed_non_adt_keys,
                all_non_adt_boxed: self.box_acc.boxed.all_non_adt_boxed,
                all_adts_boxed: self.box_acc.boxed.all_adts_boxed,
                raw_field_projected_defs: self.box_acc.raw_field_projected.boxed_defs,
                raw_field_projected_non_adt_keys: self
                    .box_acc
                    .raw_field_projected
                    .boxed_non_adt_keys,
                smi_u32_fields: BTreeSet::new(),
                packed_arr_vec_types,
                fat_str: self.fat_str,
                identity_free_array_params: BTreeMap::new(),
                observed_zst_fields,
                all_zst_fields_observed,
            },
            plain_box_only,
        }
    }
}

fn is_pure_value_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    if table.is_zst(peeled) {
        return true;
    }
    match value::kind(table, peeled) {
        Some(
            TypeKind::Integer { .. } | TypeKind::Float { .. } | TypeKind::Bool | TypeKind::Char,
        ) => true,
        Some(TypeKind::Array { element, .. }) => is_pure_value_ty(table, *element),
        _ => false,
    }
}

fn ptr_elem_family(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let pointee = value::pointee_of(table, peeled)?;
    let p = table.peeled(pointee);
    match value::kind(table, p) {
        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
            let e = table.peeled(*element);
            is_pure_value_ty(table, e).then_some(e)
        }
        _ => is_pure_value_ty(table, p).then_some(p),
    }
}

fn same_scalar_ptr_family(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    matches!(
        (ptr_elem_family(table, from), ptr_elem_family(table, to)),
        (Some(a), Some(b)) if a == b
    )
}

#[derive(Clone, Copy)]
enum IdFreeUse<'a> {
    Op(&'a rcgjs_object::jir::repr::Op),
    EdgeArg(ValueId),
    Return,
    Escape,
}

struct IdFreeFnUses<'a> {
    func: &'a Func,
    interns: &'a Interns,
    val_uses: Vec<Vec<IdFreeUse<'a>>>,
    cell_uses: Vec<Vec<&'a rcgjs_object::jir::repr::Op>>,
}

fn check_identity_free_param(
    f: &IdFreeFnUses<'_>,
    seed: ValueId,
    id_free_map: &BTreeMap<JsName, u64>,
    ret_ok_map: &BTreeMap<JsName, u64>,
    allow_return: bool,
) -> bool {
    if f.val_uses[seed.0 as usize].is_empty() {
        return true;
    }
    let ty_table = &f.interns.types;
    let mut seen_vals: HashSet<ValueId> = HashSet::new();
    let mut seen_cells: HashSet<CellId> = HashSet::new();
    let mut queue = vec![seed];
    while let Some(v) = queue.pop() {
        if !seen_vals.insert(v) {
            continue;
        }
        for &use_site in &f.val_uses[v.0 as usize] {
            match use_site {
                IdFreeUse::EdgeArg(param) => queue.push(param),
                IdFreeUse::Return => {
                    if !allow_return {
                        return false;
                    }
                }
                IdFreeUse::Escape => return false,
                IdFreeUse::Op(op) => match &op.kind {
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Materialize(_)
                    | OpKind::Convert { .. } => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Deref(p) if *p == v => {
                        if let Some(r) = op.result {
                            if !is_pure_value_ty(ty_table, f.func.values[r].ty) {
                                queue.push(r);
                            }
                        }
                    }
                    OpKind::StoreThrough { ptr, v: val } if *ptr == v && *val != v => {}
                    OpKind::SetField { base, v: val, .. } if *base == v && *val != v => {}
                    OpKind::CellStore { cell, v: val } if *val == v => {
                        if seen_cells.insert(*cell) {
                            for &cop in &f.cell_uses[cell.0 as usize] {
                                let Some(r) = cop.result else { return false };
                                queue.push(r);
                            }
                        }
                    }
                    OpKind::Field { base, .. } if *base == v => {
                        if let Some(r) = op.result {
                            if !is_pure_value_ty(ty_table, f.func.values[r].ty) {
                                queue.push(r);
                            }
                        }
                    }
                    OpKind::Aggregate { .. } => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::SliceView { ptr, .. } if *ptr == v => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::BorrowView {
                        root: Root::Value(root_v),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(root_v),
                        path,
                        ..
                    } if *root_v == v
                        && path.iter().all(|pr| {
                            matches!(
                                pr,
                                Proj::Deref
                                    | Proj::Index(_)
                                    | Proj::ConstantIndex { .. }
                                    | Proj::Subslice { .. }
                                    | Proj::Field { .. }
                                    | Proj::Downcast { .. }
                            )
                        }) =>
                    {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        r,
                        ..
                    } if *l == v && *r != v => {
                        let Some(res) = op.result else { return false };
                        queue.push(res);
                    }
                    OpKind::Unary {
                        op: rcgjs_object::jir::semantic::UnaryOp::PtrMetadata,
                        v: u,
                        ..
                    } if *u == v => {}
                    OpKind::Intrinsic { name, .. }
                        if f.interns.str(*name) == Some("ptr_metadata") => {}
                    OpKind::Cast {
                        kind:
                            CastKind::PointerCoercion
                            | CastKind::PtrToPtr
                            | CastKind::Transmute
                            | CastKind::Subtype,
                        from,
                        to,
                        ..
                    } if same_scalar_ptr_family(ty_table, *from, *to) => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        ..
                    } => {
                        let Some(r) = op.result else { return false };
                        queue.push(r);
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                    | OpKind::Discriminant(_) => {}
                    OpKind::Call {
                        callee: Callee::Direct { link_name, .. },
                        host: None,
                        args,
                        ..
                    } => {
                        let Some(callee_str) = f.interns.str(*link_name) else {
                            return false;
                        };
                        let id_mask = id_free_map.get(callee_str).copied().unwrap_or(0);
                        let ret_mask = ret_ok_map.get(callee_str).copied().unwrap_or(0);
                        let mut flows_to_ret = false;
                        for (arg_idx, arg) in args.iter().enumerate() {
                            if *arg != v {
                                continue;
                            }
                            if arg_idx >= 64 {
                                return false;
                            }
                            let bit = 1u64 << arg_idx;
                            if (id_mask & bit) != 0 {
                                // Callee neither observes identity nor returns the param.
                            } else if (ret_mask & bit) != 0 {
                                flows_to_ret = true;
                            } else {
                                return false;
                            }
                        }
                        if flows_to_ret {
                            if let Some(r) = op.result {
                                queue.push(r);
                            }
                        }
                    }
                    _ => return false,
                },
            }
        }
    }
    true
}

fn compute_identity_free_array_params(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    reachable_jir: &BTreeSet<JsName>,
) -> BTreeMap<JsName, u64> {
    let candidates: Vec<&JsName> = reachable_jir
        .iter()
        .filter(|name| {
            table
                .get(*name)
                .is_some_and(|item| item.kind == ItemKind::Fn && item.jir.interns().is_some())
                && funcs
                    .get(*name)
                    .and_then(|r| r.as_ref().ok())
                    .is_some_and(|f| !f.params.is_empty())
        })
        .collect();
    if candidates.is_empty() {
        return BTreeMap::new();
    }

    let built: Vec<(JsName, u64, IdFreeFnUses<'_>)> = crate::par::map(&candidates, |&name| {
        let item = &table[name];
        let func = funcs[name].as_ref().expect("filtered Ok func");
        let interns = item.jir.interns().expect("filtered interns");
        let n_params = func.params.len().min(64);
        let mut val_uses: Vec<Vec<IdFreeUse<'_>>> = vec![Vec::new(); func.values.len()];
        let mut cell_uses: Vec<Vec<&rcgjs_object::jir::repr::Op>> =
            vec![Vec::new(); func.cells.len()];
        let push_edge =
            |val_uses: &mut [Vec<IdFreeUse<'_>>], target_id: RBlockId, args: &[ValueId]| {
                let target = &func.blocks[target_id];
                for (arg, param) in args.iter().zip(target.params.iter()) {
                    val_uses[arg.0 as usize].push(IdFreeUse::EdgeArg(*param));
                }
            };
        for block in &func.blocks {
            for op in block.all_ops() {
                op.kind.for_each_use(|v| {
                    val_uses[v.0 as usize].push(IdFreeUse::Op(op));
                });
                match &op.kind {
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => {
                        cell_uses[c.0 as usize].push(op);
                    }
                    _ => {}
                }
            }
            match &block.term {
                RTerm::Goto(target, args) => push_edge(&mut val_uses, *target, args),
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    val_uses[scrut.0 as usize].push(IdFreeUse::Escape);
                    for (_, target, args) in cases {
                        push_edge(&mut val_uses, *target, args);
                    }
                    push_edge(&mut val_uses, default.0, &default.1);
                }
                RTerm::Invoke { normal, unwind, .. } => {
                    // `op` is already visited via `block.all_ops()` above.
                    push_edge(&mut val_uses, normal.0, &normal.1);
                    push_edge(&mut val_uses, unwind.0, &unwind.1);
                }
                RTerm::Return(Some(v)) => {
                    val_uses[v.0 as usize].push(IdFreeUse::Return);
                }
                RTerm::Throw(Some(v)) => {
                    val_uses[v.0 as usize].push(IdFreeUse::Escape);
                }
                RTerm::Return(None) | RTerm::Throw(None) | RTerm::Unreachable => {}
            }
        }
        let init_mask = if n_params == 64 {
            u64::MAX
        } else {
            (1u64 << n_params) - 1
        };
        (
            name.clone(),
            init_mask,
            IdFreeFnUses {
                func,
                interns,
                val_uses,
                cell_uses,
            },
        )
    });

    let mut id_free: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut ret_ok: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut fns: Vec<(JsName, IdFreeFnUses<'_>)> = Vec::with_capacity(built.len());
    for (name, init_mask, uses) in built {
        id_free.insert(name.clone(), init_mask);
        ret_ok.insert(name.clone(), init_mask);
        fns.push((name, uses));
    }

    loop {
        let updates: Vec<(usize, u64, u64)> = {
            let id_ref = &id_free;
            let ret_ref = &ret_ok;
            let n_chunks = (crate::par::num_threads() * 4).clamp(1, fns.len().max(1));
            let chunk_size = fns.len().div_ceil(n_chunks);
            let chunks: Vec<std::ops::Range<usize>> = (0..fns.len())
                .step_by(chunk_size)
                .map(|start| start..(start + chunk_size).min(fns.len()))
                .collect();
            let fns_ref = &fns;
            crate::par::map(&chunks, |range| {
                let mut local = Vec::new();
                for idx in range.clone() {
                    let (name, f) = &fns_ref[idx];
                    let cur_id = id_ref.get(name).copied().unwrap_or(0);
                    let cur_ret = ret_ref.get(name).copied().unwrap_or(0);
                    if cur_id == 0 && cur_ret == 0 {
                        continue;
                    }
                    let mut next_id = cur_id;
                    let mut next_ret = cur_ret;
                    let n_params = f.func.params.len().min(64);
                    for i in 0..n_params {
                        let bit = 1u64 << i;
                        if (cur_ret & bit) != 0
                            && !check_identity_free_param(
                                f,
                                f.func.params[i],
                                id_ref,
                                ret_ref,
                                true,
                            )
                        {
                            next_ret &= !bit;
                            next_id &= !bit;
                        } else if (cur_id & bit) != 0
                            && !check_identity_free_param(
                                f,
                                f.func.params[i],
                                id_ref,
                                ret_ref,
                                false,
                            )
                        {
                            next_id &= !bit;
                        }
                    }
                    if next_id != cur_id || next_ret != cur_ret {
                        local.push((idx, next_id, next_ret));
                    }
                }
                local
            })
            .into_iter()
            .flatten()
            .collect()
        };
        if updates.is_empty() {
            break;
        }
        for (idx, next_id, next_ret) in updates {
            let name = &fns[idx].0;
            id_free.insert(name.clone(), next_id);
            ret_ok.insert(name.clone(), next_ret);
        }
    }

    id_free.retain(|_, mask| *mask != 0);
    id_free
}

#[derive(Clone, Copy)]
struct ItemReachRole {
    next_non_rc: bool,
    in_rc_or_sync: bool,
    in_alloc_global_impl: bool,
}

impl<'a> HeapReachState<'a> {
    fn visit_native_body(&mut self, body: &NativeBody, from_non_rc: bool) {
        for ident in reach::native_body_idents(body) {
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
        // Traverse callees from JIR so we skip dead fallback bodies of intercepted
        // `StandardOperation::is_typed_heap()` / `is_native_string()` / `is_native_vec()` calls when enabled.
        let mode = ReachMode {
            typed_heap_enabled: self.typed_heap_enabled,
            skip_native_string: self.skip_native_string,
            skip_native_vec: self.skip_native_vec,
            skip_fast_str_hooks: self.skip_fast_str_hooks,
            fat_str: self.fat_str,
        };
        for callee in jir_callees(func, interns, mode) {
            let target_entry = self.table.get_key_value(callee);
            let target_item = target_entry.map(|(_, v)| v);
            if self.skip_native_string && is_string_drop_glue(target_item) {
                continue;
            }
            if self.skip_native_vec
                && is_noop_global_vec_drop_glue(
                    target_item,
                    self.skip_native_string,
                    self.skip_native_vec,
                )
            {
                continue;
            }
            if is_raw_alloc_shim_name(callee) {
                self.raw_alloc_reachable = true;
                if next_non_rc {
                    self.non_rc_raw_alloc_reachable = true;
                }
            }
            if let Some((key, _)) = target_entry {
                self.bfs.enqueue(key, next_non_rc);
            }
        }
        // Follow any vtables introduced by post-inline `CastKind::PointerCoercion` unsizing
        // coercions whose pre-inline `item.refs` on the caller did not yet include them.
        let mut inlined_vtables: BTreeSet<&str> = BTreeSet::new();
        for b_id in reachable_blocks(func, &interns.types) {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                if let OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    from,
                    to,
                    ..
                } = &op.kind
                {
                    collect_unsize_vtables_with(
                        &interns.types,
                        *from,
                        *to,
                        &mut |concrete, principal| {
                            self.vtables.get(&(concrete, principal)).map(|n| n.as_str())
                        },
                        &mut inlined_vtables,
                        0,
                    );
                }
            }
        }
        for vname in inlined_vtables {
            if let Some((key, _)) = self.table.get_key_value(vname) {
                self.bfs.enqueue(key, next_non_rc);
            }
        }
        // Also follow non-call references (vtables, statics, fn pointers, drop glue) recorded
        // on the item, excluding intercepted fallback hook symbols.
        for r in &item.refs {
            let Some(ref_item) = self.table.get(r) else {
                continue;
            };
            if self.typed_heap_enabled && is_typed_heap_hook_item(Some(ref_item)) {
                continue;
            }
            if self.skip_native_string
                && (is_native_string_hook_item(Some(ref_item))
                    || is_string_drop_glue(Some(ref_item)))
            {
                continue;
            }
            if self.skip_native_vec
                && (is_native_vec_hook_item(Some(ref_item))
                    || is_noop_global_vec_drop_glue(
                        Some(ref_item),
                        self.skip_native_string,
                        self.skip_native_vec,
                    )
                    || (is_global_vec_drop_glue(Some(item))
                        && is_raw_vec_drop_glue(Some(ref_item))))
            {
                continue;
            }
            if self.typed_heap_enabled
                && is_global_alloc_impl_item(ref_item)
                && !in_rc_or_sync
                && !in_alloc_global_impl
            {
                // Only follow `Global::alloc_impl_*` / `grow_impl_*` / `shrink_impl_*` if
                // actually referenced in the JIR body (already covered by `jir_callees`).
                continue;
            }
            if self.typed_heap_enabled && is_raw_alloc_shim_name(r.as_str()) {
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
                    || item.js.contains("__rt.retype(")
                {
                    self.has_fallback_byte_retype = true;
                }
                if item.js.contains("__rt.nstr_into_vec(")
                    || item.js.contains("rcgjs_str_into_bytes")
                    || item
                        .refs
                        .iter()
                        .any(|r| r.as_str().contains("rcgjs_str_into_bytes"))
                {
                    self.native_str_into_bytes_reachable = true;
                }
                if item.js.contains("rcgjs_str_from_vec_unchecked")
                    || item
                        .refs
                        .iter()
                        .any(|r| r.as_str().contains("rcgjs_str_from_vec_unchecked"))
                {
                    self.native_str_from_vec_reachable = true;
                }
                if item.js.contains("__rt.nv_from_raw_parts(")
                    || item.js.contains("rcgjs_vec_from_raw_parts")
                    || item
                        .refs
                        .iter()
                        .any(|r| r.as_str().contains("rcgjs_vec_from_raw_parts"))
                {
                    self.native_vec_from_raw_parts_reachable = true;
                }
            }
            if item.js.contains("__rt.alloc(")
                || item.js.contains("__rt.alloc_zeroed(")
                || item.js.contains("__rt.realloc(")
                || item.js.contains("__rt.dealloc(")
            {
                self.raw_alloc_reachable = true;
                if next_non_rc {
                    self.non_rc_raw_alloc_reachable = true;
                    self.has_non_rc_fallback_raw_alloc = true;
                }
            }
            if item.js.contains("__rt.box(")
                || item.js.contains("__rt.unref(")
                || item.js.contains("__rt.tail_ref(")
                || item.js.contains("__rt.tail_slice(")
            {
                self.box_acc.boxed.all_adts_boxed = true;
                self.box_acc.boxed.all_non_adt_boxed = true;
            }
            if self.skip_native_string
                && item.kind == ItemKind::Fn
                && (item.debug_path.contains("alloc::string")
                    || item.name.as_str().contains("alloc$string$")
                    || item.js.contains(".vec"))
            {
                self.string_internally_accessed = true;
            }
            if self.skip_native_vec {
                if item.kind == ItemKind::Fn {
                    self.all_packed_arr_disqualified = true;
                    if item.debug_path.contains("alloc::vec")
                        || item.name.as_str().contains("alloc$vec$")
                        || item.js.contains(".buf")
                    {
                        self.vec_internally_accessed = true;
                    }
                } else if item.kind == ItemKind::Static {
                    if let (Some(body), Some(interns)) =
                        (item.jir.body.as_ref(), item.jir.interns())
                    {
                        collect_embedded_arr_vecs(
                            &interns.types,
                            interns,
                            body.signature.result,
                            &mut self.packed_arr_disqualified,
                        );
                    } else if item.js.contains("_nv_ea") || item.js.contains(".buf") {
                        self.all_packed_arr_disqualified = true;
                    }
                }
            }
        }
        for r in &item.refs {
            let Some(ref_item) = self.table.get(r) else {
                continue;
            };
            self.addr_taken_items.insert(r.clone());
            if self.skip_native_string
                && (is_native_string_hook_item(Some(ref_item))
                    || is_string_drop_glue(Some(ref_item)))
            {
                continue;
            }
            if self.skip_native_vec
                && (is_native_vec_hook_item(Some(ref_item))
                    || is_noop_global_vec_drop_glue(
                        Some(ref_item),
                        self.skip_native_string,
                        self.skip_native_vec,
                    ))
            {
                continue;
            }
            self.bfs.enqueue(r, next_non_rc);
        }
    }

    fn into_outcome(self) -> ReachOutcome {
        ReachOutcome {
            byte_views: self.byte_views,
            typed_heap_enabled: self.typed_heap_enabled,
            fat_str: self.fat_str,
            raw_alloc_reachable: self.raw_alloc_reachable,
            raw_non_rc_raw_alloc_reachable: self.non_rc_raw_alloc_reachable,
            box_acc: self.box_acc,
            string_internally_accessed: self.string_internally_accessed,
            vec_internally_accessed: self.vec_internally_accessed,
            native_vec_from_raw_parts_reachable: self.native_vec_from_raw_parts_reachable,
            native_str_into_bytes_reachable: self.native_str_into_bytes_reachable,
            native_str_from_vec_reachable: self.native_str_from_vec_reachable,
            has_fallback_fn: self.has_fallback_fn,
            has_fallback_byte_retype: self.has_fallback_byte_retype,
            has_non_rc_fallback_raw_alloc: self.has_non_rc_fallback_raw_alloc,
            reachable_jir: self.reachable_jir,
            reachable_non_rc_jir: self.reachable_non_rc_jir,
            addr_taken_items: self.addr_taken_items,
            packed_arr_candidates: self.packed_arr_candidates,
            packed_arr_disqualified: self.packed_arr_disqualified,
            all_packed_arr_disqualified: self.all_packed_arr_disqualified,
        }
    }
}

#[derive(Clone, Copy)]
struct ReachMode {
    typed_heap_enabled: bool,
    skip_native_string: bool,
    skip_native_vec: bool,
    skip_fast_str_hooks: bool,
    fat_str: bool,
}

fn run_reachability(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    byte_views: ByteViewPlan,
    mode: ReachMode,
) -> ReachOutcome {
    let mut state = HeapReachState {
        table,
        funcs,
        native_bodies,
        vtables: build_vtable_ref_map(table),
        byte_views,
        typed_heap_enabled: mode.typed_heap_enabled,
        skip_native_string: mode.skip_native_string,
        skip_native_vec: mode.skip_native_vec,
        skip_fast_str_hooks: mode.skip_fast_str_hooks,
        fat_str: mode.fat_str,
        bfs: TwoColorBfs::new(reach::root_seeds(table, &opts.roots, false)),
        raw_alloc_reachable: false,
        non_rc_raw_alloc_reachable: false,
        box_acc: BoxScanAcc::default(),
        string_internally_accessed: false,
        vec_internally_accessed: false,
        native_vec_from_raw_parts_reachable: false,
        native_str_into_bytes_reachable: false,
        native_str_from_vec_reachable: false,
        has_fallback_fn: false,
        has_fallback_byte_retype: false,
        has_non_rc_fallback_raw_alloc: false,
        reachable_jir: BTreeSet::new(),
        reachable_non_rc_jir: BTreeSet::new(),
        addr_taken_items: BTreeSet::new(),
        packed_arr_candidates: BTreeSet::new(),
        packed_arr_disqualified: BTreeSet::new(),
        all_packed_arr_disqualified: false,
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
        if state.skip_native_string
            && (is_native_string_hook_item(Some(item)) || is_string_drop_glue(Some(item)))
        {
            continue;
        }
        if state.skip_fast_str_hooks && is_fast_str_hook_item(Some(item)) {
            continue;
        }
        if state.skip_native_vec
            && (is_native_vec_hook_item(Some(item))
                || is_noop_global_vec_drop_glue(
                    Some(item),
                    state.skip_native_string,
                    state.skip_native_vec,
                ))
        {
            continue;
        }
        if item.kind == ItemKind::Alloc {
            if is_raw_alloc_shim_name(name.as_str()) {
                state.raw_alloc_reachable = true;
                if from_non_rc {
                    state.non_rc_raw_alloc_reachable = true;
                }
            }
            continue;
        }
        if reach::is_host_delegated_body(item, false) {
            continue;
        }

        let in_rc_or_sync = is_rc_or_sync_item(item);
        let in_alloc_global_impl = is_global_alloc_impl_item(item);
        let is_drop_glue = matches!(
            item.jir.body.as_ref().map(|b| b.semantic),
            Some(BodySemantic::DropGlue(_))
        );
        let next_non_rc = if in_rc_or_sync {
            false
        } else if in_alloc_global_impl || is_drop_glue {
            from_non_rc
        } else {
            true
        };

        let func_opt = state.funcs.get(&name).and_then(|r| r.as_ref().ok());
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
                let func = funcs.get(name)?.as_ref().ok()?;
                let interns = item.jir.interns()?;
                Some((name, item, func, interns))
            })
            .collect();
        let mut tail_ptr_maps: HashMap<usize, HashMap<TypeId, TypeId>> = HashMap::new();
        for &(_, _, _, interns) in &jir_items {
            let key = std::ptr::from_ref(&interns.types) as usize;
            tail_ptr_maps.entry(key).or_insert_with(|| {
                let ty_table = &interns.types;
                let mut map = HashMap::new();
                for desc in ty_table.descriptors() {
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
            vec_internally_accessed: bool,
            native_vec_from_raw_parts_reachable: bool,
            native_str_into_bytes_reachable: bool,
            native_str_from_vec_reachable: bool,
            addr_taken_items: BTreeSet<JsName>,
            packed_arr_candidates: BTreeSet<TypeId>,
            packed_arr_disqualified: BTreeSet<TypeId>,
        }
        let skip_native_string = state.skip_native_string;
        let skip_native_vec = state.skip_native_vec;
        let n_chunks = (crate::par::num_threads() * 4).clamp(1, jir_items.len().max(1));
        let chunk_size = jir_items.len().div_ceil(n_chunks);
        let chunks: Vec<std::ops::Range<usize>> = (0..jir_items.len())
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(jir_items.len()))
            .collect();
        let jir_ref = &jir_items;
        let tail_ref = &tail_ptr_maps;
        let partials: Vec<JirScanChunk> = crate::par::map(&chunks, |range| {
            let mut local = JirScanChunk::default();
            for &(_, item, func, interns) in &jir_ref[range.clone()] {
                let is_drop_glue = matches!(
                    item.jir.body.as_ref().map(|b| &b.semantic),
                    Some(BodySemantic::DropGlue(_))
                );
                let tail_key = std::ptr::from_ref(&interns.types) as usize;
                let tail_map = tail_ref.get(&tail_key);
                scan_func_for_boxes_with_tails(
                    func,
                    &interns.types,
                    interns,
                    is_drop_glue,
                    tail_map,
                    &mut local.box_acc,
                );
                scan_func_for_conversion_hooks_and_addr_taken(
                    func,
                    interns,
                    table,
                    &mut local.native_vec_from_raw_parts_reachable,
                    &mut local.native_str_into_bytes_reachable,
                    &mut local.native_str_from_vec_reachable,
                    &mut local.addr_taken_items,
                );
                if skip_native_string && func_uses_string_internals(func, &interns.types, interns) {
                    local.string_internally_accessed = true;
                }
                if skip_native_vec {
                    if !is_global_vec_drop_glue(Some(item))
                        && func_uses_vec_internals(func, &interns.types, interns)
                    {
                        local.vec_internally_accessed = true;
                    }
                    scan_func_for_packed_arr_vecs(
                        func,
                        &interns.types,
                        interns,
                        &mut local.packed_arr_candidates,
                        &mut local.packed_arr_disqualified,
                    );
                }
            }
            local
        });
        for partial in partials {
            state.box_acc.merge(partial.box_acc);
            state.string_internally_accessed |= partial.string_internally_accessed;
            state.vec_internally_accessed |= partial.vec_internally_accessed;
            state.native_vec_from_raw_parts_reachable |=
                partial.native_vec_from_raw_parts_reachable;
            state.native_str_into_bytes_reachable |= partial.native_str_into_bytes_reachable;
            state.native_str_from_vec_reachable |= partial.native_str_from_vec_reachable;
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

type AdtField = (DefinitionId, u32);

const MAX_TRACKED_FIELDS: usize = 8;

/// Abstract pointer provenance for verifying Tier-A isolation of raw allocations and
/// byte-to-non-scalar retype casts (`unscale` / `unscale_uninit` / `unscale_1_ind` / `retype`).
#[derive(Clone, Debug, PartialEq, Eq)]
enum PtrProv {
    Bot,
    Known {
        raw_alloc: bool,
        const_or_dangling: bool,
        scaled: bool,
        fields: BTreeSet<AdtField>,
        params: u64,
    },
    Top,
}

impl PtrProv {
    fn raw_alloc() -> Self {
        Self::Known {
            raw_alloc: true,
            const_or_dangling: false,
            scaled: false,
            fields: BTreeSet::new(),
            params: 0,
        }
    }

    fn const_or_dangling() -> Self {
        Self::Known {
            raw_alloc: false,
            const_or_dangling: true,
            scaled: false,
            fields: BTreeSet::new(),
            params: 0,
        }
    }

    fn scaled() -> Self {
        Self::Known {
            raw_alloc: false,
            const_or_dangling: false,
            scaled: true,
            fields: BTreeSet::new(),
            params: 0,
        }
    }

    fn field(af: AdtField) -> Self {
        let mut fields = BTreeSet::new();
        fields.insert(af);
        Self::Known {
            raw_alloc: false,
            const_or_dangling: false,
            scaled: false,
            fields,
            params: 0,
        }
    }

    fn param(idx: usize) -> Self {
        if idx < 64 {
            Self::Known {
                raw_alloc: false,
                const_or_dangling: false,
                scaled: false,
                fields: BTreeSet::new(),
                params: 1u64 << idx,
            }
        } else {
            Self::Top
        }
    }

    fn is_pure_const(&self) -> bool {
        matches!(
            self,
            Self::Known {
                raw_alloc: false,
                const_or_dangling: true,
                scaled: false,
                fields,
                params: 0,
            } if fields.is_empty()
        )
    }

    fn join(&mut self, other: &Self) -> bool {
        match (&mut *self, other) {
            (_, Self::Bot) | (Self::Top, _) => false,
            (Self::Bot, _) => {
                *self = other.clone();
                true
            }
            (_, Self::Top) => {
                *self = Self::Top;
                true
            }
            (
                Self::Known {
                    raw_alloc: ra1,
                    const_or_dangling: cd1,
                    scaled: sc1,
                    fields: f1,
                    params: p1,
                },
                Self::Known {
                    raw_alloc: ra2,
                    const_or_dangling: cd2,
                    scaled: sc2,
                    fields: f2,
                    params: p2,
                },
            ) => {
                let mut changed = false;
                if *ra2 && !*ra1 {
                    *ra1 = true;
                    changed = true;
                }
                if *cd2 && !*cd1 {
                    *cd1 = true;
                    changed = true;
                }
                if *sc2 && !*sc1 {
                    *sc1 = true;
                    changed = true;
                }
                if (*p1 | *p2) != *p1 {
                    *p1 |= *p2;
                    changed = true;
                }
                for af in f2 {
                    if f1.insert(*af) {
                        changed = true;
                    }
                }
                if f1.len() > MAX_TRACKED_FIELDS {
                    *self = Self::Top;
                    return true;
                }
                changed
            }
        }
    }

    fn substitute_params(&self, args: &[ValueId], caller_prov: &[PtrProv]) -> Self {
        match self {
            Self::Bot => Self::Bot,
            Self::Top => Self::Top,
            Self::Known {
                raw_alloc,
                const_or_dangling,
                scaled,
                fields,
                params,
            } => {
                let mut out = if *raw_alloc || *const_or_dangling || *scaled || !fields.is_empty() {
                    Self::Known {
                        raw_alloc: *raw_alloc,
                        const_or_dangling: *const_or_dangling,
                        scaled: *scaled,
                        fields: fields.clone(),
                        params: 0,
                    }
                } else {
                    Self::Bot
                };
                let mut mask = *params;
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    if let Some(&arg) = args.get(idx) {
                        out.join(&caller_prov[arg.0 as usize]);
                    } else {
                        out.join(&Self::Top);
                    }
                }
                out
            }
        }
    }
}

struct TierAIsolation {
    non_rc_raw_alloc_reachable: bool,
    byte_buf_retyped_on_tier_a: bool,
    debug_reason: Option<String>,
}

fn collect_const_fn_refs(
    tree: &ConstTree,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    addr_taken: &mut BTreeSet<JsName>,
) {
    match tree {
        ConstTree::Global {
            target: GlobalReference::Function { link_name, .. },
            ..
        } => {
            if let Some(s) = interns.str(*link_name) {
                if let Some((key, _)) = table.get_key_value(s) {
                    addr_taken.insert(key.clone());
                }
            }
        }
        ConstTree::Aggregate(items) | ConstTree::Slice(items) => {
            for item in items {
                collect_const_fn_refs(item, interns, table, addr_taken);
            }
        }
        ConstTree::Variant { fields, .. } => {
            for field in fields {
                collect_const_fn_refs(field, interns, table, addr_taken);
            }
        }
        ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
            collect_const_fn_refs(inner, interns, table, addr_taken);
        }
        _ => {}
    }
}

fn scan_func_for_conversion_hooks_and_addr_taken(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    native_vec_from_raw_parts: &mut bool,
    native_str_into_bytes: &mut bool,
    native_str_from_vec: &mut bool,
    addr_taken: &mut BTreeSet<JsName>,
) {
    for b_id in reachable_blocks(func, &interns.types) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    let std_op = match semantic {
                        CallSemantic::Standard(std_op) => Some(*std_op),
                        _ => match callee {
                            Callee::Direct { link_name, .. } => interns
                                .str(*link_name)
                                .and_then(|s| table.get(s))
                                .and_then(|item| item.jir.body.as_ref())
                                .and_then(|b| match b.semantic {
                                    BodySemantic::Standard(std_op) => Some(std_op),
                                    _ => None,
                                }),
                            _ => None,
                        },
                    };
                    match std_op {
                        Some(StandardOperation::NativeVecFromRawParts) => {
                            *native_vec_from_raw_parts = true;
                        }
                        Some(StandardOperation::NativeStrIntoBytes) => {
                            *native_str_into_bytes = true;
                        }
                        Some(StandardOperation::NativeStrFromVec) => {
                            *native_str_from_vec = true;
                        }
                        _ => {}
                    }
                    if let Callee::Direct { link_name, .. } = callee {
                        if let Some(s) = interns.str(*link_name) {
                            if s.contains("rcgjs_vec_from_raw_parts") {
                                *native_vec_from_raw_parts = true;
                            } else if s.contains("rcgjs_str_into_bytes") {
                                *native_str_into_bytes = true;
                            } else if s.contains("rcgjs_str_from_vec_unchecked") {
                                *native_str_from_vec = true;
                            }
                        }
                    }
                }
                OpKind::Const(tree) => {
                    collect_const_fn_refs(tree, interns, table, addr_taken);
                }
                _ => {}
            }
        }
    }
}

fn is_raw_alloc_producer_shim(name: &str) -> bool {
    (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
        || name.contains("__rust_realloc")
}

fn is_raw_dealloc_or_realloc_shim(name: &str) -> bool {
    name.contains("__rust_dealloc") || name.contains("__rust_realloc")
}

/// Mirrors `lower/js/ptr.rs::scalar_view_kind`: types where `*const/mut u8 -> *const/mut To`
/// lowers to `__rt.unscale_scalar`, which works natively on unregistered Tier-A buffers.
fn is_scalar_view_ty(table: &TypeTable, ty: TypeId) -> bool {
    match value::kind(table, table.peeled(ty)) {
        Some(TypeKind::Integer { bits, .. }) if *bits > 8 => true,
        Some(TypeKind::Float { bits: 32 | 64 } | TypeKind::Char) => true,
        _ => false,
    }
}

/// Conservative check whether `ty` consists solely of 1-byte integer fields/elements (so a cast
/// to `*const/mut u8` might lower to `pod_byte_view` without setting `$s` rather than `scale`).
fn ty_is_all_byte_fields(table: &TypeTable, ty: TypeId) -> bool {
    fn go(table: &TypeTable, ty: TypeId, depth: u8) -> bool {
        if depth > 8 {
            return true;
        }
        let peeled = table.peeled(ty);
        if table.is_zst(peeled) {
            return true;
        }
        match value::kind(table, peeled) {
            Some(TypeKind::Integer { bits: 8, .. }) => true,
            Some(TypeKind::Array { element, .. }) => go(table, *element, depth + 1),
            Some(TypeKind::Tuple(elems)) => elems.iter().all(|e| go(table, *e, depth + 1)),
            Some(TypeKind::Adt {
                form: NominalForm::Struct,
                variants,
                ..
            }) if variants.len() == 1 => variants[0]
                .fields
                .iter()
                .all(|f| go(table, f.ty, depth + 1)),
            _ => false,
        }
    }
    go(table, ty, 0)
}

/// Whether a pointer cast `from -> to` emits a Tier-A-incompatible byte-to-non-scalar retype
/// (`__rt.unscale`, `__rt.unscale_uninit`, `__rt.unscale_1_ind`, or `__rt.retype`) that expects
/// either a `_blocks`-registered heap block or a `scale`d pointer (`p.$s !== undefined`).
fn is_tier_a_byte_retype_cast(table: &TypeTable, kind: CastKind, from: TypeId, to: TypeId) -> bool {
    if !matches!(
        kind,
        CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute
    ) {
        return false;
    }
    let (Some(from_pointee), Some(to_pointee)) = (
        value::pointee_of(table, from).or_else(|| {
            (kind == CastKind::Transmute)
                .then(|| peel_ptr_pointee(table, from))
                .flatten()
        }),
        value::pointee_of(table, to).or_else(|| {
            (kind == CastKind::Transmute)
                .then(|| peel_ptr_pointee(table, to))
                .flatten()
        }),
    ) else {
        return false;
    };
    let from_peeled = table.peeled(from_pointee);
    let from_elem = match value::kind(table, from_peeled) {
        Some(TypeKind::Slice(el)) => table.peeled(*el),
        _ => from_peeled,
    };
    if value::size_of(table, from_elem) != Some(1) || table.is_indirect(from_elem) {
        return false;
    }
    let to_peeled = table.peeled(to_pointee);
    if from_elem == to_peeled
        || table.is_zst(to_peeled)
        || value::is_str(table, to_peeled)
        || table.unsized_tail(to_peeled).is_some()
    {
        return false;
    }
    let target_pt = match value::kind(table, to_peeled) {
        Some(TypeKind::Array { element, .. }) => *element,
        _ => to_pointee,
    };
    let target_peeled = table.peeled(target_pt);
    if from_elem == target_peeled || table.is_zst(target_peeled) {
        return false;
    }
    let Some(target_size) = value::size_of(table, target_peeled) else {
        return false;
    };
    if target_size == 1 {
        if table.is_indirect(target_peeled) {
            // `*mut u8 -> *mut ByteStruct` (`unscale_1_ind`).
            return true;
        }
        // `*mut u8 -> *mut i8` uses `byte_sign`; `*mut u8 -> *mut bool` uses `retype`.
        let both_byte_int = matches!(
            (
                value::kind(table, from_elem),
                value::kind(table, target_peeled)
            ),
            (
                Some(TypeKind::Integer { bits: 8, .. }),
                Some(TypeKind::Integer { bits: 8, .. })
            )
        );
        return !both_byte_int;
    }
    // `target_size > 1`: `unscale_scalar` works natively on Tier-A buffers unless `from_pointee`
    // crosses a transparent union (`MaybeUninit<u8>` -> `unscale_uninit`).
    table.crosses_transparent_union(from_pointee) || !is_scalar_view_ty(table, target_pt)
}

/// Whether `from -> to` casts a multi-byte non-all-byte pointer to a 1-byte pointer via
/// `__rt.scale` / `__rt.scale_scalar` (producing `p.$s !== undefined`, which `__rt.unscale`
/// reverses without consulting `_blocks`).
fn is_wide_to_byte_scale_cast(table: &TypeTable, kind: CastKind, from: TypeId, to: TypeId) -> bool {
    if !matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion) {
        return false;
    }
    let (Some(from_pt), Some(to_pt)) =
        (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        return false;
    };
    let from_peeled = table.peeled(from_pt);
    let to_peeled = table.peeled(to_pt);
    value::size_of(table, to_peeled) == Some(1)
        && !table.is_indirect(to_peeled)
        && value::size_of(table, from_peeled).is_some_and(|s| s > 1)
        && !matches!(
            value::kind(table, from_peeled),
            Some(TypeKind::Array { .. })
        )
        && !ty_is_all_byte_fields(table, from_peeled)
}

/// Returns `(def, is_single_non_zst_field_wrapper)` if `peeled(ty)` is a single-variant struct.
fn struct_def_and_single_field(table: &TypeTable, ty: TypeId) -> Option<(DefinitionId, bool)> {
    let peeled = table.peeled(ty);
    let TypeKind::Adt {
        def,
        form: NominalForm::Struct,
        variants,
        ..
    } = value::kind(table, peeled)?
    else {
        return None;
    };
    let [variant] = variants.as_slice() else {
        return None;
    };
    let non_zst_count = variant
        .fields
        .iter()
        .filter(|f| !table.is_zst(f.ty))
        .count();
    Some((*def, non_zst_count == 1))
}

/// Resolves the struct `(adt_def, field_idx)` read by dereferencing a `BorrowView`/`RawView`,
/// stepping past trailing single-non-ZST-field wrapper fields (e.g. `NonNull::pointer`).
fn view_adt_field_origin(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> Option<AdtField> {
    let mut cur = func.root_ty(*root)?;
    let mut origin: Option<AdtField> = None;
    let mut downcast = false;
    for proj in path {
        match proj {
            Proj::Deref => {
                origin = None;
                downcast = false;
                cur = value::pointee_of(table, table.peeled(cur))?;
            }
            Proj::Downcast { .. } => {
                origin = None;
                downcast = true;
            }
            Proj::Field { field, ty } => {
                if !downcast {
                    if let Some((def, is_single_wrapper)) = struct_def_and_single_field(table, cur)
                    {
                        if !(origin.is_some() && is_single_wrapper) {
                            origin = Some((def, *field));
                        }
                    } else {
                        origin = None;
                    }
                }
                downcast = false;
                cur = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                origin = None;
                downcast = false;
                cur = match value::kind(table, table.peeled(cur)) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
            }
            Proj::Subslice { .. } => {
                origin = None;
                downcast = false;
            }
        }
    }
    origin
}

/// Whether `path` from `root` projects through any struct field in `targets`.
fn place_crosses_any_adt_field(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
    targets: &BTreeSet<AdtField>,
) -> Option<AdtField> {
    let mut hit = None;
    walk_place_fields(func, table, root, path, |cur, field| {
        if let Some((def, _)) = struct_def_and_single_field(table, cur) {
            if targets.contains(&(def, field)) {
                hit = Some((def, field));
                return ControlFlow::Break(());
            }
        }
        ControlFlow::Continue(())
    });
    hit
}

fn ty_contains_adt_by_value(table: &TypeTable, ty: TypeId, target: DefinitionId) -> bool {
    let mut found = false;
    table.visit_types(
        ty,
        rcgjs_object::jir::types::TypeWalk::ByValue,
        &mut |cur| {
            if !found {
                if let Some(TypeKind::Adt { def, .. }) = value::kind(table, table.peeled(cur)) {
                    if *def == target {
                        found = true;
                    }
                }
            }
        },
    );
    found
}

fn ty_mentions_adt(table: &TypeTable, ty: TypeId, target: DefinitionId) -> bool {
    let mut found = false;
    table.visit_types(
        ty,
        rcgjs_object::jir::types::TypeWalk::ThroughPointers,
        &mut |cur| {
            if !found {
                if let Some(TypeKind::Adt { def, .. }) = value::kind(table, table.peeled(cur)) {
                    if *def == target {
                        found = true;
                    }
                }
            }
        },
    );
    found
}

fn is_mut_ptr_or_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(
            TypeKind::Reference { mutable: true, .. } | TypeKind::RawPointer { mutable: true, .. }
        )
    )
}

fn is_intercepted_tier_a_call(
    semantic: &CallSemantic,
    callee: &Callee,
    interns: &Interns,
    link_table: &BTreeMap<JsName, LinkItem>,
    mode: ReachMode,
) -> bool {
    if let CallSemantic::Standard(op) = semantic {
        if (mode.typed_heap_enabled && op.is_typed_heap())
            || (mode.skip_native_string && op.is_native_string())
            || (mode.skip_native_vec && op.is_native_vec())
        {
            return true;
        }
    }
    if let Callee::Direct { link_name, .. } = callee {
        if let Some(target_item) = interns.str(*link_name).and_then(|s| link_table.get(s)) {
            if (mode.typed_heap_enabled && is_typed_heap_hook_item(Some(target_item)))
                || (mode.skip_native_string && is_native_string_hook_item(Some(target_item)))
                || (mode.skip_native_vec && is_native_vec_hook_item(Some(target_item)))
            {
                return true;
            }
        }
    }
    false
}

/// Intra-function pointer-provenance fixed point over reachable blocks of `func`.
#[allow(
    clippy::too_many_lines,
    reason = "single intra-function provenance transfer loop over all JIR OpKind variants"
)]
fn compute_func_ptr_prov(
    func: &Func,
    interns: &Interns,
    reached: &[RBlockId],
    link_table: &BTreeMap<JsName, LinkItem>,
    mode: ReachMode,
    func_ret_prov: &BTreeMap<JsName, PtrProv>,
) -> (Vec<PtrProv>, PtrProv) {
    let table = &interns.types;
    let n_vals = func.values.len();
    let mut val_prov = vec![PtrProv::Bot; n_vals];
    let mut cell_prov = vec![PtrProv::Bot; func.cells.len()];
    let mut cell_alias: Vec<Option<CellId>> = vec![None; n_vals];
    let mut val_alias: Vec<Option<ValueId>> = vec![None; n_vals];
    let mut view_field: Vec<Option<AdtField>> = vec![None; n_vals];

    for (idx, param) in func.params.iter().enumerate() {
        val_prov[param.0 as usize] = PtrProv::param(idx);
    }

    for &b_id in reached {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                    if path.is_empty() {
                        match root {
                            Root::Cell(c) => cell_alias[res.0 as usize] = Some(*c),
                            Root::Value(v) => val_alias[res.0 as usize] = Some(*v),
                        }
                    } else {
                        view_field[res.0 as usize] = view_adt_field_origin(func, table, root, path);
                    }
                }
                _ => {}
            }
        }
    }

    for _ in 0..8 {
        let mut changed = false;
        for &b_id in reached {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        let p = val_prov[v.0 as usize].clone();
                        if cell_prov[cell.0 as usize].join(&p) {
                            changed = true;
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if let Some(c) = cell_alias[ptr.0 as usize] {
                            let p = val_prov[v.0 as usize].clone();
                            if cell_prov[c.0 as usize].join(&p) {
                                changed = true;
                            }
                        }
                        if let Some(base) = val_alias[ptr.0 as usize] {
                            let p = val_prov[v.0 as usize].clone();
                            if val_prov[base.0 as usize].join(&p) {
                                changed = true;
                            }
                        }
                    }
                    OpKind::SetField { base, v, .. } => {
                        if let Some(base_ty) = func.ty(*base) {
                            let is_wrapper = struct_def_and_single_field(table, base_ty)
                                .is_none_or(|(_, single)| single);
                            if is_wrapper {
                                let p = val_prov[v.0 as usize].clone();
                                if val_prov[base.0 as usize].join(&p) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }

                let Some(res) = op.result else { continue };
                let r = res.0 as usize;
                let next = match &op.kind {
                    OpKind::Const(_) => PtrProv::const_or_dangling(),
                    OpKind::Copy(v) | OpKind::Move(v) | OpKind::Materialize(v) => {
                        val_prov[v.0 as usize].clone()
                    }
                    OpKind::CellLoad(c) => cell_prov[c.0 as usize].clone(),
                    OpKind::Deref(ptr) => {
                        if let Some(af) = view_field[ptr.0 as usize] {
                            PtrProv::field(af)
                        } else if let Some(c) = cell_alias[ptr.0 as usize] {
                            cell_prov[c.0 as usize].clone()
                        } else if let Some(v) = val_alias[ptr.0 as usize] {
                            val_prov[v.0 as usize].clone()
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::Field { base, field, .. } => {
                        if let Some(base_ty) = func.ty(*base) {
                            if let Some((def, is_single_wrapper)) =
                                struct_def_and_single_field(table, base_ty)
                            {
                                if is_single_wrapper {
                                    if matches!(val_prov[base.0 as usize], PtrProv::Known { .. }) {
                                        val_prov[base.0 as usize].clone()
                                    } else {
                                        PtrProv::field((def, *field))
                                    }
                                } else {
                                    PtrProv::field((def, *field))
                                }
                            } else {
                                val_prov[base.0 as usize].clone()
                            }
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                        let base_prov = match root {
                            Root::Cell(c) => &cell_prov[c.0 as usize],
                            Root::Value(v) => &val_prov[v.0 as usize],
                        };
                        if path.first() == Some(&Proj::Deref)
                            && !path[1..].iter().any(|p| matches!(p, Proj::Deref))
                        {
                            let no_field_proj = !path[1..]
                                .iter()
                                .any(|p| matches!(p, Proj::Field { .. } | Proj::Downcast { .. }));
                            if no_field_proj || base_prov.is_pure_const() {
                                base_prov.clone()
                            } else {
                                PtrProv::Top
                            }
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::SliceView { ptr, .. } => val_prov[ptr.0 as usize].clone(),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        ..
                    } => val_prov[l.0 as usize].clone(),
                    OpKind::Binary { l, r, .. } => {
                        if val_prov[l.0 as usize].is_pure_const()
                            && val_prov[r.0 as usize].is_pure_const()
                        {
                            PtrProv::const_or_dangling()
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::Unary { v, .. } => {
                        if val_prov[v.0 as usize].is_pure_const() {
                            PtrProv::const_or_dangling()
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        let non_zst: Vec<ValueId> = fields
                            .iter()
                            .copied()
                            .filter(|f| func.ty(*f).is_none_or(|t| !table.is_zst(t)))
                            .collect();
                        if non_zst.is_empty() {
                            PtrProv::const_or_dangling()
                        } else {
                            let mut acc = PtrProv::Bot;
                            for f in non_zst {
                                acc.join(&val_prov[f.0 as usize]);
                            }
                            acc
                        }
                    }
                    OpKind::Cast {
                        kind, v, from, to, ..
                    } => {
                        if is_wide_to_byte_scale_cast(table, *kind, *from, *to) {
                            PtrProv::scaled()
                        } else if matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion) {
                            val_prov[v.0 as usize].clone()
                        } else if *kind == CastKind::Transmute {
                            if peel_ptr_pointee(table, *from).is_some()
                                && peel_ptr_pointee(table, *to).is_some()
                            {
                                val_prov[v.0 as usize].clone()
                            } else if val_prov[v.0 as usize].is_pure_const() {
                                PtrProv::const_or_dangling()
                            } else {
                                PtrProv::Top
                            }
                        } else if matches!(
                            kind,
                            CastKind::PointerWithExposedProvenance
                                | CastKind::IntToInt
                                | CastKind::PointerExposeProvenance
                        ) && val_prov[v.0 as usize].is_pure_const()
                        {
                            PtrProv::const_or_dangling()
                        } else {
                            PtrProv::Top
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => match interns.str(*name) {
                        Some("offset" | "arith_offset" | "ptr_mask") => args
                            .first()
                            .map_or(PtrProv::Top, |a| val_prov[a.0 as usize].clone()),
                        Some("read_via_copy" | "volatile_load") => args
                            .first()
                            .and_then(|a| view_field[a.0 as usize])
                            .map_or(PtrProv::Top, PtrProv::field),
                        _ => PtrProv::Top,
                    },
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if is_intercepted_tier_a_call(semantic, callee, interns, link_table, mode) {
                            PtrProv::Top
                        } else {
                            match callee {
                                Callee::Direct { link_name, .. } => {
                                    if let Some(s) = interns.str(*link_name) {
                                        if is_raw_alloc_producer_shim(s) {
                                            PtrProv::raw_alloc()
                                        } else if let Some(ret) = func_ret_prov.get(s) {
                                            ret.substitute_params(args, &val_prov)
                                        } else {
                                            PtrProv::Top
                                        }
                                    } else {
                                        PtrProv::Top
                                    }
                                }
                                Callee::Foreign { symbol, .. } => {
                                    if interns.str(*symbol).is_some_and(is_raw_alloc_producer_shim)
                                    {
                                        PtrProv::raw_alloc()
                                    } else {
                                        PtrProv::Top
                                    }
                                }
                                _ => PtrProv::Top,
                            }
                        }
                    }
                    _ => PtrProv::Top,
                };
                if val_prov[r].join(&next) {
                    changed = true;
                }
            }
            for (target, edge_args) in block.term.edges() {
                let Some(tblock) = func.blocks.get(target) else {
                    continue;
                };
                for (param, arg) in tblock.params.iter().zip(edge_args) {
                    let p = val_prov[arg.0 as usize].clone();
                    if val_prov[param.0 as usize].join(&p) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut ret_prov = PtrProv::Bot;
    for &b_id in reached {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        if let RTerm::Return(ret) = &block.term {
            match ret {
                Some(v) => {
                    ret_prov.join(&val_prov[v.0 as usize]);
                }
                None => {
                    ret_prov.join(&PtrProv::const_or_dangling());
                }
            }
        }
    }
    (val_prov, ret_prov)
}

fn callee_is_raw_dealloc_or_realloc(callee: &Callee, interns: &Interns) -> bool {
    match callee {
        Callee::Direct { link_name, .. } => interns
            .str(*link_name)
            .is_some_and(is_raw_dealloc_or_realloc_shim),
        Callee::Foreign { symbol, .. } => interns
            .str(*symbol)
            .is_some_and(is_raw_dealloc_or_realloc_shim),
        _ => false,
    }
}

/// Checks whether a value's provenance satisfies a sink constraint (`allow_scaled = false` for
/// `__rust_dealloc`/`__rust_realloc`/field-writes; `allow_scaled = true` for `unscale` byte
/// retypes). Records any required ADT fields and parameter demand bits; returns `Err(reason)` if
/// the provenance fails closed.
fn check_prov_at_sink(
    prov: &PtrProv,
    allow_scaled: bool,
    caller_external: bool,
    required_fields: &mut BTreeSet<AdtField>,
    param_mask_out: &mut u64,
    context: &str,
) -> Result<(), String> {
    match prov {
        PtrProv::Bot => Ok(()),
        PtrProv::Top => Err(format!("{context}: Top provenance")),
        PtrProv::Known {
            scaled,
            fields,
            params,
            ..
        } => {
            if *scaled && !allow_scaled {
                return Err(format!("{context}: scaled non-raw pointer"));
            }
            if *params != 0 && caller_external {
                return Err(format!("{context}: param on external/addr-taken fn"));
            }
            required_fields.extend(fields.iter().copied());
            *param_mask_out |= *params;
            Ok(())
        }
    }
}

/// Whether a pointer cast `from_pt -> to_pt` is a layout-preserving structural coercion
/// (array/slice element decay/unsize, `dyn Trait` unsizing, or offset-0 struct prefix) that
/// cannot forge or alias an isolated raw-alloc ADT `def`.
fn is_structural_same_element_cast(
    table: &TypeTable,
    from_pt: TypeId,
    to_pt: TypeId,
    to_ty: TypeId,
    def: DefinitionId,
) -> bool {
    let f = table.peeled(from_pt);
    let t = table.peeled(to_pt);
    if f == t || target_is_dynamic(table, to_ty) {
        return true;
    }
    match (value::kind(table, f), value::kind(table, t)) {
        (Some(TypeKind::Array { element: e1, .. }), Some(TypeKind::Slice(e2)))
            if table.peeled(*e1) == table.peeled(*e2) =>
        {
            return true
        }
        (Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)), _)
            if table.peeled(*element) == t =>
        {
            return true;
        }
        (_, Some(TypeKind::Array { element, .. })) if table.peeled(*element) == f => {
            return true;
        }
        _ => {}
    }
    // Offset-0 struct prefix (`InternalNode { data: LeafNode, .. } <-> LeafNode`).
    if let Some(TypeKind::Adt {
        form: NominalForm::Struct,
        variants,
        ..
    }) = value::kind(table, f)
    {
        if let [v] = variants.as_slice() {
            if v.fields
                .iter()
                .any(|fld| fld.offset == 0 && table.peeled(fld.ty) == t)
            {
                return true;
            }
        }
    }
    if let Some(TypeKind::Adt {
        form: NominalForm::Struct,
        variants,
        ..
    }) = value::kind(table, t)
    {
        if let [v] = variants.as_slice() {
            let has_offset0 = v
                .fields
                .iter()
                .any(|fld| fld.offset == 0 && table.peeled(fld.ty) == f);
            if has_offset0
                && v.fields
                    .iter()
                    .filter(|fld| !(fld.offset == 0 && table.peeled(fld.ty) == f))
                    .all(|fld| !ty_contains_adt_by_value(table, fld.ty, def))
            {
                return true;
            }
        }
    }
    false
}

/// Whether `start` (the result of casting `*mut T -> *mut u8` / `*mut ()`) is NEVER written
/// through, dereferenced, or escaped — only forwarded to intercepted `TypedDealloc*` /
/// `TypedRealloc` hooks (e.g. `Box::<Node>::drop`) or pure null/equality checks.
fn cast_result_only_non_mutating_dealloc(
    func: &Func,
    reached: &[RBlockId],
    interns: &Interns,
    link_table: &BTreeMap<JsName, LinkItem>,
    mode: ReachMode,
    start: ValueId,
) -> bool {
    let table = &interns.types;
    let mut tracked: BTreeSet<ValueId> = BTreeSet::new();
    let mut queue: VecDeque<ValueId> = VecDeque::new();
    tracked.insert(start);
    queue.push_back(start);

    let mut tracked_cells: BTreeSet<CellId> = BTreeSet::new();

    while let Some(cur) = queue.pop_front() {
        for &b_id in reached {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            // Follow SSA block-parameter edges (`Goto`/`Switch`/`Invoke` normal/unwind args);
            // reject `Return`/`Throw` escapes or `Switch` scrutinee uses.
            let mut escapes_term = false;
            match &block.term {
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) if *v == cur => {
                    escapes_term = true;
                }
                RTerm::Switch { scrut, .. } if *scrut == cur => {
                    escapes_term = true;
                }
                _ => {
                    for (target, edge_args) in block.term.edges() {
                        if let Some(tblock) = func.blocks.get(target) {
                            for (param, arg) in tblock.params.iter().zip(edge_args) {
                                if *arg == cur && tracked.insert(*param) {
                                    queue.push_back(*param);
                                }
                            }
                        }
                    }
                }
            }
            if escapes_term {
                return false;
            }
            for op in block.all_ops() {
                if !op.kind.uses().contains(&cur) {
                    continue;
                }
                let ok = match &op.kind {
                    OpKind::CellStore { cell, v } if *v == cur => {
                        if tracked_cells.insert(*cell) {
                            for &cb_id in reached {
                                if let Some(cblock) = func.blocks.get(cb_id) {
                                    for cop in cblock.all_ops() {
                                        if let OpKind::CellLoad(c) = &cop.kind {
                                            if *c == *cell {
                                                if let Some(res) = cop.result {
                                                    if tracked.insert(res) {
                                                        queue.push_back(res);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        true
                    }
                    OpKind::Copy(_) | OpKind::Move(_) | OpKind::Materialize(_) => {
                        if let Some(res) = op.result {
                            if tracked.insert(res) {
                                queue.push_back(res);
                            }
                        }
                        true
                    }
                    OpKind::Aggregate { ty, .. }
                        if struct_def_and_single_field(table, *ty)
                            .is_some_and(|(_, single)| single) =>
                    {
                        if let Some(res) = op.result {
                            if tracked.insert(res) {
                                queue.push_back(res);
                            }
                        }
                        true
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                        from,
                        to,
                        ..
                    } if peel_ptr_pointee(table, *from) == peel_ptr_pointee(table, *to) => {
                        if let Some(res) = op.result {
                            if tracked.insert(res) {
                                queue.push_back(res);
                            }
                        }
                        true
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => true,
                    OpKind::Binary {
                        op:
                            BinaryOp::Eq
                            | BinaryOp::Ne
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                            | BinaryOp::Cmp,
                        ..
                    } => true,
                    OpKind::Intrinsic { name, .. }
                        if matches!(interns.str(*name), Some("ptr_guaranteed_cmp")) =>
                    {
                        true
                    }
                    OpKind::Call {
                        callee, semantic, ..
                    } => {
                        let is_typed_dealloc = matches!(
                            semantic,
                            CallSemantic::Standard(
                                StandardOperation::TypedDealloc
                                    | StandardOperation::TypedDeallocRaw
                            )
                        ) || matches!(callee, Callee::Direct { link_name, .. } if interns.str(*link_name).is_some_and(|s| {
                            s.contains("rcgjs_typed_dealloc")
                                || link_table.get(s).is_some_and(|it| matches!(
                                    it.jir.body.as_ref().map(|b| b.semantic),
                                    Some(BodySemantic::Standard(
                                        StandardOperation::TypedDealloc
                                            | StandardOperation::TypedDeallocRaw
                                    ))
                                ))
                        }));
                        mode.typed_heap_enabled && is_typed_dealloc
                    }
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
        }
    }
    true
}

/// Audits whether every write and integrity constraint on `required_fields` holds across ALL
/// reachable non-hook JIR functions. Returns `Ok(())` only when every runtime value ever stored
/// into every `(adt_def, field_idx)` in `required_fields` (transitively closed over field-to-field
/// copies) originates exclusively from raw `__rust_alloc*` or compile-time `Const`/static/dangling
/// pointers, with zero escaping mutable/raw views, transmutes, or type-punning casts.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "whole-program write/alias/cast integrity audit for isolated raw-alloc ADT fields"
)]
fn audit_isolated_raw_fields(
    initial_fields: &BTreeSet<AdtField>,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    mode: ReachMode,
    reached_map: &BTreeMap<JsName, Vec<RBlockId>>,
    val_prov_map: &BTreeMap<JsName, Vec<PtrProv>>,
    is_external: &impl Fn(&JsName) -> bool,
) -> Result<(), String> {
    let mut required = initial_fields.clone();
    let mut param_writes: BTreeMap<JsName, u64> = BTreeMap::new();
    let std_crate_ids = collect_std_crate_ids(table);

    for _round in 0..8 {
        let prev_req_len = required.len();
        let prev_pw = param_writes.clone();
        let required_defs: BTreeSet<DefinitionId> = required.iter().map(|(d, _)| *d).collect();

        // 1. No external/root/exported function may accept a parameter mentioning an isolated ADT.
        for name in reached_map.keys() {
            let Some(item) = table.get(name) else {
                continue;
            };
            if !(item.linkage.root || item.linkage.exported) {
                continue;
            }
            let (Some(Ok(func)), Some(interns)) = (funcs.get(name), item.jir.interns()) else {
                continue;
            };
            for &p in &func.params {
                if let Some(ty) = func.ty(p) {
                    for &def in &required_defs {
                        if ty_mentions_adt(&interns.types, ty, def) {
                            return Err(format!("exported `{name}` takes isolated ADT param"));
                        }
                    }
                }
            }
        }

        // 2. Scan every reachable JIR function for writes, field views, transmutes, casts, and
        //    foreign/runtime boundaries touching `required`.
        for (name, reached) in reached_map {
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(name),
                table.get(name).and_then(|i| i.jir.interns()),
            ) else {
                continue;
            };
            let types = &interns.types;
            let val_prov = &val_prov_map[name];
            let caller_ext = is_external(name);

            // Track mutable/raw views crossing any required field so we can verify every use.
            let mut field_views: Vec<Option<AdtField>> = vec![None; func.values.len()];
            let mut any_field_views = false;

            for &b_id in reached {
                let Some(block) = func.blocks.get(b_id) else {
                    continue;
                };
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Aggregate { ty, fields, .. } => {
                            if let Some((def, _)) = struct_def_and_single_field(types, *ty) {
                                if required_defs.contains(&def) {
                                    for (f_idx, f_val) in fields.iter().enumerate() {
                                        let af = (def, f_idx as u32);
                                        if required.contains(&af) {
                                            let mask =
                                                param_writes.entry(name.clone()).or_insert(0);
                                            check_prov_at_sink(
                                                &val_prov[f_val.0 as usize],
                                                false,
                                                caller_ext,
                                                &mut required,
                                                mask,
                                                &format!("{name}: Aggregate field {f_idx}"),
                                            )?;
                                        }
                                    }
                                }
                            }
                        }
                        OpKind::SetField { base, field, v, .. } => {
                            if let Some(base_ty) = func.ty(*base) {
                                if let Some((def, _)) = struct_def_and_single_field(types, base_ty)
                                {
                                    if required.contains(&(def, *field)) {
                                        let mask = param_writes.entry(name.clone()).or_insert(0);
                                        check_prov_at_sink(
                                            &val_prov[v.0 as usize],
                                            false,
                                            caller_ext,
                                            &mut required,
                                            mask,
                                            &format!("{name}: SetField {field}"),
                                        )?;
                                    }
                                }
                            }
                        }
                        OpKind::BorrowView {
                            root,
                            path,
                            mutable: true,
                        }
                        | OpKind::RawView { root, path, .. } => {
                            if let Some(af) =
                                place_crosses_any_adt_field(func, types, root, path, &required)
                            {
                                if let Some(res) = op.result {
                                    field_views[res.0 as usize] = Some(af);
                                    any_field_views = true;
                                }
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v,
                            from,
                            to,
                            ..
                        } => {
                            if types.peeled(*from) != types.peeled(*to) {
                                let pt_from = peel_ptr_pointee(types, *from);
                                let pt_to = peel_ptr_pointee(types, *to);
                                for &def in &required_defs {
                                    let by_value = ty_contains_adt_by_value(types, *to, def);
                                    let ptr_pun = pt_to.is_some_and(|pt_t| {
                                        ty_contains_adt_by_value(types, pt_t, def)
                                            && match pt_from {
                                                Some(pt_f) => !is_structural_same_element_cast(
                                                    types, pt_f, pt_t, *to, def,
                                                ),
                                                None => !val_prov[v.0 as usize].is_pure_const(),
                                            }
                                    });
                                    if by_value || ptr_pun {
                                        let fnm = types
                                            .get(types.peeled(*from))
                                            .and_then(|d| d.name)
                                            .and_then(|id| interns.str(id))
                                            .unwrap_or("?");
                                        let tnm = types
                                            .get(types.peeled(*to))
                                            .and_then(|d| d.name)
                                            .and_then(|id| interns.str(id))
                                            .unwrap_or("?");
                                        return Err(format!(
                                            "{name}: transmute into isolated ADT ({fnm} -> {tnm})"
                                        ));
                                    }
                                }
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                            from,
                            to,
                            ..
                        } => {
                            if let (Some(from_pt), Some(to_pt)) = (
                                value::pointee_of(types, *from),
                                value::pointee_of(types, *to),
                            ) {
                                if types.peeled(from_pt) != types.peeled(to_pt) {
                                    for &def in &required_defs {
                                        if is_structural_same_element_cast(
                                            types, from_pt, to_pt, *to, def,
                                        ) {
                                            continue;
                                        }
                                        let to_hits = ty_contains_adt_by_value(types, to_pt, def);
                                        let is_core_same_type_swap =
                                            table.get(name).is_some_and(|item| {
                                                let is_std_def = item.crate_name == "core"
                                                    || item.jir.body.as_ref().is_some_and(|b| {
                                                        std_crate_ids
                                                            .contains(&b.item.definition.crate_id)
                                                    });
                                                is_std_def
                                                    && (item.debug_path.starts_with(
                                                        "core::ptr::swap_nonoverlapping",
                                                    ) || name.as_str().starts_with(
                                                        "core$ptr$swap_nonoverlapping",
                                                    ))
                                            }) && value::size_of(types, types.peeled(to_pt))
                                                == Some(1)
                                                && !types.is_indirect(types.peeled(to_pt));
                                        let from_mut_hits = !to_hits
                                            && !is_core_same_type_swap
                                            && ty_contains_adt_by_value(types, from_pt, def)
                                            && is_mut_ptr_or_ref(types, *from)
                                            && !op.result.is_some_and(|res| {
                                                cast_result_only_non_mutating_dealloc(
                                                    func, reached, interns, table, mode, res,
                                                )
                                            });
                                        if to_hits || from_mut_hits {
                                            let fnm = types
                                                .get(types.peeled(from_pt))
                                                .and_then(|d| d.name)
                                                .and_then(|id| interns.str(id))
                                                .unwrap_or("?");
                                            let tnm = types
                                                .get(types.peeled(to_pt))
                                                .and_then(|d| d.name)
                                                .and_then(|id| interns.str(id))
                                                .unwrap_or("?");
                                            return Err(format!(
                                                "{name}: ptr cast aliasing isolated ADT ({fnm} -> {tnm})"
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        OpKind::Intrinsic {
                            name: iname,
                            types: itypes,
                            args,
                            ..
                        } => match interns.str(*iname) {
                            Some("transmute" | "transmute_unchecked") => {
                                if let [from, to] = itypes.as_slice() {
                                    if types.peeled(*from) != types.peeled(*to) {
                                        let pt_from = peel_ptr_pointee(types, *from);
                                        let pt_to = peel_ptr_pointee(types, *to);
                                        let arg_is_const = args.first().is_some_and(|a| {
                                            val_prov[a.0 as usize].is_pure_const()
                                        });
                                        for &def in &required_defs {
                                            let by_value =
                                                ty_contains_adt_by_value(types, *to, def);
                                            let ptr_pun = pt_to.is_some_and(|pt_t| {
                                                ty_contains_adt_by_value(types, pt_t, def)
                                                    && match pt_from {
                                                        Some(pt_f) => {
                                                            !is_structural_same_element_cast(
                                                                types, pt_f, pt_t, *to, def,
                                                            )
                                                        }
                                                        None => !arg_is_const,
                                                    }
                                            });
                                            if by_value || ptr_pun {
                                                return Err(format!(
                                                    "{name}: intrinsic transmute into isolated ADT"
                                                ));
                                            }
                                        }
                                    }
                                } else {
                                    for &t in itypes {
                                        for &def in &required_defs {
                                            if ty_contains_adt_by_value(types, t, def) {
                                                return Err(format!(
                                                    "{name}: opaque transmute on isolated ADT"
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                            Some("write_bytes" | "volatile_store") => {
                                if let Some(dst_pt) = args
                                    .first()
                                    .and_then(|a| func.ty(*a))
                                    .and_then(|t| value::pointee_of(types, t))
                                {
                                    for &def in &required_defs {
                                        if ty_contains_adt_by_value(types, dst_pt, def) {
                                            return Err(format!(
                                                "{name}: write_bytes/volatile_store on isolated ADT"
                                            ));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        },
                        OpKind::Call { callee, args, .. } => {
                            // Propagate caller args for helpers whose parameter writes an isolated field.
                            if let Callee::Direct { link_name, .. } = callee {
                                if let Some(cname) = interns.str(*link_name) {
                                    if let Some(&pmask) = prev_pw.get(cname) {
                                        let mut m = pmask;
                                        while m != 0 {
                                            let idx = m.trailing_zeros() as usize;
                                            m &= m - 1;
                                            let Some(&arg) = args.get(idx) else {
                                                return Err(format!(
                                                    "{name}: missing arg {idx} for `{cname}`"
                                                ));
                                            };
                                            let mask =
                                                param_writes.entry(name.clone()).or_insert(0);
                                            check_prov_at_sink(
                                                &val_prov[arg.0 as usize],
                                                false,
                                                caller_ext,
                                                &mut required,
                                                mask,
                                                &format!("{name}: arg {idx} -> `{cname}`"),
                                            )?;
                                        }
                                    }
                                }
                            }
                            // Foreign / runtime calls (other than raw alloc shims) must not touch
                            // isolated ADTs.
                            let is_opaque_extern = match callee {
                                Callee::Foreign { symbol, .. } => {
                                    !interns.str(*symbol).is_some_and(is_raw_alloc_shim_name)
                                }
                                Callee::Runtime { .. } => true,
                                _ => false,
                            };
                            if is_opaque_extern {
                                for &a in args {
                                    if let Some(ty) = func.ty(a) {
                                        for &def in &required_defs {
                                            if ty_mentions_adt(types, ty, def) {
                                                return Err(format!(
                                                    "{name}: extern/runtime arg mentions isolated ADT"
                                                ));
                                            }
                                        }
                                    }
                                }
                                if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                                    for &def in &required_defs {
                                        if ty_mentions_adt(types, res_ty, def) {
                                            return Err(format!(
                                                "{name}: extern/runtime result mentions isolated ADT"
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }

            if any_field_views {
                for &b_id in reached {
                    let Some(block) = func.blocks.get(b_id) else {
                        continue;
                    };
                    for u in block.term.uses() {
                        if field_views[u.0 as usize].is_some() {
                            return Err(format!(
                                "{name}: mutable/raw view of isolated field escapes term"
                            ));
                        }
                    }
                    for op in block.all_ops() {
                        for u in op.kind.uses() {
                            if field_views[u.0 as usize].is_none() {
                                continue;
                            }
                            match &op.kind {
                                OpKind::Deref(ptr) if *ptr == u => {}
                                OpKind::Drop {
                                    glue: DropGlue::None,
                                    ..
                                } => {}
                                OpKind::StoreThrough { ptr, v } if *ptr == u && *v != u => {
                                    let mask = param_writes.entry(name.clone()).or_insert(0);
                                    check_prov_at_sink(
                                        &val_prov[v.0 as usize],
                                        false,
                                        caller_ext,
                                        &mut required,
                                        mask,
                                        &format!("{name}: StoreThrough isolated field"),
                                    )?;
                                }
                                _ => {
                                    return Err(format!(
                                        "{name}: mutable/raw view of isolated field escapes"
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        if required.len() == prev_req_len && param_writes == prev_pw {
            return Ok(());
        }
    }

    Err("isolated raw-alloc field audit did not converge".to_owned())
}

/// Verifies whether Tier-A (`typed_heap_enabled` / `native_vec_enabled`) is sound in the presence
/// of non-RC raw allocations or byte-to-non-scalar retype casts (`unscale` / `unscale_uninit` /
/// `unscale_1_ind` / `retype`).
///
/// 100% fail-closed: any non-isolated raw dealloc/realloc or unverified byte retype disables Tier A.
#[allow(
    clippy::too_many_lines,
    reason = "cohesive inter-procedural Tier-A isolation verifier"
)]
fn verify_tier_a_isolation(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    opts: &Opts,
    byte_views: ByteViewPlan,
    mode: ReachMode,
    reach: &ReachOutcome,
) -> TierAIsolation {
    let mut eff_non_rc_raw_alloc = false;
    let mut byte_buf_retyped = reach.has_fallback_byte_retype;
    let mut debug_reason: Option<String> = None;

    // Hard fail-closed preconditions for isolating non-RC raw allocations.
    if reach.raw_non_rc_raw_alloc_reachable {
        if !byte_views.raw_byte_derefs {
            // Keep `needs_byte_slice_ref` / `try_inline_read_array` conservatively guarded when
            // any non-RC raw allocation exists without `raw_byte_derefs = true`.
            eff_non_rc_raw_alloc = true;
            debug_reason = Some("non_rc_raw_alloc_without_raw_byte_derefs".to_owned());
        } else if reach.has_fallback_fn || reach.has_non_rc_fallback_raw_alloc {
            eff_non_rc_raw_alloc = true;
            debug_reason = Some("fallback_fn_with_non_rc_raw_alloc".to_owned());
        } else if reach.native_vec_from_raw_parts_reachable {
            eff_non_rc_raw_alloc = true;
            debug_reason = Some("vec_from_raw_parts_with_non_rc_raw_alloc".to_owned());
        }
    }

    if eff_non_rc_raw_alloc {
        return TierAIsolation {
            non_rc_raw_alloc_reachable: true,
            byte_buf_retyped_on_tier_a: byte_buf_retyped,
            debug_reason,
        };
    }

    // Pre-scan reachable non-RC JIR items for any Tier-A-incompatible byte retype casts.
    // Fast path: if zero non-RC raw allocs AND zero byte-retype casts exist, Tier A is immediately
    // sound with zero provenance work.
    let mut has_any_byte_retype_cast = false;
    for name in &reach.reachable_non_rc_jir {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|i| i.jir.interns()),
        ) else {
            continue;
        };
        for b_id in reachable_blocks(func, &interns.types) {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                if let OpKind::Cast { kind, from, to, .. } = &op.kind {
                    if is_tier_a_byte_retype_cast(&interns.types, *kind, *from, *to) {
                        has_any_byte_retype_cast = true;
                        break;
                    }
                }
            }
            if has_any_byte_retype_cast {
                break;
            }
        }
        if has_any_byte_retype_cast {
            break;
        }
    }

    if !reach.raw_non_rc_raw_alloc_reachable && !has_any_byte_retype_cast {
        return TierAIsolation {
            non_rc_raw_alloc_reachable: false,
            byte_buf_retyped_on_tier_a: byte_buf_retyped,
            debug_reason: byte_buf_retyped.then(|| "fallback_fn_byte_retype".to_owned()),
        };
    }

    // Build reachable block lists for all reachable JIR functions.
    let mut reached_map: BTreeMap<JsName, Vec<RBlockId>> = BTreeMap::new();
    for name in &reach.reachable_jir {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|i| i.jir.interns()),
        ) else {
            continue;
        };
        let blocks: Vec<RBlockId> = reachable_blocks(func, &interns.types).into_iter().collect();
        reached_map.insert(name.clone(), blocks);
    }

    // Inter-procedural return-provenance fixed point across reachable JIR functions.
    let mut func_ret_prov: BTreeMap<JsName, PtrProv> = BTreeMap::new();
    let mut val_prov_map: BTreeMap<JsName, Vec<PtrProv>> = BTreeMap::new();
    for _ in 0..8 {
        let mut changed = false;
        for (name, reached) in &reached_map {
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(name),
                table.get(name).and_then(|i| i.jir.interns()),
            ) else {
                continue;
            };
            let (vprov, rprov) =
                compute_func_ptr_prov(func, interns, reached, table, mode, &func_ret_prov);
            val_prov_map.insert(name.clone(), vprov);
            let entry = func_ret_prov.entry(name.clone()).or_insert(PtrProv::Bot);
            if entry.join(&rprov) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let is_external = |name: &JsName| -> bool {
        reach.has_fallback_fn
            || reach.addr_taken_items.contains(name)
            || opts.roots.iter().any(|r| r == name.as_str())
            || table
                .get(name)
                .is_some_and(|item| item.linkage.root || item.linkage.exported)
    };

    // Collect direct dealloc/realloc and byte-retype sink demands.
    let mut dealloc_fields: BTreeSet<AdtField> = BTreeSet::new();
    let mut retype_fields: BTreeSet<AdtField> = BTreeSet::new();
    let mut param_reaches_dealloc: BTreeMap<JsName, u64> = BTreeMap::new();
    let mut param_reaches_retype: BTreeMap<JsName, u64> = BTreeMap::new();

    for name in &reach.reachable_non_rc_jir {
        let (Some(reached), Some(val_prov)) = (reached_map.get(name), val_prov_map.get(name))
        else {
            continue;
        };
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|i| i.jir.interns()),
        ) else {
            continue;
        };
        let caller_ext = is_external(name);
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
                    } if reach.raw_non_rc_raw_alloc_reachable
                        && !eff_non_rc_raw_alloc
                        && !is_intercepted_tier_a_call(semantic, callee, interns, table, mode)
                        && callee_is_raw_dealloc_or_realloc(callee, interns) =>
                    {
                        if let Some(&ptr_arg) = args.first() {
                            let mask = param_reaches_dealloc.entry(name.clone()).or_insert(0);
                            if let Err(err) = check_prov_at_sink(
                                &val_prov[ptr_arg.0 as usize],
                                false,
                                caller_ext,
                                &mut dealloc_fields,
                                mask,
                                &format!("{name}: dealloc/realloc"),
                            ) {
                                eff_non_rc_raw_alloc = true;
                                debug_reason = Some(err);
                            }
                        } else {
                            eff_non_rc_raw_alloc = true;
                            debug_reason = Some(format!("{name}: dealloc/realloc missing ptr arg"));
                        }
                    }
                    OpKind::Cast {
                        kind, v, from, to, ..
                    } if !byte_buf_retyped
                        && is_tier_a_byte_retype_cast(&interns.types, *kind, *from, *to) =>
                    {
                        let mask = param_reaches_retype.entry(name.clone()).or_insert(0);
                        if let Err(err) = check_prov_at_sink(
                            &val_prov[v.0 as usize],
                            true,
                            caller_ext,
                            &mut retype_fields,
                            mask,
                            &format!("{name}: byte retype cast"),
                        ) {
                            byte_buf_retyped = true;
                            if debug_reason.is_none() {
                                debug_reason = Some(err);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Propagate parameter sink demands backward to direct callers.
    for _ in 0..8 {
        let mut changed = false;
        let snapshot_dealloc = param_reaches_dealloc.clone();
        let snapshot_retype = param_reaches_retype.clone();
        for name in &reach.reachable_non_rc_jir {
            let (Some(reached), Some(val_prov)) = (reached_map.get(name), val_prov_map.get(name))
            else {
                continue;
            };
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(name),
                table.get(name).and_then(|i| i.jir.interns()),
            ) else {
                continue;
            };
            let caller_ext = is_external(name);
            for &b_id in reached {
                let Some(block) = func.blocks.get(b_id) else {
                    continue;
                };
                for op in block.all_ops() {
                    let OpKind::Call {
                        callee: Callee::Direct { link_name, .. },
                        args,
                        semantic,
                        ..
                    } = &op.kind
                    else {
                        continue;
                    };
                    if is_intercepted_tier_a_call(
                        semantic,
                        &Callee::Direct {
                            item: rcgjs_object::jir::semantic::ItemId {
                                definition: DefinitionId {
                                    crate_id: 0,
                                    local_hash: 0,
                                },
                                instantiation: 0,
                            },
                            link_name: *link_name,
                        },
                        interns,
                        table,
                        mode,
                    ) {
                        continue;
                    }
                    let Some(cname) = interns.str(*link_name) else {
                        continue;
                    };
                    if !eff_non_rc_raw_alloc {
                        if let Some(&dmask) = snapshot_dealloc.get(cname) {
                            let mut m = dmask;
                            while m != 0 {
                                let idx = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let Some(&arg) = args.get(idx) else {
                                    eff_non_rc_raw_alloc = true;
                                    debug_reason =
                                        Some(format!("{name}: missing dealloc arg {idx}"));
                                    break;
                                };
                                let prev_fields = dealloc_fields.len();
                                let entry = param_reaches_dealloc.entry(name.clone()).or_insert(0);
                                let prev_mask = *entry;
                                if let Err(err) = check_prov_at_sink(
                                    &val_prov[arg.0 as usize],
                                    false,
                                    caller_ext,
                                    &mut dealloc_fields,
                                    entry,
                                    &format!("{name}: caller dealloc arg {idx} -> `{cname}`"),
                                ) {
                                    eff_non_rc_raw_alloc = true;
                                    debug_reason = Some(err);
                                    break;
                                }
                                if *entry != prev_mask || dealloc_fields.len() != prev_fields {
                                    changed = true;
                                }
                            }
                        }
                    }
                    if !byte_buf_retyped {
                        if let Some(&rmask) = snapshot_retype.get(cname) {
                            let mut m = rmask;
                            while m != 0 {
                                let idx = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let Some(&arg) = args.get(idx) else {
                                    byte_buf_retyped = true;
                                    if debug_reason.is_none() {
                                        debug_reason =
                                            Some(format!("{name}: missing retype arg {idx}"));
                                    }
                                    break;
                                };
                                let prev_fields = retype_fields.len();
                                let entry = param_reaches_retype.entry(name.clone()).or_insert(0);
                                let prev_mask = *entry;
                                if let Err(err) = check_prov_at_sink(
                                    &val_prov[arg.0 as usize],
                                    true,
                                    caller_ext,
                                    &mut retype_fields,
                                    entry,
                                    &format!("{name}: caller retype arg {idx} -> `{cname}`"),
                                ) {
                                    byte_buf_retyped = true;
                                    if debug_reason.is_none() {
                                        debug_reason = Some(err);
                                    }
                                    break;
                                }
                                if *entry != prev_mask || retype_fields.len() != prev_fields {
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Whole-program write/alias/cast audit for required ADT fields.
    if !eff_non_rc_raw_alloc && !dealloc_fields.is_empty() {
        if let Err(err) = audit_isolated_raw_fields(
            &dealloc_fields,
            table,
            funcs,
            mode,
            &reached_map,
            &val_prov_map,
            &is_external,
        ) {
            eff_non_rc_raw_alloc = true;
            debug_reason = Some(format!("dealloc field audit failed: {err}"));
        }
    }
    if !byte_buf_retyped && !retype_fields.is_empty() {
        if let Err(err) = audit_isolated_raw_fields(
            &retype_fields,
            table,
            funcs,
            mode,
            &reached_map,
            &val_prov_map,
            &is_external,
        ) {
            byte_buf_retyped = true;
            if debug_reason.is_none() {
                debug_reason = Some(format!("retype field audit failed: {err}"));
            }
        }
    }

    TierAIsolation {
        non_rc_raw_alloc_reachable: eff_non_rc_raw_alloc,
        byte_buf_retyped_on_tier_a: byte_buf_retyped,
        debug_reason,
    }
}

/// Resolves the `(peeled_struct_ty, field_idx)` targeted by the final `Proj::Field` of a
/// `BorrowView`/`RawView`, if any (and not preceded by a `Proj::Downcast` on the same struct).
pub fn view_final_struct_field(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> Option<(TypeId, u32)> {
    let mut cur_ty = func.root_ty(*root)?;
    let mut last_field = None;
    let mut downcast = false;
    for proj in path {
        last_field = None;
        match proj {
            Proj::Deref => {
                downcast = false;
                cur_ty = value::pointee_of(table, cur_ty)?;
            }
            Proj::Field { field, ty } => {
                if !downcast {
                    last_field = Some((table.peeled(cur_ty), *field));
                }
                downcast = false;
                cur_ty = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                downcast = false;
                cur_ty = match value::kind(table, cur_ty) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
            }
            Proj::Subslice { .. } => {
                downcast = false;
            }
            Proj::Downcast { .. } => {
                downcast = true;
            }
        }
    }
    last_field
}

/// Post-SSA defense-in-depth filter for `smi_u32_fields`: removes any `(struct_ty, field)` whose
/// `BorrowView`/`RawView` in any live SSA `Func` ever escapes to a use other than direct
/// `OpKind::Deref` / `OpKind::StoreThrough { ptr, .. }` / no-op `OpKind::Drop`.
pub fn filter_smi_u32_fields_post_ssa(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    candidates: &BTreeSet<(TypeId, u32)>,
) -> BTreeSet<(TypeId, u32)> {
    if candidates.is_empty() {
        return BTreeSet::new();
    }
    let work: Vec<(&Func, &TypeTable)> = funcs
        .iter()
        .filter_map(|(name, res)| {
            let func = res.as_ref().ok()?;
            let interns = table.get(name)?.jir.interns()?;
            Some((func, &interns.types))
        })
        .collect();
    if work.is_empty() {
        return candidates.clone();
    }
    let n_chunks = (crate::par::num_threads() * 4).clamp(1, work.len().max(1));
    let chunk_size = work.len().div_ceil(n_chunks);
    let chunks: Vec<std::ops::Range<usize>> = (0..work.len())
        .step_by(chunk_size)
        .map(|start| start..(start + chunk_size).min(work.len()))
        .collect();
    let work_ref = &work;
    let disqualified: Vec<Vec<(TypeId, u32)>> = crate::par::map(&chunks, |range| {
        let mut dropped = Vec::new();
        for &(func, types) in &work_ref[range.clone()] {
            let mut field_views: Vec<Option<(TypeId, u32)>> = Vec::new();
            for block in &func.blocks {
                for op in block.all_ops() {
                    let (
                        Some(res_v),
                        OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. },
                    ) = (op.result, &op.kind)
                    else {
                        continue;
                    };
                    if let Some(pair) = view_final_struct_field(func, types, root, path) {
                        if candidates.contains(&pair) {
                            if field_views.is_empty() {
                                field_views.resize(func.values.len(), None);
                            }
                            field_views[res_v.0 as usize] = Some(pair);
                        }
                    }
                }
            }
            if field_views.is_empty() {
                continue;
            }
            for block in &func.blocks {
                block.term.for_each_use(|u| {
                    if let Some(pair) = field_views[u.0 as usize] {
                        dropped.push(pair);
                    }
                });
                for op in block.all_ops() {
                    op.kind.for_each_use(|u| {
                        let Some(pair) = field_views[u.0 as usize] else {
                            return;
                        };
                        let ok = match &op.kind {
                            OpKind::Deref(ptr) => *ptr == u,
                            OpKind::StoreThrough { ptr, v } => *ptr == u && *v != u,
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            } => true,
                            _ => false,
                        };
                        if !ok {
                            dropped.push(pair);
                        }
                    });
                }
            }
        }
        dropped
    });
    let mut surviving = candidates.clone();
    for list in disqualified {
        for pair in list {
            surviving.remove(&pair);
        }
    }
    surviving
}

fn is_raw_alloc_shim_name(name: &str) -> bool {
    (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
        || name.contains("__rust_dealloc")
        || name.contains("__rust_realloc")
}

fn is_rc_or_sync_item(item: &LinkItem) -> bool {
    let dp = item.debug_path.as_str();
    dp.starts_with("alloc::rc::")
        || dp.starts_with("alloc::sync::")
        || item.name.as_str().starts_with("alloc$rc$")
        || item.name.as_str().starts_with("alloc$sync$")
}

fn is_global_alloc_impl_item(item: &LinkItem) -> bool {
    let dp = item.debug_path.as_str();
    dp.starts_with("alloc::alloc::") || item.name.as_str().starts_with("alloc$alloc$")
}

fn is_global_alloc_impl_item_opt(item: Option<&LinkItem>) -> bool {
    item.is_some_and(is_global_alloc_impl_item)
}

fn is_typed_heap_hook_item(item: Option<&LinkItem>) -> bool {
    let Some(item) = item else {
        return false;
    };
    if matches!(
        item.jir.body.as_ref().map(|b| b.semantic),
        Some(BodySemantic::Standard(op)) if op.is_typed_heap()
    ) {
        return true;
    }
    let name = item.name.as_str();
    let dp = item.debug_path.as_str();
    name.contains("rcgjs_typed_alloc")
        || name.contains("rcgjs_typed_realloc")
        || name.contains("rcgjs_typed_dealloc")
        || name.contains("rcgjs_box_new")
        || dp.contains("rcgjs_typed_alloc")
        || dp.contains("rcgjs_typed_realloc")
        || dp.contains("rcgjs_typed_dealloc")
        || dp.contains("rcgjs_box_new")
}

fn is_fast_str_hook_item(item: Option<&LinkItem>) -> bool {
    let Some(item) = item else {
        return false;
    };
    matches!(
        item.jir.body.as_ref().map(|b| b.semantic),
        Some(BodySemantic::Standard(op)) if op.is_fast_str_op()
    )
}

fn is_native_string_hook_item(item: Option<&LinkItem>) -> bool {
    let Some(item) = item else {
        return false;
    };
    if matches!(
        item.jir.body.as_ref().map(|b| b.semantic),
        Some(BodySemantic::Standard(op)) if op.is_native_string()
    ) {
        return true;
    }
    let name = item.name.as_str();
    let dp = item.debug_path.as_str();
    let matches_any = |s: &str| {
        s.contains("rcgjs_str_new")
            || s.contains("rcgjs_str_with_capacity")
            || s.contains("rcgjs_str_from_str")
            || s.contains("rcgjs_str_as_str")
            || s.contains("rcgjs_str_len")
            || s.contains("rcgjs_str_capacity")
            || s.contains("rcgjs_str_push")
            || s.contains("rcgjs_str_clear")
            || s.contains("rcgjs_str_truncate_unchecked")
            || s.contains("rcgjs_str_reserve")
            || s.contains("rcgjs_str_shrink_to")
            || s.contains("rcgjs_str_from_vec_unchecked")
            || s.contains("rcgjs_str_into_bytes")
            || s.contains("rcgjs_str_replace_slice")
            || s.contains("rcgjs_str_extend_within")
            || s.contains("rcgjs_str_clone_from")
            || s.contains("rcgjs_str_to_ascii_")
            || s.contains("rcgjs_str_repeat")
    };
    matches_any(name) || matches_any(dp)
}

fn is_string_ty(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(table.peeled(ty))
        .is_some_and(|d| d.meta.candidate == RepresentationCandidate::String)
}

/// Whether `ty` is *directly* `alloc::string::String` without peeling `#[repr(transparent)]`
/// wrappers (`MaybeUninit<String>`, `ManuallyDrop<String>`, newtype structs). Used when
/// detecting direct `.vec` field access, `String` aggregate construction, or `String` drop glue
/// so wrapper operations (like `MaybeUninit::<String>::write`) do not falsely block native String.
fn is_direct_string_ty(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(ty)
        .is_some_and(|d| d.meta.candidate == RepresentationCandidate::String)
}

pub fn is_string_drop_glue(item: Option<&LinkItem>) -> bool {
    let Some(item) = item else {
        return false;
    };
    match item.jir.body.as_ref().map(|b| b.semantic) {
        Some(BodySemantic::Standard(
            rcgjs_object::jir::semantic::StandardOperation::StringDrop,
        )) => true,
        Some(BodySemantic::DropGlue(ty)) => item
            .jir
            .interns()
            .is_some_and(|interns| is_direct_string_ty(&interns.types, ty)),
        _ => false,
    }
}

/// Walks a place projection path from `root`, invoking `on_field(container_ty, field_idx)` at
/// each [`Proj::Field`] step. Returns `(final_ty, stopped_early)`.
fn walk_place_fields(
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

fn place_ty_and_forbidden_field_proj(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
    is_forbidden: impl Fn(TypeId, u32) -> bool,
) -> (Option<TypeId>, bool) {
    walk_place_fields(func, table, root, path, |cur, field| {
        if is_forbidden(cur, field) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })
}

/// Whether `ty` contains a type matching `pred` directly by value (not behind a reference or raw pointer).
fn ty_contains_by_value(
    table: &TypeTable,
    ty: TypeId,
    pred: fn(&TypeTable, TypeId) -> bool,
) -> bool {
    let mut found = false;
    table.visit_types(
        ty,
        rcgjs_object::jir::types::TypeWalk::ByValue,
        &mut |cur| {
            if !found && pred(table, table.peeled(cur)) {
                found = true;
            }
        },
    );
    found
}

/// Peels pointer/ref/single-field-wrapper layers (`&T`, `&mut T`, `*const T`, `*mut T`,
/// `Box<T>`, `Unique<T>`, `NonNull<T>`, `Pin<P>`) down to the pointee `T`. Returns `None` if
/// `ty` is not a reference, raw pointer, or single-field wrapper around one (e.g. `usize` in
/// `NonNull::dangling()`).
fn peel_ptr_pointee(table: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..8 {
        let peeled = table.peeled(ty);
        match table.get(peeled).map(|d| &d.kind)? {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                return Some(table.peeled(*pointee));
            }
            TypeKind::Adt { variants, .. } => {
                if variants.len() != 1 {
                    return None;
                }
                let variant = variants.first()?;
                let mut non_zst = variant.fields.iter().filter(|f| !table.is_zst(f.ty));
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

/// Whether transmuting `from -> to` could observe or forge the private layout of a container type
/// matching `pred`.
fn transmute_exposes_layout(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
    pred: fn(&TypeTable, TypeId) -> bool,
) -> bool {
    let f = table.peeled(from);
    let t = table.peeled(to);
    if f == t {
        return false;
    }
    if ty_contains_by_value(table, f, pred) || ty_contains_by_value(table, t, pred) {
        return true;
    }
    // Check pointer/ref transmute between `&C`/`*const C` and a different concrete non-ZST
    // pointee. Integer <-> pointer transmutes (e.g. `NonNull::<C>::dangling()`) have `None` on
    // the integer side and do not expose `C`'s private fields.
    let pt_f = peel_ptr_pointee(table, f);
    let pt_t = peel_ptr_pointee(table, t);
    match (pt_f, pt_t) {
        (Some(a), Some(b)) if a != b => {
            let a_hit = pred(table, a);
            let b_hit = pred(table, b);
            (a_hit && !table.is_zst(b)) || (b_hit && !table.is_zst(a))
        }
        _ => false,
    }
}

fn const_is_zero_vec_string(tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Unit => true,
        ConstTree::Scalar { bits, .. } => *bits == 0,
        ConstTree::Address(_) => true,
        ConstTree::Aggregate(fields) => fields.iter().all(const_is_zero_vec_string),
        _ => false,
    }
}

fn const_has_nonempty_container(
    table: &TypeTable,
    tree: &ConstTree,
    ty: TypeId,
    pred: fn(&TypeTable, TypeId) -> bool,
) -> bool {
    let peeled = table.peeled(ty);
    if pred(table, peeled) {
        return !const_is_zero_vec_string(tree);
    }
    match (tree, table.get(peeled).map(|d| &d.kind)) {
        (ConstTree::Aggregate(fields), Some(TypeKind::Adt { variants, .. })) => {
            variants.first().is_some_and(|v| {
                fields
                    .iter()
                    .zip(&v.fields)
                    .any(|(f, fd)| const_has_nonempty_container(table, f, fd.ty, pred))
            })
        }
        (ConstTree::Aggregate(fields), Some(TypeKind::Tuple(elems))) => fields
            .iter()
            .zip(elems)
            .any(|(f, et)| const_has_nonempty_container(table, f, *et, pred)),
        (ConstTree::Aggregate(fields), Some(TypeKind::Array { element, .. })) => fields
            .iter()
            .any(|f| const_has_nonempty_container(table, f, *element, pred)),
        (ConstTree::Variant { variant, fields }, Some(TypeKind::Adt { variants, .. })) => {
            variants.get(*variant as usize).is_some_and(|v| {
                fields
                    .iter()
                    .zip(&v.fields)
                    .any(|(f, fd)| const_has_nonempty_container(table, f, fd.ty, pred))
            })
        }
        (
            ConstTree::Reference(inner),
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }),
        ) => const_has_nonempty_container(table, inner, *pointee, pred),
        _ => false,
    }
}

fn func_uses_container_internals(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    is_direct: fn(&TypeTable, TypeId) -> bool,
    is_peeled: fn(&TypeTable, TypeId) -> bool,
    is_forbidden_field: impl Fn(TypeId, u32) -> bool,
) -> bool {
    for b_id in reachable_blocks(func, table) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Field { base, field, .. } | OpKind::SetField { base, field, .. } => {
                    if func
                        .ty(*base)
                        .is_some_and(|ty| is_forbidden_field(ty, *field))
                    {
                        return true;
                    }
                }
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                    if place_ty_and_forbidden_field_proj(
                        func,
                        table,
                        root,
                        path,
                        &is_forbidden_field,
                    )
                    .1
                    {
                        return true;
                    }
                }
                OpKind::Aggregate { ty, .. } => {
                    if is_direct(table, *ty) {
                        return true;
                    }
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    from,
                    to,
                    ..
                } => {
                    if transmute_exposes_layout(table, *from, *to, is_peeled) {
                        return true;
                    }
                }
                OpKind::Intrinsic { name, types, .. } => {
                    if matches!(
                        interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) {
                        if let [from, to] = types.as_slice() {
                            if transmute_exposes_layout(table, *from, *to, is_peeled) {
                                return true;
                            }
                        } else {
                            for &t in types {
                                if ty_contains_by_value(table, t, is_peeled) {
                                    return true;
                                }
                            }
                        }
                    }
                }
                OpKind::Const(tree) => {
                    if let Some(res) = op.result {
                        if let Some(ty) = func.ty(res) {
                            if const_has_nonempty_container(table, tree, ty, is_peeled) {
                                return true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Whether `OpKind::Drop { root, path, .. }` drops a native `String` directly or drops its
/// rustc-elaborated `.vec` field (both are no-ops under universal native `{ s, cap }` `String`).
pub fn drop_targets_native_string(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> bool {
    let (ty, crosses_string_field) =
        place_ty_and_forbidden_field_proj(func, table, root, path, |cur, _| {
            is_direct_string_ty(table, cur)
        });
    crosses_string_field || ty.is_some_and(|t| is_direct_string_ty(table, t))
}

/// Returns `true` if `func` directly accesses `String`'s private `.vec` field, constructs a
/// `String` aggregate literal, transmutes a type mentioning `String`, or embeds a non-empty
/// constant `String`.
fn func_uses_string_internals(func: &Func, table: &TypeTable, interns: &Interns) -> bool {
    func_uses_container_internals(
        func,
        table,
        interns,
        is_direct_string_ty,
        is_string_ty,
        |cur, _| is_direct_string_ty(table, cur),
    )
}

fn is_native_vec_hook_item(item: Option<&LinkItem>) -> bool {
    let Some(item) = item else {
        return false;
    };
    if matches!(
        item.jir.body.as_ref().map(|b| b.semantic),
        Some(BodySemantic::Standard(op)) if op.is_native_vec()
    ) {
        return true;
    }
    let name = item.name.as_str();
    let dp = item.debug_path.as_str();
    let matches_any = |s: &str| {
        s.contains("rcgjs_vec_new")
            || s.contains("rcgjs_vec_with_capacity")
            || s.contains("rcgjs_vec_from_elem_zeroed")
            || s.contains("rcgjs_vec_from_array")
            || s.contains("rcgjs_vec_from_raw_parts")
            || s.contains("rcgjs_vec_capacity")
            || s.contains("rcgjs_vec_as_ptr")
            || s.contains("rcgjs_vec_as_mut_ptr")
            || s.contains("rcgjs_vec_as_slice")
            || s.contains("rcgjs_vec_as_mut_slice")
            || s.contains("rcgjs_vec_reserve")
            || s.contains("rcgjs_vec_try_reserve")
            || s.contains("rcgjs_vec_shrink_to")
            || s.contains("rcgjs_vec_try_shrink_to")
            || s.contains("rcgjs_vec_grow_one")
            || s.contains("rcgjs_vec_push")
            || s.contains("rcgjs_vec_pop")
            || s.contains("rcgjs_vec_into_boxed_slice")
    };
    matches_any(name) || matches_any(dp)
}

/// Whether `callee` is a dead fallback body (typed-heap/native-string/native-vec hook or
/// `String` drop glue) that will never execute under `heap`.
pub fn is_dead_native_hook_item(heap: &HeapPlan, callee: &LinkItem) -> bool {
    (heap.typed_heap_enabled && is_typed_heap_hook_item(Some(callee)))
        || (heap.native_string_enabled
            && (is_native_string_hook_item(Some(callee)) || is_string_drop_glue(Some(callee))))
        || (heap.native_vec_enabled
            && (is_native_vec_hook_item(Some(callee))
                || is_noop_global_vec_drop_glue(
                    Some(callee),
                    heap.native_string_enabled,
                    heap.native_vec_enabled,
                )))
}

/// If `item` is `DropGlue(Vec<T, Global>)` under `heap.native_vec_enabled`, returns `Some(T)` so
/// callers can follow only `DropGlue(T)` instead of the dead `RawVec::deallocate` fallback body.
pub fn native_vec_drop_glue_elem(heap: &HeapPlan, item: &LinkItem) -> Option<TypeId> {
    if !heap.native_vec_enabled || !is_global_vec_drop_glue(Some(item)) {
        return None;
    }
    let BodySemantic::DropGlue(ty) = item.jir.body.as_ref()?.semantic else {
        return None;
    };
    let table = &item.jir.interns()?.types;
    let TypeKind::Adt { args, .. } = &table.get(table.peeled(ty))?.kind else {
        return None;
    };
    args.first().copied()
}

/// Whether `ty` (after peeling transparent wrappers) is `alloc::vec::Vec<T, Global>`.
pub fn is_global_vec_ty(table: &TypeTable, ty: TypeId) -> bool {
    table.get(table.peeled(ty)).is_some_and(|d| {
        d.meta.candidate == RepresentationCandidate::Vec
            && d.meta.allocator == AllocatorIdentity::Global
    })
}

/// Whether `ty` is *directly* `alloc::vec::Vec<T, Global>` without peeling transparent wrappers.
pub fn is_direct_global_vec_ty(table: &TypeTable, ty: TypeId) -> bool {
    table.get(ty).is_some_and(|d| {
        d.meta.candidate == RepresentationCandidate::Vec
            && d.meta.allocator == AllocatorIdentity::Global
    })
}

/// Extracts the element `TypeId` `T` of a `Vec<T, Global>` (peeling transparent wrappers).
pub fn global_vec_elem_ty(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.meta.candidate != RepresentationCandidate::Vec
        || desc.meta.allocator != AllocatorIdentity::Global
    {
        return None;
    }
    match &desc.kind {
        TypeKind::Adt { args, .. } => args.first().copied(),
        _ => None,
    }
}

/// Whether `desc` is an `UnsafeCell` / `SyncUnsafeCell` interior-mutability wrapper (or a
/// synthetic/malformed transparent struct descriptor lacking variant metadata).
pub fn is_unsafe_cell_descriptor(desc: &TypeDescriptor, interns: &Interns) -> bool {
    if desc
        .name
        .and_then(|s| interns.str(s))
        .is_some_and(|n| n.contains("UnsafeCell"))
    {
        return true;
    }
    if let TypeKind::Adt {
        form: NominalForm::Struct,
        variants,
        ..
    } = &desc.kind
    {
        if variants.is_empty() {
            return true;
        }
        if variants
            .iter()
            .any(|v| matches!(interns.str(v.name), Some("UnsafeCell" | "SyncUnsafeCell")))
        {
            return true;
        }
    }
    false
}

/// ES2018 TypedArray kind tag (`0..8`) and element byte size `(kind, bytes)` for an element type
/// `ty` after safely peeling transparent newtypes and `TypeKind::Pattern` wrappers.
///
/// Enforces fail-closed invariants at every peeling step (rejecting host/boundary/candidate types,
/// transparent unions such as `MaybeUninit`, `UnsafeCell`, ZSTs, unsized types, and drop types)
/// and requires `outer.layout.size == Some(bytes) && outer.layout.align == Some(bytes)` so linear
/// TypedArray storage stays byte-exact for `copy_nonoverlapping`, `from_raw_parts`, `as_ptr`,
/// `TypedRealloc`, and zero-Proxy byte views.
pub fn peeled_typed_array_kind(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<(u8, u64)> {
    let outer = table.get(ty)?;
    let mut cur = ty;
    let mut leaf = None;
    for _ in 0..16 {
        let desc = table.get(cur)?;
        if desc.meta.boundary != PinnedBoundary::None
            || desc.meta.boundary_kind != BoundaryKind::None
            || desc.meta.candidate.is_special_repr()
            || desc.js.crosses_transparent_union
            || desc.layout.zst
            || !desc.layout.sized
            || desc.layout.needs_drop
            || desc.layout.has_own_drop
            || matches!(
                desc.kind,
                TypeKind::Adt {
                    form: NominalForm::Union,
                    ..
                }
            )
            || is_unsafe_cell_descriptor(desc, interns)
        {
            return None;
        }
        if let Some(inner) = desc.js.transparent {
            if inner.ty == cur {
                return None;
            }
            cur = inner.ty;
            continue;
        }
        if let TypeKind::Pattern(base) = desc.kind {
            if base == cur {
                return None;
            }
            cur = base;
            continue;
        }
        leaf = Some(desc);
        break;
    }
    let desc = leaf?;
    let (kind, bytes) = match (&desc.kind, desc.js.enum_repr) {
        (
            TypeKind::Integer {
                signed: false,
                bits: 8,
            },
            _,
        ) => (0u8, 1u64),
        (
            TypeKind::Integer {
                signed: true,
                bits: 8,
            },
            _,
        ) => (1u8, 1u64),
        (
            TypeKind::Integer {
                signed: false,
                bits: 16,
            },
            _,
        ) => (2u8, 2u64),
        (
            TypeKind::Integer {
                signed: true,
                bits: 16,
            },
            _,
        ) => (3u8, 2u64),
        (
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            _,
        ) => (4u8, 4u64),
        (
            TypeKind::Integer {
                signed: true,
                bits: 32,
            },
            _,
        ) => (5u8, 4u64),
        (TypeKind::Float { bits: 32 }, _) => (6u8, 4u64),
        (TypeKind::Float { bits: 64 }, _) => (7u8, 8u64),
        (TypeKind::Char, _) => (4u8, 4u64),
        (
            TypeKind::Adt {
                form: NominalForm::Enum,
                ..
            },
            Some(EnumRepr::Number { bits, signed }),
        ) => match (bits, signed) {
            (8, false) => (0u8, 1u64),
            (8, true) => (1u8, 1u64),
            (16, false) => (2u8, 2u64),
            (16, true) => (3u8, 2u64),
            (32, false) => (4u8, 4u64),
            (32, true) => (5u8, 4u64),
            _ => return None,
        },
        (
            TypeKind::Adt {
                form: NominalForm::Enum,
                variants,
                ..
            },
            Some(EnumRepr::IntTag { fieldless: true }),
        ) => match desc.layout.size {
            Some(1) if variants.len() <= u8::MAX as usize + 1 => (0u8, 1u64),
            Some(2) if variants.len() <= u16::MAX as usize + 1 => (2u8, 2u64),
            Some(4) if variants.len() <= u32::MAX as usize => (4u8, 4u64),
            _ => return None,
        },
        _ => return None,
    };
    if outer.layout.size == Some(bytes) && outer.layout.align == Some(bytes) {
        Some((kind, bytes))
    } else {
        None
    }
}

/// Whether all-zero bytes for TypedArray-eligible `elem` lowers to JavaScript numeric `+0`
/// (always true for ints/floats/`char`; for `EnumRepr::Number`/`IntTag`, true only when the
/// all-zero variant's JS value is numeric `0`).
pub fn ta_zero_is_numeric_zero(table: &TypeTable, interns: &Interns, elem: TypeId) -> bool {
    match value::zero_value_for_heap(table, interns, elem, false, false) {
        Some(rcgjs_object::jsast::Expr::Num(n)) => n == 0.0 && n.is_sign_positive(),
        Some(rcgjs_object::jsast::Expr::RawNum(s)) => s == "0",
        _ => false,
    }
}

/// ES2018 TypedArray kind tag (`0..8`) for a universal flat `Vec<T, Global>` element `T`.
/// Safely peels transparent newtypes, `TypeKind::Pattern`, `char`, `EnumRepr::Number`, and
/// fieldless `EnumRepr::IntTag` while keeping host-handle wrappers, `MaybeUninit`, `UnsafeCell`,
/// drop types, and misaligned wrappers on plain JS `Array`s.
pub fn native_vec_ta_kind(table: &TypeTable, interns: &Interns, elem: TypeId) -> Option<u8> {
    peeled_typed_array_kind(table, interns, elem).map(|(k, _)| k)
}

/// Conservative check whether dropping `ty` can execute any observable drop effect when
/// `native_string_enabled` / `native_vec_enabled` (with `!non_rc_raw_alloc_reachable`) hold.
/// Recurses ONLY into built-in structural types (`Vec<T, Global>`, `String`, tuples, arrays,
/// slices) known to have no user custom `Drop` implementation.
pub fn ty_effectively_needs_drop(
    table: &TypeTable,
    ty: TypeId,
    native_string: bool,
    native_vec_no_raw: bool,
) -> bool {
    fn go(
        table: &TypeTable,
        ty: TypeId,
        native_string: bool,
        native_vec_no_raw: bool,
        seen: &mut BTreeSet<TypeId>,
    ) -> bool {
        // Inspect the unpeeled descriptor first: single-field newtype erasure (e.g. `Box<T>`,
        // `Rc<T>`, `Arc<T>`, or user `#[repr(transparent)]` wrappers with `impl Drop` or ZST
        // drop fields) peels to an inner pointer/scalar with `needs_drop == false`, even though
        // dropping the wrapper itself executes real drop glue.
        let Some(desc) = table.get(ty) else {
            return true;
        };
        if !desc.layout.needs_drop {
            return false;
        }
        if !seen.insert(ty) {
            return true;
        }
        if native_string && desc.meta.candidate == RepresentationCandidate::String {
            return false;
        }
        if native_vec_no_raw
            && desc.meta.candidate == RepresentationCandidate::Vec
            && desc.meta.allocator == AllocatorIdentity::Global
        {
            return match &desc.kind {
                TypeKind::Adt { args, .. } => args
                    .first()
                    .is_none_or(|&elem| go(table, elem, native_string, native_vec_no_raw, seen)),
                _ => true,
            };
        }
        if desc.layout.has_own_drop {
            return true;
        }
        match &desc.kind {
            TypeKind::Tuple(elems) => elems
                .iter()
                .any(|&e| go(table, e, native_string, native_vec_no_raw, seen)),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                go(table, *element, native_string, native_vec_no_raw, seen)
            }
            // Transparent / newtype-erased structs without their own `Drop` impl only run
            // structural drop on their fields (check ALL fields, including ZST fields that may
            // implement `Drop`).
            TypeKind::Adt {
                form: NominalForm::Struct,
                variants,
                ..
            } if desc.js.transparent.is_some() => match variants.as_slice() {
                [variant] => variant
                    .fields
                    .iter()
                    .any(|f| go(table, f.ty, native_string, native_vec_no_raw, seen)),
                _ => true,
            },
            _ => true,
        }
    }
    let mut seen = BTreeSet::new();
    go(table, ty, native_string, native_vec_no_raw, &mut seen)
}

pub fn is_global_vec_drop_glue(item: Option<&LinkItem>) -> bool {
    let Some(item) = item else {
        return false;
    };
    match item.jir.body.as_ref().map(|b| b.semantic) {
        Some(BodySemantic::DropGlue(ty)) => item
            .jir
            .interns()
            .is_some_and(|interns| is_direct_global_vec_ty(&interns.types, ty)),
        _ => false,
    }
}

/// Whether `item` is `DropGlue(Vec<T, Global>)` whose element drop is a provable no-op.
pub fn is_noop_global_vec_drop_glue(
    item: Option<&LinkItem>,
    native_string: bool,
    native_vec_no_raw: bool,
) -> bool {
    let Some(item) = item else {
        return false;
    };
    match item.jir.body.as_ref().map(|b| b.semantic) {
        Some(BodySemantic::DropGlue(ty)) => item.jir.interns().is_some_and(|interns| {
            is_direct_global_vec_ty(&interns.types, ty)
                && !ty_effectively_needs_drop(&interns.types, ty, native_string, native_vec_no_raw)
        }),
        _ => false,
    }
}

fn is_raw_vec_drop_glue(item: Option<&LinkItem>) -> bool {
    let Some(item) = item else {
        return false;
    };
    if !matches!(
        item.jir.body.as_ref().map(|b| b.semantic),
        Some(BodySemantic::DropGlue(_))
    ) {
        return false;
    }
    item.debug_path.contains("raw_vec::RawVec") || item.name.as_str().contains("raw_vec$RawVec")
}

pub fn is_vec_len_field(table: &TypeTable, interns: &Interns, ty: TypeId, field: u32) -> bool {
    table
        .field(ty, None, field)
        .is_some_and(|f| matches!(f.key, FieldKey::Name(id) if interns.str(id) == Some("len")))
}

/// Whether `OpKind::Drop` is a complete no-op under `native_vec_enabled` (either dropping `.buf`
/// on `Vec<T, Global>` or dropping a `Vec<T, Global>` whose element `T` effectively needs no drop).
pub fn drop_targets_noop_native_vec(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    root: &Root,
    path: &[Proj],
    native_string: bool,
    native_vec_no_raw: bool,
) -> bool {
    let (ty, crosses_vec_buf) =
        place_ty_and_forbidden_field_proj(func, table, root, path, |cur, field| {
            is_direct_global_vec_ty(table, cur) && !is_vec_len_field(table, interns, cur, field)
        });
    if crosses_vec_buf {
        return true;
    }
    ty.is_some_and(|t| {
        is_direct_global_vec_ty(table, t)
            && !ty_effectively_needs_drop(table, t, native_string, native_vec_no_raw)
    })
}

fn func_uses_vec_internals(func: &Func, table: &TypeTable, interns: &Interns) -> bool {
    func_uses_container_internals(
        func,
        table,
        interns,
        is_direct_global_vec_ty,
        is_global_vec_ty,
        |cur, field| {
            is_direct_global_vec_ty(table, cur) && !is_vec_len_field(table, interns, cur, field)
        },
    )
}

fn arr_global_vec_ty(table: &TypeTable, interns: &Interns, ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let elem = global_vec_elem_ty(table, peeled)?;
    let elem_desc = table.get(elem)?;
    if elem_desc.layout.zst || native_vec_ta_kind(table, interns, elem).is_some() {
        return None;
    }
    Some(peeled)
}

fn collect_embedded_arr_vecs(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    out: &mut BTreeSet<TypeId>,
) {
    table.visit_types(
        ty,
        rcgjs_object::jir::types::TypeWalk::ThroughPointers,
        &mut |cur| {
            if let Some(vec_ty) = arr_global_vec_ty(table, interns, cur) {
                out.insert(vec_ty);
            }
        },
    );
}

fn native_vec_call_vec_ty(
    func: &Func,
    table: &TypeTable,
    op_result: Option<ValueId>,
    std_op: rcgjs_object::jir::semantic::StandardOperation,
    args: &[ValueId],
) -> Option<TypeId> {
    use rcgjs_object::jir::semantic::StandardOperation as SO;
    match std_op {
        SO::NativeVecNew
        | SO::NativeVecWithCapacity
        | SO::NativeVecFromElemZeroed
        | SO::NativeVecFromArray
        | SO::NativeVecFromRawParts => func.ty(op_result?),
        SO::NativeVecIntoBoxedSlice => func.ty(*args.first()?),
        _ => {
            let arg_ty = func.ty(*args.first()?)?;
            value::pointee_of(table, arg_ty)
        }
    }
}

fn record_place_arr_vec_field_crossings(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    root: &Root,
    path: &[Proj],
    disqualified: &mut BTreeSet<TypeId>,
) {
    walk_place_fields(func, table, root, path, |cur, _| {
        if is_direct_global_vec_ty(table, cur) {
            if let Some(vec_ty) = arr_global_vec_ty(table, interns, cur) {
                disqualified.insert(vec_ty);
            }
        }
        ControlFlow::Continue(())
    });
}

fn scan_func_for_packed_arr_vecs(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    candidates: &mut BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    use rcgjs_object::jir::semantic::StandardOperation as SO;

    for b_id in reachable_blocks(func, table) {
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
                    if let CallSemantic::Standard(std_op) = semantic {
                        if std_op.is_native_vec() {
                            if let Some(vec_ty) =
                                native_vec_call_vec_ty(func, table, op.result, *std_op, args)
                            {
                                if let Some(peeled_vec) = arr_global_vec_ty(table, interns, vec_ty)
                                {
                                    candidates.insert(peeled_vec);
                                    if matches!(
                                        std_op,
                                        SO::NativeVecCapacity
                                            | SO::NativeVecFromRawParts
                                            | SO::NativeVecAsPtr
                                            | SO::NativeVecAsMutPtr
                                            | SO::NativeVecGrowOne
                                    ) {
                                        disqualified.insert(peeled_vec);
                                    }
                                }
                            }
                        }
                    }
                    if matches!(
                        callee,
                        Callee::Foreign { .. } | Callee::Runtime { sysroot: false, .. }
                    ) {
                        for &arg in args {
                            if let Some(ty) = func.ty(arg) {
                                collect_embedded_arr_vecs(table, interns, ty, disqualified);
                            }
                        }
                        if let Some(res) = op.result {
                            if let Some(ty) = func.ty(res) {
                                collect_embedded_arr_vecs(table, interns, ty, disqualified);
                            }
                        }
                    }
                }
                OpKind::SetField { base, .. } => {
                    if let Some(ty) = func.ty(*base) {
                        if is_direct_global_vec_ty(table, ty) {
                            if let Some(vec_ty) = arr_global_vec_ty(table, interns, ty) {
                                disqualified.insert(vec_ty);
                            }
                        }
                    }
                }
                OpKind::BorrowView {
                    root,
                    path,
                    mutable: true,
                }
                | OpKind::RawView { root, path, .. } => {
                    record_place_arr_vec_field_crossings(
                        func,
                        table,
                        interns,
                        root,
                        path,
                        disqualified,
                    );
                }
                OpKind::Const(_) => {
                    if let Some(res) = op.result {
                        if let Some(ty) = func.ty(res) {
                            collect_embedded_arr_vecs(table, interns, ty, disqualified);
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn vec_resize_is_ta(func: &Func, table: &TypeTable, interns: &Interns, args: &[ValueId]) -> bool {
    let Some(&v0) = args.first() else {
        return false;
    };
    let Some(arg_ty) = func.ty(v0) else {
        return false;
    };
    let Some(vec_ty) = value::pointee_of(table, arg_ty) else {
        return false;
    };
    let Some(elem_ty) = global_vec_elem_ty(table, vec_ty) else {
        return false;
    };
    table.get(elem_ty).is_some_and(|d| !d.layout.zst)
        && native_vec_ta_kind(table, interns, elem_ty).is_some()
}

fn jir_callees<'a>(func: &Func, interns: &'a Interns, mode: ReachMode) -> Vec<&'a str> {
    let skip_typed_heap_hooks = mode.typed_heap_enabled;
    let skip_fast_str_hooks = mode.skip_fast_str_hooks;
    let skip_native_string = mode.skip_native_string;
    let skip_native_vec = mode.skip_native_vec;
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
                    if matches!(
                        semantic,
                        CallSemantic::Standard(op)
                            if (skip_typed_heap_hooks && op.is_typed_heap())
                                || (skip_fast_str_hooks && op.is_fast_str_op())
                    ) {
                        continue;
                    }
                    if skip_native_string
                        && matches!(semantic, CallSemantic::Standard(op) if op.is_native_string())
                    {
                        continue;
                    }
                    if skip_native_vec
                        && matches!(
                            semantic,
                            CallSemantic::Standard(op)
                                if op.is_native_vec()
                                    || (*op
                                        == rcgjs_object::jir::semantic::StandardOperation::VecResize
                                        && vec_resize_is_ta(func, &interns.types, interns, args))
                        )
                    {
                        continue;
                    }
                    match callee {
                        Callee::Direct { link_name, .. } => {
                            if let Some(s) = interns.str(*link_name) {
                                out.push(s);
                            }
                        }
                        Callee::Foreign { symbol, .. } => {
                            if let Some(s) = interns.str(*symbol) {
                                out.push(s);
                            }
                        }
                        Callee::Intrinsic {
                            fallback: Some(d), ..
                        } => {
                            if let Some(s) = interns.str(d.link_name) {
                                out.push(s);
                            }
                        }
                        _ => {}
                    }
                }
                OpKind::Drop {
                    root,
                    path,
                    glue: DropGlue::Direct { link_name, .. },
                } => {
                    if skip_native_string
                        && drop_targets_native_string(func, &interns.types, root, path)
                    {
                        continue;
                    }
                    if skip_native_vec
                        && drop_targets_noop_native_vec(
                            func,
                            &interns.types,
                            interns,
                            root,
                            path,
                            skip_native_string,
                            skip_native_vec,
                        )
                    {
                        continue;
                    }
                    if let Some(s) = interns.str(*link_name) {
                        out.push(s);
                    }
                }
                OpKind::Intrinsic {
                    fallback: Some(d), ..
                } => {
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

#[derive(Default)]
struct BoxedSet {
    boxed_defs: BTreeSet<DefinitionId>,
    boxed_non_adt_keys: BTreeSet<NonAdtBoxKey>,
    all_non_adt_boxed: bool,
    all_adts_boxed: bool,
}

impl BoxedSet {
    fn any_boxed(&self) -> bool {
        self.all_adts_boxed
            || self.all_non_adt_boxed
            || !self.boxed_defs.is_empty()
            || !self.boxed_non_adt_keys.is_empty()
    }

    fn merge(&mut self, other: BoxedSet) {
        self.boxed_defs.extend(other.boxed_defs);
        self.boxed_non_adt_keys.extend(other.boxed_non_adt_keys);
        self.all_non_adt_boxed |= other.all_non_adt_boxed;
        self.all_adts_boxed |= other.all_adts_boxed;
    }

    fn record(&mut self, table: &TypeTable, ty: TypeId) {
        let peeled = table.peeled(ty);
        if !table.is_indirect(peeled)
            || !value::is_slot_pointee(table, peeled)
            || matches!(
                table.get(peeled).map(|d| &d.kind),
                Some(TypeKind::Array { .. })
            )
        {
            return;
        }
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt { def, .. }) => {
                self.boxed_defs.insert(*def);
            }
            Some(TypeKind::Dynamic { .. }) => {
                // Dynamic pointee itself doesn't name a concrete ADT; concrete sources are recorded
                // at the `CastKind::PointerCoercion` (unsize) site.
            }
            Some(_) => match non_adt_box_key(table, peeled) {
                Some(key) => {
                    self.boxed_non_adt_keys.insert(key);
                }
                None => {
                    self.all_non_adt_boxed = true;
                }
            },
            None => {
                self.all_adts_boxed = true;
                self.all_non_adt_boxed = true;
            }
        }
    }
}

/// Returns the set of `OpKind::Cast`/`OpKind::RawView` result `ValueId`s (from `&T`/`&mut T` to
/// `*const T`/`*mut T` with the exact same non-union indirect non-array non-DST pointee `T`) whose
/// every use in `func` only reads/writes the object in place (`copy`/`copy_nonoverlapping` with
/// count 1 as `src`, `typed_swap_nonoverlapping`, `read_via_copy`, `Deref`, or `StoreThrough`).
///
/// Under Tier A without non-RC raw allocs, those pointers can stay as the bare reference without
/// calling `__rt.box(o)` (avoiding `_boxes` WeakMap tracking for `T` across the entire program).
pub fn direct_ref_copy_one_casts(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> BTreeSet<ValueId> {
    let has_candidate = func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            op.result.is_some()
                && match &op.kind {
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                        ..
                    } => true,
                    OpKind::RawView {
                        root: Root::Value(_),
                        path,
                        ..
                    } => matches!(path.as_slice(), [Proj::Deref]),
                    _ => false,
                }
        })
    });
    if !has_candidate {
        return BTreeSet::new();
    }
    let n = func.values.len();
    let mut defs: Vec<Option<&OpKind>> = vec![None; n];
    let mut bad_uses: Vec<bool> = vec![false; n];
    let mut good_uses: Vec<u32> = vec![0; n];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                defs[res.0 as usize] = Some(&op.kind);
            }
        }
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Deref(ptr) => {
                    good_uses[ptr.0 as usize] += 1;
                }
                OpKind::StoreThrough { ptr, v } => {
                    good_uses[ptr.0 as usize] += 1;
                    bad_uses[v.0 as usize] = true;
                }
                OpKind::Intrinsic { name, args, .. } => match interns.str(*name) {
                    Some("copy_nonoverlapping" | "copy") if args.len() >= 3 => {
                        let count_is_one = matches!(
                            defs[args[2].0 as usize],
                            Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
                        );
                        if count_is_one {
                            good_uses[args[0].0 as usize] += 1;
                            for &other in &args[1..] {
                                bad_uses[other.0 as usize] = true;
                            }
                        } else {
                            for &u in args {
                                bad_uses[u.0 as usize] = true;
                            }
                        }
                    }
                    Some("typed_swap_nonoverlapping") if args.len() >= 2 => {
                        good_uses[args[0].0 as usize] += 1;
                        good_uses[args[1].0 as usize] += 1;
                        for &other in &args[2..] {
                            bad_uses[other.0 as usize] = true;
                        }
                    }
                    Some("read_via_copy") if !args.is_empty() => {
                        good_uses[args[0].0 as usize] += 1;
                        for &other in &args[1..] {
                            bad_uses[other.0 as usize] = true;
                        }
                    }
                    _ => {
                        op.kind.for_each_use(|u| {
                            bad_uses[u.0 as usize] = true;
                        });
                    }
                },
                _ => {
                    op.kind.for_each_use(|u| {
                        bad_uses[u.0 as usize] = true;
                    });
                }
            }
        }
        block.term.for_each_use(|u| {
            bad_uses[u.0 as usize] = true;
        });
    }

    let mut out = BTreeSet::new();
    for (idx, &count) in good_uses.iter().enumerate() {
        if count == 0 || bad_uses[idx] {
            continue;
        }
        let cand = ValueId(idx as u32);
        let (ref_val, from_ty, to_ty) = match defs[idx] {
            Some(OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion,
                v,
                from,
                to,
            }) => (*v, *from, *to),
            Some(OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            }) if matches!(path.as_slice(), [Proj::Deref]) => {
                let (Some(from), Some(to)) = (func.ty(*v), func.ty(cand)) else {
                    continue;
                };
                (*v, from, to)
            }
            _ => continue,
        };
        if func
            .values
            .get(cand)
            .is_none_or(|d| d.carrier != Carrier::Baseline)
            || func
                .values
                .get(ref_val)
                .is_none_or(|d| d.carrier != Carrier::Baseline)
        {
            continue;
        }
        let (Some(from_pt), Some(to_pt)) = (
            value::pointee_of(table, from_ty),
            value::pointee_of(table, to_ty),
        ) else {
            continue;
        };
        if value::is_raw(table, from_ty)
            || !value::is_raw(table, to_ty)
            || table.pointer_form(from_ty) != Some(rcgjs_object::jir::types::PointerForm::Thin)
        {
            continue;
        }
        if table
            .get(from_pt)
            .is_none_or(|d| d.js.crosses_transparent_union)
            || table
                .get(to_pt)
                .is_none_or(|d| d.js.crosses_transparent_union)
        {
            continue;
        }
        let peeled = table.peeled(from_pt);
        if peeled != table.peeled(to_pt)
            || !table.is_indirect(peeled)
            || !value::is_slot_pointee(table, peeled)
            || table.unsized_tail(peeled).is_some()
            || value::is_str(table, peeled)
            || matches!(
                table.get(peeled).map(|d| &d.kind),
                Some(
                    TypeKind::Array { .. }
                        | TypeKind::Adt {
                            form: rcgjs_object::jir::types::NominalForm::Union,
                            ..
                        }
                )
            )
        {
            continue;
        }
        out.insert(cand);
    }
    out
}

/// Peels pointer/wrapper layers (`&T`, `&mut T`, `*const T`, `*mut T`, `Box<T>`, `Unique<T>`,
/// `NonNull<T>`, `Pin<P>`) down to the underlying concrete pointee type `T`.
fn peel_unsize_pointee(table: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..8 {
        let peeled = table.peeled(ty);
        match table.get(peeled).map(|d| &d.kind)? {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                return Some(table.peeled(*pointee));
            }
            TypeKind::Adt { variants, .. } => {
                if variants.len() != 1 {
                    return Some(peeled);
                }
                let variant = variants.first()?;
                let mut non_zst = variant.fields.iter().filter(|f| !table.is_zst(f.ty));
                let first = non_zst.next()?;
                if non_zst.next().is_some() {
                    return Some(peeled);
                }
                ty = first.ty;
            }
            _ => return Some(peeled),
        }
    }
    None
}

fn target_is_dynamic(table: &TypeTable, ty: TypeId) -> bool {
    let Some(pointee) = peel_unsize_pointee(table, ty) else {
        return false;
    };
    if matches!(
        table.get(pointee).map(|d| &d.kind),
        Some(TypeKind::Dynamic { .. })
    ) {
        return true;
    }
    table.unsized_tail(pointee).is_some_and(|tail| {
        matches!(
            table.get(table.peeled(tail.ty)).map(|d| &d.kind),
            Some(TypeKind::Dynamic { .. })
        )
    })
}

/// Exact abstract mirror of `lower/js/place.rs::{walk_place, raw_view}` to determine whether an
/// `OpKind::RawView { root, path, .. }` can emit `__rt.box(...)` or `ref_to_raw(...)` on a bare
/// indirect object (requiring `_boxes` registration), as opposed to constructing a `{ buf, off }`
/// slot directly from a boxed cell, raw pointer, slice element, or non-transparent struct field.
fn raw_view_may_box(func: &Func, table: &TypeTable, root: &Root, path: &[Proj]) -> bool {
    let is_object_ty = |t: TypeId| {
        table.is_indirect(t) && value::is_slot_pointee(table, t) && table.unsized_tail(t).is_none()
    };
    let (mut ty, mut has_storage, mut object) = match root {
        Root::Cell(c) => {
            let Some(cell) = func.cells.get(*c) else {
                return true;
            };
            (cell.ty, cell.boxed, false)
        }
        Root::Value(v) => {
            let Some(t) = func.ty(*v) else {
                return true;
            };
            (t, false, is_object_ty(t))
        }
    };
    let mut variant: Option<u32> = None;
    let mut identity = false;
    let mut raw_identity = false;

    for proj in path {
        identity = false;
        raw_identity = false;
        object &= matches!(proj, Proj::Downcast { .. } | Proj::Field { .. });
        match proj {
            Proj::Downcast { variant: v } => {
                variant = Some(*v);
            }
            Proj::Deref => {
                let Some(pointee) = value::pointee_of(table, ty) else {
                    return true;
                };
                let shape = table.peeled(pointee);
                match value::kind(table, shape) {
                    Some(TypeKind::Dynamic { .. } | TypeKind::Slice(_) | TypeKind::Str) => {
                        identity = true;
                        has_storage = false;
                    }
                    _ if table.unsized_tail(shape).is_some() => {
                        identity = true;
                        raw_identity = value::is_raw(table, ty);
                        has_storage = false;
                    }
                    _ if value::is_slot(table, ty) => {
                        has_storage = true;
                    }
                    _ => {
                        object = is_object_ty(pointee);
                        has_storage = false;
                    }
                }
                ty = pointee;
                variant = None;
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let Some(desc) = table.field(ty, variant, *field) else {
                    return true;
                };
                let transparent =
                    matches!(desc.key, rcgjs_object::jir::types::FieldKey::Transparent);
                object &= transparent;
                if !transparent {
                    has_storage = table.get(*field_ty).is_some_and(|d| d.layout.sized);
                }
                ty = *field_ty;
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let element = match value::kind(table, ty) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return true,
                };
                has_storage = true;
                ty = element;
                variant = None;
            }
            Proj::Subslice { .. } => {
                // Conservative: fixed-size subslice patterns may yield an array place.
                has_storage = false;
                variant = None;
            }
        }
    }

    if value::is_str(table, ty) {
        return false;
    }
    if identity {
        if raw_identity {
            return false;
        }
        return table.unsized_tail(ty).is_some()
            || (value::is_slot_pointee(table, ty) && table.is_indirect(ty));
    }
    if !value::is_slot_pointee(table, ty) {
        return false;
    }
    object || (!has_storage && table.is_indirect(ty))
}

/// Returns `(zst_key, parent_ty)` when a `BorrowView` or `RawView` path projects a
/// non-transparent zero-sized field out of a bare indirect aggregate (`place.rs::step_field` emits
/// `__rt.box(container)` when that ZST field's pointer address may be observed).
fn zst_field_boxed_container(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> Option<(ZstKey, TypeId)> {
    let (mut ty, mut has_storage) = match root {
        Root::Cell(c) => {
            let cell = func.cells.get(*c)?;
            (cell.ty, cell.boxed)
        }
        Root::Value(v) => (func.ty(*v)?, false),
    };
    let mut variant: Option<u32> = None;

    for proj in path {
        match proj {
            Proj::Downcast { variant: v } => {
                variant = Some(*v);
            }
            Proj::Deref => {
                let pointee = value::pointee_of(table, ty)?;
                if table.is_zst(pointee) {
                    return None;
                }
                let shape = table.peeled(pointee);
                has_storage = match value::kind(table, shape) {
                    Some(TypeKind::Dynamic { .. } | TypeKind::Slice(_) | TypeKind::Str) => false,
                    _ if table.unsized_tail(shape).is_some() => false,
                    _ => value::is_slot(table, ty),
                };
                ty = pointee;
                variant = None;
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let desc = table.field(ty, variant, *field)?;
                let transparent =
                    matches!(desc.key, rcgjs_object::jir::types::FieldKey::Transparent);
                if table.is_zst(*field_ty) {
                    let parent_ty = table.peeled(ty);
                    let parent_size = table
                        .get(parent_ty)
                        .and_then(|d| d.layout.size)
                        .unwrap_or(0);
                    if !has_storage && parent_size > 0 && table.is_indirect(parent_ty) {
                        return Some((zst_key_of(table, *field_ty), parent_ty));
                    }
                    return None;
                }
                if !transparent {
                    has_storage = table.get(*field_ty).is_some_and(|d| d.layout.sized);
                }
                ty = *field_ty;
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let element = match value::kind(table, ty) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
                if table.is_zst(ty) || table.is_zst(element) {
                    return None;
                }
                has_storage = true;
                ty = element;
                variant = None;
            }
            Proj::Subslice { .. } => {
                if table.is_zst(ty) {
                    return None;
                }
                has_storage = false;
                variant = None;
            }
        }
    }
    None
}

/// Marks indirect aggregate containers along a `RawView` path whose non-transparent field or
/// element has a raw pointer taken (`&raw const (*e1).d` produces `{ $b: e1_obj, $o: "d" }`).
/// Subsequent whole-element writes to the container (`*e1 = ...`, `ptr::swap`, `ptr::copy`)
/// must overwrite `e1_obj` in place via `_put` rather than replacing `buf[off] = new_val`.
fn mark_raw_view_containers(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
    boxed: &mut BoxedSet,
) {
    let mut ty = match root {
        Root::Cell(c) => match func.cells.get(*c) {
            Some(cell) => cell.ty,
            None => return,
        },
        Root::Value(v) => match func.ty(*v) {
            Some(t) => t,
            None => return,
        },
    };
    let mut variant: Option<u32> = None;

    for proj in path {
        match proj {
            Proj::Downcast { variant: v } => {
                variant = Some(*v);
            }
            Proj::Deref => {
                let Some(pointee) = value::pointee_of(table, ty) else {
                    return;
                };
                ty = pointee;
                variant = None;
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let Some(desc) = table.field(ty, variant, *field) else {
                    return;
                };
                let transparent =
                    matches!(desc.key, rcgjs_object::jir::types::FieldKey::Transparent);
                if !transparent && table.is_indirect(ty) && value::is_slot_pointee(table, ty) {
                    boxed.record(table, ty);
                }
                ty = *field_ty;
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                if table.is_indirect(ty) && value::is_slot_pointee(table, ty) {
                    boxed.record(table, ty);
                }
                let element = match value::kind(table, ty) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return,
                };
                ty = element;
                variant = None;
            }
            Proj::Subslice { .. } => {
                variant = None;
            }
        }
    }
}

/// Lifetime-independent key for a ZST pointer pointee (e.g. `core::fmt::rt::Opaque` vs `()`),
/// allowing type-erased reference casts (`&T as *const Opaque`) to remain isolated from unrelated
/// ZST pointer operations (`*const () as usize` in `Arc::drop`).
fn zst_key_of(table: &TypeTable, ty: TypeId) -> ZstKey {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Tuple(elems)) if elems.is_empty() => ZstKey::Unit,
        Some(TypeKind::Adt { def, .. }) => ZstKey::Adt(*def),
        Some(TypeKind::Array { length: 0, .. }) => ZstKey::Array0,
        _ => ZstKey::Other,
    }
}

/// Lifetime-independent structural key for a direct non-ZST slot pointee type `F` (e.g. `i32`,
/// `&str`, `Option<NonZeroU32>`). Borrowing a non-transparent field `f: F` out of an indirect
/// aggregate `C` produces `{ $b: c, $o: "f" }`; if any site observes the address or ordering of a
/// pointer to `F` (`__rt.addr`, `ptr_eq`, `offset_from`, etc.), `_addr_resolve` resolves `c` via
/// `__rt._boxes`, so `C` must retain `_boxes` tracking (`nv_box_track_slot` / `_put`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum FieldSlotKey {
    Int(u32, bool),
    Float(u32),
    Bool,
    Char,
    Adt(DefinitionId),
    PtrStr,
    PtrSlice,
    PtrDyn,
    PtrOther,
    FnPtr,
    Tuple(usize),
    Array(u64),
    Other,
}

fn is_direct_slot_pointee(table: &TypeTable, ty: TypeId) -> bool {
    !table.is_zst(ty) && !table.is_indirect(ty) && value::is_slot_pointee(table, ty)
}

fn field_slot_key_of(table: &TypeTable, ty: TypeId) -> FieldSlotKey {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Integer { bits, signed }) => FieldSlotKey::Int(*bits, *signed),
        Some(TypeKind::Float { bits }) => FieldSlotKey::Float(*bits),
        Some(TypeKind::Bool) => FieldSlotKey::Bool,
        Some(TypeKind::Char) => FieldSlotKey::Char,
        Some(TypeKind::Adt { def, .. }) => FieldSlotKey::Adt(*def),
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            match table.get(table.peeled(*pointee)).map(|d| &d.kind) {
                Some(TypeKind::Str) => FieldSlotKey::PtrStr,
                Some(TypeKind::Slice(_)) => FieldSlotKey::PtrSlice,
                Some(TypeKind::Dynamic { .. }) => FieldSlotKey::PtrDyn,
                _ => FieldSlotKey::PtrOther,
            }
        }
        Some(TypeKind::FnPtr { .. }) => FieldSlotKey::FnPtr,
        Some(TypeKind::Tuple(elems)) => FieldSlotKey::Tuple(elems.len()),
        Some(TypeKind::Array { length, .. }) => FieldSlotKey::Array(*length),
        _ => FieldSlotKey::Other,
    }
}

/// Returns `true` when every use of a `PointerExposeProvenance` integer result `val` only
/// checks low alignment bits (`& 1|3|7|15` or `% 2|4|8|16`) or compares against `0` (null check).
/// Those lower to `__rt.ptr_align_mask` / `__rt.ptr_is_null` without reading `__rt._boxes`.
fn is_align_mask_or_null_check(func: &Func, val: ValueId) -> bool {
    let const_u64 = |v: ValueId| -> Option<u64> {
        for block in &func.blocks {
            for op in block.all_ops() {
                if op.result == Some(v) {
                    if let OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Scalar {
                        bits,
                        ..
                    }) = &op.kind
                    {
                        return u64::try_from(*bits).ok();
                    }
                    return None;
                }
            }
        }
        None
    };
    let mut saw_use = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            let mut uses_val = false;
            op.kind.for_each_use(|v| {
                if v == val {
                    uses_val = true;
                }
            });
            if !uses_val {
                continue;
            }
            saw_use = true;
            let benign = match &op.kind {
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l,
                    r,
                    ..
                } => {
                    let other = if *l == val { *r } else { *l };
                    matches!(const_u64(other), Some(1 | 3 | 7 | 15))
                }
                OpKind::Binary {
                    op: BinaryOp::Rem,
                    l,
                    r,
                    ..
                } if *l == val => matches!(const_u64(*r), Some(2 | 4 | 8 | 16)),
                OpKind::Binary {
                    op: BinaryOp::Eq | BinaryOp::Ne,
                    l,
                    r,
                    ..
                } => {
                    let other = if *l == val { *r } else { *l };
                    const_u64(other) == Some(0)
                }
                _ => false,
            };
            if !benign {
                return false;
            }
        }
        let mut used_in_term = false;
        block.term.for_each_use(|v| {
            if v == val {
                used_in_term = true;
            }
        });
        if used_in_term {
            return false;
        }
    }
    saw_use
}

/// Returns `true` when `BorrowView`/`RawView` on `(root, path)` may produce a string-offset
/// field slot `{ $b: container, $o: "field" }` (whose address resolution reads `__rt._boxes`).
/// Local cells (`path = []`) and array/slice element projections ending in `Index`/`ConstantIndex`
/// always produce numeric-offset slots `{ $b: buf, $o: idx }` and return `false`.
fn path_may_yield_field_slot(func: &Func, table: &TypeTable, root: &Root, path: &[Proj]) -> bool {
    let mut ty = match root {
        Root::Cell(c) => match func.cells.get(*c) {
            Some(cell) => cell.ty,
            None => return true,
        },
        Root::Value(v) => match func.ty(*v) {
            Some(t) => t,
            None => return true,
        },
    };
    let mut variant: Option<u32> = None;
    let mut may_be_field_slot = false;
    for proj in path {
        match proj {
            Proj::Downcast { variant: v } => {
                variant = Some(*v);
            }
            Proj::Deref => {
                let Some(pointee) = value::pointee_of(table, ty) else {
                    return true;
                };
                may_be_field_slot = true;
                ty = pointee;
                variant = None;
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let Some(desc) = table.field(ty, variant, *field) else {
                    return true;
                };
                if !matches!(desc.key, rcgjs_object::jir::types::FieldKey::Transparent)
                    && table.is_indirect(ty)
                    && value::is_slot_pointee(table, ty)
                {
                    may_be_field_slot = true;
                }
                ty = *field_ty;
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) =
                    value::kind(table, ty)
                else {
                    return true;
                };
                may_be_field_slot = false;
                ty = *element;
                variant = None;
            }
            Proj::Subslice { .. } => {
                may_be_field_slot = false;
                variant = None;
            }
        }
    }
    may_be_field_slot
}

/// Returns `true` when reference `val` could originate from a string-offset field slot
/// `{ $b: container, $o: "field" }` (failing closed on parameters, loads, calls, or cycles).
fn ref_val_may_be_field_slot(
    func: &Func,
    table: &TypeTable,
    val_defs: &[Option<&OpKind>],
    mut val: ValueId,
) -> bool {
    for _ in 0..8 {
        let Some(def) = val_defs.get(val.0 as usize).copied().flatten() else {
            return true;
        };
        match def {
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                if !path_may_yield_field_slot(func, table, root, path) {
                    return false;
                }
                // If `path` simply reborrows `Value(base)` via `[Deref]` (plus optional transparent
                // wrapper projections), continue tracing `base`.
                if let Root::Value(base) = root {
                    let only_deref_and_transparent = path.first() == Some(&Proj::Deref)
                        && path[1..].iter().all(|p| matches!(p, Proj::Downcast { .. }));
                    if only_deref_and_transparent {
                        val = *base;
                        continue;
                    }
                }
                return true;
            }
            OpKind::Copy(inner) | OpKind::Move(inner) => {
                val = *inner;
            }
            OpKind::Cast {
                kind: CastKind::PointerCoercion | CastKind::PtrToPtr,
                v,
                ..
            } => {
                val = *v;
            }
            _ => return true,
        }
    }
    true
}

/// Records indirect aggregate containers along a `BorrowView`/`RawView` path that projects a
/// non-transparent field into a direct non-ZST slot pointee `F` (`{ $b: container, $o: "f" }`).
fn record_field_slot_containers(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
    out: &mut BTreeMap<FieldSlotKey, BoxedSet>,
) -> Option<FieldSlotKey> {
    let mut ty = match root {
        Root::Cell(c) => func.cells.get(*c)?.ty,
        Root::Value(v) => func.ty(*v)?,
    };
    let mut variant: Option<u32> = None;
    let mut containers: Vec<TypeId> = Vec::new();

    for proj in path {
        match proj {
            Proj::Downcast { variant: v } => {
                variant = Some(*v);
            }
            Proj::Deref => {
                let pointee = value::pointee_of(table, ty)?;
                ty = pointee;
                variant = None;
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let desc = table.field(ty, variant, *field)?;
                let transparent =
                    matches!(desc.key, rcgjs_object::jir::types::FieldKey::Transparent);
                if !transparent && table.is_indirect(ty) && value::is_slot_pointee(table, ty) {
                    containers.push(ty);
                }
                ty = *field_ty;
                variant = None;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                if table.is_indirect(ty) && value::is_slot_pointee(table, ty) {
                    containers.push(ty);
                }
                let element = match value::kind(table, ty) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
                ty = element;
                variant = None;
            }
            Proj::Subslice { .. } => {
                variant = None;
            }
        }
    }

    if !containers.is_empty() && is_direct_slot_pointee(table, ty) {
        let key = field_slot_key_of(table, ty);
        let entry = out.entry(key).or_default();
        for c in containers {
            entry.record(table, c);
        }
        return Some(key);
    }
    None
}

#[derive(Default)]
struct BoxScanAcc {
    boxed: BoxedSet,
    copy_one_boxed: BoxedSet,
    tail_adts: BoxedSet,
    dyn_unsized: BoxedSet,
    dyn_unsized_zsts: BTreeSet<ZstKey>,
    dyn_unsized_all_zsts: bool,
    any_dyn_unref: bool,
    zst_erased_refs: BTreeMap<ZstKey, BoxedSet>,
    zst_ptr_edges: BTreeSet<(ZstKey, ZstKey)>,
    observed_zst_ptrs: BTreeSet<ZstKey>,
    zst_field_containers: BTreeMap<ZstKey, BoxedSet>,
    ref_to_raw_zst_ptrs: BTreeSet<ZstKey>,
    field_slot_containers: BTreeMap<FieldSlotKey, BoxedSet>,
    slot_ptr_edges: BTreeSet<(FieldSlotKey, FieldSlotKey)>,
    slot_to_zst_edges: BTreeSet<(FieldSlotKey, ZstKey)>,
    observed_slot_ptrs: BTreeSet<FieldSlotKey>,
    ref_to_raw_slot_ptrs: BTreeSet<FieldSlotKey>,
    needs_weakmap_box: BTreeSet<DefinitionId>,
    raw_field_projected: BoxedSet,
}

impl BoxScanAcc {
    fn merge(&mut self, other: BoxScanAcc) {
        self.boxed.merge(other.boxed);
        self.copy_one_boxed.merge(other.copy_one_boxed);
        self.tail_adts.merge(other.tail_adts);
        self.dyn_unsized.merge(other.dyn_unsized);
        self.dyn_unsized_zsts.extend(other.dyn_unsized_zsts);
        self.dyn_unsized_all_zsts |= other.dyn_unsized_all_zsts;
        self.any_dyn_unref |= other.any_dyn_unref;
        for (key, set) in other.zst_erased_refs {
            self.zst_erased_refs.entry(key).or_default().merge(set);
        }
        self.zst_ptr_edges.extend(other.zst_ptr_edges);
        self.observed_zst_ptrs.extend(other.observed_zst_ptrs);
        for (key, set) in other.zst_field_containers {
            self.zst_field_containers.entry(key).or_default().merge(set);
        }
        self.ref_to_raw_zst_ptrs.extend(other.ref_to_raw_zst_ptrs);
        for (key, set) in other.field_slot_containers {
            self.field_slot_containers
                .entry(key)
                .or_default()
                .merge(set);
        }
        self.slot_ptr_edges.extend(other.slot_ptr_edges);
        self.slot_to_zst_edges.extend(other.slot_to_zst_edges);
        self.observed_slot_ptrs.extend(other.observed_slot_ptrs);
        self.ref_to_raw_slot_ptrs.extend(other.ref_to_raw_slot_ptrs);
        self.needs_weakmap_box.extend(other.needs_weakmap_box);
        self.raw_field_projected.merge(other.raw_field_projected);
    }
}

#[derive(Default)]
struct DirectRefZstErasure {
    /// `&T -> *const/mut T` casts/RawViews whose single use feeds a `*const/mut ZST` erasure,
    /// mapped to the target ZST key.
    ref_casts: BTreeMap<ValueId, ZstKey>,
    /// Inputs to `*const/mut T -> *const/mut ZST` casts proven to come exclusively from a local `&T`.
    erased_inputs: BTreeSet<ValueId>,
}

/// Identifies 2-step `&T -> *const/mut T -> *const/mut ZST` chains (e.g.
/// `NonNull::from(&x).cast::<Opaque>()` in `core::fmt::rt::Argument::new_display`) where the
/// intermediate raw pointer has a single use consumed exclusively by ZST type-erasure.
fn direct_ref_zst_erasure_casts(func: &Func, table: &TypeTable) -> DirectRefZstErasure {
    let is_ref_to_same_raw = |op: &rcgjs_object::jir::repr::Op| -> Option<(ValueId, TypeId)> {
        let res = op.result?;
        let (from_ty, to_ty) = match &op.kind {
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                from,
                to,
                ..
            } => (*from, *to),
            OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } if matches!(path.as_slice(), [Proj::Deref]) => (func.ty(*v)?, func.ty(res)?),
            _ => return None,
        };
        if value::is_raw(table, from_ty) || !value::is_raw(table, to_ty) {
            return None;
        }
        let from_pt = value::pointee_of(table, from_ty)?;
        let to_pt = value::pointee_of(table, to_ty)?;
        let peeled = table.peeled(from_pt);
        if peeled != table.peeled(to_pt)
            || !table.is_indirect(peeled)
            || !value::is_slot_pointee(table, peeled)
            || table.unsized_tail(peeled).is_some()
        {
            return None;
        }
        Some((res, peeled))
    };

    let mut starts: Vec<(ValueId, TypeId)> = Vec::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(pair) = is_ref_to_same_raw(op) {
                starts.push(pair);
            }
        }
    }
    if starts.is_empty() {
        return DirectRefZstErasure::default();
    }

    let n = func.values.len();
    let mut use_counts = vec![0u32; n];
    let mut single_consumer: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut term_used = vec![false; n];
    for (bi, block) in func.blocks.iter().enumerate() {
        for (oi, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|u| {
                let idx = u.0 as usize;
                if idx < n {
                    use_counts[idx] = use_counts[idx].saturating_add(1);
                    single_consumer[idx] = if use_counts[idx] == 1 {
                        Some((bi, oi))
                    } else {
                        None
                    };
                }
            });
        }
        block.term.for_each_use(|u| {
            let idx = u.0 as usize;
            if idx < n {
                use_counts[idx] = use_counts[idx].saturating_add(1);
                term_used[idx] = true;
                single_consumer[idx] = None;
            }
        });
    }

    let mut out = DirectRefZstErasure::default();
    for (start, peeled) in starts {
        let mut cur = start;
        for _ in 0..6 {
            let idx = cur.0 as usize;
            if use_counts[idx] != 1 || term_used[idx] {
                break;
            }
            let Some((bi, oi)) = single_consumer[idx] else {
                break;
            };
            let Some(consumer) = func.blocks[RBlockId(bi as u32)].all_ops().nth(oi) else {
                break;
            };
            match &consumer.kind {
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                    v,
                    from,
                    to,
                } if *v == cur => {
                    let Some(to_pt) = value::pointee_of(table, *to) else {
                        break;
                    };
                    if value::is_raw(table, *to) && table.is_zst(to_pt) {
                        out.ref_casts.insert(start, zst_key_of(table, to_pt));
                        out.erased_inputs.insert(cur);
                        break;
                    }
                    if value::is_raw(table, *from)
                        && value::is_raw(table, *to)
                        && value::pointee_of(table, *from)
                            .is_some_and(|fp| table.peeled(fp) == peeled)
                        && table.peeled(to_pt) == peeled
                    {
                        if let Some(next) = consumer.result {
                            cur = next;
                            continue;
                        }
                    }
                    break;
                }
                OpKind::Copy(v) | OpKind::Move(v) if *v == cur => {
                    if let Some(next) = consumer.result {
                        cur = next;
                        continue;
                    }
                    break;
                }
                OpKind::Aggregate { fields, .. } if fields.as_slice() == [cur] => {
                    if let Some(next) = consumer.result {
                        if func
                            .ty(next)
                            .and_then(|t| value::pointee_of(table, t))
                            .is_some_and(|pt| table.peeled(pt) == peeled)
                        {
                            cur = next;
                            continue;
                        }
                    }
                    break;
                }
                OpKind::Field { base, field: 0, .. } if *base == cur => {
                    if let Some(next) = consumer.result {
                        if func
                            .ty(next)
                            .and_then(|t| value::pointee_of(table, t))
                            .is_some_and(|pt| table.peeled(pt) == peeled)
                        {
                            cur = next;
                            continue;
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
    }
    out
}

fn mark_weakmap_adt(table: &TypeTable, ty: TypeId, out: &mut BTreeSet<DefinitionId>) {
    let peeled = table.peeled(ty);
    if let Some(TypeKind::Adt { def, .. }) = table.get(peeled).map(|d| &d.kind) {
        out.insert(*def);
    }
}

fn mark_if_non_plain_struct(table: &TypeTable, ty: TypeId, out: &mut BTreeSet<DefinitionId>) {
    let peeled = table.peeled(ty);
    if let Some(TypeKind::Adt {
        def,
        form,
        variants,
        ..
    }) = table.get(peeled).map(|d| &d.kind)
    {
        if *form != NominalForm::Struct
            || variants.len() != 1
            || table.unsized_tail(peeled).is_some()
        {
            out.insert(*def);
        }
    }
}

fn mark_adt_ptr_fields_for_transmute(
    table: &TypeTable,
    ty: TypeId,
    needs_weakmap_box: &mut BTreeSet<DefinitionId>,
    observed_zst_ptrs: &mut BTreeSet<ZstKey>,
) {
    if let Some(TypeKind::Adt { variants, .. }) = table.get(table.peeled(ty)).map(|d| &d.kind) {
        for variant in variants {
            for field in &variant.fields {
                if let Some(pt) = value::pointee_of(table, field.ty) {
                    mark_weakmap_adt(table, pt, needs_weakmap_box);
                    if table.is_zst(pt) {
                        observed_zst_ptrs.insert(zst_key_of(table, pt));
                    }
                }
            }
        }
    }
}

/// If a raw ZST pointer `v` is defined locally within `func` by casting a concrete non-ZST,
/// non-`dyn` pointer/reference (e.g. `*const ArcInner<str> as *const ()` inside `Arc::drop`),
/// returns that concrete pointee type `T`. Such a pointer cannot hold an unrelated erased
/// `&S as *const ()` from another function unless `*const () -> *const T` exists (which itself
/// marks `()` as observed).
fn local_non_zst_ptr_origin(
    table: &TypeTable,
    defs: &[Option<&OpKind>],
    mut v: ValueId,
) -> Option<TypeId> {
    let mut seen = BTreeSet::new();
    for _ in 0..8 {
        if !seen.insert(v) {
            return None;
        }
        let op = defs.get(v.0 as usize).copied().flatten()?;
        match op {
            OpKind::Copy(u) | OpKind::Move(u) => v = *u,
            OpKind::Aggregate { fields, .. } if fields.len() == 1 => v = fields[0],
            OpKind::Field { base, field: 0, .. } => v = *base,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Transmute,
                v: src,
                from,
                ..
            } => {
                let fp = value::pointee_of(table, *from)?;
                if table.is_zst(fp) {
                    v = *src;
                } else if matches!(
                    table.get(table.peeled(fp)).map(|d| &d.kind),
                    Some(TypeKind::Dynamic { .. })
                ) {
                    return None;
                } else {
                    return Some(fp);
                }
            }
            _ => return None,
        }
    }
    None
}

#[cfg(test)]
fn scan_func_for_boxes(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    is_drop_glue: bool,
    acc: &mut BoxScanAcc,
) {
    scan_func_for_boxes_with_tails(func, table, interns, is_drop_glue, None, acc);
}

#[allow(
    clippy::too_many_lines,
    reason = "single-pass scan tracking boxed sets, ZST erasures, and WeakMap observers"
)]
fn scan_func_for_boxes_with_tails(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    is_drop_glue: bool,
    tail_ptrs: Option<&HashMap<TypeId, TypeId>>,
    acc: &mut BoxScanAcc,
) {
    let direct_copy_casts = direct_ref_copy_one_casts(func, table, interns);
    let zst_erasure = direct_ref_zst_erasure_casts(func, table);
    let mut val_defs: Vec<Option<&OpKind>> = vec![None; func.values.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                if let Some(slot) = val_defs.get_mut(res.0 as usize) {
                    *slot = Some(&op.kind);
                }
            }
        }
    }
    let is_dyn_ty = |ty: TypeId| {
        matches!(
            table.get(table.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Dynamic { .. })
        )
    };
    macro_rules! mark {
        ($ty:expr) => {{
            acc.boxed.record(table, $ty);
            mark_if_non_plain_struct(table, $ty, &mut acc.needs_weakmap_box);
        }};
    }

    // Unsized-tail ADTs (e.g. `RcInner<[T]>`, custom slice-tail DST) only need `_boxes` when
    // `retype_rc` (`raw_alloc_reachable`) may exist in the program; otherwise only actual
    // `&UnsizedTail as *const UnsizedTail` (`tail_raw`) conversions mark them below.
    if let Some(tail_map) = tail_ptrs {
        if !tail_map.is_empty() {
            for v in &func.values {
                if let Some(&pt) = tail_map.get(&v.ty) {
                    acc.tail_adts.record(table, pt);
                    mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                }
            }
        }
    } else {
        for v in &func.values {
            if let Some(pt) = value::pointee_of(table, v.ty) {
                if table.unsized_tail(pt).is_some() {
                    acc.tail_adts.record(table, pt);
                    mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                }
            }
        }
    }

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::StoreThrough { ptr, .. } => {
                    if let Some(ptr_ty) = func.ty(*ptr) {
                        if value::is_raw(table, ptr_ty) {
                            if let Some(pt) = value::pointee_of(table, ptr_ty) {
                                mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                            }
                        }
                    }
                }
                OpKind::Cast { kind, v, from, to } => match kind {
                    CastKind::PointerCoercion => {
                        let to_is_dyn = target_is_dynamic(table, *to);
                        if to_is_dyn {
                            // Unsizing `&T -> &dyn Trait` does not call `__rt.box` unless some
                            // reachable site invokes `__rt.unref` on a `dyn` fat pointer.
                            if let Some(src_pt) = peel_unsize_pointee(table, *from) {
                                acc.dyn_unsized.record(table, src_pt);
                                if table.is_zst(src_pt) {
                                    acc.dyn_unsized_zsts.insert(zst_key_of(table, src_pt));
                                }
                            } else {
                                acc.dyn_unsized.all_adts_boxed = true;
                                acc.dyn_unsized.all_non_adt_boxed = true;
                                acc.dyn_unsized_all_zsts = true;
                            }
                        }
                        if let Some(from_pt) = value::pointee_of(table, *from) {
                            let from_is_ref = !value::is_raw(table, *from);
                            let to_pt = value::pointee_of(table, *to);
                            let to_is_ref = to_pt.is_some() && !value::is_raw(table, *to);
                            if is_dyn_ty(from_pt)
                                && (!to_pt.is_some_and(is_dyn_ty) || (from_is_ref && !to_is_ref))
                            {
                                acc.any_dyn_unref = true;
                            }
                            let zst_target_key = if from_is_ref
                                && !to_is_ref
                                && table.unsized_tail(from_pt).is_none()
                                && table.is_indirect(from_pt)
                                && value::is_slot_pointee(table, from_pt)
                            {
                                to_pt
                                    .filter(|tp| table.is_zst(*tp))
                                    .map(|tp| zst_key_of(table, tp))
                            } else {
                                None
                            }
                            .or_else(|| {
                                op.result
                                    .and_then(|r| zst_erasure.ref_casts.get(&r).copied())
                            })
                            .or_else(|| {
                                zst_erasure
                                    .erased_inputs
                                    .contains(v)
                                    .then(|| to_pt.map(|tp| zst_key_of(table, tp)))
                                    .flatten()
                            });
                            if let Some(zkey) = zst_target_key {
                                acc.zst_erased_refs
                                    .entry(zkey)
                                    .or_default()
                                    .record(table, from_pt);
                            } else {
                                if from_is_ref
                                    && !to_is_ref
                                    && ((table.is_indirect(from_pt)
                                        && value::is_slot_pointee(table, from_pt))
                                        || table.unsized_tail(from_pt).is_some())
                                {
                                    if op.result.is_some_and(|r| direct_copy_casts.contains(&r)) {
                                        acc.copy_one_boxed.record(table, from_pt);
                                    } else {
                                        mark!(from_pt);
                                    }
                                }
                                if !to_is_dyn {
                                    if let Some(tp) = to_pt {
                                        if is_direct_slot_pointee(table, from_pt) {
                                            let fk = field_slot_key_of(table, from_pt);
                                            if from_is_ref
                                                && !to_is_ref
                                                && ref_val_may_be_field_slot(
                                                    func, table, &val_defs, *v,
                                                )
                                            {
                                                acc.ref_to_raw_slot_ptrs.insert(fk);
                                            }
                                            if table.is_zst(tp) {
                                                acc.slot_to_zst_edges
                                                    .insert((fk, zst_key_of(table, tp)));
                                            } else if is_direct_slot_pointee(table, tp) {
                                                let tk = field_slot_key_of(table, tp);
                                                if fk != tk {
                                                    acc.slot_ptr_edges.insert((fk, tk));
                                                }
                                            }
                                        }
                                        if table.peeled(from_pt) != table.peeled(tp) {
                                            mark_weakmap_adt(
                                                table,
                                                from_pt,
                                                &mut acc.needs_weakmap_box,
                                            );
                                            mark_weakmap_adt(table, tp, &mut acc.needs_weakmap_box);
                                        }
                                    }
                                }
                                if from_is_ref && !to_is_ref && table.is_zst(from_pt) {
                                    acc.ref_to_raw_zst_ptrs.insert(zst_key_of(table, from_pt));
                                }
                                if !from_is_ref && !to_is_dyn && table.is_zst(from_pt) {
                                    let fz = zst_key_of(table, from_pt);
                                    if let Some(tp) = to_pt.filter(|tp| table.is_zst(*tp)) {
                                        let tz = zst_key_of(table, tp);
                                        if fz != tz {
                                            acc.zst_ptr_edges.insert((fz, tz));
                                        }
                                    } else {
                                        acc.observed_zst_ptrs.insert(fz);
                                    }
                                }
                            }
                        }
                    }
                    CastKind::PtrToPtr
                    | CastKind::PointerExposeProvenance
                    | CastKind::Transmute => {
                        if let Some(from_pt) = value::pointee_of(table, *from) {
                            let from_is_ref = !value::is_raw(table, *from);
                            let to_pt = value::pointee_of(table, *to);
                            let to_is_ref = to_pt.is_some() && !value::is_raw(table, *to);
                            if is_dyn_ty(from_pt)
                                && (!to_pt.is_some_and(is_dyn_ty) || (from_is_ref && !to_is_ref))
                            {
                                acc.any_dyn_unref = true;
                            }
                            let zst_target_key = if *kind != CastKind::PointerExposeProvenance {
                                if from_is_ref
                                    && !to_is_ref
                                    && table.unsized_tail(from_pt).is_none()
                                    && table.is_indirect(from_pt)
                                    && value::is_slot_pointee(table, from_pt)
                                {
                                    to_pt
                                        .filter(|tp| table.is_zst(*tp))
                                        .map(|tp| zst_key_of(table, tp))
                                } else {
                                    None
                                }
                                .or_else(|| {
                                    op.result
                                        .and_then(|r| zst_erasure.ref_casts.get(&r).copied())
                                })
                                .or_else(|| {
                                    zst_erasure
                                        .erased_inputs
                                        .contains(v)
                                        .then(|| to_pt.map(|tp| zst_key_of(table, tp)))
                                        .flatten()
                                })
                            } else {
                                None
                            };
                            if let Some(zkey) = zst_target_key {
                                acc.zst_erased_refs
                                    .entry(zkey)
                                    .or_default()
                                    .record(table, from_pt);
                            } else {
                                if from_is_ref
                                    && !to_is_ref
                                    && ((table.is_indirect(from_pt)
                                        && value::is_slot_pointee(table, from_pt))
                                        || table.unsized_tail(from_pt).is_some())
                                {
                                    if op.result.is_some_and(|r| direct_copy_casts.contains(&r)) {
                                        acc.copy_one_boxed.record(table, from_pt);
                                    } else {
                                        mark!(from_pt);
                                    }
                                }
                                // Type-erased `*const ()` cast back to `*const T` calls
                                // `ref_to_raw(to, value)` (`ptr.rs:2001`); `*const ()` -> `&T` does not.
                                if table.is_zst(from_pt) && !to_is_ref {
                                    if let Some(tp) = to_pt {
                                        mark!(tp);
                                    }
                                }
                                // Type-erasing `*const/mut T` to `*const/mut ()` (`ptr.rs:1807`) calls
                                // `raw_to_ref(from, value)`, unwrapping the slot to the bare JS object
                                // whose identity depends on `_boxes` registration during element stores.
                                if to_pt.is_some_and(|tp| table.is_zst(tp))
                                    && table.is_indirect(from_pt)
                                    && value::is_slot_pointee(table, from_pt)
                                {
                                    mark!(from_pt);
                                }
                                // WeakMap / ZST-pointer observation checks.
                                if is_direct_slot_pointee(table, from_pt) {
                                    let fk = field_slot_key_of(table, from_pt);
                                    if from_is_ref
                                        && !to_is_ref
                                        && ref_val_may_be_field_slot(func, table, &val_defs, *v)
                                    {
                                        acc.ref_to_raw_slot_ptrs.insert(fk);
                                    }
                                    if *kind == CastKind::PointerExposeProvenance {
                                        if !op
                                            .result
                                            .is_some_and(|r| is_align_mask_or_null_check(func, r))
                                        {
                                            acc.observed_slot_ptrs.insert(fk);
                                        }
                                    } else if let Some(tp) = to_pt {
                                        if table.is_zst(tp) {
                                            acc.slot_to_zst_edges
                                                .insert((fk, zst_key_of(table, tp)));
                                        } else if is_direct_slot_pointee(table, tp) {
                                            let tk = field_slot_key_of(table, tp);
                                            if fk != tk {
                                                acc.slot_ptr_edges.insert((fk, tk));
                                            }
                                        } else if *kind == CastKind::Transmute {
                                            acc.observed_slot_ptrs.insert(fk);
                                        }
                                    } else if *kind == CastKind::Transmute {
                                        acc.observed_slot_ptrs.insert(fk);
                                    }
                                }
                                let same_non_zst_pt = to_pt.is_some_and(|tp| {
                                    table.peeled(from_pt) == table.peeled(tp)
                                        && !table.is_zst(from_pt)
                                });
                                if *kind == CastKind::PointerExposeProvenance || !same_non_zst_pt {
                                    mark_weakmap_adt(table, from_pt, &mut acc.needs_weakmap_box);
                                    if let Some(tp) = to_pt {
                                        mark_weakmap_adt(table, tp, &mut acc.needs_weakmap_box);
                                    }
                                }
                                if from_is_ref && !to_is_ref && table.is_zst(from_pt) {
                                    let fz = zst_key_of(table, from_pt);
                                    acc.ref_to_raw_zst_ptrs.insert(fz);
                                    if (*kind == CastKind::PointerExposeProvenance
                                        && !op
                                            .result
                                            .is_some_and(|r| is_align_mask_or_null_check(func, r)))
                                        || (*kind == CastKind::Transmute
                                            && !to_pt.is_some_and(|tp| table.is_zst(tp)))
                                    {
                                        acc.observed_zst_ptrs.insert(fz);
                                    }
                                }
                                if !from_is_ref && table.is_zst(from_pt) {
                                    let fz = zst_key_of(table, from_pt);
                                    if *kind != CastKind::PointerExposeProvenance
                                        && to_pt.is_some_and(|tp| table.is_zst(tp))
                                    {
                                        if let Some(tp) = to_pt {
                                            let tz = zst_key_of(table, tp);
                                            if fz != tz {
                                                acc.zst_ptr_edges.insert((fz, tz));
                                            }
                                        }
                                    } else if let Some(orig_pt) =
                                        local_non_zst_ptr_origin(table, &val_defs, *v)
                                    {
                                        mark!(orig_pt);
                                        mark_weakmap_adt(
                                            table,
                                            orig_pt,
                                            &mut acc.needs_weakmap_box,
                                        );
                                    } else {
                                        acc.observed_zst_ptrs.insert(fz);
                                    }
                                }
                            }
                        } else if *kind == CastKind::Transmute {
                            // `niche_to_scalar` can unwrap `Option<&T>` and recurse into
                            // `transmute_scalar(&T, *const T / usize)` (`unsize.rs:361`).
                            if let Some(TypeKind::Adt { variants, .. }) =
                                table.get(table.peeled(*from)).map(|d| &d.kind)
                            {
                                for variant in variants {
                                    for field in &variant.fields {
                                        if !value::is_raw(table, field.ty) {
                                            if let Some(pt) = value::pointee_of(table, field.ty) {
                                                if is_dyn_ty(pt) {
                                                    acc.any_dyn_unref = true;
                                                }
                                                mark!(pt);
                                            }
                                        }
                                    }
                                }
                            }
                            mark_adt_ptr_fields_for_transmute(
                                table,
                                *from,
                                &mut acc.needs_weakmap_box,
                                &mut acc.observed_zst_ptrs,
                            );
                            mark_adt_ptr_fields_for_transmute(
                                table,
                                *to,
                                &mut acc.needs_weakmap_box,
                                &mut acc.observed_zst_ptrs,
                            );
                            if let Some(tp) = value::pointee_of(table, *to) {
                                mark_weakmap_adt(table, tp, &mut acc.needs_weakmap_box);
                            }
                        }
                    }
                    _ => {}
                },
                OpKind::Const(rcgjs_object::jir::semantic::ConstTree::Global {
                    target: rcgjs_object::jir::semantic::GlobalReference::Static { .. },
                    ..
                }) => {
                    // `constant.rs` lowers a raw pointer to an indirect static (`*mut S`) via
                    // `__rt.box(S)`, so mark its pointee type as boxed.
                    if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                        if value::is_raw(table, res_ty) {
                            if let Some(pt) = value::pointee_of(table, res_ty) {
                                if table.is_indirect(pt) && value::is_slot_pointee(table, pt) {
                                    mark!(pt);
                                    mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                                }
                            }
                        }
                    }
                }
                OpKind::BorrowView { root, path, .. } => {
                    if !is_drop_glue {
                        if let Some((zkey, parent_ty)) =
                            zst_field_boxed_container(func, table, root, path)
                        {
                            acc.zst_field_containers
                                .entry(zkey)
                                .or_default()
                                .record(table, parent_ty);
                        }
                        let _ = record_field_slot_containers(
                            func,
                            table,
                            root,
                            path,
                            &mut acc.field_slot_containers,
                        );
                    }
                }
                OpKind::RawView { root, path, .. } => {
                    if !is_drop_glue {
                        if let Some((zkey, parent_ty)) =
                            zst_field_boxed_container(func, table, root, path)
                        {
                            acc.zst_field_containers
                                .entry(zkey)
                                .or_default()
                                .record(table, parent_ty);
                            acc.ref_to_raw_zst_ptrs.insert(zkey);
                        }
                        if let Some(res_pt) = op
                            .result
                            .and_then(|r| func.ty(r))
                            .and_then(|t| value::pointee_of(table, t))
                        {
                            if table.is_zst(res_pt) {
                                acc.ref_to_raw_zst_ptrs.insert(zst_key_of(table, res_pt));
                            } else if is_direct_slot_pointee(table, res_pt)
                                && path_may_yield_field_slot(func, table, root, path)
                            {
                                acc.ref_to_raw_slot_ptrs
                                    .insert(field_slot_key_of(table, res_pt));
                            }
                        }
                    }
                    let root_ty = match root {
                        Root::Cell(c) => func.cells.get(*c).map(|cell| cell.ty),
                        Root::Value(v) => func.ty(*v),
                    };
                    if root_ty.is_some_and(|rt| {
                        is_dyn_ty(rt) || value::pointee_of(table, rt).is_some_and(is_dyn_ty)
                    }) {
                        acc.any_dyn_unref = true;
                    }
                    if !is_drop_glue {
                        mark_raw_view_containers(
                            func,
                            table,
                            root,
                            path,
                            &mut acc.raw_field_projected,
                        );
                        if let Some(fkey) = record_field_slot_containers(
                            func,
                            table,
                            root,
                            path,
                            &mut acc.field_slot_containers,
                        ) {
                            acc.ref_to_raw_slot_ptrs.insert(fkey);
                        }
                    }
                    if let Some(res) = op.result {
                        if raw_view_may_box(func, table, root, path) {
                            if let Some(pt) = func.ty(res).and_then(|t| value::pointee_of(table, t))
                            {
                                if is_dyn_ty(pt) {
                                    acc.any_dyn_unref = true;
                                }
                                if let Some(&zkey) = zst_erasure.ref_casts.get(&res) {
                                    acc.zst_erased_refs
                                        .entry(zkey)
                                        .or_default()
                                        .record(table, pt);
                                } else if direct_copy_casts.contains(&res) {
                                    acc.copy_one_boxed.record(table, pt);
                                } else {
                                    mark!(pt);
                                }
                            }
                        }
                    }
                }
                OpKind::SliceView { ptr, .. } => {
                    // `ptr.rs:386` calls `ref_to_raw` when `ptr` is a reference to an indirect
                    // non-array/slice/str pointee.
                    if let Some(dt) = func.ty(*ptr) {
                        if let Some(pt) = value::pointee_of(table, dt) {
                            mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                            if matches!(value::kind(table, dt), Some(TypeKind::Reference { .. })) {
                                mark!(pt);
                            }
                        }
                    }
                }
                OpKind::Binary {
                    op:
                        bin_op @ (BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                        | BinaryOp::Offset),
                    ty,
                    ..
                } => {
                    if let Some(pt) = value::pointee_of(table, *ty) {
                        mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                        if value::is_raw(table, *ty) && table.is_zst(pt) {
                            acc.observed_zst_ptrs.insert(zst_key_of(table, pt));
                        } else if matches!(
                            bin_op,
                            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
                        ) && is_direct_slot_pointee(table, pt)
                        {
                            acc.observed_slot_ptrs.insert(field_slot_key_of(table, pt));
                        }
                        if matches!(
                            table.get(table.peeled(*ty)).map(|d| &d.kind),
                            Some(TypeKind::Reference { .. })
                        ) {
                            if is_dyn_ty(pt) {
                                acc.any_dyn_unref = true;
                            }
                            mark!(pt);
                        }
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    let iname = interns.str(*name);
                    if matches!(
                        iname,
                        Some(
                            "transmute"
                                | "transmute_unchecked"
                                | "ptr_guaranteed_cmp"
                                | "offset_from"
                                | "sub_ptr"
                        )
                    ) {
                        for &arg in args {
                            if let Some(dt) = func.ty(arg) {
                                if let Some(pt) = value::pointee_of(table, dt) {
                                    if is_dyn_ty(pt) {
                                        acc.any_dyn_unref = true;
                                    }
                                    if !value::is_raw(table, dt) {
                                        mark!(pt);
                                        if table.is_zst(pt) {
                                            let zk = zst_key_of(table, pt);
                                            acc.ref_to_raw_zst_ptrs.insert(zk);
                                            acc.observed_zst_ptrs.insert(zk);
                                        }
                                        if matches!(
                                            iname,
                                            Some("transmute" | "transmute_unchecked")
                                        ) && is_direct_slot_pointee(table, pt)
                                        {
                                            let fk = field_slot_key_of(table, pt);
                                            acc.ref_to_raw_slot_ptrs.insert(fk);
                                            acc.observed_slot_ptrs.insert(fk);
                                        }
                                    }
                                    if matches!(iname, Some("offset_from" | "sub_ptr"))
                                        && is_direct_slot_pointee(table, pt)
                                    {
                                        acc.observed_slot_ptrs.insert(field_slot_key_of(table, pt));
                                    }
                                }
                            }
                        }
                    }
                    let weakmap_benign = matches!(
                        iname,
                        Some(
                            "read_via_copy"
                                | "volatile_load"
                                | "unaligned_volatile_load"
                                | "ptr_metadata"
                                | "size_of_val"
                                | "align_of_val"
                                | "discriminant_value"
                                | "black_box"
                                | "likely"
                                | "unlikely"
                                | "forget"
                                | "select_unpredictable"
                                | "is_val_statically_known"
                                | "ub_checks"
                                | "contract_checks"
                                | "assume"
                        )
                    );
                    if !weakmap_benign {
                        for &arg in args {
                            if let Some(dt) = func.ty(arg) {
                                if let Some(pt) = value::pointee_of(table, dt) {
                                    mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                                } else if matches!(iname, Some("transmute" | "transmute_unchecked"))
                                {
                                    mark_adt_ptr_fields_for_transmute(
                                        table,
                                        dt,
                                        &mut acc.needs_weakmap_box,
                                        &mut acc.observed_zst_ptrs,
                                    );
                                }
                            }
                        }
                        if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                            if let Some(pt) = value::pointee_of(table, res_ty) {
                                mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                            } else if matches!(iname, Some("transmute" | "transmute_unchecked")) {
                                mark_adt_ptr_fields_for_transmute(
                                    table,
                                    res_ty,
                                    &mut acc.needs_weakmap_box,
                                    &mut acc.observed_zst_ptrs,
                                );
                            }
                        }
                    }
                    let zst_benign = matches!(
                        iname,
                        Some(
                            "black_box"
                                | "likely"
                                | "unlikely"
                                | "forget"
                                | "select_unpredictable"
                                | "is_val_statically_known"
                                | "ub_checks"
                                | "contract_checks"
                                | "assume"
                        )
                    );
                    if !zst_benign {
                        for &arg in args {
                            if let Some(dt) = func.ty(arg) {
                                if value::is_raw(table, dt) {
                                    if let Some(pt) = value::pointee_of(table, dt) {
                                        if table.is_zst(pt) {
                                            acc.observed_zst_ptrs.insert(zst_key_of(table, pt));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee: Callee::Virtual { .. },
                    args,
                    ..
                } => {
                    // `call/mod.rs:644` emits `__rt.unref` only for owned by-value `dyn` receivers.
                    if args
                        .first()
                        .and_then(|a| func.ty(*a))
                        .is_some_and(is_dyn_ty)
                    {
                        acc.any_dyn_unref = true;
                    }
                }
                OpKind::Call {
                    callee: Callee::Runtime { member, .. },
                    args,
                    ..
                } => {
                    if matches!(
                        interns.str(*member),
                        Some(
                            "box"
                                | "unref"
                                | "tail_ref"
                                | "tail_slice"
                                | "addr"
                                | "ptr_eq"
                                | "ptr_cmp"
                                | "offset_from"
                        )
                    ) {
                        acc.boxed.all_adts_boxed = true;
                        acc.boxed.all_non_adt_boxed = true;
                    }
                    for &arg in args {
                        if let Some(dt) = func.ty(arg) {
                            if let Some(pt) = value::pointee_of(table, dt) {
                                if value::is_raw(table, dt) {
                                    mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                                    if table.is_zst(pt) {
                                        acc.observed_zst_ptrs.insert(zst_key_of(table, pt));
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee: Callee::Foreign { .. },
                    args,
                    ..
                } => {
                    for &arg in args {
                        if let Some(dt) = func.ty(arg) {
                            if let Some(pt) = value::pointee_of(table, dt) {
                                if value::is_raw(table, dt) {
                                    mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                                    if table.is_zst(pt) {
                                        acc.observed_zst_ptrs.insert(zst_key_of(table, pt));
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
                    args,
                    ..
                } => {
                    if let Some(dt) = args.first().and_then(|a| func.ty(*a)) {
                        if let Some(pt) = value::pointee_of(table, dt) {
                            mark_weakmap_adt(table, pt, &mut acc.needs_weakmap_box);
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-item heap-plan fixtures inline"
)]
mod tests {
    use super::*;
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::jir::origin::{CallerLocation, OriginId};
    use rcgjs_object::jir::repr::{Carrier, Func, Op, RBlock, RBlockId, RTerm, Root, ValueDef};
    use rcgjs_object::jir::semantic::{
        AbiSignature, Body, BodyKind, BodySemantic, DefinitionId, ItemId, Signature,
        StandardOperation,
    };
    use rcgjs_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts, NominalForm,
        PointerForm, TypeDescriptor, TypeMeta, VariantDescriptor,
    };
    use rcgjs_object::object::Linkage;

    use crate::item::LinkJir;
    use crate::opts::{OptimizerMode, Profile};

    fn make_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
        let id = TypeId(id);
        let int = match kind {
            TypeKind::Integer { signed, bits } => Some(IntFacts {
                signed,
                bits,
                repr: if bits > 32 {
                    IntRepr::BigInt
                } else {
                    IntRepr::Number
                },
            }),
            _ => None,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts {
                size: Some(size),
                align: Some(size.max(1)),
                sized: true,
                zst: size == 0,
                ..LayoutFacts::default()
            },
            js: JsFacts {
                int,
                is_indirect,
                needs_clone: is_indirect,
                peeled: id,
                transparent: None,
                crosses_transparent_union: false,
                enum_repr: None,
                is_primitive_enum: false,
                unsized_tail: None,
                byte_element: false,
                pointer_form: None,
                fields: Vec::new(),
            },
            meta: TypeMeta::default(),
        }
    }

    fn make_item(
        name: &str,
        debug_path: &str,
        kind: ItemKind,
        root: bool,
        provider: AllocatorProvider,
        interns: Option<Interns>,
        semantic: BodySemantic,
    ) -> LinkItem {
        let mut jir = LinkJir::default();
        if let Some(interns) = interns {
            jir.use_interns(interns);
            jir.body = Some(Body {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                kind: BodyKind::Function {
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                },
                semantic,
                signature: Signature {
                    arguments: Vec::new(),
                    result: TypeId(1),
                    abi: AbiSignature::default(),
                },
            });
        }
        let mut linkage = Linkage::internal();
        linkage.root = root;
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind,
            crate_name: "test".to_owned(),
            debug_path: debug_path.to_owned(),
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage,
            order: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: provider,
            jir,
        }
    }

    fn empty_func(item_id: u64, ops: Vec<Op>, values: Vec<ValueDef>) -> Func {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: item_id,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: TypeId(1),
                abi: AbiSignature::default(),
            },
            params: Vec::new(),
            cells: IndexVec::new(),
            values: IndexVec::from(values),
            blocks: IndexVec::from(vec![RBlock {
                id: RBlockId(0),
                params: Vec::new(),
                plain_ops: ops,
                term: RTerm::Return(None),
            }]),
        }
    }

    #[test]
    fn typed_heap_plan_gates_profile_allocator_and_two_colour_rc_reachability() {
        let mut interns = Interns::new();
        let hook_sym = interns.intern_str("alloc$alloc$rcgjs_typed_alloc$h1");
        let rc_sym = interns.intern_str("alloc$rc$allocate_for_layout$h2");
        let raw_alloc_sym = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");

        let unit_ty = TypeId(1);
        interns
            .types
            .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));

        // Root calls typed-heap hook (skipped under Tier A) AND `alloc::rc::allocate_for_layout`
        // (RC-coloured), which calls `__rust_alloc`.
        let root_func = empty_func(
            1,
            vec![
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 10,
                                },
                                instantiation: 1,
                            },
                            link_name: hook_sym,
                        },
                        function: None,
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                        host: None,
                    },
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 11,
                                },
                                instantiation: 1,
                            },
                            link_name: rc_sym,
                        },
                        function: None,
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                },
            ],
            vec![ValueDef {
                ty: unit_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            }],
        );
        let rc_func = empty_func(
            2,
            vec![Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: Callee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 1,
                        },
                        symbol: raw_alloc_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
            }],
            Vec::new(),
        );
        let hook_func = empty_func(
            3,
            vec![Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: Callee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 1,
                        },
                        symbol: raw_alloc_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
            }],
            Vec::new(),
        );

        let mut table = BTreeMap::new();
        let root_name = JsName::new("entry".to_owned());
        let rc_name = JsName::new("alloc$rc$allocate_for_layout$h2".to_owned());
        let hook_name = JsName::new("alloc$alloc$rcgjs_typed_alloc$h1".to_owned());
        let alloc_name = JsName::new("_RNvCs1_7___rustc12___rust_alloc".to_owned());

        table.insert(
            root_name.clone(),
            make_item(
                "entry",
                "app::entry",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            rc_name.clone(),
            make_item(
                "alloc$rc$allocate_for_layout$h2",
                "alloc::rc::Rc::allocate_for_layout",
                ItemKind::Fn,
                false,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            hook_name.clone(),
            make_item(
                "alloc$alloc$rcgjs_typed_alloc$h1",
                "alloc::alloc::rcgjs_typed_alloc",
                ItemKind::Fn,
                false,
                AllocatorProvider::Default,
                Some(interns),
                BodySemantic::Standard(StandardOperation::TypedAlloc),
            ),
        );
        table.insert(
            alloc_name,
            make_item(
                "_RNvCs1_7___rustc12___rust_alloc",
                "__rustc::__rust_alloc",
                ItemKind::Alloc,
                false,
                AllocatorProvider::Default,
                None,
                BodySemantic::Ordinary,
            ),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(root_name, Ok(root_func));
        funcs.insert(rc_name, Ok(rc_func));
        funcs.insert(hook_name, Ok(hook_func));

        let native = BTreeMap::new();
        let bv_clean = ByteViewPlan {
            raw_byte_derefs: false,
            elide_scale_scalar: true,
        };
        let speed_opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
        let plan = analyze_reachable(&table, &funcs, &native, &speed_opts, bv_clean);
        assert!(plan.typed_heap_enabled);
        assert!(plan.raw_alloc_reachable);
        assert!(
            !plan.non_rc_raw_alloc_reachable,
            "RC-only raw alloc must leave non_rc_raw_alloc_reachable false"
        );
        assert!(!plan.any_boxed);

        // ReleaseSize also uses Gen-2 universal Tier A when optimized; OptimizerMode::Off disables
        // Tier A even if a release profile is set (`js-profile=release-speed js-opt=off`).
        let size_opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSize),
            ..Opts::default()
        };
        let size_plan = analyze_reachable(&table, &funcs, &native, &size_opts, bv_clean);
        assert!(size_plan.typed_heap_enabled);
        assert!(!size_plan.non_rc_raw_alloc_reachable);

        let dev_opts = Opts {
            optimizer: OptimizerMode::Off,
            profile: Some(Profile::Dev),
            ..Opts::default()
        };
        let dev_plan = analyze_reachable(&table, &funcs, &native, &dev_opts, bv_clean);
        assert!(!dev_plan.typed_heap_enabled);
        assert!(dev_plan.non_rc_raw_alloc_reachable);

        let opt_off_speed_opts = Opts {
            optimizer: OptimizerMode::Off,
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
        let opt_off_plan =
            analyze_reachable(&table, &funcs, &native, &opt_off_speed_opts, bv_clean);
        assert!(!opt_off_plan.typed_heap_enabled);
        assert!(opt_off_plan.non_rc_raw_alloc_reachable);

        // Scalar byte views / raw_byte_derefs WITHOUT Tier-A-incompatible byte-to-non-scalar
        // retypes keep Tier A enabled when optimized.
        let bv_dirty = ByteViewPlan {
            raw_byte_derefs: true,
            elide_scale_scalar: false,
        };
        let dirty_plan = analyze_reachable(&table, &funcs, &native, &speed_opts, bv_dirty);
        assert!(dirty_plan.typed_heap_enabled);
        assert!(dirty_plan.native_vec_enabled);
    }

    #[test]
    fn box_tracking_distinguishes_raw_viewed_adt_from_plain_adt_and_array() {
        let mut interns = Interns::new();
        let x_key = interns.intern_str("x");
        let u32_ty = TypeId(10);
        interns.types.insert(make_desc(
            10,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));

        let def_boxed = DefinitionId {
            crate_id: 9,
            local_hash: 1,
        };
        let def_plain = DefinitionId {
            crate_id: 9,
            local_hash: 2,
        };
        let boxed_adt = TypeId(20);
        let plain_adt = TypeId(21);
        let arr_ty = TypeId(22);
        let raw_boxed_ty = TypeId(30);
        let raw_arr_ty = TypeId(31);

        let field = FieldDescriptor {
            key: FieldKey::Name(x_key),
            ty: u32_ty,
            offset: 0,
        };
        let variant = VariantDescriptor {
            name: x_key,
            fields: vec![field],
            logical_discr: 0,
            physical_tag: None,
            result_ok: false,
            saved_local_keys: Vec::new(),
        };
        interns.types.insert(make_desc(
            20,
            TypeKind::Adt {
                def: def_boxed,
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![variant.clone()],
                niche: None,
            },
            4,
            true,
        ));
        interns.types.insert(make_desc(
            21,
            TypeKind::Adt {
                def: def_plain,
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![variant],
                niche: None,
            },
            4,
            true,
        ));
        interns.types.insert(make_desc(
            22,
            TypeKind::Array {
                element: u32_ty,
                length: 2,
            },
            8,
            true,
        ));
        let mut rp_boxed = make_desc(
            30,
            TypeKind::RawPointer {
                pointee: boxed_adt,
                mutable: false,
            },
            4,
            false,
        );
        rp_boxed.js.pointer_form = Some(PointerForm::Slot);
        interns.types.insert(rp_boxed);
        let mut rp_arr = make_desc(
            31,
            TypeKind::RawPointer {
                pointee: arr_ty,
                mutable: false,
            },
            4,
            false,
        );
        rp_arr.js.pointer_form = Some(PointerForm::Slot);
        interns.types.insert(rp_arr);

        let func = empty_func(
            1,
            vec![
                Op {
                    result: Some(ValueId(0)),
                    origin: OriginId(0),
                    kind: OpKind::RawView {
                        root: Root::Value(ValueId(2)),
                        path: Vec::new(),
                        mutable: false,
                    },
                },
                Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::RawView {
                        root: Root::Value(ValueId(3)),
                        path: Vec::new(),
                        mutable: false,
                    },
                },
            ],
            vec![
                ValueDef {
                    ty: raw_boxed_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: raw_arr_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: boxed_adt,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: arr_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ],
        );

        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        let plan = HeapPlan {
            typed_heap_enabled: true,
            native_string_enabled: false,
            native_vec_enabled: false,
            raw_alloc_reachable: false,
            non_rc_raw_alloc_reachable: false,
            any_boxed: acc.boxed.any_boxed(),
            boxed_defs: acc.boxed.boxed_defs,
            boxed_non_adt_keys: acc.boxed.boxed_non_adt_keys,
            all_non_adt_boxed: acc.boxed.all_non_adt_boxed,
            all_adts_boxed: acc.boxed.all_adts_boxed,
            raw_field_projected_defs: acc.raw_field_projected.boxed_defs,
            raw_field_projected_non_adt_keys: acc.raw_field_projected.boxed_non_adt_keys,
            smi_u32_fields: BTreeSet::new(),
            packed_arr_vec_types: BTreeSet::new(),
            fat_str: false,
            identity_free_array_params: BTreeMap::new(),
            observed_zst_fields: BTreeSet::new(),
            all_zst_fields_observed: false,
        };
        assert!(plan.needs_box_tracking(&interns.types, boxed_adt));
        assert!(!plan.needs_box_tracking(&interns.types, plain_adt));
        assert!(
            !plan.all_non_adt_boxed && plan.boxed_non_adt_keys.is_empty(),
            "TypeKind::Array is not a _boxes slot pointee"
        );
    }

    #[test]
    fn raw_view_on_boxed_cell_or_raw_ptr_does_not_mark_boxed_and_tuple_keys_isolate() {
        let mut interns = Interns::default();
        let u32_ty = TypeId(10);
        let u64_ty = TypeId(11);
        interns.types.insert(make_desc(
            10,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            11,
            TypeKind::Integer {
                signed: false,
                bits: 64,
            },
            8,
            false,
        ));
        let x_key = interns.intern_str("x");
        let adt_def = DefinitionId {
            crate_id: 9,
            local_hash: 77,
        };
        let adt_ty = TypeId(20);
        let variant = VariantDescriptor {
            name: x_key,
            fields: vec![FieldDescriptor {
                key: FieldKey::Name(x_key),
                ty: u32_ty,
                offset: 0,
            }],
            logical_discr: 0,
            physical_tag: None,
            result_ok: false,
            saved_local_keys: Vec::new(),
        };
        interns.types.insert(make_desc(
            20,
            TypeKind::Adt {
                def: adt_def,
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![variant],
                niche: None,
            },
            4,
            true,
        ));
        let mut raw_adt = make_desc(
            21,
            TypeKind::RawPointer {
                pointee: adt_ty,
                mutable: true,
            },
            4,
            false,
        );
        raw_adt.js.pointer_form = Some(PointerForm::Slot);
        interns.types.insert(raw_adt);
        let raw_adt_ty = TypeId(21);

        let tup_a = TypeId(30);
        let tup_b = TypeId(31);
        interns.types.insert(make_desc(
            30,
            TypeKind::Tuple(vec![u32_ty, u32_ty]),
            8,
            true,
        ));
        interns.types.insert(make_desc(
            31,
            TypeKind::Tuple(vec![u64_ty, u32_ty]),
            16,
            true,
        ));
        let mut raw_tup_a = make_desc(
            32,
            TypeKind::RawPointer {
                pointee: tup_a,
                mutable: false,
            },
            4,
            false,
        );
        raw_tup_a.js.pointer_form = Some(PointerForm::Slot);
        interns.types.insert(raw_tup_a);

        // 1. RawView on a boxed cell or deref of a raw slot pointer must NOT mark `adt_ty`.
        let mut func = empty_func(
            2,
            vec![
                Op {
                    result: Some(ValueId(0)),
                    origin: OriginId(0),
                    kind: OpKind::RawView {
                        root: Root::Cell(rcgjs_object::jir::repr::CellId(0)),
                        path: Vec::new(),
                        mutable: true,
                    },
                },
                Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                },
                // 2. RawView on bare SSA `tup_a` marks ONLY `tup_a`'s structural key, not `tup_b`.
                Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::RawView {
                        root: Root::Value(ValueId(3)),
                        path: Vec::new(),
                        mutable: false,
                    },
                },
            ],
            vec![
                ValueDef {
                    ty: raw_adt_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: raw_adt_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: TypeId(32),
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: tup_a,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ],
        );
        func.cells.push(rcgjs_object::jir::repr::CellDef {
            ty: adt_ty,
            boxed: true,
            origin: OriginId(0),
        });

        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
        let plan = HeapPlan {
            typed_heap_enabled: true,
            native_string_enabled: false,
            native_vec_enabled: false,
            raw_alloc_reachable: false,
            non_rc_raw_alloc_reachable: false,
            any_boxed: true,
            boxed_defs: acc.boxed.boxed_defs,
            boxed_non_adt_keys: acc.boxed.boxed_non_adt_keys,
            all_non_adt_boxed: acc.boxed.all_non_adt_boxed,
            all_adts_boxed: acc.boxed.all_adts_boxed,
            raw_field_projected_defs: acc.raw_field_projected.boxed_defs,
            raw_field_projected_non_adt_keys: acc.raw_field_projected.boxed_non_adt_keys,
            smi_u32_fields: BTreeSet::new(),
            packed_arr_vec_types: BTreeSet::new(),
            fat_str: false,
            identity_free_array_params: BTreeMap::new(),
            observed_zst_fields: BTreeSet::new(),
            all_zst_fields_observed: false,
        };
        assert!(
            !plan.needs_box_tracking(&interns.types, adt_ty),
            "boxed cell and raw pointer deref RawViews never call __rt.box"
        );
        assert!(plan.needs_box_tracking(&interns.types, tup_a));
        assert!(
            !plan.needs_box_tracking(&interns.types, tup_b),
            "distinct tuple shapes must stay isolated in boxed_non_adt_keys"
        );
    }

    #[test]
    fn packed_arr_vec_analysis_admits_clean_obj_vec_and_disqualifies_raw_cap_len_const() {
        let mut interns = Interns::new();
        let len_key = interns.intern_str("len");
        let x_key = interns.intern_str("x");
        let hook_sym = interns.intern_str("alloc$vec$rcgjs_vec_hook$h1");

        let unit_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let bool_ty = TypeId(4);
        interns
            .types
            .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            3,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(4, TypeKind::Bool, 1, false));

        let mk_obj = |interns: &mut Interns, id: u128, hash: u64| {
            let v = VariantDescriptor {
                name: x_key,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Name(x_key),
                    ty: u32_ty,
                    offset: 0,
                }],
                logical_discr: 0,
                physical_tag: None,
                result_ok: false,
                saved_local_keys: Vec::new(),
            };
            interns.types.insert(make_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: hash,
                    },
                    form: NominalForm::Struct,
                    args: Vec::new(),
                    variants: vec![v],
                    niche: None,
                },
                8,
                true,
            ));
            TypeId(id)
        };
        let obj_clean = mk_obj(&mut interns, 10, 1);
        let obj_cap = mk_obj(&mut interns, 11, 2);
        let obj_ptr = mk_obj(&mut interns, 12, 3);
        let obj_setlen = mk_obj(&mut interns, 13, 4);
        let obj_const = mk_obj(&mut interns, 14, 5);

        let mk_vec = |interns: &mut Interns, vec_id: u128, ref_id: u128, elem: TypeId| {
            let mut desc = make_desc(
                vec_id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 100,
                    },
                    form: NominalForm::Struct,
                    args: vec![elem],
                    variants: vec![VariantDescriptor {
                        name: len_key,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(len_key),
                            ty: usize_ty,
                            offset: 0,
                        }],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                12,
                true,
            );
            desc.meta.candidate = RepresentationCandidate::Vec;
            desc.meta.allocator = AllocatorIdentity::Global;
            interns.types.insert(desc);
            let mut rdesc = make_desc(
                ref_id,
                TypeKind::Reference {
                    pointee: TypeId(vec_id),
                    mutable: true,
                },
                4,
                false,
            );
            rdesc.js.pointer_form = Some(PointerForm::Thin);
            interns.types.insert(rdesc);
            (TypeId(vec_id), TypeId(ref_id))
        };

        let (vec_clean, ref_clean) = mk_vec(&mut interns, 20, 30, obj_clean);
        let (vec_cap, ref_cap) = mk_vec(&mut interns, 21, 31, obj_cap);
        let (vec_ptr, ref_ptr) = mk_vec(&mut interns, 22, 32, obj_ptr);
        let (vec_setlen, _ref_setlen) = mk_vec(&mut interns, 23, 33, obj_setlen);
        let (vec_const, _ref_const) = mk_vec(&mut interns, 24, 34, obj_const);
        let (vec_u32, _ref_u32) = mk_vec(&mut interns, 25, 35, u32_ty);
        let (vec_zst, _ref_zst) = mk_vec(&mut interns, 26, 36, unit_ty);

        let call_std = |res: Option<ValueId>, op: StandardOperation, args: Vec<ValueId>| Op {
            result: res,
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: Callee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 50,
                        },
                        instantiation: 1,
                    },
                    link_name: hook_sym,
                },
                function: None,
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(op),
                host: None,
            },
        };

        // Values:
        // 0: vec_clean, 1: ref_clean, 2: obj_clean, 3: vec_cap, 4: ref_cap,
        // 5: vec_ptr, 6: ref_ptr, 7: vec_setlen, 8: usize_ty, 9: vec_const,
        // 10: vec_u32, 11: vec_zst, 12: bool_ty
        let values = vec![
            ValueDef {
                ty: vec_clean,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ref_clean,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: obj_clean,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: vec_cap,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ref_cap,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: vec_ptr,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ref_ptr,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: vec_setlen,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: usize_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: vec_const,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: vec_u32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: vec_zst,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: bool_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ];

        let ops = vec![
            // Clean vec: new, push, reserve, shrink_to -> stays packed!
            call_std(Some(ValueId(0)), StandardOperation::NativeVecNew, vec![]),
            call_std(
                None,
                StandardOperation::NativeVecPush,
                vec![ValueId(1), ValueId(2)],
            ),
            call_std(
                Some(ValueId(12)),
                StandardOperation::NativeVecTryReserve,
                vec![ValueId(1), ValueId(8), ValueId(8)],
            ),
            call_std(
                None,
                StandardOperation::NativeVecShrinkTo,
                vec![ValueId(1), ValueId(8)],
            ),
            // Cap-observed vec: disqualified
            call_std(Some(ValueId(3)), StandardOperation::NativeVecNew, vec![]),
            call_std(
                Some(ValueId(8)),
                StandardOperation::NativeVecCapacity,
                vec![ValueId(4)],
            ),
            // AsMutPtr vec: disqualified
            call_std(Some(ValueId(5)), StandardOperation::NativeVecNew, vec![]),
            call_std(None, StandardOperation::NativeVecAsMutPtr, vec![ValueId(6)]),
            // SetField(.len) vec: disqualified
            call_std(Some(ValueId(7)), StandardOperation::NativeVecNew, vec![]),
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::SetField {
                    base: ValueId(7),
                    variant: None,
                    field: 0,
                    v: ValueId(8),
                },
            },
            // Const vec: disqualified
            call_std(Some(ValueId(9)), StandardOperation::NativeVecNew, vec![]),
            Op {
                result: Some(ValueId(9)),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Unit),
            },
            // TypedArray & ZST vecs: never in packed_arr_vec_types
            call_std(Some(ValueId(10)), StandardOperation::NativeVecNew, vec![]),
            call_std(Some(ValueId(11)), StandardOperation::NativeVecNew, vec![]),
        ];

        let root_func = empty_func(1, ops, values);
        let mut table = BTreeMap::new();
        let root_name = JsName::new("entry".to_owned());
        table.insert(
            root_name.clone(),
            make_item(
                "entry",
                "app::entry",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(root_name, Ok(root_func));

        let plan = analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &Opts {
                optimizer: OptimizerMode::On,
                profile: Some(Profile::ReleaseSpeed),
                ..Opts::default()
            },
            ByteViewPlan {
                raw_byte_derefs: false,
                elide_scale_scalar: true,
            },
        );
        assert!(plan.native_vec_enabled);
        assert!(plan.is_packed_arr_vec(&interns.types, vec_clean));
        assert!(!plan.is_packed_arr_vec(&interns.types, vec_cap));
        assert!(!plan.is_packed_arr_vec(&interns.types, vec_ptr));
        assert!(!plan.is_packed_arr_vec(&interns.types, vec_setlen));
        assert!(!plan.is_packed_arr_vec(&interns.types, vec_const));
        assert!(!plan.is_packed_arr_vec(&interns.types, vec_u32));
        assert!(!plan.is_packed_arr_vec(&interns.types, vec_zst));
    }

    #[test]
    fn non_rc_raw_dealloc_disables_typed_heap_for_unified_box_contract() {
        let mut interns = Interns::new();
        let hook_sym = interns.intern_str("alloc$alloc$rcgjs_typed_alloc$h1");
        let user_sym = interns.intern_str("app$manual_dealloc$h2");
        let raw_dealloc_sym = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");

        let unit_ty = TypeId(1);
        interns
            .types
            .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));

        let root_func = empty_func(
            1,
            vec![
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 10,
                                },
                                instantiation: 1,
                            },
                            link_name: hook_sym,
                        },
                        function: None,
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                        host: None,
                    },
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 11,
                                },
                                instantiation: 1,
                            },
                            link_name: user_sym,
                        },
                        function: None,
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                },
            ],
            vec![ValueDef {
                ty: unit_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            }],
        );
        let user_func = empty_func(
            2,
            vec![Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: Callee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 2,
                        },
                        symbol: raw_dealloc_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
            }],
            Vec::new(),
        );
        let hook_func = empty_func(3, Vec::new(), Vec::new());

        let mut table = BTreeMap::new();
        let root_name = JsName::new("entry".to_owned());
        let user_name = JsName::new("app$manual_dealloc$h2".to_owned());
        let hook_name = JsName::new("alloc$alloc$rcgjs_typed_alloc$h1".to_owned());
        let dealloc_name = JsName::new("_RNvCs1_7___rustc14___rust_dealloc".to_owned());
        table.insert(
            root_name.clone(),
            make_item(
                "entry",
                "app::entry",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            user_name.clone(),
            make_item(
                "app$manual_dealloc$h2",
                "app::manual_dealloc",
                ItemKind::Fn,
                false,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            hook_name.clone(),
            make_item(
                "alloc$alloc$rcgjs_typed_alloc$h1",
                "alloc::alloc::rcgjs_typed_alloc",
                ItemKind::Fn,
                false,
                AllocatorProvider::Default,
                Some(interns),
                BodySemantic::Standard(StandardOperation::TypedAlloc),
            ),
        );
        table.insert(
            dealloc_name,
            make_item(
                "_RNvCs1_7___rustc14___rust_dealloc",
                "__rustc::__rust_dealloc",
                ItemKind::Alloc,
                false,
                AllocatorProvider::Default,
                None,
                BodySemantic::Ordinary,
            ),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(root_name, Ok(root_func));
        funcs.insert(user_name, Ok(user_func));
        funcs.insert(hook_name, Ok(hook_func));

        let bv_clean = ByteViewPlan {
            raw_byte_derefs: false,
            elide_scale_scalar: true,
        };
        let speed_opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
        let plan = analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv_clean);
        assert!(plan.non_rc_raw_alloc_reachable);
        assert!(
            !plan.typed_heap_enabled,
            "non-RC raw dealloc must keep Box/RawVec on the unified _blocks heap"
        );
    }

    #[test]
    fn scan_func_for_boxes_marks_raw_view_containers_and_raw_zst_erasure() {
        let mut interns = Interns::new();
        let u32_ty = TypeId(10);
        let inner_ty = TypeId(11);
        let outer_ty = TypeId(12);
        let raw_outer_ty = TypeId(13);
        let raw_inner_ty = TypeId(14);
        let unit_ty = TypeId(15);
        let raw_unit_ty = TypeId(16);
        let erased_ty = TypeId(17);
        let raw_erased_ty = TypeId(18);
        let transparent_ty = TypeId(19);
        let raw_transparent_ty = TypeId(20);

        let inner_def = DefinitionId {
            crate_id: 7,
            local_hash: 1,
        };
        let outer_def = DefinitionId {
            crate_id: 7,
            local_hash: 2,
        };
        let erased_def = DefinitionId {
            crate_id: 7,
            local_hash: 3,
        };
        let transparent_def = DefinitionId {
            crate_id: 7,
            local_hash: 4,
        };

        let f_x = interns.intern_str("x");
        let f_d = interns.intern_str("d");
        interns.types.insert(make_desc(
            u32_ty.0,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        let make_adt =
            |id: TypeId, def: DefinitionId, name_key, field_key: FieldKey, fty: TypeId| {
                make_desc(
                    id.0,
                    TypeKind::Adt {
                        def,
                        form: NominalForm::Struct,
                        args: Vec::new(),
                        variants: vec![VariantDescriptor {
                            name: name_key,
                            fields: vec![FieldDescriptor {
                                key: field_key,
                                ty: fty,
                                offset: 0,
                            }],
                            logical_discr: 0,
                            physical_tag: None,
                            result_ok: false,
                            saved_local_keys: Vec::new(),
                        }],
                        niche: None,
                    },
                    4,
                    true,
                )
            };
        interns.types.insert(make_adt(
            inner_ty,
            inner_def,
            f_x,
            FieldKey::Name(f_x),
            u32_ty,
        ));
        interns.types.insert(make_adt(
            outer_ty,
            outer_def,
            f_d,
            FieldKey::Name(f_d),
            inner_ty,
        ));
        interns.types.insert(make_adt(
            erased_ty,
            erased_def,
            f_x,
            FieldKey::Name(f_x),
            u32_ty,
        ));
        interns.types.insert(make_adt(
            transparent_ty,
            transparent_def,
            f_x,
            FieldKey::Transparent,
            u32_ty,
        ));
        interns
            .types
            .insert(make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false));
        for (id, pt) in [
            (raw_outer_ty, outer_ty),
            (raw_inner_ty, inner_ty),
            (raw_unit_ty, unit_ty),
            (raw_erased_ty, erased_ty),
            (raw_transparent_ty, transparent_ty),
        ] {
            let mut d = make_desc(
                id.0,
                TypeKind::RawPointer {
                    pointee: pt,
                    mutable: true,
                },
                4,
                false,
            );
            d.js.pointer_form = Some(PointerForm::Slot);
            interns.types.insert(d);
        }

        let mut values = IndexVec::new();
        let v_outer = values.push(ValueDef {
            ty: raw_outer_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_erased = values.push(ValueDef {
            ty: raw_erased_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_trans = values.push(ValueDef {
            ty: raw_transparent_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_raw_d = values.push(ValueDef {
            ty: raw_inner_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_cast_unit = values.push(ValueDef {
            ty: raw_unit_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_raw_trans = values.push(ValueDef {
            ty: raw_unit_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });

        let ops = vec![
            Op {
                result: Some(v_raw_d),
                origin: OriginId(0),
                kind: OpKind::RawView {
                    root: Root::Value(v_outer),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: inner_ty,
                        },
                    ],
                    mutable: false,
                },
            },
            Op {
                result: Some(v_cast_unit),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: v_erased,
                    from: raw_erased_ty,
                    to: raw_unit_ty,
                },
            },
            Op {
                result: Some(v_raw_trans),
                origin: OriginId(0),
                kind: OpKind::RawView {
                    root: Root::Value(v_trans),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: u32_ty,
                        },
                    ],
                    mutable: false,
                },
            },
        ];
        let func = empty_func(99, ops, values.into_iter().collect());

        let mut acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);

        assert!(
            acc.raw_field_projected.boxed_defs.contains(&outer_def)
                && !acc.boxed.boxed_defs.contains(&outer_def),
            "RawView projecting non-transparent field must mark container Outer for in-place overwrite without _boxes tracking"
        );
        assert!(
            acc.boxed.boxed_defs.contains(&erased_def),
            "PtrToPtr from *mut Erased to *mut () must mark Erased as boxed"
        );
        assert!(
            !acc.boxed.boxed_defs.contains(&transparent_def)
                && !acc
                    .raw_field_projected
                    .boxed_defs
                    .contains(&transparent_def),
            "RawView projecting transparent wrapper field must not mark Transparent"
        );

        let mut drop_acc = BoxScanAcc::default();
        scan_func_for_boxes(&func, &interns.types, &interns, true, &mut drop_acc);
        assert!(
            !drop_acc.raw_field_projected.boxed_defs.contains(&outer_def),
            "DropGlue field RawViews must not force in-place overwrite on ordinary structs"
        );
    }

    fn make_ptr_desc(id: u128, pointee: TypeId, raw: bool, mutable: bool) -> TypeDescriptor {
        let kind = if raw {
            TypeKind::RawPointer { pointee, mutable }
        } else {
            TypeKind::Reference { pointee, mutable }
        };
        let mut d = make_desc(id, kind, 4, false);
        d.js.pointer_form = Some(if raw {
            PointerForm::Slot
        } else {
            PointerForm::Thin
        });
        d
    }

    #[test]
    fn byte_views_without_byte_retype_keep_tier_a_and_merge_copy_one_boxed() {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let pair_ty = TypeId(3);
        let ref_pair_ty = TypeId(4);
        let ptr_pair_ty = TypeId(5);
        let ptr_u8_ty = TypeId(6);
        let ptr_u32_ty = TypeId(7);
        let unit_ty = TypeId(8);
        let pair_def = DefinitionId {
            crate_id: 9,
            local_hash: 10,
        };
        let a_key = interns.intern_str("a");
        let b_key = interns.intern_str("b");
        let read_via_copy_sym = interns.intern_str("read_via_copy");
        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                bits: 8,
            },
            1,
            false,
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            3,
            TypeKind::Adt {
                def: pair_def,
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: a_key,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(a_key),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(b_key),
                            ty: u32_ty,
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
            8,
            true,
        ));
        interns
            .types
            .insert(make_ptr_desc(4, pair_ty, false, false));
        interns.types.insert(make_ptr_desc(5, pair_ty, true, false));
        interns.types.insert(make_ptr_desc(6, u8_ty, true, false));
        interns.types.insert(make_ptr_desc(7, u32_ty, true, false));
        interns
            .types
            .insert(make_desc(8, TypeKind::Tuple(Vec::new()), 0, false));

        // Cast `&Pair -> *const Pair` used only in `read_via_copy` (goes into `copy_one_boxed`),
        // plus `*const u8 -> *const u32` (`unscale_scalar`, natively supported on Tier A).
        let mut func = empty_func(
            1,
            vec![
                Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ref_pair_ty,
                        to: ptr_pair_ty,
                    },
                },
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: read_via_copy_sym,
                        types: vec![pair_ty],
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        fallback: None,
                    },
                },
                Op {
                    result: Some(ValueId(4)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: ptr_u8_ty,
                        to: ptr_u32_ty,
                    },
                },
            ],
            vec![
                ValueDef {
                    ty: ref_pair_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: ptr_u8_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: ptr_pair_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: pair_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: ptr_u32_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ],
        );
        func.params = vec![ValueId(0), ValueId(1)];
        let _ = unit_ty;

        let root_name = JsName::new("entry".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            root_name.clone(),
            make_item(
                "entry",
                "app::entry",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns),
                BodySemantic::Ordinary,
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(root_name, Ok(func));

        let speed_opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
        let bv_clean = ByteViewPlan {
            raw_byte_derefs: false,
            elide_scale_scalar: true,
        };
        let clean_plan = analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv_clean);
        assert!(clean_plan.typed_heap_enabled);
        assert!(clean_plan.native_vec_enabled);
        assert!(clean_plan.native_string_enabled);
        assert!(
            !clean_plan.boxed_defs.contains(&pair_def),
            "clean byte views elide copy_one_boxed"
        );

        let bv_scalar = ByteViewPlan {
            raw_byte_derefs: false,
            elide_scale_scalar: false,
        };
        let scalar_plan =
            analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv_scalar);
        assert!(
            scalar_plan.typed_heap_enabled
                && scalar_plan.native_vec_enabled
                && scalar_plan.native_string_enabled,
            "!elide_scale_scalar without byte-to-non-scalar retypes must keep Tier A / native_vec / native_string ON"
        );
        assert!(
            scalar_plan.boxed_defs.contains(&pair_def),
            "copy_one_boxed must merge into boxed_defs when !elide_scale_scalar (lockstep with is_direct_ref_copy_cast)"
        );
    }

    #[test]
    fn unverified_byte_to_non_scalar_retype_disables_tier_a_fail_closed() {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let pair_ty = TypeId(3);
        let byte_struct_ty = TypeId(4);
        let bool_ty = TypeId(5);
        let ptr_u8_ty = TypeId(6);
        let ptr_pair_ty = TypeId(7);
        let ptr_byte_struct_ty = TypeId(8);
        let ptr_bool_ty = TypeId(9);
        let a_key = interns.intern_str("a");
        let b_key = interns.intern_str("b");
        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                bits: 8,
            },
            1,
            false,
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 20,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: a_key,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(a_key),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(b_key),
                            ty: u32_ty,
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
            8,
            true,
        ));
        interns.types.insert(make_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 21,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: a_key,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(a_key),
                        ty: u8_ty,
                        offset: 0,
                    }],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            1,
            true,
        ));
        interns.types.insert(make_desc(5, TypeKind::Bool, 1, false));
        interns.types.insert(make_ptr_desc(6, u8_ty, true, true));
        interns.types.insert(make_ptr_desc(7, pair_ty, true, true));
        interns
            .types
            .insert(make_ptr_desc(8, byte_struct_ty, true, true));
        interns.types.insert(make_ptr_desc(9, bool_ty, true, true));

        let speed_opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
        let bv_raw = ByteViewPlan {
            raw_byte_derefs: true,
            elide_scale_scalar: false,
        };

        for (label, target_ptr_ty) in [
            ("*mut u8 -> *mut Pair (unscale)", ptr_pair_ty),
            (
                "*mut u8 -> *mut ByteStruct (unscale_1_ind)",
                ptr_byte_struct_ty,
            ),
            ("*mut u8 -> *mut bool (retype)", ptr_bool_ty),
        ] {
            let mut func = empty_func(
                1,
                vec![Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ptr_u8_ty,
                        to: target_ptr_ty,
                    },
                }],
                vec![
                    ValueDef {
                        ty: ptr_u8_ty,
                        origin: OriginId(0),
                        carrier: Carrier::Baseline,
                    },
                    ValueDef {
                        ty: target_ptr_ty,
                        origin: OriginId(0),
                        carrier: Carrier::Baseline,
                    },
                ],
            );
            func.params = vec![ValueId(0)];
            let root_name = JsName::new("entry".to_owned());
            let mut table = BTreeMap::new();
            table.insert(
                root_name.clone(),
                make_item(
                    "entry",
                    "app::entry",
                    ItemKind::Fn,
                    true,
                    AllocatorProvider::Default,
                    Some(interns.clone()),
                    BodySemantic::Ordinary,
                ),
            );
            let mut funcs = BTreeMap::new();
            funcs.insert(root_name, Ok(func));

            let plan = analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv_raw);
            assert!(
                !plan.typed_heap_enabled && !plan.native_vec_enabled,
                "{label} on arbitrary param pointer must fail closed"
            );
        }
    }

    #[derive(Clone, Copy)]
    enum RawTableScenario {
        Isolated,
        PoisonedWrite,
        WithVecFromRawParts,
        TransmuteForge,
    }

    fn run_raw_table_scenario(scenario: RawTableScenario, bv: ByteViewPlan) -> HeapPlan {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let ptr_u8_ty = TypeId(3);
        let raw_table_ty = TypeId(4);
        let fake_table_ty = TypeId(5);
        let entry_ty = TypeId(6);
        let ptr_entry_ty = TypeId(7);
        let unit_ty = TypeId(8);
        let raw_table_def = DefinitionId {
            crate_id: 9,
            local_hash: 30,
        };
        let fake_table_def = DefinitionId {
            crate_id: 9,
            local_hash: 31,
        };
        let entry_def = DefinitionId {
            crate_id: 9,
            local_hash: 32,
        };
        let mask_key = interns.intern_str("mask");
        let ctrl_key = interns.intern_str("ctrl");
        let k_key = interns.intern_str("k");
        let v_key = interns.intern_str("v");
        let alloc_sym = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
        let dealloc_sym = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
        let do_alloc_sym = interns.intern_str("app$do_alloc$h2");
        let from_raw_sym = interns.intern_str("alloc$vec$rcgjs_vec_from_raw_parts$h3");

        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                bits: 8,
            },
            1,
            false,
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        interns.types.insert(make_ptr_desc(3, u8_ty, true, true));
        let make_table_desc = |id: u128, def: DefinitionId| {
            make_desc(
                id,
                TypeKind::Adt {
                    def,
                    form: NominalForm::Struct,
                    args: Vec::new(),
                    variants: vec![VariantDescriptor {
                        name: mask_key,
                        fields: vec![
                            FieldDescriptor {
                                key: FieldKey::Name(mask_key),
                                ty: u32_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(ctrl_key),
                                ty: ptr_u8_ty,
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
                8,
                true,
            )
        };
        interns.types.insert(make_table_desc(4, raw_table_def));
        interns.types.insert(make_table_desc(5, fake_table_def));
        interns.types.insert(make_desc(
            6,
            TypeKind::Adt {
                def: entry_def,
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: k_key,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_key),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(v_key),
                            ty: u32_ty,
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
            8,
            true,
        ));
        interns.types.insert(make_ptr_desc(7, entry_ty, true, true));
        interns
            .types
            .insert(make_desc(8, TypeKind::Tuple(Vec::new()), 0, false));

        // Helper `do_alloc` calls `__rust_alloc` and returns its raw pointer.
        let mut do_alloc_fn = empty_func(
            2,
            vec![Op {
                result: Some(ValueId(0)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: Callee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 1,
                        },
                        symbol: alloc_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
            }],
            vec![ValueDef {
                ty: ptr_u8_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            }],
        );
        do_alloc_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(0)));

        // Entry: builds `RawTable { mask: 0, ctrl }`, reads `t.ctrl`, casts to `*mut Entry`
        // (`unscale`), and frees via `__rust_dealloc(t.ctrl)`.
        let mut ops = vec![
            Op {
                result: Some(ValueId(1)),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
            },
            Op {
                result: Some(ValueId(2)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 9,
                                local_hash: 2,
                            },
                            instantiation: 1,
                        },
                        link_name: do_alloc_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
            },
        ];
        let ctrl_val = match scenario {
            RawTableScenario::PoisonedWrite => ValueId(0),
            _ => ValueId(2),
        };
        ops.push(Op {
            result: Some(ValueId(3)),
            origin: OriginId(0),
            kind: OpKind::Aggregate {
                ty: raw_table_ty,
                variant: 0,
                active_field: None,
                fields: vec![ValueId(1), ctrl_val],
            },
        });
        ops.push(Op {
            result: Some(ValueId(4)),
            origin: OriginId(0),
            kind: OpKind::Field {
                base: ValueId(3),
                variant: None,
                field: 1,
            },
        });
        ops.push(Op {
            result: Some(ValueId(5)),
            origin: OriginId(0),
            kind: OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: ValueId(4),
                from: ptr_u8_ty,
                to: ptr_entry_ty,
            },
        });
        ops.push(Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: Callee::Foreign {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 2,
                    },
                    symbol: dealloc_sym,
                },
                function: None,
                args: vec![ValueId(4)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
        });

        let mut values = vec![
            ValueDef {
                ty: ptr_u8_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: u32_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ptr_u8_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: raw_table_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ptr_u8_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ptr_entry_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ];
        if matches!(scenario, RawTableScenario::WithVecFromRawParts) {
            ops.push(Op {
                result: Some(ValueId(6)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 3,
                            },
                            instantiation: 1,
                        },
                        link_name: from_raw_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecFromRawParts),
                    host: None,
                },
            });
            values.push(ValueDef {
                ty: unit_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
        } else if matches!(scenario, RawTableScenario::TransmuteForge) {
            ops.push(Op {
                result: Some(ValueId(6)),
                origin: OriginId(0),
                kind: OpKind::Aggregate {
                    ty: fake_table_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(1), ValueId(0)],
                },
            });
            ops.push(Op {
                result: Some(ValueId(7)),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(6),
                    from: fake_table_ty,
                    to: raw_table_ty,
                },
            });
            values.push(ValueDef {
                ty: fake_table_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
            values.push(ValueDef {
                ty: raw_table_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
        }
        let mut entry_fn = empty_func(1, ops, values);
        entry_fn.params = vec![ValueId(0)];

        let entry_name = JsName::new("entry".to_owned());
        let do_alloc_name = JsName::new("app$do_alloc$h2".to_owned());
        let alloc_name = JsName::new("_RNvCs1_7___rustc12___rust_alloc".to_owned());
        let dealloc_name = JsName::new("_RNvCs1_7___rustc14___rust_dealloc".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            entry_name.clone(),
            make_item(
                "entry",
                "app::entry",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            do_alloc_name.clone(),
            make_item(
                "app$do_alloc$h2",
                "app::do_alloc",
                ItemKind::Fn,
                false,
                AllocatorProvider::Default,
                Some(interns),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            alloc_name,
            make_item(
                "_RNvCs1_7___rustc12___rust_alloc",
                "__rustc::__rust_alloc",
                ItemKind::Alloc,
                false,
                AllocatorProvider::Default,
                None,
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            dealloc_name,
            make_item(
                "_RNvCs1_7___rustc14___rust_dealloc",
                "__rustc::__rust_dealloc",
                ItemKind::Alloc,
                false,
                AllocatorProvider::Default,
                None,
                BodySemantic::Ordinary,
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(entry_name, Ok(entry_fn));
        funcs.insert(do_alloc_name, Ok(do_alloc_fn));

        let speed_opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
        analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv)
    }

    #[test]
    fn isolated_raw_alloc_adt_unlocks_tier_a_and_fails_closed_on_violations() {
        let bv_raw = ByteViewPlan {
            raw_byte_derefs: true,
            elide_scale_scalar: false,
        };
        let bv_clean = ByteViewPlan {
            raw_byte_derefs: false,
            elide_scale_scalar: true,
        };

        // Self-contained raw-alloc ADT (like `hashbrown::RawTableInner`): isolated!
        let iso = run_raw_table_scenario(RawTableScenario::Isolated, bv_raw);
        assert!(
            iso.raw_alloc_reachable,
            "raw_alloc_reachable must stay true so Box::drop uses t_dealloc_maybe"
        );
        assert!(
            !iso.non_rc_raw_alloc_reachable,
            "isolated raw-alloc ADT must clear non_rc_raw_alloc_reachable"
        );
        assert!(
            iso.typed_heap_enabled && iso.native_vec_enabled && iso.native_string_enabled,
            "isolated raw-alloc ADT must keep typed_heap, native_vec, and native_string ON"
        );

        // Violation A: writing an arbitrary pointer into the ADT's raw-alloc field fails closed.
        let poisoned = run_raw_table_scenario(RawTableScenario::PoisonedWrite, bv_raw);
        assert!(poisoned.non_rc_raw_alloc_reachable);
        assert!(!poisoned.typed_heap_enabled && !poisoned.native_vec_enabled);

        // Violation B: `Vec::from_raw_parts` alongside non-RC raw alloc fails closed.
        let from_raw = run_raw_table_scenario(RawTableScenario::WithVecFromRawParts, bv_raw);
        assert!(from_raw.non_rc_raw_alloc_reachable);
        assert!(!from_raw.typed_heap_enabled && !from_raw.native_vec_enabled);

        // Violation C: transmuting a forged struct into the raw-alloc ADT fails closed.
        let forged = run_raw_table_scenario(RawTableScenario::TransmuteForge, bv_raw);
        assert!(forged.non_rc_raw_alloc_reachable);
        assert!(!forged.typed_heap_enabled && !forged.native_vec_enabled);

        // Violation D: defense-in-depth requires `raw_byte_derefs == true` when isolating raw allocs.
        let no_bv = run_raw_table_scenario(RawTableScenario::Isolated, bv_clean);
        assert!(no_bv.non_rc_raw_alloc_reachable);
        assert!(!no_bv.typed_heap_enabled && !no_bv.native_vec_enabled);
    }

    #[test]
    fn native_string_decouples_from_typed_heap_and_fails_closed_on_vec_conversions() {
        let run_case = |extra_op: Option<StandardOperation>| -> HeapPlan {
            let mut interns = Interns::new();
            let unit_ty = TypeId(1);
            interns
                .types
                .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
            let dealloc_sym = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
            let hook_sym = interns.intern_str("alloc$string$hook$h5");

            let mut ops = vec![Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: Callee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 2,
                        },
                        symbol: dealloc_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
            }];
            let mut values = Vec::new();
            if let Some(std_op) = extra_op {
                ops.push(Op {
                    result: Some(ValueId(0)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 5,
                                },
                                instantiation: 1,
                            },
                            link_name: hook_sym,
                        },
                        function: None,
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(std_op),
                        host: None,
                    },
                });
                values.push(ValueDef {
                    ty: unit_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                });
            }
            let entry_fn = empty_func(1, ops, values);
            let entry_name = JsName::new("entry".to_owned());
            let dealloc_name = JsName::new("_RNvCs1_7___rustc14___rust_dealloc".to_owned());
            let mut table = BTreeMap::new();
            table.insert(
                entry_name.clone(),
                make_item(
                    "entry",
                    "app::entry",
                    ItemKind::Fn,
                    true,
                    AllocatorProvider::Default,
                    Some(interns),
                    BodySemantic::Ordinary,
                ),
            );
            table.insert(
                dealloc_name,
                make_item(
                    "_RNvCs1_7___rustc14___rust_dealloc",
                    "__rustc::__rust_dealloc",
                    ItemKind::Alloc,
                    false,
                    AllocatorProvider::Default,
                    None,
                    BodySemantic::Ordinary,
                ),
            );
            let mut funcs = BTreeMap::new();
            funcs.insert(entry_name, Ok(entry_fn));
            let speed_opts = Opts {
                optimizer: OptimizerMode::On,
                profile: Some(Profile::ReleaseSpeed),
                ..Opts::default()
            };
            analyze_reachable(
                &table,
                &funcs,
                &BTreeMap::new(),
                &speed_opts,
                ByteViewPlan {
                    raw_byte_derefs: false,
                    elide_scale_scalar: true,
                },
            )
        };

        let decoupled = run_case(None);
        assert!(!decoupled.typed_heap_enabled && !decoupled.native_vec_enabled);
        assert!(
            decoupled.native_string_enabled,
            "native_string stays ON when typed_heap/native_vec are off and no String<->Vec conversion is reached"
        );

        let into_bytes = run_case(Some(StandardOperation::NativeStrIntoBytes));
        assert!(
            !into_bytes.native_string_enabled,
            "NativeStrIntoBytes without typed_heap/native_vec must fail closed to avoid unregistered nstr_into_vec"
        );

        let from_vec = run_case(Some(StandardOperation::NativeStrFromVec));
        assert!(
            !from_vec.native_string_enabled,
            "NativeStrFromVec with unisolated non_rc_raw_alloc_reachable must fail closed"
        );
    }

    #[test]
    fn ty_effectively_needs_drop_preserves_erased_newtype_and_zst_field_drops() {
        use rcgjs_object::jir::types::TransparentField;

        let mut interns = Interns::default();
        let v_name = interns.intern_str("V");
        let table = &mut interns.types;
        let u32_ty = TypeId(1);
        let raw_ptr_ty = TypeId(2);
        let str_ty = TypeId(3);
        let box_dyn_ty = TypeId(4);
        let vec_box_dyn_ty = TypeId(5);
        let zst_drop_ty = TypeId(6);
        let wrap_zst_drop_ty = TypeId(7);
        let vec_wrap_zst_ty = TypeId(8);
        let wrap_str_ty = TypeId(9);
        let vec_wrap_str_ty = TypeId(10);
        let manually_drop_box_ty = TypeId(11);
        let vec_manually_drop_ty = TypeId(12);

        let mk_variant = |fields: Vec<FieldDescriptor>| VariantDescriptor {
            name: v_name,
            fields,
            logical_discr: 0,
            physical_tag: None,
            result_ok: false,
            saved_local_keys: Vec::new(),
        };

        table.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        table.insert(make_ptr_desc(2, u32_ty, true, false));

        let mut str_desc = make_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: Vec::new(),
                niche: None,
            },
            12,
            true,
        );
        str_desc.layout.needs_drop = true;
        str_desc.meta.candidate = RepresentationCandidate::String;
        table.insert(str_desc);

        // Newtype-erased `Box<dyn Trait>`: outer `needs_drop`/`has_own_drop` are true, while
        // `js.peeled` points to `raw_ptr_ty` (`needs_drop == false`).
        let mut box_desc = make_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                form: NominalForm::Struct,
                args: vec![u32_ty],
                variants: vec![mk_variant(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: raw_ptr_ty,
                    offset: 0,
                }])],
                niche: None,
            },
            8,
            false,
        );
        box_desc.layout.needs_drop = true;
        box_desc.layout.has_own_drop = true;
        box_desc.js.peeled = raw_ptr_ty;
        box_desc.js.transparent = Some(TransparentField {
            field: 0,
            ty: raw_ptr_ty,
        });
        table.insert(box_desc);

        // ZST with `impl Drop`.
        let mut zst_desc = make_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![mk_variant(Vec::new())],
                niche: None,
            },
            0,
            false,
        );
        zst_desc.layout.needs_drop = true;
        zst_desc.layout.has_own_drop = true;
        table.insert(zst_desc);

        // Transparent wrapper `{ x: u32, _z: ZstDrop }` with no own `Drop` impl.
        let mut wrap_zst = make_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 13,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![mk_variant(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: zst_drop_ty,
                        offset: 0,
                    },
                ])],
                niche: None,
            },
            4,
            false,
        );
        wrap_zst.layout.needs_drop = true;
        wrap_zst.layout.has_own_drop = false;
        wrap_zst.js.peeled = u32_ty;
        wrap_zst.js.transparent = Some(TransparentField {
            field: 0,
            ty: u32_ty,
        });
        table.insert(wrap_zst);

        // Transparent wrapper `struct WrapStr(String)` with no own `Drop` impl.
        let mut wrap_str = make_desc(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 14,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![mk_variant(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: str_ty,
                    offset: 0,
                }])],
                niche: None,
            },
            12,
            true,
        );
        wrap_str.layout.needs_drop = true;
        wrap_str.layout.has_own_drop = false;
        wrap_str.js.peeled = str_ty;
        wrap_str.js.transparent = Some(TransparentField {
            field: 0,
            ty: str_ty,
        });
        table.insert(wrap_str);

        // `ManuallyDrop<Box<dyn Trait>>` has `needs_drop == false`.
        let mut md_desc = make_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 15,
                },
                form: NominalForm::Struct,
                args: vec![box_dyn_ty],
                variants: vec![mk_variant(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: box_dyn_ty,
                    offset: 0,
                }])],
                niche: None,
            },
            8,
            false,
        );
        md_desc.layout.needs_drop = false;
        md_desc.js.peeled = raw_ptr_ty;
        md_desc.js.transparent = Some(TransparentField {
            field: 0,
            ty: box_dyn_ty,
        });
        table.insert(md_desc);

        for (vec_id, elem_ty) in [
            (vec_box_dyn_ty, box_dyn_ty),
            (vec_wrap_zst_ty, wrap_zst_drop_ty),
            (vec_wrap_str_ty, wrap_str_ty),
            (vec_manually_drop_ty, manually_drop_box_ty),
        ] {
            let mut v = make_desc(
                vec_id.0,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 20,
                    },
                    form: NominalForm::Struct,
                    args: vec![elem_ty],
                    variants: Vec::new(),
                    niche: None,
                },
                12,
                true,
            );
            v.layout.needs_drop = true;
            v.layout.has_own_drop = true;
            v.meta.candidate = RepresentationCandidate::Vec;
            v.meta.allocator = AllocatorIdentity::Global;
            table.insert(v);
        }

        assert!(
            ty_effectively_needs_drop(table, vec_box_dyn_ty, true, true),
            "Vec<Box<dyn Trait>> must keep drop glue when Box<dyn Trait> is newtype-erased"
        );
        assert!(
            ty_effectively_needs_drop(table, vec_wrap_zst_ty, true, true),
            "Vec<WrapZstDrop> must keep drop glue when transparent wrapper has a Drop ZST field"
        );
        assert!(
            !ty_effectively_needs_drop(table, vec_wrap_str_ty, true, true),
            "Vec<WrapStr> stays a no-op under native_string when wrapper has no own/ZST Drop"
        );
        assert!(
            ty_effectively_needs_drop(table, vec_wrap_str_ty, false, true),
            "Vec<WrapStr> still needs drop when native_string is disabled"
        );
        assert!(
            !ty_effectively_needs_drop(table, vec_manually_drop_ty, true, true),
            "Vec<ManuallyDrop<Box<dyn Trait>>> needs no drop"
        );
    }

    #[test]
    fn decoupled_fat_str_preserves_native_string_only_when_string_prov_unobserved() {
        let mut interns = Interns::new();
        interns
            .types
            .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        let root_func = empty_func(1, Vec::new(), Vec::new());
        let root_item = make_item(
            "root",
            "user::root",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns),
            BodySemantic::Ordinary,
        );
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        table.insert(JsName::new("root".into()), root_item);
        funcs.insert(JsName::new("root".into()), Ok(root_func));

        let opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            str_repr: crate::opts::StrRepr::Bytes,
            ..Opts::default()
        };
        let bv = ByteViewPlan::default();

        let decoupled = analyze_reachable_with_str_prov(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            bv,
            true,
            false,
        );
        assert!(decoupled.fat_str);
        assert!(
            decoupled.native_string_enabled,
            "fat_str=true with unobserved String provenance must keep native_string enabled"
        );

        let observed = analyze_reachable_with_str_prov(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            bv,
            true,
            true,
        );
        assert!(observed.fat_str);
        assert!(
            !observed.native_string_enabled,
            "observed String provenance must fail closed and disable native_string"
        );
    }

    #[test]
    fn dyn_unsized_zst_erasure_and_plain_box_only_soundness_and_fail_closed() {
        let build_analysis = |mode: &str| -> HeapAnalysis {
            let mut interns = Interns::new();
            let unit_ty = TypeId(1);
            let usize_ty = TypeId(2);
            let s_def = DefinitionId {
                crate_id: 9,
                local_hash: 101,
            };
            let map_def = DefinitionId {
                crate_id: 9,
                local_hash: 102,
            };
            let s_ty = TypeId(10);
            let ref_s_ty = TypeId(11);
            let ptr_s_ty = TypeId(12);
            let ptr_unit_ty = TypeId(13);
            let map_ty = TypeId(20);
            let ref_map_ty = TypeId(21);
            let ptr_map_ty = TypeId(22);
            let dyn_ty = TypeId(30);
            let ref_dyn_ty = TypeId(31);
            let ptr_dyn_ty = TypeId(32);

            interns
                .types
                .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
            interns.types.insert(make_desc(
                2,
                TypeKind::Integer {
                    signed: false,
                    bits: 32,
                },
                4,
                false,
            ));
            let s_vname = interns.intern_str("StrObj");
            interns.types.insert(make_desc(
                10,
                TypeKind::Adt {
                    def: s_def,
                    form: NominalForm::Struct,
                    args: Vec::new(),
                    variants: vec![VariantDescriptor {
                        name: s_vname,
                        fields: Vec::new(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                12,
                true,
            ));
            interns.types.insert(make_ptr_desc(11, s_ty, false, false));
            interns.types.insert(make_ptr_desc(12, s_ty, true, false));
            interns
                .types
                .insert(make_ptr_desc(13, unit_ty, true, false));

            let map_variants = if mode == "enum_boxed" {
                vec![
                    VariantDescriptor {
                        name: interns.intern_str("A"),
                        fields: Vec::new(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: interns.intern_str("B"),
                        fields: Vec::new(),
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ]
            } else {
                vec![VariantDescriptor {
                    name: interns.intern_str("Map"),
                    fields: Vec::new(),
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }]
            };
            interns.types.insert(make_desc(
                20,
                TypeKind::Adt {
                    def: map_def,
                    form: if mode == "enum_boxed" {
                        NominalForm::Enum
                    } else {
                        NominalForm::Struct
                    },
                    args: Vec::new(),
                    variants: map_variants,
                    niche: None,
                },
                16,
                true,
            ));
            interns.types.insert(make_ptr_desc(21, map_ty, false, true));
            interns.types.insert(make_ptr_desc(22, map_ty, true, true));

            let mut dyn_desc = make_desc(
                30,
                TypeKind::Dynamic {
                    principal: None,
                    auto: Vec::new(),
                },
                0,
                false,
            );
            dyn_desc.layout.sized = false;
            dyn_desc.layout.zst = false;
            interns.types.insert(dyn_desc);
            let mut ref_dyn = make_ptr_desc(31, dyn_ty, false, false);
            ref_dyn.js.pointer_form = Some(PointerForm::FatDyn);
            interns.types.insert(ref_dyn);
            let mut ptr_dyn = make_ptr_desc(32, dyn_ty, true, false);
            ptr_dyn.js.pointer_form = Some(PointerForm::FatDyn);
            interns.types.insert(ptr_dyn);

            let mk_op = |res: Option<u32>, kind: OpKind| Op {
                result: res.map(ValueId),
                origin: OriginId(0),
                kind,
            };
            let vdef = |ty: TypeId| ValueDef {
                ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            };

            let values = vec![
                vdef(ref_s_ty),    // 0: &StrObj
                vdef(ref_map_ty),  // 1: &mut Map
                vdef(ptr_unit_ty), // 2: external *const ()
                vdef(ptr_s_ty),    // 3: *const StrObj (2-step ZST erasure)
                vdef(ptr_unit_ty), // 4: *const () erased from &StrObj
                vdef(ptr_map_ty),  // 5: *mut Map (DormantMutRef)
                vdef(ref_dyn_ty),  // 6: &dyn Trait
                vdef(ptr_dyn_ty),  // 7: *const dyn Trait
                vdef(map_ty),      // 8: Map deref
                vdef(usize_ty),    // 9: bool/usize result
            ];
            let mut ops = vec![
                // 2-step `&StrObj -> *const StrObj -> *const ()` (`Argument::new_display` pattern)
                mk_op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: ref_s_ty,
                        to: ptr_s_ty,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(3),
                        from: ptr_s_ty,
                        to: ptr_unit_ty,
                    },
                ),
                // `&mut Map -> *mut Map` + read-only deref (`DormantMutRef` pattern)
                mk_op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(1),
                        from: ref_map_ty,
                        to: ptr_map_ty,
                    },
                ),
                mk_op(Some(8), OpKind::Deref(ValueId(5))),
                // `&StrObj -> &dyn Trait` (no unref unless `mode == "dyn_unref"`)
                mk_op(
                    Some(6),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: ref_s_ty,
                        to: ref_dyn_ty,
                    },
                ),
            ];
            match mode {
                "clean" | "enum_boxed" => {}
                "zst_cmp" => {
                    ops.push(mk_op(
                        Some(9),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(2),
                            r: ValueId(4),
                            ty: ptr_unit_ty,
                        },
                    ));
                }
                "dyn_unref" => {
                    ops.push(mk_op(
                        Some(7),
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(6),
                            from: ref_dyn_ty,
                            to: ptr_dyn_ty,
                        },
                    ));
                }
                "store_through" => {
                    ops.push(mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(5),
                            v: ValueId(8),
                        },
                    ));
                }
                "ptr_eq" => {
                    ops.push(mk_op(
                        Some(9),
                        OpKind::Binary {
                            op: BinaryOp::Eq,
                            l: ValueId(5),
                            r: ValueId(5),
                            ty: ptr_map_ty,
                        },
                    ));
                }
                _ => unreachable!(),
            }
            let mut root_func = empty_func(1, ops, values);
            root_func.params = vec![ValueId(0), ValueId(1), ValueId(2)];
            root_func.sig.arguments = vec![ref_s_ty, ref_map_ty, ptr_unit_ty];
            root_func.sig.result = ptr_map_ty;
            root_func.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(5)));

            let root_item = make_item(
                "root",
                "user::root",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns),
                BodySemantic::Ordinary,
            );
            let mut table = BTreeMap::new();
            let mut funcs = BTreeMap::new();
            table.insert(JsName::new("root".into()), root_item);
            funcs.insert(JsName::new("root".into()), Ok(root_func));

            let opts = Opts {
                optimizer: OptimizerMode::On,
                profile: Some(Profile::ReleaseSpeed),
                str_repr: crate::opts::StrRepr::Bytes,
                ..Opts::default()
            };
            analyze_reachable_with_str_prov_ex(
                &table,
                &funcs,
                &BTreeMap::new(),
                &opts,
                ByteViewPlan {
                    raw_byte_derefs: false,
                    elide_scale_scalar: true,
                },
                false,
                false,
            )
        };

        let clean = build_analysis("clean");
        assert!(
            clean.plain_box_only && !clean.plan.any_boxed && clean.plan.boxed_defs.is_empty(),
            "clean ZST ref-erasure + read-only DormantMutRef struct + unref-free dyn must enable plain_box_only"
        );

        let zst_cmp = build_analysis("zst_cmp");
        assert!(
            !zst_cmp.plain_box_only && zst_cmp.plan.any_boxed,
            "comparing *const () must fail closed and retain ZST-erased refs in boxed_defs"
        );

        let dyn_unref = build_analysis("dyn_unref");
        assert!(
            !dyn_unref.plain_box_only && dyn_unref.plan.any_boxed,
            "coercing &dyn Trait -> *const dyn Trait (unref) must fail closed"
        );

        let store = build_analysis("store_through");
        assert!(
            !store.plain_box_only && store.plan.any_boxed,
            "StoreThrough on *mut Map must require WeakMap box tracking"
        );

        let ptr_eq = build_analysis("ptr_eq");
        assert!(
            !ptr_eq.plain_box_only && ptr_eq.plan.any_boxed,
            "pointer equality on *mut Map must require WeakMap box tracking"
        );

        let enum_boxed = build_analysis("enum_boxed");
        assert!(
            !enum_boxed.plain_box_only && enum_boxed.plan.any_boxed,
            "multi-variant enum raw box must fail closed and keep WeakMap tracking"
        );
    }

    #[test]
    fn field_slot_borrow_of_indirect_enum_marks_container_boxed_when_addr_observed() {
        // Mirrors `slab::Slab::key_of` (`MIRES-ECO-025`): borrowing a direct non-ZST field
        // (`&entry.Occupied._0`, producing `{ $b: entry, $o: "_0" }`) from an indirect `Entry<T>`
        // and later exposing its address via `PointerExposeProvenance` (`*const T as usize`) must
        // keep `Entry` in `boxed_defs` / `needs_weakmap_box`, even when `Entry<()>` is NullNiche.
        let run_case = |expose_addr: bool, use_str_payload: bool| -> HeapAnalysis {
            let mut interns = Interns::new();
            let i32_ty = TypeId(1);
            let usize_ty = TypeId(2);
            let str_ty = TypeId(3);
            let ref_str_ty = TypeId(4);
            let payload_ty = if use_str_payload { ref_str_ty } else { i32_ty };
            let entry_def = DefinitionId {
                crate_id: 9,
                local_hash: 205,
            };
            let entry_ty = TypeId(10);
            let ref_entry_ty = TypeId(11);
            let ref_payload_ty = TypeId(12);
            let ptr_payload_ty = TypeId(13);

            interns.types.insert(make_desc(
                1,
                TypeKind::Integer {
                    signed: true,
                    bits: 32,
                },
                4,
                false,
            ));
            interns.types.insert(make_desc(
                2,
                TypeKind::Integer {
                    signed: false,
                    bits: 32,
                },
                4,
                false,
            ));
            let mut str_desc = make_desc(3, TypeKind::Str, 0, false);
            str_desc.layout.sized = false;
            interns.types.insert(str_desc);
            interns.types.insert(make_ptr_desc(4, str_ty, false, false));

            let v_vacant = interns.intern_str("Vacant");
            let v_occupied = interns.intern_str("Occupied");
            let mut entry_desc = make_desc(
                10,
                TypeKind::Adt {
                    def: entry_def,
                    form: NominalForm::Enum,
                    args: vec![payload_ty],
                    variants: vec![
                        VariantDescriptor {
                            name: v_vacant,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: usize_ty,
                                offset: 4,
                            }],
                            logical_discr: 0,
                            physical_tag: None,
                            result_ok: false,
                            saved_local_keys: Vec::new(),
                        },
                        VariantDescriptor {
                            name: v_occupied,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: payload_ty,
                                offset: 4,
                            }],
                            logical_discr: 1,
                            physical_tag: None,
                            result_ok: false,
                            saved_local_keys: Vec::new(),
                        },
                    ],
                    niche: None,
                },
                8,
                true,
            );
            entry_desc.js.enum_repr =
                Some(rcgjs_object::jir::types::EnumRepr::IntTag { fieldless: false });
            interns.types.insert(entry_desc);
            interns
                .types
                .insert(make_ptr_desc(11, entry_ty, false, false));
            interns
                .types
                .insert(make_ptr_desc(12, payload_ty, false, false));
            interns
                .types
                .insert(make_ptr_desc(13, payload_ty, true, false));

            let mk_op = |res: Option<u32>, kind: OpKind| Op {
                result: res.map(ValueId),
                origin: OriginId(0),
                kind,
            };
            let mk_val = |ty: TypeId| ValueDef {
                ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            };

            let mut values = vec![
                mk_val(ref_entry_ty),
                mk_val(ref_payload_ty),
                mk_val(ptr_payload_ty),
                mk_val(usize_ty),
            ];
            let mut ops = vec![
                mk_op(
                    Some(1),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Downcast { variant: 1 },
                            Proj::Field {
                                field: 0,
                                ty: payload_ty,
                            },
                        ],
                        mutable: false,
                    },
                ),
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(1),
                        from: ref_payload_ty,
                        to: ptr_payload_ty,
                    },
                ),
            ];
            if expose_addr {
                ops.push(mk_op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(2),
                        from: ptr_payload_ty,
                        to: usize_ty,
                    },
                ));
            } else {
                values.pop();
            }
            let mut root_func = empty_func(1, ops, values);
            root_func.params = vec![ValueId(0)];
            root_func.sig.arguments = vec![ref_entry_ty];
            root_func.sig.result = if expose_addr {
                usize_ty
            } else {
                ref_payload_ty
            };
            root_func.blocks[RBlockId(0)].term =
                RTerm::Return(Some(if expose_addr { ValueId(3) } else { ValueId(1) }));

            let root_item = make_item(
                "root",
                "user::root",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns),
                BodySemantic::Ordinary,
            );
            let mut table = BTreeMap::new();
            let mut funcs = BTreeMap::new();
            table.insert(JsName::new("root".into()), root_item);
            funcs.insert(JsName::new("root".into()), Ok(root_func));

            let opts = Opts {
                optimizer: OptimizerMode::On,
                profile: Some(Profile::ReleaseSpeed),
                str_repr: crate::opts::StrRepr::Bytes,
                ..Opts::default()
            };
            analyze_reachable_with_str_prov_ex(
                &table,
                &funcs,
                &BTreeMap::new(),
                &opts,
                ByteViewPlan {
                    raw_byte_derefs: false,
                    elide_scale_scalar: true,
                },
                false,
                false,
            )
        };

        let entry_def = DefinitionId {
            crate_id: 9,
            local_hash: 205,
        };
        let i32_exposed = run_case(true, false);
        assert!(
            i32_exposed.plan.boxed_defs.contains(&entry_def),
            "exposing address of borrowed &i32 field must keep Entry in boxed_defs"
        );
        let str_exposed = run_case(true, true);
        assert!(
            str_exposed.plan.boxed_defs.contains(&entry_def),
            "exposing address of borrowed &&str field must keep Entry in boxed_defs"
        );
        let unobserved = run_case(false, false);
        assert!(
            !unobserved.plan.boxed_defs.contains(&entry_def),
            "borrowing &i32 field without observing pointer address must NOT poison boxed_defs"
        );
    }

    #[test]
    fn zst_field_borrow_only_boxes_container_when_raw_zst_addr_observed() {
        let zst_def = DefinitionId {
            crate_id: 9,
            local_hash: 301,
        };
        let entry_def = DefinitionId {
            crate_id: 9,
            local_hash: 302,
        };
        let run_case = |observe_via_raw_deref: bool| {
            let mut interns = Interns::new();
            let usize_ty = TypeId(1);
            let zst_ty = TypeId(2);
            let entry_ty = TypeId(10);
            let ref_entry_ty = TypeId(11);
            let ref_zst_ty = TypeId(12);
            let ptr_zst_ty = TypeId(13);

            interns.types.insert(make_desc(
                1,
                TypeKind::Integer {
                    signed: false,
                    bits: 64,
                },
                8,
                false,
            ));
            let z_name = interns.intern_str("ZstMarker");
            let mut zst_desc = make_desc(
                2,
                TypeKind::Adt {
                    def: zst_def,
                    form: NominalForm::Struct,
                    args: vec![],
                    variants: vec![VariantDescriptor {
                        name: z_name,
                        fields: vec![],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                0,
                false,
            );
            zst_desc.layout.zst = true;
            interns.types.insert(zst_desc);

            let v_vacant = interns.intern_str("Vacant");
            let v_tag = interns.intern_str("Tag");
            let mut entry_desc = make_desc(
                10,
                TypeKind::Adt {
                    def: entry_def,
                    form: NominalForm::Enum,
                    args: vec![],
                    variants: vec![
                        VariantDescriptor {
                            name: v_vacant,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: usize_ty,
                                offset: 8,
                            }],
                            logical_discr: 0,
                            physical_tag: None,
                            result_ok: false,
                            saved_local_keys: Vec::new(),
                        },
                        VariantDescriptor {
                            name: v_tag,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: zst_ty,
                                offset: 0,
                            }],
                            logical_discr: 1,
                            physical_tag: None,
                            result_ok: false,
                            saved_local_keys: Vec::new(),
                        },
                    ],
                    niche: None,
                },
                16,
                true,
            );
            entry_desc.js.enum_repr =
                Some(rcgjs_object::jir::types::EnumRepr::IntTag { fieldless: false });
            interns.types.insert(entry_desc);
            interns
                .types
                .insert(make_ptr_desc(11, entry_ty, false, false));
            interns
                .types
                .insert(make_ptr_desc(12, zst_ty, false, false));
            interns.types.insert(make_ptr_desc(13, zst_ty, true, false));

            let mk_op = |res: Option<u32>, kind: OpKind| Op {
                result: res.map(ValueId),
                origin: OriginId(0),
                kind,
            };
            let mk_val = |ty: TypeId| ValueDef {
                ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            };

            let mut values = vec![
                mk_val(ref_entry_ty),
                mk_val(ref_zst_ty),
                mk_val(ptr_zst_ty),
                mk_val(usize_ty),
            ];
            let mut ops = vec![mk_op(
                Some(1),
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: zst_ty,
                        },
                    ],
                    mutable: false,
                },
            )];
            if observe_via_raw_deref {
                ops.push(mk_op(
                    Some(2),
                    OpKind::RawView {
                        root: Root::Value(ValueId(1)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ));
                ops.push(mk_op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(2),
                        from: ptr_zst_ty,
                        to: usize_ty,
                    },
                ));
            } else {
                values.truncate(2);
            }
            let mut root_func = empty_func(1, ops, values);
            root_func.params = vec![ValueId(0)];
            root_func.sig.arguments = vec![ref_entry_ty];
            root_func.sig.result = if observe_via_raw_deref {
                usize_ty
            } else {
                ref_zst_ty
            };
            root_func.blocks[RBlockId(0)].term = RTerm::Return(Some(if observe_via_raw_deref {
                ValueId(3)
            } else {
                ValueId(1)
            }));

            let types_copy = interns.types.clone();
            let root_item = make_item(
                "root",
                "user::root",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns),
                BodySemantic::Ordinary,
            );
            let mut table = BTreeMap::new();
            let mut funcs = BTreeMap::new();
            table.insert(JsName::new("root".into()), root_item);
            funcs.insert(JsName::new("root".into()), Ok(root_func));

            let opts = Opts {
                optimizer: OptimizerMode::On,
                profile: Some(Profile::ReleaseSpeed),
                str_repr: crate::opts::StrRepr::Bytes,
                ..Opts::default()
            };
            let analysis = analyze_reachable_with_str_prov_ex(
                &table,
                &funcs,
                &BTreeMap::new(),
                &opts,
                ByteViewPlan {
                    raw_byte_derefs: false,
                    elide_scale_scalar: true,
                },
                false,
                false,
            );
            (analysis, types_copy, zst_ty)
        };

        let (unobserved, types_u, zst_ty_u) = run_case(false);
        assert!(
            !unobserved.plan.boxed_defs.contains(&entry_def),
            "borrowing &ZstMarker without raw pointer observation must NOT box container"
        );
        assert!(
            !unobserved.plan.zst_field_needs_addr(&types_u, zst_ty_u),
            "unobserved ZstMarker must NOT request __rt.box in place.rs::step_field"
        );

        let (observed, types_o, zst_ty_o) = run_case(true);
        assert!(
            observed.plan.boxed_defs.contains(&entry_def),
            "RawView [Deref] + expose provenance on &ZstMarker must mark enclosing enum boxed"
        );
        assert!(
            observed.plan.zst_field_needs_addr(&types_o, zst_ty_o),
            "observed ZstMarker must preserve container address in place.rs::step_field"
        );
    }

    #[test]
    fn peeled_typed_array_kind_accepts_safe_wrappers_and_rejects_unsafe_ones() {
        use rcgjs_object::jir::interns::StrId;
        use rcgjs_object::jir::types::{
            BoundaryKind, EnumRepr, FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts,
            LayoutFacts, NominalDiscriminant, NominalForm, PinnedBoundary, RepresentationCandidate,
            TransparentField, TypeMeta, VariantDescriptor,
        };

        let base_js = |peeled: TypeId| JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            pointer_form: None,
            byte_element: false,
            enum_repr: None,
            unsized_tail: None,
            fields: Vec::new(),
            is_primitive_enum: false,
        };

        let mut interns = Interns::new();
        let s_f0 = interns.intern_str("_0");
        let s_a = interns.intern_str("A");
        let s_b = interns.intern_str("B");
        let s_unsafe_cell = interns.intern_str("UnsafeCell");
        let s_sync_unsafe = interns.intern_str("SyncUnsafeCell");
        let s_opaque_cell = interns.intern_str("std::cell::UnsafeCell<u32>");

        let mk_prim = |id: u32, kind: TypeKind, size: u64| {
            let mut js = base_js(TypeId(id as u128));
            if let TypeKind::Integer { signed, bits } = kind {
                js.int = Some(IntFacts {
                    signed,
                    bits,
                    repr: if bits > 32 {
                        IntRepr::BigInt
                    } else {
                        IntRepr::Number
                    },
                });
            }
            TypeDescriptor {
                id: TypeId(id as u128),
                name: None,
                kind,
                layout: LayoutFacts {
                    size: Some(size),
                    align: Some(size),
                    sized: true,
                    ..Default::default()
                },
                meta: TypeMeta::default(),
                js,
            }
        };

        let t_u8 = TypeId(1);
        let t_u16 = TypeId(2);
        let t_u32 = TypeId(3);
        let t_i32 = TypeId(4);
        let t_f32 = TypeId(5);
        let t_f64 = TypeId(6);
        let t_u64 = TypeId(7);
        let t_char = TypeId(8);
        let t_pattern = TypeId(9);
        let t_small_idx = TypeId(10);
        let t_state_id = TypeId(11);
        let t_nonmax = TypeId(12);
        let t_num_i16 = TypeId(13);
        let t_num_u64 = TypeId(14);
        let t_inttag_u8 = TypeId(15);
        let t_inttag_nonzero = TypeId(16);
        let t_inttag_payload = TypeId(17);
        let t_null_niche = TypeId(18);
        let t_host = TypeId(19);
        let t_boundary_kind = TypeId(20);
        let t_candidate = TypeId(21);
        let t_maybe_uninit = TypeId(22);
        let t_unsafe_cell = TypeId(23);
        let t_sync_unsafe_cell = TypeId(24);
        let t_empty_variants_cell = TypeId(25);
        let t_needs_drop = TypeId(26);
        let t_own_drop = TypeId(27);
        let t_misaligned = TypeId(28);
        let t_wrong_size = TypeId(29);
        let t_wrap_unsafe_cell = TypeId(30);

        interns.types.insert(mk_prim(
            1,
            TypeKind::Integer {
                signed: false,
                bits: 8,
            },
            1,
        ));
        interns.types.insert(mk_prim(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 16,
            },
            2,
        ));
        interns.types.insert(mk_prim(
            3,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
        ));
        interns.types.insert(mk_prim(
            4,
            TypeKind::Integer {
                signed: true,
                bits: 32,
            },
            4,
        ));
        interns
            .types
            .insert(mk_prim(5, TypeKind::Float { bits: 32 }, 4));
        interns
            .types
            .insert(mk_prim(6, TypeKind::Float { bits: 64 }, 8));
        interns.types.insert(mk_prim(
            7,
            TypeKind::Integer {
                signed: false,
                bits: 64,
            },
            8,
        ));
        interns.types.insert(mk_prim(8, TypeKind::Char, 4));
        interns
            .types
            .insert(mk_prim(9, TypeKind::Pattern(t_u32), 4));

        let mk_wrap =
            |id: TypeId, inner: TypeId, peeled: TypeId, vname: StrId, size: u64, align: u64| {
                TypeDescriptor {
                    id,
                    name: Some(vname),
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 1,
                            local_hash: id.0 as u64,
                        },
                        args: Vec::new(),
                        form: NominalForm::Struct,
                        variants: vec![VariantDescriptor {
                            name: vname,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Transparent,
                                ty: inner,
                                offset: 0,
                            }],
                            logical_discr: 0,
                            physical_tag: None,
                            result_ok: false,
                            saved_local_keys: Vec::new(),
                        }],
                        niche: None,
                    },
                    layout: LayoutFacts {
                        size: Some(size),
                        align: Some(align),
                        sized: true,
                        ..Default::default()
                    },
                    meta: TypeMeta::default(),
                    js: {
                        let mut js = base_js(peeled);
                        js.transparent = Some(TransparentField {
                            field: 0,
                            ty: inner,
                        });
                        js
                    },
                }
            };

        interns
            .types
            .insert(mk_wrap(t_small_idx, t_u32, t_u32, s_a, 4, 4));
        interns
            .types
            .insert(mk_wrap(t_state_id, t_small_idx, t_u32, s_a, 4, 4));
        interns
            .types
            .insert(mk_wrap(t_nonmax, t_pattern, t_u32, s_a, 4, 4));

        let mk_enum =
            |id: TypeId, size: u64, repr: EnumRepr, tags: &[(i128, u128)], payload: bool| {
                let variants = tags
                    .iter()
                    .enumerate()
                    .map(|(i, &(logical, phys))| VariantDescriptor {
                        name: if i == 0 { s_a } else { s_b },
                        fields: if payload && i == 1 {
                            vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 4,
                            }]
                        } else {
                            Vec::new()
                        },
                        logical_discr: logical,
                        physical_tag: Some(NominalDiscriminant {
                            bits: phys,
                            bytes: size as u8,
                        }),
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    })
                    .collect();
                TypeDescriptor {
                    id,
                    name: Some(s_a),
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 2,
                            local_hash: id.0 as u64,
                        },
                        args: Vec::new(),
                        form: NominalForm::Enum,
                        variants,
                        niche: None,
                    },
                    layout: LayoutFacts {
                        size: Some(size),
                        align: Some(size),
                        sized: true,
                        ..Default::default()
                    },
                    meta: TypeMeta::default(),
                    js: {
                        let mut js = base_js(id);
                        js.enum_repr = Some(repr);
                        js
                    },
                }
            };

        interns.types.insert(mk_enum(
            t_num_i16,
            2,
            EnumRepr::Number {
                bits: 16,
                signed: true,
            },
            &[(0, 0), (1, 1)],
            false,
        ));
        interns.types.insert(mk_enum(
            t_num_u64,
            8,
            EnumRepr::Number {
                bits: 64,
                signed: false,
            },
            &[(0, 0), (1, 1)],
            false,
        ));
        interns.types.insert(mk_enum(
            t_inttag_u8,
            1,
            EnumRepr::IntTag { fieldless: true },
            &[(0, 0), (1, 1)],
            false,
        ));
        // Variant 0 has physical tag 1, variant 1 has physical tag 0 -> zeroed bytes map to variant 1!
        interns.types.insert(mk_enum(
            t_inttag_nonzero,
            1,
            EnumRepr::IntTag { fieldless: true },
            &[(1, 1), (0, 0)],
            false,
        ));
        interns.types.insert(mk_enum(
            t_inttag_payload,
            8,
            EnumRepr::IntTag { fieldless: false },
            &[(0, 0), (1, 1)],
            true,
        ));
        interns.types.insert(mk_enum(
            t_null_niche,
            4,
            EnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
            },
            &[(0, 0), (1, 1)],
            true,
        ));

        let mut d_host = mk_wrap(t_host, t_u32, t_u32, s_a, 4, 4);
        d_host.meta.boundary = PinnedBoundary::Host;
        interns.types.insert(d_host);

        let mut d_bk = mk_wrap(t_boundary_kind, t_u32, t_u32, s_a, 4, 4);
        d_bk.meta.boundary_kind = BoundaryKind::Option;
        interns.types.insert(d_bk);

        let mut d_cand = mk_wrap(t_candidate, t_u32, t_u32, s_a, 4, 4);
        d_cand.meta.candidate = RepresentationCandidate::Vec;
        interns.types.insert(d_cand);

        let mut d_mu = mk_wrap(t_maybe_uninit, t_u32, t_u32, s_a, 4, 4);
        d_mu.js.crosses_transparent_union = true;
        interns.types.insert(d_mu);

        interns
            .types
            .insert(mk_wrap(t_unsafe_cell, t_u32, t_u32, s_unsafe_cell, 4, 4));
        interns.types.insert(mk_wrap(
            t_sync_unsafe_cell,
            t_u32,
            t_u32,
            s_sync_unsafe,
            4,
            4,
        ));
        let mut d_empty_cell = mk_wrap(t_empty_variants_cell, t_u32, t_u32, s_opaque_cell, 4, 4);
        if let TypeKind::Adt { variants, .. } = &mut d_empty_cell.kind {
            variants.clear();
        }
        interns.types.insert(d_empty_cell);
        interns
            .types
            .insert(mk_wrap(t_wrap_unsafe_cell, t_unsafe_cell, t_u32, s_a, 4, 4));

        let mut d_nd = mk_wrap(t_needs_drop, t_u32, t_u32, s_a, 4, 4);
        d_nd.layout.needs_drop = true;
        interns.types.insert(d_nd);

        let mut d_od = mk_wrap(t_own_drop, t_u32, t_u32, s_a, 4, 4);
        d_od.layout.has_own_drop = true;
        interns.types.insert(d_od);

        // Over-aligned `#[repr(align(16))] struct Aligned(u32)` -> size=16, align=16 != 4.
        interns
            .types
            .insert(mk_wrap(t_misaligned, t_u32, t_u32, s_a, 4, 16));
        interns
            .types
            .insert(mk_wrap(t_wrong_size, t_u32, t_u32, s_a, 8, 4));

        // Positive cases:
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_u8),
            Some((0, 1))
        );
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_u16),
            Some((2, 2))
        );
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_u32),
            Some((4, 4))
        );
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_i32),
            Some((5, 4))
        );
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_f32),
            Some((6, 4))
        );
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_f64),
            Some((7, 8))
        );
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_char),
            Some((4, 4))
        );
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_pattern),
            Some((4, 4))
        );
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_small_idx),
            Some((4, 4))
        );
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_state_id),
            Some((4, 4))
        );
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_nonmax),
            Some((4, 4))
        );
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_num_i16),
            Some((3, 2))
        );
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_inttag_u8),
            Some((0, 1))
        );
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, t_inttag_nonzero),
            Some((0, 1))
        );

        // Zeroed soundness checks:
        assert!(ta_zero_is_numeric_zero(&interns.types, &interns, t_u32));
        assert!(ta_zero_is_numeric_zero(&interns.types, &interns, t_char));
        assert!(ta_zero_is_numeric_zero(
            &interns.types,
            &interns,
            t_state_id
        ));
        assert!(ta_zero_is_numeric_zero(&interns.types, &interns, t_num_i16));
        assert!(ta_zero_is_numeric_zero(
            &interns.types,
            &interns,
            t_inttag_u8
        ));
        assert!(
            !ta_zero_is_numeric_zero(&interns.types, &interns, t_inttag_nonzero),
            "fieldless IntTag whose zero-byte variant is index 1 must NOT use bare zeroed TypedArray"
        );

        // Negative / fail-closed cases:
        for (label, ty) in [
            ("u64", t_u64),
            ("64-bit EnumRepr::Number", t_num_u64),
            ("payload IntTag", t_inttag_payload),
            ("NullNiche", t_null_niche),
            ("PinnedBoundary::Host", t_host),
            ("BoundaryKind != None", t_boundary_kind),
            ("RepresentationCandidate != None", t_candidate),
            ("MaybeUninit / crosses_transparent_union", t_maybe_uninit),
            ("UnsafeCell", t_unsafe_cell),
            ("SyncUnsafeCell", t_sync_unsafe_cell),
            ("empty-variants UnsafeCell", t_empty_variants_cell),
            ("wrapper around UnsafeCell", t_wrap_unsafe_cell),
            ("needs_drop", t_needs_drop),
            ("has_own_drop", t_own_drop),
            ("misaligned align != bytes", t_misaligned),
            ("mismatched size != bytes", t_wrong_size),
        ] {
            assert_eq!(
                peeled_typed_array_kind(&interns.types, &interns, ty),
                None,
                "{label} must be rejected by peeled_typed_array_kind"
            );
        }
    }

    #[test]
    fn slice_elem_raw_ptr_does_not_poison_unrelated_struct_with_same_scalar_field() {
        let run_case = |cast_param_ref: bool| {
            let mut interns = Interns::default();
            let u8_ty = TypeId(1);
            let slice_u8_ty = TypeId(2);
            let ref_slice_u8_ty = TypeId(3);
            let ref_u8_ty = TypeId(4);
            let ptr_u8_ty = TypeId(5);
            let usize_ty = TypeId(6);
            let change_ty = TypeId(7);
            let ref_change_ty = TypeId(8);
            interns.types.insert(make_desc(
                1,
                TypeKind::Integer {
                    signed: false,
                    bits: 8,
                },
                1,
                false,
            ));
            let mut slice_desc = make_desc(2, TypeKind::Slice(u8_ty), 0, true);
            slice_desc.layout.size = None;
            interns.types.insert(slice_desc);
            interns
                .types
                .insert(make_ptr_desc(3, slice_u8_ty, false, false));
            interns.types.insert(make_ptr_desc(4, u8_ty, false, false));
            interns.types.insert(make_ptr_desc(5, u8_ty, true, false));
            interns.types.insert(make_desc(
                6,
                TypeKind::Integer {
                    signed: false,
                    bits: 32,
                },
                4,
                false,
            ));
            let change_def = DefinitionId {
                crate_id: 90,
                local_hash: 9001,
            };
            let c_name = interns.intern_str("Change");
            let k_name = interns.intern_str("kind");
            let cnt_name = interns.intern_str("count");
            interns.types.insert(make_desc(
                7,
                TypeKind::Adt {
                    def: change_def,
                    form: NominalForm::Struct,
                    args: vec![],
                    variants: vec![VariantDescriptor {
                        name: c_name,
                        fields: vec![
                            FieldDescriptor {
                                key: FieldKey::Name(k_name),
                                ty: u8_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(cnt_name),
                                ty: usize_ty,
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
                8,
                true,
            ));
            interns
                .types
                .insert(make_ptr_desc(8, change_ty, false, false));

            let mk_op = |res: Option<u32>, kind: OpKind| Op {
                result: res.map(ValueId),
                origin: OriginId(0),
                kind,
            };
            let mk_val = |ty: TypeId| ValueDef {
                ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            };

            let mut ops = vec![mk_op(
                Some(3),
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: u8_ty,
                        },
                    ],
                    mutable: false,
                },
            )];
            let values = vec![
                mk_val(ref_change_ty),
                mk_val(ref_slice_u8_ty),
                mk_val(ref_u8_ty),
                mk_val(ref_u8_ty),
                mk_val(ptr_u8_ty),
                mk_val(usize_ty),
            ];
            if cast_param_ref {
                ops.push(mk_op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(2),
                        from: ref_u8_ty,
                        to: ptr_u8_ty,
                    },
                ));
            } else {
                ops.push(mk_op(
                    Some(4),
                    OpKind::RawView {
                        root: Root::Value(ValueId(1)),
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
                ));
            }
            ops.push(mk_op(
                Some(5),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(4),
                    from: ptr_u8_ty,
                    to: usize_ty,
                },
            ));
            let mut root_func = empty_func(1, ops, values);
            root_func.params = vec![ValueId(0), ValueId(1), ValueId(2)];
            root_func.sig.arguments = vec![ref_change_ty, ref_slice_u8_ty, ref_u8_ty];
            root_func.sig.result = usize_ty;
            root_func.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(5)));

            let root_item = make_item(
                "root",
                "user::root",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns),
                BodySemantic::Ordinary,
            );
            let mut table = BTreeMap::new();
            let mut funcs = BTreeMap::new();
            table.insert(JsName::new("root".into()), root_item);
            funcs.insert(JsName::new("root".into()), Ok(root_func));
            let opts = Opts {
                optimizer: OptimizerMode::On,
                profile: Some(Profile::ReleaseSpeed),
                str_repr: crate::opts::StrRepr::Bytes,
                ..Opts::default()
            };
            (
                analyze_reachable_with_str_prov_ex(
                    &table,
                    &funcs,
                    &BTreeMap::new(),
                    &opts,
                    ByteViewPlan {
                        raw_byte_derefs: false,
                        elide_scale_scalar: true,
                    },
                    false,
                    false,
                ),
                change_def,
            )
        };

        let (slice_only, change_def) = run_case(false);
        assert!(
            !slice_only.plan.boxed_defs.contains(&change_def),
            "&raw const slice[0] address observation must NOT poison unrelated struct with a u8 field"
        );
        let (param_cast, change_def2) = run_case(true);
        assert!(
            param_cast.plan.boxed_defs.contains(&change_def2),
            "opaque &u8 parameter cast to *const u8 and address-observed MUST keep struct boxed"
        );
    }
}
