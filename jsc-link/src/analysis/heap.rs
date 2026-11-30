//! Whole-program heap & box-tracking analysis for Phase 3 (Tier A typed native heap).
//!
//! Computes two conservative whole-program facts over items reachable from the link roots:
//! 1. **Tier A typed-heap legality and raw-alloc reachability** (`typed_heap_enabled`,
//!    `raw_alloc_reachable`, `non_rc_raw_alloc_reachable`):
//!    - `typed_heap_enabled` holds when `opts.is_optimized()` and the program uses the
//!      default allocator (`AllocatorProvider::Default`) and has zero wide-to-byte aliasing
//!      (`!byte_views.raw_byte_derefs && byte_views.elide_scale_scalar`).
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

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::ControlFlow;

use rcgjs_object::item::AllocatorProvider;
use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::repr::{Carrier, Func, OpKind, Proj, Root, ValueId};
use rcgjs_object::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, Callee, CastKind, ConstTree, DefinitionId, DropGlue,
};
use rcgjs_object::jir::types::{
    AllocatorIdentity, FieldKey, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};
use rcgjs_object::object::ItemKind;

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::reach::{self, ReachPolicy};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::native_types::NativeBody;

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
    /// slices (forcing `native_string_enabled = false` and keeping `fast_str_op` bodies live).
    pub fat_str: bool,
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
}

impl ReachPolicy<JsName> for FilterReprPolicy<'_> {
    fn expand(&mut self, name: &JsName, enqueue: &mut dyn FnMut(JsName)) {
        let Some(item) = self.table.get(name) else {
            return;
        };
        if self.heap.skips_hook(Some(item)) || reach::is_host_delegated_body(item, false) {
            return;
        }
        let mode = ReachMode {
            typed_heap_enabled: self.heap.typed_heap_enabled,
            skip_native_string: self.heap.native_string_enabled,
            skip_native_vec: self.heap.native_vec_enabled,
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

    let mut policy = FilterReprPolicy {
        table,
        funcs,
        live,
        heap,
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
    analyze_reachable_with_fat_str(table, funcs, native_bodies, opts, byte_views, false)
}

/// Computes the conservative whole-program [`HeapPlan`] over items reachable from program roots,
/// respecting selective fat-slice `&str` promotion (`fat_str`).
pub fn analyze_reachable_with_fat_str(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    byte_views: ByteViewPlan,
    fat_str: bool,
) -> HeapPlan {
    let allocator_provider = table
        .values()
        .fold(AllocatorProvider::Unknown, |acc, item| {
            acc.merge(item.allocator_provider)
        });
    let mut typed_heap_enabled = opts.is_optimized()
        && allocator_provider == AllocatorProvider::Default
        && !byte_views.raw_byte_derefs
        && byte_views.elide_scale_scalar;
    let mut skip_native_string =
        !fat_str && typed_heap_enabled && crate::lower::bstr::enabled_for(opts);
    let mut skip_native_vec = typed_heap_enabled;

    loop {
        let mode = ReachMode {
            typed_heap_enabled,
            skip_native_string,
            skip_native_vec,
            fat_str,
        };
        let (plan, string_internally_accessed, vec_internally_accessed) =
            run_reachability(table, funcs, native_bodies, opts, mode);
        // When non-Rc/Arc user code directly calls raw `__rust_alloc` / `__rust_dealloc` /
        // `__rust_realloc` (e.g. `Box::into_raw` freed via `alloc::alloc::dealloc`), keep all
        // `Box` and `RawVec` allocations on the unified `_blocks`-registered heap so every
        // pointer obeys one coherent deallocation contract.
        let next_typed = typed_heap_enabled && !plan.non_rc_raw_alloc_reachable;
        let next_string = next_typed && skip_native_string && !string_internally_accessed;
        let next_vec = next_typed
            && skip_native_vec
            && !vec_internally_accessed
            && !plan.non_rc_raw_alloc_reachable;
        if next_typed == typed_heap_enabled
            && next_string == skip_native_string
            && next_vec == skip_native_vec
        {
            return plan;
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
    typed_heap_enabled: bool,
    skip_native_string: bool,
    skip_native_vec: bool,
    fat_str: bool,
    bfs: TwoColorBfs,
    raw_alloc_reachable: bool,
    non_rc_raw_alloc_reachable: bool,
    boxed: BoxedSet,
    copy_one_boxed: BoxedSet,
    tail_adts: BoxedSet,
    raw_field_projected: BoxedSet,
    string_internally_accessed: bool,
    vec_internally_accessed: bool,
    packed_arr_candidates: BTreeSet<TypeId>,
    packed_arr_disqualified: BTreeSet<TypeId>,
    all_packed_arr_disqualified: bool,
    scanned_funcs: BTreeSet<JsName>,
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
        if self.scanned_funcs.insert(name.clone()) {
            let is_drop_glue = matches!(
                item.jir.body.as_ref().map(|b| &b.semantic),
                Some(BodySemantic::DropGlue(_))
            );
            scan_func_for_boxes(
                func,
                &interns.types,
                interns,
                is_drop_glue,
                &mut self.boxed,
                &mut self.copy_one_boxed,
                &mut self.tail_adts,
                &mut self.raw_field_projected,
            );
            if self.skip_native_string && func_uses_string_internals(func, &interns.types, interns)
            {
                self.string_internally_accessed = true;
            }
            if self.skip_native_vec {
                if !is_global_vec_drop_glue(Some(item))
                    && func_uses_vec_internals(func, &interns.types, interns)
                {
                    self.vec_internally_accessed = true;
                }
                scan_func_for_packed_arr_vecs(
                    func,
                    &interns.types,
                    &mut self.packed_arr_candidates,
                    &mut self.packed_arr_disqualified,
                );
            }
        }
        // Traverse callees from JIR so we skip dead fallback bodies of intercepted
        // `StandardOperation::is_typed_heap()` / `is_native_string()` / `is_native_vec()` calls when enabled.
        let mode = ReachMode {
            typed_heap_enabled: self.typed_heap_enabled,
            skip_native_string: self.skip_native_string,
            skip_native_vec: self.skip_native_vec,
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
            if item.js.contains("__rt.alloc(")
                || item.js.contains("__rt.alloc_zeroed(")
                || item.js.contains("__rt.realloc(")
                || item.js.contains("__rt.dealloc(")
            {
                self.raw_alloc_reachable = true;
                if next_non_rc {
                    self.non_rc_raw_alloc_reachable = true;
                }
            }
            if item.js.contains("__rt.box(")
                || item.js.contains("__rt.unref(")
                || item.js.contains("__rt.tail_ref(")
                || item.js.contains("__rt.tail_slice(")
            {
                self.boxed.all_adts_boxed = true;
                self.boxed.all_non_adt_boxed = true;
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

    fn into_plan(mut self) -> (HeapPlan, bool, bool) {
        if !self.typed_heap_enabled || self.non_rc_raw_alloc_reachable {
            self.boxed.merge(self.copy_one_boxed);
        }
        if self.raw_alloc_reachable {
            self.boxed.merge(self.tail_adts);
        }
        let any_boxed = self.boxed.any_boxed();
        let native_vec_enabled = self.skip_native_vec
            && !self.vec_internally_accessed
            && !self.non_rc_raw_alloc_reachable;
        let packed_arr_vec_types = if native_vec_enabled && !self.all_packed_arr_disqualified {
            self.packed_arr_candidates
                .into_iter()
                .filter(|ty| !self.packed_arr_disqualified.contains(ty))
                .collect()
        } else {
            BTreeSet::new()
        };
        (
            HeapPlan {
                typed_heap_enabled: self.typed_heap_enabled,
                native_string_enabled: self.skip_native_string && !self.string_internally_accessed,
                native_vec_enabled,
                raw_alloc_reachable: self.raw_alloc_reachable,
                non_rc_raw_alloc_reachable: self.non_rc_raw_alloc_reachable,
                any_boxed,
                boxed_defs: self.boxed.boxed_defs,
                boxed_non_adt_keys: self.boxed.boxed_non_adt_keys,
                all_non_adt_boxed: self.boxed.all_non_adt_boxed,
                all_adts_boxed: self.boxed.all_adts_boxed,
                raw_field_projected_defs: self.raw_field_projected.boxed_defs,
                raw_field_projected_non_adt_keys: self.raw_field_projected.boxed_non_adt_keys,
                smi_u32_fields: BTreeSet::new(),
                packed_arr_vec_types,
                fat_str: self.fat_str,
            },
            self.string_internally_accessed,
            self.vec_internally_accessed,
        )
    }
}

#[derive(Clone, Copy)]
struct ReachMode {
    typed_heap_enabled: bool,
    skip_native_string: bool,
    skip_native_vec: bool,
    fat_str: bool,
}

fn run_reachability(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    opts: &Opts,
    mode: ReachMode,
) -> (HeapPlan, bool, bool) {
    let mut state = HeapReachState {
        table,
        funcs,
        native_bodies,
        typed_heap_enabled: mode.typed_heap_enabled,
        skip_native_string: mode.skip_native_string,
        skip_native_vec: mode.skip_native_vec,
        fat_str: mode.fat_str,
        bfs: TwoColorBfs::new(reach::root_seeds(table, &opts.roots, false)),
        raw_alloc_reachable: false,
        non_rc_raw_alloc_reachable: false,
        boxed: BoxedSet::default(),
        copy_one_boxed: BoxedSet::default(),
        tail_adts: BoxedSet::default(),
        raw_field_projected: BoxedSet::default(),
        string_internally_accessed: false,
        vec_internally_accessed: false,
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

    state.into_plan()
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
    let mut surviving = candidates.clone();
    for (name, res) in funcs {
        let Ok(func) = res else { continue };
        let Some(interns) = table.get(name).and_then(|i| i.jir.interns()) else {
            continue;
        };
        let types = &interns.types;
        let mut field_views: Vec<Option<(TypeId, u32)>> = vec![None; func.values.len()];
        let mut any_views = false;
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
                    if surviving.contains(&pair) {
                        field_views[res_v.0 as usize] = Some(pair);
                        any_views = true;
                    }
                }
            }
        }
        if !any_views {
            continue;
        }
        for block in &func.blocks {
            for u in block.term.uses() {
                if let Some(pair) = field_views[u.0 as usize] {
                    surviving.remove(&pair);
                }
            }
            for op in block.all_ops() {
                for u in op.kind.uses() {
                    let Some(pair) = field_views[u.0 as usize] else {
                        continue;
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
                        surviving.remove(&pair);
                    }
                }
            }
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
    for block in &func.blocks {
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

/// ES2018 TypedArray kind tag (`0..8`) for a universal flat `Vec<T, Global>` element `T`.
/// Checks unpeeled `elem` (matching `TypedAlloc`) so `#[repr(transparent)]` host-handle
/// wrappers around `usize`/`u32` (such as `mires_js::collections::Map`) stay plain JS `Array`s.
pub fn native_vec_ta_kind(table: &TypeTable, elem: TypeId) -> Option<u8> {
    table
        .get(elem)
        .and_then(crate::lower::semantic_ops::typed_array_kind)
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
        let peeled = table.peeled(ty);
        let Some(desc) = table.get(peeled) else {
            return true;
        };
        if !desc.layout.needs_drop {
            return false;
        }
        if !seen.insert(peeled) {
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
        match &desc.kind {
            TypeKind::Tuple(elems) => elems
                .iter()
                .any(|&e| go(table, e, native_string, native_vec_no_raw, seen)),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                go(table, *element, native_string, native_vec_no_raw, seen)
            }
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

fn arr_global_vec_ty(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let elem = global_vec_elem_ty(table, peeled)?;
    let elem_desc = table.get(elem)?;
    if elem_desc.layout.zst || native_vec_ta_kind(table, elem).is_some() {
        return None;
    }
    Some(peeled)
}

fn collect_embedded_arr_vecs(table: &TypeTable, ty: TypeId, out: &mut BTreeSet<TypeId>) {
    table.visit_types(
        ty,
        rcgjs_object::jir::types::TypeWalk::ThroughPointers,
        &mut |cur| {
            if let Some(vec_ty) = arr_global_vec_ty(table, cur) {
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
    root: &Root,
    path: &[Proj],
    disqualified: &mut BTreeSet<TypeId>,
) {
    walk_place_fields(func, table, root, path, |cur, _| {
        if is_direct_global_vec_ty(table, cur) {
            if let Some(vec_ty) = arr_global_vec_ty(table, cur) {
                disqualified.insert(vec_ty);
            }
        }
        ControlFlow::Continue(())
    });
}

fn scan_func_for_packed_arr_vecs(
    func: &Func,
    table: &TypeTable,
    candidates: &mut BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    use rcgjs_object::jir::semantic::StandardOperation as SO;

    for block in &func.blocks {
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
                                if let Some(peeled_vec) = arr_global_vec_ty(table, vec_ty) {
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
                                collect_embedded_arr_vecs(table, ty, disqualified);
                            }
                        }
                        if let Some(res) = op.result {
                            if let Some(ty) = func.ty(res) {
                                collect_embedded_arr_vecs(table, ty, disqualified);
                            }
                        }
                    }
                }
                OpKind::SetField { base, .. } => {
                    if let Some(ty) = func.ty(*base) {
                        if is_direct_global_vec_ty(table, ty) {
                            if let Some(vec_ty) = arr_global_vec_ty(table, ty) {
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
                    record_place_arr_vec_field_crossings(func, table, root, path, disqualified);
                }
                OpKind::Const(_) => {
                    if let Some(res) = op.result {
                        if let Some(ty) = func.ty(res) {
                            collect_embedded_arr_vecs(table, ty, disqualified);
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn vec_resize_is_ta(func: &Func, table: &TypeTable, args: &[ValueId]) -> bool {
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
        && native_vec_ta_kind(table, elem_ty).is_some()
}

fn jir_callees<'a>(func: &Func, interns: &'a Interns, mode: ReachMode) -> Vec<&'a str> {
    let skip_typed_heap_hooks = mode.typed_heap_enabled;
    let skip_fast_str_hooks = mode.typed_heap_enabled && !mode.fat_str;
    let skip_native_string = mode.skip_native_string;
    let skip_native_vec = mode.skip_native_vec;
    let mut out = Vec::new();
    for block in &func.blocks {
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
                                        && vec_resize_is_ta(func, &interns.types, args))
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
                        for u in op.kind.uses() {
                            bad_uses[u.0 as usize] = true;
                        }
                    }
                },
                _ => {
                    for u in op.kind.uses() {
                        bad_uses[u.0 as usize] = true;
                    }
                }
            }
        }
        for u in block.term.uses() {
            bad_uses[u.0 as usize] = true;
        }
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

#[allow(
    clippy::too_many_arguments,
    reason = "internal box/overwrite set accumulator helper"
)]
fn scan_func_for_boxes(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    is_drop_glue: bool,
    boxed: &mut BoxedSet,
    copy_one_boxed: &mut BoxedSet,
    tail_adts: &mut BoxedSet,
    raw_field_projected: &mut BoxedSet,
) {
    let direct_copy_casts = direct_ref_copy_one_casts(func, table, interns);
    macro_rules! mark {
        ($ty:expr) => {
            boxed.record(table, $ty)
        };
    }

    // Unsized-tail ADTs (e.g. `RcInner<[T]>`, custom slice-tail DST) only need `_boxes` when
    // `retype_rc` (`raw_alloc_reachable`) may exist in the program; otherwise only actual
    // `&UnsizedTail as *const UnsizedTail` (`tail_raw`) conversions mark them below.
    for v in &func.values {
        if let Some(pt) = value::pointee_of(table, v.ty) {
            if table.unsized_tail(pt).is_some() {
                tail_adts.record(table, pt);
            }
        }
    }

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Cast { kind, from, to, .. } => match kind {
                    CastKind::PointerCoercion => {
                        if target_is_dynamic(table, *to) {
                            if let Some(src_pt) = peel_unsize_pointee(table, *from) {
                                mark!(src_pt);
                            } else {
                                boxed.all_adts_boxed = true;
                                boxed.all_non_adt_boxed = true;
                            }
                        }
                        if let Some(from_pt) = value::pointee_of(table, *from) {
                            let from_is_ref = !value::is_raw(table, *from);
                            let to_is_ref = value::pointee_of(table, *to).is_some()
                                && !value::is_raw(table, *to);
                            if from_is_ref
                                && !to_is_ref
                                && ((table.is_indirect(from_pt)
                                    && value::is_slot_pointee(table, from_pt))
                                    || table.unsized_tail(from_pt).is_some())
                            {
                                if op.result.is_some_and(|r| direct_copy_casts.contains(&r)) {
                                    copy_one_boxed.record(table, from_pt);
                                } else {
                                    mark!(from_pt);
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
                            if from_is_ref
                                && !to_is_ref
                                && ((table.is_indirect(from_pt)
                                    && value::is_slot_pointee(table, from_pt))
                                    || table.unsized_tail(from_pt).is_some())
                            {
                                if op.result.is_some_and(|r| direct_copy_casts.contains(&r)) {
                                    copy_one_boxed.record(table, from_pt);
                                } else {
                                    mark!(from_pt);
                                }
                            }
                            // Type-erased `&T as *const ()` cast back to `*const T` calls
                            // `ref_to_raw(to, value)` (`ptr.rs:896`).
                            if table.is_zst(from_pt) {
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
                                                mark!(pt);
                                            }
                                        }
                                    }
                                }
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
                                }
                            }
                        }
                    }
                }
                OpKind::RawView { root, path, .. } => {
                    if !is_drop_glue {
                        mark_raw_view_containers(func, table, root, path, raw_field_projected);
                    }
                    if let Some(res) = op.result {
                        if raw_view_may_box(func, table, root, path) {
                            if let Some(pt) = func.ty(res).and_then(|t| value::pointee_of(table, t))
                            {
                                if direct_copy_casts.contains(&res) {
                                    copy_one_boxed.record(table, pt);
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
                        if matches!(value::kind(table, dt), Some(TypeKind::Reference { .. })) {
                            if let Some(pt) = value::pointee_of(table, dt) {
                                mark!(pt);
                            }
                        }
                    }
                }
                OpKind::Binary {
                    op:
                        BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                        | BinaryOp::Offset,
                    ty,
                    ..
                } => {
                    if let Some(TypeKind::Reference { pointee, .. }) =
                        table.get(table.peeled(*ty)).map(|d| &d.kind)
                    {
                        mark!(*pointee);
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    if let Some(n) = interns.str(*name) {
                        if matches!(
                            n,
                            "transmute"
                                | "transmute_unchecked"
                                | "ptr_guaranteed_cmp"
                                | "offset_from"
                                | "sub_ptr"
                        ) {
                            for &arg in args {
                                if let Some(dt) = func.ty(arg) {
                                    if !value::is_raw(table, dt) {
                                        if let Some(pt) = value::pointee_of(table, dt) {
                                            mark!(pt);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee: Callee::Runtime { member, .. },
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
                        boxed.all_adts_boxed = true;
                        boxed.all_non_adt_boxed = true;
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

        // Raw byte derefs disable Tier A even when optimized.
        let bv_dirty = ByteViewPlan {
            raw_byte_derefs: true,
            elide_scale_scalar: false,
        };
        assert!(
            !analyze_reachable(&table, &funcs, &native, &speed_opts, bv_dirty).typed_heap_enabled
        );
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

        let mut boxed = BoxedSet::default();
        let mut copy_one_boxed = BoxedSet::default();
        let mut tail_adts = BoxedSet::default();
        let mut raw_field_projected = BoxedSet::default();
        scan_func_for_boxes(
            &func,
            &interns.types,
            &interns,
            false,
            &mut boxed,
            &mut copy_one_boxed,
            &mut tail_adts,
            &mut raw_field_projected,
        );
        let plan = HeapPlan {
            typed_heap_enabled: true,
            native_string_enabled: false,
            native_vec_enabled: false,
            raw_alloc_reachable: false,
            non_rc_raw_alloc_reachable: false,
            any_boxed: boxed.all_adts_boxed
                || boxed.all_non_adt_boxed
                || !boxed.boxed_defs.is_empty()
                || !boxed.boxed_non_adt_keys.is_empty(),
            boxed_defs: boxed.boxed_defs,
            boxed_non_adt_keys: boxed.boxed_non_adt_keys,
            all_non_adt_boxed: boxed.all_non_adt_boxed,
            all_adts_boxed: boxed.all_adts_boxed,
            raw_field_projected_defs: raw_field_projected.boxed_defs,
            raw_field_projected_non_adt_keys: raw_field_projected.boxed_non_adt_keys,
            smi_u32_fields: BTreeSet::new(),
            packed_arr_vec_types: BTreeSet::new(),
            fat_str: false,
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

        let mut boxed = BoxedSet::default();
        let mut copy_one_boxed = BoxedSet::default();
        let mut tail_adts = BoxedSet::default();
        let mut raw_field_projected = BoxedSet::default();
        scan_func_for_boxes(
            &func,
            &interns.types,
            &interns,
            false,
            &mut boxed,
            &mut copy_one_boxed,
            &mut tail_adts,
            &mut raw_field_projected,
        );
        let plan = HeapPlan {
            typed_heap_enabled: true,
            native_string_enabled: false,
            native_vec_enabled: false,
            raw_alloc_reachable: false,
            non_rc_raw_alloc_reachable: false,
            any_boxed: true,
            boxed_defs: boxed.boxed_defs,
            boxed_non_adt_keys: boxed.boxed_non_adt_keys,
            all_non_adt_boxed: boxed.all_non_adt_boxed,
            all_adts_boxed: boxed.all_adts_boxed,
            raw_field_projected_defs: raw_field_projected.boxed_defs,
            raw_field_projected_non_adt_keys: raw_field_projected.boxed_non_adt_keys,
            smi_u32_fields: BTreeSet::new(),
            packed_arr_vec_types: BTreeSet::new(),
            fat_str: false,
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

        let mut boxed = BoxedSet::default();
        let mut copy_one = BoxedSet::default();
        let mut tail = BoxedSet::default();
        let mut raw_field_projected = BoxedSet::default();
        scan_func_for_boxes(
            &func,
            &interns.types,
            &interns,
            false,
            &mut boxed,
            &mut copy_one,
            &mut tail,
            &mut raw_field_projected,
        );

        assert!(
            raw_field_projected.boxed_defs.contains(&outer_def)
                && !boxed.boxed_defs.contains(&outer_def),
            "RawView projecting non-transparent field must mark container Outer for in-place overwrite without _boxes tracking"
        );
        assert!(
            boxed.boxed_defs.contains(&erased_def),
            "PtrToPtr from *mut Erased to *mut () must mark Erased as boxed"
        );
        assert!(
            !boxed.boxed_defs.contains(&transparent_def)
                && !raw_field_projected.boxed_defs.contains(&transparent_def),
            "RawView projecting transparent wrapper field must not mark Transparent"
        );

        let mut drop_boxed = BoxedSet::default();
        let mut drop_copy_one = BoxedSet::default();
        let mut drop_tail = BoxedSet::default();
        let mut drop_projected = BoxedSet::default();
        scan_func_for_boxes(
            &func,
            &interns.types,
            &interns,
            true,
            &mut drop_boxed,
            &mut drop_copy_one,
            &mut drop_tail,
            &mut drop_projected,
        );
        assert!(
            !drop_projected.boxed_defs.contains(&outer_def),
            "DropGlue field RawViews must not force in-place overwrite on ordinary structs"
        );
    }
}
