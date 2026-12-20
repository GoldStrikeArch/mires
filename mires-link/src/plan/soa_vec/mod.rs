//! Whole-program Structure-of-Arrays (SoA) planner for non-escaping `Vec<FlatStruct, Global>`.
//!
//! When `OptimizerMode::On` and universal native vectors
//! (`HeapPlan::native_vec_enabled`) are active, this pass identifies flat primitive-scalar struct
//! and tuple element types `T` whose `Vec<T, Global>` allocations, derived `&[T]`/`&mut [T]`
//! slices, and element references `&T`/`&mut T`/`*const T`/`*mut T` never escape into host/FFI
//! boundaries, exports, statics, raw-memory casts, `Box`/`Rc`/`Arc`, non-SoA stack references, or
//! unsupported operations.
//!
//! Selected element types keep their canonical JS object/tuple shape for by-value `T`, while their
//! `Vec<T, Global>` becomes `{ buf: { f0: TA0, f1: TA1, ... }, len }`, slices stay `{ buf, off,
//! len }`, and all element references/pointers uniformly share `{ buf, off }`. This keeps
//! `abi_flat` slice flattening, `value::clone_expr_with`, and `loop_opt` column-array LICM working
//! seamlessly with zero per-element JS object allocations.

mod audit;
mod discover;
mod profitability;
#[cfg(test)]
#[expect(
    clippy::too_many_lines,
    reason = "unit tests build multi-block JIR fixtures inline"
)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::OnceLock;

use mires_object::index_vec::{Idx, IndexVec};

use crate::analysis::heap::{filter_live_for_repr, HeapPlan};
use crate::analysis::type_escape::{body_mentioned_types, func_referenced_types};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::Func;
use crate::jir::types::{TypeId, TypeTable};
use crate::opts::Opts;

use discover::{
    assign_soa_layouts, audit_live_items, audit_live_items_with_pod_flat, collect_any_soa_mentions,
    discover_candidates, discover_candidates_with_pod_flat, refine_live_for_soa,
};

/// Inspection hook allowing [`plan_with_pod_flat`] to distinguish inert `repr_bodies` stubs
/// (empty no-op drops and constant-Error unreachable traps) from active JS-AST replacement bodies
/// without leaking the internal `NativeBody` type across public signatures.
pub trait ReprBodyAudit {
    /// True iff this replacement body executes zero reads/writes of parameters, globals, or
    /// Rust value representations.
    fn is_inert_stub(&self) -> bool;

    /// Identifiers referenced by this replacement body, or `None` when the body is opaque and
    /// reachability must fall back conservatively to `LinkItem::refs`.
    fn referenced_idents(&self) -> Option<BTreeSet<String>>;
}

impl ReprBodyAudit for crate::plan::native_types::NativeBody {
    fn is_inert_stub(&self) -> bool {
        crate::plan::native_types::NativeBody::is_inert_stub(self)
    }

    fn referenced_idents(&self) -> Option<BTreeSet<String>> {
        Some(crate::analysis::reach::native_body_idents(self))
    }
}

impl ReprBodyAudit for () {
    fn is_inert_stub(&self) -> bool {
        false
    }

    fn referenced_idents(&self) -> Option<BTreeSet<String>> {
        None
    }
}

/// Minimum number of non-ZST scalar columns for an element type to benefit from SoA.
pub(super) const MIN_SOA_FIELDS: usize = 2;
/// Maximum number of non-ZST scalar columns for an element type to use SoA.
pub(super) const MAX_SOA_FIELDS: usize = 12;
/// Maximum aggregate nesting depth flattened inline into SoA columns (root = 0, sub = 1, sub-sub = 2).
pub(super) const MAX_SOA_DEPTH: usize = 3;
/// Maximum compile-time `Vec<T>` length or constant capacity treated as a small constant-size
/// allocation by the SoA profitability filter.
pub(super) const SMALL_CONST_VEC_MAX: u64 = 8;

pub(super) fn soa_debug() -> bool {
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var_os("MIRES_SOA_DEBUG").is_some())
}

pub(super) fn soa_explain() -> bool {
    static EXPLAIN: OnceLock<bool> = OnceLock::new();
    *EXPLAIN.get_or_init(|| {
        std::env::var_os("MIRES_SOA_DEBUG").is_some()
            || std::env::var_os("MIRES_EXPLAIN_REPR").is_some()
    })
}

/// TypedArray column storage kind for one scalar field of an SoA element type.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum SoaScalar {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    /// `u32` struct field in `HeapPlan::smi_u32_fields`, stored in signed `Int32Array` so reads
    /// and writes stay strictly aligned with `is_strict_i32_u32` (`-1` vs `=== -1`).
    SmiU32,
    F32,
    F64,
    /// `bool` stored in `Uint8Array` (`0` / `1`), decoded on read as `col[off] !== 0` and encoded
    /// on write as `val ? 1 : 0`.
    Bool,
}

impl SoaScalar {
    /// JavaScript `TypedArray` constructor name backing this column.
    pub const fn ta_ctor(self) -> &'static str {
        match self {
            SoaScalar::U8 | SoaScalar::Bool => "Uint8Array",
            SoaScalar::I8 => "Int8Array",
            SoaScalar::U16 => "Uint16Array",
            SoaScalar::I16 => "Int16Array",
            SoaScalar::U32 => "Uint32Array",
            SoaScalar::I32 | SoaScalar::SmiU32 => "Int32Array",
            SoaScalar::F32 => "Float32Array",
            SoaScalar::F64 => "Float64Array",
        }
    }

    pub const fn is_bool(self) -> bool {
        matches!(self, SoaScalar::Bool)
    }
}

/// One non-ZST leaf scalar column of an SoA element type (either a direct field or a flattened
/// nested flat struct/tuple field).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SoaField {
    /// Declaration field path from the root SoA element down to this leaf column
    /// (length `1` for direct top-level fields, `2..=3` for nested flattened fields).
    pub field_path: Vec<u32>,
    /// Property name on the SoA columns object (`"f0"`, `"f1"`, ...).
    pub col_name: String,
    /// Rust leaf field type.
    pub ty: TypeId,
    /// Column storage representation.
    pub scalar: SoaScalar,
    /// Non-zero numeric JS fill value required by `NativeVecFromElemZeroed` if all-zero bytes
    /// for this column maps to a non-zero number (e.g. a fieldless `IntTag` enum whose zero-byte
    /// variant has index `!= 0`); `None` when numeric `0` is exact.
    pub non_zero_zeroed: Option<i64>,
}

/// Typed column index into [`SoaLayout::fields`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SoaColIdx(pub u32);

impl SoaColIdx {
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

impl Idx for SoaColIdx {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("SoA column index exceeds u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Typed SoA column table indexed by [`SoaColIdx`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SoaFields(pub IndexVec<SoaColIdx, SoaField>);

impl SoaFields {
    pub const fn new() -> Self {
        Self(IndexVec::new())
    }
}

impl std::ops::Deref for SoaFields {
    type Target = IndexVec<SoaColIdx, SoaField>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for SoaFields {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl std::ops::Index<SoaColIdx> for SoaFields {
    type Output = SoaField;

    fn index(&self, index: SoaColIdx) -> &Self::Output {
        &self.0[index]
    }
}

impl From<IndexVec<SoaColIdx, SoaField>> for SoaFields {
    fn from(inner: IndexVec<SoaColIdx, SoaField>) -> Self {
        Self(inner)
    }
}

impl From<Vec<SoaField>> for SoaFields {
    fn from(raw: Vec<SoaField>) -> Self {
        Self(IndexVec::from(raw))
    }
}

impl<'a> IntoIterator for &'a SoaFields {
    type Item = &'a SoaField;
    type IntoIter = std::slice::Iter<'a, SoaField>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

/// JavaScript property key for one non-ZST child inside an [`SoaAggregate`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SoaFieldKey {
    /// Positional element of a Rust tuple (`arr[pos]`).
    TuplePos(u32),
    /// Canonical JS object property name of a Rust struct field (`obj.prop` / `obj._0`).
    /// Stored as a resolved `String` rather than a crate-local `FieldKey(StrId)` so cross-crate
    /// shape equality compares canonical JS property names.
    StructProp(String),
}

impl SoaFieldKey {
    /// Returns the struct property name if this key belongs to a struct field.
    pub fn struct_prop(&self) -> Option<&str> {
        match self {
            Self::StructProp(name) => Some(name.as_str()),
            Self::TuplePos(_) => None,
        }
    }
}

/// Whether an [`SoaAggregate`] materializes as a JS object (struct) or fixed-arity JS array
/// (tuple).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SoaAggregateKind {
    Struct,
    Tuple { total_fields: usize },
}

/// Recursive structural shape of an SoA element type (or a flattened nested flat struct/tuple
/// inside it), mapping Rust declaration field indices to either leaf TypedArray columns or
/// nested flattened sub-aggregates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SoaAggregate {
    pub ty: TypeId,
    pub kind: SoaAggregateKind,
    pub children: Vec<SoaChild>,
    pub field_to_child: BTreeMap<u32, usize>,
}

impl SoaAggregate {
    /// Looks up the child entry for Rust declaration field `field_idx`.
    pub fn child(&self, field_idx: u32) -> Option<&SoaChild> {
        let &idx = self.field_to_child.get(&field_idx)?;
        self.children.get(idx)
    }

    /// Walks a `sub_path` of nested aggregate field indices from this aggregate.
    pub fn aggregate_at(&self, sub_path: &[u32]) -> Option<&SoaAggregate> {
        let mut cur = self;
        for &fi in sub_path {
            match &cur.child(fi)?.kind {
                SoaChildKind::Nested(sub) => cur = sub,
                SoaChildKind::Leaf { .. } => return None,
            }
        }
        Some(cur)
    }

    /// Collects the `TypeId` of every nested flattened sub-aggregate inside this aggregate
    /// (excluding `self` itself).
    pub fn collect_nested_types(&self, out: &mut BTreeSet<TypeId>) {
        for child in &self.children {
            if let SoaChildKind::Nested(sub) = &child.kind {
                out.insert(sub.ty);
                sub.collect_nested_types(out);
            }
        }
    }
}

/// One non-ZST field entry inside an [`SoaAggregate`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SoaChild {
    /// Declaration field index in the enclosing struct or tuple.
    pub field_idx: u32,
    /// Canonical JS tuple position or struct property name.
    pub key: SoaFieldKey,
    /// Rust field type.
    pub ty: TypeId,
    /// Leaf column index or nested flattened sub-aggregate.
    pub kind: SoaChildKind,
}

/// Target of one non-ZST child inside an [`SoaAggregate`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SoaChildKind {
    /// Leaf scalar column stored at `layout.fields[col_idx]`.
    Leaf { col_idx: SoaColIdx },
    /// Nested flat struct/tuple flattened inline into `layout.fields`.
    Nested(Box<SoaAggregate>),
}

impl SoaChildKind {
    /// Typed column index when this child is a leaf scalar column.
    pub fn leaf_col(&self) -> Option<SoaColIdx> {
        match *self {
            Self::Leaf { col_idx } => Some(col_idx),
            Self::Nested(_) => None,
        }
    }
}

/// Selected SoA column layout and linker helper names for one element type `T`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SoaLayout {
    pub elem_ty: TypeId,
    pub root: SoaAggregate,
    pub fields: SoaFields,
    pub elem_size: NonZeroU64,
    pub min_cap: u64,
    pub max_elems: u64,
    pub id: u32,
    pub empty_name: JsName,
    pub alloc_name: JsName,
    pub zeroed_name: JsName,
    pub grow_name: JsName,
    pub reserve_name: JsName,
    pub try_reserve_name: JsName,
    pub shrink_name: JsName,
    pub copy_name: JsName,
}

impl SoaLayout {
    /// Looks up the aggregate shape reached by `sub_path` (`&[]` returns `&self.root`).
    pub fn aggregate_at(&self, sub_path: &[u32]) -> Option<&SoaAggregate> {
        self.root.aggregate_at(sub_path)
    }

    /// All linker-synthesized helper names owned by this layout.
    pub fn helper_names(&self) -> [&JsName; 8] {
        [
            &self.empty_name,
            &self.alloc_name,
            &self.zeroed_name,
            &self.grow_name,
            &self.reserve_name,
            &self.try_reserve_name,
            &self.shrink_name,
            &self.copy_name,
        ]
    }
}

/// Whole-program SoA transformation plan.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SoaPlan {
    pub(super) layouts: BTreeMap<TypeId, SoaLayout>,
    /// Peeled `TypeId`s of every nested flat struct/tuple flattened inside any selected layout.
    pub(super) sub_agg_types: BTreeSet<TypeId>,
    /// Internal `Box<[T], Global>` drop-glue and pure dealloc-only `Drop::drop` functions for
    /// committed SoA element types, lowered to empty no-op functions.
    pub(super) noop_drop_fns: BTreeSet<JsName>,
}

impl SoaPlan {
    #[cfg(test)]
    pub(crate) fn from_layouts_for_test(layouts: BTreeMap<TypeId, SoaLayout>) -> Self {
        Self::with_noop_drops(layouts, BTreeSet::new())
    }

    pub(super) fn with_noop_drops(
        layouts: BTreeMap<TypeId, SoaLayout>,
        noop_drop_fns: BTreeSet<JsName>,
    ) -> Self {
        let mut sub_agg_types = BTreeSet::new();
        for layout in layouts.values() {
            layout.root.collect_nested_types(&mut sub_agg_types);
        }
        Self {
            layouts,
            sub_agg_types,
            noop_drop_fns,
        }
    }

    pub fn is_noop_drop_fn(&self, name: &JsName) -> bool {
        !self.noop_drop_fns.is_empty() && self.noop_drop_fns.contains(name)
    }

    pub fn layouts(&self) -> &BTreeMap<TypeId, SoaLayout> {
        &self.layouts
    }

    pub fn is_empty(&self) -> bool {
        self.layouts.is_empty()
    }

    pub fn get(&self, table: &TypeTable, ty: TypeId) -> Option<&SoaLayout> {
        if self.layouts.is_empty() {
            return None;
        }
        self.layouts.get(&table.peeled(ty))
    }

    /// Whether `ty` (after peeling) appears as a flattened nested sub-aggregate inside any
    /// selected SoA layout.
    pub fn contains_sub_agg(&self, table: &TypeTable, ty: TypeId) -> bool {
        !self.sub_agg_types.is_empty() && self.sub_agg_types.contains(&table.peeled(ty))
    }

    pub fn all_helper_names(&self) -> Vec<JsName> {
        let mut out = Vec::with_capacity(self.layouts.len() * 8);
        for layout in self.layouts.values() {
            for name in layout.helper_names() {
                out.push(name.clone());
            }
        }
        out
    }

    /// Whether `item` may mention any selected SoA element type (or lacks metadata to prove
    /// otherwise).
    pub fn item_may_touch_soa(&self, item: &LinkItem) -> bool {
        if self.layouts.is_empty() {
            return false;
        }
        if self.is_noop_drop_fn(&item.name) {
            return true;
        }
        let Some(interns) = item.jir.interns() else {
            return true;
        };
        if let Some(body) = item.jir.body() {
            let mut touched = false;
            for ty in body_mentioned_types(body) {
                interns.types.visit_types(
                    ty,
                    mires_object::jir::types::TypeWalk::WithAdtArgs,
                    &mut |current| {
                        if !touched && self.layouts.contains_key(&interns.types.peeled(current)) {
                            touched = true;
                        }
                    },
                );
                if touched {
                    break;
                }
            }
            return touched;
        }
        self.layouts
            .keys()
            .any(|ty| interns.types.get(*ty).is_some())
    }
}

/// Structural shape extracted from one `TypeTable` before helper-name assignment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct CandidateShape {
    pub(super) elem_ty: TypeId,
    pub(super) root: SoaAggregate,
    pub(super) fields: IndexVec<SoaColIdx, SoaField>,
    pub(super) elem_size: NonZeroU64,
}

#[derive(Default)]
pub(super) struct CandidateSet {
    pub(super) candidates: BTreeMap<TypeId, CandidateShape>,
    pub(super) disqualified: BTreeSet<TypeId>,
    pub(super) noop_drop_fns: BTreeMap<JsName, TypeId>,
}

impl CandidateSet {
    pub(super) fn disqualify(&mut self, ty: TypeId) {
        self.disqualified.insert(ty);
        self.candidates.remove(&ty);
    }

    pub(super) fn disqualify_func_mentions(
        &mut self,
        name: &JsName,
        func: &Func,
        types: &TypeTable,
        reason: &str,
    ) {
        let mut mentioned = BTreeSet::new();
        for ty in func_referenced_types(func) {
            collect_any_soa_mentions(types, ty, &self.candidates, &mut mentioned);
        }
        for ty in mentioned {
            if soa_debug() {
                eprintln!("[soa] disqualify {:?} ({reason} in {name})", ty);
            }
            self.disqualify(ty);
        }
    }
}

/// Computes the whole-program fail-closed SoA plan over `table` and post-rewrite `funcs`.
#[cfg(test)]
pub fn plan<F: std::borrow::Borrow<Func>, V: ReprBodyAudit>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
) -> SoaPlan {
    plan_with_pod_flat(table, funcs, repr_bodies, live, opts, heap, None)
}

/// Computes the whole-program fail-closed SoA plan over `table` and post-rewrite `funcs`,
/// excluding types owned by `pod_flat`.
pub fn plan_with_pod_flat<F: std::borrow::Borrow<Func>, V: ReprBodyAudit>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
    pod_flat: Option<&crate::plan::pod_flat::PodFlatPlan>,
) -> SoaPlan {
    let debug = soa_debug();
    if !opts.is_optimized() || !heap.native_vec_enabled {
        if debug {
            eprintln!(
                "[soa] disabled: opt={:?} profile={:?} native_vec={}",
                opts.optimizer_mode(),
                opts.profile,
                heap.native_vec_enabled
            );
        }
        return SoaPlan::default();
    }

    let base_live = filter_live_for_repr(table, funcs, live, opts, heap);
    let effective_live = refine_live_for_soa(table, funcs, repr_bodies, &base_live, opts, heap);

    let mut state = match pod_flat {
        Some(_) => discover_candidates_with_pod_flat(
            table,
            funcs,
            repr_bodies,
            &effective_live,
            heap,
            pod_flat,
        ),
        None => discover_candidates(table, funcs, repr_bodies, &effective_live, heap),
    };
    if state.candidates.is_empty() {
        if debug {
            eprintln!(
                "[soa] no candidates discovered (effective_live={})",
                effective_live.len()
            );
        }
        return SoaPlan::default();
    }

    if heap.has_disqualified_vecs() {
        let mut seen_tables = BTreeSet::new();
        for name in &effective_live {
            let Some(types) = table
                .get(name)
                .and_then(|it| it.jir.interns())
                .map(|i| &i.types)
            else {
                continue;
            };
            if !seen_tables.insert(crate::analysis::type_escape::TypeTableKey::of(types)) {
                continue;
            }
            for desc in types.iter() {
                let ty = desc.id;
                if let Some(elem) = crate::analysis::heap::global_vec_elem_ty(types, ty) {
                    if !heap.is_native_vec_ty(types, ty) {
                        state.disqualify(types.peeled(elem));
                    }
                }
            }
        }
        if state.candidates.is_empty() {
            return SoaPlan::default();
        }
    }

    match pod_flat {
        Some(_) => audit_live_items_with_pod_flat(
            table,
            funcs,
            repr_bodies,
            &effective_live,
            opts,
            heap,
            pod_flat,
            &mut state,
        ),
        None => audit_live_items(
            table,
            funcs,
            repr_bodies,
            &effective_live,
            opts,
            heap,
            &mut state,
        ),
    }
    if state.candidates.is_empty() {
        if debug {
            eprintln!("[soa] 0 candidates survived Phase 2 audit");
        }
        return SoaPlan::default();
    }

    assign_soa_layouts(table, state.candidates, state.noop_drop_fns)
}
