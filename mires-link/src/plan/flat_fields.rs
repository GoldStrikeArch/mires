//! Whole-program small fixed-array (`[T; 2..=4]`) scalarization and embedded struct field
//! flattening plan ([`FlatFieldsPlan`]).
//!
//! Eliminates nested object and tiny fixed-size array (`new Float64Array(2)` / `.slice()` /
//! `[Option<Box<T>>; 4]`) allocations inside internal, non-escaping structs and standalone small
//! fixed arrays:
//!
//! - **Target A — Small fixed arrays (`[T; N]`, `2 <= N <= 4`)** where `T` is a direct JS scalar
//!   (`f64`, `f32`, `i32`, `u32`, `bool`) or a direct `NullNiche` / `Option<Box<U>>` / thin
//!   reference:
//!   - Embedded inside a flattened parent struct `Parent { lower: [f64; 2], upper: [f64; 2] }`:
//!     flattened into `N` direct properties (`lower$0`, `lower$1`, `upper$0`, `upper$1`).
//!   - Standalone `[T; N]`: lowered as `{ _0, _1, ... }` (zero `Float64Array` / `.slice()`).
//! - **Target B — Embedded non-escaping structs (`Parent { bbox: Child, .. }`)** where `Child` is
//!   an internal struct with `1..=8` direct/flattened leaf fields (including recursively flattened
//!   structs such as `Node { bbox: AABB { lower: [f64; 2], upper: [f64; 2] } }`):
//!   - Flattened directly into `Parent`'s JS object (`bbox$min_x`, `bbox$min_y`, ..., or
//!     `bbox$lower$0`, `bbox$lower$1`, ...), avoiding nested object allocation and indirection.
//!
//! Fail-closed whole-program audit: disqualifies any candidate type or embedded field that
//! crosses an export/host/FFI/vtable/static/opaque boundary, touches raw pointers or `Slot`
//! references, undergoes dynamic indexing (`Proj::Index`), dynamic slicing (`Proj::Subslice`,
//! `OpKind::SliceView`, unsizing `PointerCoercion`), pointer arithmetic (`BinaryOp::Offset`),
//! escaping borrows (`&parent.f` / `&mut parent.f`), transmutes / `PtrToPtr` / raw-memory
//! intrinsics, `UnsafeCell`, `Union`, `#[repr(C)]`, custom `Drop`, `PodFlatPlan`, or
//! `FlatI64ArrayPlan`.

use std::borrow::{Borrow, Cow};
use std::collections::{BTreeMap, BTreeSet, HashSet};

use mires_jir_ssa::repr::{
    Carrier, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_jsast::jsast;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DropGlue, HostPayload,
    StandardOperation, TypeId, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldIdx, FieldKey, FloatWidth, IntWidth, IteratorIdentity,
    NominalAbi, PinnedBoundary, PointerForm, RepresentationCandidate, SpecializedEnumRepr,
    TypeDescriptor, TypeKind, TypeTable, VariantIdx,
};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::reachable_blocks;
use crate::analysis::heap::addr_free::StdOpArgAddrMode;
use crate::analysis::heap::{peel_ptr_pointee, HeapPlan};
use crate::analysis::reach::InterceptedOpPolicy;
use crate::analysis::type_escape::{
    audit_post_ssa_boundaries_with_repr, body_mentioned_types, for_each_child_type,
    func_referenced_types, is_root_or_js_boundary_item, lookup_desc, peel_global, ChildTypeMode,
    PostSsaBoundaryAudit, TypeEscapeFlags,
};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::lower::fuse::{op_purity, Purity};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::flat_common::{
    call_crosses_host_boundary, collect_local_unsafe_cells, collect_post_o_live_set,
    collect_unique_universes, is_synthesized_opaque, merge_universes, walk_static_path,
    MergedUniverse, PointerFormAgreement, PostOFuncRefPolicy, ReprBodyEdges, StaticPathEvent,
};
use crate::plan::flat_i64_array::FlatI64ArrayPlan;
use crate::plan::pod_flat::PodFlatPlan;
use crate::plan::soa_vec::{ReprBodyAudit, SoaPlan};
use crate::ptr_key::InternsKey;

/// Minimum small fixed-array length eligible for scalarized property flattening.
pub const MIN_FLAT_ARRAY_LEN: usize = 2;
/// Maximum small fixed-array length eligible for scalarized property flattening.
pub const MAX_FLAT_ARRAY_LEN: usize = 4;
/// Maximum leaf count for an embedded child struct flattened into a parent struct.
pub const MAX_EMBEDDED_CHILD_LEAVES: usize = 8;
/// Maximum total in-object JS properties for a flattened parent struct (keeps V8 fast in-object
/// hidden-class slots without spilling to dictionary mode).
pub const MAX_FLAT_STRUCT_KEYS: usize = 24;
/// Maximum recursive struct-embedding depth (`Parent -> Child -> GrandChild`).
pub const MAX_FLAT_NESTING_DEPTH: usize = 3;

/// Classification of a direct JS leaf type eligible inside a scalarized `[T; 2..=4]` array or
/// flattened embedded struct.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum FlatLeafKind {
    /// Direct JS scalar (`f64`, `f32`, `i32`, `u32`, `bool`).
    DirectScalar,
    /// Direct nullable niche (`Option<Box<U>>` / `NullNiche`) or thin direct reference/`Box`.
    NullNicheOrRef,
}

/// One structural projection step from a flattened embedded child struct to one of its leaves.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum FlatStep {
    /// `Proj::Field` at declaration index `field`.
    Field(u32),
    /// `Proj::ConstantIndex` at index `idx` from start.
    ConstIndex(usize),
}

/// One flattened leaf property contributed by an embedded child struct.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FlatLeaf {
    /// Property key suffix relative to the embedded field's prefix (e.g. `"min_x"` or `"lower$0"`).
    pub suffix: String,
    /// Full JS property key on the enclosing parent object (e.g. `"bbox$min_x"` or
    /// `"bbox$lower$0"`).
    pub full_key: String,
    /// Rust leaf [`TypeId`].
    pub ty: TypeId,
    /// Leaf value classification.
    pub kind: FlatLeafKind,
    /// Projection path from the embedded child value down to this leaf.
    pub path: Vec<FlatStep>,
}

/// Layout metadata for a standalone scalarized small fixed array `[T; N]` (`2 <= N <= 4`),
/// lowered as `{ _0, _1, ... }`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FlatArrayLayout {
    /// Array length `N` (`2..=4`).
    pub len: usize,
    /// Element [`TypeId`].
    pub elem_ty: TypeId,
    /// Element leaf classification.
    pub elem_kind: FlatLeafKind,
    /// Canonical standalone JS object property keys (`["_0", "_1", ...]`).
    pub keys: Vec<String>,
}

/// Representation of one declaration-order field inside a [`FlatStructLayout`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FlatStructField {
    /// Zero-sized field (no JS property emitted).
    Zst,
    /// Regular unflattened field stored at `obj.<key>`.
    Direct { key: String, ty: TypeId },
    /// Read-only `alloc::string::String` (`NativeString` without observed capacity) stored
    /// directly as a bare JS string at `obj.<key>` instead of a boxed `{ s: ... }` wrapper.
    UnboxedString { key: String, ty: TypeId },
    /// Embedded `[T; N]` (`2 <= N <= 4`) flattened directly onto the parent object as
    /// `obj.<prefix>$0 .. obj.<prefix>$(N-1)`.
    FlatArray {
        prefix: String,
        array_ty: TypeId,
        len: usize,
        elem_ty: TypeId,
        elem_kind: FlatLeafKind,
        keys: Vec<String>,
    },
    /// Embedded struct `Child` flattened directly onto the parent object as
    /// `obj.<prefix>$<leaf.suffix>`.
    FlatStruct {
        prefix: String,
        child_ty: TypeId,
        child_is_flattened: bool,
        leaves: Vec<FlatLeaf>,
    },
}

/// Layout metadata for one committed flattened struct [`TypeId`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FlatStructLayout {
    /// Indexed by declaration field index `0..fields.len()`.
    pub fields: Vec<FlatStructField>,
    /// Total number of JS object properties emitted for this struct.
    pub total_js_keys: usize,
}

impl FlatStructLayout {
    /// Looks up the layout entry for declaration field `idx`.
    #[inline]
    pub fn field(&self, idx: u32) -> Option<&FlatStructField> {
        self.fields.get(idx as usize)
    }

    /// Returns every concrete `(js_key, leaf_ty)` property on this flattened struct in
    /// deterministic declaration order (useful for zero-value, aggregate, and clone lowering).
    pub fn all_leaf_keys(&self) -> Vec<(String, TypeId)> {
        let mut out = Vec::with_capacity(self.total_js_keys);
        for f in &self.fields {
            match f {
                FlatStructField::Zst => {}
                FlatStructField::Direct { key, ty }
                | FlatStructField::UnboxedString { key, ty } => {
                    out.push((key.clone(), *ty));
                }
                FlatStructField::FlatArray { keys, elem_ty, .. } => {
                    for k in keys {
                        out.push((k.clone(), *elem_ty));
                    }
                }
                FlatStructField::FlatStruct { leaves, .. } => {
                    for leaf in leaves {
                        out.push((leaf.full_key.clone(), leaf.ty));
                    }
                }
            }
        }
        out
    }

    /// Returns `true` if at least one field of this struct is flattened (`FlatArray`,
    /// `FlatStruct`, or `UnboxedString`).
    pub fn has_flattened_field(&self) -> bool {
        self.fields.iter().any(|f| {
            matches!(
                f,
                FlatStructField::FlatArray { .. }
                    | FlatStructField::FlatStruct { .. }
                    | FlatStructField::UnboxedString { .. }
            )
        })
    }
}

/// Committed [`FlatFieldsPlan`] entry for a single peeled [`TypeId`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FlatFieldsEntry {
    /// Standalone `[T; N]` (`2 <= N <= 4`) stored as `{ _0, _1, ... }`.
    StandaloneArray(FlatArrayLayout),
    /// Internal struct with one or more embedded `[T; N]` / child-struct fields flattened inline.
    FlattenedStruct(FlatStructLayout),
}

/// Whole-program plan of scalarized small fixed arrays and flattened embedded struct fields.
#[derive(Clone, Debug, Default)]
pub struct FlatFieldsPlan {
    entries: BTreeMap<TypeId, FlatFieldsEntry>,
    /// Post-Phase-O live item set audited when producing `entries` (`None` when `entries` is empty
    /// or constructed directly by unit tests).
    audited_live: Option<BTreeSet<JsName>>,
}

impl PartialEq for FlatFieldsPlan {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

impl Eq for FlatFieldsPlan {}

impl FlatFieldsPlan {
    /// Constructs a plan directly from committed entries (used by unit tests).
    #[cfg(test)]
    pub(crate) fn from_entries(entries: BTreeMap<TypeId, FlatFieldsEntry>) -> Self {
        Self {
            entries,
            audited_live: None,
        }
    }

    /// Whether `name` was included in the post-Phase-O audited live set for this plan (always
    /// `true` when the plan is empty or has no restricted post-O audited set).
    #[inline]
    pub fn is_item_audited(&self, name: &JsName) -> bool {
        self.entries.is_empty()
            || self
                .audited_live
                .as_ref()
                .is_none_or(|live| live.contains(name))
    }

    /// Joins a flattened sub-aggregate prefix with a child field key (`"<prefix>$<suffix>"`).
    #[inline]
    pub fn sub_field_key(prefix: &str, suffix: &str) -> String {
        format!("{prefix}${suffix}")
    }

    /// Joins a flattened embedded array prefix with a constant element index (`"<prefix>$<idx>"`).
    #[inline]
    pub fn sub_index_key(prefix: &str, idx: usize) -> String {
        format!("{prefix}${idx}")
    }

    /// Canonical standalone JS property key for element `idx` of a [`FlatArrayLayout`] (`"_0"`,
    /// `"_1"`, ...).
    #[inline]
    pub fn standalone_index_key(idx: usize) -> String {
        format!("_{idx}")
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "plan inspection helper used by unit tests and diagnostics"
        )
    )]
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn entries(&self) -> &BTreeMap<TypeId, FlatFieldsEntry> {
        &self.entries
    }

    /// Iterates over every committed [`TypeId`] (standalone scalarized arrays and flattened
    /// structs) so ABI planning marks them opaque.
    #[inline]
    pub fn types(&self) -> impl Iterator<Item = TypeId> + '_ {
        self.entries.keys().copied()
    }

    /// Looks up a committed standalone `[T; N]` layout by its exact element [`TypeId`] and length
    /// `len` (used by `OpKind::Repeat`, whose result type is `[elem_ty; len]`).
    pub fn standalone_array_for_elem_len(
        &self,
        table: &TypeTable,
        elem_ty: TypeId,
        len: usize,
    ) -> Option<&FlatArrayLayout> {
        if self.entries.is_empty()
            || !(MIN_FLAT_ARRAY_LEN..=MAX_FLAT_ARRAY_LEN).contains(&len)
            || table.crosses_transparent_union(elem_ty)
        {
            return None;
        }
        self.entries
            .iter()
            .find_map(|(&arr_ty, entry)| match entry {
                FlatFieldsEntry::StandaloneArray(layout)
                    if layout.len == len
                        && layout.elem_ty == elem_ty
                        && table.get(arr_ty).is_some() =>
                {
                    Some(layout)
                }
                _ => None,
            })
    }

    /// Returns a view of this plan with any [`TypeId`] owned by (or structurally embedded inside)
    /// `soa` pruned out, along with any outer flattened struct whose embedded child became
    /// unflattened.
    pub fn prune_soa_conflicts(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        live: &BTreeSet<JsName>,
        soa: &SoaPlan,
    ) -> Cow<'_, Self> {
        if self.entries.is_empty() || soa.is_empty() {
            return Cow::Borrowed(self);
        }
        let mut excluded: BTreeSet<TypeId> = soa.layouts().keys().copied().collect();
        let mut seen_interns: HashSet<InternsKey<'_>> = HashSet::new();
        for name in live {
            let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) else {
                continue;
            };
            if !seen_interns.insert(InternsKey::of(interns)) {
                continue;
            }
            let types = &interns.types;
            let mut stack: Vec<TypeId> = soa.layouts().keys().copied().collect();
            let mut visited: BTreeSet<TypeId> = BTreeSet::new();
            while let Some(cur) = stack.pop() {
                if !visited.insert(cur) {
                    continue;
                }
                let Some(desc) = types.get(cur) else {
                    continue;
                };
                excluded.insert(cur);
                excluded.insert(types.peeled(cur));
                match &desc.kind {
                    TypeKind::Reference { .. } | TypeKind::RawPointer { .. } => {}
                    _ => {
                        for_each_child_type(desc, None, ChildTypeMode::Structural, |child| {
                            stack.push(child);
                        });
                    }
                }
            }
        }
        if !self.entries.keys().any(|ty| excluded.contains(ty)) {
            return Cow::Borrowed(self);
        }
        let mut entries = self.entries.clone();
        entries.retain(|ty, _| !excluded.contains(ty));
        loop {
            let before = entries.len();
            let valid_structs: BTreeSet<TypeId> = entries
                .iter()
                .filter_map(|(&ty, e)| {
                    matches!(e, FlatFieldsEntry::FlattenedStruct(_)).then_some(ty)
                })
                .collect();
            entries.retain(|_, entry| match entry {
                FlatFieldsEntry::StandaloneArray(_) => true,
                FlatFieldsEntry::FlattenedStruct(st) => st.fields.iter().all(|f| match f {
                    FlatStructField::FlatStruct {
                        child_ty,
                        child_is_flattened: true,
                        ..
                    } => valid_structs.contains(child_ty),
                    _ => true,
                }),
            });
            if entries.len() == before {
                break;
            }
        }
        let audited_live = (!entries.is_empty())
            .then(|| self.audited_live.clone())
            .flatten();
        Cow::Owned(Self {
            entries,
            audited_live,
        })
    }

    /// Whether `ty` (after peeling transparent wrappers, rejecting transparent unions) has a
    /// committed [`FlatFieldsEntry`].
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "plan predicate used by unit tests and diagnostics"
        )
    )]
    pub fn contains(&self, table: &TypeTable, ty: TypeId) -> bool {
        self.get(table, ty).is_some()
    }

    /// Looks up the committed [`FlatFieldsEntry`] for `ty`, failing closed on transparent unions.
    pub fn get(&self, table: &TypeTable, ty: TypeId) -> Option<&FlatFieldsEntry> {
        if self.entries.is_empty() || table.crosses_transparent_union(ty) {
            return None;
        }
        self.entries.get(&table.peeled(ty))
    }

    /// Returns the committed [`FlatArrayLayout`] if `ty` is a standalone scalarized `[T; N]`.
    pub fn standalone_array(&self, table: &TypeTable, ty: TypeId) -> Option<&FlatArrayLayout> {
        match self.get(table, ty)? {
            FlatFieldsEntry::StandaloneArray(layout) => Some(layout),
            FlatFieldsEntry::FlattenedStruct(_) => None,
        }
    }

    /// Returns the committed [`FlatStructLayout`] if `ty` is a flattened struct.
    pub fn struct_layout(&self, table: &TypeTable, ty: TypeId) -> Option<&FlatStructLayout> {
        match self.get(table, ty)? {
            FlatFieldsEntry::FlattenedStruct(layout) => Some(layout),
            FlatFieldsEntry::StandaloneArray(_) => None,
        }
    }

    /// Returns the ordered `(js_key, leaf_ty)` properties for constructing, cloning, or zeroing
    /// `ty` when `ty` is either a committed [`FlatFieldsEntry`] or a plain non-flattened struct.
    pub fn leaf_spec_for_type(
        &self,
        table: &TypeTable,
        interns: &Interns,
        ty: TypeId,
    ) -> Option<Vec<(String, TypeId)>> {
        if table.crosses_transparent_union(ty) {
            return None;
        }
        let peeled = table.peeled(ty);
        if let Some(entry) = self.entries.get(&peeled) {
            return Some(match entry {
                FlatFieldsEntry::StandaloneArray(arr) => {
                    arr.keys.iter().map(|k| (k.clone(), arr.elem_ty)).collect()
                }
                FlatFieldsEntry::FlattenedStruct(st) => st.all_leaf_keys(),
            });
        }
        let desc = table.get(peeled)?;
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        else {
            return None;
        };
        let mut out = Vec::with_capacity(fields.len());
        for f in fields {
            if table.is_zst(f.ty) {
                continue;
            }
            let key = resolve_field_key(interns, f.key)?;
            out.push((key, f.ty));
        }
        Some(out)
    }

    /// Computes the fail-closed whole-program [`FlatFieldsPlan`] over post-SSA `live` items.
    ///
    /// Strictly excludes any [`TypeId`] committed by `pod_flat` or `flat_i64_array`, and clears
    /// the entire plan if any live item is opaque/unlowered.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "heap-free convenience wrapper around analyze_with_heap used by unit tests"
        )
    )]
    pub fn analyze<F: Borrow<Func>, V: ReprBodyAudit>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, V>,
        live: &BTreeSet<JsName>,
        opts: &Opts,
        pod_flat: Option<&PodFlatPlan>,
        flat_i64_array: Option<&FlatI64ArrayPlan>,
    ) -> Self {
        Self::analyze_with_heap(
            table,
            funcs,
            repr_bodies,
            live,
            opts,
            pod_flat,
            flat_i64_array,
            None,
        )
    }

    /// Like [`Self::analyze`], also honoring finalized [`HeapPlan`] field-representation plans
    /// (`split_i64_fields` and `smi_u32_fields`) so structs with split 64-bit fields stay
    /// unflattened and structs with signed-SMI `u32` fields are never embedded as `FlatStruct`
    /// children.
    #[expect(
        clippy::too_many_arguments,
        reason = "whole-program analysis delegates with optional daemon-RAM cache"
    )]
    pub fn analyze_with_heap<F: Borrow<Func>, V: ReprBodyAudit>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, V>,
        live: &BTreeSet<JsName>,
        opts: &Opts,
        pod_flat: Option<&PodFlatPlan>,
        flat_i64_array: Option<&FlatI64ArrayPlan>,
        heap: Option<&HeapPlan>,
    ) -> Self {
        Self::analyze_with_heap_cached(
            table,
            funcs,
            repr_bodies,
            live,
            opts,
            pod_flat,
            flat_i64_array,
            heap,
            None,
            None,
        )
    }

    /// Like [`Self::analyze_with_heap`], reusing per-function audit deltas from `ram_cache` on
    /// warm incremental edits.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "whole-program analysis threads item table, post-SSA funcs, repr bodies, live set, opts, predecessor plans, and optional daemon cache"
    )]
    pub(crate) fn analyze_with_heap_cached<F: Borrow<Func>, V: ReprBodyAudit>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, V>,
        live: &BTreeSet<JsName>,
        opts: &Opts,
        pod_flat: Option<&PodFlatPlan>,
        flat_i64_array: Option<&FlatI64ArrayPlan>,
        heap: Option<&HeapPlan>,
        ram_cache: Option<&crate::link::thin_lto::stage2::post_o_cache::PostOB1MemCache>,
        digests: Option<&crate::link::thin_lto::stage2::post_o_cache::StageFnDigests>,
    ) -> Self {
        let universes = collect_unique_universes(table, live);
        if universes.is_empty() || !universes_have_any_candidate(&universes) {
            return Self::default();
        }

        // 1. Fail-closed item-boundary audit: any live opaque/unlowered item clears the plan.
        //    Defer `repr_bodies` to the layout-agnostic check below so promoted `Rc`/`Arc`/
        //    `RefCell`/`Mutex`/`RwLock` wrappers and non-cloning native collection operations
        //    (which store/return `V` polymorphically without inspecting `V`'s JS properties or
        //    `PhantomData<T>` type arguments) do not over-poison inner structs, while collection
        //    key types `K` and non-agnostic `repr_bodies` (e.g. `Clone`, `RcFromSliceCopy`,
        //    boundary items, or opaque items) remain fail-closed.
        let mut boundary_audit = match audit_post_ssa_boundaries_with_repr(
            table,
            funcs,
            repr_bodies,
            live,
            opts,
            is_synthesized_opaque,
            |_| true,
        ) {
            PostSsaBoundaryAudit::Complete(audit) => audit,
            PostSsaBoundaryAudit::OpaqueItem { .. } => return Self::default(),
        };
        let mut collection_key_taints: Vec<TypeId> = Vec::new();
        for name in live {
            let Some(repr_body) = repr_bodies.get(name) else {
                continue;
            };
            let Some(item) = table.get(name) else {
                continue;
            };
            if repr_body.is_inert_stub()
                || (!is_root_or_js_boundary_item(item, opts)
                    && is_layout_agnostic_rc_cell_repr_body(item))
            {
                continue;
            }
            if !is_root_or_js_boundary_item(item, opts) {
                if let Some(key_tys) = collection_repr_body_tainted_keys(item) {
                    collection_key_taints.extend(key_tys);
                    continue;
                }
            }
            if let (Some(body), Some(interns)) = (item.jir.body(), item.jir.interns()) {
                boundary_audit.mark_closure_local(
                    body_mentioned_types(body),
                    TypeEscapeFlags::UNLOWERED_REF,
                    &interns.types,
                    Some(interns),
                );
            } else if let (Some(Ok(func)), Some(interns)) = (funcs.get(name), item.jir.interns()) {
                boundary_audit.mark_closure_local(
                    func_referenced_types(func.borrow()),
                    TypeEscapeFlags::UNLOWERED_REF,
                    &interns.types,
                    Some(interns),
                );
            } else {
                return Self::default();
            }
        }

        // 2. Merge global descriptors across live universes and verify field-key / enum-repr
        //    consistency across universes.
        let MergedUniverse {
            global,
            unsafe_cells,
            export_schema_roots,
            disqualified: mut disq_types,
        } = merge_universes(&universes, PointerFormAgreement::Exact);

        let UniverseFacts {
            struct_field_keys,
            null_niche_tys,
            disq_field_name_mismatch,
        } = collect_universe_facts(&universes);
        disq_types.extend(disq_field_name_mismatch);

        // Exclude types already claimed by PodFlatPlan, FlatI64ArrayPlan, or split_i64_fields.
        if let Some(pf) = pod_flat {
            for ty in pf.types() {
                disq_types.insert(ty);
            }
        }
        if let Some(fi64) = flat_i64_array {
            for ty in fi64.types() {
                disq_types.insert(ty);
            }
        }
        let mut smi_u32_struct_tys: BTreeSet<TypeId> = BTreeSet::new();
        if let Some(h) = heap {
            for &(ty, _) in h.split_i64_fields() {
                disq_types.insert(ty);
            }
            for &(ty, _) in h.smi_u32_fields() {
                smi_u32_struct_tys.insert(ty);
            }
        }

        // Propagate export schema roots through boundary closure.
        for (ty, _) in &export_schema_roots {
            boundary_audit.mark_closure_global(*ty, TypeEscapeFlags::BOUNDARY_WALK, &global);
        }

        // Vtable items are audited per-vtable below (directly disqualifying each erased concrete
        // type and failing closed to full closure only when a vtable target is unaudited), so a
        // boxed `dyn Fn` closure capturing `Rc<Stores>` / `InternalNode` does not transitively
        // poison unrelated structs.
        let escape_mask =
            TypeEscapeFlags::BOUNDARY_WALK | TypeEscapeFlags::REPR_C | TypeEscapeFlags::STATIC_INIT;

        for (&ty, desc) in &global {
            if boundary_audit.intersects(ty, escape_mask)
                || unsafe_cells.contains(&ty)
                || desc.js.crosses_transparent_union
                || desc.abi() != NominalAbi::Rust
                || desc.layout.has_own_drop()
                || desc.boundary() != PinnedBoundary::None
                || desc.boundary_kind() != BoundaryKind::None
                || desc.candidate().is_special_repr()
                || desc.iterator() != IteratorIdentity::None
            {
                disq_types.insert(ty);
            }
        }

        // 3. Discover candidate standalone small arrays `[T; 2..=4]` and candidate internal structs
        //    (eligible to be either embedded children or flattened parents).
        let mut array_candidates: BTreeMap<TypeId, FlatArrayLayout> = BTreeMap::new();
        let mut struct_candidates: BTreeSet<TypeId> = BTreeSet::new();

        for (&ty, desc) in &global {
            if disq_types.contains(&ty) || desc.js.transparent.is_some() {
                continue;
            }
            if let Some(arr) =
                classify_small_array_candidate(&global, &unsafe_cells, &null_niche_tys, desc)
            {
                array_candidates.insert(ty, arr);
            } else if is_struct_candidate_desc(&global, &unsafe_cells, &struct_field_keys, desc) {
                struct_candidates.insert(ty);
            }
        }

        if array_candidates.is_empty() && struct_candidates.is_empty() {
            return Self::default();
        }

        let can_unbox_string_fields =
            heap.is_some_and(|h| h.native_string_enabled() && !h.string_capacity_observed());
        let mut unboxed_str_candidates: BTreeSet<(TypeId, u32)> = BTreeSet::new();
        if can_unbox_string_fields {
            for &st_ty in &struct_candidates {
                let Some(desc) = global.get(&st_ty) else {
                    continue;
                };
                let TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } = &desc.kind
                else {
                    continue;
                };
                for (idx, f) in fields.iter().enumerate() {
                    let Some(fdesc) = global.get(&f.ty) else {
                        continue;
                    };
                    if !fdesc.layout.is_zst()
                        && !fdesc.js.crosses_transparent_union
                        && !unsafe_cells.contains(&f.ty)
                        && f.ty == peel_global(f.ty, &global)
                        && fdesc.candidate() == RepresentationCandidate::String
                    {
                        unboxed_str_candidates.insert((st_ty, idx as u32));
                    }
                }
            }
        }

        // Track disqualifications at four granularities:
        // - `disq_standalone_arr`: `[T; N]` cannot be standalone `{ _0, _1, ... }`.
        // - `disq_struct`: `S` cannot be a flattened struct (its JS object layout must stay unchanged).
        // - `disq_embed_field`: `(Parent, field_idx)` cannot flatten field `field_idx` into `Parent`.
        // - `disq_unboxed_str_field`: `(Parent, field_idx)` cannot unbox `NativeString` field `field_idx`.
        let mut disq_standalone_arr: BTreeSet<TypeId> = disq_types.clone();
        let mut disq_struct: BTreeSet<TypeId> = disq_types.clone();
        let mut disq_embed_field: BTreeSet<(TypeId, u32)> = BTreeSet::new();
        let mut disq_embed_child: BTreeSet<TypeId> = disq_types.clone();
        let mut disq_unboxed_str_field: BTreeSet<(TypeId, u32)> = BTreeSet::new();

        // 4. Audit global descriptors (unions, UnsafeCells, raw pointers, Slot references),
        //    collection key taints from layout-agnostic map repr_bodies, and live vtable items.
        audit_descriptors(
            &global,
            &unsafe_cells,
            &array_candidates,
            &struct_candidates,
            &mut disq_standalone_arr,
            &mut disq_struct,
            &mut disq_embed_field,
        );
        for k_ty in collection_key_taints {
            disqualify_by_value_closure_all(
                &global,
                k_ty,
                &mut disq_standalone_arr,
                &mut disq_struct,
                &mut disq_embed_child,
            );
        }

        let op_policy = heap.map(|h| {
            let skip_fast_str_hooks =
                h.typed_heap_enabled() && (!h.fat_str() || opts.is_optimized());
            InterceptedOpPolicy::from_heap(h, h.fat_str())
                .with_skip_fast_str_hooks(skip_fast_str_hooks)
        });
        if !audit_vtable_items_for_flat_fields(
            table,
            funcs,
            repr_bodies,
            live,
            opts,
            op_policy,
            &global,
            &mut disq_standalone_arr,
            &mut disq_struct,
            &mut disq_embed_child,
        ) {
            return Self::default();
        }

        // 5. Audit all live static items and JIR functions.
        let mut addr_observed_sub: BTreeSet<TypeId> = BTreeSet::new();
        let mut pending_materialized_borrows: Vec<(Vec<(TypeId, u32)>, TypeId)> = Vec::new();
        let mut func_work: Vec<(&JsName, &Func, &Interns)> = Vec::new();

        for name in live {
            if repr_bodies.contains_key(name) {
                continue;
            }
            let Some(item) = table.get(name) else {
                continue;
            };
            if let (Some(policy), Some(BodySemantic::Standard(op))) =
                (op_policy, item.jir.semantic())
            {
                if policy.skips_hook_in_reachability(op) {
                    continue;
                }
            }
            let Some(interns) = item.jir.interns() else {
                continue;
            };
            if item.kind == ItemKind::Static {
                if let Some(sb) = item.jir.body().and_then(Body::as_static) {
                    disqualify_global_closure(
                        &global,
                        sb.ty,
                        &mut disq_standalone_arr,
                        &mut disq_struct,
                    );
                }
                continue;
            }
            let Some(func) = funcs
                .get(name)
                .and_then(|r| r.as_ref().ok())
                .map(Borrow::borrow)
            else {
                continue;
            };
            func_work.push((name, func, interns));
        }

        let workers = crate::par::num_threads();
        if let (Some(cache), Some(d)) = (ram_cache, digests) {
            use crate::link::thin_lto::stage2::post_o_cache::{combine_hash, CachedDelta};
            use mires_object::jir::hash::{Hash128, Hasher128};
            use std::sync::Arc;

            let env_hash = {
                let mut h = Hasher128::new();
                h.write(b"mires.flat_fields.fn_env.v1\0");
                h.write(&[u8::from(opts.is_optimized())]);
                h.write(&d.universes_digest(live).to_bytes());
                match heap {
                    Some(hp) => {
                        h.write(&[1]);
                        h.write(&hp.content_digest().to_bytes());
                    }
                    None => h.write(&[0]),
                }
                h.write(&(unsafe_cells.len() as u64).to_le_bytes());
                for &ty in &unsafe_cells {
                    h.write(&ty.0.to_le_bytes());
                }
                h.write(&(array_candidates.len() as u64).to_le_bytes());
                for (&ty, layout) in &array_candidates {
                    h.write(&ty.0.to_le_bytes());
                    h.write(&(layout.len as u64).to_le_bytes());
                    h.write(&layout.elem_ty.0.to_le_bytes());
                    h.write(&[match layout.elem_kind {
                        FlatLeafKind::DirectScalar => 0u8,
                        FlatLeafKind::NullNicheOrRef => 1,
                    }]);
                }
                h.write(&(struct_candidates.len() as u64).to_le_bytes());
                for &ty in &struct_candidates {
                    h.write(&ty.0.to_le_bytes());
                }
                h.write(&(unboxed_str_candidates.len() as u64).to_le_bytes());
                for &(ty, f) in &unboxed_str_candidates {
                    h.write(&ty.0.to_le_bytes());
                    h.write(&f.to_le_bytes());
                }
                h.finish()
            };
            let keys: Vec<Option<Hash128>> = func_work
                .iter()
                .map(|&(name, _, _)| {
                    d.exact_of(name)
                        .map(|fh| combine_hash(b"mires.flat_fields.fn.v1\0", fh, env_hash))
                })
                .collect();
            let probe_keys: Vec<Hash128> = keys.iter().copied().flatten().collect();
            let cached_hits = cache.get_flat_fields_fn_batch(&probe_keys);
            let mut hit_iter = cached_hits.into_iter();
            let mut misses: Vec<(usize, Option<Hash128>)> = Vec::new();
            for (idx, key_opt) in keys.into_iter().enumerate() {
                let hit = key_opt.and_then(|_| hit_iter.next().flatten());
                match hit {
                    Some(CachedDelta::Empty) => {}
                    Some(CachedDelta::NonEmpty(delta)) => {
                        disq_standalone_arr.extend(delta.disq_standalone_arr.iter().copied());
                        disq_struct.extend(delta.disq_struct.iter().copied());
                        disq_embed_field.extend(delta.disq_embed_field.iter().copied());
                        disq_embed_child.extend(delta.disq_embed_child.iter().copied());
                        disq_unboxed_str_field.extend(delta.disq_unboxed_str_field.iter().copied());
                        addr_observed_sub.extend(delta.addr_observed_sub.iter().copied());
                        pending_materialized_borrows
                            .extend(delta.pending_materialized_borrows.iter().cloned());
                    }
                    None => misses.push((idx, key_opt)),
                }
            }
            if !misses.is_empty() {
                let audit_chunk = |chunk: &[(usize, Option<Hash128>)]| {
                    let mut chunk_delta = LocalSsaAuditDelta::default();
                    let mut chunk_cache: Vec<(Hash128, CachedDelta<LocalSsaAuditDelta>)> =
                        Vec::with_capacity(chunk.len());
                    for &(idx, key_opt) in chunk {
                        let (_, func, interns) = func_work[idx];
                        let mut local = LocalSsaAuditDelta::default();
                        let mut audit_state = SsaAuditState {
                            table,
                            global: &global,
                            unsafe_cells: &unsafe_cells,
                            heap,
                            array_candidates: &array_candidates,
                            struct_candidates: &struct_candidates,
                            unboxed_str_candidates: &unboxed_str_candidates,
                            disq_standalone_arr: &mut local.disq_standalone_arr,
                            disq_struct: &mut local.disq_struct,
                            disq_embed_field: &mut local.disq_embed_field,
                            disq_embed_child: &mut local.disq_embed_child,
                            disq_unboxed_str_field: &mut local.disq_unboxed_str_field,
                            addr_observed_sub: &mut local.addr_observed_sub,
                            pending_materialized_borrows: &mut local.pending_materialized_borrows,
                        };
                        audit_func(func, interns, opts, &mut audit_state);
                        if local.is_empty() {
                            if let Some(k) = key_opt {
                                chunk_cache.push((k, CachedDelta::Empty));
                            }
                        } else {
                            chunk_delta.merge_ref(&local);
                            if let Some(k) = key_opt {
                                chunk_cache.push((k, CachedDelta::NonEmpty(Arc::new(local))));
                            }
                        }
                    }
                    (chunk_delta, chunk_cache)
                };
                type FlatFieldsChunkPartial = (
                    LocalSsaAuditDelta,
                    Vec<(Hash128, CachedDelta<LocalSsaAuditDelta>)>,
                );
                let partials: Vec<FlatFieldsChunkPartial> = if workers > 1 && misses.len() > 16 {
                    misses.sort_by(|a, b| {
                        let weight = |idx: usize| -> usize {
                            func_work[idx]
                                .1
                                .blocks
                                .iter()
                                .map(|blk| blk.plain_ops.len() + 2)
                                .sum()
                        };
                        weight(b.0)
                            .cmp(&weight(a.0))
                            .then_with(|| func_work[a.0].0.cmp(func_work[b.0].0))
                    });
                    let n_chunks = (workers * 4).clamp(1, misses.len());
                    let mut chunks: Vec<Vec<(usize, Option<Hash128>)>> =
                        (0..n_chunks).map(|_| Vec::new()).collect();
                    for (i, entry) in misses.into_iter().enumerate() {
                        chunks[i % n_chunks].push(entry);
                    }
                    crate::par::map(&chunks, |chunk| audit_chunk(chunk))
                } else {
                    vec![audit_chunk(&misses)]
                };
                let mut to_insert: Vec<(Hash128, CachedDelta<LocalSsaAuditDelta>)> = Vec::new();
                for (delta, part_cache) in partials {
                    disq_standalone_arr.extend(delta.disq_standalone_arr);
                    disq_struct.extend(delta.disq_struct);
                    disq_embed_field.extend(delta.disq_embed_field);
                    disq_embed_child.extend(delta.disq_embed_child);
                    disq_unboxed_str_field.extend(delta.disq_unboxed_str_field);
                    addr_observed_sub.extend(delta.addr_observed_sub);
                    pending_materialized_borrows.extend(delta.pending_materialized_borrows);
                    to_insert.extend(part_cache);
                }
                if !to_insert.is_empty() {
                    cache.insert_flat_fields_fn_batch(to_insert);
                }
            }
        } else if workers <= 1 || func_work.len() <= 1 {
            let mut audit_state = SsaAuditState {
                table,
                global: &global,
                unsafe_cells: &unsafe_cells,
                heap,
                array_candidates: &array_candidates,
                struct_candidates: &struct_candidates,
                unboxed_str_candidates: &unboxed_str_candidates,
                disq_standalone_arr: &mut disq_standalone_arr,
                disq_struct: &mut disq_struct,
                disq_embed_field: &mut disq_embed_field,
                disq_embed_child: &mut disq_embed_child,
                disq_unboxed_str_field: &mut disq_unboxed_str_field,
                addr_observed_sub: &mut addr_observed_sub,
                pending_materialized_borrows: &mut pending_materialized_borrows,
            };
            for (_, func, interns) in func_work {
                audit_func(func, interns, opts, &mut audit_state);
            }
        } else {
            func_work.sort_by(|a, b| {
                let weight = |f: &Func| -> usize {
                    f.blocks.iter().map(|blk| blk.plain_ops.len() + 2).sum()
                };
                weight(b.1).cmp(&weight(a.1)).then_with(|| a.0.cmp(b.0))
            });
            let n_chunks = (workers * 4).clamp(1, func_work.len());
            let mut chunks: Vec<Vec<(&Func, &Interns)>> =
                (0..n_chunks).map(|_| Vec::new()).collect();
            for (i, (_, func, interns)) in func_work.into_iter().enumerate() {
                chunks[i % n_chunks].push((func, interns));
            }
            let deltas = crate::par::map(&chunks, |chunk| {
                let mut local = LocalSsaAuditDelta::default();
                let mut audit_state = SsaAuditState {
                    table,
                    global: &global,
                    unsafe_cells: &unsafe_cells,
                    heap,
                    array_candidates: &array_candidates,
                    struct_candidates: &struct_candidates,
                    unboxed_str_candidates: &unboxed_str_candidates,
                    disq_standalone_arr: &mut local.disq_standalone_arr,
                    disq_struct: &mut local.disq_struct,
                    disq_embed_field: &mut local.disq_embed_field,
                    disq_embed_child: &mut local.disq_embed_child,
                    disq_unboxed_str_field: &mut local.disq_unboxed_str_field,
                    addr_observed_sub: &mut local.addr_observed_sub,
                    pending_materialized_borrows: &mut local.pending_materialized_borrows,
                };
                for &(func, interns) in chunk {
                    audit_func(func, interns, opts, &mut audit_state);
                }
                local
            });
            for delta in deltas {
                disq_standalone_arr.extend(delta.disq_standalone_arr);
                disq_struct.extend(delta.disq_struct);
                disq_embed_field.extend(delta.disq_embed_field);
                disq_embed_child.extend(delta.disq_embed_child);
                disq_unboxed_str_field.extend(delta.disq_unboxed_str_field);
                addr_observed_sub.extend(delta.addr_observed_sub);
                pending_materialized_borrows.extend(delta.pending_materialized_borrows);
            }
        }

        // Resolve deferred shared-borrow materialization checks: fail closed whenever the
        // materialized sub-aggregate's address/identity is observed anywhere in the program
        // (`_boxes` tracking was already checked per-function via `HeapPlan::ty_needs_box_tracking`).
        for (fields, sub_ty) in pending_materialized_borrows {
            if addr_observed_sub.contains(&sub_ty) {
                for pair in fields {
                    disq_embed_field.insert(pair);
                }
            }
        }

        // 6. Finalize committed entries in deterministic bottom-up order:
        //    - First commit surviving standalone small arrays.
        //    - Then iteratively compute flattened struct layouts bottom-up up to
        //      `MAX_FLAT_NESTING_DEPTH` so nested embeddings (e.g. `Node { bbox: AABB }` where
        //      `AABB { lower: [f64; 2], upper: [f64; 2] }`) compose cleanly and atomically.
        let mut entries: BTreeMap<TypeId, FlatFieldsEntry> = BTreeMap::new();
        for (&ty, layout) in &array_candidates {
            if !disq_standalone_arr.contains(&ty) {
                entries.insert(ty, FlatFieldsEntry::StandaloneArray(layout.clone()));
            }
        }

        // Pre-compute plain-child-struct leaf specs (for non-flattened structs like
        // `BBox { min_x, min_y, max_x, max_y }` that can be embedded into a `Parent`).
        // Exclude structs carrying `smi_u32_fields` because `FlatFieldsSub` steps reset
        // `PlaceMeta` to `Plain` rather than `SmiU32Field`.
        let mut resolved_child_leaves: ResolvedChildLeaves = BTreeMap::new();
        for &st_ty in &struct_candidates {
            if smi_u32_struct_tys.contains(&st_ty) {
                continue;
            }
            if let Some(leaves) = collect_plain_struct_leaves(
                &global,
                &unsafe_cells,
                &null_niche_tys,
                &struct_field_keys,
                st_ty,
            ) {
                if !leaves.is_empty() && leaves.len() <= MAX_EMBEDDED_CHILD_LEAVES {
                    resolved_child_leaves.insert(st_ty, (false, leaves));
                }
            }
        }

        // Iterative bottom-up fixpoint for struct flattening (bounded by `MAX_FLAT_NESTING_DEPTH`).
        let layout_ctx = BuildStructLayoutCtx {
            global: &global,
            struct_field_keys: &struct_field_keys,
            array_candidates: &array_candidates,
            disq_embed_field: &disq_embed_field,
            disq_types: &disq_embed_child,
            unboxed_str_candidates: &unboxed_str_candidates,
            disq_unboxed_str_field: &disq_unboxed_str_field,
        };
        let mut committed_structs: BTreeMap<TypeId, FlatStructLayout> = BTreeMap::new();
        for _pass in 0..MAX_FLAT_NESTING_DEPTH {
            let mut changed = false;
            for &st_ty in &struct_candidates {
                if disq_struct.contains(&st_ty) {
                    continue;
                }
                let Some(layout) =
                    build_flat_struct_layout(st_ty, &layout_ctx, &resolved_child_leaves)
                else {
                    continue;
                };
                if !layout.has_flattened_field() || layout.total_js_keys > MAX_FLAT_STRUCT_KEYS {
                    continue;
                }
                // Export leaf spec of this flattened struct so outer parents can embed it too,
                // provided all its leaves are direct scalar / NullNiche / thin-ref leaves, it has
                // no `smi_u32_fields`, and it fits within `MAX_EMBEDDED_CHILD_LEAVES`.
                if !smi_u32_struct_tys.contains(&st_ty) {
                    if let Some(flat_leaves) = extract_embeddable_leaves_from_flat_struct(
                        &global,
                        &unsafe_cells,
                        &null_niche_tys,
                        &layout,
                    ) {
                        if !flat_leaves.is_empty() && flat_leaves.len() <= MAX_EMBEDDED_CHILD_LEAVES
                        {
                            let new_val = (true, flat_leaves);
                            if resolved_child_leaves.get(&st_ty) != Some(&new_val) {
                                resolved_child_leaves.insert(st_ty, new_val);
                                changed = true;
                            }
                        }
                    }
                }
                if committed_structs.get(&st_ty) != Some(&layout) {
                    committed_structs.insert(st_ty, layout);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        for (ty, layout) in committed_structs {
            entries.insert(ty, FlatFieldsEntry::FlattenedStruct(layout));
        }

        let audited_live = (!entries.is_empty()).then(|| live.clone());
        Self {
            entries,
            audited_live,
        }
    }
}

struct UniverseFacts {
    struct_field_keys: BTreeMap<TypeId, Vec<Option<String>>>,
    null_niche_tys: BTreeMap<TypeId, FlatLeafKind>,
    disq_field_name_mismatch: BTreeSet<TypeId>,
}

fn resolve_field_key(interns: &Interns, key: FieldKey) -> Option<String> {
    match key {
        FieldKey::Name(id) => {
            let name = interns.str(id)?;
            if name == jsast::PROTO_KEY || name.contains('$') || !jsast::is_plain_ident(name) {
                return None;
            }
            Some(name.to_owned())
        }
        FieldKey::Index(i) => Some(format!("_{i}")),
        FieldKey::Transparent => None,
    }
}

fn universes_have_any_candidate(universes: &[&Interns]) -> bool {
    for u in universes {
        for desc in u.types.iter() {
            if desc.js.transparent.is_some() || desc.layout.is_zst() || !desc.layout.is_sized() {
                continue;
            }
            match &desc.kind {
                TypeKind::Array { length, .. }
                    if (*length as usize) >= MIN_FLAT_ARRAY_LEN
                        && (*length as usize) <= MAX_FLAT_ARRAY_LEN =>
                {
                    return true;
                }
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } if !fields.is_empty() && !desc.candidate().is_special_repr() => {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

struct SingleUniverseFacts {
    struct_field_keys: BTreeMap<TypeId, Vec<Option<String>>>,
    direct_enum_leaf_tys: BTreeMap<TypeId, FlatLeafKind>,
    non_direct_enum_tys: BTreeSet<TypeId>,
}

fn collect_one_universe_facts(u: &Interns) -> SingleUniverseFacts {
    let mut struct_field_keys: BTreeMap<TypeId, Vec<Option<String>>> = BTreeMap::new();
    let mut direct_enum_leaf_tys: BTreeMap<TypeId, FlatLeafKind> = BTreeMap::new();
    let mut non_direct_enum_tys: BTreeSet<TypeId> = BTreeSet::new();

    for desc in u.types.iter() {
        let ty = desc.id;
        let enum_leaf_kind = match u.types.enum_repr(ty) {
            Some(EnumRepr::Specialized(SpecializedEnumRepr::NullNiche { .. }))
                if !desc.js.is_indirect =>
            {
                Some(FlatLeafKind::NullNicheOrRef)
            }
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::ZeroNicheU32 { .. } | SpecializedEnumRepr::TaggedInt(_),
            )) if !desc.js.is_indirect && !desc.layout.needs_drop() => {
                Some(FlatLeafKind::DirectScalar)
            }
            _ => None,
        };
        if let Some(leaf_kind) = enum_leaf_kind {
            match direct_enum_leaf_tys.get(&ty) {
                Some(&prev) if prev != leaf_kind => {
                    non_direct_enum_tys.insert(ty);
                }
                _ => {
                    direct_enum_leaf_tys.insert(ty, leaf_kind);
                }
            }
        } else if matches!(
            desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            }
        ) {
            non_direct_enum_tys.insert(ty);
        }
        if let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &desc.kind
        {
            let keys: Vec<Option<String>> = fields
                .iter()
                .map(|f| {
                    if u.types.is_zst(f.ty) {
                        None
                    } else {
                        resolve_field_key(u, f.key)
                    }
                })
                .collect();
            struct_field_keys.entry(ty).or_insert(keys);
        }
    }

    SingleUniverseFacts {
        struct_field_keys,
        direct_enum_leaf_tys,
        non_direct_enum_tys,
    }
}

fn collect_universe_facts(universes: &[&Interns]) -> UniverseFacts {
    let mut struct_field_keys: BTreeMap<TypeId, Vec<Option<String>>> = BTreeMap::new();
    let mut direct_enum_leaf_tys: BTreeMap<TypeId, FlatLeafKind> = BTreeMap::new();
    let mut non_direct_enum_tys: BTreeSet<TypeId> = BTreeSet::new();
    let mut disq_field_name_mismatch: BTreeSet<TypeId> = BTreeSet::new();

    let per_universe = crate::par::map(universes, |&u| collect_one_universe_facts(u));
    for local in per_universe {
        non_direct_enum_tys.extend(local.non_direct_enum_tys);
        for (ty, leaf_kind) in local.direct_enum_leaf_tys {
            match direct_enum_leaf_tys.get(&ty) {
                Some(&prev) if prev != leaf_kind => {
                    non_direct_enum_tys.insert(ty);
                }
                _ => {
                    direct_enum_leaf_tys.insert(ty, leaf_kind);
                }
            }
        }
        for (ty, keys) in local.struct_field_keys {
            match struct_field_keys.get(&ty) {
                Some(prev) if prev != &keys => {
                    disq_field_name_mismatch.insert(ty);
                }
                Some(_) => {}
                None => {
                    struct_field_keys.insert(ty, keys);
                }
            }
        }
    }

    // Cross-universe agreement: only treat an enum as a direct leaf if EVERY universe that knows
    // it agrees on the exact leaf kind.
    for bad in non_direct_enum_tys {
        direct_enum_leaf_tys.remove(&bad);
    }

    UniverseFacts {
        struct_field_keys,
        null_niche_tys: direct_enum_leaf_tys,
        disq_field_name_mismatch,
    }
}

/// Classifies whether `ty` is a direct scalar (`f64`, `f32`, `i32`, `u32`, `bool`, `ZeroNicheU32`,
/// `TaggedInt`) or a direct `NullNiche` / `Option<Box<U>>` / thin direct reference eligible as a
/// flattened leaf.
fn classify_flat_leaf(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
    null_niche_tys: &BTreeMap<TypeId, FlatLeafKind>,
    ty: TypeId,
) -> Option<FlatLeafKind> {
    let raw_desc = global.get(&ty)?;
    if raw_desc.layout.is_zst()
        || !raw_desc.layout.is_sized()
        || raw_desc.js.is_indirect
        || raw_desc.js.crosses_transparent_union
        || raw_desc.boundary() != PinnedBoundary::None
        || raw_desc.boundary_kind() != BoundaryKind::None
        || unsafe_cells.contains(&ty)
    {
        return None;
    }

    // Direct specialized enum (`NullNiche`, `ZeroNicheU32`, `TaggedInt`) — allowed even with
    // structural drop (`!has_own_drop()`).
    if let Some(&kind) = null_niche_tys.get(&ty) {
        if !raw_desc.layout.has_own_drop() {
            return Some(kind);
        }
    }

    // Direct thin `Box<T>` (before peeling transparent wrapper to raw pointer).
    if raw_desc.candidate() == RepresentationCandidate::Box
        && raw_desc.js.pointer_form() == Some(PointerForm::Thin)
        && !raw_desc.layout.has_own_drop()
    {
        return Some(FlatLeafKind::NullNicheOrRef);
    }

    let peeled = peel_global(ty, global);
    let desc = global.get(&peeled)?;
    if desc.layout.is_zst()
        || !desc.layout.is_sized()
        || desc.js.is_indirect
        || desc.js.crosses_transparent_union
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
        || unsafe_cells.contains(&peeled)
    {
        return None;
    }

    if let Some(&kind) = null_niche_tys.get(&peeled) {
        if !desc.layout.has_own_drop() {
            return Some(kind);
        }
    }

    match &desc.kind {
        TypeKind::Float(FloatWidth::F64 | FloatWidth::F32)
        | TypeKind::Integer {
            width: IntWidth::W32,
            ..
        }
        | TypeKind::Bool
            if !desc.layout.needs_drop() && !desc.layout.has_own_drop() =>
        {
            Some(FlatLeafKind::DirectScalar)
        }
        TypeKind::Reference { .. } if desc.js.pointer_form() == Some(PointerForm::Thin) => {
            Some(FlatLeafKind::NullNicheOrRef)
        }
        _ => None,
    }
}

/// Like `flat_common::is_plain_indirect_candidate_desc`, except `DropKind::Structural` is
/// permitted (e.g., `[Option<Box<T>>; 4]` or `Quad { children: [Option<Box<Quad>>; 4], .. }`).
/// Custom `Drop` (`has_own_drop()`) remains strictly excluded.
fn is_flat_fields_candidate_desc(desc: &TypeDescriptor, unsafe_cells: &BTreeSet<TypeId>) -> bool {
    desc.js.peeled == desc.id
        && desc.js.transparent.is_none()
        && !desc.js.crosses_transparent_union
        && desc.js.unsized_tail().is_none()
        && desc.js.is_indirect
        && desc.layout.is_sized()
        && !desc.layout.is_zst()
        && !desc.layout.has_own_drop()
        && desc.candidate() == RepresentationCandidate::None
        && desc.boundary() == PinnedBoundary::None
        && desc.boundary_kind() == BoundaryKind::None
        && desc.iterator() == IteratorIdentity::None
        && !unsafe_cells.contains(&desc.id)
}

fn classify_small_array_candidate(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
    null_niche_tys: &BTreeMap<TypeId, FlatLeafKind>,
    desc: &TypeDescriptor,
) -> Option<FlatArrayLayout> {
    if !is_flat_fields_candidate_desc(desc, unsafe_cells) {
        return None;
    }
    let TypeKind::Array { element, length } = desc.kind else {
        return None;
    };
    let len = usize::try_from(length).ok()?;
    if !(MIN_FLAT_ARRAY_LEN..=MAX_FLAT_ARRAY_LEN).contains(&len) {
        return None;
    }
    let elem_kind = classify_flat_leaf(global, unsafe_cells, null_niche_tys, element)?;
    let keys = (0..len).map(FlatFieldsPlan::standalone_index_key).collect();
    Some(FlatArrayLayout {
        len,
        elem_ty: element,
        elem_kind,
        keys,
    })
}

fn is_struct_candidate_desc(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
    struct_field_keys: &BTreeMap<TypeId, Vec<Option<String>>>,
    desc: &TypeDescriptor,
) -> bool {
    if !is_flat_fields_candidate_desc(desc, unsafe_cells)
        || desc.abi() != NominalAbi::Rust
        || desc.layout.has_own_drop()
        || desc.js.transparent.is_some()
        || desc.js.unsized_tail().is_some()
    {
        return false;
    }
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    if fields.is_empty() {
        return false;
    }
    let Some(keys) = struct_field_keys.get(&desc.id) else {
        return false;
    };
    if keys.len() != fields.len() {
        return false;
    }
    // Every non-ZST field must have a clean, valid JS property name and sized descriptor.
    for (f, key_opt) in fields.iter().zip(keys) {
        let Some(fdesc) = global.get(&f.ty) else {
            return false;
        };
        if !fdesc.layout.is_sized() {
            return false;
        }
        if !fdesc.layout.is_zst() && key_opt.is_none() {
            return false;
        }
    }
    true
}

type EmbedLeafSpec = (String, TypeId, FlatLeafKind, Vec<FlatStep>);
type ResolvedChildLeaves = BTreeMap<TypeId, (bool, Vec<EmbedLeafSpec>)>;

fn collect_plain_struct_leaves(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
    null_niche_tys: &BTreeMap<TypeId, FlatLeafKind>,
    struct_field_keys: &BTreeMap<TypeId, Vec<Option<String>>>,
    st_ty: TypeId,
) -> Option<Vec<EmbedLeafSpec>> {
    let desc = global.get(&st_ty)?;
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    let keys = struct_field_keys.get(&st_ty)?;
    if keys.len() != fields.len() {
        return None;
    }
    let mut out = Vec::new();
    for (i, (f, key_opt)) in fields.iter().zip(keys).enumerate() {
        let fdesc = global.get(&f.ty)?;
        if fdesc.layout.is_zst() {
            continue;
        }
        let key = key_opt.as_ref()?.clone();
        let kind = classify_flat_leaf(global, unsafe_cells, null_niche_tys, f.ty)?;
        out.push((key, f.ty, kind, vec![FlatStep::Field(i as u32)]));
    }
    Some(out)
}

fn extract_embeddable_leaves_from_flat_struct(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
    null_niche_tys: &BTreeMap<TypeId, FlatLeafKind>,
    layout: &FlatStructLayout,
) -> Option<Vec<EmbedLeafSpec>> {
    let mut out = Vec::with_capacity(layout.total_js_keys);
    for (i, field) in layout.fields.iter().enumerate() {
        match field {
            FlatStructField::Zst => {}
            FlatStructField::Direct { key, ty } => {
                let kind = classify_flat_leaf(global, unsafe_cells, null_niche_tys, *ty)?;
                out.push((key.clone(), *ty, kind, vec![FlatStep::Field(i as u32)]));
            }
            FlatStructField::UnboxedString { .. } => return None,
            FlatStructField::FlatArray {
                elem_ty,
                elem_kind,
                keys,
                ..
            } => {
                for (elem_idx, k) in keys.iter().enumerate() {
                    out.push((
                        k.clone(),
                        *elem_ty,
                        *elem_kind,
                        vec![FlatStep::Field(i as u32), FlatStep::ConstIndex(elem_idx)],
                    ));
                }
            }
            FlatStructField::FlatStruct { leaves, .. } => {
                for leaf in leaves {
                    let mut path = Vec::with_capacity(leaf.path.len() + 1);
                    path.push(FlatStep::Field(i as u32));
                    path.extend_from_slice(&leaf.path);
                    out.push((leaf.full_key.clone(), leaf.ty, leaf.kind, path));
                }
            }
        }
    }
    Some(out)
}

struct BuildStructLayoutCtx<'a> {
    global: &'a BTreeMap<TypeId, TypeDescriptor>,
    struct_field_keys: &'a BTreeMap<TypeId, Vec<Option<String>>>,
    array_candidates: &'a BTreeMap<TypeId, FlatArrayLayout>,
    disq_embed_field: &'a BTreeSet<(TypeId, u32)>,
    disq_types: &'a BTreeSet<TypeId>,
    unboxed_str_candidates: &'a BTreeSet<(TypeId, u32)>,
    disq_unboxed_str_field: &'a BTreeSet<(TypeId, u32)>,
}

fn build_flat_struct_layout(
    st_ty: TypeId,
    ctx: &BuildStructLayoutCtx<'_>,
    resolved_child_leaves: &ResolvedChildLeaves,
) -> Option<FlatStructLayout> {
    let BuildStructLayoutCtx {
        global,
        struct_field_keys,
        array_candidates,
        disq_embed_field,
        disq_types,
        unboxed_str_candidates,
        disq_unboxed_str_field,
    } = *ctx;
    let desc = global.get(&st_ty)?;
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    let keys = struct_field_keys.get(&st_ty)?;
    if keys.len() != fields.len() {
        return None;
    }

    let mut out_fields = Vec::with_capacity(fields.len());
    let mut all_keys: BTreeSet<String> = BTreeSet::new();
    let mut total_js_keys = 0usize;

    for (idx, (f, key_opt)) in fields.iter().zip(keys).enumerate() {
        let fdesc = global.get(&f.ty)?;
        if fdesc.layout.is_zst() {
            out_fields.push(FlatStructField::Zst);
            continue;
        }
        let field_key = key_opt.as_ref()?.clone();
        let peeled_field = peel_global(f.ty, global);
        let can_embed = !disq_embed_field.contains(&(st_ty, idx as u32))
            && !fdesc.js.crosses_transparent_union
            && !disq_types.contains(&peeled_field)
            && peeled_field != st_ty;

        // Priority 1: embedded small fixed array `[T; 2..=4]` (directly, without crossing a
        // transparent wrapper whose own representation could differ).
        if can_embed && f.ty == peeled_field {
            if let Some(arr) = array_candidates.get(&peeled_field) {
                let mut sub_keys = Vec::with_capacity(arr.len);
                let mut collision = false;
                for i in 0..arr.len {
                    let k = FlatFieldsPlan::sub_index_key(&field_key, i);
                    if !all_keys.insert(k.clone()) {
                        collision = true;
                        break;
                    }
                    sub_keys.push(k);
                }
                if !collision {
                    total_js_keys += arr.len;
                    out_fields.push(FlatStructField::FlatArray {
                        prefix: field_key,
                        array_ty: peeled_field,
                        len: arr.len,
                        elem_ty: arr.elem_ty,
                        elem_kind: arr.elem_kind,
                        keys: sub_keys,
                    });
                    continue;
                }
                return None;
            }
        }

        // Priority 2: embedded internal child struct (`1..=8` direct/flattened leaves).
        if can_embed && f.ty == peeled_field {
            if let Some((child_is_flattened, child_leaves)) =
                resolved_child_leaves.get(&peeled_field)
            {
                let mut leaves = Vec::with_capacity(child_leaves.len());
                for (suffix, leaf_ty, leaf_kind, leaf_path) in child_leaves {
                    let full_key = FlatFieldsPlan::sub_field_key(&field_key, suffix);
                    if !all_keys.insert(full_key.clone()) {
                        return None;
                    }
                    leaves.push(FlatLeaf {
                        suffix: suffix.clone(),
                        full_key,
                        ty: *leaf_ty,
                        kind: *leaf_kind,
                        path: leaf_path.clone(),
                    });
                }
                total_js_keys += leaves.len();
                out_fields.push(FlatStructField::FlatStruct {
                    prefix: field_key,
                    child_ty: peeled_field,
                    child_is_flattened: *child_is_flattened,
                    leaves,
                });
                continue;
            }
        }

        // Priority 3: read-only `NativeString` field unboxed directly to a bare JS string.
        if unboxed_str_candidates.contains(&(st_ty, idx as u32))
            && !disq_unboxed_str_field.contains(&(st_ty, idx as u32))
            && !disq_embed_field.contains(&(st_ty, idx as u32))
        {
            if !all_keys.insert(field_key.clone()) {
                return None;
            }
            total_js_keys += 1;
            out_fields.push(FlatStructField::UnboxedString {
                key: field_key,
                ty: f.ty,
            });
            continue;
        }

        // Unflattened direct field on `Parent`.
        if !all_keys.insert(field_key.clone()) {
            return None;
        }
        total_js_keys += 1;
        out_fields.push(FlatStructField::Direct {
            key: field_key,
            ty: f.ty,
        });
    }

    Some(FlatStructLayout {
        fields: out_fields,
        total_js_keys,
    })
}

fn disqualify_global_closure(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    root: TypeId,
    out_a: &mut BTreeSet<TypeId>,
    out_b: &mut BTreeSet<TypeId>,
) {
    let mut stack = vec![root];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        out_a.insert(cur);
        out_b.insert(cur);
        let peeled = peel_global(cur, global);
        out_a.insert(peeled);
        out_b.insert(peeled);
        if let Some(desc) = global.get(&cur) {
            for_each_child_type(desc, None, ChildTypeMode::Full, |child| {
                stack.push(child);
            });
        }
    }
}

/// Like [`disqualify_global_closure`], but stops at opaque [`BoundaryKind::HostBox`] wrappers
/// (matching `analysis::type_escape::child_escape_flags`), because JS host code only holds the
/// opaque `HostBox<T>` cell without inspecting `T`'s JS properties.
fn disqualify_host_boundary_closure(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    root: TypeId,
    out_a: &mut BTreeSet<TypeId>,
    out_b: &mut BTreeSet<TypeId>,
) {
    let mut stack = vec![root];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        out_a.insert(cur);
        out_b.insert(cur);
        let peeled = peel_global(cur, global);
        out_a.insert(peeled);
        out_b.insert(peeled);
        if let Some(desc) = global.get(&cur) {
            if desc.boundary_kind() == BoundaryKind::HostBox {
                continue;
            }
            for_each_child_type(desc, None, ChildTypeMode::Full, |child| {
                stack.push(child);
            });
        }
    }
}

/// True for representation-opaque host intrinsics (`HostBox*`, `OpaqueToJs`/`OpaqueFromJs`,
/// `Callback*`, `Task`, `Try`, `Once`, `Init`, and `mires.map.*` polymorphic JS `Map` markers)
/// that never expose or inspect inner Rust struct properties across the JS boundary
/// (`RawToJs`/`RawFromJs` remain non-opaque and fail closed unless synthesized by `react_memo`).
fn is_opaque_flat_fields_host_payload(interns: &Interns, payload: &HostPayload) -> bool {
    match payload {
        HostPayload::Map { .. } => true,
        HostPayload::Marker { section, .. } => matches!(
            interns.str(*section),
            Some(
                "mires.host.callback0"
                    | "mires.host.callback1"
                    | "mires.host.callback2"
                    | "mires.host.callback3"
                    | "mires.host.callback4"
                    | "mires.host.callbackmut"
                    | "mires.host.callbackonce"
                    | "mires.host.callbackdisposable"
                    | "mires.host.callbackscoped"
                    | "mires.host.callbackscopedmut"
                    | "mires.host.callbackscopedonce"
                    | "mires.host.task"
                    | "mires.host.try"
                    | "mires.host.once"
                    | "mires.host.init"
                    | "mires.host.boxnew"
                    | "mires.host.boxref"
                    | "mires.host.boxmut"
                    | "mires.host.boxval"
                    | "mires.host.boxtake"
                    | "mires.host.boxdrop"
                    | "mires.host.boxalive"
                    | "mires.host.opaquetojs"
                    | "mires.host.opaquefromjs"
            )
        ),
        _ => false,
    }
}

/// True for compiler-synthesized `opt/react_memo` `mires.host.rawtojs` / `mires.host.rawfromjs`
/// cache and equality-synthesis transfers (`__mires_react_memo` with synthetic `DefinitionId`
/// prefix `0x4d45_4d4f_0000_0000`).
///
/// Structs pass through `react_memo`'s cache slots and `OpKind::Field` structural equality
/// layout-agnostically, whereas `[T; N]` arrays are indexed via `slotget` in `eq_synth.rs` and
/// must still be disqualified from `StandaloneArray`.
fn is_react_memo_raw_transfer(interns: &Interns, callee: &RCallee, payload: &HostPayload) -> bool {
    const REACT_MEMO_DEF_PREFIX: u64 = 0x4d45_4d4f_0000_0000;
    let HostPayload::Marker {
        section,
        def,
        helpers,
    } = payload
    else {
        return false;
    };
    if !helpers.is_empty()
        || def.crate_id != 0
        || (def.local_hash & 0xFFFF_FFFF_0000_0000) != REACT_MEMO_DEF_PREFIX
        || !matches!(
            interns.str(*section),
            Some("mires.host.rawtojs" | "mires.host.rawfromjs")
        )
    {
        return false;
    }
    matches!(
        callee,
        RCallee::Direct { item, link_name }
            if item.definition == *def
                && item.instantiation == 0
                && interns.str(*link_name) == Some("__mires_react_memo")
    )
}

/// Computes the post-O IR live set for [`FlatFieldsPlan`], matching `SoaVec`'s reachability policy
/// (`PostOFuncRefPolicy::Soa`) so intercepted standard hooks (e.g. `NativeVec`, `NativeString`,
/// `TypedHeap`) and no-op drops whose dead fallback bodies never execute are excluded from the
/// live universe while every actually lowered function remains audited.
///
/// Standalone unrooted unit-test graphs (no root/exported seeds) keep `base_live` unchanged.
pub(crate) fn compute_flat_fields_live_set<F: Borrow<Func>, V: ReprBodyAudit>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    base_live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
) -> BTreeSet<JsName> {
    let skip_fast_str_hooks = heap.typed_heap_enabled() && (!heap.fat_str() || opts.is_optimized());
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str())
        .with_skip_fast_str_hooks(skip_fast_str_hooks);
    collect_post_o_live_set(
        table,
        funcs,
        repr_bodies,
        base_live,
        opts,
        PostOFuncRefPolicy::Soa { heap, op_policy },
        |repr_body| {
            if repr_body.is_inert_stub() {
                ReprBodyEdges::Inert
            } else if let Some(idents) = repr_body.referenced_idents() {
                ReprBodyEdges::Idents(idents)
            } else {
                ReprBodyEdges::Fallback
            }
        },
    )
}

/// Whether `item` is a promoted `Rc`/`Arc`/`RefCell`/`Mutex`/`RwLock` wrapper operation (or drop
/// glue) whose synthesized `repr_body` only boxes/unboxes the inner `T` polymorphically (`$v`)
/// without inspecting or mutating `T`'s JS object properties.
///
/// Excludes slice/box/string conversion hooks (`RcFromVec`/`RcFromSliceCopy`/`RcFromBox`/
/// `RcFromStr`/`RcFromString`) and all non-`rc_cell` `repr_bodies` (fail closed).
fn is_layout_agnostic_rc_cell_repr_body(item: &LinkItem) -> bool {
    match item.jir.semantic() {
        Some(BodySemantic::Standard(op)) => matches!(
            op,
            StandardOperation::RcNew
                | StandardOperation::RcClone
                | StandardOperation::RcDeref
                | StandardOperation::RcDrop
                | StandardOperation::RcSameAlloc
                | StandardOperation::RcPtrEq
                | StandardOperation::RcStrongCount
                | StandardOperation::RcGetMut
                | StandardOperation::RcMakeMut
                | StandardOperation::RcTryUnwrap
                | StandardOperation::RefCellNew
                | StandardOperation::RefCellBorrow
                | StandardOperation::RefCellBorrowMut
                | StandardOperation::RefCellIntoInner
                | StandardOperation::RefCellGetMut
                | StandardOperation::RefCellReplace
                | StandardOperation::RefCellRefDeref
                | StandardOperation::RefCellRefMutDeref
                | StandardOperation::RefCellRefMutDerefMut
                | StandardOperation::MutexNew
                | StandardOperation::MutexLock
                | StandardOperation::MutexTryLock
                | StandardOperation::MutexIntoInner
                | StandardOperation::MutexGetMut
                | StandardOperation::MutexIsPoisoned
                | StandardOperation::MutexClearPoison
                | StandardOperation::MutexGuardDeref
                | StandardOperation::MutexGuardDerefMut
                | StandardOperation::RwLockNew
                | StandardOperation::RwLockRead
                | StandardOperation::RwLockTryRead
                | StandardOperation::RwLockWrite
                | StandardOperation::RwLockTryWrite
                | StandardOperation::RwLockIntoInner
                | StandardOperation::RwLockGetMut
                | StandardOperation::RwLockIsPoisoned
                | StandardOperation::RwLockClearPoison
                | StandardOperation::RwLockReadGuardDeref
                | StandardOperation::RwLockWriteGuardDeref
                | StandardOperation::RwLockWriteGuardDerefMut
        ),
        Some(BodySemantic::DropGlue { ty, .. }) => item.jir.interns().is_some_and(|interns| {
            interns
                .types
                .get(interns.types.peeled(ty))
                .is_some_and(|desc| {
                    matches!(
                        desc.candidate(),
                        RepresentationCandidate::Rc
                            | RepresentationCandidate::Arc
                            | RepresentationCandidate::RefCell
                            | RepresentationCandidate::RefCellRef
                            | RepresentationCandidate::RefCellRefMut
                            | RepresentationCandidate::Mutex
                            | RepresentationCandidate::MutexGuard
                            | RepresentationCandidate::RwLock
                            | RepresentationCandidate::RwLockReadGuard
                            | RepresentationCandidate::RwLockWriteGuard
                    )
                })
        }),
        _ => false,
    }
}

/// If `item` is a non-cloning native collection (`HashMap`/`HashSet`/`HostHashMap`/`BTreeMap`)
/// operation, auxiliary iterator/entry method, or drop glue whose synthesized `repr_body` stores
/// and returns values `V` polymorphically without inspecting `V`'s JS object properties (or
/// `PhantomData<T>` type arguments), returns `Some(key_tys)` listing any key types whose by-value
/// structural layout may be read by key lowering.
///
/// Returns `None` (fail-closed) for `Clone` methods, unknown operations, or missing metadata.
fn collection_repr_body_tainted_keys(item: &LinkItem) -> Option<Vec<TypeId>> {
    use crate::lower::semantic_ops::map;

    let interns = item.jir.interns()?;
    let types = &interns.types;
    let extract_first_adt_arg = |ty: TypeId| -> Option<TypeId> {
        let mut cur = ty;
        if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
            types.get(types.peeled(cur)).map(|d| &d.kind)
        {
            cur = *pointee;
        }
        let desc = types.get(cur).or_else(|| types.get(types.peeled(cur)))?;
        if let TypeKind::Adt { args, .. } = &desc.kind {
            return args.first().copied();
        }
        let desc = types.get(types.peeled(cur))?;
        match &desc.kind {
            TypeKind::Adt { args, .. } => args.first().copied(),
            _ => None,
        }
    };

    match item.jir.semantic()? {
        BodySemantic::Standard(op) => {
            if op == StandardOperation::BTreeMapClone
                || !(op.is_btree_map_direct_op() || op.is_btree_map_iter_method())
            {
                return None;
            }
            let sig = item.jir.fn_signature()?;
            let raw = if matches!(
                op,
                StandardOperation::BTreeMapNew
                    | StandardOperation::BTreeMapIterDefault
                    | StandardOperation::BTreeMapKeysDefault
                    | StandardOperation::BTreeMapValuesDefault
                    | StandardOperation::BTreeMapIntoIterDefault
            ) {
                sig.result
            } else {
                *sig.arguments.first()?
            };
            let k_ty = extract_first_adt_arg(raw)?;
            Some(vec![k_ty])
        }
        BodySemantic::DropGlue { ty, .. } => {
            if map::drop_glue_collection_kind_of(types, ty).is_some() {
                return Some(Vec::new());
            }
            let desc = types.get(ty).or_else(|| types.get(types.peeled(ty)))?;
            if let TypeKind::Adt {
                kind: AdtKind::Struct { name, .. },
                ..
            } = &desc.kind
            {
                if matches!(
                    interns.str(*name),
                    Some(
                        "IntoIter"
                            | "IntoKeys"
                            | "IntoValues"
                            | "OccupiedEntry"
                            | "VacantEntry"
                            | "SetIntoIter"
                    )
                ) {
                    return Some(Vec::new());
                }
            }
            None
        }
        BodySemantic::Ordinary => {
            let sig = item.jir.fn_signature()?;
            let (crate_name, path) = crate::lower::semantic_ops::item_origin_info(item, interns);
            if path.is_empty() {
                return None;
            }
            let method = path.rsplit("::").next()?;
            let raw_ty = match method {
                "new" | "default" if sig.arguments.is_empty() => sig.result,
                "with_capacity" | "with_hasher" if sig.arguments.len() == 1 => sig.result,
                "with_capacity_and_hasher" if sig.arguments.len() == 2 => sig.result,
                _ => *sig.arguments.first()?,
            };
            if let Some((_, map_ty)) = map::deref_collection_kind(types, raw_ty) {
                if !matches!(
                    method,
                    "new"
                        | "default"
                        | "with_capacity"
                        | "with_hasher"
                        | "with_capacity_and_hasher"
                        | "len"
                        | "is_empty"
                        | "clear"
                        | "contains_key"
                        | "contains"
                        | "get"
                        | "get_key_value"
                        | "get_mut"
                        | "insert"
                        | "remove"
                        | "remove_entry"
                        | "entry"
                        | "iter"
                        | "iter_mut"
                        | "keys"
                        | "values"
                        | "values_mut"
                        | "into_iter"
                        | "into_keys"
                        | "into_values"
                        | "reserve"
                        | "shrink_to_fit"
                        | "shrink_to"
                        | "drop"
                ) {
                    return None;
                }
                let k_ty = extract_first_adt_arg(map_ty)?;
                return Some(vec![k_ty]);
            }
            if !matches!(
                method,
                "key"
                    | "into_key"
                    | "get"
                    | "get_mut"
                    | "into_mut"
                    | "insert"
                    | "insert_entry"
                    | "remove"
                    | "remove_entry"
                    | "remove_kv"
                    | "next"
                    | "size_hint"
                    | "len"
                    | "default"
            ) {
                return None;
            }
            let starts_known_crate = path.starts_with("std::")
                || path.starts_with("<std::")
                || path.starts_with("alloc::")
                || path.starts_with("<alloc::")
                || path.starts_with("core::")
                || path.starts_with("<core::")
                || path.starts_with("hashbrown::")
                || path.starts_with("<hashbrown::")
                || path.starts_with("mires::")
                || path.starts_with("<mires::");
            let is_map_aux_path = starts_known_crate
                && (path.contains("hash_map")
                    || path.contains("hash_set")
                    || path.contains("btree::map")
                    || path.contains("collections::map")
                    || path.contains("mires::collections::"));
            if !is_map_aux_path {
                return None;
            }
            let mut aux_ty = raw_ty;
            if let Some(
                TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
            ) = types.get(types.peeled(aux_ty)).map(|d| &d.kind)
            {
                aux_ty = *pointee;
            }
            let aux_desc = types.get(aux_ty)?;
            let TypeKind::Adt {
                def,
                kind: AdtKind::Struct { name, .. },
                args,
                ..
            } = &aux_desc.kind
            else {
                return None;
            };
            // Confirm this method/trait impl is defined in the same crate as the collection aux
            // struct (matching `native_types::classify_hash_aux_item`), or fall back to crate_name
            // check for synthetic items without body item IDs.
            let same_def_crate = item.jir.body_item_id().map_or_else(
                || matches!(crate_name, "std" | "alloc" | "core" | "hashbrown" | "mires"),
                |id| id.definition.crate_id == def.crate_id,
            );
            if !same_def_crate {
                return None;
            }
            if !matches!(
                interns.str(*name),
                Some(
                    "OccupiedEntry"
                        | "VacantEntry"
                        | "Iter"
                        | "IterMut"
                        | "Keys"
                        | "Values"
                        | "ValuesMut"
                        | "IntoIter"
                        | "IntoKeys"
                        | "IntoValues"
                        | "SetIter"
                        | "SetIntoIter"
                )
            ) {
                return None;
            }
            let k_ty = *args.first()?;
            Some(vec![k_ty])
        }
        _ => None,
    }
}

fn disqualify_by_value_closure_all(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    root: TypeId,
    disq_standalone_arr: &mut BTreeSet<TypeId>,
    disq_struct: &mut BTreeSet<TypeId>,
    disq_embed_child: &mut BTreeSet<TypeId>,
) {
    let mut stack = vec![root];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        disq_standalone_arr.insert(cur);
        disq_struct.insert(cur);
        disq_embed_child.insert(cur);
        let peeled = peel_global(cur, global);
        disq_standalone_arr.insert(peeled);
        disq_struct.insert(peeled);
        disq_embed_child.insert(peeled);
        if let Some(desc) = global.get(&cur) {
            match &desc.kind {
                TypeKind::Reference { .. } | TypeKind::RawPointer { .. } => {}
                _ => {
                    for_each_child_type(desc, None, ChildTypeMode::Structural, |child| {
                        stack.push(child);
                    });
                }
            }
        }
    }
}

fn disqualify_global_closure_all(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    root: TypeId,
    disq_standalone_arr: &mut BTreeSet<TypeId>,
    disq_struct: &mut BTreeSet<TypeId>,
    disq_embed_child: &mut BTreeSet<TypeId>,
) {
    let mut stack = vec![root];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        disq_standalone_arr.insert(cur);
        disq_struct.insert(cur);
        disq_embed_child.insert(cur);
        let peeled = peel_global(cur, global);
        disq_standalone_arr.insert(peeled);
        disq_struct.insert(peeled);
        disq_embed_child.insert(peeled);
        if let Some(desc) = global.get(&cur) {
            for_each_child_type(desc, None, ChildTypeMode::Full, |child| {
                stack.push(child);
            });
        }
    }
}

/// Audits live `ItemKind::Vtable` items without transitively poisoning structs captured inside
/// closures or smart pointers:
/// - Always disqualifies each erased `vb.concrete` directly (and the immediate inner `T` of a
///   `Box<T>`/`Rc<T>`/`Arc<T>` concrete type) so a `dyn Trait` receiver keeps its baseline shape.
/// - Verifies that every live vtable `drop_in_place`, method, and supertrait vtable target is
///   either an audited `Ok(Func)` (lowered with this same `FlatFieldsPlan`) or a proven inert /
///   layout-agnostic `repr_body`; otherwise fails closed on the full global closure of
///   `vb.concrete` and the unaudited target's mentioned types.
#[expect(
    clippy::too_many_arguments,
    reason = "vtable audit receives immutable program tables, policies, and disqualification sets"
)]
fn audit_vtable_items_for_flat_fields<F: Borrow<Func>, V: ReprBodyAudit>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    op_policy: Option<InterceptedOpPolicy>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    disq_standalone_arr: &mut BTreeSet<TypeId>,
    disq_struct: &mut BTreeSet<TypeId>,
    disq_embed_child: &mut BTreeSet<TypeId>,
) -> bool {
    let target_is_audited = |target_str: &str| -> bool {
        if !live.contains(target_str) {
            return false;
        }
        let Some(target_item) = table.get(target_str) else {
            return false;
        };
        if let Some(rb) = repr_bodies.get(target_str) {
            return rb.is_inert_stub()
                || (!is_root_or_js_boundary_item(target_item, opts)
                    && (is_layout_agnostic_rc_cell_repr_body(target_item)
                        || collection_repr_body_tainted_keys(target_item).is_some()));
        }
        if let (Some(policy), Some(BodySemantic::Standard(op))) =
            (op_policy, target_item.jir.semantic())
        {
            if policy.skips_hook_in_reachability(op) {
                return false;
            }
        }
        matches!(funcs.get(target_str), Some(Ok(_))) && target_item.jir.interns().is_some()
    };

    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind != ItemKind::Vtable {
            continue;
        }
        let (Some(Body::Vtable(vb)), Some(interns)) = (item.jir.body(), item.jir.interns()) else {
            if !is_synthesized_opaque(name.as_str(), item) {
                return false;
            }
            continue;
        };

        let mut direct_roots = vec![vb.concrete];
        if let Some(desc) = global.get(&peel_global(vb.concrete, global)) {
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Box
                    | RepresentationCandidate::Rc
                    | RepresentationCandidate::Arc
            ) {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if let Some(&inner) = args.first() {
                        direct_roots.push(inner);
                    }
                }
            }
        }
        for ty in direct_roots {
            disq_standalone_arr.insert(ty);
            disq_struct.insert(ty);
            disq_embed_child.insert(ty);
            let peeled = peel_global(ty, global);
            disq_standalone_arr.insert(peeled);
            disq_struct.insert(peeled);
            disq_embed_child.insert(peeled);
        }

        let mut all_targets_audited = true;
        let mut unaudited_targets: Vec<mires_object::jir::StrId> = Vec::new();
        if let Some(drop_ref) = vb.drop_in_place {
            if !interns
                .str(drop_ref.link_name)
                .is_some_and(target_is_audited)
            {
                all_targets_audited = false;
                unaudited_targets.push(drop_ref.link_name);
            }
        }
        for method in &vb.methods {
            match method {
                VtableMethod::Method(r) => {
                    if !interns.str(r.link_name).is_some_and(target_is_audited) {
                        all_targets_audited = false;
                        unaudited_targets.push(r.link_name);
                    }
                }
                VtableMethod::Vacant => {}
                VtableMethod::TraitVPtr(super_name) => {
                    let super_ok = interns
                        .str(*super_name)
                        .and_then(|s| live.contains(s).then(|| table.get(s)).flatten())
                        .is_some_and(|it| {
                            it.kind == ItemKind::Vtable
                                && it.jir.body().is_some_and(|b| matches!(b, Body::Vtable(_)))
                        });
                    if !super_ok {
                        all_targets_audited = false;
                    }
                }
            }
        }
        for link_name in unaudited_targets {
            if let Some(target_item) = interns.str(link_name).and_then(|s| table.get(s)) {
                if let Some(tbody) = target_item.jir.body() {
                    for ty in body_mentioned_types(tbody) {
                        disqualify_global_closure_all(
                            global,
                            ty,
                            disq_standalone_arr,
                            disq_struct,
                            disq_embed_child,
                        );
                    }
                }
            }
        }
        if !all_targets_audited {
            disqualify_global_closure_all(
                global,
                vb.concrete,
                disq_standalone_arr,
                disq_struct,
                disq_embed_child,
            );
        }
    }
    true
}

/// Returns `true` iff `from_ty` is structurally `[MaybeUninit<elem>; N]` matching `arr`:
/// a fixed-length array of length `arr.len` whose element is a `transparent` `AdtKind::Union`
/// with a single non-ZST payload field peeling to `arr.elem_ty`.
pub(crate) fn is_maybe_uninit_array_of(
    types: &TypeTable,
    from_ty: TypeId,
    arr: &FlatArrayLayout,
) -> bool {
    is_maybe_uninit_array_with(
        from_ty,
        arr,
        &|t| types.get(t),
        &|t| types.peeled(t),
        &|t| types.crosses_transparent_union(t),
    )
}

fn is_maybe_uninit_array_of_global(
    types: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    from_ty: TypeId,
    arr: &FlatArrayLayout,
) -> bool {
    is_maybe_uninit_array_with(
        from_ty,
        arr,
        &|t| lookup_desc(t, types, global),
        &|t| {
            if types.get(t).is_some() {
                types.peeled(t)
            } else {
                peel_global(t, global)
            }
        },
        &|t| {
            lookup_desc(t, types, global).is_some_and(|d| d.js.crosses_transparent_union)
                || types.crosses_transparent_union(t)
        },
    )
}

fn is_maybe_uninit_array_with<'a>(
    from_ty: TypeId,
    arr: &FlatArrayLayout,
    lookup: &impl Fn(TypeId) -> Option<&'a TypeDescriptor>,
    peel: &impl Fn(TypeId) -> TypeId,
    crosses_union: &impl Fn(TypeId) -> bool,
) -> bool {
    if crosses_union(from_ty) {
        return false;
    }
    let from_peeled = peel(from_ty);
    let Some(from_desc) = lookup(from_peeled) else {
        return false;
    };
    let TypeKind::Array { element, length } = from_desc.kind else {
        return false;
    };
    if length as usize != arr.len {
        return false;
    }
    let Some(elem_size) = lookup(arr.elem_ty).and_then(|d| d.layout.size()) else {
        return false;
    };
    let Some(expected_bytes) = length.checked_mul(elem_size) else {
        return false;
    };
    if from_desc.layout.size() != Some(expected_bytes) {
        return false;
    }
    let Some(elem_desc) = lookup(element) else {
        return false;
    };
    let TypeKind::Adt {
        kind: AdtKind::Union { fields, .. },
        ..
    } = &elem_desc.kind
    else {
        return false;
    };
    let Some(tf) = elem_desc.js.transparent else {
        return false;
    };
    let single_non_zst = fields
        .iter_enumerated()
        .all(|(idx, f)| idx == tf.field || lookup(f.ty).is_some_and(|d| d.layout.is_zst()));
    single_non_zst
        && elem_desc.js.crosses_transparent_union
        && elem_desc.layout.size() == Some(elem_size)
        && !elem_desc.layout.needs_drop()
        && !elem_desc.layout.has_own_drop()
        && !crosses_union(tf.ty)
        && peel(tf.ty) == arr.elem_ty
}

/// Disqualifies `root` and every type stored **by value** inside `root`, stopping at pointer and
/// reference boundaries (`TypeKind::Reference` / `TypeKind::RawPointer`) and ignoring generic
/// `Adt::args` not stored by value. Used for `Union` / `MaybeUninit` / `UnsafeCell` descriptors so
/// `MaybeUninit<Rc<Item>>` or `SmallVec<[&Node; N]>` does not poison the pointee `Item`/`Node`,
/// while by-value `MaybeUninit<T>`, `Union { a: T }`, and `UnsafeCell<T>` still disqualify `T`.
fn disqualify_by_value_closure(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    root: TypeId,
    out_a: &mut BTreeSet<TypeId>,
    out_b: &mut BTreeSet<TypeId>,
) {
    let mut stack = vec![root];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        out_a.insert(cur);
        out_b.insert(cur);
        let peeled = peel_global(cur, global);
        out_a.insert(peeled);
        out_b.insert(peeled);
        if let Some(desc) = global.get(&cur) {
            match &desc.kind {
                TypeKind::Reference { .. } | TypeKind::RawPointer { .. } => {}
                _ => {
                    for_each_child_type(desc, None, ChildTypeMode::Structural, |child| {
                        stack.push(child);
                    });
                }
            }
        }
    }
}

fn is_maybe_uninit_like_transparent(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
    mut ty: TypeId,
) -> bool {
    let mut saw_union = false;
    for _ in 0..8 {
        if unsafe_cells.contains(&ty) {
            return false;
        }
        let Some(desc) = global.get(&ty) else {
            return false;
        };
        let Some(tf) = desc.js.transparent else {
            return saw_union && !desc.js.crosses_transparent_union;
        };
        match &desc.kind {
            TypeKind::Adt {
                kind:
                    AdtKind::Union {
                        fields,
                        opaque: false,
                        ..
                    },
                ..
            } => {
                if desc.layout.needs_drop()
                    || desc.layout.has_own_drop()
                    || !fields.iter_enumerated().all(|(idx, f)| {
                        idx == tf.field || global.get(&f.ty).is_some_and(|d| d.layout.is_zst())
                    })
                {
                    return false;
                }
                saw_union = true;
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if !fields.iter_enumerated().all(|(idx, f)| {
                    idx == tf.field || global.get(&f.ty).is_some_and(|d| d.layout.is_zst())
                }) {
                    return false;
                }
            }
            _ => return false,
        }
        ty = tf.ty;
    }
    false
}

fn audit_descriptors(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
    array_candidates: &BTreeMap<TypeId, FlatArrayLayout>,
    struct_candidates: &BTreeSet<TypeId>,
    disq_standalone_arr: &mut BTreeSet<TypeId>,
    disq_struct: &mut BTreeSet<TypeId>,
    disq_embed_field: &mut BTreeSet<(TypeId, u32)>,
) {
    for (&ty, desc) in global {
        // Any candidate nested by value inside a multi-field Union or UnsafeCell cannot have its
        // layout changed; stop at pointers/references so e.g. `MaybeUninit<Rc<Item>>` or
        // `SmallVec<[&Node; N]>` does not over-poison `Item`/`Node`.
        // Single-non-ZST `repr(transparent)` unions (`MaybeUninit<T>`) never reinterpret bytes
        // across distinct fields: keep `MaybeUninit<T>` itself disqualified while letting SSA
        // auditing (`audit_func`) audit actual uses of its payload `T`.
        if unsafe_cells.contains(&ty)
            || matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                }
            )
            || desc.js.crosses_transparent_union
        {
            if is_maybe_uninit_like_transparent(global, unsafe_cells, ty) {
                disq_standalone_arr.insert(ty);
                disq_struct.insert(ty);
                continue;
            }
            disqualify_by_value_closure(global, ty, disq_standalone_arr, disq_struct);
            continue;
        }

        // References with non-Thin pointer form (`Slot` / `FatSlice`) disqualify their pointee.
        if let TypeKind::Reference { pointee, .. } = desc.kind {
            if desc.js.pointer_form() != Some(PointerForm::Thin) {
                let p = peel_global(pointee, global);
                if array_candidates.contains_key(&p) {
                    disq_standalone_arr.insert(p);
                }
                if struct_candidates.contains(&p) {
                    disq_struct.insert(p);
                }
            }
        }

        // If a struct field contains an UnsafeCell or Union transitively by value, disqualify
        // embedding that field.
        if struct_candidates.contains(&ty) {
            if let TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } = &desc.kind
            {
                for (i, f) in fields.iter().enumerate() {
                    if ty_contains_union_or_unsafe_cell(global, unsafe_cells, f.ty) {
                        disq_embed_field.insert((ty, i as u32));
                    }
                }
            }
        }
    }
}

fn ty_contains_union_or_unsafe_cell(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
    root: TypeId,
) -> bool {
    let mut stack = vec![root];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        if unsafe_cells.contains(&cur) {
            return true;
        }
        let Some(desc) = global.get(&cur) else {
            return true;
        };
        if desc.js.crosses_transparent_union
            || matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                }
            )
        {
            return true;
        }
        // Only follow direct by-value storage children (not through pointers/references).
        match &desc.kind {
            TypeKind::Reference { .. } | TypeKind::RawPointer { .. } => {}
            _ => {
                for_each_child_type(desc, None, ChildTypeMode::Structural, |child| {
                    stack.push(child);
                });
            }
        }
    }
    false
}

#[derive(Clone, Debug, Default)]
pub(crate) struct LocalSsaAuditDelta {
    disq_standalone_arr: BTreeSet<TypeId>,
    disq_struct: BTreeSet<TypeId>,
    disq_embed_field: BTreeSet<(TypeId, u32)>,
    disq_embed_child: BTreeSet<TypeId>,
    disq_unboxed_str_field: BTreeSet<(TypeId, u32)>,
    addr_observed_sub: BTreeSet<TypeId>,
    pending_materialized_borrows: Vec<(Vec<(TypeId, u32)>, TypeId)>,
}

impl LocalSsaAuditDelta {
    fn is_empty(&self) -> bool {
        self.disq_standalone_arr.is_empty()
            && self.disq_struct.is_empty()
            && self.disq_embed_field.is_empty()
            && self.disq_embed_child.is_empty()
            && self.disq_unboxed_str_field.is_empty()
            && self.addr_observed_sub.is_empty()
            && self.pending_materialized_borrows.is_empty()
    }

    fn merge_ref(&mut self, other: &Self) {
        self.disq_standalone_arr
            .extend(other.disq_standalone_arr.iter().copied());
        self.disq_struct.extend(other.disq_struct.iter().copied());
        self.disq_embed_field
            .extend(other.disq_embed_field.iter().copied());
        self.disq_embed_child
            .extend(other.disq_embed_child.iter().copied());
        self.disq_unboxed_str_field
            .extend(other.disq_unboxed_str_field.iter().copied());
        self.addr_observed_sub
            .extend(other.addr_observed_sub.iter().copied());
        self.pending_materialized_borrows
            .extend(other.pending_materialized_borrows.iter().cloned());
    }
}

struct SsaAuditState<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    global: &'a BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: &'a BTreeSet<TypeId>,
    heap: Option<&'a HeapPlan>,
    array_candidates: &'a BTreeMap<TypeId, FlatArrayLayout>,
    struct_candidates: &'a BTreeSet<TypeId>,
    unboxed_str_candidates: &'a BTreeSet<(TypeId, u32)>,
    disq_standalone_arr: &'a mut BTreeSet<TypeId>,
    disq_struct: &'a mut BTreeSet<TypeId>,
    disq_embed_field: &'a mut BTreeSet<(TypeId, u32)>,
    disq_embed_child: &'a mut BTreeSet<TypeId>,
    disq_unboxed_str_field: &'a mut BTreeSet<(TypeId, u32)>,
    addr_observed_sub: &'a mut BTreeSet<TypeId>,
    pending_materialized_borrows: &'a mut Vec<(Vec<(TypeId, u32)>, TypeId)>,
}

impl SsaAuditState<'_> {
    fn disqualify_ty_tree(&mut self, root: TypeId) {
        disqualify_global_closure(
            self.global,
            root,
            self.disq_standalone_arr,
            self.disq_struct,
        );
    }

    fn disqualify_host_boundary_ty_tree(&mut self, root: TypeId) {
        disqualify_host_boundary_closure(
            self.global,
            root,
            self.disq_standalone_arr,
            self.disq_struct,
        );
    }

    fn disqualify_by_value_tree(&mut self, root: TypeId) {
        disqualify_by_value_closure(
            self.global,
            root,
            self.disq_standalone_arr,
            self.disq_struct,
        );
    }

    /// Disqualifies any `StandaloneArray` reachable by value from `root` (or its immediate pointee
    /// when `root` is a reference/pointer) without poisoning `FlattenedStruct` candidates.
    fn disqualify_standalone_arr_by_value(&mut self, table: &TypeTable, root: TypeId) {
        let mut stack = vec![root];
        if let Some(pt) = value::pointee_of(table, root) {
            stack.push(pt);
        }
        let mut seen = BTreeSet::new();
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            let peeled = peel_global(cur, self.global);
            if self.array_candidates.contains_key(&cur) {
                self.disq_standalone_arr.insert(cur);
            }
            if self.array_candidates.contains_key(&peeled) {
                self.disq_standalone_arr.insert(peeled);
            }
            if let Some(desc) = self.global.get(&cur) {
                match &desc.kind {
                    TypeKind::Reference { .. } | TypeKind::RawPointer { .. } => {}
                    _ => {
                        for_each_child_type(desc, None, ChildTypeMode::Structural, |child| {
                            stack.push(child);
                        });
                    }
                }
            }
        }
    }

    fn mark_addr_observed_ptr_ty(&mut self, table: &TypeTable, ty: TypeId) {
        if let Some(pt) = peel_ptr_pointee(table, ty) {
            let p = table.peeled(pt);
            self.addr_observed_sub.insert(p);
            if let Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) =
                table.get(p).map(|d| &d.kind)
            {
                self.addr_observed_sub.insert(table.peeled(*el));
            }
        }
    }

    fn mark_addr_observed_value(
        &mut self,
        func: &Func,
        table: &TypeTable,
        v: ValueId,
        sub_ref_origins: &BTreeMap<ValueId, Vec<TypeId>>,
    ) {
        if let Some(ty) = func.ty(v) {
            self.mark_addr_observed_ptr_ty(table, ty);
        }
        if let Some(origins) = sub_ref_origins.get(&v) {
            self.addr_observed_sub.extend(origins.iter().copied());
        }
    }

    /// Marks `root` and every type reachable structurally inside it as ineligible to be embedded
    /// as a flattened child inside any parent struct (e.g. when `*const () -> *const T` may
    /// recover an offset-0 prefix field via `__rt.note_prefix`).
    fn disqualify_embed_child_tree(&mut self, root: TypeId) {
        disqualify_global_closure(
            self.global,
            root,
            self.disq_standalone_arr,
            self.disq_embed_child,
        );
    }

    /// Like [`Self::disqualify_embed_child_tree`], but walks only by-value storage children and
    /// stops at pointer/reference boundaries (`Reference`/`RawPointer`) so pointer-layer casts
    /// like `*mut MaybeUninit<Rc<Item>> -> *mut Rc<Item>` do not poison `Item`/`BBox` behind the
    /// `Rc` pointer indirection while `*const () -> *const BBox` still disqualifies `BBox`.
    fn disqualify_embed_child_by_value_tree(&mut self, root: TypeId) {
        disqualify_by_value_closure(
            self.global,
            root,
            self.disq_standalone_arr,
            self.disq_embed_child,
        );
    }

    fn disqualify_pointee(&mut self, table: &TypeTable, ptr_ty: TypeId) {
        if let Some(pt) = peel_ptr_pointee(table, ptr_ty) {
            let p = table.peeled(pt);
            self.disq_standalone_arr.insert(p);
            self.disq_struct.insert(p);
            if let Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) =
                table.get(p).map(|d| &d.kind)
            {
                let pe = table.peeled(*el);
                self.disq_standalone_arr.insert(pe);
                self.disq_struct.insert(pe);
            }
        }
    }

    /// Walks an unsized pointer coercion (e.g. `*const RcInner<[T; N]> -> *const RcInner<[T]>`,
    /// `Box<Wrapper<Concrete>> -> Box<Wrapper<dyn Trait>>`) and disqualifies every mismatched
    /// field/tail type along the coercion spine so unsized tails like `[T; N]` are never
    /// scalarized while accessed as `[T]`.
    fn disqualify_unsized_coercion_tail(
        &mut self,
        table: &TypeTable,
        from_ptr: TypeId,
        to_ptr: TypeId,
    ) {
        self.disqualify_pointee(table, from_ptr);
        let (Some(from_pt), Some(to_pt)) = (
            peel_ptr_pointee(table, from_ptr),
            peel_ptr_pointee(table, to_ptr),
        ) else {
            return;
        };
        let mut stack = vec![(from_pt, to_pt, 0usize)];
        let mut seen = BTreeSet::new();
        while let Some((cf, ct, depth)) = stack.pop() {
            let pf = table.peeled(cf);
            let pt = table.peeled(ct);
            if pf == pt || !seen.insert((pf, pt)) {
                continue;
            }
            self.disq_standalone_arr.insert(cf);
            self.disq_standalone_arr.insert(pf);
            self.disq_struct.insert(cf);
            self.disq_struct.insert(pf);
            self.disq_embed_child.insert(cf);
            self.disq_embed_child.insert(pf);
            if depth >= 16 {
                self.disqualify_by_value_tree(cf);
                continue;
            }
            match (
                table.get(pf).map(|d| &d.kind),
                table.get(pt).map(|d| &d.kind),
            ) {
                (Some(TypeKind::Array { element: a_el, .. }), Some(TypeKind::Slice(s_el))) => {
                    if table.peeled(*a_el) != table.peeled(*s_el) {
                        self.disqualify_by_value_tree(cf);
                    }
                }
                (
                    Some(TypeKind::Adt {
                        kind: AdtKind::Struct { fields: ff, .. },
                        ..
                    }),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Struct { fields: tf, .. },
                        ..
                    }),
                ) if ff.len() == tf.len() => {
                    for (i, (f, t)) in ff.iter().zip(tf.iter()).enumerate() {
                        if table.peeled(f.ty) != table.peeled(t.ty) {
                            self.disq_embed_field.insert((cf, i as u32));
                            self.disq_embed_field.insert((pf, i as u32));
                            stack.push((f.ty, t.ty, depth + 1));
                        }
                    }
                }
                (Some(TypeKind::Tuple(fe)), Some(TypeKind::Tuple(te))) if fe.len() == te.len() => {
                    for (i, (&f, &t)) in fe.iter().zip(te.iter()).enumerate() {
                        if table.peeled(f) != table.peeled(t) {
                            self.disq_embed_field.insert((cf, i as u32));
                            self.disq_embed_field.insert((pf, i as u32));
                            stack.push((f, t, depth + 1));
                        }
                    }
                }
                (_, Some(TypeKind::Dynamic { .. })) => {}
                _ => {
                    self.disqualify_by_value_tree(cf);
                }
            }
        }
    }

    /// Disqualifies any `StandaloneArray` candidate that matches the result of a `Proj::Subslice`
    /// on `peeled` (`[T; N]`), returning the unique matching sub-array `TypeId` when known.
    fn disqualify_subslice_arrays(
        &mut self,
        table: &TypeTable,
        peeled: TypeId,
        from: u64,
        to: u64,
        from_end: bool,
    ) -> Option<TypeId> {
        if self.array_candidates.contains_key(&peeled) {
            self.disq_standalone_arr.insert(peeled);
        }
        let Some(TypeKind::Array { element, length }) = table.get(peeled).map(|d| &d.kind) else {
            return None;
        };
        let sub_len = if from_end {
            length.checked_sub(from.saturating_add(to))
        } else {
            to.checked_sub(from)
        };
        let target_elem = peel_global(*element, self.global);
        let mut matched: Option<TypeId> = None;
        let mut multiple = false;
        for (&cand_ty, layout) in self.array_candidates {
            if peel_global(layout.elem_ty, self.global) != target_elem {
                continue;
            }
            if sub_len.is_none_or(|n| layout.len as u64 == n) {
                self.disq_standalone_arr.insert(cand_ty);
                if matched.is_none() {
                    matched = Some(cand_ty);
                } else {
                    multiple = true;
                }
            }
        }
        if !multiple {
            return matched;
        }
        None
    }

    /// Disqualifies any candidate `StandaloneArray` reachable as the direct or element pointee of
    /// a raw pointer or typed slice pointer (without disqualifying `FlattenedStruct`s, whose
    /// whole-element slot operations are property-name agnostic).
    fn disqualify_raw_standalone_arr(&mut self, table: &TypeTable, ty: TypeId) {
        let peeled_ty = table.peeled(ty);
        if self.array_candidates.contains_key(&peeled_ty) {
            self.disq_standalone_arr.insert(peeled_ty);
        }
        if let Some(pt) = peel_ptr_pointee(table, ty) {
            let p = table.peeled(pt);
            if self.array_candidates.contains_key(&p) {
                self.disq_standalone_arr.insert(p);
            }
            if let Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) =
                table.get(p).map(|d| &d.kind)
            {
                let pe = table.peeled(*el);
                if self.array_candidates.contains_key(&pe) {
                    self.disq_standalone_arr.insert(pe);
                }
            }
        }
    }
}

fn is_typed_whole_elem_mem_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "read_via_copy"
            | "volatile_load"
            | "unaligned_volatile_load"
            | "write_via_move"
            | "volatile_store"
            | "unaligned_volatile_store"
            | "nontemporal_store"
            | "copy"
            | "copy_nonoverlapping"
            | "volatile_copy_memory"
            | "volatile_copy_nonoverlapping_memory"
            | "typed_swap_nonoverlapping"
            | "offset"
            | "arith_offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "slice_get_unchecked"
    )
}

fn is_safe_repr_agnostic_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "assume"
            | "likely"
            | "unlikely"
            | "size_of"
            | "size_of_val"
            | "align_of"
            | "align_of_val"
            | "min_align_of"
            | "min_align_of_val"
            | "pref_align_of"
            | "needs_drop"
            | "type_id"
            | "type_name"
            | "forget"
            | "assert_inhabited"
            | "assert_zero_valid"
            | "assert_mem_uninitialized_valid"
            | "discriminant_value"
            | "ptr_metadata"
            | "abort"
            | "unreachable"
            | "caller_location"
            | "black_box"
            | "const_eval_select"
            | "sqrtf32"
            | "sqrtf64"
            | "fabsf32"
            | "fabsf64"
            | "minnumf32"
            | "minnumf64"
            | "maxnumf32"
            | "maxnumf64"
            | "floorf32"
            | "floorf64"
            | "ceilf32"
            | "ceilf64"
            | "truncf32"
            | "truncf64"
            | "roundf32"
            | "roundf64"
            | "copysignf32"
            | "copysignf64"
            | "fmaf32"
            | "fmaf64"
            | "sinf32"
            | "sinf64"
            | "cosf32"
            | "cosf64"
            | "powf32"
            | "powf64"
            | "powif32"
            | "powif64"
            | "expf32"
            | "expf64"
            | "exp2f32"
            | "exp2f64"
            | "logf32"
            | "logf64"
            | "log2f32"
            | "log2f64"
            | "log10f32"
            | "log10f64"
            | "ctlz"
            | "ctlz_nonzero"
            | "cttz"
            | "cttz_nonzero"
            | "ctpop"
            | "bitreverse"
            | "bswap"
            | "rotate_left"
            | "rotate_right"
            | "saturating_add"
            | "saturating_sub"
            | "unchecked_add"
            | "unchecked_sub"
            | "unchecked_mul"
            | "unchecked_div"
            | "unchecked_rem"
            | "unchecked_shl"
            | "unchecked_shr"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "exact_div"
            | "add_with_overflow"
            | "sub_with_overflow"
            | "mul_with_overflow"
            | "carrying_mul_add"
            | "three_way_compare"
            | "select_unpredictable"
    )
}

/// Returns `true` iff `res` — a `BorrowView` ending on a `FlatFieldsSub` (`&Sub` / `&mut Sub`) —
/// is strictly confined to local `Deref`, `StoreThrough`, `Copy`/`Move`/`Subtype` renames, and
/// `[Proj::Deref, ...]` nested `BorrowView`s (never escaping to a call, return, terminator,
/// block-param edge copy, cell store, aggregate, raw view, slice view, pointer cast, or binary
/// pointer comparison), except that a nested shared `[Proj::Deref, ...]` `BorrowView` that is
/// itself [`is_materializable_shared_flat_fields_sub_borrow`] is permitted because its lowering
/// materializes a standalone snapshot without exposing `res`.
///
/// Shared between [`FlatFieldsPlan`] analysis and `place::borrow::borrow_view_for` so the
/// disqualification predicate and zero-allocation lowering stay strictly aligned.
pub(crate) fn is_local_flat_fields_sub_borrow(
    func: &Func,
    table: &TypeTable,
    res: ValueId,
) -> bool {
    is_local_flat_fields_sub_borrow_inner(func, table, res, None)
}

fn is_local_flat_fields_sub_borrow_inner(
    func: &Func,
    table: &TypeTable,
    res: ValueId,
    mut out_mat_nested: Option<&mut Vec<(ValueId, TypeId)>>,
) -> bool {
    let mut queue = vec![res];
    let mut seen = BTreeSet::new();
    while let Some(cur) = queue.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let Some(vdef) = func.values.get(cur) else {
            return false;
        };
        if vdef.carrier != Carrier::Baseline
            || table.pointer_form(vdef.ty) != Some(PointerForm::Thin)
        {
            return false;
        }
        let Some(cur_pointee) = value::pointee_of(table, vdef.ty) else {
            return false;
        };
        for block in &func.blocks {
            let mut used_in_term = false;
            block.term.for_each_use(|u| {
                if u == cur {
                    used_in_term = true;
                }
            });
            if used_in_term {
                return false;
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: s,
                        ..
                    } if *s == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Deref(p) if *p == cur => {}
                    OpKind::StoreThrough { ptr, v } if *ptr == cur && *v != cur => {}
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable,
                    } if *r == cur
                        && matches!(path.first(), Some(Proj::Deref))
                        && !path
                            .iter()
                            .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                    {
                        let Some(stays_on_sub) =
                            nested_borrow_stays_on_flat_sub(table, cur_pointee, &path[1..])
                        else {
                            return false;
                        };
                        if stays_on_sub {
                            let Some(res_id) = op.result else {
                                return false;
                            };
                            if !*mutable
                                && is_materializable_shared_flat_fields_sub_borrow(
                                    func, table, res_id,
                                )
                            {
                                let Some(sub_pt) =
                                    func.ty(res_id).and_then(|t| value::pointee_of(table, t))
                                else {
                                    return false;
                                };
                                if let Some(out) = out_mat_nested.as_deref_mut() {
                                    out.push((res_id, table.peeled(sub_pt)));
                                }
                            } else {
                                queue.push(res_id);
                            }
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == cur && path.is_empty() => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// Returns `true` iff `res` — a **shared** (`mutable: false`) `BorrowView` ending on a
/// `FlatFieldsSub` (`&Sub`) — can be soundly materialized as a standalone snapshot JS object
/// (`read_flat_fields_sub`) at its `BorrowView` site.
///
/// Invariants enforced across all transitive `Copy`/`Move`/`Subtype` aliases of `res`:
/// 1. Defining op is `OpKind::BorrowView { mutable: false, .. }` with `Carrier::Baseline` and
///    `PointerForm::Thin`.
/// 2. Local read-only `Deref`s and read-only projected `BorrowView`s (whose derived borrows stay
///    strictly read-only local and never observe addresses or escape) are permitted because
///    `walk.rs::resolve_flat_fields_sub_ref` only resolves `is_local_flat_fields_sub_borrow`
///    values as prefixed parent aliases — so materialized snapshots are dereferenced directly as
///    canonical standalone `Sub` objects. This keeps `FlatFields` sound across Phase-C `gvn`
///    `ThinBorrow` CSE and partial Phase-C `abi_flat` call-site flattening.
/// 3. Zero address-observing ops (raw views, non-`Subtype` casts, slice views, pointer binary ops,
///    or intrinsics) and zero mutations (`StoreThrough { ptr }`, mutable `BorrowView`).
///
/// Shared between [`FlatFieldsPlan`] analysis and `place::borrow::borrow_view_for`.
pub(crate) fn is_materializable_shared_flat_fields_sub_borrow(
    func: &Func,
    table: &TypeTable,
    res: ValueId,
) -> bool {
    let mut def_is_shared_borrow = false;
    'find_def: for block in &func.blocks {
        for op in block.all_ops() {
            if op.result == Some(res) {
                def_is_shared_borrow = matches!(op.kind, OpKind::BorrowView { mutable: false, .. });
                break 'find_def;
            }
        }
    }
    if !def_is_shared_borrow {
        return false;
    }

    let mut queue = vec![res];
    let mut seen = BTreeSet::new();
    let mut escaping_uses: usize = 0;

    while let Some(cur) = queue.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let Some(vdef) = func.values.get(cur) else {
            return false;
        };
        if vdef.carrier != Carrier::Baseline
            || table.pointer_form(vdef.ty) != Some(PointerForm::Thin)
        {
            return false;
        }
        for block in &func.blocks {
            match &block.term {
                RTerm::Switch { scrut, .. } if *scrut == cur => return false,
                RTerm::Throw(Some(v)) if *v == cur => return false,
                RTerm::Return(Some(v)) if *v == cur => {
                    escaping_uses += 1;
                }
                _ => {}
            }
            block.term.for_each_target(|target| {
                for &arg in &target.args {
                    if arg == cur {
                        escaping_uses += 1;
                    }
                }
            });
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: s,
                        ..
                    } if *s == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == cur && path.is_empty() => {}
                    OpKind::Deref(p) if *p == cur => {}
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    } if *r == cur
                        && matches!(path.first(), Some(Proj::Deref))
                        && !path
                            .iter()
                            .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                    {
                        let Some(r_id) = op.result else {
                            return false;
                        };
                        // If no second `Proj::Deref` leaves the materialized snapshot, prove the
                        // projected field borrow stays strictly read-only local so it can never
                        // leak or observe a synthetic snapshot field address.
                        if !path[1..].iter().any(|p| matches!(p, Proj::Deref))
                            && !is_read_only_local_borrow_of_materialized(func, r_id)
                        {
                            return false;
                        }
                    }
                    OpKind::Call { callee, args, .. } => {
                        let callee_uses_cur = matches!(
                            callee,
                            RCallee::Indirect { function, .. } if *function == cur
                        );
                        if callee_uses_cur {
                            return false;
                        }
                        let arg_hits = args.iter().filter(|&&a| a == cur).count();
                        if arg_hits == 0 {
                            return false;
                        }
                        escaping_uses += arg_hits;
                    }
                    OpKind::Aggregate { fields, .. } if fields.contains(&cur) => {
                        escaping_uses += fields.iter().filter(|&&f| f == cur).count();
                    }
                    OpKind::Repeat { v, .. } if *v == cur => {
                        escaping_uses += 1;
                    }
                    OpKind::CellStore { v, .. } if *v == cur => {
                        escaping_uses += 1;
                    }
                    OpKind::StoreThrough { ptr, v } if *v == cur && *ptr != cur => {
                        escaping_uses += 1;
                    }
                    OpKind::SetField { base, v, .. } if *v == cur && *base != cur => {
                        escaping_uses += 1;
                    }
                    _ => return false,
                }
            }
        }
    }

    escaping_uses > 0
}

/// Proves a shared `BorrowView` projected out of a materialized snapshot (`&(*snap).field`) is
/// only consumed by local read-only dereferences (never escaping, mutating, or observing an
/// address).
fn is_read_only_local_borrow_of_materialized(func: &Func, root_res: ValueId) -> bool {
    let mut queue = vec![root_res];
    let mut seen = BTreeSet::new();
    while let Some(cur) = queue.pop() {
        if !seen.insert(cur) {
            continue;
        }
        for block in &func.blocks {
            let mut used_in_term = false;
            block.term.for_each_use(|u| {
                if u == cur {
                    used_in_term = true;
                }
            });
            if used_in_term {
                return false;
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: s,
                        ..
                    } if *s == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Deref(p) if *p == cur => {}
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    } if *r == cur
                        && matches!(path.first(), Some(Proj::Deref))
                        && !path
                            .iter()
                            .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                    {
                        let Some(r_id) = op.result else {
                            return false;
                        };
                        if !path[1..].iter().any(|p| matches!(p, Proj::Deref)) {
                            queue.push(r_id);
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == cur && path.is_empty() => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// Layer-1 intra-procedural + inter-procedural (`HeapPlan::addr_free_ref_params`) proof that a
/// materializable shared `FlatFieldsSub` borrow `res` never observes its address or escapes.
///
/// Succeeds when every use of `res` (transitively across `Copy`/`Move`/`Subtype` and local
/// `Goto`/`Switch` block-param merges) reaches only:
/// - direct `Call`/`Invoke` parameters proven `NoAddrNoRet` by `HeapPlan::addr_free_ref_params`, or
/// - pure read-only `Deref`s and read-only projected `BorrowView`s whose own uses are read-only
///   `Deref`s / `NoAddrNoRet` calls.
fn is_locally_proven_addr_free_materialized_borrow(
    func: &Func,
    interns: &Interns,
    heap: Option<&HeapPlan>,
    res: ValueId,
) -> bool {
    let mut queue: Vec<ValueId> = vec![res];
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();

    while let Some(cur) = queue.pop() {
        if !seen.insert(cur) {
            continue;
        }
        for block in &func.blocks {
            match &block.term {
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) if *v == cur => return false,
                RTerm::Switch { scrut, .. } if *scrut == cur => return false,
                _ => {}
            }
            let mut target_ok = true;
            block.term.for_each_target(|target| {
                for (i, &arg) in target.args.iter().enumerate() {
                    if arg == cur {
                        let Some(dst_param) = func
                            .blocks
                            .get(target.block)
                            .and_then(|b| b.params.get(i))
                            .copied()
                        else {
                            target_ok = false;
                            return;
                        };
                        queue.push(dst_param);
                    }
                }
            });
            if !target_ok {
                return false;
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: s,
                        ..
                    } if *s == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == cur && path.is_empty() => {}
                    OpKind::Deref(p) if *p == cur => {}
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    } if *r == cur
                        && matches!(path.first(), Some(Proj::Deref))
                        && !path
                            .iter()
                            .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                    {
                        let Some(r_id) = op.result else {
                            return false;
                        };
                        // If a second `Proj::Deref` leaves the materialized snapshot (reading
                        // through an inner pointer/ref leaf), its address is unrelated to the
                        // materialized snapshot object.
                        if !path[1..].iter().any(|p| matches!(p, Proj::Deref)) {
                            queue.push(r_id);
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } => {
                        let Some(h) = heap else {
                            return false;
                        };
                        let Some(callee_name) = interns.str(*link_name) else {
                            return false;
                        };
                        let params = h.addr_free_ref_params();
                        for (arg_idx, &arg) in args.iter().enumerate() {
                            if arg == cur
                                && params.lookup(callee_name, arg_idx)
                                    != StdOpArgAddrMode::NoAddrNoRet
                            {
                                return false;
                            }
                        }
                    }
                    _ => return false,
                }
            }
        }
    }
    true
}

fn nested_borrow_stays_on_flat_sub(
    table: &TypeTable,
    start_pointee: TypeId,
    rest_path: &[Proj],
) -> Option<bool> {
    let mut cur_ty = start_pointee;
    for proj in rest_path {
        match proj {
            // A second deref leaves the flattened sub-aggregate (e.g. derefing a thin `Box<U>`
            // or `&U` leaf stored inside the flattened array/struct).
            Proj::Deref => return Some(false),
            Proj::Downcast { .. } => {}
            Proj::Field { ty, .. } => {
                cur_ty = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let peeled = table.peeled(cur_ty);
                cur_ty = match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
            }
            Proj::Subslice { .. } => return None,
        }
    }
    // Every leaf inside a committed `FlatFieldsSub` (`FlatArray` or `FlatStruct`) is non-indirect
    // (scalar, `NullNiche`, thin `Box`/`&T`) or ZST; any indirect type is still a flattened
    // sub-aggregate (including empty `rest_path` reborrows `&*b`).
    Some(table.is_indirect(cur_ty))
}

fn op_might_inline_effect(
    func: &Func,
    op: &Op,
    use_counts: &[u32],
    defs: &[Option<(RBlockId, usize)>],
    depth: usize,
) -> bool {
    if depth >= 8 {
        return true;
    }
    let mut has_effect = false;
    op.kind.for_each_use(|v| {
        if has_effect {
            return;
        }
        let idx = v.0 as usize;
        if use_counts.get(idx).copied().unwrap_or(0) != 1 {
            return;
        }
        let Some(Some((b, op_i))) = defs.get(idx) else {
            return;
        };
        let Some(def_op) = func.blocks[*b].op(*op_i) else {
            return;
        };
        if op_purity(&def_op.kind) == Purity::Effect
            || op_might_inline_effect(func, def_op, use_counts, defs, depth + 1)
        {
            has_effect = true;
        }
    });
    has_effect
}

#[expect(
    clippy::too_many_arguments,
    reason = "inline-view guarantee mirrors fuse.rs with precomputed use counts and def map"
)]
fn is_guaranteed_inline_dyn_elem_view(
    func: &Func,
    table: &TypeTable,
    opts: &Opts,
    has_invoke: bool,
    def_bb: RBlockId,
    def_idx: usize,
    result: ValueId,
    use_counts: &[u32],
    defs: &[Option<(RBlockId, usize)>],
) -> bool {
    let mut cur_val = result;
    let mut cur_idx = def_idx;
    let block = &func.blocks[def_bb];
    let allow_reborrow_chain = opts.is_optimized() || !has_invoke;

    for hop in 0..4usize {
        let Some(vdef) = func.values.get(cur_val) else {
            return false;
        };
        if vdef.carrier != Carrier::Baseline {
            return false;
        }
        if cur_idx >= block.plain_ops.len() {
            return false;
        }
        if use_counts.get(cur_val.0 as usize).copied().unwrap_or(0) != 1 {
            return false;
        }
        let mut next_use: Option<(usize, Option<ValueId>)> = None;
        for (b_id, b) in func.blocks.iter_enumerated() {
            let mut used_in_term = false;
            b.term.for_each_use(|u| {
                if u == cur_val {
                    used_in_term = true;
                }
            });
            if used_in_term {
                return false;
            }
            for (i, op) in b.all_ops().enumerate() {
                let mut count = 0u32;
                op.kind.for_each_use(|u| {
                    if u == cur_val {
                        count += 1;
                    }
                });
                if count == 0 {
                    continue;
                }
                if count > 1
                    || b_id != def_bb
                    || i <= cur_idx
                    || i >= b.plain_ops.len()
                    || next_use.is_some()
                {
                    return false;
                }
                match &op.kind {
                    OpKind::Deref(p) if *p == cur_val => {
                        next_use = Some((i, None));
                    }
                    OpKind::StoreThrough { ptr, v } if *ptr == cur_val && *v != cur_val => {
                        next_use = Some((i, None));
                    }
                    // Follow chained single-use same-block transparent `[Proj::Deref, ...]`
                    // reborrows (`&*r` / `&mut *r`), matching `emit/places.rs::pointee_place`
                    // (which unfolds up to 8 inline `BorrowView` hops) when `fuse.rs` is not in
                    // adjacent-only `!opt && has_invoke` mode.
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if allow_reborrow_chain
                        && hop + 1 < 4
                        && *r == cur_val
                        && matches!(path.first(), Some(Proj::Deref))
                        && !path
                            .iter()
                            .any(|p| matches!(p, Proj::Index(iv) if *iv == cur_val)) =>
                    {
                        let Some(next_res) = op.result else {
                            return false;
                        };
                        let Some(pt) = value::pointee_of(table, vdef.ty) else {
                            return false;
                        };
                        let pt_peeled = table.peeled(pt);
                        let unfoldable_pointee = table.get(pt_peeled).is_some_and(|d| {
                            d.layout.is_sized()
                                && !d.layout.is_zst()
                                && !matches!(
                                    d.kind,
                                    TypeKind::Dynamic { .. } | TypeKind::Slice(_) | TypeKind::Str
                                )
                        }) && table.unsized_tail(pt_peeled).is_none();
                        if !unfoldable_pointee
                            || !rest_path_is_transparent_only(table, pt, &path[1..])
                        {
                            return false;
                        }
                        next_use = Some((i, Some(next_res)));
                    }
                    _ => return false,
                }
            }
        }
        let Some((use_idx, reborrow_next)) = next_use else {
            return false;
        };
        if !allow_reborrow_chain {
            return reborrow_next.is_none() && use_idx == cur_idx + 1;
        }
        let def_op = &block.plain_ops[cur_idx];
        if op_might_inline_effect(func, def_op, use_counts, defs, 0) {
            return false;
        }
        for mid in &block.plain_ops[(cur_idx + 1)..use_idx] {
            if op_purity(&mid.kind) == Purity::Effect
                || op_might_inline_effect(func, mid, use_counts, defs, 0)
            {
                return false;
            }
        }
        match reborrow_next {
            None => return true,
            Some(next_res) => {
                cur_val = next_res;
                cur_idx = use_idx;
            }
        }
    }
    false
}

fn is_scalar_byte_or_zst_pointee(table: &TypeTable, ty: TypeId) -> bool {
    if table.is_zst(ty) {
        return true;
    }
    let p = table.peeled(ty);
    match table.get(p).map(|d| &d.kind) {
        Some(TypeKind::Integer {
            width: IntWidth::W8,
            ..
        }) => true,
        Some(TypeKind::Slice(el)) => {
            table.is_zst(*el)
                || matches!(
                    table.get(table.peeled(*el)).map(|d| &d.kind),
                    Some(TypeKind::Integer {
                        width: IntWidth::W8,
                        ..
                    })
                )
        }
        _ => false,
    }
}

fn strip_slice_or_maybe_uninit_elem(table: &TypeTable, ty: TypeId) -> TypeId {
    let p = table.peeled(ty);
    match table.get(p).map(|d| &d.kind) {
        Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) => table.peeled(*el),
        _ => p,
    }
}

/// Handles pointer-to-pointer casts and transmutes (including `NonNull<T>` / `Unique<T>` wrappers)
/// at the pointer layer:
///
/// - Identical/erasure pointees (`*const [Rc<T>] <-> NonNull<[Rc<T>]>`) require no pointee
///   disqualification (beyond raw `StandaloneArray` checks).
/// - `MaybeUninit`/slice-to-element equivalent casts (`*mut MaybeUninit<Rc<T>> -> *mut Rc<T>`,
///   `*mut [MaybeUninit<Rc<T>>] -> *mut MaybeUninit<Rc<T>>`) and byte/ZST pointer casts
///   (`*mut u8 <-> *mut T`, `*const () -> *const T`) disqualify the pointee's **by-value**
///   closure (`disqualify_by_value_tree` + `disqualify_embed_child_by_value_tree`), stopping at
///   inner `Reference`/`RawPointer` indirections (`Rc`/`Box`/`NonNull`) while remaining
///   fail-closed when a candidate struct/array is directly the pointee.
/// - Returns `false` for non-pointer casts or mismatched double-pointer casts (`*mut *mut S ->
///   *mut *mut u8`), so the caller falls back to full `ChildTypeMode::Full` disqualification.
fn audit_pointer_layer_cast(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
    state: &mut SsaAuditState<'_>,
) -> bool {
    let (Some(from_pt), Some(to_pt)) =
        (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        return false;
    };
    state.disqualify_raw_standalone_arr(table, from);
    state.disqualify_raw_standalone_arr(table, to);
    if is_safe_typed_or_erasure_ptr_cast(table, from, to, state) {
        return true;
    }
    let same_unwrapped_elem = strip_slice_or_maybe_uninit_elem(table, from_pt)
        == strip_slice_or_maybe_uninit_elem(table, to_pt);
    let touches_byte_or_zst = is_scalar_byte_or_zst_pointee(table, from_pt)
        || is_scalar_byte_or_zst_pointee(table, to_pt);
    if same_unwrapped_elem || touches_byte_or_zst {
        state.disqualify_by_value_tree(from_pt);
        state.disqualify_by_value_tree(to_pt);
        state.disqualify_embed_child_by_value_tree(to_pt);
        return true;
    }
    false
}

fn is_safe_value_maybe_uninit_transmute(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
    state: &SsaAuditState<'_>,
) -> bool {
    let safe_union = |ty: TypeId| {
        !table.crosses_transparent_union(ty)
            || is_maybe_uninit_like_transparent(state.global, state.unsafe_cells, ty)
    };
    table.peeled(from) == table.peeled(to) && safe_union(from) && safe_union(to)
}

/// Returns `true` when `from -> to` wraps or unwraps a non-indirect value (scalar, reference, or
/// raw pointer) into/out of a 1-element array `[T; 1]` or `[MaybeUninit<T>; 1]`. Lowering emits
/// `[v]` / `v[0]` (`cast_aggregate::sole_field_with_arity`) without inspecting fields behind
/// references or pointers.
fn is_safe_singleton_array_transmute(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
    state: &SsaAuditState<'_>,
) -> bool {
    let safe_union = |ty: TypeId| {
        !table.crosses_transparent_union(ty)
            || is_maybe_uninit_like_transparent(state.global, state.unsafe_cells, ty)
    };
    let singleton_elem = |arr_ty: TypeId| -> Option<TypeId> {
        if !safe_union(arr_ty) {
            return None;
        }
        match table.get(table.peeled(arr_ty)).map(|d| &d.kind) {
            Some(TypeKind::Array { element, length: 1 })
                if !table.is_zst(*element) && !table.is_indirect(table.peeled(*element)) =>
            {
                Some(*element)
            }
            _ => None,
        }
    };
    if let Some(el) = singleton_elem(to) {
        if is_safe_value_maybe_uninit_transmute(table, from, el, state) {
            return true;
        }
    }
    if let Some(el) = singleton_elem(from) {
        if is_safe_value_maybe_uninit_transmute(table, el, to, state) {
            return true;
        }
    }
    false
}

fn is_ptr_to_int_transmute(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    value::pointee_of(table, from).is_some()
        && matches!(
            value::kind(table, table.peeled(to)),
            Some(TypeKind::Integer { .. })
        )
}

fn is_allowed_maybe_uninit_array_transmute(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
    state: &SsaAuditState<'_>,
) -> bool {
    let to_peeled = table.peeled(to);
    let Some(arr_layout) = state.array_candidates.get(&to_peeled) else {
        return false;
    };
    is_maybe_uninit_array_of_global(table, state.global, from, arr_layout)
}

fn is_safe_typed_or_erasure_ptr_cast(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
    state: &SsaAuditState<'_>,
) -> bool {
    let (Some(from_pt), Some(to_pt)) =
        (value::pointee_of(table, from), value::pointee_of(table, to))
    else {
        return false;
    };
    let safe_union = |pt: TypeId| {
        !table.crosses_transparent_union(pt)
            || is_maybe_uninit_like_transparent(state.global, state.unsafe_cells, pt)
    };
    let fp = table.peeled(from_pt);
    let tp = table.peeled(to_pt);
    if fp == tp && safe_union(from_pt) && safe_union(to_pt) {
        return true;
    }
    if !table.crosses_transparent_union(from_pt) && table.is_zst(to_pt) {
        return true;
    }
    if !table.crosses_transparent_union(from_pt) {
        if let Some(TypeKind::Slice(el)) = table.get(fp).map(|d| &d.kind) {
            if safe_union(*el) && safe_union(to_pt) && table.peeled(*el) == tp {
                return true;
            }
        }
    }
    false
}

fn merge_origin_pairs(
    map: &mut BTreeMap<ValueId, Vec<(TypeId, u32)>>,
    val: ValueId,
    pairs: &[(TypeId, u32)],
) -> bool {
    if pairs.is_empty() {
        return false;
    }
    let entry = map.entry(val).or_default();
    let mut changed = false;
    for &pair in pairs {
        if !entry.contains(&pair) {
            entry.push(pair);
            changed = true;
        }
    }
    changed
}

fn collect_borrow_origins(
    func: &Func,
    table: &TypeTable,
    reachable: &BTreeSet<RBlockId>,
    struct_candidates: &BTreeSet<TypeId>,
) -> BTreeMap<ValueId, Vec<(TypeId, u32)>> {
    let mut origins: BTreeMap<ValueId, Vec<(TypeId, u32)>> = BTreeMap::new();
    for _ in 0..4 {
        let mut changed = false;
        for &b_id in reachable {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                match &op.kind {
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: s,
                        ..
                    } => {
                        if let Some(src_origins) = origins.get(s).cloned() {
                            changed |= merge_origin_pairs(&mut origins, res, &src_origins);
                        }
                    }
                    OpKind::BorrowView { root, path, .. } => {
                        let Some(mut cur_ty) = func.root_ty(*root) else {
                            continue;
                        };
                        let mut traversed: Vec<(TypeId, u32)> = Vec::new();
                        if let (Root::Value(r), Some(Proj::Deref)) = (root, path.first()) {
                            if let Some(prev) = origins.get(r) {
                                traversed.extend_from_slice(prev);
                            }
                        }
                        let mut downcast = false;
                        for proj in path {
                            let peeled = table.peeled(cur_ty);
                            match proj {
                                Proj::Deref => {
                                    downcast = false;
                                    let Some(pt) = value::pointee_of(table, cur_ty) else {
                                        break;
                                    };
                                    cur_ty = pt;
                                }
                                Proj::Downcast { .. } => downcast = true,
                                Proj::Field { field, ty } => {
                                    if !downcast
                                        && cur_ty == peeled
                                        && struct_candidates.contains(&peeled)
                                    {
                                        let pair = (peeled, *field);
                                        if !traversed.contains(&pair) {
                                            traversed.push(pair);
                                        }
                                    }
                                    downcast = false;
                                    cur_ty = *ty;
                                }
                                Proj::Index(_) | Proj::ConstantIndex { .. } => {
                                    downcast = false;
                                    cur_ty = match table.get(peeled).map(|d| &d.kind) {
                                        Some(
                                            TypeKind::Array { element, .. }
                                            | TypeKind::Slice(element),
                                        ) => *element,
                                        _ => break,
                                    };
                                }
                                Proj::Subslice { .. } => downcast = false,
                            }
                        }
                        if !traversed.is_empty() {
                            changed |= merge_origin_pairs(&mut origins, res, &traversed);
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }
    origins
}

fn merge_origin_tys(
    map: &mut BTreeMap<ValueId, Vec<TypeId>>,
    val: ValueId,
    tys: &[TypeId],
) -> bool {
    if tys.is_empty() {
        return false;
    }
    let entry = map.entry(val).or_default();
    let mut changed = false;
    for &ty in tys {
        if !entry.contains(&ty) {
            entry.push(ty);
            changed = true;
        }
    }
    changed
}

/// Maps any `BorrowView`/`RawView` projected through a reference/pointer to a candidate struct or
/// array (e.g. `&b.min_x` where `b: &BBox`) back to the enclosing peeled pointee type(s) (`BBox`),
/// so observing the address of a field inside `b` marks `BBox` in `addr_observed_sub`.
fn collect_sub_ref_origins(
    func: &Func,
    table: &TypeTable,
    reachable: &BTreeSet<RBlockId>,
    array_candidates: &BTreeMap<TypeId, FlatArrayLayout>,
    struct_candidates: &BTreeSet<TypeId>,
) -> BTreeMap<ValueId, Vec<TypeId>> {
    let mut origins: BTreeMap<ValueId, Vec<TypeId>> = BTreeMap::new();
    for _ in 0..4 {
        let mut changed = false;
        for &b_id in reachable {
            let Some(block) = func.blocks.get(b_id) else {
                continue;
            };
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                match &op.kind {
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: s,
                        ..
                    } => {
                        if let Some(prev) = origins.get(s).cloned() {
                            changed |= merge_origin_tys(&mut origins, res, &prev);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if matches!(path.first(), Some(Proj::Deref)) => {
                        let mut tys = origins.get(r).cloned().unwrap_or_default();
                        if let Some(pt) = func.ty(*r).and_then(|t| value::pointee_of(table, t)) {
                            let peeled = table.peeled(pt);
                            if (array_candidates.contains_key(&peeled)
                                || struct_candidates.contains(&peeled))
                                && !tys.contains(&peeled)
                            {
                                tys.push(peeled);
                            }
                        }
                        if !tys.is_empty() {
                            changed |= merge_origin_tys(&mut origins, res, &tys);
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }
    origins
}

struct FuncInlineAuditCtx<'a> {
    opts: &'a Opts,
    has_invoke: bool,
    use_counts: &'a [u32],
    defs: &'a [Option<(RBlockId, usize)>],
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass SSA audit walks op kinds and place projections over shared per-function def/use state"
)]
fn audit_func(func: &Func, interns: &Interns, opts: &Opts, state: &mut SsaAuditState<'_>) {
    let table = &interns.types;
    let local_unsafe_cells = collect_local_unsafe_cells(interns);
    for &uc in &local_unsafe_cells {
        state.disqualify_by_value_tree(uc);
    }

    let reachable = reachable_blocks(func, table);
    let n_vals = func.values.len();
    let mut use_counts = vec![0u32; n_vals];
    let mut defs: Vec<Option<(RBlockId, usize)>> = vec![None; n_vals];
    let mut has_invoke = false;
    for (b_id, block) in func.blocks.iter_enumerated() {
        if matches!(block.term, RTerm::Invoke { .. }) {
            has_invoke = true;
        }
        block.term.for_each_use(|u| {
            if let Some(slot) = use_counts.get_mut(u.0 as usize) {
                *slot = slot.saturating_add(1);
            }
        });
        for (op_i, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                if let Some(slot) = defs.get_mut(res.0 as usize) {
                    *slot = Some((b_id, op_i));
                }
            }
            op.kind.for_each_use(|u| {
                if let Some(slot) = use_counts.get_mut(u.0 as usize) {
                    *slot = slot.saturating_add(1);
                }
            });
        }
    }
    let inline_ctx = FuncInlineAuditCtx {
        opts,
        has_invoke,
        use_counts: &use_counts,
        defs: &defs,
    };

    // Track leaf and sub-aggregate borrows created inside candidate embedded fields (propagated
    // across `Copy`/`Move`/`Subtype`/nested `BorrowView`) so downstream raw-pointer casts,
    // offsets, escaping dynamic indices, or raw intrinsics disqualify the enclosing embedded field.
    let leaf_borrow_origin =
        collect_borrow_origins(func, table, &reachable, state.struct_candidates);
    let sub_ref_origins = collect_sub_ref_origins(
        func,
        table,
        &reachable,
        state.array_candidates,
        state.struct_candidates,
    );

    for &b_id in &reachable {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for (op_idx, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::Field {
                    base,
                    variant: None,
                    ..
                }
                | OpKind::SetField {
                    base,
                    variant: None,
                    ..
                } => {
                    // `emit_field_op` / `emit_set_field_stmts` handle `FlattenedStruct` fields
                    // directly; keep disqualifying `StandaloneArray` if `Field`/`SetField` ever
                    // directly targets one (transparent wrapper unwraps like `ManuallyDrop<[T; N]>.0`
                    // have `base_ty != peeled` and do not index the array).
                    if let Some(base_ty) = func.ty(*base) {
                        let peeled = table.peeled(base_ty);
                        if base_ty == peeled && state.array_candidates.contains_key(&peeled) {
                            state.disq_standalone_arr.insert(peeled);
                        }
                    }
                }
                OpKind::Deref(ptr) | OpKind::StoreThrough { ptr, .. } => {
                    // Whole-value reads/writes on thin `&T`/`&mut T` and typed `*const/*mut Struct`
                    // preserve `FlattenedStruct` layout; raw pointers to `StandaloneArray` still
                    // use `flat_array_shape` (`read_array`/`write_array`), so disqualify standalone
                    // arrays touched via raw pointers.
                    if let Some(ptr_ty) = func.ty(*ptr) {
                        if value::is_raw(table, ptr_ty) {
                            state.disqualify_raw_standalone_arr(table, ptr_ty);
                        }
                    }
                }
                OpKind::BorrowView {
                    root,
                    path,
                    mutable,
                } => {
                    audit_place_path(
                        func,
                        interns,
                        table,
                        &inline_ctx,
                        b_id,
                        op_idx,
                        root,
                        path,
                        false,
                        *mutable,
                        op.result,
                        &leaf_borrow_origin,
                        &sub_ref_origins,
                        state,
                    );
                }
                OpKind::RawView {
                    root,
                    path,
                    mutable,
                } => {
                    audit_place_path(
                        func,
                        interns,
                        table,
                        &inline_ctx,
                        b_id,
                        op_idx,
                        root,
                        path,
                        true,
                        *mutable,
                        op.result,
                        &leaf_borrow_origin,
                        &sub_ref_origins,
                        state,
                    );
                }
                OpKind::Drop { root, path, glue } => {
                    // No-op `DropGlue::None` never lowers place projections or touches sub-objects;
                    // audit non-None drops for dynamic indexing or partial-field drops.
                    if !matches!(glue, DropGlue::None) {
                        audit_drop_path(func, table, root, path, state);
                    }
                }
                OpKind::SliceView { ptr, .. } => {
                    state.mark_addr_observed_value(func, table, *ptr, &sub_ref_origins);
                    audit_slice_view_op(func, table, *ptr, op.result, &leaf_borrow_origin, state);
                }
                OpKind::Cast {
                    kind, v, from, to, ..
                } => {
                    if matches!(
                        kind,
                        CastKind::PtrToPtr
                            | CastKind::PointerExposeProvenance
                            | CastKind::PointerWithExposedProvenance
                            | CastKind::PointerCoercion
                            | CastKind::Transmute
                    ) {
                        state.mark_addr_observed_ptr_ty(table, *from);
                        state.mark_addr_observed_ptr_ty(table, *to);
                        if let Some(origins) = sub_ref_origins.get(v) {
                            state.addr_observed_sub.extend(origins.iter().copied());
                        }
                    }
                    audit_cast_op(table, *kind, *v, *from, *to, &leaf_borrow_origin, state);
                }
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l,
                    ..
                } => {
                    state.mark_addr_observed_value(func, table, *l, &sub_ref_origins);
                    if let Some(ty) = func.ty(*l) {
                        state.disqualify_raw_standalone_arr(table, ty);
                    }
                    if let Some(origins) = leaf_borrow_origin.get(l) {
                        for &pair in origins {
                            state.disq_embed_field.insert(pair);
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
                        | BinaryOp::Cmp,
                    l,
                    r,
                    ..
                } => {
                    for &operand in [l, r] {
                        if let Some(ty) = func.ty(operand) {
                            if value::pointee_of(table, ty).is_some() {
                                state.mark_addr_observed_value(
                                    func,
                                    table,
                                    operand,
                                    &sub_ref_origins,
                                );
                            }
                        }
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if call_crosses_host_boundary(callee, semantic, interns) {
                        let host_payload = match semantic {
                            CallSemantic::Host(payload) => Some(payload),
                            _ => None,
                        };
                        if host_payload
                            .is_some_and(|p| is_opaque_flat_fields_host_payload(interns, p))
                        {
                            for &arg in args {
                                state.mark_addr_observed_value(func, table, arg, &sub_ref_origins);
                            }
                        } else if host_payload
                            .is_some_and(|p| is_react_memo_raw_transfer(interns, callee, p))
                        {
                            for &arg in args {
                                state.mark_addr_observed_value(func, table, arg, &sub_ref_origins);
                                if let Some(ty) = func.ty(arg) {
                                    state.disqualify_standalone_arr_by_value(table, ty);
                                }
                            }
                            if let Some(res) = op.result {
                                if let Some(ty) = func.ty(res) {
                                    state.disqualify_standalone_arr_by_value(table, ty);
                                }
                            }
                        } else {
                            for &arg in args {
                                state.mark_addr_observed_value(func, table, arg, &sub_ref_origins);
                                if let Some(ty) = func.ty(arg) {
                                    state.disqualify_host_boundary_ty_tree(ty);
                                }
                            }
                            if let Some(res) = op.result {
                                if let Some(ty) = func.ty(res) {
                                    state.disqualify_host_boundary_ty_tree(ty);
                                }
                            }
                        }
                    }
                }
                OpKind::Host { payload, args, .. } => {
                    if is_opaque_flat_fields_host_payload(interns, payload) {
                        for &arg in args {
                            state.mark_addr_observed_value(func, table, arg, &sub_ref_origins);
                        }
                    } else {
                        for &arg in args {
                            state.mark_addr_observed_value(func, table, arg, &sub_ref_origins);
                            if let Some(ty) = func.ty(arg) {
                                state.disqualify_host_boundary_ty_tree(ty);
                            }
                        }
                        if let Some(res) = op.result {
                            if let Some(ty) = func.ty(res) {
                                state.disqualify_host_boundary_ty_tree(ty);
                            }
                        }
                    }
                }
                OpKind::Intrinsic {
                    name, types, args, ..
                } => {
                    if !interns
                        .str(*name)
                        .is_some_and(is_safe_repr_agnostic_intrinsic)
                    {
                        for &ty in types {
                            state.mark_addr_observed_ptr_ty(table, ty);
                        }
                        for &arg in args {
                            state.mark_addr_observed_value(func, table, arg, &sub_ref_origins);
                        }
                    }
                    audit_intrinsic_op(
                        func,
                        interns,
                        table,
                        *name,
                        types,
                        args,
                        op.result,
                        &leaf_borrow_origin,
                        state,
                    );
                }
                OpKind::Const(tree) => {
                    if let Some(res) = op.result {
                        if let Some(ty) = func.ty(res) {
                            audit_const_tree(tree, ty, interns, state, 0);
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn audit_slice_view_op(
    func: &Func,
    table: &TypeTable,
    ptr: ValueId,
    result: Option<ValueId>,
    leaf_borrow_origin: &BTreeMap<ValueId, Vec<(TypeId, u32)>>,
    state: &mut SsaAuditState<'_>,
) {
    if let Some(origins) = leaf_borrow_origin.get(&ptr) {
        for &pair in origins {
            state.disq_embed_field.insert(pair);
        }
    }
    let ptr_ty = func.ty(ptr);
    let res_ty = result.and_then(|r| func.ty(r));
    let typed_same_elem = match (ptr_ty, res_ty) {
        (Some(pt_ty), Some(rt_ty)) => {
            let res_slice_el = value::pointee_of(table, rt_ty).and_then(|rp| {
                match table.get(table.peeled(rp)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(el)) if !table.crosses_transparent_union(*el) => {
                        Some(table.peeled(*el))
                    }
                    _ => None,
                }
            });
            let ptr_pt = value::pointee_of(table, pt_ty);
            match (ptr_pt, res_slice_el) {
                (Some(pp), Some(res_el)) if !table.crosses_transparent_union(pp) => {
                    let p_peeled = table.peeled(pp);
                    if p_peeled == res_el {
                        true
                    } else {
                        match table.get(p_peeled).map(|d| &d.kind) {
                            Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. })
                                if !table.crosses_transparent_union(*el)
                                    && table.peeled(*el) == res_el =>
                            {
                                if state.array_candidates.contains_key(&p_peeled) {
                                    state.disq_standalone_arr.insert(p_peeled);
                                }
                                true
                            }
                            _ => false,
                        }
                    }
                }
                _ => false,
            }
        }
        _ => false,
    };
    if typed_same_elem {
        if let Some(ty) = ptr_ty {
            if value::is_raw(table, ty) {
                state.disqualify_raw_standalone_arr(table, ty);
            }
        }
        if let Some(ty) = res_ty {
            if value::is_raw(table, ty) {
                state.disqualify_raw_standalone_arr(table, ty);
            }
        }
    } else {
        if let Some(ty) = ptr_ty {
            state.disqualify_pointee(table, ty);
            state.disqualify_ty_tree(ty);
        }
        if let Some(ty) = res_ty {
            state.disqualify_pointee(table, ty);
        }
    }
}

fn audit_cast_op(
    table: &TypeTable,
    kind: CastKind,
    v: ValueId,
    from: TypeId,
    to: TypeId,
    leaf_borrow_origin: &BTreeMap<ValueId, Vec<(TypeId, u32)>>,
    state: &mut SsaAuditState<'_>,
) {
    match kind {
        CastKind::PointerCoercion => {
            if let Some(origins) = leaf_borrow_origin.get(&v) {
                for &pair in origins {
                    state.disq_embed_field.insert(pair);
                }
            }
            // Unsizing `&[T; N] -> &[T]` disqualifies the array `[T; N]` from `StandaloneArray`
            // (without disqualifying a `FlattenedStruct` element `T`); `Sized -> dyn Trait` or
            // other coercions disqualify the pointee.
            let arr_to_slice_same_elem =
                match (value::pointee_of(table, from), value::pointee_of(table, to)) {
                    (Some(fp), Some(tp)) => match (
                        table.get(table.peeled(fp)).map(|d| &d.kind),
                        table.get(table.peeled(tp)).map(|d| &d.kind),
                    ) {
                        (
                            Some(TypeKind::Array { element: a_el, .. }),
                            Some(TypeKind::Slice(s_el)),
                        ) if table.peeled(*a_el) == table.peeled(*s_el) => {
                            state.disq_standalone_arr.insert(table.peeled(fp));
                            true
                        }
                        _ => false,
                    },
                    _ => false,
                };
            if !arr_to_slice_same_elem {
                state.disqualify_unsized_coercion_tail(table, from, to);
            }
        }
        CastKind::PtrToPtr => {
            if let Some(origins) = leaf_borrow_origin.get(&v) {
                for &pair in origins {
                    state.disq_embed_field.insert(pair);
                }
            }
            if !audit_pointer_layer_cast(table, from, to, state) {
                if value::is_raw(table, from) || value::is_raw(table, to) {
                    state.disqualify_raw_standalone_arr(table, from);
                    state.disqualify_raw_standalone_arr(table, to);
                }
                state.disqualify_ty_tree(from);
                state.disqualify_ty_tree(to);
                // Recovering a non-ZST pointer from `*const ()` / another type can read an
                // offset-0 prefix field via `__rt.note_prefix`, so prevent `to`'s pointee from
                // being flattened into any enclosing parent struct.
                state.disqualify_embed_child_tree(to);
            }
        }
        CastKind::PointerExposeProvenance => {
            if let Some(origins) = leaf_borrow_origin.get(&v) {
                for &pair in origins {
                    state.disq_embed_field.insert(pair);
                }
            }
            if value::is_raw(table, from) {
                state.disqualify_raw_standalone_arr(table, from);
            }
        }
        CastKind::PointerWithExposedProvenance => {
            if let Some(origins) = leaf_borrow_origin.get(&v) {
                for &pair in origins {
                    state.disq_embed_field.insert(pair);
                }
            }
            let from_is_int = matches!(
                value::kind(table, table.peeled(from)),
                Some(TypeKind::Integer { .. })
            );
            if from_is_int {
                if let Some(to_pt) = value::pointee_of(table, to) {
                    state.disqualify_raw_standalone_arr(table, to);
                    state.disqualify_by_value_tree(to_pt);
                    state.disqualify_embed_child_by_value_tree(to_pt);
                    return;
                }
            }
            state.disqualify_ty_tree(from);
            state.disqualify_ty_tree(to);
            state.disqualify_embed_child_tree(to);
        }
        CastKind::Transmute => {
            if let Some(origins) = leaf_borrow_origin.get(&v) {
                for &pair in origins {
                    state.disq_embed_field.insert(pair);
                }
            }
            if is_allowed_maybe_uninit_array_transmute(table, from, to, state)
                || is_safe_value_maybe_uninit_transmute(table, from, to, state)
            {
                return;
            }
            if is_safe_singleton_array_transmute(table, from, to, state) {
                if value::is_raw(table, from) {
                    state.disqualify_raw_standalone_arr(table, from);
                }
                if value::is_raw(table, to) {
                    state.disqualify_raw_standalone_arr(table, to);
                }
                return;
            }
            if is_ptr_to_int_transmute(table, from, to) {
                if value::is_raw(table, from) {
                    state.disqualify_raw_standalone_arr(table, from);
                }
                return;
            }
            if audit_pointer_layer_cast(table, from, to, state) {
                return;
            }
            state.disqualify_ty_tree(from);
            state.disqualify_ty_tree(to);
            state.disqualify_embed_child_tree(to);
        }
        _ => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "intrinsic audit inspects name, type args, value args, optional result, and leaf origins"
)]
fn audit_intrinsic_op(
    func: &Func,
    interns: &Interns,
    table: &TypeTable,
    name: mires_object::jir::StrId,
    types: &[TypeId],
    args: &[ValueId],
    result: Option<ValueId>,
    leaf_borrow_origin: &BTreeMap<ValueId, Vec<(TypeId, u32)>>,
    state: &mut SsaAuditState<'_>,
) {
    let intr_name = interns.str(name);
    if intr_name.is_some_and(is_safe_repr_agnostic_intrinsic) {
        return;
    }
    if intr_name.is_some_and(is_typed_whole_elem_mem_intrinsic) {
        let is_slice_get = intr_name == Some("slice_get_unchecked");
        let raw_slice_get = is_slice_get
            && (args
                .first()
                .and_then(|a| func.ty(*a))
                .is_some_and(|t| value::is_raw(table, t))
                || result
                    .and_then(|r| func.ty(r))
                    .is_some_and(|t| value::is_raw(table, t)));
        if !is_slice_get || raw_slice_get {
            for &ty in types {
                state.disqualify_raw_standalone_arr(table, ty);
            }
            for &arg in args {
                if let Some(ty) = func.ty(arg) {
                    state.disqualify_raw_standalone_arr(table, ty);
                }
            }
            if let Some(res) = result {
                if let Some(ty) = func.ty(res) {
                    state.disqualify_raw_standalone_arr(table, ty);
                }
            }
        }
        for &arg in args {
            if let Some(origins) = leaf_borrow_origin.get(&arg) {
                for &pair in origins {
                    state.disq_embed_field.insert(pair);
                }
            }
        }
        return;
    }
    if matches!(intr_name, Some("transmute" | "transmute_unchecked")) {
        for &arg in args {
            if let Some(origins) = leaf_borrow_origin.get(&arg) {
                for &pair in origins {
                    state.disq_embed_field.insert(pair);
                }
            }
        }
        let from_ty = types
            .first()
            .copied()
            .or_else(|| args.first().and_then(|a| func.ty(*a)));
        let to_ty = types
            .get(1)
            .copied()
            .or_else(|| result.and_then(|r| func.ty(r)));
        if let (Some(from), Some(to)) = (from_ty, to_ty) {
            if is_allowed_maybe_uninit_array_transmute(table, from, to, state)
                || is_safe_value_maybe_uninit_transmute(table, from, to, state)
            {
                return;
            }
            if is_safe_singleton_array_transmute(table, from, to, state) {
                if value::is_raw(table, from) {
                    state.disqualify_raw_standalone_arr(table, from);
                }
                if value::is_raw(table, to) {
                    state.disqualify_raw_standalone_arr(table, to);
                }
                return;
            }
            if is_ptr_to_int_transmute(table, from, to) {
                if value::is_raw(table, from) {
                    state.disqualify_raw_standalone_arr(table, from);
                }
                return;
            }
            if audit_pointer_layer_cast(table, from, to, state) {
                return;
            }
        }
    }
    if intr_name == Some("aggregate_raw_ptr") {
        for &arg in args {
            if let Some(origins) = leaf_borrow_origin.get(&arg) {
                for &pair in origins {
                    state.disq_embed_field.insert(pair);
                }
            }
        }
        let typed_slice_from_raw = match (
            args.first().and_then(|a| func.ty(*a)),
            result.and_then(|r| func.ty(r)),
        ) {
            (Some(data_ty), Some(ret_ty)) => {
                let data_pt = value::pointee_of(table, data_ty);
                let ret_el = value::pointee_of(table, ret_ty).and_then(|rp| {
                    match table.get(table.peeled(rp)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(el)) if !table.crosses_transparent_union(*el) => {
                            Some(*el)
                        }
                        _ => None,
                    }
                });
                matches!(
                    (data_pt, ret_el),
                    (Some(dp), Some(el))
                        if !table.crosses_transparent_union(dp)
                            && table.peeled(dp) == table.peeled(el)
                )
            }
            _ => false,
        };
        if typed_slice_from_raw {
            for &ty in types {
                state.disqualify_raw_standalone_arr(table, ty);
            }
            for &arg in args {
                if let Some(ty) = func.ty(arg) {
                    state.disqualify_raw_standalone_arr(table, ty);
                }
            }
            if let Some(res) = result {
                if let Some(ty) = func.ty(res) {
                    state.disqualify_raw_standalone_arr(table, ty);
                }
            }
            return;
        }
    }
    for &ty in types {
        state.disqualify_ty_tree(ty);
    }
    for &arg in args {
        if let Some(ty) = func.ty(arg) {
            state.disqualify_ty_tree(ty);
        }
        if let Some(origins) = leaf_borrow_origin.get(&arg) {
            for &pair in origins {
                state.disq_embed_field.insert(pair);
            }
        }
    }
    if let Some(res) = result {
        if let Some(ty) = func.ty(res) {
            state.disqualify_ty_tree(ty);
        }
    }
}

fn rest_path_is_transparent_only(table: &TypeTable, mut cur_ty: TypeId, rest: &[Proj]) -> bool {
    let mut variant: Option<VariantIdx> = None;
    for step in rest {
        match step {
            Proj::Downcast { variant: v } => variant = Some(VariantIdx(*v)),
            Proj::Field { field, ty } => {
                let is_transparent = table
                    .field(cur_ty, variant, FieldIdx(*field))
                    .is_some_and(|f| f.key == FieldKey::Transparent);
                if !is_transparent {
                    return false;
                }
                cur_ty = *ty;
                variant = None;
            }
            _ => return false,
        }
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "place-path audit threads SSA context, inline audit info, raw/mutable flags, and origin maps"
)]
fn audit_place_path(
    func: &Func,
    interns: &Interns,
    table: &TypeTable,
    inline_ctx: &FuncInlineAuditCtx<'_>,
    def_bb: RBlockId,
    def_idx: usize,
    root: &Root,
    path: &[Proj],
    is_raw: bool,
    mutable: bool,
    result: Option<ValueId>,
    leaf_borrow_origin: &BTreeMap<ValueId, Vec<(TypeId, u32)>>,
    sub_ref_origins: &BTreeMap<ValueId, Vec<TypeId>>,
    state: &mut SsaAuditState<'_>,
) {
    let Some(mut cur_ty) = func.root_ty(*root) else {
        return;
    };
    let mut downcast = false;
    // Active `(parent_struct_ty, field_idx)` pairs traversed along `path` (seeded from an
    // enclosing local `FlatFieldsSub` borrow when dereferencing one) so escaping dynamic indexing,
    // subslicing, raw-pointer projection, or escaping sub-borrows disqualify the enclosing field.
    let mut traversed_embed_fields: Vec<(TypeId, u32)> = Vec::new();
    let mut rooted_in_embed_origin = false;
    if let (Root::Value(r), Some(Proj::Deref)) = (root, path.first()) {
        if let Some(prev) = leaf_borrow_origin.get(r) {
            traversed_embed_fields.extend_from_slice(prev);
            rooted_in_embed_origin = !prev.is_empty();
        }
        if is_raw {
            state.mark_addr_observed_value(func, table, *r, sub_ref_origins);
        }
    }
    let mut last_embed_field: Option<(TypeId, u32)> = None;
    let mut crossed_extra_deref = false;
    let mut hit_unboxed_str: Option<((TypeId, u32), usize)> = None;
    let mut saw_zst_before_str = false;

    for (step, proj) in path.iter().enumerate() {
        let peeled = table.peeled(cur_ty);
        if hit_unboxed_str.is_none() && table.is_zst(cur_ty) {
            saw_zst_before_str = true;
        }
        if let Some((prev_pair, _)) = hit_unboxed_str {
            state.disq_unboxed_str_field.insert(prev_pair);
        }
        if is_raw
            && (state.array_candidates.contains_key(&peeled)
                || state.struct_candidates.contains(&peeled))
        {
            state.addr_observed_sub.insert(peeled);
        }
        match proj {
            Proj::Deref => {
                if step > 0 {
                    crossed_extra_deref = true;
                }
                if value::is_raw(table, cur_ty) {
                    state.disqualify_raw_standalone_arr(table, cur_ty);
                }
                downcast = false;
                last_embed_field = None;
                let Some(pt) = value::pointee_of(table, cur_ty) else {
                    return;
                };
                cur_ty = pt;
            }
            Proj::Downcast { .. } => {
                downcast = true;
                last_embed_field = None;
            }
            Proj::Field { field, ty } => {
                let is_transparent = !downcast
                    && table
                        .field(cur_ty, None, FieldIdx(*field))
                        .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent));
                if !downcast
                    && !is_transparent
                    && !table.crosses_transparent_union(cur_ty)
                    && state.unboxed_str_candidates.contains(&(peeled, *field))
                {
                    hit_unboxed_str = Some(((peeled, *field), step));
                }
                if !downcast && cur_ty != peeled {
                    // Transparent wrapper unwrap (`ManuallyDrop<T>.0`, single-field newtype):
                    // stays on the exact same JS sub-aggregate without indexing `peeled`'s fields.
                } else if !downcast && state.struct_candidates.contains(&peeled) {
                    let pair = (peeled, *field);
                    if !traversed_embed_fields.contains(&pair) {
                        traversed_embed_fields.push(pair);
                    }
                    last_embed_field = Some(pair);
                } else {
                    last_embed_field = None;
                }
                downcast = false;
                cur_ty = *ty;
            }
            Proj::Index(_) => {
                let elem_ty = match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return,
                };
                let rest = &path[(step + 1)..];
                let dyn_index_allowed = !is_raw
                    && state.array_candidates.contains_key(&peeled)
                    && (rest.iter().any(|p| matches!(p, Proj::Deref))
                        || (rest_path_is_transparent_only(table, elem_ty, rest)
                            && result.is_some_and(|r| {
                                is_guaranteed_inline_dyn_elem_view(
                                    func,
                                    table,
                                    inline_ctx.opts,
                                    inline_ctx.has_invoke,
                                    def_bb,
                                    def_idx,
                                    r,
                                    inline_ctx.use_counts,
                                    inline_ctx.defs,
                                )
                            })));
                if !dyn_index_allowed {
                    if state.array_candidates.contains_key(&peeled) {
                        state.disq_standalone_arr.insert(peeled);
                    }
                    if matches!(
                        table.get(peeled).map(|d| &d.kind),
                        Some(TypeKind::Array { .. })
                    ) {
                        for &pair in &traversed_embed_fields {
                            state.disq_embed_field.insert(pair);
                        }
                    }
                }
                downcast = false;
                last_embed_field = None;
                cur_ty = elem_ty;
            }
            Proj::ConstantIndex { .. } => {
                if is_raw && state.array_candidates.contains_key(&peeled) {
                    state.disq_standalone_arr.insert(peeled);
                }
                downcast = false;
                last_embed_field = None;
                cur_ty = match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return,
                };
            }
            Proj::Subslice { from, to, from_end } => {
                // Dynamic or static subslice disqualifies both the source array and any matching
                // sub-array result (`[T; K]` produced by array pattern subslice), plus any
                // enclosing embedded field.
                let matched_sub =
                    state.disqualify_subslice_arrays(table, peeled, *from, *to, *from_end);
                for &pair in &traversed_embed_fields {
                    state.disq_embed_field.insert(pair);
                }
                if step + 1 == path.len() {
                    if let Some(res_pt) = result
                        .and_then(|r| func.ty(r))
                        .and_then(|rt| value::pointee_of(table, rt))
                    {
                        let res_peeled = table.peeled(res_pt);
                        state.disq_standalone_arr.insert(res_pt);
                        state.disq_standalone_arr.insert(res_peeled);
                    }
                }
                downcast = false;
                last_embed_field = None;
                match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Slice(_)) => {}
                    Some(TypeKind::Array { element, .. }) => {
                        if let Some(sub_ty) = matched_sub {
                            cur_ty = sub_ty;
                        } else if step + 1 < path.len() {
                            // Fail closed for further projections when the sub-array TypeId is not
                            // uniquely known: disqualify all candidate arrays of this element type.
                            let target_elem = peel_global(*element, state.global);
                            for (&cand_ty, layout) in state.array_candidates {
                                if peel_global(layout.elem_ty, state.global) == target_elem {
                                    state.disq_standalone_arr.insert(cand_ty);
                                }
                            }
                            return;
                        }
                    }
                    _ => return,
                }
            }
        }
    }

    if let Some((pair, hit_step)) = hit_unboxed_str {
        let valid_borrow = !is_raw
            && !mutable
            && !saw_zst_before_str
            && hit_step + 1 == path.len()
            && result.is_none_or(|r| is_valid_unboxed_string_borrow(func, table, r));
        if !valid_borrow {
            state.disq_unboxed_str_field.insert(pair);
        }
    }

    let final_peeled = table.peeled(cur_ty);
    if is_raw {
        state.addr_observed_sub.insert(final_peeled);
        // `RawView` on a `StandaloneArray` or projecting through any flattened embedded field
        // disqualifies those targets; whole-struct `RawView` (`&raw const s` / `&raw mut slice[i]`)
        // leaves `FlattenedStruct` eligible.
        if state.array_candidates.contains_key(&final_peeled) {
            state.disq_standalone_arr.insert(final_peeled);
        }
        for &pair in &traversed_embed_fields {
            state.disq_embed_field.insert(pair);
        }
        return;
    }

    // `BorrowView` terminating on a flattened sub-aggregate (`&parent.f`, `&mut parent.f`, or
    // reborrowing `&*sub_ref`) is permitted when:
    // 1. Strictly local (zero-allocation prefix alias in `borrow_view_for`), OR
    // 2. Shared (`!mutable`) and `is_materializable_shared_flat_fields_sub_borrow` with either
    //    a local/inter-procedural `NoAddrNoRet` proof or whole-program address-freedom (deferred
    //    against `addr_observed_sub` and `_boxes`).
    // Escaping `&mut`, mixed local-deref + escape, or address-observed shared borrows fail closed.
    let field_is_embeddable_agg = state.array_candidates.contains_key(&final_peeled)
        || state.struct_candidates.contains(&final_peeled);
    let ends_on_embed_agg = field_is_embeddable_agg
        && (last_embed_field.is_some() || (rooted_in_embed_origin && !crossed_extra_deref));
    if ends_on_embed_agg {
        audit_embed_sub_borrow_end(
            func,
            table,
            interns,
            state,
            traversed_embed_fields,
            last_embed_field,
            final_peeled,
            mutable,
            result,
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper factoring embed-sub-borrow termination out of audit_place_path"
)]
fn audit_embed_sub_borrow_end(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    state: &mut SsaAuditState<'_>,
    mut all_fields: Vec<(TypeId, u32)>,
    last_embed_field: Option<(TypeId, u32)>,
    final_peeled: TypeId,
    mutable: bool,
    result: Option<ValueId>,
) {
    if let Some(pair) = last_embed_field {
        if !all_fields.contains(&pair) {
            all_fields.push(pair);
        }
    }
    let mut mat_nested: Vec<(ValueId, TypeId)> = Vec::new();
    let local_only = result.is_some_and(|r| {
        is_local_flat_fields_sub_borrow_inner(func, table, r, Some(&mut mat_nested))
    });
    if local_only {
        for (nested_val, nested_pt) in mat_nested {
            if !is_locally_proven_addr_free_materialized_borrow(
                func, interns, state.heap, nested_val,
            ) {
                if state
                    .heap
                    .is_some_and(|h| h.ty_needs_box_tracking(table, nested_pt))
                {
                    for &pair in &all_fields {
                        state.disq_embed_field.insert(pair);
                    }
                } else {
                    state
                        .pending_materialized_borrows
                        .push((all_fields.clone(), nested_pt));
                }
            }
        }
    } else if !mutable
        && result.is_some_and(|r| is_materializable_shared_flat_fields_sub_borrow(func, table, r))
    {
        let r = result.expect("checked above");
        if !is_locally_proven_addr_free_materialized_borrow(func, interns, state.heap, r) {
            if state
                .heap
                .is_some_and(|h| h.ty_needs_box_tracking(table, final_peeled))
            {
                for pair in all_fields {
                    state.disq_embed_field.insert(pair);
                }
            } else {
                state
                    .pending_materialized_borrows
                    .push((all_fields, final_peeled));
            }
        }
    } else {
        for pair in all_fields {
            state.disq_embed_field.insert(pair);
        }
    }
}

fn audit_drop_path(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
    state: &mut SsaAuditState<'_>,
) {
    let Some(mut cur_ty) = func.root_ty(*root) else {
        return;
    };
    let mut downcast = false;
    let mut traversed_embed_fields: Vec<(TypeId, u32)> = Vec::new();
    let mut hit_unboxed_str: Option<((TypeId, u32), usize)> = None;
    for (step, proj) in path.iter().enumerate() {
        let peeled = table.peeled(cur_ty);
        if let Some((prev_pair, _)) = hit_unboxed_str {
            state.disq_unboxed_str_field.insert(prev_pair);
        }
        match proj {
            Proj::Deref => {
                downcast = false;
                let Some(pt) = value::pointee_of(table, cur_ty) else {
                    return;
                };
                cur_ty = pt;
            }
            Proj::Downcast { .. } => downcast = true,
            Proj::Field { field, ty } => {
                let is_transparent = !downcast
                    && table
                        .field(cur_ty, None, FieldIdx(*field))
                        .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent));
                if !downcast
                    && !is_transparent
                    && !table.crosses_transparent_union(cur_ty)
                    && state.unboxed_str_candidates.contains(&(peeled, *field))
                {
                    hit_unboxed_str = Some(((peeled, *field), step));
                }
                if !downcast && cur_ty == peeled && state.struct_candidates.contains(&peeled) {
                    traversed_embed_fields.push((peeled, *field));
                }
                downcast = false;
                cur_ty = *ty;
            }
            Proj::Index(_) => {
                if state.array_candidates.contains_key(&peeled) {
                    state.disq_standalone_arr.insert(peeled);
                }
                for &pair in &traversed_embed_fields {
                    state.disq_embed_field.insert(pair);
                }
                downcast = false;
                cur_ty = match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return,
                };
            }
            Proj::Subslice { from, to, from_end } => {
                let matched_sub =
                    state.disqualify_subslice_arrays(table, peeled, *from, *to, *from_end);
                for &pair in &traversed_embed_fields {
                    state.disq_embed_field.insert(pair);
                }
                downcast = false;
                match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Slice(_)) => {}
                    Some(TypeKind::Array { element, .. }) => {
                        if let Some(sub_ty) = matched_sub {
                            cur_ty = sub_ty;
                        } else if step + 1 < path.len() {
                            let target_elem = peel_global(*element, state.global);
                            for (&cand_ty, layout) in state.array_candidates {
                                if peel_global(layout.elem_ty, state.global) == target_elem {
                                    state.disq_standalone_arr.insert(cand_ty);
                                }
                            }
                            return;
                        }
                    }
                    _ => return,
                }
            }
            Proj::ConstantIndex { .. } => {
                downcast = false;
                cur_ty = match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return,
                };
            }
        }
    }
    if let Some((pair, hit_step)) = hit_unboxed_str {
        if hit_step + 1 != path.len()
            || !crate::analysis::heap::drop_targets_native_string(func, table, root, path)
        {
            state.disq_unboxed_str_field.insert(pair);
        }
    }
    // If `OpKind::Drop` drops a sub-aggregate directly with non-None glue (e.g. partial drop of an
    // embedded struct/array), ensure we don't drop a non-existent nested object unless it's a leaf.
    let final_peeled = table.peeled(cur_ty);
    if !path.is_empty()
        && (state.array_candidates.contains_key(&final_peeled)
            || state.struct_candidates.contains(&final_peeled))
    {
        if let Some(&last) = traversed_embed_fields.last() {
            // Conservative fail-closed on non-empty sub-aggregate drop paths.
            state.disq_embed_field.insert(last);
        }
    }
}

fn audit_const_tree(
    tree: &ConstTree,
    ty: TypeId,
    interns: &Interns,
    state: &mut SsaAuditState<'_>,
    depth: usize,
) {
    let table = &interns.types;
    if depth >= 32 {
        state.disqualify_ty_tree(ty);
        return;
    }
    let peeled = table.peeled(ty);
    match tree {
        ConstTree::Unit => {}
        ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => {
            if state.array_candidates.contains_key(&peeled) {
                state.disq_standalone_arr.insert(peeled);
            }
            if state.struct_candidates.contains(&peeled) {
                state.disq_struct.insert(peeled);
            }
        }
        ConstTree::Aggregate(fields) => match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields: af, .. },
                ..
            }) if fields.len() == af.len() => {
                for (fi, (f, fd)) in fields.iter().zip(af).enumerate() {
                    if !matches!(f, ConstTree::Aggregate(_) | ConstTree::Unit) {
                        state.disq_embed_field.insert((peeled, fi as u32));
                    }
                    if state.unboxed_str_candidates.contains(&(peeled, fi as u32))
                        && !matches!(
                            f,
                            ConstTree::Aggregate(_) | ConstTree::Unit | ConstTree::Str(_)
                        )
                    {
                        state.disq_unboxed_str_field.insert((peeled, fi as u32));
                    }
                    audit_const_tree(f, fd.ty, interns, state, depth + 1);
                }
            }
            Some(TypeKind::Array { element, length }) if fields.len() == *length as usize => {
                for f in fields {
                    audit_const_tree(f, *element, interns, state, depth + 1);
                }
            }
            Some(TypeKind::Tuple(elems)) if fields.len() == elems.len() => {
                for (f, &et) in fields.iter().zip(elems) {
                    audit_const_tree(f, et, interns, state, depth + 1);
                }
            }
            _ => state.disqualify_ty_tree(ty),
        },
        ConstTree::Variant { variant, fields } => match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) if variants
                .get(*variant)
                .is_some_and(|v| v.fields.len() == fields.len()) =>
            {
                for (f, fd) in fields.iter().zip(&variants[*variant].fields) {
                    audit_const_tree(f, fd.ty, interns, state, depth + 1);
                }
            }
            _ => state.disqualify_ty_tree(ty),
        },
        ConstTree::Reference(inner) => match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Reference { pointee, .. }) => {
                audit_const_tree(inner, *pointee, interns, state, depth + 1);
            }
            _ => state.disqualify_ty_tree(ty),
        },
        ConstTree::Slice(elems) => {
            if elems.is_empty() {
                return;
            }
            match table.get(peeled).map(|d| &d.kind) {
                Some(TypeKind::Reference { pointee, .. }) => {
                    if let Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) =
                        table.get(table.peeled(*pointee)).map(|d| &d.kind)
                    {
                        for f in elems {
                            audit_const_tree(f, *el, interns, state, depth + 1);
                        }
                    } else {
                        state.disqualify_ty_tree(ty);
                    }
                }
                _ => state.disqualify_ty_tree(ty),
            }
        }
        ConstTree::StaticField { target, path: sp } => {
            state.disqualify_ty_tree(ty);
            let mut disq_static = BTreeSet::new();
            walk_static_path(
                target,
                sp.iter(),
                interns,
                state.table,
                state.global,
                &mut disq_static,
                |ev, disq| match ev {
                    StaticPathEvent::Field { peeled, .. }
                    | StaticPathEvent::BeforeIndex { peeled }
                    | StaticPathEvent::TupleIndex { peeled, .. }
                    | StaticPathEvent::Final { peeled } => {
                        disq.insert(peeled);
                    }
                },
            );
            for bad in disq_static {
                state.disq_standalone_arr.insert(bad);
                state.disq_struct.insert(bad);
            }
        }
        ConstTree::StaticSlice {
            target, path: sp, ..
        } => {
            state.disqualify_ty_tree(ty);
            let mut disq_static = BTreeSet::new();
            walk_static_path(
                target,
                sp.iter(),
                interns,
                state.table,
                state.global,
                &mut disq_static,
                |ev, disq| match ev {
                    StaticPathEvent::Field { peeled, .. }
                    | StaticPathEvent::BeforeIndex { peeled }
                    | StaticPathEvent::TupleIndex { peeled, .. }
                    | StaticPathEvent::Final { peeled } => {
                        disq.insert(peeled);
                    }
                },
            );
            for bad in disq_static {
                state.disq_standalone_arr.insert(bad);
                state.disq_struct.insert(bad);
            }
        }
        ConstTree::Global { .. } | ConstTree::ConstSlot { .. } | ConstTree::Dyn { .. } => {
            state.disqualify_ty_tree(ty);
        }
    }
}

/// Resolves a field key inside a `FlatFields` sub-aggregate (`struct` or `FlatStructLayout`)
/// during place walking.
pub(crate) fn resolve_flat_sub_field_key(
    table: &TypeTable,
    interns: &Interns,
    plan: Option<&FlatFieldsPlan>,
    parent_ty: TypeId,
    field: u32,
) -> Option<FlatSubFieldStep> {
    let peeled = table.peeled(parent_ty);
    if let Some(layout) = plan.and_then(|p| p.struct_layout(table, peeled)) {
        return match layout.field(field)? {
            FlatStructField::Zst => Some(FlatSubFieldStep::Zst),
            FlatStructField::Direct { key, .. } => Some(FlatSubFieldStep::Leaf(key.clone())),
            FlatStructField::UnboxedString { .. } => None,
            FlatStructField::FlatArray { prefix, .. }
            | FlatStructField::FlatStruct { prefix, .. } => {
                Some(FlatSubFieldStep::NestedSub(prefix.clone()))
            }
        };
    }
    let f = table.field(peeled, None, FieldIdx(field))?;
    if table.is_zst(f.ty) {
        return Some(FlatSubFieldStep::Zst);
    }
    let key = resolve_field_key(interns, f.key)?;
    Some(FlatSubFieldStep::Leaf(key))
}

/// Result of projecting a `Proj::Field` step through a [`crate::lower::js::place::JsPlace::FlatFieldsSub`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum FlatSubFieldStep {
    /// Projected field is zero-sized.
    Zst,
    /// Projected field lands directly on a leaf JS property (`<parent_prefix>$<key>`).
    Leaf(String),
    /// Projected field is itself another flattened array or struct (`<parent_prefix>$<prefix>`).
    NestedSub(String),
}

/// Returns `true` iff a shared `BorrowView` (`res: &String`) landing on a candidate
/// `FlatStructField::UnboxedString` is consumed strictly by read-only native string operations
/// that lower directly on the bare JS string (plus `Copy`/`Move`/`Subtype`/immutable `[Deref]`
/// reborrows, `Deref`, and noop `Drop`), never escaping to arbitrary calls, terminators,
/// block-param edges, aggregates, stores, raw views, or casts.
fn is_valid_unboxed_string_borrow(func: &Func, table: &TypeTable, res: ValueId) -> bool {
    let mut queue = vec![res];
    let mut seen = BTreeSet::new();
    while let Some(cur) = queue.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let Some(vdef) = func.values.get(cur) else {
            return false;
        };
        if vdef.carrier != Carrier::Baseline
            || table.pointer_form(vdef.ty) != Some(PointerForm::Thin)
            || table.needs_clone(vdef.ty)
        {
            return false;
        }
        let Some(pt) = value::pointee_of(table, vdef.ty) else {
            return false;
        };
        if table.crosses_transparent_union(pt)
            || !table
                .get(table.peeled(pt))
                .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
        {
            return false;
        }
        for block in &func.blocks {
            let mut used_in_term = false;
            block.term.for_each_use(|u| {
                if u == cur {
                    used_in_term = true;
                }
            });
            if used_in_term {
                return false;
            }
            for op in block.all_ops() {
                let mut use_count = 0usize;
                op.kind.for_each_use(|u| {
                    if u == cur {
                        use_count += 1;
                    }
                });
                if use_count == 0 {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: s,
                        ..
                    } if *s == cur => {
                        let Some(r) = op.result else {
                            return false;
                        };
                        queue.push(r);
                    }
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    } if *r == cur && path.as_slice() == [Proj::Deref] => {
                        let Some(res_id) = op.result else {
                            return false;
                        };
                        queue.push(res_id);
                    }
                    OpKind::Deref(p) if *p == cur => {}
                    OpKind::Drop {
                        root: Root::Value(r),
                        path,
                        glue: DropGlue::None,
                    } if *r == cur && path.is_empty() => {}
                    OpKind::Call {
                        callee: RCallee::Direct { .. } | RCallee::Nop,
                        args,
                        semantic: CallSemantic::Standard(so),
                        ..
                    } => {
                        let allowed = match so {
                            StandardOperation::StringAsStr
                            | StandardOperation::NativeStrAsStr
                            | StandardOperation::NativeStrLen
                            | StandardOperation::StringLen => {
                                args.as_slice() == [cur] && use_count == 1
                            }
                            StandardOperation::NativeStrCloneFrom => {
                                args.len() == 2
                                    && args[1] == cur
                                    && args[0] != cur
                                    && use_count == 1
                            }
                            _ => false,
                        };
                        if !allowed {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
        }
    }
    true
}

/// Returns `true` iff `(root, path)` terminates on a committed
/// [`FlatStructField::UnboxedString`] field without crossing a zero-sized container or projecting
/// further into `String`'s internals. Shared between `FlatFieldsPlan` lowering helpers so
/// `walk_place` and read-only `NativeString` call lowering stay strictly aligned.
pub(crate) fn is_unboxed_string_borrow_place(
    func: &Func,
    table: &TypeTable,
    ff: &FlatFieldsPlan,
    root: &Root,
    path: &[Proj],
) -> bool {
    if ff.is_empty() || path.is_empty() {
        return false;
    }
    let Some(mut cur_ty) = func.root_ty(*root) else {
        return false;
    };
    let mut downcast = false;
    for (step, proj) in path.iter().enumerate() {
        if table.is_zst(cur_ty) {
            return false;
        }
        let peeled = table.peeled(cur_ty);
        match proj {
            Proj::Deref => {
                downcast = false;
                let Some(pt) = value::pointee_of(table, cur_ty) else {
                    return false;
                };
                cur_ty = pt;
            }
            Proj::Downcast { .. } => {
                downcast = true;
            }
            Proj::Field { field, ty } => {
                let is_transparent = !downcast
                    && table
                        .field(cur_ty, None, FieldIdx(*field))
                        .is_some_and(|fd| matches!(fd.key, FieldKey::Transparent));
                if !downcast
                    && !is_transparent
                    && !table.crosses_transparent_union(cur_ty)
                    && ff
                        .struct_layout(table, peeled)
                        .and_then(|l| l.field(*field))
                        .is_some_and(|f| matches!(f, FlatStructField::UnboxedString { .. }))
                {
                    return step + 1 == path.len();
                }
                downcast = false;
                cur_ty = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                downcast = false;
                cur_ty = match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return false,
                };
            }
            Proj::Subslice { .. } => {
                downcast = false;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, Proj, RBlock, RCallee, RTerm, Root, ValueDef, ValueId,
    };
    use mires_object::ident::JsName;
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BodySemantic, CallSemantic, CastKind, DefinitionId, FnBody, ItemId, Signature,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, DropKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, FloatWidth,
        HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, SpecializedEnumRepr, StructCandidate, StructMeta,
        TypeDescriptor, TypeKind, VariantDescriptor, VariantIdx,
    };
    use mires_object::object::ItemKind;

    use crate::item::{ItemMap, LinkItem, LinkJir, Linkage};

    struct TestFixture {
        interns: Interns,
        next_ty: u128,
        next_def: u64,
    }

    impl TestFixture {
        fn new() -> Self {
            Self {
                interns: Interns::default(),
                next_ty: 1,
                next_def: 1,
            }
        }

        fn alloc_ty(&mut self) -> TypeId {
            let id = TypeId(self.next_ty);
            self.next_ty += 1;
            id
        }

        fn alloc_def(&mut self) -> DefinitionId {
            let def = DefinitionId {
                crate_id: 7,
                local_hash: self.next_def,
            };
            self.next_def += 1;
            def
        }

        fn add_scalar(&mut self, kind: TypeKind, size: u64) -> TypeId {
            let id = self.alloc_ty();
            let mut js = JsFacts::plain(id);
            if let TypeKind::Integer { signed, width } = kind {
                js.shape = JsShape::Int(IntFacts { width, signed });
            }
            self.interns.types.insert(TypeDescriptor {
                id,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).unwrap()),
                js,
                name: None,
            });
            id
        }

        fn add_unit(&mut self) -> TypeId {
            let id = self.alloc_ty();
            self.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: JsFacts::plain(id),
                name: None,
            });
            id
        }

        fn add_array(&mut self, elem: TypeId, len: u64, needs_drop: bool) -> TypeId {
            let id = self.alloc_ty();
            let elem_sz = self
                .interns
                .types
                .get(elem)
                .and_then(|d| d.layout.size())
                .unwrap_or(8);
            let mut layout =
                LayoutFacts::sized(elem_sz * len, NonZeroU64::new(elem_sz.max(1)).unwrap());
            if needs_drop {
                layout.drop = DropKind::Structural;
            }
            self.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Array {
                    element: elem,
                    length: len,
                },
                layout,
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
                name: None,
            });
            id
        }

        fn add_slice(&mut self, elem: TypeId) -> TypeId {
            let id = self.alloc_ty();
            let layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(8).unwrap());
            self.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Slice(elem),
                layout,
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
                name: None,
            });
            id
        }

        fn add_ref(&mut self, pointee: TypeId, mutable: bool, form: PointerForm) -> TypeId {
            let id = self.alloc_ty();
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(form);
            self.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js,
                name: None,
            });
            id
        }

        fn add_raw_ptr(&mut self, pointee: TypeId, mutable: bool) -> TypeId {
            let id = self.alloc_ty();
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(PointerForm::Slot);
            self.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::RawPointer { pointee, mutable },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js,
                name: None,
            });
            id
        }

        fn add_struct(
            &mut self,
            name: &str,
            fields: &[(&str, TypeId)],
            abi: NominalAbi,
            drop: DropKind,
        ) -> TypeId {
            let id = self.alloc_ty();
            let def = self.alloc_def();
            let sname = self.interns.intern_str(name);
            let mut off = 0u64;
            let mut fds = IndexVec::new();
            for &(fname, fty) in fields {
                let sz = self
                    .interns
                    .types
                    .get(fty)
                    .and_then(|d| d.layout.size())
                    .unwrap_or(8);
                let fid = self.interns.intern_str(fname);
                fds.push(FieldDescriptor {
                    key: FieldKey::Name(fid),
                    ty: fty,
                    offset: off,
                });
                off += sz;
            }
            let layout =
                LayoutFacts::sized(off.max(1), NonZeroU64::new(8).unwrap()).with_drop(drop);
            self.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: Vec::new(),
                    abi,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields: fds,
                        meta: StructMeta::default(),
                    },
                },
                layout,
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        }

        fn add_union(&mut self, name: &str, fields: &[(&str, TypeId)]) -> TypeId {
            let id = self.alloc_ty();
            let def = self.alloc_def();
            let sname = self.interns.intern_str(name);
            let mut fds = IndexVec::new();
            for &(fname, fty) in fields {
                fds.push(FieldDescriptor {
                    key: FieldKey::Name(self.interns.intern_str(fname)),
                    ty: fty,
                    offset: 0,
                });
            }
            self.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Union {
                        name: sname,
                        fields: fds,
                        opaque: false,
                    },
                },
                layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        }

        fn add_unsafe_cell(&mut self, inner: TypeId) -> TypeId {
            let id = self.alloc_ty();
            let def = self.alloc_def();
            let sname = self.interns.intern_str("UnsafeCell");
            let vname = self.interns.intern_str("value");
            let sz = self
                .interns
                .types
                .get(inner)
                .and_then(|d| d.layout.size())
                .unwrap_or(8);
            let mut fds = IndexVec::new();
            fds.push(FieldDescriptor {
                key: FieldKey::Name(vname),
                ty: inner,
                offset: 0,
            });
            self.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields: fds,
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(sz.max(1), NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        }

        fn add_box(&mut self, inner: TypeId) -> TypeId {
            let id = self.alloc_ty();
            let def = self.alloc_def();
            let sname = self.interns.intern_str("Box");
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(PointerForm::Thin);
            let layout =
                LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()).with_drop(DropKind::Structural);
            self.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Box(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout,
                js,
                name: Some(sname),
            });
            id
        }

        fn add_option_box(&mut self, box_ty: TypeId) -> TypeId {
            let id = self.alloc_ty();
            let def = self.alloc_def();
            let ename = self.interns.intern_str("Option");
            let v_none = self.interns.intern_str("None");
            let v_some = self.interns.intern_str("Some");
            let layout =
                LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()).with_drop(DropKind::Structural);
            let mut variants = IndexVec::new();
            variants.push(VariantDescriptor {
                name: v_none,
                logical_discr: 0,
                fields: IndexVec::new(),
            });
            let mut some_fields = IndexVec::new();
            some_fields.push(FieldDescriptor {
                key: FieldKey::Index(0),
                ty: box_ty,
                offset: 0,
            });
            variants.push(VariantDescriptor {
                name: v_some,
                logical_discr: 1,
                fields: some_fields,
            });
            self.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![box_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants,
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout,
                js: JsFacts::plain(id),
                name: Some(ename),
            });
            self.interns.types.set_specialized_enum_repr(
                id,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
            id
        }
    }

    fn make_func(
        item_hash: u64,
        params: Vec<TypeId>,
        ret: TypeId,
        ops: Vec<(OpKind, Option<TypeId>)>,
        ret_val: Option<ValueId>,
    ) -> (ItemId, Signature, Func) {
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: item_hash,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: params.clone(),
            result: ret,
            abi: AbiSignature::default(),
        };
        let mut values = IndexVec::new();
        let mut block_params = Vec::with_capacity(params.len());
        for pty in params {
            let v = values.push(ValueDef {
                ty: pty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
            block_params.push(v);
        }
        let mut plain_ops = Vec::with_capacity(ops.len());
        for (kind, res_ty) in ops {
            let result = res_ty.map(|ty| {
                values.push(ValueDef {
                    ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                })
            });
            plain_ops.push(Op {
                result,
                origin: OriginId(0),
                kind,
            });
        }
        let mut blocks = IndexVec::new();
        blocks.push(RBlock {
            params: block_params,
            plain_ops,
            term: RTerm::Return(ret_val),
        });
        let func = Func {
            item: item_id,
            sig: sig.clone(),
            values,
            cells: IndexVec::new(),
            blocks,
        };
        (item_id, sig, func)
    }

    type TestFnEntry<'a> = (&'a str, bool, BodySemantic, (ItemId, Signature, Func));

    fn run_analyze(
        interns: Arc<Interns>,
        entries: Vec<TestFnEntry<'_>>,
        pod_flat: Option<&PodFlatPlan>,
        flat_i64_array: Option<&FlatI64ArrayPlan>,
    ) -> FlatFieldsPlan {
        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        for (name, exported, semantic, (item_id, sig, func)) in entries {
            let js_name = JsName::new(name.to_owned());
            let linkage = if exported {
                Linkage::exported(js_name.clone())
            } else {
                Linkage::internal()
            };
            let body = Body::Function(FnBody {
                item: item_id,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic,
            });
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
                .with_kind(ItemKind::Fn)
                .with_linkage(linkage.clone());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                OriginTable::empty(mires_object::jir::StrId(0)),
                Arc::clone(&interns),
            );
            let item = LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            };
            table.insert(js_name.clone(), item);
            funcs.insert(js_name.clone(), Ok(func));
            live.insert(js_name);
        }
        let opts = Opts::default();
        FlatFieldsPlan::analyze(
            &table,
            &funcs,
            &repr_bodies,
            &live,
            &opts,
            pod_flat,
            flat_i64_array,
        )
    }

    #[test]
    fn flattens_aabb_small_f64_arrays_and_nested_node_struct() {
        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let arr2_ty = fx.add_array(f64_ty, 2, false);
        let aabb_ty = fx.add_struct(
            "AABB",
            &[("lower", arr2_ty), ("upper", arr2_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let node_ty = fx.add_struct(
            "Node",
            &[("bbox", aabb_ty), ("count", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_node = fx.add_ref(node_ty, false, PointerForm::Thin);
        let ref_f64 = fx.add_ref(f64_ty, false, PointerForm::Slot);

        let helper = make_func(
            1,
            vec![ref_node],
            f64_ty,
            vec![
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: aabb_ty,
                            },
                            Proj::Field {
                                field: 0,
                                ty: arr2_ty,
                            },
                            Proj::ConstantIndex {
                                offset: 0,
                                min_length: 2,
                                from_end: false,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ref_f64),
                ),
                (OpKind::Deref(ValueId(1)), Some(f64_ty)),
            ],
            Some(ValueId(2)),
        );

        let interns = Arc::new(fx.interns);
        let plan = run_analyze(
            Arc::clone(&interns),
            vec![("helper", false, BodySemantic::Ordinary, helper)],
            None,
            None,
        );

        assert!(!plan.is_empty());
        assert_eq!(plan.len(), 3);
        assert!(plan.contains(&interns.types, arr2_ty));
        assert!(plan.entries().contains_key(&node_ty));
        let arr_layout = plan
            .standalone_array(&interns.types, arr2_ty)
            .expect("[f64; 2] should be standalone scalarized");
        assert_eq!(arr_layout.len, 2);
        assert_eq!(arr_layout.keys, vec!["_0", "_1"]);

        let aabb_layout = plan
            .struct_layout(&interns.types, aabb_ty)
            .expect("AABB should be flattened");
        assert_eq!(aabb_layout.total_js_keys, 4);
        assert_eq!(
            aabb_layout
                .all_leaf_keys()
                .into_iter()
                .map(|(k, _)| k)
                .collect::<Vec<_>>(),
            vec!["lower$0", "lower$1", "upper$0", "upper$1"]
        );

        let node_layout = plan
            .struct_layout(&interns.types, node_ty)
            .expect("Node should recursively flatten AABB");
        assert_eq!(node_layout.total_js_keys, 5);
        assert_eq!(
            node_layout
                .all_leaf_keys()
                .into_iter()
                .map(|(k, _)| k)
                .collect::<Vec<_>>(),
            vec![
                "bbox$lower$0",
                "bbox$lower$1",
                "bbox$upper$0",
                "bbox$upper$1",
                "count"
            ]
        );
    }

    #[test]
    fn flattens_bbox_inside_item_and_option_box_quad_array() {
        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let bbox_ty = fx.add_struct(
            "BBox",
            &[
                ("min_x", f64_ty),
                ("min_y", f64_ty),
                ("max_x", f64_ty),
                ("max_y", f64_ty),
            ],
            NominalAbi::Rust,
            DropKind::None,
        );
        let item_ty = fx.add_struct(
            "Item",
            &[("bbox", bbox_ty), ("id", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );

        let quad_placeholder = fx.add_struct(
            "QuadPayload",
            &[("mass", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let box_quad = fx.add_box(quad_placeholder);
        let opt_box_quad = fx.add_option_box(box_quad);
        let children_arr = fx.add_array(opt_box_quad, 4, true);
        let quad_ty = fx.add_struct(
            "Quad",
            &[("children", children_arr), ("mass", f64_ty)],
            NominalAbi::Rust,
            DropKind::Structural,
        );

        let ref_item = fx.add_ref(item_ty, false, PointerForm::Thin);
        let ref_quad = fx.add_ref(quad_ty, false, PointerForm::Thin);
        let f = make_func(
            2,
            vec![ref_item, ref_quad],
            f64_ty,
            vec![(
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W64,
                }),
                Some(f64_ty),
            )],
            Some(ValueId(2)),
        );

        let interns = Arc::new(fx.interns);
        let plan = run_analyze(
            Arc::clone(&interns),
            vec![("work", false, BodySemantic::Ordinary, f)],
            None,
            None,
        );

        assert!(plan.struct_layout(&interns.types, bbox_ty).is_none());
        let item_layout = plan
            .struct_layout(&interns.types, item_ty)
            .expect("Item should flatten embedded BBox");
        assert_eq!(
            item_layout
                .all_leaf_keys()
                .into_iter()
                .map(|(k, _)| k)
                .collect::<Vec<_>>(),
            vec!["bbox$min_x", "bbox$min_y", "bbox$max_x", "bbox$max_y", "id"]
        );

        let quad_layout = plan
            .struct_layout(&interns.types, quad_ty)
            .expect("Quad should flatten [Option<Box<T>>; 4]");
        assert_eq!(
            quad_layout
                .all_leaf_keys()
                .into_iter()
                .map(|(k, _)| k)
                .collect::<Vec<_>>(),
            vec![
                "children$0",
                "children$1",
                "children$2",
                "children$3",
                "mass"
            ]
        );
    }

    #[test]
    fn fail_closed_on_raw_pointer_escape_and_dynamic_slice_and_dynamic_index() {
        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let usize_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let arr_raw = fx.add_array(f64_ty, 2, false);
        let arr_slice = fx.add_array(f64_ty, 3, false);
        let arr_dyn_idx = fx.add_array(f64_ty, 4, false);
        let slice_f64 = fx.add_slice(f64_ty);
        let ref_arr_raw = fx.add_ref(arr_raw, false, PointerForm::Thin);
        let raw_ptr_arr = fx.add_raw_ptr(arr_raw, false);
        let ref_arr_slice = fx.add_ref(arr_slice, false, PointerForm::Thin);
        let ref_slice_f64 = fx.add_ref(slice_f64, false, PointerForm::FatSlice);
        let holder_dyn = fx.add_struct(
            "HolderDyn",
            &[("pts", arr_dyn_idx)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_holder_dyn = fx.add_ref(holder_dyn, false, PointerForm::Thin);
        let ref_f64 = fx.add_ref(f64_ty, false, PointerForm::Slot);
        let unit_ty = fx.add_unit();

        let f = make_func(
            3,
            vec![ref_arr_raw, ref_arr_slice, ref_holder_dyn, usize_ty],
            unit_ty,
            vec![
                (
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    Some(raw_ptr_arr),
                ),
                (
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(1),
                        from: ref_arr_slice,
                        to: ref_slice_f64,
                    },
                    Some(ref_slice_f64),
                ),
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: arr_dyn_idx,
                            },
                            Proj::Index(ValueId(3)),
                        ],
                        mutable: false,
                    },
                    Some(ref_f64),
                ),
            ],
            None,
        );

        let interns = Arc::new(fx.interns);
        let plan = run_analyze(
            Arc::clone(&interns),
            vec![("f", false, BodySemantic::Ordinary, f)],
            None,
            None,
        );

        assert!(
            plan.standalone_array(&interns.types, arr_raw).is_none(),
            "raw pointer escape must disqualify standalone array"
        );
        assert!(
            plan.standalone_array(&interns.types, arr_slice).is_none(),
            "unsizing &[f64; 3] -> &[f64] must disqualify standalone array"
        );
        assert!(
            plan.standalone_array(&interns.types, arr_dyn_idx).is_none(),
            "dynamic Proj::Index must disqualify standalone array"
        );
        assert!(
            plan.struct_layout(&interns.types, holder_dyn).is_none(),
            "dynamic Proj::Index through struct field must disqualify flattening that field"
        );
    }

    #[test]
    fn fail_closed_on_escaping_mut_borrow_unsafe_cell_union_and_host_boundary() {
        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let unit_ty = fx.add_unit();

        let bbox_ty = fx.add_struct(
            "BBox",
            &[("min_x", f64_ty), ("max_x", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let escaped_parent = fx.add_struct(
            "EscapedParent",
            &[("bbox", bbox_ty), ("val", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_mut_parent = fx.add_ref(escaped_parent, true, PointerForm::Thin);
        let ref_mut_bbox = fx.add_ref(bbox_ty, true, PointerForm::Thin);

        let cell_bbox = fx.add_unsafe_cell(bbox_ty);
        let cell_parent = fx.add_struct(
            "CellParent",
            &[("cell", cell_bbox), ("val", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );

        let arr_in_union = fx.add_array(f64_ty, 2, false);
        let _union_ty = fx.add_union("U", &[("a", arr_in_union), ("b", f64_ty)]);

        let i32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
        );
        let arr_host = fx.add_array(i32_ty, 2, false);
        let host_struct = fx.add_struct(
            "HostStruct",
            &[("pair", arr_host)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_host_struct = fx.add_ref(host_struct, false, PointerForm::Thin);
        let host_sym = fx.interns.intern_str("js_external_fn");
        let sink_sym = fx.interns.intern_str("take_mut_bbox");
        let sink_item = ItemId {
            definition: fx.alloc_def(),
            instantiation: 404,
        };

        let f = make_func(
            4,
            vec![ref_mut_parent, ref_host_struct],
            unit_ty,
            vec![
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: bbox_ty,
                            },
                        ],
                        mutable: true,
                    },
                    Some(ref_mut_bbox),
                ),
                (
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: sink_item,
                            link_name: sink_sym,
                        },
                        args: vec![ValueId(2)],
                        semantic: CallSemantic::Ordinary,
                        track_caller: mires_object::jir::CallerLocation::None,
                    },
                    Some(unit_ty),
                ),
                (
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 7,
                                local_hash: 999,
                            },
                            symbol: host_sym,
                        },
                        args: vec![ValueId(1)],
                        semantic: CallSemantic::Ordinary,
                        track_caller: mires_object::jir::CallerLocation::None,
                    },
                    Some(unit_ty),
                ),
            ],
            None,
        );

        let interns = Arc::new(fx.interns);
        let plan = run_analyze(
            Arc::clone(&interns),
            vec![("f", false, BodySemantic::Ordinary, f)],
            None,
            None,
        );

        assert!(
            plan.struct_layout(&interns.types, escaped_parent).is_none(),
            "escaping &mut parent.bbox must disqualify flattening bbox into parent"
        );
        assert!(
            plan.struct_layout(&interns.types, cell_parent).is_none(),
            "UnsafeCell field must not be flattened"
        );
        assert!(
            plan.standalone_array(&interns.types, arr_in_union)
                .is_none(),
            "array inside Union must be disqualified"
        );
        assert!(
            plan.standalone_array(&interns.types, arr_host).is_none()
                && plan.struct_layout(&interns.types, host_struct).is_none(),
            "host/foreign boundary must disqualify both HostStruct and embedded [i32; 2]"
        );
    }

    #[test]
    fn excludes_pod_flat_and_flat_i64_array_types() {
        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let arr2_ty = fx.add_array(f64_ty, 2, false);
        let aabb_ty = fx.add_struct(
            "AABB",
            &[("lower", arr2_ty), ("upper", arr2_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let unit_ty = fx.add_unit();
        let f = make_func(5, Vec::new(), unit_ty, Vec::new(), None);

        let interns = Arc::new(fx.interns);
        let mut fi64_infos = BTreeMap::new();
        fi64_infos.insert(
            arr2_ty,
            crate::plan::flat_i64_array::FlatI64ArrayInfo {
                len: 2,
                signed: false,
                elem_ty: f64_ty,
            },
        );
        let fi64 = FlatI64ArrayPlan::from_infos(fi64_infos);

        let plan = run_analyze(
            Arc::clone(&interns),
            vec![("f", false, BodySemantic::Ordinary, f)],
            None,
            Some(&fi64),
        );

        assert!(
            plan.standalone_array(&interns.types, arr2_ty).is_none(),
            "FlatI64Array-claimed type must be excluded from FlatFieldsPlan"
        );
        assert!(
            plan.struct_layout(&interns.types, aabb_ty).is_none(),
            "struct embedding FlatI64Array-claimed array must not flatten it"
        );
    }

    #[test]
    fn fail_closed_on_value_field_store_through_and_heap_split_or_smi_fields() {
        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let u64_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            8,
        );
        let unit_ty = fx.add_unit();

        let arr2_ty = fx.add_array(f64_ty, 2, false);
        let arr3_ty = fx.add_array(f64_ty, 3, false);

        // 1. Struct where field 0 (`a`) is accessed via `OpKind::Field`, while field 1 (`b`) is not.
        let partial_field_st = fx.add_struct(
            "PartialField",
            &[("a", arr2_ty), ("b", arr3_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        // 2. Struct written whole via `OpKind::StoreThrough` on `&mut WholeStore`.
        let whole_store_st = fx.add_struct(
            "WholeStore",
            &[("pts", arr2_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_mut_whole = fx.add_ref(whole_store_st, true, PointerForm::Thin);
        // 3. Struct with a `split_i64_fields` field (must stay unflattened).
        let split_i64_st = fx.add_struct(
            "SplitI64Struct",
            &[("pts", arr2_ty), ("ts", u64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        // 4. Child struct with an `smi_u32_fields` field (must not be embedded into parent),
        //    plus a top-level struct with a Direct `smi_u32` field (still allowed to flatten `pts`).
        let smi_child = fx.add_struct(
            "SmiChild",
            &[("x", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let smi_parent = fx.add_struct(
            "SmiParent",
            &[("child", smi_child), ("y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let smi_direct_top = fx.add_struct(
            "SmiDirectTop",
            &[("pts", arr2_ty), ("tag", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );

        let f = make_func(
            6,
            vec![
                partial_field_st,
                ref_mut_whole,
                whole_store_st,
                split_i64_st,
                smi_parent,
                smi_direct_top,
            ],
            unit_ty,
            vec![
                (
                    OpKind::Field {
                        base: ValueId(0),
                        variant: None,
                        field: 0,
                    },
                    Some(arr2_ty),
                ),
                (
                    OpKind::StoreThrough {
                        ptr: ValueId(1),
                        v: ValueId(2),
                    },
                    None,
                ),
            ],
            None,
        );

        let interns = Arc::new(fx.interns);
        let mut table = BTreeMap::new();
        let mut funcs_map: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        let js_name = JsName::new("audit_extra".to_owned());
        let (item_id, sig, func) = f;
        let body = Body::Function(FnBody {
            item: item_id,
            signature: sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(Linkage::internal());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            OriginTable::empty(mires_object::jir::StrId(0)),
            Arc::clone(&interns),
        );
        table.insert(
            js_name.clone(),
            LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "audit_extra".to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            },
        );
        funcs_map.insert(js_name.clone(), Ok(func));
        live.insert(js_name);

        let heap = HeapPlan::default()
            .with_split_i64_fields(BTreeSet::from([(split_i64_st, 1)]))
            .with_smi_u32_fields(BTreeSet::from([(smi_child, 0), (smi_direct_top, 1)]));
        let plan = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &Opts::default(),
            None,
            None,
            Some(&heap),
        );

        let partial_layout = plan
            .struct_layout(&interns.types, partial_field_st)
            .expect("OpKind::Field must allow flattening both fields");
        assert!(
            matches!(partial_layout.field(0), Some(FlatStructField::FlatArray { prefix, .. }) if prefix == "a"),
            "field accessed via OpKind::Field should now flatten as FlatArray"
        );
        assert!(
            matches!(partial_layout.field(1), Some(FlatStructField::FlatArray { prefix, .. }) if prefix == "b"),
            "sibling field `b` should still flatten as FlatArray"
        );
        assert!(
            plan.struct_layout(&interns.types, whole_store_st).is_some(),
            "whole-struct StoreThrough is now supported by FlatFields overwrite lowering"
        );
        assert!(
            plan.struct_layout(&interns.types, split_i64_st).is_none(),
            "split_i64_fields struct must stay unflattened"
        );
        assert!(
            plan.struct_layout(&interns.types, smi_parent).is_none(),
            "smi_u32_fields child struct must not be embedded into parent"
        );
        assert!(
            plan.struct_layout(&interns.types, smi_direct_top).is_some(),
            "top-level struct with Direct smi_u32 field may still flatten other fields"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive positive audit test covering all 5 unlocked FlatFields patterns together"
    )]
    fn unlocks_field_set_field_store_through_dyn_index_local_sub_borrow_and_opaque_raw_ptrs() {
        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let usize_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let unit_ty = fx.add_unit();

        let arr2_ty = fx.add_array(f64_ty, 2, false);
        let aabb_ty = fx.add_struct(
            "AABB",
            &[("lower", arr2_ty), ("upper", arr2_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let bbox_ty = fx.add_struct(
            "BBox",
            &[
                ("min_x", f64_ty),
                ("min_y", f64_ty),
                ("max_x", f64_ty),
                ("max_y", f64_ty),
            ],
            NominalAbi::Rust,
            DropKind::None,
        );
        let item_ty = fx.add_struct(
            "Item",
            &[("bbox", bbox_ty), ("id", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let node_ty = fx.add_struct(
            "ParentNode",
            &[("bbox", aabb_ty), ("id", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );

        let ref_arr2 = fx.add_ref(arr2_ty, false, PointerForm::Thin);
        let ref_mut_arr2 = fx.add_ref(arr2_ty, true, PointerForm::Thin);
        let ref_mut_aabb = fx.add_ref(aabb_ty, true, PointerForm::Thin);
        let ref_mut_bbox = fx.add_ref(bbox_ty, true, PointerForm::Thin);
        let ref_item = fx.add_ref(item_ty, false, PointerForm::Thin);
        let ref_mut_item = fx.add_ref(item_ty, true, PointerForm::Thin);
        let ref_mut_node = fx.add_ref(node_ty, true, PointerForm::Thin);
        let ref_f64 = fx.add_ref(f64_ty, false, PointerForm::Slot);
        let ref_mut_f64 = fx.add_ref(f64_ty, true, PointerForm::Slot);

        // Opaque raw-pointer descriptors (`Rc::as_ptr` shape) + typed slice/raw pointers for `ParentNode`.
        let raw_const_item = fx.add_raw_ptr(item_ty, false);
        let raw_const_unit = fx.add_raw_ptr(unit_ty, false);
        let raw_mut_node = fx.add_raw_ptr(node_ty, true);
        let slice_node = fx.add_slice(node_ty);
        let raw_mut_slice_node = fx.add_raw_ptr(slice_node, true);
        let ref_mut_slice_node = fx.add_ref(slice_node, true, PointerForm::FatSlice);

        let sym_read_via_copy = fx.interns.intern_str("read_via_copy");
        let sym_write_via_move = fx.interns.intern_str("write_via_move");
        let sym_copy_nonoverlap = fx.interns.intern_str("copy_nonoverlapping");
        let sym_typed_swap = fx.interns.intern_str("typed_swap_nonoverlapping");

        // Params:
        // 0: item_val (Item)
        // 1: ref_item (&Item)
        // 2: ref_mut_item (&mut Item)
        // 3: ref_mut_node (&mut ParentNode)
        // 4: ref_arr2 (&[f64; 2])
        // 5: ref_mut_arr2 (&mut [f64; 2])
        // 6: axis (usize)
        // 7: val (f64)
        // 8: raw_mut_slice_node (*mut [ParentNode])
        // 9: len (usize)
        let f = make_func(
            10,
            vec![
                item_ty,
                ref_item,
                ref_mut_item,
                ref_mut_node,
                ref_arr2,
                ref_mut_arr2,
                usize_ty,
                f64_ty,
                raw_mut_slice_node,
                usize_ty,
            ],
            f64_ty,
            vec![
                // 10: OpKind::Field on flattened `Item.bbox`
                (
                    OpKind::Field {
                        base: ValueId(0),
                        variant: None,
                        field: 0,
                    },
                    Some(bbox_ty),
                ),
                // 11: OpKind::SetField on flattened `Item.bbox`
                (
                    OpKind::SetField {
                        base: ValueId(0),
                        variant: None,
                        field: 0,
                        v: ValueId(10),
                    },
                    None,
                ),
                // 12: OpKind::StoreThrough on `&mut Item`
                (
                    OpKind::StoreThrough {
                        ptr: ValueId(2),
                        v: ValueId(0),
                    },
                    None,
                ),
                // 13: Guaranteed-inline dynamic `Proj::Index` read on standalone `[f64; 2]`
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(4)),
                        path: vec![Proj::Deref, Proj::Index(ValueId(6))],
                        mutable: false,
                    },
                    Some(ref_f64),
                ),
                // 14: Deref consuming 13
                (OpKind::Deref(ValueId(11)), Some(f64_ty)),
                // 15: Guaranteed-inline dynamic `Proj::Index` write on standalone `[f64; 2]`
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(5)),
                        path: vec![Proj::Deref, Proj::Index(ValueId(6))],
                        mutable: true,
                    },
                    Some(ref_mut_f64),
                ),
                // StoreThrough consuming 13
                (
                    OpKind::StoreThrough {
                        ptr: ValueId(13),
                        v: ValueId(7),
                    },
                    None,
                ),
                // 14: Multi-use local `BorrowView` ending on embedded `item.bbox`
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: bbox_ty,
                            },
                        ],
                        mutable: true,
                    },
                    Some(ref_mut_bbox),
                ),
                // 15: First use of 14 -> `&mut b.min_x`
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(14)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: f64_ty,
                            },
                        ],
                        mutable: true,
                    },
                    Some(ref_mut_f64),
                ),
                (
                    OpKind::StoreThrough {
                        ptr: ValueId(15),
                        v: ValueId(7),
                    },
                    None,
                ),
                // 16: Second use of 14 -> `&mut b.max_x`
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(14)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 2,
                                ty: f64_ty,
                            },
                        ],
                        mutable: true,
                    },
                    Some(ref_mut_f64),
                ),
                (
                    OpKind::StoreThrough {
                        ptr: ValueId(16),
                        v: ValueId(12),
                    },
                    None,
                ),
                // 17: Nested multi-use local `BorrowView` on `parent_node.bbox` -> `.lower` -> `[axis]`
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(3)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: aabb_ty,
                            },
                        ],
                        mutable: true,
                    },
                    Some(ref_mut_aabb),
                ),
                // 18: `&mut aabb.lower` (nested local FlatFieldsSub borrow!)
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(17)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: arr2_ty,
                            },
                        ],
                        mutable: true,
                    },
                    Some(ref_mut_arr2),
                ),
                // 19: Guaranteed-inline dynamic index on `lo[axis]`
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(18)),
                        path: vec![Proj::Deref, Proj::Index(ValueId(6))],
                        mutable: true,
                    },
                    Some(ref_mut_f64),
                ),
                (
                    OpKind::StoreThrough {
                        ptr: ValueId(19),
                        v: ValueId(7),
                    },
                    None,
                ),
                // 20: Opaque `&Item -> *const Item -> *const ()` + `addr` (`PointerExposeProvenance`)
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: ref_item,
                        to: raw_const_item,
                    },
                    Some(raw_const_item),
                ),
                // 21: `*const Item -> *const ()`
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(20),
                        from: raw_const_item,
                        to: raw_const_unit,
                    },
                    Some(raw_const_unit),
                ),
                // 22: `*const Item as usize`
                (
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(20),
                        from: raw_const_item,
                        to: usize_ty,
                    },
                    Some(usize_ty),
                ),
                // 23: Typed `*mut [ParentNode] -> *mut ParentNode` (`slice.as_mut_ptr()`)
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(8),
                        from: raw_mut_slice_node,
                        to: raw_mut_node,
                    },
                    Some(raw_mut_node),
                ),
                // 24: `BinaryOp::Offset` on `*mut ParentNode`
                (
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(23),
                        r: ValueId(6),
                        ty: raw_mut_node,
                    },
                    Some(raw_mut_node),
                ),
                // 25: `SliceView` (`*mut ParentNode -> &mut [ParentNode]`)
                (
                    OpKind::SliceView {
                        ptr: ValueId(23),
                        len: ValueId(9),
                    },
                    Some(ref_mut_slice_node),
                ),
                // 26: Typed whole-element `read_via_copy` / `write_via_move` / `copy_nonoverlapping` / `typed_swap_nonoverlapping`
                (
                    OpKind::Intrinsic {
                        name: sym_read_via_copy,
                        types: vec![node_ty],
                        args: vec![ValueId(23)],
                        fallback: None,
                        track_caller: mires_object::jir::CallerLocation::None,
                    },
                    Some(node_ty),
                ),
                (
                    OpKind::Intrinsic {
                        name: sym_write_via_move,
                        types: vec![node_ty],
                        args: vec![ValueId(24), ValueId(26)],
                        fallback: None,
                        track_caller: mires_object::jir::CallerLocation::None,
                    },
                    Some(unit_ty),
                ),
                (
                    OpKind::Intrinsic {
                        name: sym_copy_nonoverlap,
                        types: vec![node_ty],
                        args: vec![ValueId(23), ValueId(24), ValueId(9)],
                        fallback: None,
                        track_caller: mires_object::jir::CallerLocation::None,
                    },
                    Some(unit_ty),
                ),
                (
                    OpKind::Intrinsic {
                        name: sym_typed_swap,
                        types: vec![node_ty],
                        args: vec![ValueId(23), ValueId(24)],
                        fallback: None,
                        track_caller: mires_object::jir::CallerLocation::None,
                    },
                    Some(unit_ty),
                ),
            ],
            Some(ValueId(12)),
        );

        let interns = Arc::new(fx.interns);
        let plan = run_analyze(
            Arc::clone(&interns),
            vec![("work", false, BodySemantic::Ordinary, f)],
            None,
            None,
        );

        assert!(
            plan.standalone_array(&interns.types, arr2_ty).is_some(),
            "[f64; 2] with inline dynamic Proj::Index must remain StandaloneArray"
        );
        assert!(
            plan.struct_layout(&interns.types, aabb_ty).is_some(),
            "AABB must commit as FlattenedStruct"
        );
        let item_layout = plan
            .struct_layout(&interns.types, item_ty)
            .expect("Item with Field/SetField/StoreThrough/local BorrowView/opaque *const Item must flatten");
        assert_eq!(
            item_layout
                .all_leaf_keys()
                .into_iter()
                .map(|(k, _)| k)
                .collect::<Vec<_>>(),
            vec!["bbox$min_x", "bbox$min_y", "bbox$max_x", "bbox$max_y", "id"]
        );
        let node_layout = plan
            .struct_layout(&interns.types, node_ty)
            .expect("ParentNode with nested local BorrowView, inline dyn Index, and typed *mut ParentNode ops must flatten");
        assert_eq!(
            node_layout
                .all_leaf_keys()
                .into_iter()
                .map(|(k, _)| k)
                .collect::<Vec<_>>(),
            vec![
                "bbox$lower$0",
                "bbox$lower$1",
                "bbox$upper$0",
                "bbox$upper$1",
                "id"
            ]
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive negative fail-closed audit test for layout-observing raw pointers and escaping borrows"
    )]
    fn fail_closed_on_layout_observing_raw_ptrs_and_escaping_sub_or_dyn_index_borrows() {
        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let u8_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        );
        let usize_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let unit_ty = fx.add_unit();

        let arr2_raw = fx.add_array(f64_ty, 2, false);
        let arr2_aabb = fx.add_array(f64_ty, 2, false);
        let arr2_esc = fx.add_array(f64_ty, 2, false);
        let bbox_ty = fx.add_struct(
            "BBoxNeg",
            &[("min_x", f64_ty), ("max_x", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );

        // 1. `*const ByteCastStruct -> *const u8` must disqualify `ByteCastStruct`.
        let byte_cast_st = fx.add_struct(
            "ByteCastStruct",
            &[("bbox", bbox_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        // 2. `*const () -> *const FromErasedStruct` must disqualify `FromErasedStruct`.
        let from_erased_st = fx.add_struct(
            "FromErasedStruct",
            &[("bbox", bbox_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        // 3. `write_bytes` on `WriteBytesStruct` must disqualify `WriteBytesStruct`.
        let write_bytes_st = fx.add_struct(
            "WriteBytesStruct",
            &[("bbox", bbox_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        // 4. `RawView` projecting into `RawFieldParent.bbox` must disqualify flattening `bbox`.
        let raw_field_parent = fx.add_struct(
            "RawFieldParent",
            &[("bbox", bbox_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        // 5. Escaping reborrow `&mut *(&mut parent.bbox)` passed to call must disqualify flattening `bbox`.
        let esc_reborrow_parent = fx.add_struct(
            "EscReborrowParent",
            &[("bbox", bbox_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        // 6. Leaf inside local `&parent.bbox` cast to `*const f64` must disqualify flattening `bbox`.
        let leaf_cast_parent = fx.add_struct(
            "LeafCastParent",
            &[("bbox", bbox_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        // 7. Escaping dynamic index `&parent.pts[i]` passed to call must disqualify both `arr2_esc` and `EscDynParent`.
        let esc_dyn_parent = fx.add_struct(
            "EscDynParent",
            &[("pts", arr2_esc)],
            NominalAbi::Rust,
            DropKind::None,
        );
        // 8. Raw pointer `*mut [f64; 2]` disqualifies `arr2_raw` as StandaloneArray, while `AabbWithRawArr`
        //    embedding `arr2_aabb` (distinct type) stays flattened, AND even a struct embedding `arr2_raw`
        //    still embeds `arr2_raw` as `FlatArray` because `disq_standalone_arr` doesn't block embedding!
        let aabb_embed_raw_arr = fx.add_struct(
            "AabbEmbedRawArr",
            &[("lower", arr2_raw), ("upper", arr2_aabb)],
            NominalAbi::Rust,
            DropKind::None,
        );
        // 9. Offset-0 prefix recovery (`*const PrefixHolder -> *const () -> *const PrefixChild`)
        //    must disqualify embedding `PrefixChild` inside `PrefixHolder` (protecting `__rt.note_prefix`).
        let prefix_child = fx.add_struct(
            "PrefixChild",
            &[("a", f64_ty), ("b", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let prefix_holder = fx.add_struct(
            "PrefixHolder",
            &[("child", prefix_child), ("z", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let raw_prefix_holder = fx.add_raw_ptr(prefix_holder, false);
        let raw_prefix_child = fx.add_raw_ptr(prefix_child, false);

        let raw_byte_cast = fx.add_raw_ptr(byte_cast_st, false);
        let raw_u8 = fx.add_raw_ptr(u8_ty, false);
        let raw_unit = fx.add_raw_ptr(unit_ty, false);
        let raw_from_erased = fx.add_raw_ptr(from_erased_st, false);
        let raw_write_bytes = fx.add_raw_ptr(write_bytes_st, true);
        let ref_raw_field_parent = fx.add_ref(raw_field_parent, false, PointerForm::Thin);
        let raw_bbox = fx.add_raw_ptr(bbox_ty, false);
        let ref_mut_esc_reborrow = fx.add_ref(esc_reborrow_parent, true, PointerForm::Thin);
        let ref_mut_bbox = fx.add_ref(bbox_ty, true, PointerForm::Thin);
        let ref_leaf_cast_parent = fx.add_ref(leaf_cast_parent, false, PointerForm::Thin);
        let ref_bbox = fx.add_ref(bbox_ty, false, PointerForm::Thin);
        let ref_f64 = fx.add_ref(f64_ty, false, PointerForm::Slot);
        let raw_f64 = fx.add_raw_ptr(f64_ty, false);
        let ref_esc_dyn_parent = fx.add_ref(esc_dyn_parent, false, PointerForm::Thin);
        let raw_arr2_raw = fx.add_raw_ptr(arr2_raw, true);

        let sym_write_bytes = fx.interns.intern_str("write_bytes");
        let sink_sym = fx.interns.intern_str("sink");
        let sink_item = ItemId {
            definition: fx.alloc_def(),
            instantiation: 505,
        };

        // Params:
        // 0: raw_byte_cast
        // 1: raw_unit
        // 2: raw_write_bytes
        // 3: u8_val
        // 4: usize_val
        // 5: ref_raw_field_parent
        // 6: ref_mut_esc_reborrow
        // 7: ref_leaf_cast_parent
        // 8: ref_esc_dyn_parent
        // 9: raw_arr2_raw
        // 10: aabb_embed_raw_arr
        let f = make_func(
            11,
            vec![
                raw_byte_cast,
                raw_unit,
                raw_write_bytes,
                u8_ty,
                usize_ty,
                ref_raw_field_parent,
                ref_mut_esc_reborrow,
                ref_leaf_cast_parent,
                ref_esc_dyn_parent,
                raw_arr2_raw,
                aabb_embed_raw_arr,
                raw_prefix_holder,
            ],
            unit_ty,
            vec![
                // 11: `*const ByteCastStruct -> *const u8`
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: raw_byte_cast,
                        to: raw_u8,
                    },
                    Some(raw_u8),
                ),
                // 12: `*const () -> *const FromErasedStruct`
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: raw_unit,
                        to: raw_from_erased,
                    },
                    Some(raw_from_erased),
                ),
                // 13: `write_bytes` on `WriteBytesStruct`
                (
                    OpKind::Intrinsic {
                        name: sym_write_bytes,
                        types: vec![write_bytes_st],
                        args: vec![ValueId(2), ValueId(3), ValueId(4)],
                        fallback: None,
                        track_caller: mires_object::jir::CallerLocation::None,
                    },
                    Some(unit_ty),
                ),
                // 14: `RawView` into `RawFieldParent.bbox`
                (
                    OpKind::RawView {
                        root: Root::Value(ValueId(5)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: bbox_ty,
                            },
                        ],
                        mutable: false,
                    },
                    Some(raw_bbox),
                ),
                // 16: `b = &mut esc_reborrow_parent.bbox`, 17: `b2 = &mut *b`, 18: `sink(b2)`
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(6)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: bbox_ty,
                            },
                        ],
                        mutable: true,
                    },
                    Some(ref_mut_bbox),
                ),
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(16)),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    Some(ref_mut_bbox),
                ),
                (
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: sink_item,
                            link_name: sink_sym,
                        },
                        args: vec![ValueId(17)],
                        semantic: CallSemantic::Ordinary,
                        track_caller: mires_object::jir::CallerLocation::None,
                    },
                    Some(unit_ty),
                ),
                // 19: `b = &leaf_cast_parent.bbox`, 20: `px = &b.min_x`, 21: `px as *const f64`
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(7)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: bbox_ty,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ref_bbox),
                ),
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(19)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: f64_ty,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ref_f64),
                ),
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(20),
                        from: ref_f64,
                        to: raw_f64,
                    },
                    Some(raw_f64),
                ),
                // 22: Escaping dynamic index `&esc_dyn_parent.pts[i]` passed to `sink`
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(8)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: arr2_esc,
                            },
                            Proj::Index(ValueId(4)),
                        ],
                        mutable: false,
                    },
                    Some(ref_f64),
                ),
                (
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: sink_item,
                            link_name: sink_sym,
                        },
                        args: vec![ValueId(22)],
                        semantic: CallSemantic::Ordinary,
                        track_caller: mires_object::jir::CallerLocation::None,
                    },
                    Some(unit_ty),
                ),
                // 24: `Offset` on `*mut [f64; 2]` disqualifies `arr2_raw` as StandaloneArray
                (
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(9),
                        r: ValueId(4),
                        ty: raw_arr2_raw,
                    },
                    Some(raw_arr2_raw),
                ),
                // 25: `*const PrefixHolder -> *const ()`, 26: `*const () -> *const PrefixChild`
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(11),
                        from: raw_prefix_holder,
                        to: raw_unit,
                    },
                    Some(raw_unit),
                ),
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(25),
                        from: raw_unit,
                        to: raw_prefix_child,
                    },
                    Some(raw_prefix_child),
                ),
            ],
            None,
        );

        let interns = Arc::new(fx.interns);
        let plan = run_analyze(
            Arc::clone(&interns),
            vec![("neg", false, BodySemantic::Ordinary, f)],
            None,
            None,
        );

        assert!(
            plan.struct_layout(&interns.types, byte_cast_st).is_none(),
            "*const Struct -> *const u8 must fail closed"
        );
        assert!(
            plan.struct_layout(&interns.types, from_erased_st).is_none(),
            "*const () -> *const Struct must fail closed"
        );
        assert!(
            plan.struct_layout(&interns.types, write_bytes_st).is_none(),
            "write_bytes on Struct must fail closed"
        );
        assert!(
            plan.struct_layout(&interns.types, raw_field_parent)
                .is_none(),
            "RawView projecting into embedded field must fail closed"
        );
        assert!(
            plan.struct_layout(&interns.types, esc_reborrow_parent)
                .is_none(),
            "escaping reborrow &mut *(&mut parent.bbox) must fail closed"
        );
        assert!(
            plan.struct_layout(&interns.types, leaf_cast_parent)
                .is_none(),
            "PtrToPtr cast on leaf of local FlatFieldsSub borrow must fail closed"
        );
        assert!(
            plan.standalone_array(&interns.types, arr2_esc).is_none()
                && plan.struct_layout(&interns.types, esc_dyn_parent).is_none(),
            "escaping dynamic Proj::Index borrow must fail closed"
        );
        assert!(
            plan.standalone_array(&interns.types, arr2_raw).is_none(),
            "raw pointer Offset on *mut [f64; 2] must disqualify StandaloneArray"
        );
        assert!(
            plan.struct_layout(&interns.types, aabb_embed_raw_arr)
                .is_some(),
            "disqualifying StandaloneArray on raw pointer must not prevent embedding [f64; 2] into AABB"
        );
        assert!(
            plan.struct_layout(&interns.types, prefix_holder).is_none(),
            "*const () -> *const PrefixChild recovery must prevent embedding PrefixChild into PrefixHolder"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies by-value Union/UnsafeCell scoping, DropGlue::None skip, and materialized shared borrows across rbush/rstar shapes"
    )]
    fn unlocks_rbush_and_rstar_patterns_by_value_union_noop_drop_and_materialized_shared_borrow() {
        use crate::analysis::heap::addr_free::AddrFreeRefParams;
        use mires_jir_ssa::repr::BlockTarget;

        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let i32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
        );
        let usize_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let bool_ty = fx.add_scalar(TypeKind::Bool, 1);
        let unit_ty = fx.add_unit();

        // rbush shape: BBox + Item { bbox: BBox, id: i32 } + MaybeUninit<Rc<Item>> (by-pointer!)
        let bbox_ty = fx.add_struct(
            "BBox",
            &[("min_x", f64_ty), ("min_y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let item_ty = fx.add_struct(
            "Item",
            &[("bbox", bbox_ty), ("id", i32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_bbox = fx.add_ref(bbox_ty, false, PointerForm::Thin);
        let ref_item = fx.add_ref(item_ty, false, PointerForm::Thin);
        let raw_item = fx.add_raw_ptr(item_ty, false);
        // Simulate Rc<Item> carrying `*const Item` field and generic `args: vec![item_ty]`.
        let rc_item = fx.alloc_ty();
        let rc_def = fx.alloc_def();
        let s_rc = fx.interns.intern_str("Rc");
        let s_ptr = fx.interns.intern_str("ptr");
        fx.interns.types.insert(TypeDescriptor {
            id: rc_item,
            kind: TypeKind::Adt {
                def: rc_def,
                args: vec![item_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_ptr),
                        ty: raw_item,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(rc_item),
            name: Some(s_rc),
        });
        let _maybe_uninit_rc_item = fx.add_union(
            "MaybeUninitRcItem",
            &[("uninit", unit_ty), ("value", rc_item)],
        );

        // rstar shape: [f64; 2] + AABB { lower, upper } + ParentNode { envelope: AABB } +
        // SmallVec-style Union holding `[&ParentNode; 4]` (by-reference, NOT by-value!).
        let arr2_ty = fx.add_array(f64_ty, 2, false);
        let ref_arr2 = fx.add_ref(arr2_ty, false, PointerForm::Thin);
        let ref_f64 = fx.add_ref(f64_ty, false, PointerForm::Slot);
        let aabb_ty = fx.add_struct(
            "AABB",
            &[("lower", arr2_ty), ("upper", arr2_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let parent_node_ty = fx.add_struct(
            "ParentNode",
            &[("envelope", aabb_ty), ("count", i32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_parent_node = fx.add_ref(parent_node_ty, false, PointerForm::Thin);
        let ref_aabb = fx.add_ref(aabb_ty, false, PointerForm::Thin);
        let smallvec_inline = fx.add_array(ref_parent_node, 4, false);
        let raw_ref_parent = fx.add_raw_ptr(ref_parent_node, true);
        let _smallvec_union = fx.add_union(
            "SmallVecData",
            &[("inline", smallvec_inline), ("heap", raw_ref_parent)],
        );
        // UnsafeCell<&ParentNode> must NOT poison ParentNode / AABB / [f64; 2].
        let _cell_ref_parent = fx.add_unsafe_cell(ref_parent_node);

        // Control victims: by-value MaybeUninit<UninitVictim> and UnsafeCell<CellVictim> MUST
        // STILL fail closed!
        let uninit_victim = fx.add_struct(
            "UninitVictim",
            &[("bbox", bbox_ty), ("x", i32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let _maybe_uninit_victim = fx.add_union(
            "MaybeUninitVictim",
            &[("uninit", unit_ty), ("value", uninit_victim)],
        );
        let cell_victim = fx.add_struct(
            "CellVictim",
            &[("bbox", bbox_ty), ("x", i32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let _cell_by_val = fx.add_unsafe_cell(cell_victim);

        // Closure tuple `[&[f64; 2]]` capturing `&aabb.lower` (address-free `[f64; 2]`).
        let clos_ty = fx.alloc_ty();
        let clos_def = fx.alloc_def();
        fx.interns.types.insert(TypeDescriptor {
            id: clos_ty,
            kind: TypeKind::Closure {
                def: clos_def,
                upvars: vec![ref_arr2],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(clos_ty)
            },
            name: None,
        });

        let intersects_link = fx.interns.intern_str("bbox_intersects");
        let intersects_item = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 901,
            },
            instantiation: 0,
        };
        let nth_link = fx.interns.intern_str("point_nth");
        let nth_item = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 902,
            },
            instantiation: 0,
        };

        // Function 1: `bbox_intersects(a: &BBox, b: &BBox) -> bool` (read-only).
        let fn_intersects = make_func(
            901,
            vec![ref_bbox, ref_bbox],
            bool_ty,
            vec![
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: f64_ty,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ref_f64),
                ),
                (OpKind::Deref(ValueId(2)), Some(f64_ty)),
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(1)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: f64_ty,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ref_f64),
                ),
                (OpKind::Deref(ValueId(4)), Some(f64_ty)),
                (
                    OpKind::Binary {
                        op: BinaryOp::Le,
                        l: ValueId(3),
                        r: ValueId(5),
                        ty: f64_ty,
                    },
                    Some(bool_ty),
                ),
            ],
            Some(ValueId(6)),
        );

        // Function 2: `point_nth(p: &[f64; 2], axis: usize) -> f64` (`p[axis]` inline dyn index).
        let fn_nth = make_func(
            902,
            vec![ref_arr2, usize_ty],
            f64_ty,
            vec![
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                        mutable: false,
                    },
                    Some(ref_f64),
                ),
                (OpKind::Deref(ValueId(2)), Some(f64_ty)),
            ],
            Some(ValueId(3)),
        );

        // Function 3: CFG with `Goto` join block (rbush `Children::bbox`) + `DropGlue::None` on
        // embedded `item.bbox` + non-inlined `bbox_intersects(&item.bbox, other)` + nested
        // `&parent.envelope` -> `&(*r).lower` captured in closure and passed to `point_nth`.
        let driver_item = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 903,
            },
            instantiation: 0,
        };
        let driver_sig = Signature {
            arguments: vec![bool_ty, ref_item, ref_bbox, ref_parent_node, usize_ty],
            result: f64_ty,
            abi: AbiSignature::default(),
        };
        let mut values = IndexVec::new();
        let v_flag = values.push(ValueDef {
            ty: bool_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_item = values.push(ValueDef {
            ty: ref_item,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_other_bbox = values.push(ValueDef {
            ty: ref_bbox,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_parent = values.push(ValueDef {
            ty: ref_parent_node,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_axis = values.push(ValueDef {
            ty: usize_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_item_bbox_join = values.push(ValueDef {
            ty: ref_bbox,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_joined_bbox = values.push(ValueDef {
            ty: ref_bbox,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_joined_x_ref = values.push(ValueDef {
            ty: ref_f64,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_joined_x = values.push(ValueDef {
            ty: f64_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_item_bbox_call = values.push(ValueDef {
            ty: ref_bbox,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_hit = values.push(ValueDef {
            ty: bool_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_env_ref = values.push(ValueDef {
            ty: ref_aabb,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_lower_ref = values.push(ValueDef {
            ty: ref_arr2,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_lower_clos_ref = values.push(ValueDef {
            ty: ref_arr2,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_clos = values.push(ValueDef {
            ty: clos_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_coord = values.push(ValueDef {
            ty: f64_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let v_sum = values.push(ValueDef {
            ty: f64_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        let mut blocks = IndexVec::new();
        let bb0 = RBlockId(0);
        let bb1 = RBlockId(1);
        let bb2 = RBlockId(2);
        let bb_join = RBlockId(3);
        let _ = bb0;
        // bb0: Switch on flag -> bb1 (item.bbox) or bb2 (other_bbox)
        blocks.push(RBlock {
            params: vec![v_flag, v_item, v_other_bbox, v_parent, v_axis],
            plain_ops: vec![Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Drop {
                    root: Root::Value(v_item),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: bbox_ty,
                        },
                    ],
                    glue: DropGlue::None,
                },
            }],
            term: RTerm::Switch {
                scrut: v_flag,
                scrut_ty: bool_ty,
                cases: vec![mires_jir_ssa::repr::SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: bb1,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: bb2,
                    args: Vec::new(),
                },
            },
        });
        // bb1: &item.bbox -> Goto bb_join(&item.bbox)
        blocks.push(RBlock {
            params: Vec::new(),
            plain_ops: vec![Op {
                result: Some(v_item_bbox_join),
                origin: OriginId(0),
                kind: OpKind::BorrowView {
                    root: Root::Value(v_item),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: bbox_ty,
                        },
                    ],
                    mutable: false,
                },
            }],
            term: RTerm::Goto(BlockTarget {
                block: bb_join,
                args: vec![v_item_bbox_join],
            }),
        });
        // bb2: Goto bb_join(other_bbox)
        blocks.push(RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Goto(BlockTarget {
                block: bb_join,
                args: vec![v_other_bbox],
            }),
        });
        // bb_join(v_joined_bbox): read min_x + call bbox_intersects(&item.bbox, other) +
        // nested &parent.envelope -> &(*env).lower into point_nth & closure capture!
        blocks.push(RBlock {
            params: vec![v_joined_bbox],
            plain_ops: vec![
                Op {
                    result: Some(v_joined_x_ref),
                    origin: OriginId(0),
                    kind: OpKind::BorrowView {
                        root: Root::Value(v_joined_bbox),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: f64_ty,
                            },
                        ],
                        mutable: false,
                    },
                },
                Op {
                    result: Some(v_joined_x),
                    origin: OriginId(0),
                    kind: OpKind::Deref(v_joined_x_ref),
                },
                Op {
                    result: Some(v_item_bbox_call),
                    origin: OriginId(0),
                    kind: OpKind::BorrowView {
                        root: Root::Value(v_item),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: bbox_ty,
                            },
                        ],
                        mutable: false,
                    },
                },
                Op {
                    result: Some(v_hit),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: intersects_item,
                            link_name: intersects_link,
                        },
                        args: vec![v_item_bbox_call, v_other_bbox],
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
                Op {
                    result: Some(v_env_ref),
                    origin: OriginId(0),
                    kind: OpKind::BorrowView {
                        root: Root::Value(v_parent),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: aabb_ty,
                            },
                        ],
                        mutable: false,
                    },
                },
                Op {
                    result: Some(v_lower_ref),
                    origin: OriginId(0),
                    kind: OpKind::BorrowView {
                        root: Root::Value(v_env_ref),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: arr2_ty,
                            },
                        ],
                        mutable: false,
                    },
                },
                Op {
                    result: Some(v_coord),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: nth_item,
                            link_name: nth_link,
                        },
                        args: vec![v_lower_ref, v_axis],
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
                Op {
                    result: Some(v_lower_clos_ref),
                    origin: OriginId(0),
                    kind: OpKind::BorrowView {
                        root: Root::Value(v_env_ref),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: arr2_ty,
                            },
                        ],
                        mutable: false,
                    },
                },
                Op {
                    result: Some(v_clos),
                    origin: OriginId(0),
                    kind: OpKind::Aggregate {
                        ty: clos_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![v_lower_clos_ref],
                    },
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Drop {
                        root: Root::Value(v_clos),
                        path: Vec::new(),
                        glue: DropGlue::None,
                    },
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Drop {
                        root: Root::Value(v_hit),
                        path: Vec::new(),
                        glue: DropGlue::None,
                    },
                },
                Op {
                    result: Some(v_sum),
                    origin: OriginId(0),
                    kind: OpKind::Binary {
                        op: BinaryOp::Add,
                        l: v_joined_x,
                        r: v_coord,
                        ty: f64_ty,
                    },
                },
            ],
            term: RTerm::Return(Some(v_sum)),
        });
        let driver_func = Func {
            item: driver_item,
            sig: driver_sig.clone(),
            values,
            cells: IndexVec::new(),
            blocks,
        };

        let interns = Arc::new(fx.interns);
        let mut af = AddrFreeRefParams::default();
        af.no_addr_no_ret
            .insert(JsName::new("bbox_intersects".to_owned()), 0b11);
        af.no_addr_no_ret
            .insert(JsName::new("point_nth".to_owned()), 0b1);
        let heap = HeapPlan::default()
            .with_no_boxes()
            .with_addr_free_ref_params(af.into());

        let entries: Vec<TestFnEntry<'_>> = vec![
            (
                "bbox_intersects",
                false,
                BodySemantic::Ordinary,
                fn_intersects,
            ),
            ("point_nth", false, BodySemantic::Ordinary, fn_nth),
            (
                "driver",
                false,
                BodySemantic::Ordinary,
                (driver_item, driver_sig, driver_func),
            ),
        ];
        let mut table = BTreeMap::new();
        let mut funcs_map: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        for (name, _, semantic, (item_id, sig, func)) in entries {
            let js_name = JsName::new(name.to_owned());
            let body = Body::Function(FnBody {
                item: item_id,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic,
            });
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
                .with_kind(ItemKind::Fn)
                .with_linkage(Linkage::internal());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                OriginTable::empty(mires_object::jir::StrId(0)),
                Arc::clone(&interns),
            );
            table.insert(
                js_name.clone(),
                LinkItem {
                    name: js_name.clone(),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: name.to_owned(),
                    crate_name: "test".to_owned(),
                    synthesized: None,
                    map: ItemMap::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir,
                },
            );
            funcs_map.insert(js_name.clone(), Ok(func));
            live.insert(js_name);
        }
        let opts = Opts::default().with_optimized();
        let plan = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &opts,
            None,
            None,
            Some(&heap),
        );

        assert!(
            plan.struct_layout(&interns.types, item_ty).is_some(),
            "rbush-style Item (MaybeUninit<Rc<Item>>, DropGlue::None, Goto join, NoAddrNoRet call) must flatten BBox"
        );
        assert!(
            plan.standalone_array(&interns.types, arr2_ty).is_some(),
            "rstar-style [f64; 2] with SmallVec Union<[&ParentNode; 4]> and Point::nth must commit StandaloneArray"
        );
        assert!(
            plan.struct_layout(&interns.types, aabb_ty).is_some(),
            "rstar-style AABB<[f64; 2]> must commit FlattenedStruct"
        );
        assert!(
            plan.struct_layout(&interns.types, parent_node_ty).is_some(),
            "rstar-style ParentNode with nested materialized &env.lower must commit FlattenedStruct"
        );
        assert!(
            plan.struct_layout(&interns.types, uninit_victim).is_none(),
            "by-value MaybeUninit<UninitVictim> must STILL fail closed"
        );
        assert!(
            plan.struct_layout(&interns.types, cell_victim).is_none(),
            "by-value UnsafeCell<CellVictim> must STILL fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies every fail-closed soundness gate on materialized shared sub-borrows"
    )]
    fn fail_closed_on_addr_observed_mixed_deref_multi_call_and_mut_materialized_sub_borrows() {
        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let usize_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let unit_ty = fx.add_unit();

        // Case 1: `BBoxAddr` has `&BBoxAddr as *const BBoxAddr as usize` elsewhere -> escaping
        // shared borrow of `ParentAddr.bbox` MUST fail closed.
        let bbox_addr = fx.add_struct(
            "BBoxAddr",
            &[("min_x", f64_ty), ("min_y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let parent_addr = fx.add_struct(
            "ParentAddr",
            &[("bbox", bbox_addr), ("pad", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_bbox_addr = fx.add_ref(bbox_addr, false, PointerForm::Thin);
        let raw_bbox_addr = fx.add_raw_ptr(bbox_addr, false);
        let ref_parent_addr = fx.add_ref(parent_addr, false, PointerForm::Thin);

        // Case 2: `BBoxFieldAddr` has `(&b.min_x as *const f64) as usize` elsewhere -> escaping
        // shared borrow of `ParentFieldAddr.bbox` MUST fail closed (`sub_ref_origins`).
        let bbox_faddr = fx.add_struct(
            "BBoxFieldAddr",
            &[("min_x", f64_ty), ("min_y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let parent_faddr = fx.add_struct(
            "ParentFieldAddr",
            &[("bbox", bbox_faddr), ("pad", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_bbox_faddr = fx.add_ref(bbox_faddr, false, PointerForm::Thin);
        let ref_f64 = fx.add_ref(f64_ty, false, PointerForm::Slot);
        let ref_parent_faddr = fx.add_ref(parent_faddr, false, PointerForm::Thin);

        // Case 3: Mixed local Deref + escaping Call on the SAME shared borrow (`walk.rs` guard).
        let bbox_mixed = fx.add_struct(
            "BBoxMixed",
            &[("min_x", f64_ty), ("min_y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let parent_mixed = fx.add_struct(
            "ParentMixed",
            &[("bbox", bbox_mixed), ("pad", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_bbox_mixed = fx.add_ref(bbox_mixed, false, PointerForm::Thin);
        let ref_parent_mixed = fx.add_ref(parent_mixed, false, PointerForm::Thin);

        // Case 4: Two direct Call uses of the SAME shared borrow (Phase-C `abi_flat` immunity).
        let bbox_multi = fx.add_struct(
            "BBoxMulti",
            &[("min_x", f64_ty), ("min_y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let parent_multi = fx.add_struct(
            "ParentMulti",
            &[("bbox", bbox_multi), ("pad", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_bbox_multi = fx.add_ref(bbox_multi, false, PointerForm::Thin);
        let ref_parent_multi = fx.add_ref(parent_multi, false, PointerForm::Thin);

        // Case 5: Escaping mutable `&mut parent.bbox` call MUST fail closed.
        let bbox_mut = fx.add_struct(
            "BBoxMut",
            &[("min_x", f64_ty), ("min_y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let parent_mut = fx.add_struct(
            "ParentMut",
            &[("bbox", bbox_mut), ("pad", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let mut_bbox_mut = fx.add_ref(bbox_mut, true, PointerForm::Thin);
        let mut_parent_mut = fx.add_ref(parent_mut, true, PointerForm::Thin);

        let sink_link = fx.interns.intern_str("sink_fn");
        let sink_item = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 950,
            },
            instantiation: 0,
        };
        let sink_link2 = fx.interns.intern_str("sink_fn2");
        let sink_item2 = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 951,
            },
            instantiation: 0,
        };

        let f_neg = make_func(
            952,
            vec![
                ref_parent_addr,
                ref_bbox_addr,
                ref_parent_faddr,
                ref_bbox_faddr,
                ref_parent_mixed,
                ref_parent_multi,
                mut_parent_mut,
            ],
            unit_ty,
            vec![
                // 7: &parent_addr.bbox -> Call(sink_fn)
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: bbox_addr,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ref_bbox_addr),
                ),
                (
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: sink_item,
                            link_name: sink_link,
                        },
                        args: vec![ValueId(7)],
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    None,
                ),
                // 8: observe addr of BBoxAddr (`&BBoxAddr as *const BBoxAddr as usize`)
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: ref_bbox_addr,
                        to: raw_bbox_addr,
                    },
                    Some(raw_bbox_addr),
                ),
                (
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(8),
                        from: raw_bbox_addr,
                        to: usize_ty,
                    },
                    Some(usize_ty),
                ),
                // 10: &parent_faddr.bbox -> Call(sink_fn)
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: bbox_faddr,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ref_bbox_faddr),
                ),
                (
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: sink_item,
                            link_name: sink_link,
                        },
                        args: vec![ValueId(10)],
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    None,
                ),
                // 11: &b_faddr.min_x -> PointerExposeProvenance (observes field address of BBoxFieldAddr!)
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(3)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: f64_ty,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ref_f64),
                ),
                (
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(11),
                        from: ref_f64,
                        to: usize_ty,
                    },
                    Some(usize_ty),
                ),
                // 13: mixed local Deref + escaping Call on SAME &parent_mixed.bbox
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(4)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: bbox_mixed,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ref_bbox_mixed),
                ),
                (OpKind::Deref(ValueId(13)), Some(bbox_mixed)),
                (
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: sink_item,
                            link_name: sink_link,
                        },
                        args: vec![ValueId(13)],
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    None,
                ),
                // 15: two direct Call uses on SAME &parent_multi.bbox
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(5)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: bbox_multi,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ref_bbox_multi),
                ),
                (
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: sink_item,
                            link_name: sink_link,
                        },
                        args: vec![ValueId(15)],
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    None,
                ),
                (
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: sink_item2,
                            link_name: sink_link2,
                        },
                        args: vec![ValueId(15)],
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    None,
                ),
                // 16: escaping &mut parent_mut.bbox
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(6)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: bbox_mut,
                            },
                        ],
                        mutable: true,
                    },
                    Some(mut_bbox_mut),
                ),
                (
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: sink_item,
                            link_name: sink_link,
                        },
                        args: vec![ValueId(16)],
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    None,
                ),
            ],
            None,
        );

        let interns = Arc::new(fx.interns);
        let plan = run_analyze(
            Arc::clone(&interns),
            vec![("neg_mat", false, BodySemantic::Ordinary, f_neg)],
            None,
            None,
        );
        assert!(
            plan.struct_layout(&interns.types, parent_addr).is_none(),
            "escaping shared borrow must fail closed when BBox address is observed"
        );
        assert!(
            plan.struct_layout(&interns.types, parent_faddr).is_none(),
            "escaping shared borrow must fail closed when &BBox.min_x field address is observed"
        );
        assert!(
            plan.struct_layout(&interns.types, parent_mixed).is_some(),
            "mixed local Deref + escaping Call on same shared borrow is soundly materialized"
        );
        assert!(
            plan.struct_layout(&interns.types, parent_multi).is_some(),
            "multi direct-call uses of same shared borrow is soundly materialized across Phase-C abi_flat/gvn"
        );
        assert!(
            plan.struct_layout(&interns.types, parent_mut).is_none(),
            "escaping &mut borrow of embedded field must fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds synthetic JIR fixtures covering positive Rc pointer-layer casts/repr_bodies and fail-closed direct casts"
    )]
    fn rc_pointer_layer_casts_and_repr_bodies_do_not_poison_item_bbox_while_direct_casts_fail_closed(
    ) {
        use mires_object::jir::types::TransparentField;

        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let u8_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        );
        let usize_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let unit_ty = fx.add_unit();

        let bbox_ty = fx.add_struct(
            "BBox",
            &[
                ("min_x", f64_ty),
                ("min_y", f64_ty),
                ("max_x", f64_ty),
                ("max_y", f64_ty),
            ],
            NominalAbi::Rust,
            DropKind::None,
        );
        let item_ty = fx.add_struct(
            "Item",
            &[("bbox", bbox_ty), ("id", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );

        // Model `RcInner<Item>`, `NonNull<RcInner<Item>>`, `Rc<Item>`, `MaybeUninit<Rc<Item>>`,
        // `[Rc<Item>]`, `NonNull<[Rc<Item>]>`.
        let rc_inner_ty = fx.add_struct(
            "RcInner",
            &[("strong", usize_ty), ("value", item_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let raw_rc_inner = fx.add_raw_ptr(rc_inner_ty, false);
        let non_null_rc_inner = {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            let sname = fx.interns.intern_str("NonNull");
            let mut fds = IndexVec::new();
            fds.push(FieldDescriptor {
                key: FieldKey::Transparent,
                ty: raw_rc_inner,
                offset: 0,
            });
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![rc_inner_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields: fds,
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: false,
                    transparent: Some(TransparentField {
                        field: FieldIdx(0),
                        ty: raw_rc_inner,
                    }),
                    peeled: raw_rc_inner,
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        };
        let rc_item_ty = {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            let sname = fx.interns.intern_str("Rc");
            let mut fds = IndexVec::new();
            fds.push(FieldDescriptor {
                key: FieldKey::Name(fx.interns.intern_str("ptr")),
                ty: non_null_rc_inner,
                offset: 0,
            });
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![item_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields: fds,
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()).with_drop(DropKind::Own),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        };
        let mu_rc_item_ty = {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            let sname = fx.interns.intern_str("MaybeUninit");
            let mut fds = IndexVec::new();
            fds.push(FieldDescriptor {
                key: FieldKey::Name(fx.interns.intern_str("uninit")),
                ty: unit_ty,
                offset: 0,
            });
            fds.push(FieldDescriptor {
                key: FieldKey::Name(fx.interns.intern_str("value")),
                ty: rc_item_ty,
                offset: 0,
            });
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![rc_item_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Union {
                        name: sname,
                        fields: fds,
                        opaque: false,
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    transparent: Some(TransparentField {
                        field: FieldIdx(1),
                        ty: rc_item_ty,
                    }),
                    peeled: rc_item_ty,
                    crosses_transparent_union: true,
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        };
        let slice_rc_item = fx.add_slice(rc_item_ty);
        let raw_slice_rc = fx.add_raw_ptr(slice_rc_item, false);
        let non_null_slice_rc = {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            let sname = fx.interns.intern_str("NonNullSlice");
            let mut fds = IndexVec::new();
            fds.push(FieldDescriptor {
                key: FieldKey::Transparent,
                ty: raw_slice_rc,
                offset: 0,
            });
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![slice_rc_item],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields: fds,
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(16, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: false,
                    transparent: Some(TransparentField {
                        field: FieldIdx(0),
                        ty: raw_slice_rc,
                    }),
                    peeled: raw_slice_rc,
                    shape: JsShape::Pointer(PointerForm::FatSlice),
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        };
        let raw_mut_mu_rc = fx.add_raw_ptr(mu_rc_item_ty, true);
        let raw_mut_rc = fx.add_raw_ptr(rc_item_ty, true);
        let raw_mut_u8 = fx.add_raw_ptr(u8_ty, true);
        let raw_const_unit = fx.add_raw_ptr(unit_ty, false);

        // Negative candidates that MUST fail closed on direct pointer casts:
        let direct_child = fx.add_struct(
            "DirectChild",
            &[("x", f64_ty), ("y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let direct_parent = fx.add_struct(
            "DirectParent",
            &[("child", direct_child), ("tag", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let raw_direct_parent = fx.add_raw_ptr(direct_parent, true);

        let prefix_child = fx.add_struct(
            "PrefixChild",
            &[("x", f64_ty), ("y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let prefix_parent = fx.add_struct(
            "PrefixParent",
            &[("child", prefix_child), ("tag", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let raw_prefix_child = fx.add_raw_ptr(prefix_child, false);

        let dbl_child = fx.add_struct(
            "DblChild",
            &[("x", f64_ty), ("y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let dbl_parent = fx.add_struct(
            "DblParent",
            &[("child", dbl_child), ("tag", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let raw_dbl_inner = fx.add_raw_ptr(dbl_parent, true);
        let raw_raw_dbl = fx.add_raw_ptr(raw_dbl_inner, true);
        let raw_raw_u8 = fx.add_raw_ptr(raw_mut_u8, true);

        // Function exercising pointer-layer casts on `Rc<Item>` AND direct failing casts on the
        // negative structs.
        let main_fn = make_func(
            901,
            vec![
                raw_slice_rc,
                raw_mut_mu_rc,
                usize_ty,
                raw_direct_parent,
                raw_const_unit,
                raw_raw_dbl,
            ],
            unit_ty,
            vec![
                // *const [Rc<Item>] -> NonNull<[Rc<Item>]> (Transmute)
                (
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: raw_slice_rc,
                        to: non_null_slice_rc,
                    },
                    Some(non_null_slice_rc),
                ),
                // *mut MaybeUninit<Rc<Item>> -> *mut Rc<Item> (PtrToPtr)
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: raw_mut_mu_rc,
                        to: raw_mut_rc,
                    },
                    Some(raw_mut_rc),
                ),
                // usize -> *mut Rc<Item> (PointerWithExposedProvenance)
                (
                    OpKind::Cast {
                        kind: CastKind::PointerWithExposedProvenance,
                        v: ValueId(2),
                        from: usize_ty,
                        to: raw_mut_rc,
                    },
                    Some(raw_mut_rc),
                ),
                // Direct *mut DirectParent -> *mut u8 (MUST fail closed)
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(3),
                        from: raw_direct_parent,
                        to: raw_mut_u8,
                    },
                    Some(raw_mut_u8),
                ),
                // *const () -> *const PrefixChild (MUST prevent PrefixChild embedding)
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(4),
                        from: raw_const_unit,
                        to: raw_prefix_child,
                    },
                    Some(raw_prefix_child),
                ),
                // *mut *mut DblParent -> *mut *mut u8 (double-ptr MUST fail closed)
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(5),
                        from: raw_raw_dbl,
                        to: raw_raw_u8,
                    },
                    Some(raw_raw_u8),
                ),
            ],
            None,
        );

        // Promoted `Rc::new::<Item>` repr_body whose dead pre-promotion JIR body has a poison cast.
        let rc_new_fn = make_func(
            902,
            vec![item_ty],
            rc_item_ty,
            vec![(
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(0),
                    from: item_ty,
                    to: item_ty,
                },
                Some(item_ty),
            )],
            None,
        );

        let interns = Arc::new(fx.interns);
        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();

        for (name, sem, (item_id, sig, func), is_repr) in [
            ("main_casts", BodySemantic::Ordinary, main_fn, false),
            (
                "rc_new_item",
                BodySemantic::Standard(StandardOperation::RcNew),
                rc_new_fn,
                true,
            ),
        ] {
            let js_name = JsName::new(name.to_owned());
            let linkage = Linkage::internal();
            let body = Body::Function(FnBody {
                item: item_id,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: sem,
            });
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
                .with_kind(ItemKind::Fn)
                .with_linkage(linkage.clone());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                OriginTable::empty(mires_object::jir::StrId(0)),
                Arc::clone(&interns),
            );
            table.insert(
                js_name.clone(),
                LinkItem {
                    name: js_name.clone(),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage,
                    debug_path: name.to_owned(),
                    crate_name: "test".to_owned(),
                    synthesized: None,
                    map: ItemMap::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir,
                },
            );
            funcs.insert(js_name.clone(), Ok(func));
            live.insert(js_name.clone());
            if is_repr {
                repr_bodies.insert(js_name, ());
            }
        }

        let opts = Opts::default().with_optimized();
        let plan = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs,
            &repr_bodies,
            &live,
            &opts,
            None,
            None,
            None,
        );
        assert!(
            plan.struct_layout(&interns.types, item_ty).is_some(),
            "Rc<Item> pointer-layer casts and RcNew repr_body must NOT poison Item.bbox flattening"
        );
        assert!(
            plan.struct_layout(&interns.types, direct_parent).is_none(),
            "direct *mut DirectParent -> *mut u8 must fail closed"
        );
        assert!(
            plan.struct_layout(&interns.types, prefix_parent).is_none(),
            "*const () -> *const PrefixChild must prevent embedding PrefixChild into PrefixParent"
        );
        assert!(
            plan.struct_layout(&interns.types, dbl_parent).is_none(),
            "*mut *mut DblParent -> *mut *mut u8 must fail closed"
        );
    }

    #[test]
    fn maybe_uninit_array_transmute_and_chained_dyn_index_unlock_f64_2_and_aabb() {
        use mires_object::jir::types::TransparentField;

        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let u8_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
        );
        let usize_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let unit_ty = fx.add_unit();

        let arr2_f64 = fx.add_array(f64_ty, 2, false);
        let aabb_ty = fx.add_struct(
            "AABB",
            &[("lower", arr2_f64), ("upper", arr2_f64)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let mu_f64 = {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            let sname = fx.interns.intern_str("MaybeUninit");
            let mut fds = IndexVec::new();
            fds.push(FieldDescriptor {
                key: FieldKey::Name(fx.interns.intern_str("uninit")),
                ty: unit_ty,
                offset: 0,
            });
            fds.push(FieldDescriptor {
                key: FieldKey::Name(fx.interns.intern_str("value")),
                ty: f64_ty,
                offset: 0,
            });
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![f64_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Union {
                        name: sname,
                        fields: fds,
                        opaque: false,
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: false,
                    transparent: Some(TransparentField {
                        field: FieldIdx(1),
                        ty: f64_ty,
                    }),
                    peeled: f64_ty,
                    crosses_transparent_union: true,
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        };
        let arr2_mu_f64 = fx.add_array(mu_f64, 2, false);

        // Separate negative array `[f32; 2]` with mismatched transmute `[u8; 8] -> [f32; 2]`.
        let f32_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F32), 4);
        let arr2_f32 = fx.add_array(f32_ty, 2, false);
        let arr8_u8 = fx.add_array(u8_ty, 8, false);

        let ref_mut_aabb = fx.add_ref(aabb_ty, true, PointerForm::Thin);
        let ref_mut_arr2 = fx.add_ref(arr2_f64, true, PointerForm::Thin);
        let ref_mut_f64 = fx.add_ref(f64_ty, true, PointerForm::Slot);
        let ref_f64 = fx.add_ref(f64_ty, false, PointerForm::Slot);
        let transmute_unchk = fx.interns.intern_str("transmute_unchecked");

        // Exercises:
        // 1. `CastKind::Transmute`: `[MaybeUninit<f64>; 2] -> [f64; 2]`
        // 2. `Intrinsic("transmute_unchecked")`: `[MaybeUninit<f64>; 2] -> [f64; 2]`
        // 3. Chained reborrow dynamic `Proj::Index(axis)` write on embedded `aabb.lower[axis] = val`
        // 4. Chained reborrow dynamic `Proj::Index(axis)` read on standalone `arr[axis]`
        // 5. Negative: mismatched `[u8; 8] -> [f32; 2]` transmute MUST fail closed!
        let f = make_func(
            910,
            vec![
                arr2_mu_f64,
                ref_mut_aabb,
                ref_mut_arr2,
                usize_ty,
                f64_ty,
                arr8_u8,
            ],
            f64_ty,
            vec![
                // 6: CastKind::Transmute [MaybeUninit<f64>; 2] -> [f64; 2]
                (
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: arr2_mu_f64,
                        to: arr2_f64,
                    },
                    Some(arr2_f64),
                ),
                // 7: Intrinsic("transmute_unchecked") [MaybeUninit<f64>; 2] -> [f64; 2]
                (
                    OpKind::Intrinsic {
                        name: transmute_unchk,
                        types: vec![arr2_mu_f64, arr2_f64],
                        args: vec![ValueId(0)],
                        fallback: None,
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                    },
                    Some(arr2_f64),
                ),
                // 8: &mut aabb.lower[axis]
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(1)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: arr2_f64,
                            },
                            Proj::Index(ValueId(3)),
                        ],
                        mutable: true,
                    },
                    Some(ref_mut_f64),
                ),
                // 9: reborrow &mut *v8 (chained transparent BorrowView!)
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(8)),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    Some(ref_mut_f64),
                ),
                // *v9 = val (dynamic write!)
                (
                    OpKind::StoreThrough {
                        ptr: ValueId(9),
                        v: ValueId(4),
                    },
                    None,
                ),
                // 10: &arr[axis]
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: vec![Proj::Deref, Proj::Index(ValueId(3))],
                        mutable: false,
                    },
                    Some(ref_f64),
                ),
                // 11: reborrow &*v10
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(10)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    Some(ref_f64),
                ),
                // 12: *v11 (dynamic read!)
                (OpKind::Deref(ValueId(11)), Some(f64_ty)),
                // 13: negative mismatched transmute [u8; 8] -> [f32; 2]
                (
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(5),
                        from: arr8_u8,
                        to: arr2_f32,
                    },
                    Some(arr2_f32),
                ),
            ],
            Some(ValueId(12)),
        );

        let interns = Arc::new(fx.interns);
        let plan = run_analyze(
            Arc::clone(&interns),
            vec![("rstar_point_aabb", false, BodySemantic::Ordinary, f)],
            None,
            None,
        );
        assert!(
            plan.standalone_array(&interns.types, arr2_f64).is_some(),
            "[f64; 2] must commit as StandaloneArray across MaybeUninit transmutes and chained dyn Proj::Index"
        );
        assert!(
            plan.struct_layout(&interns.types, aabb_ty).is_some(),
            "AABB<[f64; 2]> must commit as FlattenedStruct with chained dyn Proj::Index write"
        );
        assert!(
            plan.standalone_array(&interns.types, arr2_f32).is_none(),
            "mismatched [u8; 8] -> [f32; 2] transmute must still fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies MaybeUninit/ManuallyDrop/assert_* unlock, unrelated boxed_defs, and multi-field Union/UnsafeCell/conservative HeapPlan fail-closed"
    )]
    fn maybe_uninit_wrapper_assert_intrinsics_and_heap_box_tracking_unlock_aabb() {
        use crate::analysis::heap::TrackedSet;
        use mires_object::jir::types::TransparentField;

        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let unit_ty = fx.add_unit();
        let arr2_f64 = fx.add_array(f64_ty, 2, false);
        let aabb_ok = fx.add_struct(
            "AABB",
            &[("lower", arr2_f64), ("upper", arr2_f64)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let aabb_union = fx.add_struct(
            "AABBUnion",
            &[("lower", arr2_f64), ("upper", arr2_f64)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let aabb_cell = fx.add_struct(
            "AABBCell",
            &[("lower", arr2_f64), ("upper", arr2_f64)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let unrelated_boxed = fx.add_struct(
            "UnrelatedBoxed",
            &[("tag", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let unrelated_boxed_def = match fx.interns.types.get(unrelated_boxed).map(|d| &d.kind) {
            Some(TypeKind::Adt { def, .. }) => *def,
            _ => unreachable!("struct must have Adt def"),
        };

        // `MaybeUninit<AABB>` (single-non-ZST `repr(transparent)` union)
        let mu_aabb_ok = {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            let sname = fx.interns.intern_str("MaybeUninit");
            let mut fds = IndexVec::new();
            fds.push(FieldDescriptor {
                key: FieldKey::Name(fx.interns.intern_str("uninit")),
                ty: unit_ty,
                offset: 0,
            });
            fds.push(FieldDescriptor {
                key: FieldKey::Name(fx.interns.intern_str("value")),
                ty: aabb_ok,
                offset: 0,
            });
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![aabb_ok],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Union {
                        name: sname,
                        fields: fds,
                        opaque: false,
                    },
                },
                layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: false,
                    transparent: Some(TransparentField {
                        field: FieldIdx(1),
                        ty: aabb_ok,
                    }),
                    peeled: aabb_ok,
                    crosses_transparent_union: true,
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        };
        // `ManuallyDrop<AABB>` (`repr(transparent)` struct wrapper)
        let md_aabb_ok = {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            let sname = fx.interns.intern_str("ManuallyDrop");
            let mut fds = IndexVec::new();
            fds.push(FieldDescriptor {
                key: FieldKey::Name(fx.interns.intern_str("value")),
                ty: aabb_ok,
                offset: 0,
            });
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![aabb_ok],
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields: fds,
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    transparent: Some(TransparentField {
                        field: FieldIdx(0),
                        ty: aabb_ok,
                    }),
                    peeled: aabb_ok,
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        };

        let ptr_mu_aabb_ok = fx.add_raw_ptr(mu_aabb_ok, true);
        let ptr_aabb_ok = fx.add_raw_ptr(aabb_ok, true);
        let ref_md_aabb_ok = fx.add_ref(md_aabb_ok, false, PointerForm::Thin);
        let ref_arr2_f64 = fx.add_ref(arr2_f64, false, PointerForm::Thin);

        // Negative: multi-field union containing `aabb_union`, and `UnsafeCell<aabb_cell>`.
        let _multi_union = fx.add_union("MultiUnion", &[("a", aabb_union), ("b", f64_ty)]);
        let _ucell = fx.add_unsafe_cell(aabb_cell);

        let s_assert_inh = fx.interns.intern_str("assert_inhabited");
        let s_assert_zero = fx.interns.intern_str("assert_zero_valid");
        let s_assert_uninit = fx.interns.intern_str("assert_mem_uninitialized_valid");

        // Function exercising:
        // - `*mut MaybeUninit<AABB> -> *mut AABB` cast
        // - `assert_inhabited` / `assert_zero_valid` / `assert_mem_uninitialized_valid`
        // - `Transmute` pointer -> usize
        // - `ManuallyDrop<AABB>.0.lower` materialized shared borrow `&[f64; 2]`
        let f = make_func(
            911,
            vec![ptr_mu_aabb_ok, ref_md_aabb_ok],
            ref_arr2_f64,
            vec![
                (
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ptr_mu_aabb_ok,
                        to: ptr_aabb_ok,
                    },
                    Some(ptr_aabb_ok),
                ),
                (
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(2),
                        from: ptr_aabb_ok,
                        to: u32_ty,
                    },
                    Some(u32_ty),
                ),
                (
                    OpKind::Intrinsic {
                        name: s_assert_inh,
                        types: vec![aabb_ok],
                        args: Vec::new(),
                        fallback: None,
                        track_caller: mires_object::jir::CallerLocation::None,
                    },
                    Some(unit_ty),
                ),
                (
                    OpKind::Intrinsic {
                        name: s_assert_zero,
                        types: vec![aabb_ok],
                        args: Vec::new(),
                        fallback: None,
                        track_caller: mires_object::jir::CallerLocation::None,
                    },
                    Some(unit_ty),
                ),
                (
                    OpKind::Intrinsic {
                        name: s_assert_uninit,
                        types: vec![aabb_ok],
                        args: Vec::new(),
                        fallback: None,
                        track_caller: mires_object::jir::CallerLocation::None,
                    },
                    Some(unit_ty),
                ),
                (
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(1)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: aabb_ok,
                            },
                            Proj::Field {
                                field: 0,
                                ty: arr2_f64,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ref_arr2_f64),
                ),
            ],
            Some(ValueId(7)),
        );

        let interns = Arc::new(fx.interns);
        let js_name = JsName::new("rstar_aabb_unlock".to_owned());
        let (item_id, sig, func) = f;
        let body = Body::Function(FnBody {
            item: item_id,
            signature: sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(Linkage::internal());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            OriginTable::empty(mires_object::jir::StrId(0)),
            Arc::clone(&interns),
        );
        let mut table = BTreeMap::new();
        table.insert(
            js_name.clone(),
            LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: String::new(),
                map: ItemMap::default(),
                dts: None,
                optimization: mires_object::item::OptimizationInfo::default(),
                synthesized: None,
                allocator_provider: Default::default(),
                jir,
            },
        );
        let mut funcs_map: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs_map.insert(js_name.clone(), Ok(func));
        let live = BTreeSet::from([js_name]);
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();

        // HeapPlan with an unrelated boxed ADT (non-empty `boxed_defs`, empty `boxed_array_elems`):
        // `ty_needs_box_tracking` must return `false` for `[f64; 2]` so `aabb_ok` commits!
        let heap_unrelated_boxed = HeapPlan::default()
            .with_no_boxes()
            .with_boxed_defs(TrackedSet::Exact(BTreeSet::from([unrelated_boxed_def])));
        let plan = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &Opts::default(),
            None,
            None,
            Some(&heap_unrelated_boxed),
        );
        let layout = plan
            .struct_layout(&interns.types, aabb_ok)
            .expect("AABB<[f64; 2]> must commit across MaybeUninit/ManuallyDrop/assert_*/unrelated boxed_defs");
        assert!(
            matches!(layout.field(0), Some(FlatStructField::FlatArray { prefix, .. }) if prefix == "lower"),
            "AABB.lower must flatten as FlatArray"
        );
        assert!(
            matches!(layout.field(1), Some(FlatStructField::FlatArray { prefix, .. }) if prefix == "upper"),
            "AABB.upper must flatten as FlatArray"
        );
        assert!(
            plan.struct_layout(&interns.types, aabb_union).is_none(),
            "AABB inside multi-field Union must fail closed"
        );
        assert!(
            plan.struct_layout(&interns.types, aabb_cell).is_none(),
            "AABB inside UnsafeCell must fail closed"
        );

        // Negative: HeapPlan without `ext` (missing `boxed_array_elems`) fails closed on
        // materialized `[f64; 2]` borrow, disqualifying `lower` (field 0) while leaving `upper`!
        let heap_conservative = HeapPlan::default();
        let plan_conservative = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &Opts::default(),
            None,
            None,
            Some(&heap_conservative),
        );
        let layout_cons = plan_conservative
            .struct_layout(&interns.types, aabb_ok)
            .expect("AABB.upper alone still commits");
        assert!(
            matches!(layout_cons.field(0), Some(FlatStructField::Direct { .. })),
            "conservative HeapPlan without ext must fail closed on materialized [f64; 2] field 0"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies collection repr_body key-only taint, per-vtable closure audit, and 24-key cap"
    )]
    fn collection_repr_body_vtable_closure_and_24_key_cap_unlock_flat_fields() {
        use mires_object::jir::semantic::{DirectItemRef, VtableBody, VtableMethod};
        use mires_object::jir::types::StructBoundaryKind;

        let mut fx = TestFixture::new();
        let unit_ty = fx.add_unit();
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);

        // Independent 2-field embedded leaf structs so negative fail-closed tests cannot
        // taint positive cases via a shared embedded child `TypeId`.
        let id_ty = fx.add_struct(
            "Id",
            &[("client", u32_ty), ("clock", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let mk_xy = |fx: &mut TestFixture, name: &str| {
            fx.add_struct(
                name,
                &[("x", f64_ty), ("y", f64_ty)],
                NominalAbi::Rust,
                DropKind::None,
            )
        };
        let xy_clone = mk_xy(&mut fx, "XyClone");
        let xy_closure_ok = mk_xy(&mut fx, "XyClosureOk");
        let xy_direct_erased = mk_xy(&mut fx, "XyDirectErased");
        let xy_unaudited = mk_xy(&mut fx, "XyUnaudited");
        let xy_node17 = mk_xy(&mut fx, "XyNode17");
        let xy_node25 = mk_xy(&mut fx, "XyNode25");

        // 1. Positive (collection repr_body key-only taint):
        //    `Item { id: Id, len: u32 }` stored indirectly via `Handle<Item>` as value of
        //    `HostHashMap<u32, Handle<Item>>` whose `insert` is a non-cloning `repr_body`.
        let item_ty = fx.add_struct(
            "Item",
            &[("id", id_ty), ("len", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let phantom_item = {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            let sname = fx.interns.intern_str("PhantomData");
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![item_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields: IndexVec::new(),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::zst(),
                js: JsFacts::plain(id),
                name: Some(sname),
            });
            id
        };
        let handle_item = fx.add_struct(
            "Handle",
            &[("idx", u32_ty), ("_marker", phantom_item)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let host_map_ty = {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            let sname = fx.interns.intern_str("HostHashMap");
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![u32_ty, handle_item],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::HostHashMap,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        };
        let mut_host_map = fx.add_ref(host_map_ty, true, PointerForm::Thin);

        // 2. Negative (Clone repr_body must fail closed):
        //    `CloneParent { xy: XyClone, tag: u32 }` mentioned in a `Clone` `repr_body`.
        let clone_parent = fx.add_struct(
            "CloneParent",
            &[("xy", xy_clone), ("tag", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let host_map_clone_ty = {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            let sname = fx.interns.intern_str("HostHashMap");
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![u32_ty, clone_parent],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::HostHashMap,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        };
        let ref_host_map_clone = fx.add_ref(host_map_clone_ty, false, PointerForm::Thin);

        // 3. Positive (per-vtable closure audit):
        //    `ClosureParent { pos: XyClosureOk, tag: u32 }` captured inside `Box<Closure>` behind a
        //    live `Vtable` whose method is an audited `Ok(Func)`.
        let closure_parent = fx.add_struct(
            "ClosureParent",
            &[("pos", xy_closure_ok), ("tag", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let box_closure_parent = fx.add_box(closure_parent);
        let closure_ok_ty = {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Closure {
                    def,
                    upvars: vec![box_closure_parent],
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
                name: None,
            });
            id
        };
        let ref_closure_ok = fx.add_ref(closure_ok_ty, false, PointerForm::Thin);

        // 4. Negative (directly erased concrete struct in Vtable):
        let direct_erased = fx.add_struct(
            "DirectErased",
            &[("pos", xy_direct_erased), ("tag", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_direct_erased = fx.add_ref(direct_erased, false, PointerForm::Thin);

        // 5. Negative (Vtable with unaudited/missing method fails closed on captured struct):
        let unaudited_parent = fx.add_struct(
            "UnauditedParent",
            &[("pos", xy_unaudited), ("tag", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let box_unaudited_parent = fx.add_box(unaudited_parent);
        let closure_bad_ty = {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Closure {
                    def,
                    upvars: vec![box_unaudited_parent],
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
                name: None,
            });
            id
        };

        // 6. 24-key cap:
        //    - Positive: 16 fields (15 scalars + 1 2-field `XyNode17`) => 17 flattened keys (<= 24).
        //    - Negative: 24 fields (23 scalars + 1 2-field `XyNode25`) => 25 flattened keys (> 24).
        let node17 = fx.add_struct(
            "Node17",
            &[
                ("pos", xy_node17),
                ("f1", u32_ty),
                ("f2", u32_ty),
                ("f3", u32_ty),
                ("f4", u32_ty),
                ("f5", u32_ty),
                ("f6", u32_ty),
                ("f7", u32_ty),
                ("f8", u32_ty),
                ("f9", u32_ty),
                ("f10", u32_ty),
                ("f11", u32_ty),
                ("f12", u32_ty),
                ("f13", u32_ty),
                ("f14", u32_ty),
                ("f15", u32_ty),
            ],
            NominalAbi::Rust,
            DropKind::None,
        );
        let node25 = fx.add_struct(
            "Node25",
            &[
                ("pos", xy_node25),
                ("f1", u32_ty),
                ("f2", u32_ty),
                ("f3", u32_ty),
                ("f4", u32_ty),
                ("f5", u32_ty),
                ("f6", u32_ty),
                ("f7", u32_ty),
                ("f8", u32_ty),
                ("f9", u32_ty),
                ("f10", u32_ty),
                ("f11", u32_ty),
                ("f12", u32_ty),
                ("f13", u32_ty),
                ("f14", u32_ty),
                ("f15", u32_ty),
                ("f16", u32_ty),
                ("f17", u32_ty),
                ("f18", u32_ty),
                ("f19", u32_ty),
                ("f20", u32_ty),
                ("f21", u32_ty),
                ("f22", u32_ty),
                ("f23", u32_ty),
            ],
            NominalAbi::Rust,
            DropKind::None,
        );

        let f_entry = make_func(
            920,
            vec![item_ty, closure_parent, node17, node25],
            unit_ty,
            vec![],
            None,
        );
        let f_vt_ok = make_func(921, vec![ref_closure_ok], unit_ty, vec![], None);
        let f_vt_direct = make_func(922, vec![ref_direct_erased], unit_ty, vec![], None);
        let f_hm_insert = make_func(
            923,
            vec![mut_host_map, u32_ty, handle_item],
            unit_ty,
            vec![],
            None,
        );
        let f_hm_clone = make_func(
            924,
            vec![ref_host_map_clone],
            host_map_clone_ty,
            vec![],
            None,
        );

        let s_vt_ok_call = fx.interns.intern_str("vt_ok_call");
        let s_vt_direct_call = fx.interns.intern_str("vt_direct_call");
        let s_missing_method = fx.interns.intern_str("missing_method");
        let p_entry = fx.interns.intern_str("app::entry");
        let p_vt_ok = fx.interns.intern_str("app::vt_ok_call");
        let p_vt_direct = fx.interns.intern_str("app::vt_direct_call");
        let p_hm_insert = fx
            .interns
            .intern_str("mires::collections::map::HostHashMap::insert");
        let p_hm_clone = fx.interns.intern_str(
            "<mires::collections::map::HostHashMap<u32, CloneParent> as core::clone::Clone>::clone",
        );
        let interns = Arc::new(fx.interns);
        let mut table = BTreeMap::new();
        let mut funcs_map: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();

        let add_fn_item =
            |table: &mut BTreeMap<JsName, LinkItem>,
             live: &mut BTreeSet<JsName>,
             name: &str,
             debug_path: &str,
             path_id: mires_object::jir::StrId,
             (item_id, sig, _): &(ItemId, Signature, Func)| {
                let js_name = JsName::new(name.to_owned());
                let body = Body::Function(FnBody {
                    item: *item_id,
                    signature: sig.clone(),
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                });
                let summary = ItemSummary::synthetic_available(js_name.clone(), Some(*item_id))
                    .with_kind(ItemKind::Fn)
                    .with_linkage(Linkage::internal());
                let jir = LinkJir::from_decoded(
                    summary,
                    body,
                    OriginTable::empty(path_id),
                    Arc::clone(&interns),
                );
                table.insert(
                    js_name.clone(),
                    LinkItem {
                        name: js_name.clone(),
                        kind: ItemKind::Fn,
                        js: String::new(),
                        refs: BTreeSet::new(),
                        zombies: Vec::new(),
                        linkage: Linkage::internal(),
                        debug_path: debug_path.to_owned(),
                        crate_name: String::new(),
                        map: ItemMap::default(),
                        dts: None,
                        optimization: mires_object::item::OptimizationInfo::default(),
                        synthesized: None,
                        allocator_provider: Default::default(),
                        jir,
                    },
                );
                live.insert(js_name);
            };

        add_fn_item(
            &mut table,
            &mut live,
            "entry",
            "app::entry",
            p_entry,
            &f_entry,
        );
        add_fn_item(
            &mut table,
            &mut live,
            "vt_ok_call",
            "app::vt_ok_call",
            p_vt_ok,
            &f_vt_ok,
        );
        add_fn_item(
            &mut table,
            &mut live,
            "vt_direct_call",
            "app::vt_direct_call",
            p_vt_direct,
            &f_vt_direct,
        );
        add_fn_item(
            &mut table,
            &mut live,
            "host_map_insert",
            "mires::collections::map::HostHashMap::insert",
            p_hm_insert,
            &f_hm_insert,
        );
        add_fn_item(
            &mut table,
            &mut live,
            "host_map_clone",
            "<mires::collections::map::HostHashMap<u32, CloneParent> as core::clone::Clone>::clone",
            p_hm_clone,
            &f_hm_clone,
        );

        funcs_map.insert(JsName::new("entry".to_owned()), Ok(f_entry.2));
        funcs_map.insert(JsName::new("vt_ok_call".to_owned()), Ok(f_vt_ok.2));
        funcs_map.insert(JsName::new("vt_direct_call".to_owned()), Ok(f_vt_direct.2));
        repr_bodies.insert(JsName::new("host_map_insert".to_owned()), ());
        repr_bodies.insert(JsName::new("host_map_clone".to_owned()), ());

        let add_vtable = |table: &mut BTreeMap<JsName, LinkItem>,
                          live: &mut BTreeSet<JsName>,
                          name: &str,
                          hash: u64,
                          concrete: TypeId,
                          method_link: mires_object::jir::StrId| {
            let js_name = JsName::new(name.to_owned());
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let m_ref = DirectItemRef {
                item: item_id,
                link_name: method_link,
            };
            let body = Body::Vtable(VtableBody {
                item: item_id,
                concrete,
                trait_ref: None,
                size: 8,
                align: NonZeroU64::new(8).unwrap(),
                drop_in_place: None,
                methods: vec![VtableMethod::Method(m_ref)],
            });
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
                .with_kind(ItemKind::Vtable)
                .with_linkage(Linkage::internal());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                OriginTable::empty(mires_object::jir::StrId(0)),
                Arc::clone(&interns),
            );
            table.insert(
                js_name.clone(),
                LinkItem {
                    name: js_name.clone(),
                    kind: ItemKind::Vtable,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: name.to_owned(),
                    crate_name: String::new(),
                    map: ItemMap::default(),
                    dts: None,
                    optimization: mires_object::item::OptimizationInfo::default(),
                    synthesized: None,
                    allocator_provider: Default::default(),
                    jir,
                },
            );
            live.insert(js_name);
        };

        add_vtable(
            &mut table,
            &mut live,
            "vt_ok",
            930,
            closure_ok_ty,
            s_vt_ok_call,
        );
        add_vtable(
            &mut table,
            &mut live,
            "vt_direct",
            931,
            direct_erased,
            s_vt_direct_call,
        );
        add_vtable(
            &mut table,
            &mut live,
            "vt_unaudited",
            932,
            closure_bad_ty,
            s_missing_method,
        );

        let plan = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &Opts::default(),
            None,
            None,
            None,
        );

        assert!(
            plan.struct_layout(&interns.types, item_ty).is_some(),
            "Item.id must flatten across non-cloning HostHashMap<u32, Handle<Item>> repr_body"
        );
        assert!(
            plan.struct_layout(&interns.types, closure_parent).is_some(),
            "ClosureParent.pos captured in audited Vtable closure must flatten"
        );
        assert!(
            plan.struct_layout(&interns.types, node17).is_some(),
            "16-field struct producing 17 keys (<= 24) must flatten"
        );
        assert!(
            plan.struct_layout(&interns.types, direct_erased).is_none(),
            "directly erased Vtable concrete struct MUST fail closed"
        );
        assert!(
            plan.struct_layout(&interns.types, unaudited_parent)
                .is_none(),
            "struct captured in Vtable with unaudited method MUST fail closed"
        );
        assert!(
            plan.struct_layout(&interns.types, clone_parent).is_none(),
            "struct inside Clone repr_body MUST fail closed"
        );
        assert!(
            plan.struct_layout(&interns.types, node25).is_none(),
            "24-field struct producing 25 keys (> 24) MUST fail closed"
        );
    }

    #[test]
    fn opaque_host_box_and_opaque_to_js_preserve_flat_fields_while_raw_to_js_fails_closed() {
        use mires_object::jir::semantic::HostPayload;
        use mires_object::jir::types::StructBoundaryKind;

        let mut fx = TestFixture::new();
        let unit_ty = fx.add_unit();
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let xy_opaque = fx.add_struct(
            "XyOpaque",
            &[("x", f64_ty), ("y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let xy_box = fx.add_struct(
            "XyBox",
            &[("x", f64_ty), ("y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let xy_raw = fx.add_struct(
            "XyRaw",
            &[("x", f64_ty), ("y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );

        let opaque_parent = fx.add_struct(
            "OpaqueParent",
            &[("pos", xy_opaque), ("tag", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let boxed_parent = fx.add_struct(
            "BoxedParent",
            &[("pos", xy_box), ("tag", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let raw_parent = fx.add_struct(
            "RawParent",
            &[("pos", xy_raw), ("tag", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let host_box_parent = {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            let sname = fx.interns.intern_str("HostBox");
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![boxed_parent],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::Host,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::HostBox,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: JsFacts::plain(id),
                name: Some(sname),
            });
            id
        };

        let s_opaque_to_js = fx.interns.intern_str("mires.host.opaquetojs");
        let s_prop_set = fx.interns.intern_str("mires.host.propset");
        let s_raw_to_js = fx.interns.intern_str("mires.host.rawtojs");
        let marker_def = fx.alloc_def();
        let p_entry = fx.interns.intern_str("app::host_test");

        let f_entry = make_func(
            940,
            vec![opaque_parent, host_box_parent, raw_parent],
            unit_ty,
            vec![
                (
                    OpKind::Host {
                        payload: HostPayload::Marker {
                            section: s_opaque_to_js,
                            def: marker_def,
                            helpers: Vec::new(),
                        },
                        args: vec![ValueId(0)],
                    },
                    Some(unit_ty),
                ),
                (
                    OpKind::Host {
                        payload: HostPayload::Marker {
                            section: s_prop_set,
                            def: marker_def,
                            helpers: Vec::new(),
                        },
                        args: vec![ValueId(1)],
                    },
                    Some(unit_ty),
                ),
                (
                    OpKind::Host {
                        payload: HostPayload::Marker {
                            section: s_raw_to_js,
                            def: marker_def,
                            helpers: Vec::new(),
                        },
                        args: vec![ValueId(2)],
                    },
                    Some(unit_ty),
                ),
            ],
            None,
        );

        let interns = Arc::new(fx.interns);
        let js_name = JsName::new("host_test".to_owned());
        let (item_id, sig, func) = f_entry;
        let body = Body::Function(FnBody {
            item: item_id,
            signature: sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(Linkage::internal());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            OriginTable::empty(p_entry),
            Arc::clone(&interns),
        );
        let mut table = BTreeMap::new();
        table.insert(
            js_name.clone(),
            LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "app::host_test".to_owned(),
                crate_name: String::new(),
                map: ItemMap::default(),
                dts: None,
                optimization: mires_object::item::OptimizationInfo::default(),
                synthesized: None,
                allocator_provider: Default::default(),
                jir,
            },
        );
        let mut funcs_map: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs_map.insert(js_name.clone(), Ok(func));
        let live = BTreeSet::from([js_name]);
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();

        let plan = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &Opts::default(),
            None,
            None,
            None,
        );
        assert!(
            plan.struct_layout(&interns.types, opaque_parent).is_some(),
            "OpaqueToJs host op must preserve FlatFields on inner Rust struct"
        );
        assert!(
            plan.struct_layout(&interns.types, boxed_parent).is_some(),
            "PropSet host op passing HostBox<T> must stop at opaque HostBox boundary"
        );
        assert!(
            plan.struct_layout(&interns.types, raw_parent).is_none(),
            "RawToJs host op MUST fail closed on inner Rust struct"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "audits six distinct CallSemantic::Host variants (opaque markers, Map, react_memo struct/array, user rawtojs)"
    )]
    fn host_call_opaque_map_and_react_memo_preserve_flat_fields_while_user_raw_fails_closed() {
        use mires_object::jir::interns::StrId;
        use mires_object::jir::origin::CallerLocation;
        use mires_object::jir::semantic::{CallSemantic, HostPayload};

        let mut fx = TestFixture::new();
        let f64_ty = fx.add_scalar(TypeKind::Float(FloatWidth::F64), 8);
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let unit_ty = fx.add_unit();
        let point = fx.add_struct(
            "Point",
            &[("x", f64_ty), ("y", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let id_ty = fx.add_struct(
            "Id",
            &[("client", u32_ty), ("clock", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let box_parent = fx.add_struct(
            "BoxParent",
            &[("pos", point), ("z", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let cb_parent = fx.add_struct(
            "CbParent",
            &[("pos", point), ("z", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let map_parent = fx.add_struct(
            "MapParent",
            &[("id", id_ty), ("len", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let memo_parent = fx.add_struct(
            "MemoParent",
            &[("pos", point), ("z", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let memo_arr = fx.add_array(f64_ty, 2, false);
        let user_raw_parent = fx.add_struct(
            "UserRawParent",
            &[("pos", point), ("z", f64_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );

        let s_boxnew = fx.interns.intern_str("mires.host.boxnew");
        let s_cb0 = fx.interns.intern_str("mires.host.callback0");
        let s_map_set = fx.interns.intern_str("set");
        let s_rawtojs = fx.interns.intern_str("mires.host.rawtojs");
        let s_memo_link = fx.interns.intern_str("__mires_react_memo");
        let s_user_link = fx.interns.intern_str("app::user_raw_to_js");
        let s_host_link = fx.interns.intern_str("mires::host_marker");
        let p_entry = fx.interns.intern_str("app::host_call_test");

        let marker_def = fx.alloc_def();
        let memo_def = DefinitionId {
            crate_id: 0,
            local_hash: 0x4d45_4d4f_0000_0000 ^ 7,
        };
        let user_raw_def = fx.alloc_def();

        let make_host_call =
            |def: DefinitionId, link_name: StrId, payload: HostPayload, arg: ValueId| {
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def,
                            instantiation: 0,
                        },
                        link_name,
                    },
                    args: vec![arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(payload),
                }
            };

        let f_entry = make_func(
            941,
            vec![
                box_parent,
                cb_parent,
                map_parent,
                memo_parent,
                memo_arr,
                user_raw_parent,
            ],
            unit_ty,
            vec![
                (
                    make_host_call(
                        marker_def,
                        s_host_link,
                        HostPayload::Marker {
                            section: s_boxnew,
                            def: marker_def,
                            helpers: Vec::new(),
                        },
                        ValueId(0),
                    ),
                    Some(unit_ty),
                ),
                (
                    make_host_call(
                        marker_def,
                        s_host_link,
                        HostPayload::Marker {
                            section: s_cb0,
                            def: marker_def,
                            helpers: Vec::new(),
                        },
                        ValueId(1),
                    ),
                    Some(unit_ty),
                ),
                (
                    make_host_call(
                        marker_def,
                        s_host_link,
                        HostPayload::Map { marker: s_map_set },
                        ValueId(2),
                    ),
                    Some(unit_ty),
                ),
                (
                    make_host_call(
                        memo_def,
                        s_memo_link,
                        HostPayload::Marker {
                            section: s_rawtojs,
                            def: memo_def,
                            helpers: Vec::new(),
                        },
                        ValueId(3),
                    ),
                    Some(unit_ty),
                ),
                (
                    make_host_call(
                        memo_def,
                        s_memo_link,
                        HostPayload::Marker {
                            section: s_rawtojs,
                            def: memo_def,
                            helpers: Vec::new(),
                        },
                        ValueId(4),
                    ),
                    Some(unit_ty),
                ),
                (
                    make_host_call(
                        user_raw_def,
                        s_user_link,
                        HostPayload::Marker {
                            section: s_rawtojs,
                            def: user_raw_def,
                            helpers: Vec::new(),
                        },
                        ValueId(5),
                    ),
                    Some(unit_ty),
                ),
            ],
            None,
        );

        let interns = Arc::new(fx.interns);
        let js_name = JsName::new("host_call_test".to_owned());
        let (item_id, sig, func) = f_entry;
        let body = Body::Function(FnBody {
            item: item_id,
            signature: sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(Linkage::internal());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            OriginTable::empty(p_entry),
            Arc::clone(&interns),
        );
        let mut table = BTreeMap::new();
        table.insert(
            js_name.clone(),
            LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "app::host_call_test".to_owned(),
                crate_name: String::new(),
                map: ItemMap::default(),
                dts: None,
                optimization: mires_object::item::OptimizationInfo::default(),
                synthesized: None,
                allocator_provider: Default::default(),
                jir,
            },
        );
        let mut funcs_map: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs_map.insert(js_name.clone(), Ok(func));
        let live = BTreeSet::from([js_name]);
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();

        let plan = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &Opts::default(),
            None,
            None,
            None,
        );
        assert!(
            plan.struct_layout(&interns.types, box_parent).is_some(),
            "mires.host.boxnew Call must preserve FlatFields on inner Rust struct"
        );
        assert!(
            plan.struct_layout(&interns.types, cb_parent).is_some(),
            "mires.host.callback0 Call must preserve FlatFields on inner Rust struct"
        );
        assert!(
            plan.struct_layout(&interns.types, map_parent).is_some(),
            "mires.map.* HostPayload::Map Call must preserve FlatFields on inner Rust struct"
        );
        assert!(
            plan.struct_layout(&interns.types, memo_parent).is_some(),
            "synthetic __mires_react_memo rawtojs Call must preserve FlatFields on structs"
        );
        assert!(
            plan.standalone_array(&interns.types, memo_arr).is_none(),
            "synthetic __mires_react_memo rawtojs Call MUST still disqualify direct StandaloneArray for eq_synth slotget soundness"
        );
        assert!(
            plan.struct_layout(&interns.types, user_raw_parent)
                .is_none(),
            "non-react_memo user mires.host.rawtojs Call MUST still fail closed on structs"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end FlatFields x SmiU32 Node test builds both local cell and heap &mut Item fixtures"
    )]
    fn flat_fields_parent_with_smi_direct_and_flattened_u32_child_executes_unsigned_wrap_in_node() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::semantic::{AbiSignature, BinaryOp, ConstTree, Signature};

        let mut fx = TestFixture::new();
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let bool_ty = fx.add_scalar(TypeKind::Bool, 1);
        let child_ty = fx.add_struct(
            "Id",
            &[("client", u32_ty), ("clock", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let parent_ty = fx.add_struct(
            "Item",
            &[("id", child_ty), ("tag", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let out_ty = fx.add_struct(
            "Out",
            &[
                ("client", u32_ty),
                ("clock", u32_ty),
                ("tag", u32_ty),
                ("high", bool_ty),
            ],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_u32 = fx.add_ref(u32_ty, false, PointerForm::Slot);
        let mut_u32 = fx.add_ref(u32_ty, true, PointerForm::Slot);
        let p_fn = fx.interns.intern_str("app::step_item");

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 942,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![u32_ty, u32_ty, u32_ty],
                result: out_ty,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let client_p = b.param(u32_ty, OriginId(0));
        let clock_p = b.param(u32_ty, OriginId(0));
        let tag_p = b.param(u32_ty, OriginId(0));

        let id_val = b.op(
            e,
            OpKind::Aggregate {
                ty: child_ty,
                variant: 0,
                active_field: None,
                fields: vec![client_p, clock_p],
            },
            child_ty,
            OriginId(0),
        );
        let parent_val = b.op(
            e,
            OpKind::Aggregate {
                ty: parent_ty,
                variant: 0,
                active_field: None,
                fields: vec![id_val, tag_p],
            },
            parent_ty,
            OriginId(0),
        );
        let cell = b.cell(parent_ty, false, OriginId(0));
        b.effect(e, OpKind::CellAlloc(cell), OriginId(0));
        b.effect(
            e,
            OpKind::CellStore {
                cell,
                v: parent_val,
            },
            OriginId(0),
        );

        let r_clock = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![
                    Proj::Field {
                        field: 0,
                        ty: child_ty,
                    },
                    Proj::Field {
                        field: 1,
                        ty: u32_ty,
                    },
                ],
                mutable: false,
            },
            ref_u32,
            OriginId(0),
        );
        let cur_clock = b.op(e, OpKind::Deref(r_clock), u32_ty, OriginId(0));
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            u32_ty,
            OriginId(0),
        );
        let next_clock = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cur_clock,
                r: one,
                ty: u32_ty,
            },
            u32_ty,
            OriginId(0),
        );
        let m_clock = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![
                    Proj::Field {
                        field: 0,
                        ty: child_ty,
                    },
                    Proj::Field {
                        field: 1,
                        ty: u32_ty,
                    },
                ],
                mutable: true,
            },
            mut_u32,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::StoreThrough {
                ptr: m_clock,
                v: next_clock,
            },
            OriginId(0),
        );

        let r_client = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![
                    Proj::Field {
                        field: 0,
                        ty: child_ty,
                    },
                    Proj::Field {
                        field: 0,
                        ty: u32_ty,
                    },
                ],
                mutable: false,
            },
            ref_u32,
            OriginId(0),
        );
        let out_client = b.op(e, OpKind::Deref(r_client), u32_ty, OriginId(0));
        let r_clock2 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![
                    Proj::Field {
                        field: 0,
                        ty: child_ty,
                    },
                    Proj::Field {
                        field: 1,
                        ty: u32_ty,
                    },
                ],
                mutable: false,
            },
            ref_u32,
            OriginId(0),
        );
        let out_clock = b.op(e, OpKind::Deref(r_clock2), u32_ty, OriginId(0));
        let r_tag = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![Proj::Field {
                    field: 1,
                    ty: u32_ty,
                }],
                mutable: false,
            },
            ref_u32,
            OriginId(0),
        );
        let out_tag = b.op(e, OpKind::Deref(r_tag), u32_ty, OriginId(0));
        let half = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0x7FFF_FFFF,
                width: IntWidth::W32,
            }),
            u32_ty,
            OriginId(0),
        );
        let is_high = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: out_client,
                r: half,
                ty: u32_ty,
            },
            bool_ty,
            OriginId(0),
        );
        let res = b.op(
            e,
            OpKind::Aggregate {
                ty: out_ty,
                variant: 0,
                active_field: None,
                fields: vec![out_client, out_clock, out_tag, is_high],
            },
            out_ty,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(res)));
        let func = b.finish();

        let interns = Arc::new(fx.interns);
        let js_name = JsName::new("step_item".to_owned());
        let body = Body::Function(FnBody {
            item: func.item,
            signature: func.sig.clone(),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(func.item))
            .with_kind(ItemKind::Fn)
            .with_linkage(Linkage::internal());
        let jir = LinkJir::from_decoded(
            summary.clone(),
            body.clone(),
            OriginTable::empty(p_fn),
            Arc::clone(&interns),
        );
        let mut table = BTreeMap::new();
        table.insert(
            js_name.clone(),
            LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "app::step_item".to_owned(),
                crate_name: String::new(),
                map: ItemMap::default(),
                dts: None,
                optimization: mires_object::item::OptimizationInfo::default(),
                synthesized: None,
                allocator_provider: Default::default(),
                jir,
            },
        );
        let mut funcs_map: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs_map.insert(js_name.clone(), Ok(func.clone()));
        let live = BTreeSet::from([js_name.clone()]);
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();

        // `Parent.tag` uses `smi_u32_fields` while embedded `Child` yielded to `FlatFieldsPlan`.
        let heap = HeapPlan::default().with_smi_u32_fields(BTreeSet::from([(parent_ty, 1)]));
        let plan = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &Opts::default(),
            None,
            None,
            Some(&heap),
        );
        assert!(
            plan.struct_layout(&interns.types, parent_ty).is_some(),
            "Parent must flatten Child into id$client / id$clock even when Parent.tag uses smi_u32_fields"
        );

        let verified = func
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("valid")
            .into_abi_rewritten_unchanged();
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let items = crate::lower::js::host::ItemIndex::new();
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let mut plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        plans.flat_fields = Some(&plan);
        let input = crate::lower::LowerInput {
            name: &js_name,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            summary: &summary,
            opts: &opts,
            str_repr: crate::lower::StrWireRepr::Bytes,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            origin_object: None,
            plans: &plans,
            ascii: None,
        };
        let lowered_js = jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        );
        assert!(
            lowered_js.contains("id$clock") && !lowered_js.contains(".id"),
            "Parent must flatten Child into id$* fields with zero nested .id object:\n{lowered_js}"
        );

        // Also test taking `&mut Item` directly (so SROA cannot scalarize away the heap object),
        // exercising `item.id$client`, `item.id$clock`, and Smi `item.tag` on a real JS object.
        let mut ref_fx = TestFixture::new();
        let ru32 = ref_fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let rchild = ref_fx.add_struct(
            "Id",
            &[("client", ru32), ("clock", ru32)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let rparent = ref_fx.add_struct(
            "Item",
            &[("id", rchild), ("tag", ru32)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let rmut_parent = ref_fx.add_ref(rparent, true, PointerForm::Thin);
        let rmut_u32 = ref_fx.add_ref(ru32, true, PointerForm::Slot);
        let rref_u32 = ref_fx.add_ref(ru32, false, PointerForm::Slot);
        let rp_fn = ref_fx.interns.intern_str("app::bump_ref_item");
        let mut rb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 943,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![rmut_parent],
                result: ru32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let re = FuncBuilder::ENTRY;
        let item_ref = rb.param(rmut_parent, OriginId(0));
        let p_clk = rb.op(
            re,
            OpKind::BorrowView {
                root: Root::Value(item_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: rchild,
                    },
                    Proj::Field { field: 1, ty: ru32 },
                ],
                mutable: false,
            },
            rref_u32,
            OriginId(0),
        );
        let old_clk = rb.op(re, OpKind::Deref(p_clk), ru32, OriginId(0));
        let rone = rb.op(
            re,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            ru32,
            OriginId(0),
        );
        let new_clk = rb.op(
            re,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: old_clk,
                r: rone,
                ty: ru32,
            },
            ru32,
            OriginId(0),
        );
        let m_clk = rb.op(
            re,
            OpKind::BorrowView {
                root: Root::Value(item_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: rchild,
                    },
                    Proj::Field { field: 1, ty: ru32 },
                ],
                mutable: true,
            },
            rmut_u32,
            OriginId(0),
        );
        rb.effect(
            re,
            OpKind::StoreThrough {
                ptr: m_clk,
                v: new_clk,
            },
            OriginId(0),
        );
        let p_cli = rb.op(
            re,
            OpKind::BorrowView {
                root: Root::Value(item_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: rchild,
                    },
                    Proj::Field { field: 0, ty: ru32 },
                ],
                mutable: false,
            },
            rref_u32,
            OriginId(0),
        );
        let cli_v = rb.op(re, OpKind::Deref(p_cli), ru32, OriginId(0));
        let p_tag = rb.op(
            re,
            OpKind::BorrowView {
                root: Root::Value(item_ref),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: ru32 }],
                mutable: false,
            },
            rref_u32,
            OriginId(0),
        );
        let tag_v = rb.op(re, OpKind::Deref(p_tag), ru32, OriginId(0));
        let sum_v = rb.op(
            re,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cli_v,
                r: tag_v,
                ty: ru32,
            },
            ru32,
            OriginId(0),
        );
        rb.terminate(re, RTerm::Return(Some(sum_v)));
        let rfunc = rb.finish();
        let rinterns = Arc::new(ref_fx.interns);
        let rjs_name = JsName::new("bump_ref_item".to_owned());
        let rbody = Body::Function(FnBody {
            item: rfunc.item,
            signature: rfunc.sig.clone(),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let rsummary = ItemSummary::synthetic_available(rjs_name.clone(), Some(rfunc.item))
            .with_kind(ItemKind::Fn)
            .with_linkage(Linkage::internal());
        let rjir = LinkJir::from_decoded(
            rsummary.clone(),
            rbody.clone(),
            OriginTable::empty(rp_fn),
            Arc::clone(&rinterns),
        );
        let mut rtable = BTreeMap::new();
        rtable.insert(
            rjs_name.clone(),
            LinkItem {
                name: rjs_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "app::bump_ref_item".to_owned(),
                crate_name: String::new(),
                map: ItemMap::default(),
                dts: None,
                optimization: mires_object::item::OptimizationInfo::default(),
                synthesized: None,
                allocator_provider: Default::default(),
                jir: rjir,
            },
        );
        let mut rfuncs_map: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        rfuncs_map.insert(rjs_name.clone(), Ok(rfunc.clone()));
        let rlive = BTreeSet::from([rjs_name.clone()]);
        let rheap = HeapPlan::default().with_smi_u32_fields(BTreeSet::from([(rparent, 1)]));
        let rplan = FlatFieldsPlan::analyze_with_heap(
            &rtable,
            &rfuncs_map,
            &repr_bodies,
            &rlive,
            &Opts::default(),
            None,
            None,
            Some(&rheap),
        );
        let rverified = rfunc
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&rinterns.types)
            .expect("valid")
            .into_abi_rewritten_unchanged();
        let mut rplans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            heap: &rheap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        rplans.flat_fields = Some(&rplan);
        let rinput = crate::lower::LowerInput {
            name: &rjs_name,
            body: crate::item::BodyRef::Decoded(&rbody),
            origins: None,
            interns: &rinterns,
            table: &rinterns.types,
            summary: &rsummary,
            opts: &opts,
            str_repr: crate::lower::StrWireRepr::Bytes,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            origin_object: None,
            plans: &rplans,
            ascii: None,
        };
        let ref_js = jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&rinput, &rverified)
                .expect("lower")
                .decl,
        );
        assert!(
            ref_js.contains(".id$client")
                && ref_js.contains(".id$clock")
                && !ref_js.contains(".id."),
            "heap &mut Item must access flattened .id$client / .id$clock directly:\n{ref_js}"
        );

        let script = format!(
            "'use strict';\n\
             const assert = require('node:assert/strict');\n\
             {lowered_js}\n{ref_js}\n\
             const r1 = step_item(0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF);\n\
             assert.deepStrictEqual(r1, {{ client: 4294967295, clock: 0, tag: 4294967295, high: true }});\n\
             const r2 = step_item(0x80000000, 0x7FFFFFFF, 0x80000000);\n\
             assert.deepStrictEqual(r2, {{ client: 2147483648, clock: 2147483648, tag: 2147483648, high: true }});\n\
             const r3 = step_item(42, 99, 7);\n\
             assert.deepStrictEqual(r3, {{ client: 42, clock: 100, tag: 7, high: false }});\n\
             const obj = {{ id$client: 0xFFFFFFFF, id$clock: 0xFFFFFFFF, tag: -1 }};\n\
             assert.strictEqual(bump_ref_item(obj), 0xFFFFFFFE);\n\
             assert.strictEqual(obj.id$clock, 0);\n"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node must execute");
        assert!(
            out.status.success(),
            "FlatFields x SmiU32 Node test failed:\n{}\nJS:\n{lowered_js}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn mires_collections_keys_next_in_user_crate_preserves_flat_fields_while_user_or_clone_fails_closed(
    ) {
        let mut fx = TestFixture::new();
        let unit_ty = fx.add_unit();
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );

        let id_ok = fx.add_struct(
            "IdOk",
            &[("client", u32_ty), ("clock", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let item_ok = fx.add_struct(
            "ItemOk",
            &[("id", id_ok), ("len", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let id_forged = fx.add_struct(
            "IdForged",
            &[("client", u32_ty), ("clock", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let item_forged = fx.add_struct(
            "ItemForged",
            &[("id", id_forged), ("len", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let id_key = fx.add_struct(
            "IdKey",
            &[("client", u32_ty), ("clock", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let key_struct = fx.add_struct(
            "KeyStruct",
            &[("id", id_key), ("tag", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );

        // `mires::collections::Keys<'_, KeyStruct, ItemOk>` defined in crate_id=99,
        // monomorphized in downstream user crate `"downstream_app"`.
        let add_keys_struct = |fx: &mut TestFixture, crate_id: u64, k_ty: TypeId, v_ty: TypeId| {
            let id = fx.alloc_ty();
            let sname = fx.interns.intern_str("Keys");
            let def = DefinitionId {
                crate_id,
                local_hash: fx.next_def,
            };
            fx.next_def += 1;
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![k_ty, v_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields: IndexVec::new(),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        };

        let mires_keys_ty = add_keys_struct(&mut fx, 99, key_struct, item_ok);
        let mut_mires_keys = fx.add_ref(mires_keys_ty, true, PointerForm::Thin);
        let user_keys_ty = add_keys_struct(&mut fx, 100, u32_ty, item_forged);
        let mut_user_keys = fx.add_ref(user_keys_ty, true, PointerForm::Thin);

        let p_entry = fx.interns.intern_str("downstream_app::entry");
        let p_mires_next = fx.interns.intern_str(
            "<mires::collections::Keys<'_, KeyStruct, ItemOk> as core::iter::Iterator>::next",
        );
        let p_user_next = fx.interns.intern_str(
            "<downstream_app::hash_map::Keys<'_, u32, ItemForged> as core::iter::Iterator>::next",
        );

        let f_entry = make_func(
            940,
            vec![item_ok, item_forged, key_struct],
            unit_ty,
            vec![],
            None,
        );
        let (_, sig_mires_next, f_mires_next) =
            make_func(941, vec![mut_mires_keys], unit_ty, vec![], None);
        let (_, sig_user_next, f_user_next) =
            make_func(942, vec![mut_user_keys], unit_ty, vec![], None);

        let mires_next_id = ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 941,
            },
            instantiation: 941,
        };
        let user_next_id = ItemId {
            definition: DefinitionId {
                crate_id: 100,
                local_hash: 942,
            },
            instantiation: 942,
        };

        let interns = Arc::new(fx.interns);
        let mut table = BTreeMap::new();
        let mut funcs_map: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();

        let mut add_item = |name: &str,
                            crate_name: &str,
                            debug_path: &str,
                            path_id: mires_object::jir::StrId,
                            item_id: ItemId,
                            sig: Signature,
                            func: Func,
                            is_repr: bool| {
            let js_name = JsName::new(name.to_owned());
            let body = Body::Function(FnBody {
                item: item_id,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
                .with_kind(ItemKind::Fn)
                .with_linkage(Linkage::internal());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                OriginTable::empty(path_id),
                Arc::clone(&interns),
            );
            table.insert(
                js_name.clone(),
                LinkItem {
                    name: js_name.clone(),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: debug_path.to_owned(),
                    crate_name: crate_name.to_owned(),
                    map: ItemMap::default(),
                    dts: None,
                    optimization: mires_object::item::OptimizationInfo::default(),
                    synthesized: None,
                    allocator_provider: Default::default(),
                    jir,
                },
            );
            funcs_map.insert(js_name.clone(), Ok(func));
            live.insert(js_name.clone());
            if is_repr {
                repr_bodies.insert(js_name, ());
            }
        };

        add_item(
            "entry",
            "downstream_app",
            "downstream_app::entry",
            p_entry,
            f_entry.0,
            f_entry.1,
            f_entry.2,
            false,
        );
        add_item(
            "mires_keys_next",
            "downstream_app",
            "<mires::collections::Keys<'_, KeyStruct, ItemOk> as core::iter::Iterator>::next",
            p_mires_next,
            mires_next_id,
            sig_mires_next,
            f_mires_next,
            true,
        );
        add_item(
            "user_keys_next",
            "downstream_app",
            "<downstream_app::hash_map::Keys<'_, u32, ItemForged> as core::iter::Iterator>::next",
            p_user_next,
            user_next_id,
            sig_user_next,
            f_user_next,
            true,
        );

        let plan = FlatFieldsPlan::analyze(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &Opts::default(),
            None,
            None,
        );
        assert!(
            plan.struct_layout(&interns.types, item_ok).is_some(),
            "mires::collections::Keys::next monomorphized in user crate must preserve value ItemOk flattening"
        );
        assert!(
            plan.struct_layout(&interns.types, key_struct).is_none(),
            "map key type KeyStruct must stay tainted (fail closed)"
        );
        assert!(
            plan.struct_layout(&interns.types, item_forged).is_none(),
            "non-stdlib user crate Keys::next repr_body must stay fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers size_of_val and singleton MaybeUninit transmute positive and fail-closed FlatFields cases"
    )]
    fn size_of_val_and_singleton_maybe_uninit_transmute_preserve_flat_fields_and_fail_closed() {
        let mut fx = TestFixture::new();
        let unit_ty = fx.add_unit();
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let u64_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            8,
        );

        let add_maybe_uninit = |fx: &mut TestFixture, inner: TypeId| {
            let id = fx.alloc_ty();
            let def = fx.alloc_def();
            let sname = fx.interns.intern_str("MaybeUninit");
            let vname = fx.interns.intern_str("value");
            let uname = fx.interns.intern_str("uninit");
            let sz = fx
                .interns
                .types
                .get(inner)
                .and_then(|d| d.layout.size())
                .unwrap_or(8);
            let mut fds = IndexVec::new();
            fds.push(FieldDescriptor {
                key: FieldKey::Name(uname),
                ty: unit_ty,
                offset: 0,
            });
            fds.push(FieldDescriptor {
                key: FieldKey::Name(vname),
                ty: inner,
                offset: 0,
            });
            let inner_peeled = fx.interns.types.peeled(inner);
            let mut js = JsFacts::plain(id);
            js.peeled = inner_peeled;
            js.transparent = Some(mires_object::jir::types::TransparentField {
                field: FieldIdx(1),
                ty: inner,
            });
            js.crosses_transparent_union = true;
            fx.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Union {
                        name: sname,
                        fields: fds,
                        opaque: false,
                    },
                },
                layout: LayoutFacts::sized(sz.max(1), NonZeroU64::new(8).unwrap()),
                js,
                name: Some(sname),
            });
            id
        };

        // Positive group: `ItemOk { id: IdOk, len: u32 }` inside `PeerOk`, passed through
        // `size_of_val` / `align_of_val` / `min_align_of_val` AND `Transmute(&PeerOk -> [MaybeUninit<&PeerOk>; 1])`.
        let id_ok = fx.add_struct(
            "IdOk",
            &[("client", u32_ty), ("clock", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let item_ok = fx.add_struct(
            "ItemOk",
            &[("id", id_ok), ("len", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let peer_ok = fx.add_struct(
            "PeerOk",
            &[("item", item_ok)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_peer_ok = fx.add_ref(peer_ok, false, PointerForm::Thin);
        let mu_ref_peer_ok = add_maybe_uninit(&mut fx, ref_peer_ok);
        let arr1_mu_ref_peer_ok = fx.add_array(mu_ref_peer_ok, 1, false);

        // Negative 1: mismatched singleton array transmute `&PeerBadMismatch -> [MaybeUninit<u64>; 1]`.
        let id_bad_mm = fx.add_struct(
            "IdBadMm",
            &[("client", u32_ty), ("clock", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let item_bad_mm = fx.add_struct(
            "ItemBadMm",
            &[("id", id_bad_mm), ("len", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let ref_item_bad_mm = fx.add_ref(item_bad_mm, false, PointerForm::Thin);
        let mu_u64 = add_maybe_uninit(&mut fx, u64_ty);
        let arr1_mu_u64 = fx.add_array(mu_u64, 1, false);

        // Negative 2: indirect struct value transmute `ItemBadInd -> [ItemBadInd; 1]`.
        let id_bad_ind = fx.add_struct(
            "IdBadInd",
            &[("client", u32_ty), ("clock", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let item_bad_ind = fx.add_struct(
            "ItemBadInd",
            &[("id", id_bad_ind), ("len", u32_ty)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let arr1_item_bad_ind = fx.add_array(item_bad_ind, 1, false);

        let s_size_of_val = fx.interns.intern_str("size_of_val");
        let s_align_of_val = fx.interns.intern_str("align_of_val");
        let s_min_align_of_val = fx.interns.intern_str("min_align_of_val");
        let p_fn = fx.interns.intern_str("app::driver");

        let mut b = mires_jir_ssa::repr::FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: 950,
                },
                instantiation: 950,
            },
            Signature {
                arguments: vec![ref_peer_ok, ref_item_bad_mm, item_bad_ind],
                result: unit_ty,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = mires_jir_ssa::repr::FuncBuilder::ENTRY;
        let a_peer = b.param(ref_peer_ok, OriginId(0));
        let a_bad_mm = b.param(ref_item_bad_mm, OriginId(0));
        let a_bad_ind = b.param(item_bad_ind, OriginId(0));

        // Positive intrinsics: size_of_val, align_of_val, min_align_of_val on `&PeerOk`.
        for intr in [s_size_of_val, s_align_of_val, s_min_align_of_val] {
            b.op(
                entry,
                OpKind::Intrinsic {
                    name: intr,
                    types: vec![peer_ok],
                    args: vec![a_peer],
                    fallback: None,
                    track_caller: mires_object::jir::CallerLocation::None,
                },
                u64_ty,
                OriginId(0),
            );
        }
        // Positive transmutes: `&PeerOk -> [MaybeUninit<&PeerOk>; 1]` and back.
        let wrapped = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: a_peer,
                from: ref_peer_ok,
                to: arr1_mu_ref_peer_ok,
            },
            arr1_mu_ref_peer_ok,
            OriginId(0),
        );
        b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: wrapped,
                from: arr1_mu_ref_peer_ok,
                to: ref_peer_ok,
            },
            ref_peer_ok,
            OriginId(0),
        );
        // Negative 1: mismatched singleton array transmute.
        b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: a_bad_mm,
                from: ref_item_bad_mm,
                to: arr1_mu_u64,
            },
            arr1_mu_u64,
            OriginId(0),
        );
        // Negative 2: indirect struct value into `[ItemBadInd; 1]`.
        b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: a_bad_ind,
                from: item_bad_ind,
                to: arr1_item_bad_ind,
            },
            arr1_item_bad_ind,
            OriginId(0),
        );
        b.terminate(entry, RTerm::Return(None));
        let func = b.finish();

        let interns = Arc::new(fx.interns);
        let js_name = JsName::new("driver".to_owned());
        let body = Body::Function(FnBody {
            item: func.item,
            signature: func.sig.clone(),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(func.item))
            .with_kind(ItemKind::Fn)
            .with_linkage(Linkage::internal());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            OriginTable::empty(p_fn),
            Arc::clone(&interns),
        );
        let mut table = BTreeMap::new();
        table.insert(
            js_name.clone(),
            LinkItem {
                name: js_name.clone(),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "app::driver".to_owned(),
                crate_name: String::new(),
                map: ItemMap::default(),
                dts: None,
                optimization: mires_object::item::OptimizationInfo::default(),
                synthesized: None,
                allocator_provider: Default::default(),
                jir,
            },
        );
        let mut funcs_map: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs_map.insert(js_name.clone(), Ok(func));
        let live = BTreeSet::from([js_name]);
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();

        let plan = FlatFieldsPlan::analyze(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &Opts::default(),
            None,
            None,
        );
        assert!(
            plan.struct_layout(&interns.types, item_ok).is_some(),
            "size_of_val/align_of_val and &PeerOk <-> [MaybeUninit<&PeerOk>; 1] must preserve ItemOk flattening"
        );
        assert!(
            plan.struct_layout(&interns.types, item_bad_mm).is_none(),
            "mismatched singleton array transmute must stay fail closed"
        );
        assert!(
            plan.struct_layout(&interns.types, item_bad_ind).is_none(),
            "indirect value singleton array transmute must stay fail closed"
        );
    }

    impl TestFixture {
        fn add_string(&mut self) -> TypeId {
            let id = self.alloc_ty();
            let def = self.alloc_def();
            let sname = self.interns.intern_str("String");
            let vname = self.interns.intern_str("vec");
            let u8_ty = self.add_scalar(
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                1,
            );
            let mut fds = IndexVec::new();
            fds.push(FieldDescriptor {
                key: FieldKey::Name(vname),
                ty: u8_ty,
                offset: 0,
            });
            self.interns.types.insert(TypeDescriptor {
                id,
                kind: TypeKind::Adt {
                    def,
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: sname,
                        fields: fds,
                        meta: StructMeta {
                            candidate: StructCandidate::String,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(24, NonZeroU64::new(8).unwrap())
                    .with_drop(DropKind::Structural),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(id)
                },
                name: Some(sname),
            });
            id
        }

        fn add_str_ref(&mut self) -> TypeId {
            let str_ty = self.alloc_ty();
            self.interns.types.insert(TypeDescriptor {
                id: str_ty,
                kind: TypeKind::Str,
                layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(str_ty)
                },
                name: None,
            });
            self.add_ref(str_ty, false, PointerForm::Thin)
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end UnboxedString analysis + lowering + Node execution test covers construct, as_str, len, empty, clone, set_field, move, clone_from, deref, const, and drop"
    )]
    fn unboxed_string_struct_commits_lowers_zero_alloc_and_executes_in_node() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::semantic::{
            AbiSignature, BinaryOp, CallSemantic, ConstTree, DirectItemRef, DropGlue, Signature,
            StandardOperation,
        };

        let mut fx = TestFixture::new();
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let usize_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let bool_ty = fx.add_scalar(TypeKind::Bool, 1);
        let unit_ty = fx.add_unit();
        let string_ty = fx.add_string();
        let ref_str_ty = fx.add_str_ref();
        let ref_string_ty = fx.add_ref(string_ty, false, PointerForm::Thin);
        let mut_string_ty = fx.add_ref(string_ty, true, PointerForm::Thin);

        // `Entry { key: String, value: u32 }` — NO arrays or embedded child structs!
        let entry_ty = fx.add_struct(
            "Entry",
            &[("key", string_ty), ("value", u32_ty)],
            NominalAbi::Rust,
            DropKind::Structural,
        );
        let ref_entry_ty = fx.add_ref(entry_ty, false, PointerForm::Thin);
        let raw_entry_ty = fx.add_raw_ptr(entry_ty, true);

        let sym_from_str = fx.interns.intern_str("mires_str_from_str");
        let sym_as_str = fx.interns.intern_str("mires_str_as_str");
        let sym_deref_str = fx.interns.intern_str("String_deref");
        let sym_len = fx.interns.intern_str("mires_str_len");
        let sym_clone_from = fx.interns.intern_str("mires_str_clone_from");
        let sym_drop_str = fx.interns.intern_str("drop_in_place_String");
        let p_fn = fx.interns.intern_str("app::entry_ops");

        let mk_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };
        let mk_callee = |h: u64, sym| RCallee::Direct {
            item: mk_id(h),
            link_name: sym,
        };

        // 1. `make_entry(s: &str, v: u32) -> Entry`: `NativeStrFromStr(s)` -> `Aggregate(Entry)`.
        let fn_make = {
            let mut b = FuncBuilder::new(
                mk_id(1001),
                Signature {
                    arguments: vec![ref_str_ty, u32_ty],
                    result: entry_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_s = b.param(ref_str_ty, OriginId(0));
            let p_v = b.param(u32_ty, OriginId(0));
            let owned = b.op(
                e,
                OpKind::Call {
                    callee: mk_callee(2001, sym_from_str),
                    args: vec![p_s],
                    track_caller: mires_object::jir::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromStr),
                },
                string_ty,
                OriginId(0),
            );
            let agg = b.op(
                e,
                OpKind::Aggregate {
                    ty: entry_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![owned, p_v],
                },
                entry_ty,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(agg)));
            b.finish()
        };

        // 2. `read_key_str(e: &Entry) -> &str`: `&e.key` -> `NativeStrAsStr`.
        let fn_as_str = {
            let mut b = FuncBuilder::new(
                mk_id(1002),
                Signature {
                    arguments: vec![ref_entry_ty],
                    result: ref_str_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_e = b.param(ref_entry_ty, OriginId(0));
            let r_key = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_e),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: string_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_string_ty,
                OriginId(0),
            );
            let s = b.op(
                e,
                OpKind::Call {
                    callee: mk_callee(2002, sym_as_str),
                    args: vec![r_key],
                    track_caller: mires_object::jir::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
                },
                ref_str_ty,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(s)));
            b.finish()
        };

        // 3. `read_len_and_deref(e: &Entry) -> usize`: exercises `Copy`, reborrow `[Deref]`,
        //    `StringAsStr`, and `NativeStrLen` (unfused multi-use borrow!).
        let fn_len = {
            let mut b = FuncBuilder::new(
                mk_id(1003),
                Signature {
                    arguments: vec![ref_entry_ty],
                    result: usize_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_e = b.param(ref_entry_ty, OriginId(0));
            let r_key = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_e),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: string_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_string_ty,
                OriginId(0),
            );
            let r_copy = b.op(e, OpKind::Copy(r_key), ref_string_ty, OriginId(0));
            let r_reborrow = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(r_copy),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                ref_string_ty,
                OriginId(0),
            );
            let _deref_s = b.op(
                e,
                OpKind::Call {
                    callee: mk_callee(2003, sym_deref_str),
                    args: vec![r_key],
                    track_caller: mires_object::jir::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StringAsStr),
                },
                ref_str_ty,
                OriginId(0),
            );
            let len = b.op(
                e,
                OpKind::Call {
                    callee: mk_callee(2004, sym_len),
                    args: vec![r_reborrow],
                    track_caller: mires_object::jir::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrLen),
                },
                usize_ty,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(len)));
            b.finish()
        };

        // 4. `is_empty_key(e: &Entry) -> bool`: `NativeStrLen(&e.key) == 0`.
        let fn_is_empty = {
            let mut b = FuncBuilder::new(
                mk_id(1004),
                Signature {
                    arguments: vec![ref_entry_ty],
                    result: bool_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_e = b.param(ref_entry_ty, OriginId(0));
            let r_key = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_e),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: string_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_string_ty,
                OriginId(0),
            );
            let len = b.op(
                e,
                OpKind::Call {
                    callee: mk_callee(2004, sym_len),
                    args: vec![r_key],
                    track_caller: mires_object::jir::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrLen),
                },
                usize_ty,
                OriginId(0),
            );
            let zero = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                OriginId(0),
            );
            let eq = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: len,
                    r: zero,
                    ty: usize_ty,
                },
                bool_ty,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(eq)));
            b.finish()
        };

        // 5. `clone_entry(e: &Entry) -> Entry`: `NativeStrAsStr(&e.key)` -> `NativeStrFromStr` -> `Aggregate`.
        let fn_clone_entry = {
            let mut b = FuncBuilder::new(
                mk_id(1005),
                Signature {
                    arguments: vec![ref_entry_ty],
                    result: entry_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_e = b.param(ref_entry_ty, OriginId(0));
            let r_key = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_e),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: string_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_string_ty,
                OriginId(0),
            );
            let s = b.op(
                e,
                OpKind::Call {
                    callee: mk_callee(2002, sym_as_str),
                    args: vec![r_key],
                    track_caller: mires_object::jir::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
                },
                ref_str_ty,
                OriginId(0),
            );
            let cloned_k = b.op(
                e,
                OpKind::Call {
                    callee: mk_callee(2001, sym_from_str),
                    args: vec![s],
                    track_caller: mires_object::jir::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromStr),
                },
                string_ty,
                OriginId(0),
            );
            let deref_e = b.op(e, OpKind::Deref(p_e), entry_ty, OriginId(0));
            let val = b.op(
                e,
                OpKind::Field {
                    base: deref_e,
                    variant: None,
                    field: 1,
                },
                u32_ty,
                OriginId(0),
            );
            let out = b.op(
                e,
                OpKind::Aggregate {
                    ty: entry_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![cloned_k, val],
                },
                entry_ty,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(out)));
            b.finish()
        };

        // 6. `set_and_extract(e: Entry, s2: &str) -> String`: `SetField(e, 0, from_str(s2))` -> `Field(e, 0)`.
        let fn_set_extract = {
            let mut b = FuncBuilder::new(
                mk_id(1006),
                Signature {
                    arguments: vec![entry_ty, ref_str_ty],
                    result: string_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_e = b.param(entry_ty, OriginId(0));
            let p_s = b.param(ref_str_ty, OriginId(0));
            let owned = b.op(
                e,
                OpKind::Call {
                    callee: mk_callee(2001, sym_from_str),
                    args: vec![p_s],
                    track_caller: mires_object::jir::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromStr),
                },
                string_ty,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::SetField {
                    base: p_e,
                    variant: None,
                    field: 0,
                    v: owned,
                },
                OriginId(0),
            );
            let moved_k = b.op(
                e,
                OpKind::Field {
                    base: p_e,
                    variant: None,
                    field: 0,
                },
                string_ty,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(moved_k)));
            b.finish()
        };

        // 7. `clone_from_entry(dst: &mut String, e: &Entry)`: `NativeStrCloneFrom(dst, &e.key)`.
        let fn_clone_from = {
            let mut b = FuncBuilder::new(
                mk_id(1007),
                Signature {
                    arguments: vec![mut_string_ty, ref_entry_ty],
                    result: unit_ty,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_dst = b.param(mut_string_ty, OriginId(0));
            let p_e = b.param(ref_entry_ty, OriginId(0));
            let r_key = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_e),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: string_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_string_ty,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: mk_callee(2005, sym_clone_from),
                    args: vec![p_dst, r_key],
                    track_caller: mires_object::jir::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrCloneFrom),
                },
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };

        // 8. `const_entry() -> Entry`: `ConstTree::Aggregate([Aggregate([]), Scalar(7)])`.
        let fn_const_entry = {
            let mut b = FuncBuilder::new(
                mk_id(1008),
                Signature {
                    arguments: vec![],
                    result: entry_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = FuncBuilder::ENTRY;
            let c = b.op(
                e,
                OpKind::Const(ConstTree::Aggregate(vec![
                    ConstTree::Aggregate(vec![]),
                    ConstTree::Scalar {
                        bits: 7,
                        width: IntWidth::W32,
                    },
                ])),
                entry_ty,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(c)));
            b.finish()
        };

        // 9. `drop_entry(p: *mut Entry)`: drops `(*p).key` via `DropGlue::Direct(drop_String)`.
        let fn_drop_entry = {
            let mut b = FuncBuilder::new(
                mk_id(1009),
                Signature {
                    arguments: vec![raw_entry_ty],
                    result: unit_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_raw = b.param(raw_entry_ty, OriginId(0));
            b.effect(
                e,
                OpKind::Drop {
                    root: Root::Value(p_raw),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: string_ty,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: mk_id(2006),
                        link_name: sym_drop_str,
                    }),
                },
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };

        let interns = Arc::new(fx.interns);
        let mut table = BTreeMap::new();
        let mut funcs_map: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        let all_fns = vec![
            ("make_entry", fn_make),
            ("read_key_str", fn_as_str),
            ("read_len_and_deref", fn_len),
            ("is_empty_key", fn_is_empty),
            ("clone_entry", fn_clone_entry),
            ("set_and_extract", fn_set_extract),
            ("clone_from_entry", fn_clone_from),
            ("const_entry", fn_const_entry),
            ("drop_entry", fn_drop_entry),
        ];
        for (name, func) in &all_fns {
            let js_name = JsName::new((*name).to_owned());
            let body = Body::Function(FnBody {
                item: func.item,
                signature: func.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(func.item))
                .with_kind(ItemKind::Fn)
                .with_linkage(Linkage::internal());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                OriginTable::empty(p_fn),
                Arc::clone(&interns),
            );
            table.insert(
                js_name.clone(),
                LinkItem {
                    name: js_name.clone(),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: format!("app::{name}"),
                    crate_name: String::new(),
                    map: ItemMap::default(),
                    dts: None,
                    optimization: mires_object::item::OptimizationInfo::default(),
                    synthesized: None,
                    allocator_provider: Default::default(),
                    jir,
                },
            );
            funcs_map.insert(js_name.clone(), Ok(func.clone()));
            live.insert(js_name);
        }
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();

        // A. Fail-closed gates: `!native_string_enabled` and `string_capacity_observed == true`.
        let heap_no_nstr = HeapPlan::default()
            .with_native_string(false)
            .with_string_capacity_observed(false);
        let plan_no_nstr = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &Opts::default(),
            None,
            None,
            Some(&heap_no_nstr),
        );
        assert!(
            plan_no_nstr
                .struct_layout(&interns.types, entry_ty)
                .is_none(),
            "!native_string_enabled must NOT commit UnboxedString"
        );

        let heap_cap_obs = HeapPlan::default()
            .with_native_string(true)
            .with_string_capacity_observed(true);
        let plan_cap_obs = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &Opts::default(),
            None,
            None,
            Some(&heap_cap_obs),
        );
        assert!(
            plan_cap_obs
                .struct_layout(&interns.types, entry_ty)
                .is_none(),
            "string_capacity_observed == true must NOT commit UnboxedString"
        );

        // B. Positive commit: `native_string_enabled() && !string_capacity_observed()`.
        let heap = HeapPlan::default()
            .with_native_string(true)
            .with_string_capacity_observed(false);
        let plan = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &Opts::default(),
            None,
            None,
            Some(&heap),
        );
        let layout = plan
            .struct_layout(&interns.types, entry_ty)
            .expect("Entry with read-only String field must commit in FlatFieldsPlan");
        assert!(
            matches!(
                layout.field(0),
                Some(FlatStructField::UnboxedString { key, .. }) if key == "key"
            ),
            "Entry.key must be FlatStructField::UnboxedString, got {:?}",
            layout.field(0)
        );
        assert!(
            matches!(
                layout.field(1),
                Some(FlatStructField::Direct { key, .. }) if key == "value"
            ),
            "Entry.value must stay Direct, got {:?}",
            layout.field(1)
        );

        // C. Lower every function and verify emitted JS has ZERO `{ s: ... }` wrappers on
        //    construction/clone/as_str/len/is_empty/clone_from, AND verify HostUtf16 len vs empty.
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let items = crate::lower::js::host::ItemIndex::new();
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let mut plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        plans.flat_fields = Some(&plan);

        let lower_one = |name: &str, func: &Func, str_repr: crate::lower::StrWireRepr| -> String {
            let js_name = JsName::new(name.to_owned());
            let body = Body::Function(FnBody {
                item: func.item,
                signature: func.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(func.item))
                .with_kind(ItemKind::Fn)
                .with_linkage(Linkage::internal());
            let verified = func
                .clone()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("valid")
                .into_abi_rewritten_unchanged();
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let mut js_decls = BTreeMap::new();
        for (name, func) in &all_fns {
            js_decls.insert(
                *name,
                lower_one(name, func, crate::lower::StrWireRepr::Bytes),
            );
        }

        let make_js = &js_decls["make_entry"];
        assert!(
            !make_js.contains("{ s:") && !make_js.contains(".s"),
            "make_entry must unwrap NativeStrFromStr directly with zero {{ s }} wrapper:\n{make_js}"
        );
        let as_str_js = &js_decls["read_key_str"];
        assert!(
            as_str_js.contains(".key") && !as_str_js.contains(".s"),
            "read_key_str must read bare .key with zero .s indirection:\n{as_str_js}"
        );
        let len_js = &js_decls["read_len_and_deref"];
        assert!(
            !len_js.contains(".s") && len_js.contains(".length"),
            "read_len_and_deref must read bare .key.length across Copy/reborrow with zero .s:\n{len_js}"
        );
        let clone_js = &js_decls["clone_entry"];
        assert!(
            !clone_js.contains("{ s:") && !clone_js.contains(".s"),
            "clone_entry must clone directly into bare .key with zero {{ s }} wrapper:\n{clone_js}"
        );
        let set_ext_js = &js_decls["set_and_extract"];
        assert!(
            set_ext_js.contains("{ s:"),
            "set_and_extract moving Field(e, 0) out as owned String must wrap {{ s: ... }}:\n{set_ext_js}"
        );
        let clone_from_js = &js_decls["clone_from_entry"];
        assert!(
            clone_from_js.contains(".s =") && !clone_from_js.contains(".key.s"),
            "clone_from_entry must assign dst.s = e.key without .s on e.key:\n{clone_from_js}"
        );
        let const_js = &js_decls["const_entry"];
        assert!(
            const_js.contains(r#"key: """#) && !const_js.contains("{ s:"),
            "const_entry must emit bare empty string for UnboxedString field:\n{const_js}"
        );

        // D. Verify HostUtf16 mode: exact UTF-8 byte length uses `__rt.utf8_byte_len`, while
        //    `is_empty_key` uses direct `.length === 0`.
        let host_len_js = lower_one(
            "read_len_and_deref",
            &all_fns[2].1,
            crate::lower::StrWireRepr::HostUtf16,
        );
        assert!(
            host_len_js.contains("utf8_byte_len") && !host_len_js.contains(".s"),
            "HostUtf16 NativeStrLen on UnboxedString must call utf8_byte_len directly on bare string:\n{host_len_js}"
        );
        let host_empty_js = lower_one(
            "is_empty_key",
            &all_fns[3].1,
            crate::lower::StrWireRepr::HostUtf16,
        );
        assert!(
            !host_empty_js.contains("utf8_byte_len")
                && host_empty_js.contains(".length")
                && !host_empty_js.contains(".s"),
            "HostUtf16 is_empty_key on UnboxedString must use .length === 0 with zero helper call:\n{host_empty_js}"
        );

        // E. Execute all lowered functions in Node and check runtime semantics end-to-end!
        let mut script = String::new();
        for js in js_decls.values() {
            script.push_str(js);
            script.push('\n');
        }
        script.push_str(
            r#"
const e = make_entry("hello", 42);
if (typeof e.key !== "string" || e.key !== "hello" || e.value !== 42) throw new Error("bad make_entry: " + JSON.stringify(e));
if (read_key_str(e) !== "hello") throw new Error("bad read_key_str");
if (read_len_and_deref(e) !== 5) throw new Error("bad len");
if (is_empty_key(e) !== false) throw new Error("bad is_empty false");
const c = const_entry();
if (typeof c.key !== "string" || c.key !== "" || c.value !== 7) throw new Error("bad const_entry: " + JSON.stringify(c));
if (is_empty_key(c) !== true) throw new Error("bad is_empty true");
const cloned = clone_entry(e);
if (typeof cloned.key !== "string" || cloned.key !== "hello" || cloned.value !== 42) throw new Error("bad clone_entry");
const dst = { s: "old" };
clone_from_entry(dst, e);
if (dst.s !== "hello") throw new Error("bad clone_from_entry: " + JSON.stringify(dst));
const moved = set_and_extract(cloned, "world");
if (typeof moved !== "object" || moved.s !== "world" || cloned.key !== "world") throw new Error("bad set_and_extract: " + JSON.stringify({ moved, cloned }));
drop_entry(e);
console.log("OK");
"#,
        );
        let output = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node execution");
        assert!(
            output.status.success(),
            "Node failed:\nstdout={}\nstderr={}\nscript:\n{script}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "OK");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "fail-closed audit test covers mutable borrow, raw view, escaping call, escaping return, and per-field partial unboxing"
    )]
    fn unboxed_string_fails_closed_on_mut_borrow_raw_view_and_escaping_ref() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::semantic::{
            AbiSignature, CallSemantic, Signature, StandardOperation,
        };

        let mut fx = TestFixture::new();
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let unit_ty = fx.add_unit();
        let string_ty = fx.add_string();
        let ref_str_ty = fx.add_str_ref();
        let ref_string_ty = fx.add_ref(string_ty, false, PointerForm::Thin);
        let mut_string_ty = fx.add_ref(string_ty, true, PointerForm::Thin);
        let raw_string_ty = fx.add_raw_ptr(string_ty, false);

        let s_mut_disq = fx.add_struct(
            "MutBorrowed",
            &[("s", string_ty), ("x", u32_ty)],
            NominalAbi::Rust,
            DropKind::Structural,
        );
        let s_raw_disq = fx.add_struct(
            "RawViewed",
            &[("s", string_ty), ("x", u32_ty)],
            NominalAbi::Rust,
            DropKind::Structural,
        );
        let s_call_disq = fx.add_struct(
            "EscapingCall",
            &[("s", string_ty), ("x", u32_ty)],
            NominalAbi::Rust,
            DropKind::Structural,
        );
        let s_ret_disq = fx.add_struct(
            "EscapingReturn",
            &[("s", string_ty), ("x", u32_ty)],
            NominalAbi::Rust,
            DropKind::Structural,
        );
        let s_partial = fx.add_struct(
            "PartialStruct",
            &[("ro", string_ty), ("rw", string_ty), ("x", u32_ty)],
            NominalAbi::Rust,
            DropKind::Structural,
        );

        let mut_s_mut = fx.add_ref(s_mut_disq, true, PointerForm::Thin);
        let ref_s_raw = fx.add_ref(s_raw_disq, false, PointerForm::Thin);
        let ref_s_call = fx.add_ref(s_call_disq, false, PointerForm::Thin);
        let ref_s_ret = fx.add_ref(s_ret_disq, false, PointerForm::Thin);
        let mut_s_partial = fx.add_ref(s_partial, true, PointerForm::Thin);

        let sym_push_str = fx.interns.intern_str("mires_str_push_str");
        let sym_as_str = fx.interns.intern_str("mires_str_as_str");
        let sym_inspect = fx.interns.intern_str("user_inspect_string");
        let p_fn = fx.interns.intern_str("app::audit_cases");

        let mk_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };

        let mut b = FuncBuilder::new(
            mk_id(3001),
            Signature {
                arguments: vec![
                    mut_s_mut,
                    ref_s_raw,
                    ref_s_call,
                    ref_s_ret,
                    mut_s_partial,
                    ref_str_ty,
                ],
                result: ref_string_ty,
                abi: AbiSignature {
                    parameters: 6,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_mut = b.param(mut_s_mut, OriginId(0));
        let p_raw = b.param(ref_s_raw, OriginId(0));
        let p_call = b.param(ref_s_call, OriginId(0));
        let p_ret = b.param(ref_s_ret, OriginId(0));
        let p_part = b.param(mut_s_partial, OriginId(0));
        let p_arg_str = b.param(ref_str_ty, OriginId(0));

        // 1. Mutable borrow + NativeStrPushStr disqualifies `MutBorrowed.s`.
        let r_mut = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_mut),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: string_ty,
                    },
                ],
                mutable: true,
            },
            mut_string_ty,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4001),
                    link_name: sym_push_str,
                },
                args: vec![r_mut, p_arg_str],
                track_caller: mires_object::jir::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrPushStr),
            },
            OriginId(0),
        );

        // 2. RawView disqualifies `RawViewed.s`.
        let _r_raw = b.op(
            e,
            OpKind::RawView {
                root: Root::Value(p_raw),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: string_ty,
                    },
                ],
                mutable: false,
            },
            raw_string_ty,
            OriginId(0),
        );

        // 3. Escaping `&EscapingCall.s` into arbitrary Ordinary call disqualifies `EscapingCall.s`.
        let r_call = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_call),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: string_ty,
                    },
                ],
                mutable: false,
            },
            ref_string_ty,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4002),
                    link_name: sym_inspect,
                },
                args: vec![r_call],
                track_caller: mires_object::jir::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            OriginId(0),
        );

        // 4. `PartialStruct`: `ro` only uses `NativeStrAsStr`, `rw` uses `&mut` + `push_str`.
        let r_part_ro = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_part),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: string_ty,
                    },
                ],
                mutable: false,
            },
            ref_string_ty,
            OriginId(0),
        );
        let _ = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4003),
                    link_name: sym_as_str,
                },
                args: vec![r_part_ro],
                track_caller: mires_object::jir::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
            },
            ref_str_ty,
            OriginId(0),
        );
        let r_part_rw = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_part),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: string_ty,
                    },
                ],
                mutable: true,
            },
            mut_string_ty,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4001),
                    link_name: sym_push_str,
                },
                args: vec![r_part_rw, p_arg_str],
                track_caller: mires_object::jir::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeStrPushStr),
            },
            OriginId(0),
        );

        // 5. Returning `&EscapingReturn.s` disqualifies `EscapingReturn.s`.
        let r_ret = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_ret),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: string_ty,
                    },
                ],
                mutable: false,
            },
            ref_string_ty,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(r_ret)));
        let func = b.finish();

        // Also define `user_inspect_string` so live table is complete and non-opaque.
        let inspect_fn = {
            let mut ib = FuncBuilder::new(
                mk_id(4002),
                Signature {
                    arguments: vec![ref_string_ty],
                    result: unit_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let ie = FuncBuilder::ENTRY;
            let _ = ib.param(ref_string_ty, OriginId(0));
            ib.terminate(ie, RTerm::Return(None));
            ib.finish()
        };

        let interns = Arc::new(fx.interns);
        let mut table = BTreeMap::new();
        let mut funcs_map: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        for (name, f) in [("audit_cases", func), ("user_inspect_string", inspect_fn)] {
            let js_name = JsName::new(name.to_owned());
            let body = Body::Function(FnBody {
                item: f.item,
                signature: f.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(f.item))
                .with_kind(ItemKind::Fn)
                .with_linkage(Linkage::internal());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                OriginTable::empty(p_fn),
                Arc::clone(&interns),
            );
            table.insert(
                js_name.clone(),
                LinkItem {
                    name: js_name.clone(),
                    kind: ItemKind::Fn,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: format!("app::{name}"),
                    crate_name: String::new(),
                    map: ItemMap::default(),
                    dts: None,
                    optimization: mires_object::item::OptimizationInfo::default(),
                    synthesized: None,
                    allocator_provider: Default::default(),
                    jir,
                },
            );
            funcs_map.insert(js_name.clone(), Ok(f));
            live.insert(js_name);
        }
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        let heap = HeapPlan::default()
            .with_native_string(true)
            .with_string_capacity_observed(false);
        let plan = FlatFieldsPlan::analyze_with_heap(
            &table,
            &funcs_map,
            &repr_bodies,
            &live,
            &Opts::default(),
            None,
            None,
            Some(&heap),
        );

        assert!(
            plan.struct_layout(&interns.types, s_mut_disq).is_none(),
            "mutable borrow &mut s.s must disqualify UnboxedString"
        );
        assert!(
            plan.struct_layout(&interns.types, s_raw_disq).is_none(),
            "RawView on s.s must disqualify UnboxedString"
        );
        assert!(
            plan.struct_layout(&interns.types, s_call_disq).is_none(),
            "escaping &s.s into arbitrary call must disqualify UnboxedString"
        );
        assert!(
            plan.struct_layout(&interns.types, s_ret_disq).is_none(),
            "returning &s.s must disqualify UnboxedString"
        );

        let partial = plan
            .struct_layout(&interns.types, s_partial)
            .expect("PartialStruct must still commit its read-only String field");
        assert!(
            matches!(
                partial.field(0),
                Some(FlatStructField::UnboxedString { key, .. }) if key == "ro"
            ),
            "PartialStruct.ro must be UnboxedString, got {:?}",
            partial.field(0)
        );
        assert!(
            matches!(
                partial.field(1),
                Some(FlatStructField::Direct { key, .. }) if key == "rw"
            ),
            "PartialStruct.rw must fail closed to Direct, got {:?}",
            partial.field(1)
        );
    }

    #[test]
    fn unboxed_string_deref_wraps_both_fused_and_unfused() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::semantic::{AbiSignature, Signature};

        let mut fx = TestFixture::new();
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let string_ty = fx.add_string();
        let ref_string_ty = fx.add_ref(string_ty, false, PointerForm::Thin);
        let entry_ty = fx.add_struct(
            "Entry",
            &[("key", string_ty), ("val", u32_ty)],
            NominalAbi::Rust,
            DropKind::Structural,
        );
        let ref_entry_ty = fx.add_ref(entry_ty, false, PointerForm::Thin);
        let pair_ty = fx.add_struct(
            "Pair",
            &[("a", string_ty), ("b", string_ty)],
            NominalAbi::Rust,
            DropKind::Structural,
        );
        let p_fn = fx.interns.intern_str("app::deref_check");

        let mk_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };

        // Fused single-use `BorrowView(&e.key)` -> `Deref`.
        let fn_fused = {
            let mut b = FuncBuilder::new(
                mk_id(5001),
                Signature {
                    arguments: vec![ref_entry_ty],
                    result: string_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_e = b.param(ref_entry_ty, OriginId(0));
            let r = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_e),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: string_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_string_ty,
                OriginId(0),
            );
            let d = b.op(e, OpKind::Deref(r), string_ty, OriginId(0));
            b.terminate(e, RTerm::Return(Some(d)));
            b.finish()
        };

        // Unfused multi-use `BorrowView(&e.key)` -> two `Deref`s into `Pair`.
        let fn_unfused = {
            let mut b = FuncBuilder::new(
                mk_id(5002),
                Signature {
                    arguments: vec![ref_entry_ty],
                    result: pair_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_e = b.param(ref_entry_ty, OriginId(0));
            let r = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_e),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: string_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_string_ty,
                OriginId(0),
            );
            let d1 = b.op(e, OpKind::Deref(r), string_ty, OriginId(0));
            let d2 = b.op(e, OpKind::Deref(r), string_ty, OriginId(0));
            let out = b.op(
                e,
                OpKind::Aggregate {
                    ty: pair_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![d1, d2],
                },
                pair_ty,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(out)));
            b.finish()
        };

        let interns = Arc::new(fx.interns);
        let heap = HeapPlan::default()
            .with_native_string(true)
            .with_string_capacity_observed(false);
        let mut entries = BTreeMap::new();
        entries.insert(
            entry_ty,
            FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
                fields: vec![
                    FlatStructField::UnboxedString {
                        key: "key".into(),
                        ty: string_ty,
                    },
                    FlatStructField::Direct {
                        key: "val".into(),
                        ty: u32_ty,
                    },
                ],
                total_js_keys: 2,
            }),
        );
        let plan = FlatFieldsPlan::from_entries(entries);
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let items = crate::lower::js::host::ItemIndex::new();
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let mut plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        plans.flat_fields = Some(&plan);

        let lower_fn = |name: &str, f: &Func| -> String {
            let js_name = JsName::new(name.to_owned());
            let body = Body::Function(FnBody {
                item: f.item,
                signature: f.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
            });
            let summary = ItemSummary::synthetic_available(js_name.clone(), Some(f.item))
                .with_kind(ItemKind::Fn)
                .with_linkage(Linkage::internal());
            let _ = p_fn;
            let verified = f
                .clone()
                .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
                .expect("valid")
                .into_abi_rewritten_unchanged();
            let input = crate::lower::LowerInput {
                name: &js_name,
                body: crate::item::BodyRef::Decoded(&body),
                origins: None,
                interns: &interns,
                table: &interns.types,
                summary: &summary,
                opts: &opts,
                str_repr: crate::lower::StrWireRepr::Bytes,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                origin_object: None,
                plans: &plans,
                ascii: None,
            };
            jsast::stmt_to_string(
                &crate::lower::lower_func_probe(&input, &verified)
                    .expect("lower")
                    .decl,
            )
        };

        let fused_js = lower_fn("deref_fused", &fn_fused);
        let unfused_js = lower_fn("deref_unfused", &fn_unfused);
        assert!(
            fused_js.contains("{ s:") && fused_js.contains(".key"),
            "fused Deref of UnboxedString borrow must wrap {{ s: e.key }}:\n{fused_js}"
        );
        assert!(
            unfused_js.contains("{ s:"),
            "unfused multi-use Deref of UnboxedString borrow must wrap {{ s: r }}:\n{unfused_js}"
        );

        let script = format!(
            "{fused_js}\n{unfused_js}\n\
            const e = {{ key: \"abc\", val: 1 }};\n\
            const f = deref_fused(e);\n\
            const u = deref_unfused(e);\n\
            if (f.s !== \"abc\" || u.a.s !== \"abc\" || u.b.s !== \"abc\") throw new Error(JSON.stringify({{ f, u }}));\n\
            console.log(\"OK\");\n"
        );
        let output = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node execution");
        assert!(
            output.status.success(),
            "Node failed:\nstdout={}\nstderr={}\nscript:\n{script}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "OK");
    }

    #[test]
    fn unboxed_string_inside_flat_struct_direct_leaf_field_chain_wraps_in_node() {
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::jir::semantic::{AbiSignature, Signature};

        let mut fx = TestFixture::new();
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let string_ty = fx.add_string();
        let entry_ty = fx.add_struct(
            "Entry",
            &[("key", string_ty), ("val", u32_ty)],
            NominalAbi::Rust,
            DropKind::Structural,
        );
        let inner_ty = fx.add_struct(
            "Inner",
            &[("entry", entry_ty), ("tag", u32_ty)],
            NominalAbi::Rust,
            DropKind::Structural,
        );
        let outer_ty = fx.add_struct(
            "Outer",
            &[("inner", inner_ty), ("flag", u32_ty)],
            NominalAbi::Rust,
            DropKind::Structural,
        );

        let mk_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };

        // `extract_nested_key(o: Outer) -> String`: inline Field chain
        // `Field(Field(Field(o, 0 /* inner */), 0 /* entry */), 0 /* key */)`.
        let fn_nested = {
            let mut b = FuncBuilder::new(
                mk_id(4001),
                Signature {
                    arguments: vec![outer_ty],
                    result: string_ty,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_o = b.param(outer_ty, OriginId(0));
            let f_inner = b.op(
                e,
                OpKind::Field {
                    base: p_o,
                    variant: None,
                    field: 0,
                },
                inner_ty,
                OriginId(0),
            );
            let f_entry = b.op(
                e,
                OpKind::Field {
                    base: f_inner,
                    variant: None,
                    field: 0,
                },
                entry_ty,
                OriginId(0),
            );
            let f_key = b.op(
                e,
                OpKind::Field {
                    base: f_entry,
                    variant: None,
                    field: 0,
                },
                string_ty,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(f_key)));
            b.finish()
        };

        let interns = Arc::new(fx.interns);
        let heap = HeapPlan::default()
            .with_native_string(true)
            .with_string_capacity_observed(false);
        let mut entries = BTreeMap::new();
        entries.insert(
            entry_ty,
            FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
                fields: vec![
                    FlatStructField::UnboxedString {
                        key: "key".into(),
                        ty: string_ty,
                    },
                    FlatStructField::Direct {
                        key: "val".into(),
                        ty: u32_ty,
                    },
                ],
                total_js_keys: 2,
            }),
        );
        entries.insert(
            outer_ty,
            FlatFieldsEntry::FlattenedStruct(FlatStructLayout {
                fields: vec![
                    FlatStructField::FlatStruct {
                        prefix: "inner".into(),
                        child_ty: inner_ty,
                        child_is_flattened: false,
                        leaves: vec![
                            FlatLeaf {
                                suffix: "entry".into(),
                                full_key: "inner$entry".into(),
                                ty: entry_ty,
                                kind: FlatLeafKind::NullNicheOrRef,
                                path: vec![FlatStep::Field(0)],
                            },
                            FlatLeaf {
                                suffix: "tag".into(),
                                full_key: "inner$tag".into(),
                                ty: u32_ty,
                                kind: FlatLeafKind::DirectScalar,
                                path: vec![FlatStep::Field(1)],
                            },
                        ],
                    },
                    FlatStructField::Direct {
                        key: "flag".into(),
                        ty: u32_ty,
                    },
                ],
                total_js_keys: 3,
            }),
        );
        let plan = FlatFieldsPlan::from_entries(entries);
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let items = crate::lower::js::host::ItemIndex::new();
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let mut plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        plans.flat_fields = Some(&plan);

        let js_name = JsName::new("extract_nested_key".to_owned());
        let body = Body::Function(FnBody {
            item: fn_nested.item,
            signature: fn_nested.sig.clone(),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(fn_nested.item))
            .with_kind(ItemKind::Fn)
            .with_linkage(Linkage::internal());
        let verified = fn_nested
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("valid")
            .into_abi_rewritten_unchanged();
        let input = crate::lower::LowerInput {
            name: &js_name,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            summary: &summary,
            opts: &opts,
            str_repr: crate::lower::StrWireRepr::Bytes,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            origin_object: None,
            plans: &plans,
            ascii: None,
        };
        let js = jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        );
        assert!(
            js.contains("{ s:") && js.contains("inner$entry") && js.contains(".key"),
            "nested FlatStruct -> Direct(Entry) -> UnboxedString(key) Field chain must wrap {{ s: o.inner$entry.key }}:\n{js}"
        );

        let script = format!(
            "{js}\n\
            const o = {{ inner$entry: {{ key: \"nested\", val: 9 }}, inner$tag: 1, flag: 2 }};\n\
            const res = extract_nested_key(o);\n\
            if (typeof res !== \"object\" || res.s !== \"nested\") throw new Error(JSON.stringify(res));\n\
            console.log(\"OK\");\n"
        );
        let output = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .output()
            .expect("node execution");
        assert!(
            output.status.success(),
            "Node failed:\nstdout={}\nstderr={}\nscript:\n{script}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "OK");
    }

    #[test]
    fn unsized_tail_coercion_and_array_subslice_disqualify_scalarized_arrays() {
        let mut fx = TestFixture::new();
        let u32_ty = fx.add_scalar(
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        );
        let arr3 = fx.add_array(u32_ty, 3, false);
        let arr4 = fx.add_array(u32_ty, 4, false);
        let arr2 = fx.add_array(u32_ty, 2, false);
        let slice_u32 = fx.add_slice(u32_ty);

        let rc_inner_arr3 = fx.add_struct(
            "RcInnerArr3",
            &[("strong", u32_ty), ("value", arr3)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let rc_inner_slice = fx.add_struct(
            "RcInnerSlice",
            &[("strong", u32_ty), ("value", slice_u32)],
            NominalAbi::Rust,
            DropKind::None,
        );
        let raw_rc_arr3 = fx.add_raw_ptr(rc_inner_arr3, false);
        let raw_rc_slice = fx.add_raw_ptr(rc_inner_slice, false);
        let ref_arr4 = fx.add_ref(arr4, true, PointerForm::Thin);
        let ref_arr2 = fx.add_ref(arr2, true, PointerForm::Thin);

        // 1. `*const RcInner<[u32; 3]> -> *const RcInner<[u32]>` unsized-tail coercion must
        //    disqualify `[u32; 3]` from `StandaloneArray`.
        let fn_unsize = make_func(
            5001,
            vec![raw_rc_arr3],
            raw_rc_slice,
            vec![(
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ValueId(0),
                    from: raw_rc_arr3,
                    to: raw_rc_slice,
                },
                Some(raw_rc_slice),
            )],
            Some(ValueId(1)),
        );

        // 2. `Proj::Subslice { from: 1, to: 1, from_end: true }` on `&mut [u32; 4]` producing
        //    `&mut [u32; 2]` must disqualify BOTH `[u32; 4]` and `[u32; 2]`.
        let fn_subslice = make_func(
            5002,
            vec![ref_arr4],
            ref_arr2,
            vec![(
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Subslice {
                            from: 1,
                            to: 1,
                            from_end: true,
                        },
                    ],
                    mutable: true,
                },
                Some(ref_arr2),
            )],
            Some(ValueId(1)),
        );

        let interns = Arc::new(fx.interns);
        let plan = run_analyze(
            Arc::clone(&interns),
            vec![
                ("unsize_tail", true, BodySemantic::Ordinary, fn_unsize),
                ("subslice_arr", true, BodySemantic::Ordinary, fn_subslice),
            ],
            None,
            None,
        );

        assert!(
            plan.standalone_array(&interns.types, arr3).is_none(),
            "unsized-tail coercion `*const RcInner<[u32; 3]> -> *const RcInner<[u32]>` must disqualify `[u32; 3]`"
        );
        assert!(
            plan.standalone_array(&interns.types, arr4).is_none(),
            "Proj::Subslice on `[u32; 4]` must disqualify `[u32; 4]`"
        );
        assert!(
            plan.standalone_array(&interns.types, arr2).is_none(),
            "Proj::Subslice on `[u32; 4]` yielding `&mut [u32; 2]` must disqualify `[u32; 2]`"
        );
    }
}
