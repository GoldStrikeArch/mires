//! Whole-program flat byte-array layout plan for zero-padding homogeneous-byte POD structs/tuples.
//!
//! Identifies internal, non-escaping, zero-padding structs and tuples (including `#[repr(C)]`
//! recursive trees such as fixed-size byte-array wrappers) whose non-ZST leaves are all `u8` or
//! all `i8` (directly, through `[u8; M]`/`[i8; M]`, or through nested `PodFlat` structs/tuples).
//!
//! Selected types lower to flat `Uint8Array(len)` / `Int8Array(len)` storage (identical to
//! `[u8; len]` / `[i8; len]`), eliminating nested JS object allocations and `pod_byte_view` /
//! `pod_unbyte_view` Proxy bridges on byte-reinterpreting casts.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Func, OpKind, RCallee};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{Body, CastKind, ConstTree, StaticRef, StaticStep, TypeId};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, FieldDescriptor, FieldKey, IntWidth, IteratorIdentity, PinnedBoundary,
    RepresentationCandidate, TypeDescriptor, TypeKind, TypeTable,
};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::reachable_blocks;
use crate::analysis::heap::{is_unsafe_cell_descriptor, peel_ptr_pointee};
use crate::analysis::type_escape::{
    audit_post_ssa_boundaries, lookup_desc, peel_global, transparent_step, InternsKey,
    PostSsaBoundaryAudit, TypeCycleGuard, TypeEscapeFlags,
};
use crate::analysis::vocab::Signedness;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opts::Opts;

const MAX_POD_FLAT_BYTES: u64 = 65_536;
const MIN_POD_FLAT_ROOT_BYTES: u64 = 2;
const PROFITABLE_MIN_BYTES: u64 = 8;
const PROFITABLE_MIN_DEPTH: u8 = 2;

fn pod_flat_debug() -> bool {
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| crate::env::knob_enabled(crate::env::EnvKnob::PodFlatDebug))
}

/// Homogeneous 1-byte scalar element type backing a [`PodFlatLayout`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum PodFlatElem {
    U8,
    I8,
}

impl PodFlatElem {
    pub const fn from_signedness(signedness: Signedness) -> Self {
        match signedness {
            Signedness::Signed => Self::I8,
            Signedness::Unsigned => Self::U8,
        }
    }

    pub const fn signedness(self) -> Signedness {
        match self {
            Self::I8 => Signedness::Signed,
            Self::U8 => Signedness::Unsigned,
        }
    }

    pub const fn signed(self) -> bool {
        self.signedness().is_signed()
    }

    pub const fn ta_ctor(self) -> &'static str {
        match self {
            Self::U8 => "Uint8Array",
            Self::I8 => "Int8Array",
        }
    }
}

/// Per-field byte-slice projection inside a [`PodFlatLayout`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PodFlatFieldKind {
    Zst,
    ByteLeaf {
        offset: u64,
    },
    /// Nested `PodFlat` struct/tuple OR `[u8; M]`/`[i8; M]` array of the same [`PodFlatElem`].
    SubBytes {
        offset: u64,
        len: u64,
        ty: TypeId,
    },
}

/// Flat byte-array layout metadata for one selected struct or tuple [`TypeId`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PodFlatLayout {
    pub elem: PodFlatElem,
    pub len: u64,
    /// `1` = flat scalar leaves only; `>= 2` = nested struct/tuple/array.
    pub depth: u8,
    /// Indexed by declaration field index `0..fields.len()`.
    pub fields: Vec<PodFlatFieldKind>,
    /// Immediate nested `PodFlat` child struct/tuple `TypeId`s (deduplicated).
    pub nested_pod_flat: Vec<TypeId>,
}

/// Kind of cast/view operation recorded for link-time `PodFlat` custom-DST disqualification and
/// C1 reinterpretation profitability across partitions.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum PodReinterpKind {
    PtrToPtr,
    PointerCoercion,
    Transmute,
    SliceView,
    CustomDstOnly,
}

impl PodReinterpKind {
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::PtrToPtr => 0,
            Self::PointerCoercion => 1,
            Self::Transmute => 2,
            Self::SliceView => 3,
            Self::CustomDstOnly => 4,
        }
    }

    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::PtrToPtr),
            1 => Some(Self::PointerCoercion),
            2 => Some(Self::Transmute),
            3 => Some(Self::SliceView),
            4 => Some(Self::CustomDstOnly),
            _ => None,
        }
    }
}

/// Whole-program plan of zero-padding homogeneous-byte structs and tuples lowered as flat
/// `Uint8Array` / `Int8Array` buffers.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PodFlatPlan {
    layouts: BTreeMap<TypeId, PodFlatLayout>,
}

impl PodFlatPlan {
    #[cfg(test)]
    pub(crate) fn from_layouts(layouts: BTreeMap<TypeId, PodFlatLayout>) -> Self {
        Self { layouts }
    }

    pub fn is_empty(&self) -> bool {
        self.layouts.is_empty()
    }

    pub fn contains(&self, table: &TypeTable, ty: TypeId) -> bool {
        !self.layouts.is_empty() && self.layouts.contains_key(&table.peeled(ty))
    }

    pub fn get(&self, table: &TypeTable, ty: TypeId) -> Option<&PodFlatLayout> {
        if self.layouts.is_empty() {
            return None;
        }
        self.layouts.get(&table.peeled(ty))
    }

    pub fn types(&self) -> impl Iterator<Item = TypeId> + '_ {
        self.layouts.keys().copied()
    }

    pub fn layouts(&self) -> &BTreeMap<TypeId, PodFlatLayout> {
        &self.layouts
    }

    /// Solves [`PodFlatPlan`] from pre-merged global type descriptors, boundary audit,
    /// disqualifications, and cast/view reinterpretation facts (used by ThinLTO partition-facts
    /// merging after newtype erasure has been applied to `global`).
    pub(crate) fn solve_from_global(
        global: &BTreeMap<TypeId, TypeDescriptor>,
        unsafe_cells: &BTreeSet<TypeId>,
        boundary_audit: &crate::analysis::type_escape::TypeEscapeAudit,
        mut disqualified: BTreeSet<TypeId>,
        reinterp_ops: &[(PodReinterpKind, TypeId, TypeId)],
    ) -> Self {
        let debug = pod_flat_debug();
        let mut candidates =
            classify_all_structural(global.keys().copied(), |ty| global.get(&ty), unsafe_cells);
        for &bad in &disqualified {
            candidates.remove(&bad);
        }
        if candidates.is_empty() {
            return Self::default();
        }

        let empty_local = TypeTable::new();
        for &(kind, from, to) in reinterp_ops {
            if !matches!(kind, PodReinterpKind::SliceView) && from != to {
                disqualify_custom_dst_unsizing(from, to, &empty_local, global, &mut disqualified);
            }
        }
        for &ty in candidates.keys() {
            if boundary_audit.intersects(ty, TypeEscapeFlags::BOUNDARY_WALK) {
                disqualified.insert(ty);
            }
        }

        let parents = build_parent_map(&candidates);
        propagate_upward_disqualification(&mut candidates, &parents, &mut disqualified);
        if candidates.is_empty() {
            return Self::default();
        }

        let mut reinterp_hits = BTreeSet::new();
        for &(kind, from, to) in reinterp_ops {
            record_reinterp_op_global(kind, from, to, global, &candidates, &mut reinterp_hits);
        }
        let reinterp_tree = propagate_reinterp_tree(&reinterp_hits, &candidates, &parents);

        let roots: Vec<TypeId> = candidates
            .iter()
            .filter_map(|(&ty, layout)| {
                if layout.len < MIN_POD_FLAT_ROOT_BYTES {
                    return None;
                }
                let profitable = reinterp_tree.contains(&ty)
                    || layout.depth >= PROFITABLE_MIN_DEPTH
                    || layout.len >= PROFITABLE_MIN_BYTES;
                profitable.then_some(ty)
            })
            .collect();

        let layouts = select_downward_closure(&roots, &candidates);
        if debug && !layouts.is_empty() {
            for (ty, layout) in &layouts {
                eprintln!(
                    "[pod_flat] SELECTED (partition-facts) {:?}: elem={:?} len={} depth={} fields={}",
                    ty,
                    layout.elem,
                    layout.len,
                    layout.depth,
                    layout.fields.len(),
                );
            }
        }
        Self { layouts }
    }

    /// Locates the canonical `u8` or `i8` [`TypeId`] in `table` matching `elem`.
    pub fn find_byte_type_id(table: &TypeTable, elem: PodFlatElem) -> Option<TypeId> {
        let want_signed = elem.signed();
        table.iter().find_map(|d| {
            (d.js.peeled == d.id
                && d.js.transparent.is_none()
                && !d.js.crosses_transparent_union
                && matches!(
                    d.kind,
                    TypeKind::Integer {
                        width: IntWidth::W8,
                        signed,
                    } if signed == want_signed
                ))
            .then_some(d.id)
        })
    }

    /// Returns `(element_ty, length)` for either a fixed-size `[E; N]` array or a selected
    /// [`PodFlatLayout`] struct/tuple.
    pub fn flat_array_shape(
        table: &TypeTable,
        pod_flat: Option<&PodFlatPlan>,
        ty: TypeId,
    ) -> Option<(TypeId, u64)> {
        let peeled = table.peeled(ty);
        if let Some(TypeKind::Array { element, length }) = table.get(peeled).map(|d| &d.kind) {
            return Some((*element, *length));
        }
        let layout = pod_flat?.get(table, peeled)?;
        let elem_ty = Self::find_byte_type_id(table, layout.elem)?;
        Some((elem_ty, layout.len))
    }

    /// Returns `(signed, length)` for either `[u8; N]`/`[i8; N]` or a selected [`PodFlatLayout`]
    /// struct/tuple without scanning `table` for a byte `TypeId`.
    pub fn flat_byte_shape(
        table: &TypeTable,
        pod_flat: Option<&PodFlatPlan>,
        ty: TypeId,
    ) -> Option<(bool, u64)> {
        let peeled = table.peeled(ty);
        if let Some(TypeKind::Array { element, length }) = table.get(peeled).map(|d| &d.kind) {
            if let Some(TypeKind::Integer {
                width: IntWidth::W8,
                signed,
            }) = table.get(table.peeled(*element)).map(|d| &d.kind)
            {
                return Some((*signed, *length));
            }
            return None;
        }
        let layout = pod_flat?.get(table, peeled)?;
        Some((layout.elem.signed(), layout.len))
    }

    /// Computes the fail-closed whole-program [`PodFlatPlan`] over post-SSA `live` items.
    pub fn analyze<F: Borrow<Func>, V>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, V>,
        live: &BTreeSet<JsName>,
        opts: &Opts,
    ) -> Self {
        let debug = pod_flat_debug();

        // 1. Fail-closed item-boundary audit: any live opaque item clears the entire plan.
        let mut boundary_audit = match audit_post_ssa_boundaries(
            table,
            funcs,
            repr_bodies,
            live,
            opts,
            is_synthesized_opaque,
        ) {
            PostSsaBoundaryAudit::Complete(audit) => audit,
            PostSsaBoundaryAudit::OpaqueItem { item, reason } => {
                if debug {
                    eprintln!("[pod_flat] CLEAR ALL: {reason} ({item})");
                }
                return Self::default();
            }
        };

        // 2. Collect unique `Interns` universes across `live`, merge global descriptors, record
        //    cross-universe structural mismatches, `UnsafeCell` descriptors, and `export_schema`.
        let universes = collect_unique_universes(table, live);
        if universes.is_empty() {
            return Self::default();
        }
        let MergedUniverse {
            global,
            unsafe_cells,
            export_schema_roots,
            mut disqualified,
        } = merge_universes(&universes);

        // 3. Structural classification over merged global descriptors (iterative post-order DFS).
        let mut candidates =
            classify_all_structural(global.keys().copied(), |ty| global.get(&ty), &unsafe_cells);
        for &bad in &disqualified {
            candidates.remove(&bad);
        }
        if candidates.is_empty() {
            return Self::default();
        }

        // 4. Cross-universe layout consistency: any universe mentioning a candidate must agree
        //    on its exact `PodFlatLayout` (with zero missing child descriptors).
        check_universe_consistency(&universes, &candidates, &mut disqualified);

        // 5. Boundary disqualification (`EXPORTED | HOST_BOUNDARY | UNLOWERED_REF`,
        //    `export_schema`, intra-body host/foreign/runtime calls, and `StaticField`/`StaticSlice`
        //    path traversals). `VTABLE_CONCRETE` (`&dyn Trait`) is allowed.
        for (ty, interns) in export_schema_roots {
            boundary_audit.mark_closure(ty, TypeEscapeFlags::EXPORTED, interns, &global);
        }
        audit_live_calls_and_static_paths(
            table,
            funcs,
            repr_bodies,
            live,
            &global,
            &mut boundary_audit,
            &mut disqualified,
        );
        // Propagate any boundary flags collected in local universes across the merged global graph.
        let boundary_seeds: Vec<TypeId> = boundary_audit
            .types_with_closure_flags(TypeEscapeFlags::BOUNDARY_WALK)
            .collect();
        for ty in boundary_seeds {
            boundary_audit.mark_closure_global(ty, TypeEscapeFlags::BOUNDARY_WALK, &global);
        }
        for &ty in candidates.keys() {
            if boundary_audit.intersects(ty, TypeEscapeFlags::BOUNDARY_WALK) {
                disqualified.insert(ty);
            }
        }

        // 6. Upward structural disqualification fixpoint: if child `Sub` is disqualified,
        //    disqualify every parent `P` whose `nested_pod_flat` contains `Sub`.
        let parents = build_parent_map(&candidates);
        propagate_upward_disqualification(&mut candidates, &parents, &mut disqualified);
        if candidates.is_empty() {
            return Self::default();
        }

        // 7. Profitability gate for surviving `size >= 2` candidates:
        //    (C1) reinterpreting `Cast` or `SliceView` touching `T` (or any ancestor/descendant),
        //    (C2) `depth >= 2`, or
        //    (C3) `len >= 8`.
        let reinterp_hits = collect_reinterp_hits(table, funcs, repr_bodies, live, &candidates);
        let reinterp_tree = propagate_reinterp_tree(&reinterp_hits, &candidates, &parents);

        let roots: Vec<TypeId> = candidates
            .iter()
            .filter_map(|(&ty, layout)| {
                if layout.len < MIN_POD_FLAT_ROOT_BYTES {
                    return None;
                }
                let profitable = reinterp_tree.contains(&ty)
                    || layout.depth >= PROFITABLE_MIN_DEPTH
                    || layout.len >= PROFITABLE_MIN_BYTES;
                profitable.then_some(ty)
            })
            .collect();

        // 8. Downward closure of selected roots (activating `size == 1` leaf sub-structs used by
        //    surviving `size >= 2` roots).
        let layouts = select_downward_closure(&roots, &candidates);
        if debug && !layouts.is_empty() {
            for (ty, layout) in &layouts {
                eprintln!(
                    "[pod_flat] SELECTED {:?}: elem={:?} len={} depth={} fields={}",
                    ty,
                    layout.elem,
                    layout.len,
                    layout.depth,
                    layout.fields.len(),
                );
            }
        }
        Self { layouts }
    }
}

pub(crate) fn is_synthesized_opaque(name: &str, item: &LinkItem) -> bool {
    match item.kind {
        ItemKind::Fn => crate::lower::js::i64_pair::HELPER_NAMES.contains(&name),
        _ => {
            crate::lower::js::i64_pair::HELPER_NAMES.contains(&name)
                || (item.jir.summary().is_none() && item.jir.interns().is_none())
        }
    }
}

pub(crate) fn is_raw_alloc_symbol(name: &str) -> bool {
    (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
        || name.contains("__rust_dealloc")
        || name.contains("__rust_realloc")
}

fn collect_unique_universes<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> Vec<&'a Interns> {
    let mut universes = Vec::new();
    let mut seen = BTreeSet::new();
    for name in live {
        let Some(interns) = table.get(name).and_then(|item| item.jir.interns()) else {
            continue;
        };
        if seen.insert(InternsKey::of(interns)) {
            universes.push(interns);
        }
    }
    universes
}

struct MergedUniverse<'a> {
    global: BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: BTreeSet<TypeId>,
    export_schema_roots: Vec<(TypeId, &'a Interns)>,
    disqualified: BTreeSet<TypeId>,
}

fn merge_universes<'a>(universes: &[&'a Interns]) -> MergedUniverse<'a> {
    let mut global: BTreeMap<TypeId, TypeDescriptor> = BTreeMap::new();
    let mut unsafe_cells = BTreeSet::new();
    let mut export_schema_roots = Vec::new();
    let mut disqualified = BTreeSet::new();

    for &interns in universes {
        for desc in interns.types.iter() {
            if is_unsafe_cell_descriptor(desc, interns) {
                unsafe_cells.insert(desc.id);
            }
            if interns.export_schema(desc.id).is_some() {
                export_schema_roots.push((desc.id, interns));
            }
            match global.get(&desc.id) {
                Some(existing) => {
                    if !descriptors_structurally_agree(existing, desc) {
                        disqualified.insert(desc.id);
                    }
                }
                None => {
                    global.insert(desc.id, desc.clone());
                }
            }
        }
    }

    MergedUniverse {
        global,
        unsafe_cells,
        export_schema_roots,
        disqualified,
    }
}

/// Cross-crate structural agreement check comparing layout facts and field `(ty, offset)` pairs
/// while ignoring crate-local `StrId` indices.
pub(crate) fn descriptors_structurally_agree(a: &TypeDescriptor, b: &TypeDescriptor) -> bool {
    if a.layout != b.layout
        || a.js.is_indirect != b.js.is_indirect
        || a.js.transparent != b.js.transparent
        || a.js.peeled != b.js.peeled
        || a.js.unsized_tail != b.js.unsized_tail
        || a.js.crosses_transparent_union != b.js.crosses_transparent_union
        || a.candidate() != b.candidate()
        || a.boundary() != b.boundary()
        || a.boundary_kind() != b.boundary_kind()
        || a.iterator() != b.iterator()
        || a.abi() != b.abi()
    {
        return false;
    }
    let fields_agree = |fa: &[FieldDescriptor], fb: &[FieldDescriptor]| {
        fa.len() == fb.len()
            && fa
                .iter()
                .zip(fb.iter())
                .all(|(x, y)| x.ty == y.ty && x.offset == y.offset)
    };
    match (&a.kind, &b.kind) {
        (
            TypeKind::Adt {
                def: da,
                kind: AdtKind::Struct { fields: fa, .. },
                ..
            },
            TypeKind::Adt {
                def: db,
                kind: AdtKind::Struct { fields: fb, .. },
                ..
            },
        ) => da == db && fields_agree(fa, fb),
        (TypeKind::Tuple(ea), TypeKind::Tuple(eb)) => {
            ea == eb && fields_agree(&a.js.fields, &b.js.fields)
        }
        (
            TypeKind::Array {
                element: ea,
                length: la,
            },
            TypeKind::Array {
                element: eb,
                length: lb,
            },
        ) => ea == eb && la == lb,
        (
            TypeKind::Integer {
                signed: sa,
                width: wa,
            },
            TypeKind::Integer {
                signed: sb,
                width: wb,
            },
        ) => sa == sb && wa == wb,
        (TypeKind::Pattern(pa), TypeKind::Pattern(pb)) => pa == pb,
        (ka, kb) => std::mem::discriminant(ka) == std::mem::discriminant(kb),
    }
}

fn candidate_raw_fields<'a>(
    desc: &'a TypeDescriptor,
    unsafe_cells: &BTreeSet<TypeId>,
) -> Option<(u64, &'a [FieldDescriptor])> {
    if desc.js.peeled != desc.id
        || desc.js.transparent.is_some()
        || desc.js.crosses_transparent_union
        || desc.js.unsized_tail.is_some()
        || !desc.js.is_indirect
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.layout.has_own_drop()
        || desc.candidate() != RepresentationCandidate::None
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
        || desc.iterator() != IteratorIdentity::None
        || unsafe_cells.contains(&desc.id)
    {
        return None;
    }
    let total_size = desc.layout.size()?;
    if total_size == 0 || total_size > MAX_POD_FLAT_BYTES {
        return None;
    }
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => Some((total_size, fields.as_slice())),
        TypeKind::Tuple(elems) => {
            if elems.is_empty() || desc.js.fields.len() != elems.len() {
                return None;
            }
            Some((total_size, desc.js.fields.as_slice()))
        }
        _ => None,
    }
}

fn peel_non_cell_transparent<'a>(
    lookup: &impl Fn(TypeId) -> Option<&'a TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
    mut ty: TypeId,
) -> Option<TypeId> {
    let mut guard = TypeCycleGuard::default();
    while guard.insert(ty) {
        if unsafe_cells.contains(&ty) {
            return None;
        }
        let desc = lookup(ty)?;
        if desc.js.crosses_transparent_union
            || desc.layout.needs_drop()
            || desc.layout.has_own_drop()
            || desc.candidate() != RepresentationCandidate::None
            || desc.boundary() != PinnedBoundary::None
            || desc.boundary_kind() != BoundaryKind::None
            || desc.iterator() != IteratorIdentity::None
        {
            return None;
        }
        if let Some(next) = transparent_step(desc) {
            ty = next;
            continue;
        }
        if desc.js.transparent.is_some() || matches!(desc.kind, TypeKind::Pattern(_)) {
            return None;
        }
        return Some(ty);
    }
    None
}

/// Iterative post-order DFS classifying every structural `PodFlat` candidate in `roots`.
fn classify_all_structural<'a>(
    roots: impl IntoIterator<Item = TypeId>,
    lookup: impl Fn(TypeId) -> Option<&'a TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
) -> BTreeMap<TypeId, PodFlatLayout> {
    enum Frame {
        Enter(TypeId),
        Finish(TypeId),
    }

    let mut memo: BTreeMap<TypeId, Option<PodFlatLayout>> = BTreeMap::new();
    let mut visiting: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<Frame> = Vec::new();

    for root in roots {
        if memo.contains_key(&root) {
            continue;
        }
        stack.push(Frame::Enter(root));
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(ty) => {
                    if memo.contains_key(&ty) {
                        continue;
                    }
                    let Some(desc) = lookup(ty) else {
                        memo.insert(ty, None);
                        continue;
                    };
                    let Some((_, raw_fields)) = candidate_raw_fields(desc, unsafe_cells) else {
                        memo.insert(ty, None);
                        continue;
                    };
                    if !visiting.insert(ty) {
                        continue;
                    }
                    stack.push(Frame::Finish(ty));
                    for field in raw_fields {
                        let Some(f_desc) = lookup(field.ty) else {
                            continue;
                        };
                        if f_desc.layout.is_zst() {
                            continue;
                        }
                        let Some(leaf) = peel_non_cell_transparent(&lookup, unsafe_cells, field.ty)
                        else {
                            continue;
                        };
                        if let Some(leaf_desc) = lookup(leaf) {
                            if matches!(
                                leaf_desc.kind,
                                TypeKind::Adt {
                                    kind: AdtKind::Struct { .. },
                                    ..
                                } | TypeKind::Tuple(_)
                            ) && !memo.contains_key(&leaf)
                                && !visiting.contains(&leaf)
                            {
                                stack.push(Frame::Enter(leaf));
                            }
                        }
                    }
                }
                Frame::Finish(ty) => {
                    visiting.remove(&ty);
                    let layout = build_structural_layout(ty, &lookup, unsafe_cells, &memo);
                    memo.insert(ty, layout);
                }
            }
        }
    }

    memo.into_iter()
        .filter_map(|(ty, layout)| layout.map(|l| (ty, l)))
        .collect()
}

fn build_structural_layout<'a>(
    ty: TypeId,
    lookup: &impl Fn(TypeId) -> Option<&'a TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
    memo: &BTreeMap<TypeId, Option<PodFlatLayout>>,
) -> Option<PodFlatLayout> {
    let desc = lookup(ty)?;
    let (total_size, raw_fields) = candidate_raw_fields(desc, unsafe_cells)?;

    let mut elem: Option<PodFlatElem> = None;
    let mut max_depth = 1u8;
    let mut fields = Vec::with_capacity(raw_fields.len());
    let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(raw_fields.len());
    let mut nested_set: BTreeSet<TypeId> = BTreeSet::new();
    let mut nested_pod_flat: Vec<TypeId> = Vec::new();

    for field in raw_fields {
        if unsafe_cells.contains(&field.ty) {
            return None;
        }
        let f_desc = lookup(field.ty)?;
        if !f_desc.layout.is_sized() || f_desc.layout.needs_drop() || f_desc.layout.has_own_drop() {
            return None;
        }
        if f_desc.layout.is_zst() {
            fields.push(PodFlatFieldKind::Zst);
            continue;
        }
        let fsize = f_desc.layout.size()?;
        if fsize == 0 {
            return None;
        }
        let leaf = peel_non_cell_transparent(lookup, unsafe_cells, field.ty)?;
        let leaf_desc = lookup(leaf)?;
        if leaf_desc.layout.size() != Some(fsize) {
            return None;
        }

        let (field_elem, field_kind, child_depth) = match &leaf_desc.kind {
            TypeKind::Integer {
                width: IntWidth::W8,
                signed,
            } => {
                if fsize != 1 {
                    return None;
                }
                let e = PodFlatElem::from_signedness(Signedness::from_bool(*signed));
                (
                    e,
                    PodFlatFieldKind::ByteLeaf {
                        offset: field.offset,
                    },
                    1u8,
                )
            }
            TypeKind::Array { element, length } => {
                if *length == 0 || fsize != *length {
                    return None;
                }
                let el_leaf = peel_non_cell_transparent(lookup, unsafe_cells, *element)?;
                let TypeKind::Integer {
                    width: IntWidth::W8,
                    signed,
                } = lookup(el_leaf)?.kind
                else {
                    return None;
                };
                let e = PodFlatElem::from_signedness(Signedness::from_bool(signed));
                (
                    e,
                    PodFlatFieldKind::SubBytes {
                        offset: field.offset,
                        len: *length,
                        ty: leaf,
                    },
                    2u8,
                )
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            }
            | TypeKind::Tuple(_) => {
                let sub = memo.get(&leaf)?.as_ref()?;
                if sub.len != fsize {
                    return None;
                }
                if nested_set.insert(leaf) {
                    nested_pod_flat.push(leaf);
                }
                (
                    sub.elem,
                    PodFlatFieldKind::SubBytes {
                        offset: field.offset,
                        len: sub.len,
                        ty: leaf,
                    },
                    sub.depth.saturating_add(1),
                )
            }
            _ => return None,
        };

        if let Some(prev) = elem {
            if prev != field_elem {
                return None;
            }
        } else {
            elem = Some(field_elem);
        }
        max_depth = max_depth.max(child_depth);
        fields.push(field_kind);
        intervals.push((field.offset, fsize));
    }

    let elem = elem?;
    intervals.sort_unstable();
    let mut cursor = 0u64;
    for (offset, size) in intervals {
        if offset != cursor {
            return None;
        }
        cursor = cursor.checked_add(size)?;
    }
    if cursor != total_size {
        return None;
    }

    Some(PodFlatLayout {
        elem,
        len: total_size,
        depth: max_depth,
        fields,
        nested_pod_flat,
    })
}

/// Checks that every `Struct` / `Tuple` descriptor in `interns.types` has all of its structural
/// field/transparent/array child descriptors present locally in `interns.types`, disqualifying any
/// aggregate with missing local child descriptors (mirroring `check_universe_consistency`).
pub(crate) fn check_local_universe_completeness(
    interns: &Interns,
    disqualified: &mut BTreeSet<TypeId>,
) {
    enum Frame {
        Enter(TypeId),
        Finish(TypeId),
    }

    let types = &interns.types;
    fn raw_fields_of(desc: &TypeDescriptor) -> Option<&[FieldDescriptor]> {
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => Some(fields.as_slice()),
            TypeKind::Tuple(elems) if !elems.is_empty() && desc.js.fields.len() == elems.len() => {
                Some(desc.js.fields.as_slice())
            }
            _ => None,
        }
    }
    let peel_local_step = |mut ty: TypeId| -> Option<TypeId> {
        let mut guard = TypeCycleGuard::default();
        while guard.insert(ty) {
            let desc = types.get(ty)?;
            if let Some(next) = transparent_step(desc) {
                ty = next;
                continue;
            }
            return Some(ty);
        }
        Some(ty)
    };

    let mut complete: BTreeMap<TypeId, bool> = BTreeMap::new();
    let mut visiting: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<Frame> = Vec::new();

    for desc in types.iter() {
        if raw_fields_of(desc).is_none() || complete.contains_key(&desc.id) {
            continue;
        }
        stack.push(Frame::Enter(desc.id));
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(ty) => {
                    if complete.contains_key(&ty) {
                        continue;
                    }
                    let Some(d) = types.get(ty) else {
                        complete.insert(ty, false);
                        continue;
                    };
                    let Some(fields) = raw_fields_of(d) else {
                        complete.insert(ty, true);
                        continue;
                    };
                    if !visiting.insert(ty) {
                        continue;
                    }
                    stack.push(Frame::Finish(ty));
                    for field in fields {
                        let Some(f_desc) = types.get(field.ty) else {
                            continue;
                        };
                        if f_desc.layout.is_zst() {
                            continue;
                        }
                        if let Some(leaf) = peel_local_step(field.ty) {
                            if let Some(leaf_desc) = types.get(leaf) {
                                if raw_fields_of(leaf_desc).is_some()
                                    && !complete.contains_key(&leaf)
                                    && !visiting.contains(&leaf)
                                {
                                    stack.push(Frame::Enter(leaf));
                                }
                            }
                        }
                    }
                }
                Frame::Finish(ty) => {
                    visiting.remove(&ty);
                    let ok = types.get(ty).and_then(raw_fields_of).is_some_and(|fields| {
                        fields.iter().all(|field| {
                            let Some(f_desc) = types.get(field.ty) else {
                                return false;
                            };
                            if f_desc.layout.is_zst() {
                                return true;
                            }
                            let Some(leaf) = peel_local_step(field.ty) else {
                                return false;
                            };
                            let Some(leaf_desc) = types.get(leaf) else {
                                return false;
                            };
                            match &leaf_desc.kind {
                                TypeKind::Array { element, .. } => {
                                    peel_local_step(*element).is_some()
                                }
                                TypeKind::Adt {
                                    kind: AdtKind::Struct { .. },
                                    ..
                                }
                                | TypeKind::Tuple(_) => {
                                    complete.get(&leaf).copied().unwrap_or(true)
                                }
                                _ => true,
                            }
                        })
                    });
                    complete.insert(ty, ok);
                    if !ok {
                        disqualified.insert(ty);
                    }
                }
            }
        }
    }
}

fn check_universe_consistency(
    universes: &[&Interns],
    candidates: &BTreeMap<TypeId, PodFlatLayout>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    for &interns in universes {
        let local_roots: Vec<TypeId> = candidates
            .keys()
            .copied()
            .filter(|&ty| !disqualified.contains(&ty) && interns.types.get(ty).is_some())
            .collect();
        if local_roots.is_empty() {
            continue;
        }
        let local_cells: BTreeSet<TypeId> = interns
            .types
            .iter()
            .filter(|d| is_unsafe_cell_descriptor(d, interns))
            .map(|d| d.id)
            .collect();
        let local_layouts = classify_all_structural(
            local_roots.iter().copied(),
            |ty| interns.types.get(ty),
            &local_cells,
        );
        for ty in local_roots {
            if local_layouts.get(&ty) != candidates.get(&ty) {
                disqualified.insert(ty);
            }
        }
    }
}

fn audit_live_calls_and_static_paths<F: Borrow<Func>, V>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    live: &BTreeSet<JsName>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    boundary_audit: &mut crate::analysis::type_escape::TypeEscapeAudit,
    disqualified: &mut BTreeSet<TypeId>,
) {
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if repr_bodies.contains_key(name) {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        match item.kind {
            ItemKind::Static => {
                if let Some(static_body) = item.jir.body().and_then(Body::as_static) {
                    audit_const_tree_static_paths(
                        &static_body.init,
                        interns,
                        table,
                        global,
                        disqualified,
                    );
                }
            }
            ItemKind::Fn => {
                let Some(Ok(func)) = funcs.get(name) else {
                    continue;
                };
                let func = func.borrow();
                for block_id in reachable_blocks(func, &interns.types) {
                    let Some(block) = func.blocks.get(block_id) else {
                        continue;
                    };
                    for op in block.all_ops() {
                        match &op.kind {
                            OpKind::Cast { from, to, .. } if from != to => {
                                disqualify_custom_dst_unsizing(
                                    *from,
                                    *to,
                                    &interns.types,
                                    global,
                                    disqualified,
                                );
                            }
                            OpKind::Const(tree) => {
                                audit_const_tree_static_paths(
                                    tree,
                                    interns,
                                    table,
                                    global,
                                    disqualified,
                                );
                            }
                            OpKind::Call {
                                callee,
                                args,
                                semantic,
                                ..
                            } => {
                                let crosses_host = semantic.is_host()
                                    || matches!(callee, RCallee::Runtime { .. })
                                    || matches!(
                                        callee,
                                        RCallee::Foreign { symbol, .. }
                                            if !interns
                                                .str(*symbol)
                                                .is_some_and(is_raw_alloc_symbol)
                                    );
                                if crosses_host {
                                    for &arg in args {
                                        if let Some(ty) = func.ty(arg) {
                                            boundary_audit.mark_closure(
                                                ty,
                                                TypeEscapeFlags::HOST_BOUNDARY,
                                                interns,
                                                global,
                                            );
                                        }
                                    }
                                    if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                                        boundary_audit.mark_closure(
                                            res_ty,
                                            TypeEscapeFlags::HOST_BOUNDARY,
                                            interns,
                                            global,
                                        );
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn disqualify_custom_dst_unsizing(
    from: TypeId,
    to: TypeId,
    local_table: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let mut stack = vec![(from, to)];
    let mut seen: BTreeSet<(TypeId, TypeId)> = BTreeSet::new();
    while let Some((cur_from, cur_to)) = stack.pop() {
        let from_p = peel_global(cur_from, global);
        let to_p = peel_global(cur_to, global);
        if from_p == to_p || !seen.insert((from_p, to_p)) {
            continue;
        }
        let (Some(from_desc), Some(to_desc)) = (
            lookup_desc(from_p, local_table, global),
            lookup_desc(to_p, local_table, global),
        ) else {
            continue;
        };
        let to_is_unsized_aggregate = (!to_desc.layout.is_sized()
            || to_desc.js.unsized_tail.is_some())
            && matches!(
                to_desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                } | TypeKind::Tuple(_)
            );
        if to_is_unsized_aggregate {
            disqualified.insert(cur_from);
            disqualified.insert(from_p);
        }
        match (&from_desc.kind, &to_desc.kind) {
            (
                TypeKind::Reference { pointee: fp, .. } | TypeKind::RawPointer { pointee: fp, .. },
                TypeKind::Reference { pointee: tp, .. } | TypeKind::RawPointer { pointee: tp, .. },
            ) => {
                stack.push((*fp, *tp));
            }
            (
                TypeKind::Array { element: fe, .. } | TypeKind::Slice(fe),
                TypeKind::Array { element: te, .. } | TypeKind::Slice(te),
            ) => {
                stack.push((*fe, *te));
            }
            (
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields: ff, .. },
                    ..
                },
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields: tf, .. },
                    ..
                },
            ) if ff.len() == tf.len() => {
                for (f, t) in ff.iter().zip(tf.iter()) {
                    stack.push((f.ty, t.ty));
                }
            }
            (TypeKind::Tuple(ff), TypeKind::Tuple(tf)) if ff.len() == tf.len() => {
                for (&f, &t) in ff.iter().zip(tf.iter()) {
                    stack.push((f, t));
                }
            }
            _ => {}
        }
    }
}

fn audit_const_tree_static_paths(
    root: &ConstTree,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let mut stack = vec![root];
    while let Some(tree) = stack.pop() {
        match tree {
            ConstTree::StaticField { target, path } => {
                disqualify_static_path(target, path.iter(), interns, table, global, disqualified);
            }
            ConstTree::StaticSlice { target, path, .. } => {
                disqualify_static_path(target, path.iter(), interns, table, global, disqualified);
            }
            ConstTree::Aggregate(subs)
            | ConstTree::Variant { fields: subs, .. }
            | ConstTree::Slice(subs)
            | ConstTree::ConstSlot { elements: subs, .. } => {
                stack.extend(subs.iter());
            }
            ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
                stack.push(inner);
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::Global { .. } => {}
        }
    }
}

fn disqualify_static_path<'p>(
    target: &StaticRef,
    path: impl IntoIterator<Item = &'p StaticStep>,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let Some(static_name) = interns.str(target.link_name) else {
        return;
    };
    let Some(static_item) = table.get(static_name) else {
        return;
    };
    let (Some(s_body), Some(s_interns)) = (
        static_item.jir.body().and_then(Body::as_static),
        static_item.jir.interns(),
    ) else {
        return;
    };
    let mut cur = s_body.ty;
    for step in path {
        let peeled = peel_global(cur, global);
        match step {
            StaticStep::Field(field_name) => {
                disqualified.insert(cur);
                disqualified.insert(peeled);
                let wanted = interns.str(*field_name);
                let next = lookup_desc(peeled, &s_interns.types, global).and_then(|desc| {
                    let fields = match &desc.kind {
                        TypeKind::Adt {
                            kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                            ..
                        } => fields.as_slice(),
                        TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        } => variants.first()?.fields.as_slice(),
                        _ => return None,
                    };
                    fields.iter().find_map(|f| {
                        let fname = match f.key {
                            FieldKey::Name(id) => s_interns.str(id).map(str::to_owned),
                            FieldKey::Index(i) => Some(format!("_{i}")),
                            FieldKey::Transparent => None,
                        };
                        (fname.as_deref() == wanted).then_some(f.ty)
                    })
                });
                let Some(next_ty) = next else {
                    disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                    return;
                };
                cur = next_ty;
            }
            StaticStep::Index(idx) => {
                let Some(desc) = lookup_desc(peeled, &s_interns.types, global) else {
                    disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                    return;
                };
                match &desc.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                        cur = *element;
                    }
                    TypeKind::Tuple(elems) => {
                        disqualified.insert(cur);
                        disqualified.insert(peeled);
                        let Some(&next_ty) = elems.get(*idx as usize) else {
                            disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                            return;
                        };
                        cur = next_ty;
                    }
                    _ => {
                        disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                        return;
                    }
                }
            }
        }
    }
}

fn disqualify_type_closure(
    root: TypeId,
    interns: &Interns,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let mut visited = BTreeSet::new();
    crate::analysis::type_escape::visit_reachable_types(
        [root],
        |ty| lookup_desc(ty, &interns.types, global),
        Some(interns),
        crate::analysis::type_escape::ChildTypeMode::Full,
        &mut visited,
        |ty, _| {
            disqualified.insert(ty);
            true
        },
    );
}

fn build_parent_map(candidates: &BTreeMap<TypeId, PodFlatLayout>) -> BTreeMap<TypeId, Vec<TypeId>> {
    let mut parents: BTreeMap<TypeId, Vec<TypeId>> = BTreeMap::new();
    for (&parent, layout) in candidates {
        for &child in &layout.nested_pod_flat {
            parents.entry(child).or_default().push(parent);
        }
    }
    parents
}

fn propagate_upward_disqualification(
    candidates: &mut BTreeMap<TypeId, PodFlatLayout>,
    parents: &BTreeMap<TypeId, Vec<TypeId>>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let mut queue: Vec<TypeId> = disqualified.iter().copied().collect();
    while let Some(bad) = queue.pop() {
        candidates.remove(&bad);
        if let Some(ps) = parents.get(&bad) {
            for &parent in ps {
                if disqualified.insert(parent) {
                    queue.push(parent);
                }
            }
        }
    }
}

fn pointee_of_global(global: &BTreeMap<TypeId, TypeDescriptor>, ty: TypeId) -> Option<TypeId> {
    let peeled = peel_global(ty, global);
    match global.get(&peeled)?.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => Some(pointee),
        _ => None,
    }
}

fn peel_ptr_pointee_global(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    mut ty: TypeId,
) -> Option<TypeId> {
    for _ in 0..8 {
        let peeled = peel_global(ty, global);
        match global.get(&peeled).map(|d| &d.kind)? {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                return Some(peel_global(*pointee, global));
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
                let mut non_zst = fields
                    .iter()
                    .filter(|f| !global.get(&f.ty).is_some_and(|d| d.layout.is_zst()));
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

fn unwrap_slice_or_array_elem_global(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    mut ty: TypeId,
) -> TypeId {
    let mut guard = TypeCycleGuard::default();
    loop {
        ty = peel_global(ty, global);
        if !guard.insert(ty) {
            return ty;
        }
        match global.get(&ty).map(|d| &d.kind) {
            Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) => ty = *el,
            _ => return ty,
        }
    }
}

fn record_reinterp_pair_global(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    from_ty: TypeId,
    to_ty: TypeId,
    candidates: &BTreeMap<TypeId, PodFlatLayout>,
    hits: &mut BTreeSet<TypeId>,
) {
    let a = unwrap_slice_or_array_elem_global(global, from_ty);
    let b = unwrap_slice_or_array_elem_global(global, to_ty);
    if a == b {
        return;
    }
    if candidates.contains_key(&a) {
        hits.insert(a);
    }
    if candidates.contains_key(&b) {
        hits.insert(b);
    }
    if let (Some(inner_a), Some(inner_b)) =
        (pointee_of_global(global, a), pointee_of_global(global, b))
    {
        let ia = unwrap_slice_or_array_elem_global(global, inner_a);
        let ib = unwrap_slice_or_array_elem_global(global, inner_b);
        if ia != ib {
            if candidates.contains_key(&ia) {
                hits.insert(ia);
            }
            if candidates.contains_key(&ib) {
                hits.insert(ib);
            }
        }
    }
}

fn record_reinterp_op_global(
    kind: PodReinterpKind,
    from: TypeId,
    to: TypeId,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, PodFlatLayout>,
    hits: &mut BTreeSet<TypeId>,
) {
    match kind {
        PodReinterpKind::PtrToPtr | PodReinterpKind::PointerCoercion => {
            if let (Some(fp), Some(tp)) = (
                pointee_of_global(global, from),
                pointee_of_global(global, to),
            ) {
                let tp_peeled = peel_global(tp, global);
                if kind == PodReinterpKind::PointerCoercion
                    && matches!(
                        global.get(&tp_peeled).map(|d| &d.kind),
                        Some(TypeKind::Dynamic { .. })
                    )
                {
                    return;
                }
                record_reinterp_pair_global(global, fp, tp, candidates, hits);
            }
        }
        PodReinterpKind::Transmute => {
            let fp =
                pointee_of_global(global, from).or_else(|| peel_ptr_pointee_global(global, from));
            let tp = pointee_of_global(global, to).or_else(|| peel_ptr_pointee_global(global, to));
            match (fp, tp) {
                (Some(a), Some(b)) => {
                    record_reinterp_pair_global(global, a, b, candidates, hits);
                }
                _ => {
                    record_reinterp_pair_global(global, from, to, candidates, hits);
                }
            }
        }
        PodReinterpKind::SliceView => {
            if let (Some(fp), Some(tp)) = (
                pointee_of_global(global, from),
                pointee_of_global(global, to),
            ) {
                record_reinterp_pair_global(global, fp, tp, candidates, hits);
            }
        }
        PodReinterpKind::CustomDstOnly => {}
    }
}

fn unwrap_slice_or_array_elem(types: &TypeTable, mut ty: TypeId) -> TypeId {
    let mut guard = TypeCycleGuard::default();
    loop {
        ty = types.peeled(ty);
        if !guard.insert(ty) {
            return ty;
        }
        match types.get(ty).map(|d| &d.kind) {
            Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) => ty = *el,
            _ => return ty,
        }
    }
}

fn record_reinterp_pair(
    types: &TypeTable,
    from_ty: TypeId,
    to_ty: TypeId,
    candidates: &BTreeMap<TypeId, PodFlatLayout>,
    hits: &mut BTreeSet<TypeId>,
) {
    let a = unwrap_slice_or_array_elem(types, from_ty);
    let b = unwrap_slice_or_array_elem(types, to_ty);
    if a == b {
        return;
    }
    if candidates.contains_key(&a) {
        hits.insert(a);
    }
    if candidates.contains_key(&b) {
        hits.insert(b);
    }
    // Also catch pointer-to-reference casts (e.g. `*const (&PodStruct) -> *const (&[u8; N])`).
    if let (Some(inner_a), Some(inner_b)) =
        (value::pointee_of(types, a), value::pointee_of(types, b))
    {
        let ia = unwrap_slice_or_array_elem(types, inner_a);
        let ib = unwrap_slice_or_array_elem(types, inner_b);
        if ia != ib {
            if candidates.contains_key(&ia) {
                hits.insert(ia);
            }
            if candidates.contains_key(&ib) {
                hits.insert(ib);
            }
        }
    }
}

fn collect_reinterp_hits<F: Borrow<Func>, V>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    live: &BTreeSet<JsName>,
    candidates: &BTreeMap<TypeId, PodFlatLayout>,
) -> BTreeSet<TypeId> {
    let mut hits = BTreeSet::new();
    for name in live {
        if repr_bodies.contains_key(name) {
            continue;
        }
        let Some(Ok(func)) = funcs.get(name) else {
            continue;
        };
        let Some(interns) = table.get(name).and_then(|i| i.jir.interns()) else {
            continue;
        };
        let types = &interns.types;
        let func = func.borrow();
        for block_id in reachable_blocks(func, types) {
            let Some(block) = func.blocks.get(block_id) else {
                continue;
            };
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Cast { kind, from, to, .. } => match kind {
                        CastKind::PtrToPtr | CastKind::PointerCoercion => {
                            if let (Some(fp), Some(tp)) = (
                                value::pointee_of(types, *from),
                                value::pointee_of(types, *to),
                            ) {
                                let tp_peeled = types.peeled(tp);
                                if *kind == CastKind::PointerCoercion
                                    && matches!(
                                        types.get(tp_peeled).map(|d| &d.kind),
                                        Some(TypeKind::Dynamic { .. })
                                    )
                                {
                                    continue;
                                }
                                record_reinterp_pair(types, fp, tp, candidates, &mut hits);
                            }
                        }
                        CastKind::Transmute => {
                            let fp = value::pointee_of(types, *from)
                                .or_else(|| peel_ptr_pointee(types, *from));
                            let tp = value::pointee_of(types, *to)
                                .or_else(|| peel_ptr_pointee(types, *to));
                            match (fp, tp) {
                                (Some(a), Some(b)) => {
                                    record_reinterp_pair(types, a, b, candidates, &mut hits);
                                }
                                _ => {
                                    record_reinterp_pair(types, *from, *to, candidates, &mut hits);
                                }
                            }
                        }
                        _ => {}
                    },
                    OpKind::SliceView { ptr, .. } => {
                        if let (Some(ptr_ty), Some(res_ty)) =
                            (func.ty(*ptr), op.result.and_then(|r| func.ty(r)))
                        {
                            if let (Some(fp), Some(tp)) = (
                                value::pointee_of(types, ptr_ty),
                                value::pointee_of(types, res_ty),
                            ) {
                                record_reinterp_pair(types, fp, tp, candidates, &mut hits);
                            }
                        }
                    }
                    OpKind::Intrinsic {
                        name: iname,
                        types: itypes,
                        ..
                    } if matches!(
                        interns.str(*iname),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
                    {
                        if let [from, to] = itypes.as_slice() {
                            let fp = value::pointee_of(types, *from)
                                .or_else(|| peel_ptr_pointee(types, *from));
                            let tp = value::pointee_of(types, *to)
                                .or_else(|| peel_ptr_pointee(types, *to));
                            match (fp, tp) {
                                (Some(a), Some(b)) => {
                                    record_reinterp_pair(types, a, b, candidates, &mut hits);
                                }
                                _ => {
                                    record_reinterp_pair(types, *from, *to, candidates, &mut hits);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    hits
}

fn propagate_reinterp_tree(
    seeds: &BTreeSet<TypeId>,
    candidates: &BTreeMap<TypeId, PodFlatLayout>,
    parents: &BTreeMap<TypeId, Vec<TypeId>>,
) -> BTreeSet<TypeId> {
    let mut reached = seeds.clone();
    let mut queue: Vec<TypeId> = seeds.iter().copied().collect();
    while let Some(ty) = queue.pop() {
        if let Some(ps) = parents.get(&ty) {
            for &parent in ps {
                if candidates.contains_key(&parent) && reached.insert(parent) {
                    queue.push(parent);
                }
            }
        }
        if let Some(layout) = candidates.get(&ty) {
            for &child in &layout.nested_pod_flat {
                if candidates.contains_key(&child) && reached.insert(child) {
                    queue.push(child);
                }
            }
        }
    }
    reached
}

fn select_downward_closure(
    roots: &[TypeId],
    candidates: &BTreeMap<TypeId, PodFlatLayout>,
) -> BTreeMap<TypeId, PodFlatLayout> {
    let mut selected = BTreeMap::new();
    let mut queue: Vec<TypeId> = roots.to_vec();
    while let Some(ty) = queue.pop() {
        if selected.contains_key(&ty) {
            continue;
        }
        let Some(layout) = candidates.get(&ty) else {
            continue;
        };
        for &child in &layout.nested_pod_flat {
            if !selected.contains_key(&child) {
                queue.push(child);
            }
        }
        selected.insert(ty, layout.clone());
    }
    selected
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::{ItemMap, LinkJir, Linkage};
    use crate::jir::origin::{OriginId, OriginTable};
    use crate::jir::repr::{Carrier, Op, RBlock, RTerm, ValueDef, ValueId};
    use crate::jir::semantic::{
        AbiSignature, BodySemantic, DefinitionId, FnBody, ItemId, Signature, StaticBody,
        StaticPath, StaticRef, StaticStep, VtableBody,
    };
    use crate::jir::summary::ItemSummary;
    use crate::jir::types::{
        AdtMeta, ExportSchema, IntFacts, JsFacts, LayoutFacts, NominalAbi, PointerForm,
    };
    use mires_object::index_vec::IndexVec;

    fn base_js(id: TypeId, is_indirect: bool) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn mk_u8(id: u128, signed: bool) -> TypeDescriptor {
        let tid = TypeId(id);
        let mut js = base_js(tid, false);
        js.int = Some(IntFacts {
            width: IntWidth::W8,
            signed,
        });
        TypeDescriptor {
            id: tid,
            name: None,
            kind: TypeKind::Integer {
                signed,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js,
        }
    }

    fn mk_u16(id: u128) -> TypeDescriptor {
        let tid = TypeId(id);
        let mut js = base_js(tid, false);
        js.int = Some(IntFacts {
            width: IntWidth::W16,
            signed: false,
        });
        TypeDescriptor {
            id: tid,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            layout: LayoutFacts::sized(2, std::num::NonZeroU64::new(2).unwrap()),
            js,
        }
    }

    fn mk_unit(id: u128) -> TypeDescriptor {
        let tid = TypeId(id);
        TypeDescriptor {
            id: tid,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(tid, false),
        }
    }

    fn mk_ptr(id: u128, pointee: TypeId) -> TypeDescriptor {
        let tid = TypeId(id);
        let mut js = base_js(tid, false);
        js.pointer_form = Some(PointerForm::Thin);
        TypeDescriptor {
            id: tid,
            name: None,
            kind: TypeKind::RawPointer {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn mk_struct(
        id: u128,
        local_hash: u64,
        name: mires_object::jir::interns::StrId,
        fields: Vec<FieldDescriptor>,
        size: u64,
        abi: NominalAbi,
    ) -> TypeDescriptor {
        let tid = TypeId(id);
        let mut js = base_js(tid, true);
        js.fields = fields.clone();
        TypeDescriptor {
            id: tid,
            name: Some(name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash,
                },
                args: Vec::new(),
                kind: AdtKind::Struct { name, fields },
                meta: AdtMeta {
                    abi,
                    ..AdtMeta::default()
                },
            },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(1).unwrap()),
            js,
        }
    }

    fn mk_tuple(id: u128, elems: Vec<TypeId>, offsets: &[u64], size: u64) -> TypeDescriptor {
        let tid = TypeId(id);
        let mut js = base_js(tid, true);
        js.fields = elems
            .iter()
            .zip(offsets.iter())
            .enumerate()
            .map(|(i, (&ty, &offset))| FieldDescriptor {
                key: FieldKey::Index(i as u32),
                ty,
                offset,
            })
            .collect();
        TypeDescriptor {
            id: tid,
            name: None,
            kind: TypeKind::Tuple(elems),
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(1).unwrap()),
            js,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "unit-test LinkItem/Func fixture builder"
    )]
    fn mk_fn_item(
        name: &str,
        item_hash: u64,
        interns: std::sync::Arc<Interns>,
        args: Vec<TypeId>,
        result: TypeId,
        exported: bool,
        ops: Vec<Op>,
        values: Vec<TypeId>,
    ) -> (JsName, LinkItem, Func) {
        let js_name = JsName::new(name.to_owned());
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: item_hash,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: args.clone(),
            result,
            abi: AbiSignature::default(),
        };
        let body = Body::Function(FnBody {
            item: item_id,
            signature: sig.clone(),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let mut func_values = IndexVec::new();
        for ty in values {
            func_values.push(ValueDef {
                ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
        }
        let params: Vec<ValueId> = (0..args.len() as u32).map(ValueId).collect();
        let mut blocks = IndexVec::new();
        blocks.push(RBlock {
            params,
            plain_ops: ops,
            term: RTerm::Return(None),
        });
        let func = Func {
            item: item_id,
            sig,
            values: func_values,
            cells: IndexVec::new(),
            blocks,
        };
        let linkage = if exported {
            Linkage::exported(js_name.clone())
        } else {
            Linkage::internal()
        };
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(linkage.clone());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            OriginTable::empty(mires_object::jir::StrId(0)),
            interns,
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
        (js_name, item, func)
    }

    fn run_plan(items: Vec<(JsName, LinkItem, Option<Func>)>) -> PodFlatPlan {
        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        for (name, item, func) in items {
            live.insert(name.clone());
            table.insert(name.clone(), item);
            if let Some(f) = func {
                funcs.insert(name, Ok(f));
            }
        }
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        PodFlatPlan::analyze(&table, &funcs, &repr_bodies, &live, &Opts::default())
    }

    #[test]
    fn recursive_repr_c_binary_tree_selects_all_nodes_including_size1_leaf() {
        let mut interns = Interns::new();
        let s_p1 = interns.intern_str("parent1");
        let s_p2 = interns.intern_str("parent2");
        let s_data = interns.intern_str("data");
        let s_m = interns.intern_str("_marker");
        let s_odd1 = interns.intern_str("Odd1");
        let s_even2 = interns.intern_str("Even2");
        let s_even4 = interns.intern_str("Even4");
        let s_even8 = interns.intern_str("Even8");

        let t_unit = TypeId(1);
        let t_u8 = TypeId(2);
        let t_odd1 = TypeId(10);
        let t_even2 = TypeId(11);
        let t_even4 = TypeId(12);
        let t_even8 = TypeId(13);

        interns.types.insert(mk_unit(1));
        interns.types.insert(mk_u8(2, false));
        interns.types.insert(mk_struct(
            10,
            10,
            s_odd1,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_p1),
                    ty: t_unit,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_p2),
                    ty: t_unit,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_data),
                    ty: t_u8,
                    offset: 0,
                },
            ],
            1,
            NominalAbi::C,
        ));
        interns.types.insert(mk_struct(
            11,
            11,
            s_even2,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_p1),
                    ty: t_odd1,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_p2),
                    ty: t_odd1,
                    offset: 1,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_m),
                    ty: t_unit,
                    offset: 2,
                },
            ],
            2,
            NominalAbi::C,
        ));
        interns.types.insert(mk_struct(
            12,
            12,
            s_even4,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_p1),
                    ty: t_even2,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_p2),
                    ty: t_even2,
                    offset: 2,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_m),
                    ty: t_unit,
                    offset: 4,
                },
            ],
            4,
            NominalAbi::C,
        ));
        interns.types.insert(mk_struct(
            13,
            13,
            s_even8,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_p1),
                    ty: t_even4,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_p2),
                    ty: t_even4,
                    offset: 4,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_m),
                    ty: t_unit,
                    offset: 8,
                },
            ],
            8,
            NominalAbi::C,
        ));

        let interns = std::sync::Arc::new(interns);
        let (name, item, func) = mk_fn_item(
            "internal_fn",
            1,
            interns.clone(),
            vec![t_even8],
            t_unit,
            false,
            Vec::new(),
            vec![t_even8],
        );
        let plan = run_plan(vec![(name, item, Some(func))]);

        for (ty, expected_len, expected_depth) in [
            (t_odd1, 1, 1),
            (t_even2, 2, 2),
            (t_even4, 4, 3),
            (t_even8, 8, 4),
        ] {
            let layout = plan
                .get(&interns.types, ty)
                .unwrap_or_else(|| panic!("expected {ty:?} to be selected"));
            assert_eq!(layout.elem, PodFlatElem::U8);
            assert_eq!(layout.elem.ta_ctor(), "Uint8Array");
            assert_eq!(PodFlatElem::I8.ta_ctor(), "Int8Array");
            assert_eq!(layout.len, expected_len);
            assert_eq!(layout.depth, expected_depth);
        }
        assert_eq!(plan.layouts().len(), 4);
        assert_eq!(
            plan.get(&interns.types, t_odd1).unwrap().fields,
            vec![
                PodFlatFieldKind::Zst,
                PodFlatFieldKind::Zst,
                PodFlatFieldKind::ByteLeaf { offset: 0 },
            ]
        );
        assert_eq!(
            plan.get(&interns.types, t_even8).unwrap().fields,
            vec![
                PodFlatFieldKind::SubBytes {
                    offset: 0,
                    len: 4,
                    ty: t_even4,
                },
                PodFlatFieldKind::SubBytes {
                    offset: 4,
                    len: 4,
                    ty: t_even4,
                },
                PodFlatFieldKind::Zst,
            ]
        );
        assert_eq!(
            PodFlatPlan::flat_array_shape(&interns.types, Some(&plan), t_even8),
            Some((t_u8, 8))
        );
        assert_eq!(
            PodFlatPlan::flat_byte_shape(&interns.types, Some(&plan), t_even8),
            Some((false, 8))
        );
    }

    #[test]
    fn rejects_padded_mixed_sign_and_standalone_size1_structs() {
        let mut interns = Interns::new();
        let s_a = interns.intern_str("a");
        let s_b = interns.intern_str("b");
        let s_padded_u16 = interns.intern_str("PaddedU16");
        let s_padded_align4 = interns.intern_str("Aligned4");
        let s_mixed = interns.intern_str("MixedSign");
        let s_alone1 = interns.intern_str("Alone1");

        let t_unit = TypeId(1);
        let t_u8 = TypeId(2);
        let t_i8 = TypeId(3);
        let t_u16 = TypeId(4);
        let t_padded_u16 = TypeId(10);
        let t_padded_align4 = TypeId(11);
        let t_mixed = TypeId(12);
        let t_alone1 = TypeId(13);
        let t_ptr_alone1 = TypeId(14);
        let t_ptr_u8 = TypeId(15);

        interns.types.insert(mk_unit(1));
        interns.types.insert(mk_u8(2, false));
        interns.types.insert(mk_u8(3, true));
        interns.types.insert(mk_u16(4));
        interns.types.insert(mk_struct(
            10,
            10,
            s_padded_u16,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: t_u8,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_b),
                    ty: t_u16,
                    offset: 2,
                },
            ],
            4,
            NominalAbi::C,
        ));
        // `#[repr(C, align(4))]` with 2 `u8` fields -> total size 4 (trailing padding!).
        interns.types.insert(mk_struct(
            11,
            11,
            s_padded_align4,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: t_u8,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_b),
                    ty: t_u8,
                    offset: 1,
                },
            ],
            4,
            NominalAbi::C,
        ));
        // 8 bytes mixed `u8` and `i8`.
        interns.types.insert(mk_struct(
            12,
            12,
            s_mixed,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: t_u8,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_b),
                    ty: t_i8,
                    offset: 1,
                },
            ],
            2,
            NominalAbi::C,
        ));
        // Standalone size-1 struct (even with a byte cast!).
        interns.types.insert(mk_struct(
            13,
            13,
            s_alone1,
            vec![FieldDescriptor {
                key: FieldKey::Name(s_a),
                ty: t_u8,
                offset: 0,
            }],
            1,
            NominalAbi::C,
        ));
        interns.types.insert(mk_ptr(14, t_alone1));
        interns.types.insert(mk_ptr(15, t_u8));

        let interns = std::sync::Arc::new(interns);
        let cast_op = Op {
            result: Some(ValueId(1)),
            origin: OriginId(0),
            kind: OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: ValueId(0),
                from: t_ptr_alone1,
                to: t_ptr_u8,
            },
        };
        let (name, item, func) = mk_fn_item(
            "internal_fn",
            1,
            interns.clone(),
            vec![t_ptr_alone1],
            t_unit,
            false,
            vec![cast_op],
            vec![t_ptr_alone1, t_ptr_u8],
        );
        let plan = run_plan(vec![(name, item, Some(func))]);
        assert!(!plan.contains(&interns.types, t_padded_u16));
        assert!(!plan.contains(&interns.types, t_padded_align4));
        assert!(!plan.contains(&interns.types, t_mixed));
        assert!(!plan.contains(&interns.types, t_alone1));
        assert!(plan.is_empty());
    }

    #[test]
    fn small_pair_profitability_gate_requires_reinterp_cast() {
        let build = |with_cast: bool| -> (PodFlatPlan, std::sync::Arc<Interns>, TypeId) {
            let mut interns = Interns::new();
            let t_unit = TypeId(1);
            let t_u8 = TypeId(2);
            let t_pair = TypeId(10);
            let t_ptr_pair = TypeId(11);
            let t_ptr_u8 = TypeId(12);

            interns.types.insert(mk_unit(1));
            interns.types.insert(mk_u8(2, false));
            interns
                .types
                .insert(mk_tuple(10, vec![t_u8, t_u8], &[0, 1], 2));
            interns.types.insert(mk_ptr(11, t_pair));
            interns.types.insert(mk_ptr(12, t_u8));

            let interns = std::sync::Arc::new(interns);
            let ops = if with_cast {
                vec![Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: t_ptr_pair,
                        to: t_ptr_u8,
                    },
                }]
            } else {
                Vec::new()
            };
            let values = if with_cast {
                vec![t_ptr_pair, t_ptr_u8]
            } else {
                vec![t_ptr_pair]
            };
            let (name, item, func) = mk_fn_item(
                "pair_fn",
                1,
                interns.clone(),
                vec![t_ptr_pair],
                t_unit,
                false,
                ops,
                values,
            );
            (run_plan(vec![(name, item, Some(func))]), interns, t_pair)
        };

        let (without_cast, interns_no, t_pair) = build(false);
        assert!(
            !without_cast.contains(&interns_no.types, t_pair),
            "depth-1 2-byte tuple without byte cast must not pass profitability gate"
        );

        let (with_cast, interns_yes, t_pair) = build(true);
        let layout = with_cast
            .get(&interns_yes.types, t_pair)
            .expect("depth-1 2-byte tuple WITH byte cast must be selected via (C1)");
        assert_eq!(layout.elem, PodFlatElem::U8);
        assert_eq!(layout.len, 2);
        assert_eq!(layout.depth, 1);
    }

    #[test]
    fn exported_schema_and_static_field_disqualify_child_and_parent_upward() {
        let mut interns = Interns::new();
        let s_a = interns.intern_str("a");
        let s_b = interns.intern_str("b");
        let s_child_exp = interns.intern_str("ChildExported");
        let s_parent_exp = interns.intern_str("ParentExported");
        let s_child_stat = interns.intern_str("ChildStatic");
        let s_parent_stat = interns.intern_str("ParentStatic");
        let s_static_sym = interns.intern_str("MY_STATIC");

        let t_unit = TypeId(1);
        let t_u8 = TypeId(2);
        let t_child_exp = TypeId(10);
        let t_parent_exp = TypeId(11);
        let t_child_stat = TypeId(20);
        let t_parent_stat = TypeId(21);

        interns.types.insert(mk_unit(1));
        interns.types.insert(mk_u8(2, false));
        interns.types.insert(mk_struct(
            10,
            10,
            s_child_exp,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: t_u8,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_b),
                    ty: t_u8,
                    offset: 1,
                },
            ],
            2,
            NominalAbi::C,
        ));
        interns.types.insert(mk_struct(
            11,
            11,
            s_parent_exp,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: t_child_exp,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_b),
                    ty: t_child_exp,
                    offset: 2,
                },
            ],
            4,
            NominalAbi::C,
        ));
        interns.intern_export_schema(
            t_child_exp,
            ExportSchema::try_new(vec![(0, s_child_exp)], Vec::new()).unwrap(),
        );

        interns.types.insert(mk_struct(
            20,
            20,
            s_child_stat,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: t_u8,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_b),
                    ty: t_u8,
                    offset: 1,
                },
            ],
            2,
            NominalAbi::C,
        ));
        interns.types.insert(mk_struct(
            21,
            21,
            s_parent_stat,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: t_child_stat,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_b),
                    ty: t_child_stat,
                    offset: 2,
                },
            ],
            4,
            NominalAbi::C,
        ));

        let interns = std::sync::Arc::new(interns);
        let static_id = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 99,
            },
            instantiation: 0,
        };
        let static_body = Body::Static(StaticBody {
            item: static_id,
            ty: t_child_stat,
            mutable: false,
            init: ConstTree::Aggregate(vec![
                ConstTree::Scalar { bits: 1, bytes: 1 },
                ConstTree::Scalar { bits: 2, bytes: 1 },
            ]),
        });
        let static_name = JsName::new("MY_STATIC".to_owned());
        let static_summary = ItemSummary::synthetic_available(static_name.clone(), Some(static_id))
            .with_kind(ItemKind::Static)
            .with_linkage(Linkage::internal());
        let static_jir = LinkJir::from_decoded(
            static_summary,
            static_body,
            OriginTable::empty(mires_object::jir::StrId(0)),
            interns.clone(),
        );
        let static_item = LinkItem {
            name: static_name.clone(),
            kind: ItemKind::Static,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "MY_STATIC".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: static_jir,
        };

        let static_field_op = Op {
            result: Some(ValueId(0)),
            origin: OriginId(0),
            kind: OpKind::Const(ConstTree::StaticField {
                target: StaticRef {
                    definition: static_id.definition,
                    link_name: s_static_sym,
                },
                path: StaticPath::single(StaticStep::Field(s_a)),
            }),
        };
        let (fn_name, fn_item, func) = mk_fn_item(
            "reader",
            2,
            interns.clone(),
            Vec::new(),
            t_unit,
            false,
            vec![static_field_op],
            vec![t_u8],
        );

        let plan = run_plan(vec![
            (static_name, static_item, None),
            (fn_name, fn_item, Some(func)),
        ]);

        assert!(!plan.contains(&interns.types, t_child_exp));
        assert!(
            !plan.contains(&interns.types, t_parent_exp),
            "parent of export_schema child must be disqualified via upward fixpoint"
        );
        assert!(!plan.contains(&interns.types, t_child_stat));
        assert!(
            !plan.contains(&interns.types, t_parent_stat),
            "parent of StaticField-traversed child must be disqualified via upward fixpoint"
        );
    }

    #[test]
    fn vtable_concrete_is_allowed_while_exported_fn_arg_is_disqualified() {
        let mut interns = Interns::new();
        let s_a = interns.intern_str("a");
        let s_b = interns.intern_str("b");
        let s_leaf = interns.intern_str("Leaf");
        let s_dyn_ok = interns.intern_str("DynOk");
        let s_exp_bad = interns.intern_str("ExpBad");

        let t_unit = TypeId(1);
        let t_u8 = TypeId(2);
        let t_leaf = TypeId(10);
        let t_dyn_ok = TypeId(11);
        let t_exp_bad = TypeId(12);

        interns.types.insert(mk_unit(1));
        interns.types.insert(mk_u8(2, false));
        interns.types.insert(mk_struct(
            10,
            10,
            s_leaf,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: t_u8,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_b),
                    ty: t_u8,
                    offset: 1,
                },
            ],
            2,
            NominalAbi::C,
        ));
        interns.types.insert(mk_struct(
            11,
            11,
            s_dyn_ok,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: t_leaf,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_b),
                    ty: t_leaf,
                    offset: 2,
                },
            ],
            4,
            NominalAbi::C,
        ));
        interns.types.insert(mk_struct(
            12,
            12,
            s_exp_bad,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: t_u8,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(s_b),
                    ty: t_u8,
                    offset: 1,
                },
            ],
            2,
            NominalAbi::C,
        ));

        let interns = std::sync::Arc::new(interns);
        let vt_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 50,
            },
            instantiation: 0,
        };
        let vt_body = Body::Vtable(VtableBody {
            item: vt_item_id,
            concrete: t_dyn_ok,
            trait_ref: None,
            size: 4,
            align: std::num::NonZeroU64::new(1).unwrap(),
            drop_in_place: None,
            methods: Vec::new(),
        });
        let vt_name = JsName::new("vt_dyn_ok".to_owned());
        let vt_summary = ItemSummary::synthetic_available(vt_name.clone(), Some(vt_item_id))
            .with_kind(ItemKind::Vtable)
            .with_linkage(Linkage::internal());
        let vt_jir = LinkJir::from_decoded(
            vt_summary,
            vt_body,
            OriginTable::empty(mires_object::jir::StrId(0)),
            interns.clone(),
        );
        let vt_item = LinkItem {
            name: vt_name.clone(),
            kind: ItemKind::Vtable,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "vt".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: vt_jir,
        };

        let (exp_name, exp_item, exp_func) = mk_fn_item(
            "exported_api",
            3,
            interns.clone(),
            vec![t_exp_bad],
            t_unit,
            true,
            Vec::new(),
            vec![t_exp_bad],
        );

        let plan = run_plan(vec![
            (vt_name, vt_item, None),
            (exp_name, exp_item, Some(exp_func)),
        ]);

        assert!(
            plan.contains(&interns.types, t_dyn_ok),
            "VTABLE_CONCRETE (&dyn Trait) must remain allowed"
        );
        assert!(plan.contains(&interns.types, t_leaf));
        assert!(
            !plan.contains(&interns.types, t_exp_bad),
            "exported function parameter type must be disqualified"
        );
    }
}
