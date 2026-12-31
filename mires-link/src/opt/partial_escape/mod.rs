//! Partial escape analysis: the `sroa` pass on the JIR lane.
//!
//! An *object node* is one aggregate value the SSA builder made: the result of an `Aggregate`, of
//! a `Const` aggregate tree, of a `Copy` (a fresh node over the same field values) or a `Move` (the
//! same node), and every block parameter of a scalarizable type ([`super::candidates`]). A node
//! either **escapes** — some use needs a real JavaScript object — or it does not, and then it is
//! replaced by its fields and never built at all.
//!
//! # Whole-object escape, with one exception at merges
//!
//! The decision is per object, not per program point: one monotone fixpoint over "escapes", then
//! one rewrite. An escaping object is left exactly as the builder made it, and the output is
//! plain JIR-R — a scalarized aggregate simply disappears. The one exception is a merge edge: a
//! virtual node passed as a block argument into a parameter that is real — escaped for its own
//! reasons, of another shape or variant, or not a node at all — no longer escapes with it. The
//! edge *materializes* the node instead: an `Aggregate` over its current field values, built in
//! the predecessor, a by-value snapshot exactly like the scalar edge arguments a virtual merge
//! already passes.
//!
//! Everything the analysis does not recognise escapes. Correctness never depends on the escape
//! set: escaping is the baseline, so a rule that is too coarse costs size and nothing else.
//!
//! # What is tracked
//!
//! A node's field may hold *another* node — `Some((a, b))` is an `Option` node over a tuple node —
//! and then reading that field is an alias rather than a value. Nesting is deliberately shallow:
//! the nested node escapes as soon as its slot is written, borrowed, or crosses a block parameter,
//! so a slot that holds a node holds the same one everywhere.
//!
//! Beside the nodes themselves, a *tracked view* is a `BorrowView` rooted at a node with an empty
//! path (a reference to the whole object) or a one-`Field` path (a reference to one field, behind
//! the node's `Downcast` when it is an enum), and a
//! `BorrowView` through such a view (`[Deref, Field]`, which is how `(*r).f = v` is spelled).
//! `Deref` of a view reads what it names, `StoreThrough` writes it, and `Copy`/`Move` alias it. A
//! `RawView` root is never tracked, and a view used as a block argument escapes its node.
//!
//! # The rewrite
//!
//! Blocks are walked in reverse postorder with a per-block state mapping each live node to its
//! field values. A merge takes the field value all predecessors agree on, or a new block parameter;
//! a loop header optimistically takes a parameter per field of every live node, and `opt::dce`'s
//! trivial-parameter removal deletes the invariant ones. The result is built with a `FuncBuilder`
//! rather than edited in place, and the pipeline verifies it afterwards.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::bitset::BitSet;
use mires_object::index_vec::{Idx, IndexVec};

use crate::fast_hash::{LookupMap, LookupSet};

use crate::jir::interns::Interns;
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    BlockTarget, Carrier, CarrierPolicy, CellId, Func, FuncBuilder, FuncMut, InvokeOp, Op, OpKind,
    Proj, RBlockId, RCallee, RTerm, Root, SwitchCase, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, StandardOperation, TypeId,
};
use crate::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldIdx, IntWidth, NominalAbi, PinnedBoundary, PointerForm,
    SpecializedEnumRepr, TypeDescriptor, TypeKind, TypeTable, VariantIdx, WireEnumRepr,
};

use super::candidates;
use super::cfg::{mask, Cfg, CfgReach};
use super::copy_elide::RefTypeCache;

/// What the pass saw in one function.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PeaStats {
    /// Candidate object nodes found.
    pub objects: u32,
    /// Nodes that were replaced by their fields.
    pub scalarized: u32,
    /// Nodes the escape fixpoint proved escaping, which stay exactly as they were.
    pub escaped: u32,
    /// Block parameters the rewrite introduced for per-field merges.
    pub params_added: u32,
    /// Whether an auxiliary rewrite (copy elision, slice-view forwarding, or pure-op sinking)
    /// modified the function even when zero object nodes were scalarized.
    pub aux_changed: bool,
}

impl PeaStats {
    /// Whether any part of the partial-escape pass modified the function.
    #[inline]
    pub const fn changed(&self) -> bool {
        self.scalarized > 0 || self.aux_changed
    }
}

mod array_sroa;
mod copy_elide;
mod slice_sink;

#[inline]
pub(super) fn peeled_desc(table: &TypeTable, ty: TypeId) -> Option<&TypeDescriptor> {
    let desc = table.get(ty)?;
    if desc.js.peeled == ty {
        Some(desc)
    } else {
        table.get(desc.js.peeled)
    }
}

/// Whether [`run_with_options`] runs dominator-tree pure-op sinking (`sink_pure_ops`) at the end
/// of the partial-escape pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SinkPureMode {
    Disabled,
    Enabled,
}

const MAX_PEA_FIELDS: usize = 12;

#[inline]
fn pea_allows_boundary_kind(desc: &TypeDescriptor) -> bool {
    match desc.boundary_kind() {
        BoundaryKind::None => true,
        BoundaryKind::Option | BoundaryKind::Result => matches!(
            desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            }
        ),
        _ => false,
    }
}

#[inline]
fn pea_allows_single_variant_enum_repr(desc: &TypeDescriptor, repr: Option<EnumRepr>) -> bool {
    match repr {
        Some(
            EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
            | EnumRepr::Specialized(
                SpecializedEnumRepr::IntTag { fieldless: false }
                | SpecializedEnumRepr::NullNiche { .. }
                | SpecializedEnumRepr::SentinelNiche { .. }
                | SpecializedEnumRepr::ZeroNicheU32 { .. },
            ),
        ) => true,
        Some(EnumRepr::Specialized(SpecializedEnumRepr::ErrBox { .. }))
            if desc.boundary_kind() == BoundaryKind::Result =>
        {
            true
        }
        _ => false,
    }
}

#[inline]
fn pea_allows_multi_enum_repr(desc: &TypeDescriptor, repr: Option<EnumRepr>) -> bool {
    match repr {
        Some(
            EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false })
            | EnumRepr::Specialized(
                SpecializedEnumRepr::IntTag { fieldless: false }
                | SpecializedEnumRepr::NullNiche { .. }
                | SpecializedEnumRepr::SentinelNiche { .. }
                | SpecializedEnumRepr::ZeroNicheU32 { .. },
            ),
        ) => true,
        Some(EnumRepr::Specialized(SpecializedEnumRepr::ErrBox { .. }))
            if desc.boundary_kind() == BoundaryKind::Result =>
        {
            true
        }
        _ => false,
    }
}

/// Field types for a transparent 1-non-ZST-field wrapper:
/// - a transparent 1-non-ZST-upvar `TypeKind::Closure` (such as `OnceCell::get_or_init`'s outer
///   closure wrapping an inner closure), or
/// - a transparent 1-non-ZST-field `AdtKind::Struct` (such as `core::iter::Rev<Range<isize>>`)
///   wrapping a PEA-eligible aggregate.
///
/// Transparent wrappers have no wrapper object in JS (`rvalue/aggregate.rs` lowers `Aggregate`
/// directly to the single non-ZST field), so scalarizing them in PEA exposes inner captured
/// closures, iterators, and cell borrows without changing JS layout or introducing allocations.
fn pea_transparent_wrapper_fields(table: &TypeTable, desc: &TypeDescriptor) -> Option<Vec<TypeId>> {
    pea_transparent_wrapper_fields_at(table, desc, 0)
}

fn pea_transparent_wrapper_fields_at(
    table: &TypeTable,
    desc: &TypeDescriptor,
    depth: u8,
) -> Option<Vec<TypeId>> {
    if depth >= 4 {
        return None;
    }
    let inner = desc.js.transparent?;
    let layout = desc.layout;
    if !layout.is_sized()
        || layout.is_zst()
        || desc.abi() == NominalAbi::C
        || desc.boundary() != PinnedBoundary::None
        || desc.candidate().is_special_repr()
        || desc.boundary_kind() != BoundaryKind::None
        || desc.js.unsized_tail().is_some()
        || desc.js.crosses_transparent_union
    {
        return None;
    }
    match &desc.kind {
        TypeKind::Closure { upvars, .. } => {
            if upvars.is_empty()
                || upvars.len() > MAX_PEA_FIELDS
                || inner.field.as_usize() >= upvars.len()
                || upvars[inner.field.as_usize()] != inner.ty
                || upvars
                    .iter()
                    .enumerate()
                    .any(|(idx, &u)| idx != inner.field.as_usize() && !table.is_zst(u))
            {
                return None;
            }
            Some(upvars.clone())
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            if fields.is_empty()
                || fields.len() > MAX_PEA_FIELDS
                || inner.field.as_usize() >= fields.len()
                || fields[inner.field].ty != inner.ty
                || fields
                    .iter()
                    .enumerate()
                    .any(|(idx, f)| idx != inner.field.as_usize() && !table.is_zst(f.ty))
            {
                return None;
            }
            // Only scalarize a transparent struct wrapper when its inner field is itself a
            // PEA-eligible aggregate (e.g. `Rev<Range<isize>>`), avoiding churn on transparent
            // scalar newtypes like `struct Meter(u32)` that JS already unboxes for free.
            let inner_desc = table.get(inner.ty)?;
            if !could_be_pea_desc_at(table, inner.ty, inner_desc, depth + 1) {
                return None;
            }
            Some(fields.iter().map(|f| f.ty).collect())
        }
        _ => None,
    }
}

/// PEA-local scalar shape that additionally admits transparent 1-non-ZST-field closures/structs for
/// block-parameter discovery without exposing transparent types to ABI-reshaping `opt::candidates`.
fn pea_scalar_shape_allow_drop(table: &TypeTable, ty: TypeId) -> Option<Vec<TypeId>> {
    if let Some(shape) = candidates::scalar_shape_allow_drop(table, ty) {
        return Some(shape.fields);
    }
    let desc = table.get(ty)?;
    pea_transparent_wrapper_fields(table, desc)
}

/// PEA-local variant shape that additionally admits strictly non-escaping internal
/// `BoundaryKind::None` / `BoundaryKind::Option` / `BoundaryKind::Result` niche-specialized enums
/// (`NullNiche`, `SentinelNiche`, `ZeroNicheU32`, `ErrBox`) and transparent 1-non-ZST-field
/// closures/structs without exposing them to ABI-reshaping consumers of `opt::candidates`.
fn pea_variant_shape_allow_drop(
    table: &TypeTable,
    ty: TypeId,
    variant: u32,
) -> Option<Vec<TypeId>> {
    if let Some(fields) = candidates::variant_shape_allow_drop(table, ty, variant) {
        return Some(fields);
    }
    let desc = table.get(ty)?;
    if variant == 0 {
        if let Some(fields) = pea_transparent_wrapper_fields(table, desc) {
            return Some(fields);
        }
    }
    if !pea_allows_boundary_kind(desc) {
        return None;
    }
    let layout = desc.layout;
    if !layout.is_sized()
        || layout.is_zst()
        || desc.abi() == NominalAbi::C
        || desc.boundary() != PinnedBoundary::None
        || desc.candidate().is_special_repr()
        || desc.js.transparent.is_some()
        || desc.js.unsized_tail().is_some()
    {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if !pea_allows_single_variant_enum_repr(desc, table.enum_repr(ty))
        || variants.iter().any(|v| v.fields.len() > MAX_PEA_FIELDS)
    {
        return None;
    }
    let fields: Vec<TypeId> = variants
        .get(VariantIdx(variant))?
        .fields
        .iter()
        .map(|f| f.ty)
        .collect();
    if fields.is_empty() || fields.len() > MAX_PEA_FIELDS {
        return None;
    }
    Some(fields)
}

/// PEA-local multi-variant enum shape that additionally admits non-escaping internal
/// `NullNiche` / `SentinelNiche` / `ZeroNicheU32` / `ErrBox` enums and enums with `needs_clone`
/// payload fields (e.g. `Option<Range<usize>>`, `Option<Rev<Range<usize>>>`).
///
/// Copying, whole-object dereferencing, or non-fieldless whole-object overwriting of a
/// `needs_clone` enum still fails closed in `Analysis::decide`; only projection, field-level
/// mutation, and fieldless-variant overwrites (`*opt = None`) stay virtual.
fn pea_enum_shape(table: &TypeTable, ty: TypeId) -> Option<candidates::EnumShape> {
    if let Some(shape) = candidates::enum_shape(table, ty) {
        return Some(shape);
    }
    let desc = table.get(ty)?;
    if !pea_allows_boundary_kind(desc) {
        return None;
    }
    let layout = desc.layout;
    if !layout.is_sized()
        || layout.is_zst()
        || layout.needs_drop()
        || desc.abi() == NominalAbi::C
        || desc.boundary() != PinnedBoundary::None
        || desc.candidate().is_special_repr()
        || desc.js.transparent.is_some()
        || desc.js.unsized_tail().is_some()
    {
        return None;
    }
    if !pea_allows_multi_enum_repr(desc, table.enum_repr(ty)) {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &desc.kind
    else {
        return None;
    };
    if variants.len() <= 1 {
        return None;
    }
    let mut total_fields = 0usize;
    let mut out = Vec::with_capacity(variants.len());
    for variant in variants {
        if variant.fields.len() > MAX_PEA_FIELDS {
            return None;
        }
        let fields: Vec<TypeId> = variant.fields.iter().map(|f| f.ty).collect();
        total_fields = total_fields.saturating_add(fields.len());
        out.push(candidates::EnumVariantShape {
            logical_discr: variant.logical_discr,
            fields,
        });
    }
    if total_fields == 0 || total_fields > MAX_PEA_FIELDS * 4 {
        return None;
    }
    Some(candidates::EnumShape { variants: out })
}

#[inline]
fn could_be_pea_desc(table: &TypeTable, ty: TypeId, desc: &TypeDescriptor) -> bool {
    could_be_pea_desc_at(table, ty, desc, 0)
}

fn could_be_pea_desc_at(table: &TypeTable, ty: TypeId, desc: &TypeDescriptor, depth: u8) -> bool {
    if desc.js.transparent.is_some() {
        return pea_transparent_wrapper_fields_at(table, desc, depth).is_some();
    }
    let layout = desc.layout;
    if desc.js.unsized_tail().is_some()
        || !layout.is_sized()
        || layout.is_zst()
        || desc.abi() == NominalAbi::C
        || desc.boundary() != PinnedBoundary::None
        || desc.candidate().is_special_repr()
        || !pea_allows_boundary_kind(desc)
    {
        return false;
    }
    match &desc.kind {
        TypeKind::Tuple(_)
        | TypeKind::Adt {
            kind: AdtKind::Struct { .. },
            ..
        } => {
            let f = desc.aggregate_fields();
            !f.is_empty() && f.len() <= MAX_PEA_FIELDS
        }
        TypeKind::Array { length, .. } => *length >= 1 && *length <= MAX_PEA_FIELDS as u64,
        TypeKind::Closure { upvars, .. } => !upvars.is_empty() && upvars.len() <= MAX_PEA_FIELDS,
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            let repr = table
                .specialized_enum_repr(ty)
                .map(EnumRepr::from)
                .or_else(|| desc.js.enum_repr().map(EnumRepr::from));
            pea_allows_single_variant_enum_repr(desc, repr)
                && variants.iter().all(|v| v.fields.len() <= MAX_PEA_FIELDS)
                && variants.iter().any(|v| !v.fields.is_empty())
        }
        _ => false,
    }
}

#[inline]
fn could_be_pea_type(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(ty)
        .is_some_and(|desc| could_be_pea_desc(table, ty, desc))
}

#[inline]
fn is_decomposable_store_val_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = peeled_desc(table, ty) else {
        return false;
    };
    match desc.kind {
        TypeKind::Integer { width, .. } => matches!(width.bits(), 16 | 32 | 64),
        TypeKind::Array { element, length } if (1..=4).contains(&length) => {
            table.get(element).is_some_and(|ed| {
                ed.js.transparent.is_none()
                    && matches!(
                        ed.kind,
                        TypeKind::Integer { width, .. }
                            if matches!(width.bits(), 8 | 16 | 32 | 64)
                                && (length as u32) * u32::from(width.bytes()) <= 16
                    )
            })
        }
        _ => false,
    }
}

fn has_dedup_param_candidate(func: &Func) -> bool {
    let n = func.blocks.len();
    if n <= 1 {
        return false;
    }
    let mut incoming: IndexVec<RBlockId, Vec<(RBlockId, &[ValueId])>> =
        IndexVec::from_elem(Vec::new(), n);
    for (pred, block) in func.blocks.iter_enumerated() {
        for (target, args) in block.term.edges() {
            if target != FuncBuilder::ENTRY
                && func
                    .blocks
                    .get(target)
                    .is_some_and(|b| !b.params.is_empty())
            {
                incoming[target].push((pred, args));
            }
        }
    }
    for (bb, block) in func.blocks.iter_enumerated().skip(1) {
        if block.params.is_empty() {
            continue;
        }
        let edges = &incoming[bb];
        if edges.is_empty() {
            continue;
        }
        if let &[(pred, args)] = edges.as_slice() {
            if pred != bb {
                for (pos, &param) in block.params.iter().enumerate() {
                    if let Some(&arg) = args.get(pos) {
                        if arg != param {
                            let dp = func.values[param];
                            let da = func.values[arg];
                            if dp.ty == da.ty && dp.carrier == da.carrier {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        let p_len = block.params.len();
        if p_len <= 1 {
            continue;
        }
        if p_len > 64 {
            return true;
        }
        let first_args = edges[0].1;
        for j in 1..p_len {
            let pj = block.params[j];
            let dj = func.values[pj];
            let Some(&first_aj) = first_args.get(j) else {
                continue;
            };
            for (i, &pi) in block.params.iter().enumerate().take(j) {
                let di = func.values[pi];
                if di.ty != dj.ty || di.carrier != dj.carrier {
                    continue;
                }
                let Some(&first_ai) = first_args.get(i) else {
                    continue;
                };
                if first_ai != first_aj && !(first_ai == pi && first_aj == pj) {
                    continue;
                }
                let rest_match = edges[1..].iter().all(|(_, args)| {
                    let (Some(&ai), Some(&aj)) = (args.get(i), args.get(j)) else {
                        return false;
                    };
                    ai == aj || (ai == pi && aj == pj)
                });
                if rest_match {
                    return true;
                }
            }
        }
    }
    false
}

/// Single-pass presence summary over `func` computed before building [`Cfg`] so scalar functions
/// fast-exit in O(Ops) and inapplicable auxiliary sub-passes skip in O(1).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct PeaPresence(u16);

impl PeaPresence {
    pub(super) const PEA_SEED: u16 = 1 << 0;
    pub(super) const DEDUP_PARAM: u16 = 1 << 1;
    pub(super) const CLONE_COPY: u16 = 1 << 2;
    pub(super) const STORE_THROUGH: u16 = 1 << 3;
    pub(super) const PREFIX_CAST_ARRAY: u16 = 1 << 4;
    pub(super) const LOCAL_RAW_PTR: u16 = 1 << 5;
    pub(super) const SLICE_VIEW: u16 = 1 << 6;
    pub(super) const BYTE_ARRAY_DEREF: u16 = 1 << 7;
    pub(super) const FIELD: u16 = 1 << 8;
    pub(super) const AGGREGATE: u16 = 1 << 9;
    pub(super) const PTR_TY_CAST: u16 = 1 << 10;
    pub(super) const PEA_COPY_SEED: u16 = 1 << 11;
    pub(super) const HAS_CALL: u16 = 1 << 12;
    pub(super) const UNBOXED_CELL: u16 = 1 << 13;
    pub(super) const PEA_COPY_SRC: u16 = 1 << 14;

    #[inline]
    pub(super) const fn has(self, flag: u16) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    fn set(&mut self, flag: u16) {
        self.0 |= flag;
    }

    #[inline]
    pub(super) const fn needs_decompose_byte_ptr_stores(self) -> bool {
        self.has(Self::STORE_THROUGH) && self.has(Self::PTR_TY_CAST)
    }

    #[inline]
    const fn needs_pre_slice_views(self) -> bool {
        self.needs_decompose_byte_ptr_stores()
            || (self.0
                & (Self::PREFIX_CAST_ARRAY
                    | Self::LOCAL_RAW_PTR
                    | Self::SLICE_VIEW
                    | Self::BYTE_ARRAY_DEREF))
                != 0
    }

    #[inline]
    const fn needs_post_slice_views(self) -> bool {
        (self.0
            & (Self::PREFIX_CAST_ARRAY
                | Self::LOCAL_RAW_PTR
                | Self::SLICE_VIEW
                | Self::BYTE_ARRAY_DEREF))
            != 0
            || (self.has(Self::FIELD) && self.has(Self::AGGREGATE))
    }

    #[inline]
    const fn needs_copy_elide(self) -> bool {
        (self.0 & (Self::DEDUP_PARAM | Self::CLONE_COPY)) != 0
    }

    #[inline]
    const fn needs_analysis(self) -> bool {
        self.has(Self::PEA_SEED)
            || (self.has(Self::PEA_COPY_SEED)
                && (self.has(Self::HAS_CALL)
                    || self.has(Self::FIELD)
                    || self.has(Self::PEA_COPY_SRC)))
    }

    #[inline]
    const fn any_non_sink_work(self) -> bool {
        self.needs_pre_slice_views()
            || self.needs_copy_elide()
            || self.needs_analysis()
            || self.has(Self::UNBOXED_CELL)
            || (self.has(Self::FIELD) && self.has(Self::AGGREGATE))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-pass presence scan across op variants before building CFG"
    )]
    pub(super) fn scan(func: &Func, table: &TypeTable, interns: Option<&Interns>) -> Self {
        let mut bits = 0u16;
        let mut has_non_entry_param = false;
        let mut last_pea_ty: Option<(TypeId, bool)> = None;
        let mut check_pea_ty = |ty: TypeId| -> bool {
            if let Some((cached_ty, cached_ok)) = last_pea_ty {
                if cached_ty == ty {
                    return cached_ok;
                }
            }
            let ok = could_be_pea_type(table, ty);
            last_pea_ty = Some((ty, ok));
            ok
        };
        for (bb, block) in func.blocks.iter_enumerated() {
            if bb.0 == 0 && !block.params.is_empty() {
                bits |= Self::PEA_COPY_SRC;
            }
            if bb.0 > 0 && !block.params.is_empty() {
                has_non_entry_param = true;
                if (bits & Self::PEA_SEED) == 0 {
                    for &param in &block.params {
                        let def = func.values[param];
                        if def.carrier == Carrier::Baseline && check_pea_ty(def.ty) {
                            bits |= Self::PEA_SEED;
                            break;
                        }
                    }
                }
            }
            if (bits & Self::HAS_CALL) == 0
                && matches!(
                    block.term,
                    RTerm::Invoke { ref op, .. } if matches!(op.kind, OpKind::Call { .. })
                )
            {
                bits |= Self::HAS_CALL;
            }
            for op in &block.plain_ops {
                match &op.kind {
                    OpKind::Call { .. } => {
                        bits |= Self::HAS_CALL;
                    }
                    OpKind::Aggregate {
                        ty, active_field, ..
                    } => {
                        bits |= Self::AGGREGATE;
                        if (bits & Self::PEA_SEED) == 0
                            && active_field.is_none()
                            && op
                                .result
                                .is_some_and(|r| func.values[r].carrier == Carrier::Baseline)
                            && check_pea_ty(*ty)
                        {
                            bits |= Self::PEA_SEED;
                        }
                    }
                    OpKind::Repeat { count, .. }
                        if (bits & Self::PEA_SEED) == 0 && (2..=4).contains(count) =>
                    {
                        if let Some(res) = op.result {
                            let def = func.values[res];
                            if def.carrier == Carrier::Baseline && check_pea_ty(def.ty) {
                                bits |= Self::PEA_SEED;
                            }
                        }
                    }
                    OpKind::Const(ConstTree::Aggregate(_) | ConstTree::Variant { .. })
                        if (bits & Self::PEA_SEED) == 0 =>
                    {
                        if let Some(res) = op.result {
                            let def = func.values[res];
                            if def.carrier == Carrier::Baseline && check_pea_ty(def.ty) {
                                bits |= Self::PEA_SEED;
                            }
                        }
                    }
                    OpKind::Copy(_) => {
                        let need_clone = (bits & Self::CLONE_COPY) == 0;
                        let need_pea = (bits & (Self::PEA_SEED | Self::PEA_COPY_SEED)) == 0;
                        if need_clone || need_pea {
                            if let Some(res) = op.result {
                                let def = func.values[res];
                                if def.carrier == Carrier::Baseline {
                                    if let Some(desc) = table.get(def.ty) {
                                        if need_clone && desc.js.needs_clone {
                                            bits |= Self::CLONE_COPY;
                                        }
                                        if need_pea && could_be_pea_desc(table, def.ty, desc) {
                                            bits |= Self::PEA_COPY_SEED;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Field { .. } => {
                        bits |= Self::FIELD;
                    }
                    OpKind::CellLoad(cell) => {
                        bits |= Self::PEA_COPY_SRC;
                        if (bits & Self::UNBOXED_CELL) == 0
                            && func.cells.get(*cell).is_some_and(|c| !c.boxed)
                        {
                            bits |= Self::UNBOXED_CELL;
                        }
                    }
                    OpKind::StoreThrough { ptr, v } if (bits & Self::STORE_THROUGH) == 0 => {
                        let v_def = func.values[*v];
                        if func.values[*ptr].carrier == Carrier::Baseline
                            && v_def.carrier == Carrier::Baseline
                            && is_decomposable_store_val_ty(table, v_def.ty)
                        {
                            bits |= Self::STORE_THROUGH;
                        }
                    }
                    OpKind::SliceView { .. } => {
                        bits |= Self::SLICE_VIEW;
                    }
                    OpKind::Intrinsic { .. }
                        if (bits & Self::SLICE_VIEW) == 0
                            && op.result.is_some_and(|res| {
                                super::slice_forward::slice_view_parts(
                                    table,
                                    interns,
                                    &op.kind,
                                    func.values[res].ty,
                                )
                                .is_some()
                            }) =>
                    {
                        bits |= Self::SLICE_VIEW;
                    }
                    OpKind::Deref(_) => {
                        bits |= Self::PEA_COPY_SRC;
                        if (bits & Self::BYTE_ARRAY_DEREF) == 0 {
                            if let Some(res) = op.result {
                                let def = func.values[res];
                                if def.carrier == Carrier::Baseline {
                                    if let Some(TypeKind::Array { element, length }) =
                                        peeled_desc(table, def.ty).map(|d| &d.kind)
                                    {
                                        if (1..=8).contains(length)
                                            && table.int_info(*element) == Some((false, 8))
                                        {
                                            bits |= Self::BYTE_ARRAY_DEREF;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Cast {
                        kind:
                            kind @ (CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion),
                        v,
                        to,
                        ..
                    } => {
                        if let Some(res) = op.result {
                            let def = func.values[res];
                            let is_ptr_or_sub =
                                matches!(kind, CastKind::PtrToPtr | CastKind::Subtype);
                            if (bits & Self::PTR_TY_CAST) == 0
                                && is_ptr_or_sub
                                && def.carrier == Carrier::Baseline
                                && func.values[*v].ty != def.ty
                            {
                                bits |= Self::PTR_TY_CAST;
                            }
                            let need_prefix = (bits & Self::PREFIX_CAST_ARRAY) == 0;
                            let need_raw = (bits & Self::LOCAL_RAW_PTR) == 0
                                && is_ptr_or_sub
                                && def.carrier == Carrier::Baseline;
                            if need_prefix || need_raw {
                                let res_desc = if need_raw || *to == def.ty {
                                    table.get(def.ty)
                                } else {
                                    None
                                };
                                if need_raw {
                                    if let Some(rd) = res_desc {
                                        if rd.js.transparent.is_none()
                                            && matches!(
                                                rd.kind,
                                                TypeKind::RawPointer { pointee, .. }
                                                    if table.is_indirect(pointee)
                                            )
                                        {
                                            bits |= Self::LOCAL_RAW_PTR;
                                        }
                                    }
                                }
                                if need_prefix {
                                    let to_desc = if *to == def.ty {
                                        res_desc.and_then(|rd| {
                                            if rd.js.peeled == def.ty {
                                                Some(rd)
                                            } else {
                                                table.get(rd.js.peeled)
                                            }
                                        })
                                    } else {
                                        peeled_desc(table, *to)
                                    };
                                    if let Some(to_desc) = to_desc {
                                        if let TypeKind::RawPointer { pointee, .. }
                                        | TypeKind::Reference { pointee, .. } = to_desc.kind
                                        {
                                            if let Some(TypeKind::Array { element, length }) =
                                                table.get(pointee).map(|d| &d.kind)
                                            {
                                                if *length > 0
                                                    && peeled_desc(table, *element)
                                                        .and_then(|d| d.js.int())
                                                        .is_some_and(|i| !i.signed && i.bits() == 8)
                                                {
                                                    bits |= Self::PREFIX_CAST_ARRAY;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    OpKind::RawView {
                        root: Root::Value(_),
                        ..
                    } if (bits & Self::LOCAL_RAW_PTR) == 0 => {
                        if let Some(res) = op.result {
                            let def = func.values[res];
                            if def.carrier == Carrier::Baseline {
                                if let Some(res_desc) = table.get(def.ty) {
                                    if res_desc.js.transparent.is_none()
                                        && matches!(
                                            res_desc.kind,
                                            TypeKind::RawPointer { pointee, .. }
                                                if table.is_indirect(pointee)
                                        )
                                    {
                                        bits |= Self::LOCAL_RAW_PTR;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if has_non_entry_param && has_dedup_param_candidate(func) {
            bits |= Self::DEDUP_PARAM;
        }
        Self(bits)
    }
}

/// Rewrites every operand use matching `(from, to)` in `replacements`, transitively chasing chains,
/// using a dense `ValueId`-indexed table instead of a `BTreeMap`.
pub(super) fn substitute_dense(func: &mut Func, replacements: &[(ValueId, ValueId)]) {
    if replacements.is_empty() {
        return;
    }
    let mut map: IndexVec<ValueId, Option<ValueId>> = IndexVec::from_elem(None, func.values.len());
    for &(from, to) in replacements {
        map[from] = Some(to);
    }
    for block in &mut func.blocks {
        block.visit_values_mut(|v| {
            while let Some(next) = map.get(*v).copied().flatten() {
                if next == *v {
                    break;
                }
                *v = next;
            }
        });
    }
}

/// Scalarizes every non-escaping aggregate of `func`, in place.
#[cfg(test)]
pub fn run(func: &mut Func, table: &TypeTable) -> PeaStats {
    run_with_options(func, table, None, SinkPureMode::Enabled)
}

/// Standalone dominator-tree pure-op sinking pass (invoked once at the end of full pipelines).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "default-interns sink_pure_ops wrapper used by tests and ssa_fuzz"
    )
)]
pub(crate) fn sink_pure_ops(func: &mut Func, table: &TypeTable) -> bool {
    sink_pure_ops_with_interns(func, table, None)
}

/// Interns-aware standalone dominator-tree pure-op sinking pass.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "raw &mut Func sink_pure_ops wrapper used by tests and ssa_fuzz"
    )
)]
pub(crate) fn sink_pure_ops_with_interns(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| {
        sink_pure_ops_tracked_with_interns(fm, table, interns)
    });
    changed
}

/// Dirty-tracking [`FuncMut`] entry point for standalone pure-op sinking.
pub(crate) fn sink_pure_ops_tracked_with_interns(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> bool {
    slice_sink::sink_pure_ops_standalone_with_interns(func, table, interns)
}

/// Lightweight post-`range` slice-view forwarding for cell-free functions where branch folding
/// newly exposes `split_at` / `split_first` forwarding opportunities before `sink_pure_ops`.
pub(crate) fn forward_slice_views_post_range_tracked(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> bool {
    let presence = PeaPresence::scan(func, table, interns);
    if !presence.has(PeaPresence::SLICE_VIEW) {
        return false;
    }
    let cfg = Cfg::of(func);
    let mut du_cache = slice_sink::DefUseCache::new();
    slice_sink::forward_slice_views_with_presence(
        func,
        table,
        interns,
        &cfg,
        slice_sink::SliceForwardPhase::PrePea,
        presence,
        false,
        &mut du_cache,
    )
}

/// Interns- and mode-aware entry point for partial escape analysis.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "raw &mut Func PEA wrapper used by unit tests and ssa_fuzz"
    )
)]
pub(crate) fn run_with_options(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    sink_pure: SinkPureMode,
) -> PeaStats {
    let (stats, _) = FuncMut::track(func, |fm| {
        run_with_options_tracked(fm, table, interns, sink_pure)
    });
    stats
}

/// Runs up to 3 rounds of partial escape analysis & scalarization, invalidating `du_cache` and
/// rebuilding `Cfg` after each rewriting round.
fn run_pea_scalarize_rounds(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    base_cfg: &Cfg,
    presence: PeaPresence,
    stats: &mut PeaStats,
    du_cache: &mut slice_sink::DefUseCache,
) -> (PeaPresence, Option<Cfg>) {
    let mut rebuilt_cfg: Option<Cfg> = None;
    let mut last_post_scan = presence;
    for pea_round in 0..3 {
        let round_cfg = rebuilt_cfg.as_ref().unwrap_or(base_cfg);
        let analysis = Analysis::of(func, table, round_cfg);
        let objects = analysis.nodes.len() as u32;
        let escaped = analysis.escaped_count as u32;
        let round_scalarized = objects - escaped;
        last_post_scan = analysis.post_scan;
        if pea_round == 0 {
            stats.objects = objects;
            stats.escaped = escaped;
        }
        if round_scalarized == 0 {
            break;
        }
        let had_multi_enum_or_nested = analysis.nodes.iter().enumerate().any(|(i, n)| {
            !analysis.is_escaped(i)
                && (n.enum_info().is_some()
                    || table
                        .get(n.shape.ty)
                        .is_some_and(|d| d.js.transparent.is_some()))
        });
        match rewrite(func, table, &analysis, round_cfg) {
            Some((built, params_added)) => {
                *func.raw_mut() = built;
                stats.scalarized += round_scalarized;
                stats.params_added += params_added;
                if pea_round > 0 {
                    stats.objects += round_scalarized;
                }
                if !func.cells.is_empty() {
                    if promote_cell_borrows_tracked(func, table) {
                        sweep_dead_cell_views(func, table);
                    }
                    unbox_cells_tracked(func, table);
                }
                du_cache.invalidate();
                rebuilt_cfg = Some(Cfg::of(func));
                if !had_multi_enum_or_nested {
                    break;
                }
            }
            // The rewrite found the function in a shape it does not model. Doing nothing is
            // always correct here, so the function is left exactly as the builder made it.
            None => {
                if pea_round == 0 {
                    stats.scalarized = 0;
                    stats.escaped = objects;
                }
                break;
            }
        }
    }
    (last_post_scan, rebuilt_cfg)
}

/// Dirty-tracking [`FuncMut`] entry point for partial escape analysis.
pub(crate) fn run_with_options_tracked(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    sink_pure: SinkPureMode,
) -> PeaStats {
    let presence = PeaPresence::scan(func, table, interns);
    let only_agg_field = !presence.needs_pre_slice_views()
        && !presence.needs_copy_elide()
        && !presence.needs_analysis();
    if !presence.any_non_sink_work()
        || (only_agg_field && !slice_sink::has_potential_agg_field(func))
    {
        return match sink_pure {
            SinkPureMode::Disabled => PeaStats::default(),
            SinkPureMode::Enabled => PeaStats {
                aux_changed: slice_sink::sink_pure_ops_standalone_with_interns(
                    func, table, interns,
                ),
                ..PeaStats::default()
            },
        };
    }

    let mut ref_cache = RefTypeCache::default();
    let cfg = Cfg::of(func);
    let mut reach_cache: Option<CfgReach<'_>> = None;
    let mut du_cache = slice_sink::DefUseCache::new();
    let mut copy_cache = copy_elide::CopyElideCache::new();
    let pre_slice_changed = if presence.needs_pre_slice_views() {
        let changed = slice_sink::forward_slice_views_with_presence(
            func,
            table,
            interns,
            &cfg,
            slice_sink::SliceForwardPhase::PrePea,
            presence,
            false,
            &mut du_cache,
        );
        if changed {
            du_cache.invalidate();
        }
        changed
    } else {
        false
    };
    let pre_copy_outcome = if pre_slice_changed || presence.needs_copy_elide() {
        let outcome = copy_elide::elide_non_scalarizable_copies(
            func,
            table,
            &cfg,
            &mut reach_cache,
            &mut ref_cache,
            &mut copy_cache,
            &mut du_cache,
            (!pre_slice_changed).then_some(presence),
        );
        if outcome.changed {
            du_cache.invalidate();
        }
        outcome
    } else {
        copy_elide::CopyElideOutcome::default()
    };
    let pre_copy_changed = pre_copy_outcome.changed;
    let promoted_agg_cells = if !func.cells.is_empty()
        && (pre_slice_changed || pre_copy_changed || presence.needs_analysis())
    {
        let promoted = promote_single_store_aggregate_cells(func, table, &cfg);
        if promoted {
            du_cache.invalidate();
            copy_cache = copy_elide::CopyElideCache::new();
        }
        promoted
    } else {
        false
    };
    let mut aux_changed = pre_slice_changed || pre_copy_changed || promoted_agg_cells;

    let mut stats = PeaStats::default();
    let (post_scan, rebuilt_cfg) =
        if pre_slice_changed || pre_copy_changed || promoted_agg_cells || presence.needs_analysis()
        {
            run_pea_scalarize_rounds(func, table, &cfg, presence, &mut stats, &mut du_cache)
        } else {
            (presence, None)
        };
    if rebuilt_cfg.is_some() {
        reach_cache = None;
    }
    let (final_cfg, post_copy_changed) = match &rebuilt_cfg {
        Some(new_cfg) => {
            let mut new_reach: Option<CfgReach<'_>> = None;
            let mut new_copy_cache = copy_elide::CopyElideCache::new();
            let changed = copy_elide::elide_cross_block_copies(
                func,
                table,
                new_cfg,
                &mut new_reach,
                &mut ref_cache,
                &mut new_copy_cache,
                &mut du_cache,
                copy_elide::CopyElideOpts {
                    presence: None,
                    post_clean_only_dead_copies: false,
                },
            );
            if changed {
                du_cache.invalidate();
            }
            (new_cfg, changed)
        }
        None => {
            // When PEA made no scalarization and `elide_non_scalarizable_copies` made no changes,
            // every sub-pass except scalarizable `Copy` -> `Move` promotion already reached
            // fixpoint on this exact IR. Skip completely if no scalarizable `Copy` was deferred.
            let changed = if pre_copy_changed || promoted_agg_cells {
                copy_elide::elide_cross_block_copies(
                    func,
                    table,
                    &cfg,
                    &mut reach_cache,
                    &mut ref_cache,
                    &mut copy_cache,
                    &mut du_cache,
                    copy_elide::CopyElideOpts {
                        presence: None,
                        post_clean_only_dead_copies: false,
                    },
                )
            } else if post_scan.has(PeaPresence::CLONE_COPY)
                && pre_copy_outcome.skipped_scalarizable
            {
                let post_presence = (!pre_slice_changed).then_some(presence);
                copy_elide::elide_cross_block_copies(
                    func,
                    table,
                    &cfg,
                    &mut reach_cache,
                    &mut ref_cache,
                    &mut copy_cache,
                    &mut du_cache,
                    copy_elide::CopyElideOpts {
                        presence: post_presence,
                        post_clean_only_dead_copies: true,
                    },
                )
            } else {
                false
            };
            if changed {
                du_cache.invalidate();
            }
            (&cfg, changed)
        }
    };
    aux_changed |= post_copy_changed;
    let unboxed_post = if !func.cells.is_empty() && func.cells.iter().any(|c| c.boxed) {
        let unboxed = unbox_cells_tracked(func, table);
        if unboxed {
            du_cache.invalidate();
        }
        unboxed
    } else {
        false
    };
    aux_changed |= unboxed_post;
    let forwarded_cells = if !func.cells.is_empty() {
        forward_unboxed_cell_loads(func, table, final_cfg)
    } else {
        false
    };
    if forwarded_cells {
        du_cache.invalidate();
    }
    aux_changed |= forwarded_cells;
    let pre_slice_clean = rebuilt_cfg.is_none()
        && !pre_slice_changed
        && !pre_copy_changed
        && !promoted_agg_cells
        && !post_copy_changed
        && !unboxed_post
        && !forwarded_cells;
    // Skip the second `forward_slice_views` pass when nothing changed since the first call
    // returned false and `fold_immutable_aggregate_fields` cannot match (missing `Field` or
    // `Aggregate`).
    if !pre_slice_clean
        || (post_scan.has(PeaPresence::FIELD) && post_scan.has(PeaPresence::AGGREGATE))
    {
        let post_presence = if !pre_slice_clean {
            PeaPresence::scan(func, table, interns)
        } else {
            presence
        };
        if post_presence.needs_post_slice_views() {
            let post_slice_changed = slice_sink::forward_slice_views_with_presence(
                func,
                table,
                interns,
                final_cfg,
                slice_sink::SliceForwardPhase::PostPea,
                post_presence,
                pre_slice_clean,
                &mut du_cache,
            );
            if post_slice_changed {
                du_cache.invalidate();
            }
            aux_changed |= post_slice_changed;
        }
    }
    let array_sroa_changed = array_sroa::run(func, table, interns);
    let array_cfg = if array_sroa_changed {
        sweep_dead_cell_views(func, table);
        aux_changed = true;
        Some(Cfg::of(func))
    } else {
        None
    };
    let final_cfg = array_cfg.as_ref().unwrap_or(final_cfg);
    if sink_pure == SinkPureMode::Enabled {
        if pre_copy_changed || post_copy_changed || aux_changed {
            aux_changed |= sweep_dead_pure_copies_and_views(func);
        }
        aux_changed |= slice_sink::sink_pure_ops(func, table, interns, final_cfg);
    }
    stats.aux_changed = aux_changed;
    debug_assert_eq!(stats.scalarized + stats.escaped, stats.objects);
    stats
}

pub(super) type CellProjStep = (Option<u32>, u32, TypeId);

/// Extends a cell projection chain (`(downcast_variant, field_index, field_ty)`) with pure
/// `Downcast`/`Field` steps over non-union aggregates. Leaf directness/non-cloning is verified
/// at `OpKind::Deref` so multi-step projections through indirect containers (e.g.
/// `Option<Range>` -> `Some.0` -> `start: usize`) remain eligible for read-only load promotion.
pub(super) fn extend_cell_proj(
    table: &TypeTable,
    start_ty: TypeId,
    start_steps: &[CellProjStep],
    proj: &[Proj],
) -> Option<(Vec<CellProjStep>, TypeId)> {
    let mut steps = start_steps.to_vec();
    let mut cur_ty = start_ty;
    let mut pending_variant: Option<u32> = None;
    for step in proj {
        match *step {
            Proj::Downcast { variant } => {
                if pending_variant.is_some() {
                    return None;
                }
                let peeled = table.peeled(cur_ty);
                if !matches!(
                    table.get(peeled).map(|d| &d.kind),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    })
                ) {
                    return None;
                }
                pending_variant = Some(variant);
            }
            Proj::Field { field, ty } => {
                let peeled = table.peeled(cur_ty);
                match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Adt {
                        kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                        ..
                    })
                    | Some(TypeKind::Tuple(_)) => {}
                    _ => return None,
                }
                if table.crosses_transparent_union(cur_ty) || table.crosses_transparent_union(ty) {
                    return None;
                }
                let desc = table.field(cur_ty, pending_variant.map(VariantIdx), FieldIdx(field))?;
                if desc.ty != ty {
                    return None;
                }
                steps.push((pending_variant.take(), field, ty));
                cur_ty = ty;
            }
            _ => return None,
        }
    }
    if pending_variant.is_some() {
        return None;
    }
    Some((steps, cur_ty))
}

fn record_cell_alias(
    func: &Func,
    table: &TypeTable,
    res: Option<ValueId>,
    target: (Vec<CellProjStep>, TypeId),
    aliases: &mut LookupMap<ValueId, (Vec<CellProjStep>, TypeId)>,
    queue: &mut Vec<ValueId>,
) -> bool {
    let Some(res) = res else {
        return true;
    };
    let res_def = func.values[res];
    if res_def.carrier != Carrier::Baseline || table.pointee(res_def.ty) != Some(target.1) {
        return false;
    }
    match aliases.entry(res) {
        std::collections::hash_map::Entry::Vacant(slot) => {
            slot.insert(target);
            queue.push(res);
            true
        }
        std::collections::hash_map::Entry::Occupied(slot) => slot.get() == &target,
    }
}

struct NonEmptyProj {
    first: CellProjStep,
    rest: Vec<CellProjStep>,
}

struct TransparentWrapStep {
    wrapper_ty: TypeId,
    field: u32,
    field_tys: Vec<TypeId>,
}

/// Verifies that `steps` starting from `cell_ty` is a pure chain of single-non-ZST-field
/// transparent struct/tuple wrappers (zero enums, zero unions, every sibling field an inhabited
/// ZST) so a `StoreThrough` to the projected leaf can be reconstructed into a whole-cell
/// `CellStore` via transparent `Aggregate` wrappers.
fn transparent_store_wrappers(
    table: &TypeTable,
    cell_ty: TypeId,
    steps: &[CellProjStep],
) -> Option<Vec<TransparentWrapStep>> {
    if steps.is_empty() {
        return Some(Vec::new());
    }
    let mut cur_ty = cell_ty;
    let mut wrappers = Vec::with_capacity(steps.len());
    for &(variant, field, step_ty) in steps {
        if variant.is_some() {
            return None;
        }
        let desc = table.get(cur_ty)?;
        if desc.js.is_indirect || desc.js.crosses_transparent_union || desc.layout.is_zst() {
            return None;
        }
        let tf = desc.js.transparent?;
        if tf.field.as_u32() != field || tf.ty != step_ty || tf.ty == cur_ty {
            return None;
        }
        let field_tys: Vec<TypeId> = match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => fields.iter().map(|f| f.ty).collect(),
            TypeKind::Tuple(fields) => fields.clone(),
            _ => return None,
        };
        if field_tys.get(field as usize).copied() != Some(step_ty) {
            return None;
        }
        for (idx, &fty) in field_tys.iter().enumerate() {
            if idx != field as usize && !candidates::is_inhabited_zst(table, fty) {
                return None;
            }
        }
        wrappers.push(TransparentWrapStep {
            wrapper_ty: cur_ty,
            field,
            field_tys,
        });
        cur_ty = step_ty;
    }
    Some(wrappers)
}

enum CellRewrite {
    Load(CellId),
    ProjectedLoad {
        cell: CellId,
        cell_ty: TypeId,
        steps: NonEmptyProj,
    },
    Store {
        cell: CellId,
        v: ValueId,
        wrappers: Vec<TransparentWrapStep>,
    },
}

/// Promotes `BorrowView { root: Root::Cell(c), path }` (empty path or pure `Downcast`/`Field`
/// projections) whose only uses (including `Copy`/`Move` aliases and `[Proj::Deref, ...]`
/// reborrows/projections) are `Deref`/`StoreThrough` into direct `CellLoad(c)` (+ `Field` chain)
/// or `CellStore { cell: c, v }` ops for direct, non-cloned cell types (including `NullNiche`
/// enums such as `Option<Ordering>`).
///
/// Dead `BorrowView` / alias ops are left unused for `dce` to sweep so `Func::verify` stays valid.
#[inline]
fn is_direct_non_cloning_cell(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(ty)
        .is_none_or(|d| !d.js.is_indirect && !d.js.needs_clone)
}

pub(crate) fn promote_cell_borrows(func: &mut Func, table: &TypeTable) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| promote_cell_borrows_tracked(fm, table));
    changed
}

struct CellBorrowUseIndex {
    non_edge_term_uses: BitSet<ValueId>,
    edge_arg_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    param_incoming: IndexVec<ValueId, Vec<ValueId>>,
    param_block: IndexVec<ValueId, Option<RBlockId>>,
    value_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
}

fn build_cell_borrow_use_index(func: &Func) -> CellBorrowUseIndex {
    let n_values = func.values.len();
    let mut non_edge_term_uses: BitSet<ValueId> = BitSet::with_capacity(n_values);
    let mut edge_arg_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_values);
    let mut param_incoming: IndexVec<ValueId, Vec<ValueId>> =
        IndexVec::from_elem(Vec::new(), n_values);
    let mut param_block: IndexVec<ValueId, Option<RBlockId>> = IndexVec::from_elem(None, n_values);
    let mut value_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_values);
    for (block_id, block) in func.blocks.iter_enumerated() {
        for &param in &block.params {
            if let Some(slot) = param_block.get_mut(param) {
                *slot = Some(block_id);
            }
        }
        match &block.term {
            RTerm::Switch { scrut, .. }
            | RTerm::Return(Some(scrut))
            | RTerm::Throw(Some(scrut))
                if func.values.get(*scrut).is_some() =>
            {
                non_edge_term_uses.insert(*scrut);
            }
            _ => {}
        }
        block.term.for_each_target(|target| {
            let target_params = &func.blocks[target.block].params;
            for (pos, &arg) in target.args.iter().enumerate() {
                if let Some(list) = edge_arg_uses.get_mut(arg) {
                    if !list.contains(&(target.block, pos)) {
                        list.push((target.block, pos));
                    }
                }
                if let Some(&param) = target_params.get(pos) {
                    if let Some(in_list) = param_incoming.get_mut(param) {
                        in_list.push(arg);
                    }
                }
            }
        });
        for (op_idx, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                if let Some(list) = value_uses.get_mut(v) {
                    if list.last().copied() != Some((block_id, op_idx)) {
                        list.push((block_id, op_idx));
                    }
                }
            });
        }
    }
    CellBorrowUseIndex {
        non_edge_term_uses,
        edge_arg_uses,
        param_incoming,
        param_block,
        value_uses,
    }
}

struct CellBorrowRootAudit {
    derefs: Vec<(RBlockId, usize, Vec<CellProjStep>)>,
    stores: Vec<(RBlockId, usize, ValueId, Vec<TransparentWrapStep>)>,
}

fn audit_cell_borrow_root(
    func: &Func,
    table: &TypeTable,
    index: &CellBorrowUseIndex,
    preds_cache: &mut Option<IndexVec<RBlockId, Vec<RBlockId>>>,
    cell: CellId,
    root_site: (RBlockId, usize, ValueId, Vec<CellProjStep>, TypeId),
    allow_whole_ops: bool,
) -> Option<CellBorrowRootAudit> {
    let (root_block, root_op_idx, root_val, root_steps, root_ty) = root_site;
    let cell_ty = func.cells[cell].ty;

    let mut aliases: LookupMap<ValueId, (Vec<CellProjStep>, TypeId)> = LookupMap::new();
    let mut queue: Vec<ValueId> = Vec::new();
    aliases.insert(root_val, (root_steps, root_ty));
    queue.push(root_val);
    let mut visited_block_params: Vec<ValueId> = Vec::new();
    let mut derefs: Vec<(RBlockId, usize, Vec<CellProjStep>)> = Vec::new();
    let mut stores: Vec<(RBlockId, usize, ValueId, Vec<TransparentWrapStep>)> = Vec::new();

    while let Some(ptr) = queue.pop() {
        if index.non_edge_term_uses.contains(ptr) {
            return None;
        }
        let Some((ptr_steps, ptr_ty)) = aliases.get(&ptr).cloned() else {
            continue;
        };
        if let Some(targets) = index.edge_arg_uses.get(ptr) {
            for &(target_bb, pos) in targets {
                // Entry block params receive external function arguments; never promote
                // through an entry block backedge.
                if target_bb == FuncBuilder::ENTRY {
                    return None;
                }
                let &target_param = func.blocks[target_bb].params.get(pos)?;
                if let Some(existing) = aliases.get(&target_param) {
                    if existing.0 != ptr_steps || existing.1 != ptr_ty {
                        return None;
                    }
                } else {
                    if !record_cell_alias(
                        func,
                        table,
                        Some(target_param),
                        (ptr_steps.clone(), ptr_ty),
                        &mut aliases,
                        &mut queue,
                    ) {
                        return None;
                    }
                    visited_block_params.push(target_param);
                }
            }
        }
        let Some(uses) = index.value_uses.get(ptr) else {
            continue;
        };
        for &(b_id, o_idx) in uses {
            let use_op = func.blocks[b_id].op(o_idx)?;
            match &use_op.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype,
                    v: src,
                    ..
                } if *src == ptr => {
                    if !record_cell_alias(
                        func,
                        table,
                        use_op.result,
                        (ptr_steps.clone(), ptr_ty),
                        &mut aliases,
                        &mut queue,
                    ) {
                        return None;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    ..
                } if *src == ptr => {
                    let [Proj::Deref, rest @ ..] = path.as_slice() else {
                        return None;
                    };
                    let next = if rest.is_empty() {
                        (ptr_steps.clone(), ptr_ty)
                    } else {
                        extend_cell_proj(table, ptr_ty, &ptr_steps, rest)?
                    };
                    if !record_cell_alias(
                        func,
                        table,
                        use_op.result,
                        next,
                        &mut aliases,
                        &mut queue,
                    ) {
                        return None;
                    }
                }
                OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    mutable: false,
                } if *src == ptr => {
                    let [Proj::Deref, rest @ ..] = path.as_slice() else {
                        return None;
                    };
                    let next = if rest.is_empty() {
                        (ptr_steps.clone(), ptr_ty)
                    } else {
                        extend_cell_proj(table, ptr_ty, &ptr_steps, rest)?
                    };
                    if !record_cell_alias(
                        func,
                        table,
                        use_op.result,
                        next,
                        &mut aliases,
                        &mut queue,
                    ) {
                        return None;
                    }
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    glue: DropGlue::None,
                    ..
                } if *v == ptr => {}
                OpKind::Deref(p) if *p == ptr => {
                    if ptr_steps.is_empty() {
                        if !allow_whole_ops {
                            return None;
                        }
                    } else if table.is_indirect(ptr_ty) || table.needs_clone(ptr_ty) {
                        return None;
                    }
                    if let Some(res) = use_op.result {
                        let res_def = func.values[res];
                        if res_def.ty != ptr_ty || res_def.carrier != Carrier::Baseline {
                            return None;
                        }
                    } else if !ptr_steps.is_empty() {
                        return None;
                    }
                    derefs.push((b_id, o_idx, ptr_steps.clone()));
                }
                OpKind::StoreThrough { ptr: p, v } if *p == ptr && *v != ptr && allow_whole_ops => {
                    let val_def = func.values[*v];
                    if val_def.carrier != Carrier::Baseline {
                        return None;
                    }
                    if ptr_steps.is_empty() {
                        if val_def.ty != cell_ty {
                            return None;
                        }
                        stores.push((b_id, o_idx, *v, Vec::new()));
                    } else {
                        if val_def.ty != ptr_ty {
                            return None;
                        }
                        let wrappers = transparent_store_wrappers(table, cell_ty, &ptr_steps)?;
                        stores.push((b_id, o_idx, *v, wrappers));
                    }
                }
                _ => return None,
            }
        }
    }

    // When tracing through `BlockParam`s (e.g. loop-carried iterator/closure captures):
    // 1. Verify EVERY incoming edge to every visited `BlockParam` carries an alias of this
    //    exact `(cell, steps, ty)` (rejecting joins with other cells/values).
    // 2. Verify no `CellAlloc(cell)` can execute on any path between `root_op` and any
    //    promoted `Deref`, `StoreThrough`, or visited `BlockParam` block entry (preventing stale
    //    references across re-allocation, including self-loop backedges through `root_block`).
    if !visited_block_params.is_empty() {
        for &bp in &visited_block_params {
            let expected = aliases.get(&bp)?;
            let incomings = &index.param_incoming[bp];
            if incomings.is_empty()
                || !incomings
                    .iter()
                    .all(|in_v| aliases.get(in_v) == Some(expected))
            {
                return None;
            }
        }
        let mut check_sites: Vec<(RBlockId, usize)> =
            Vec::with_capacity(derefs.len() + stores.len() + visited_block_params.len());
        check_sites.extend(derefs.iter().map(|&(b, o, _)| (b, o)));
        for &(b_id, o_idx, _, _) in &stores {
            check_sites.push((b_id, o_idx));
        }
        for &bp in &visited_block_params {
            check_sites.push((index.param_block[bp]?, 0));
        }
        if !check_sites.is_empty() {
            let preds = preds_cache.get_or_insert_with(|| {
                let mut p: IndexVec<RBlockId, Vec<RBlockId>> =
                    IndexVec::from_elem(Vec::new(), func.blocks.len());
                for (bi, blk) in func.blocks.iter_enumerated() {
                    blk.term.for_each_succ(|succ| {
                        if !p[succ].contains(&bi) {
                            p[succ].push(bi);
                        }
                    });
                }
                p
            });
            if cell_realloc_between(func, preds, cell, root_block, root_op_idx, &check_sites) {
                return None;
            }
        }
    }

    if derefs.is_empty() && stores.is_empty() {
        return None;
    }
    Some(CellBorrowRootAudit { derefs, stores })
}

/// Promotes single-store indirect aggregate cells (`CellAlloc(c); init = Aggregate(...);
/// CellStore(c, init); BorrowView(Cell(c), ...)`) to value-rooted borrows (`BorrowView(Value(init),
/// ...)`) so PEA immediately sees and scalarizes local `mut` iterators (`Chain`, `Flatten`,
/// `Filter`, `Map`) and local `mut` closures capturing outer cells.
///
/// Soundness: requires `c.ty` to be `is_indirect`, non-ZST, non-transparent, non-union,
/// `could_be_pea_type`; exactly one `CellAlloc(c)` dominating the sole `CellStore { cell: c, v:
/// init }`; zero `CellLoad(c)`, zero `RawView(Cell(c))`, zero non-trivial `Drop(Cell(c))`; `init`
/// freshly constructed in the same block as `CellStore` with sole use at that `CellStore`; every
/// `BorrowView(Cell(c), path)` strictly dominated by the `CellStore` and having `PointerForm::Thin`
/// when `path.is_empty()`. Because an `is_indirect` cell's `Thin` or field-projected borrows
/// eagerly read `c[0]` = `init` (and `c` is never overwritten again), `Root::Value(init)` lowers
/// identically even if PEA later leaves `init` escaped.
fn promote_single_store_aggregate_cells(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &Cfg,
) -> bool {
    let n_cells = func.cells.len();
    if n_cells == 0 {
        return false;
    }
    let mut candidate: BitSet<CellId> = BitSet::with_capacity(n_cells);
    for (ci, cell) in func.cells.iter_enumerated() {
        let Some(desc) = table.get(cell.ty) else {
            continue;
        };
        if desc.js.is_indirect
            && !desc.layout.is_zst()
            && desc.js.transparent.is_none()
            && !desc.js.crosses_transparent_union
            && could_be_pea_desc(table, cell.ty, desc)
        {
            candidate.insert(ci);
        }
    }
    if candidate.is_empty() {
        return false;
    }

    let mut disqualified: BitSet<CellId> = BitSet::with_capacity(n_cells);
    let mut alloc_site: IndexVec<CellId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, n_cells);
    let mut store_site: IndexVec<CellId, Option<(RBlockId, usize, ValueId)>> =
        IndexVec::from_elem(None, n_cells);
    let mut borrow_sites: IndexVec<CellId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut use_counts: IndexVec<ValueId, u32> = IndexVec::from_elem(0, func.values.len());
    let mut fresh_def_block: IndexVec<ValueId, Option<RBlockId>> =
        IndexVec::from_elem(None, func.values.len());

    for (bb, block) in func.blocks.iter_enumerated() {
        let plain_len = block.plain_ops.len();
        for (oi, op) in block.all_ops().enumerate() {
            let is_noop_val_drop = matches!(
                &op.kind,
                OpKind::Drop {
                    root: Root::Value(_),
                    path,
                    glue: DropGlue::None,
                } if path.is_empty()
            );
            if !is_noop_val_drop {
                op.kind.for_each_use(|v| {
                    if let Some(slot) = use_counts.get_mut(v) {
                        *slot = slot.saturating_add(1);
                    }
                });
            }
            if oi < plain_len {
                if let Some(res) = op.result {
                    match &op.kind {
                        OpKind::Aggregate {
                            active_field: None, ..
                        }
                        | OpKind::Const(ConstTree::Aggregate(_) | ConstTree::Variant { .. }) => {
                            fresh_def_block[res] = Some(bb);
                        }
                        OpKind::Move(src) if fresh_def_block[*src] == Some(bb) => {
                            fresh_def_block[res] = Some(bb);
                        }
                        _ => {}
                    }
                }
            }
            match &op.kind {
                OpKind::CellAlloc(c) if candidate.contains(*c) => {
                    if oi >= plain_len || alloc_site[*c].is_some() {
                        disqualified.insert(*c);
                    } else {
                        alloc_site[*c] = Some((bb, oi));
                    }
                }
                OpKind::CellStore { cell: c, v } if candidate.contains(*c) => {
                    if oi >= plain_len || store_site[*c].is_some() {
                        disqualified.insert(*c);
                    } else {
                        store_site[*c] = Some((bb, oi, *v));
                    }
                }
                OpKind::CellLoad(c)
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } if candidate.contains(*c) => {
                    disqualified.insert(*c);
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue,
                    ..
                } if candidate.contains(*c) && !matches!(glue, DropGlue::None) => {
                    disqualified.insert(*c);
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if candidate.contains(*c) => {
                    let empty_ok = !path.is_empty()
                        || op.result.is_some_and(|r| {
                            let def = func.values[r];
                            def.carrier == Carrier::Baseline
                                && table.pointer_form(def.ty) == Some(PointerForm::Thin)
                        });
                    if oi >= plain_len || !empty_ok {
                        disqualified.insert(*c);
                    } else {
                        borrow_sites[*c].push((bb, oi));
                    }
                }
                _ => {}
            }
        }
        block.term.for_each_use(|v| {
            if let Some(slot) = use_counts.get_mut(v) {
                *slot = slot.saturating_add(1);
            }
        });
    }

    let mut promoted: BTreeMap<CellId, ValueId> = BTreeMap::new();
    for ci in func.cells.indices() {
        if !candidate.contains(ci) || disqualified.contains(ci) || borrow_sites[ci].is_empty() {
            continue;
        }
        let (Some((alloc_bb, alloc_idx)), Some((store_bb, store_idx, init_val))) =
            (alloc_site[ci], store_site[ci])
        else {
            continue;
        };
        let init_def = func.values[init_val];
        if init_def.ty != func.cells[ci].ty
            || init_def.carrier != Carrier::Baseline
            || use_counts[init_val] != 1
            || fresh_def_block[init_val] != Some(store_bb)
        {
            continue;
        }
        let alloc_dom_store = if alloc_bb == store_bb {
            alloc_idx < store_idx
        } else {
            cfg.doms.dominates(alloc_bb, store_bb)
        };
        if !alloc_dom_store {
            continue;
        }
        let store_dom_all_borrows = borrow_sites[ci].iter().all(|&(b_bb, b_idx)| {
            if b_bb == store_bb {
                store_idx < b_idx
            } else {
                cfg.doms.dominates(store_bb, b_bb)
            }
        });
        if !store_dom_all_borrows {
            continue;
        }
        promoted.insert(ci, init_val);
    }

    if promoted.is_empty() {
        return false;
    }

    let raw = func.raw_mut();
    for block in &mut raw.blocks {
        for op in &mut block.plain_ops {
            if let OpKind::BorrowView {
                root: root @ Root::Cell(_),
                ..
            } = &mut op.kind
            {
                if let Root::Cell(c) = *root {
                    if let Some(&init_val) = promoted.get(&c) {
                        *root = Root::Value(init_val);
                    }
                }
            }
        }
        block.plain_ops.retain(|op| {
            !matches!(
                op.kind,
                OpKind::CellAlloc(c)
                    | OpKind::CellStore { cell: c, .. }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        glue: DropGlue::None,
                        ..
                    } if promoted.contains_key(&c)
            )
        });
    }
    true
}

pub(crate) fn promote_cell_borrows_tracked(func: &mut FuncMut<'_>, table: &TypeTable) -> bool {
    let mut whole_eligible: BitSet<CellId> = BitSet::with_capacity(func.cells.len());
    let mut proj_eligible: BitSet<CellId> = BitSet::with_capacity(func.cells.len());
    for (ci, c) in func.cells.iter_enumerated() {
        if is_direct_non_cloning_cell(table, c.ty)
            || (!table.is_indirect(c.ty) && is_unborrowed_unboxable_cell_ty(table, c.ty))
        {
            whole_eligible.insert(ci);
            proj_eligible.insert(ci);
        } else if is_unborrowed_unboxable_cell_ty(table, c.ty) {
            proj_eligible.insert(ci);
        }
    }
    if proj_eligible.is_empty() {
        return false;
    }
    let has_cell_borrow = func.blocks.iter().any(|block| {
        block.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                } if proj_eligible.contains(cell)
            )
        })
    });
    if !has_cell_borrow {
        return false;
    }

    let index = build_cell_borrow_use_index(func);
    let mut preds_cache: Option<IndexVec<RBlockId, Vec<RBlockId>>> = None;
    let mut rewrites: BTreeMap<(RBlockId, usize), CellRewrite> = BTreeMap::new();
    for (root_block, block) in func.blocks.iter_enumerated() {
        for (root_op_idx, op) in block.plain_ops.iter().enumerate() {
            let OpKind::BorrowView {
                root: Root::Cell(cell),
                path,
                ..
            } = &op.kind
            else {
                continue;
            };
            let cell = *cell;
            let Some(root_val) = op.result else {
                continue;
            };
            let allow_whole = whole_eligible.contains(cell);
            if path.is_empty() {
                if !allow_whole {
                    continue;
                }
            } else if !proj_eligible.contains(cell) {
                continue;
            }
            let cell_ty = func.cells[cell].ty;
            let Some((root_steps, root_ty)) = (if path.is_empty() {
                Some((Vec::new(), cell_ty))
            } else {
                extend_cell_proj(table, cell_ty, &[], path)
            }) else {
                continue;
            };
            let root_def = func.values[root_val];
            if root_def.carrier != Carrier::Baseline || table.pointee(root_def.ty) != Some(root_ty)
            {
                continue;
            }
            let Some(audit) = audit_cell_borrow_root(
                func,
                table,
                &index,
                &mut preds_cache,
                cell,
                (root_block, root_op_idx, root_val, root_steps, root_ty),
                allow_whole,
            ) else {
                continue;
            };
            for (b_id, o_idx, steps) in audit.derefs {
                let mut iter = steps.into_iter();
                let rw = match iter.next() {
                    None => CellRewrite::Load(cell),
                    Some(first) => CellRewrite::ProjectedLoad {
                        cell,
                        cell_ty,
                        steps: NonEmptyProj {
                            first,
                            rest: iter.collect(),
                        },
                    },
                };
                rewrites.insert((b_id, o_idx), rw);
            }
            for (b_id, o_idx, v, wrappers) in audit.stores {
                rewrites.insert((b_id, o_idx), CellRewrite::Store { cell, v, wrappers });
            }
        }
    }

    if rewrites.is_empty() {
        return false;
    }
    let raw = func.raw_mut();
    apply_cell_borrow_rewrites(raw, rewrites);
    guard_mutated_param_cells(raw, table);
    true
}

/// Returns `true` if any CFG path from `(root_block, root_op_idx)` to any `(b_id, o_idx)` in
/// `read_sites` passes through `OpKind::CellAlloc(cell)` without passing through `(root_block,
/// root_op_idx)` again first.
fn cell_realloc_between(
    func: &Func,
    preds: &IndexVec<RBlockId, Vec<RBlockId>>,
    cell: CellId,
    root_block: RBlockId,
    root_op_idx: usize,
    read_sites: &[(RBlockId, usize)],
) -> bool {
    let mut visited_from_end: BitSet<RBlockId> = BitSet::with_capacity(func.blocks.len());
    let mut work: Vec<RBlockId> = Vec::new();
    for &(b_id, o_idx) in read_sites {
        let mut hit_root = false;
        let ops = &func.blocks[b_id].plain_ops;
        let start = o_idx.min(ops.len());
        for idx in (0..start).rev() {
            if b_id == root_block && idx == root_op_idx {
                hit_root = true;
                break;
            }
            if matches!(ops[idx].kind, OpKind::CellAlloc(c) if c == cell) {
                return true;
            }
        }
        if !hit_root {
            for &pred in &preds[b_id] {
                if visited_from_end.insert(pred) {
                    work.push(pred);
                }
            }
        }
    }
    while let Some(bb) = work.pop() {
        let mut hit_root = false;
        let ops = &func.blocks[bb].plain_ops;
        for idx in (0..ops.len()).rev() {
            if bb == root_block && idx == root_op_idx {
                hit_root = true;
                break;
            }
            if matches!(ops[idx].kind, OpKind::CellAlloc(c) if c == cell) {
                return true;
            }
        }
        if !hit_root {
            for &pred in &preds[bb] {
                if visited_from_end.insert(pred) {
                    work.push(pred);
                }
            }
        }
    }
    false
}

fn apply_cell_borrow_rewrites(func: &mut Func, rewrites: BTreeMap<(RBlockId, usize), CellRewrite>) {
    let mut by_block: BTreeMap<RBlockId, BTreeMap<usize, CellRewrite>> = BTreeMap::new();
    for ((b_id, o_idx), rw) in rewrites {
        by_block.entry(b_id).or_default().insert(o_idx, rw);
    }
    for (b_id, block_rws) in by_block {
        let old_ops = std::mem::take(&mut func.blocks[b_id].plain_ops);
        let mut new_ops = Vec::with_capacity(old_ops.len() + block_rws.len() * 2);
        for (o_idx, mut op) in old_ops.into_iter().enumerate() {
            match block_rws.get(&o_idx) {
                None => new_ops.push(op),
                Some(CellRewrite::Load(cell)) => {
                    op.kind = OpKind::CellLoad(*cell);
                    new_ops.push(op);
                }
                Some(CellRewrite::Store { cell, v, wrappers }) => {
                    let origin = op.origin;
                    let mut cur = *v;
                    for step in wrappers.iter().rev() {
                        let mut fields = Vec::with_capacity(step.field_tys.len());
                        for (idx, &fty) in step.field_tys.iter().enumerate() {
                            if idx == step.field as usize {
                                fields.push(cur);
                            } else {
                                let z = func.push_value(fty, Carrier::Baseline, origin);
                                new_ops.push(Op {
                                    result: Some(z),
                                    origin,
                                    kind: OpKind::Const(ConstTree::Unit),
                                });
                                fields.push(z);
                            }
                        }
                        let wrapped = func.push_value(step.wrapper_ty, Carrier::Baseline, origin);
                        new_ops.push(Op {
                            result: Some(wrapped),
                            origin,
                            kind: OpKind::Aggregate {
                                ty: step.wrapper_ty,
                                variant: 0,
                                active_field: None,
                                fields,
                            },
                        });
                        cur = wrapped;
                    }
                    op.kind = OpKind::CellStore {
                        cell: *cell,
                        v: cur,
                    };
                    new_ops.push(op);
                }
                Some(CellRewrite::ProjectedLoad {
                    cell,
                    cell_ty,
                    steps,
                }) => {
                    let origin = op.origin;
                    let load_id = func.push_value(*cell_ty, Carrier::Baseline, origin);
                    new_ops.push(Op {
                        result: Some(load_id),
                        origin,
                        kind: OpKind::CellLoad(*cell),
                    });
                    let mut cur = load_id;
                    let (last_variant, last_field) = match steps.rest.split_last() {
                        None => (steps.first.0, steps.first.1),
                        Some((&(last_variant, last_field, _), middle)) => {
                            for &(variant, field, step_ty) in
                                std::iter::once(&steps.first).chain(middle.iter())
                            {
                                let mid = func.push_value(step_ty, Carrier::Baseline, origin);
                                new_ops.push(Op {
                                    result: Some(mid),
                                    origin,
                                    kind: OpKind::Field {
                                        base: cur,
                                        variant,
                                        field,
                                    },
                                });
                                cur = mid;
                            }
                            (last_variant, last_field)
                        }
                    };
                    op.kind = OpKind::Field {
                        base: cur,
                        variant: last_variant,
                        field: last_field,
                    };
                    new_ops.push(op);
                }
            }
        }
        func.blocks[b_id].plain_ops = new_ops;
    }
}

/// Removes dead pure pointer/view alias ops (via `dce::run`, which also compacts `func.values`
/// to preserve `Func::verify`) so `unbox_cells_tracked` can unbox freshly promoted cells in the
/// same PEA round without waiting for a separate pipeline DCE pass.
/// Lightweight, strictly non-CFG-mutating sweep of dead 0-use pure `Copy`, read-only
/// `BorrowView`/`RawView`, `RcDeref`/`NativeRcDeref`, and no-op `Drop` ops left orphaned by
/// `copy_elide` / GVN so downstream `slice_sink::rematerialize_non_escaping_slot_offsets` never
/// mistakes a dead `Copy(p)` in `def_bb` for an escaping use.
fn sweep_dead_pure_copies_and_views(func: &mut FuncMut<'_>) -> bool {
    let n_vals = func.values.len();
    let mut uses: IndexVec<ValueId, u32> = IndexVec::from_elem(0, n_vals);
    let mut def_loc: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, n_vals);
    let is_seed_sweepable = |kind: &OpKind| -> bool {
        match kind {
            OpKind::Copy(_)
            | OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::RcDeref | StandardOperation::NativeRcDeref,
                    ),
                ..
            } => true,
            OpKind::NativeRc(rc) => {
                matches!(rc.action, mires_jir_ssa::repr::NativeRcAction::Deref { .. })
            }
            _ => false,
        }
    };
    let is_cascade_sweepable = |kind: &OpKind| -> bool {
        is_seed_sweepable(kind)
            || matches!(
                kind,
                OpKind::BorrowView { mutable: false, .. } | OpKind::RawView { mutable: false, .. }
            )
    };
    let mut seed_locs: Vec<(ValueId, RBlockId, usize)> = Vec::new();
    for (bb, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                if is_cascade_sweepable(&op.kind) {
                    def_loc[res] = Some((bb, oi));
                    if is_seed_sweepable(&op.kind) {
                        seed_locs.push((res, bb, oi));
                    }
                }
            }
            op.kind.for_each_use(|v| {
                if let Some(slot) = uses.get_mut(v) {
                    *slot = slot.saturating_add(1);
                }
            });
        }
        if let Some(inv) = block.invoke_op() {
            inv.kind.for_each_use(|v| {
                if let Some(slot) = uses.get_mut(v) {
                    *slot = slot.saturating_add(1);
                }
            });
        }
        block.term.for_each_use(|v| {
            if let Some(slot) = uses.get_mut(v) {
                *slot = slot.saturating_add(1);
            }
        });
    }
    if seed_locs.is_empty() {
        return false;
    }

    let mut queue: Vec<(RBlockId, usize)> = Vec::new();
    for (v, bb, oi) in seed_locs {
        if uses[v] == 0 {
            queue.push((bb, oi));
        }
    }
    if queue.is_empty() {
        return false;
    }

    let mut dead_by_block: BTreeMap<RBlockId, BTreeSet<usize>> = BTreeMap::new();
    while let Some((bb, oi)) = queue.pop() {
        if !dead_by_block.entry(bb).or_default().insert(oi) {
            continue;
        }
        func.blocks[bb].plain_ops[oi].kind.for_each_use(|u| {
            if let Some(slot) = uses.get_mut(u) {
                if *slot > 0 {
                    *slot -= 1;
                    if *slot == 0 {
                        if let Some(loc) = def_loc[u] {
                            queue.push(loc);
                        }
                    }
                }
            }
        });
    }

    for (bb, dead_ois) in dead_by_block {
        let plain_ops = func.plain_ops_mut(bb);
        for oi in dead_ois.into_iter().rev() {
            plain_ops.remove(oi);
        }
    }
    crate::opt::dce::cleanup::compact_values(func.raw_mut());
    true
}

fn sweep_dead_cell_views(func: &mut FuncMut<'_>, table: &TypeTable) {
    let mut witnesses = Vec::new();
    let _swept = crate::opt::dce::run_with(
        func.raw_mut(),
        table,
        &crate::opt::dce::Options::default(),
        &mut witnesses,
    );
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CellDataflowVal {
    Top,
    Val(ValueId),
    Bot,
}

impl CellDataflowVal {
    #[inline]
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (Self::Val(a), Self::Val(b)) if a == b => Self::Val(a),
            _ => Self::Bot,
        }
    }
}

/// Forward reaching-store dataflow for unboxed, unborrowed, direct non-cloning cells:
/// replaces any `CellLoad(c)` dominated by a unique reaching `CellStore { cell: c, v }` (whether
/// intra-block, across branches, or inside a loop body that overwrites `c` before reading it)
/// with `v`, and deletes `CellStore`/`CellAlloc`/no-op `Drop` ops for cells with zero remaining
/// `CellLoad`s.
fn forward_unboxed_cell_loads(func: &mut FuncMut<'_>, table: &TypeTable, cfg: &Cfg) -> bool {
    let n_cells = func.cells.len();
    if n_cells == 0 || cfg.doms.rpo.is_empty() {
        return false;
    }

    let mut cell_rooted: BitSet<CellId> = BitSet::with_capacity(n_cells);
    let mut has_load: BitSet<CellId> = BitSet::with_capacity(n_cells);
    let mut has_store_or_alloc: BitSet<CellId> = BitSet::with_capacity(n_cells);
    let mut moved: BitSet<ValueId> = BitSet::with_capacity(func.values.len());

    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(m) = op.kind.moved() {
                if func.values.get(m).is_some() {
                    moved.insert(m);
                }
            }
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    if func.cells.get(*c).is_some() {
                        cell_rooted.insert(*c);
                    }
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    if func.cells.get(*c).is_some() {
                        cell_rooted.insert(*c);
                    }
                }
                OpKind::CellLoad(c) if func.cells.get(*c).is_some() => {
                    has_load.insert(*c);
                }
                OpKind::CellStore { cell: c, .. } | OpKind::CellAlloc(c)
                    if func.cells.get(*c).is_some() =>
                {
                    has_store_or_alloc.insert(*c);
                }
                _ => {}
            }
        }
    }

    let mut cell_ord: IndexVec<CellId, Option<usize>> = IndexVec::from_elem(None, n_cells);
    let mut eligible_cells: Vec<CellId> = Vec::new();
    let mut dead_only_cells: BitSet<CellId> = BitSet::with_capacity(n_cells);
    for (ci, c) in func.cells.iter_enumerated() {
        if c.boxed || cell_rooted.contains(ci) || !is_direct_non_cloning_cell(table, c.ty) {
            continue;
        }
        if has_load.contains(ci) && has_store_or_alloc.contains(ci) {
            cell_ord[ci] = Some(eligible_cells.len());
            eligible_cells.push(ci);
        } else if !has_load.contains(ci) && has_store_or_alloc.contains(ci) {
            dead_only_cells.insert(ci);
        }
    }
    if eligible_cells.is_empty() && dead_only_cells.is_empty() {
        return false;
    }

    let mut replacements: Vec<(ValueId, ValueId)> = Vec::new();
    let mut remove_loads: BTreeMap<RBlockId, Vec<(usize, ValueId)>> = BTreeMap::new();

    if !eligible_cells.is_empty() {
        let k = eligible_cells.len();
        // Record `(def_bb, def_pos)` for dominance checks: block params use `0`, plain ops use
        // `op_idx + 1`, invoke results use `usize::MAX`.
        let mut def_loc: IndexVec<ValueId, Option<(RBlockId, usize)>> =
            IndexVec::from_elem(None, func.values.len());
        for (bb, block) in func.blocks.iter_enumerated() {
            for &param in &block.params {
                def_loc[param] = Some((bb, 0));
            }
            for (oi, op) in block.plain_ops.iter().enumerate() {
                if let Some(res) = op.result {
                    def_loc[res] = Some((bb, oi + 1));
                }
            }
            if let Some(inv) = block.invoke_op() {
                if let Some(res) = inv.result {
                    def_loc[res] = Some((bb, usize::MAX));
                }
            }
        }

        let mut out_state: IndexVec<RBlockId, Vec<CellDataflowVal>> =
            IndexVec::from_elem(vec![CellDataflowVal::Top; k], func.blocks.len());

        let compute_in = |bb: RBlockId,
                          out_state: &IndexVec<RBlockId, Vec<CellDataflowVal>>,
                          state: &mut Vec<CellDataflowVal>| {
            if bb == FuncBuilder::ENTRY {
                state.fill(CellDataflowVal::Bot);
                return;
            }
            state.fill(CellDataflowVal::Top);
            let mut any_pred = false;
            for pred in cfg.reachable_preds(bb) {
                any_pred = true;
                let pred_out = &out_state[pred];
                for (slot, &pv) in state.iter_mut().zip(pred_out.iter()) {
                    *slot = slot.meet(pv);
                }
            }
            if !any_pred {
                state.fill(CellDataflowVal::Bot);
            }
        };

        let mut state = vec![CellDataflowVal::Top; k];
        loop {
            let mut changed = false;
            for &bb in &cfg.doms.rpo {
                compute_in(bb, &out_state, &mut state);
                for op in &func.blocks[bb].plain_ops {
                    match op.kind {
                        OpKind::CellAlloc(cell) => {
                            if let Some(ord) = cell_ord[cell] {
                                state[ord] = CellDataflowVal::Bot;
                            }
                        }
                        OpKind::CellStore { cell, v } => {
                            if let Some(ord) = cell_ord[cell] {
                                let v_ok = func.values.get(v).is_some_and(|d| {
                                    d.carrier == Carrier::Baseline
                                        && d.ty == func.cells[cell].ty
                                        && !moved.contains(v)
                                });
                                state[ord] = if v_ok {
                                    CellDataflowVal::Val(v)
                                } else {
                                    CellDataflowVal::Bot
                                };
                            }
                        }
                        _ => {}
                    }
                }
                if state != out_state[bb] {
                    out_state[bb].clone_from(&state);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        for &bb in &cfg.doms.rpo {
            compute_in(bb, &out_state, &mut state);
            for (oi, op) in func.blocks[bb].plain_ops.iter().enumerate() {
                match op.kind {
                    OpKind::CellAlloc(cell) => {
                        if let Some(ord) = cell_ord[cell] {
                            state[ord] = CellDataflowVal::Bot;
                        }
                    }
                    OpKind::CellStore { cell, v } => {
                        if let Some(ord) = cell_ord[cell] {
                            let v_ok = func.values.get(v).is_some_and(|d| {
                                d.carrier == Carrier::Baseline
                                    && d.ty == func.cells[cell].ty
                                    && !moved.contains(v)
                            });
                            state[ord] = if v_ok {
                                CellDataflowVal::Val(v)
                            } else {
                                CellDataflowVal::Bot
                            };
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        let Some(res) = op.result else {
                            continue;
                        };
                        let Some(ord) = cell_ord[cell] else {
                            continue;
                        };
                        let CellDataflowVal::Val(val) = state[ord] else {
                            continue;
                        };
                        let res_def = func.values[res];
                        let val_def = func.values[val];
                        if res_def.carrier != Carrier::Baseline
                            || val_def.carrier != Carrier::Baseline
                            || res_def.ty != val_def.ty
                            || res == val
                        {
                            continue;
                        }
                        let Some((def_bb, def_pos)) = def_loc[val] else {
                            continue;
                        };
                        let dominates = if def_bb == bb {
                            def_pos < oi + 1
                        } else {
                            cfg.doms.dominates(def_bb, bb)
                        };
                        if dominates {
                            replacements.push((res, val));
                            remove_loads.entry(bb).or_default().push((oi, val));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    apply_unboxed_cell_forwarding(
        func,
        &replacements,
        remove_loads,
        dead_only_cells,
        &eligible_cells,
    )
}

fn apply_unboxed_cell_forwarding(
    func: &mut FuncMut<'_>,
    replacements: &[(ValueId, ValueId)],
    remove_loads: BTreeMap<RBlockId, Vec<(usize, ValueId)>>,
    dead_only_cells: BitSet<CellId>,
    eligible_cells: &[CellId],
) -> bool {
    let n_cells = func.cells.len();
    let mut changed = false;
    if !replacements.is_empty() {
        let raw = func.raw_mut();
        // Rewrite each forwarded `CellLoad` to a dead `Copy(val)` in place (keeping its `ValueId`
        // defined so `Func::verify` stays valid until `dce` compacts dead values) and substitute
        // all downstream uses with `val`.
        for (bb, ops) in remove_loads {
            for (idx, val) in ops {
                raw.blocks[bb].plain_ops[idx].kind = OpKind::Copy(val);
            }
        }
        substitute_dense(raw, replacements);
        changed = true;
    }

    // Re-scan remaining `CellLoad`s across ALL blocks (including unreachable ones) and delete
    // `CellStore`/`CellAlloc`/no-op `Drop` ops for eligible unborrowed cells with zero loads left.
    let mut still_loaded: BitSet<CellId> = BitSet::with_capacity(n_cells);
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::CellLoad(c) = op.kind {
                if func.cells.get(c).is_some() {
                    still_loaded.insert(c);
                }
            }
        }
    }
    let mut dead_cells = dead_only_cells;
    for &c in eligible_cells {
        if !still_loaded.contains(c) {
            dead_cells.insert(c);
        }
    }
    if !dead_cells.is_empty() {
        let raw = func.raw_mut();
        for block in &mut raw.blocks {
            let before = block.plain_ops.len();
            block.plain_ops.retain(|op| {
                !matches!(
                    op.kind,
                    OpKind::CellAlloc(c)
                        | OpKind::CellStore { cell: c, .. }
                        | OpKind::Drop {
                            root: Root::Cell(c),
                            glue: DropGlue::None,
                            ..
                        } if dead_cells.contains(c)
                )
            });
            if block.plain_ops.len() != before {
                changed = true;
            }
        }
    }

    changed
}

/// Computes the set of strictly acyclic diverging cold blocks (panic/throw/unreachable regions):
/// every path starting at a marked block terminates in finitely many steps at `RTerm::Unreachable`
/// or `RTerm::Throw(_)` without ever reaching `RTerm::Return(_)` or any loop cycle.
fn cold_diverging_blocks(func: &Func) -> BitSet<RBlockId> {
    let n = func.blocks.len();
    if n <= 1
        || !func.blocks.iter_enumerated().any(|(id, block)| {
            id != FuncBuilder::ENTRY && matches!(block.term, RTerm::Unreachable | RTerm::Throw(_))
        })
    {
        return BitSet::new();
    }
    let mut cold: BitSet<RBlockId> = BitSet::with_capacity(n);
    for (id, block) in func.blocks.iter_enumerated() {
        if id != FuncBuilder::ENTRY && matches!(block.term, RTerm::Unreachable | RTerm::Throw(_)) {
            cold.insert(id);
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (id, block) in func.blocks.iter_enumerated() {
            if id == FuncBuilder::ENTRY || cold.contains(id) {
                continue;
            }
            let mut has_succ = false;
            let mut all_cold = true;
            block.term.for_each_succ(|succ| {
                has_succ = true;
                if !cold.contains(succ) {
                    all_cold = false;
                }
            });
            if has_succ && all_cold {
                cold.insert(id);
                changed = true;
            }
        }
    }
    cold
}

/// Returns true if any block in `targets` can reach another distinct block in `targets`.
fn targets_can_reach_each_other(func: &Func, targets: &BTreeMap<RBlockId, usize>) -> bool {
    if targets.len() <= 1 {
        return false;
    }
    let mut visited: BitSet<RBlockId> = BitSet::with_capacity(func.blocks.len());
    let mut stack = Vec::new();
    for &start in targets.keys() {
        visited.clear();
        stack.clear();
        func.blocks[start].term.for_each_succ(|succ| {
            if visited.insert(succ) {
                stack.push(succ);
            }
        });
        while let Some(bb) = stack.pop() {
            if targets.contains_key(&bb) {
                return true;
            }
            func.blocks[bb].term.for_each_succ(|succ| {
                if visited.insert(succ) {
                    stack.push(succ);
                }
            });
        }
    }
    false
}

/// Splits boxed cells that are accessed on hot paths but ONLY immutably borrowed inside acyclic
/// cold diverging (panic/throw/unreachable) blocks.
///
/// For each cold borrow block, materializes a fresh boxed snapshot cell (`cold_cell`) right before
/// the first borrow of the hot cell and rewrites all `BorrowView`/`RawView` roots in that cold
/// block to `cold_cell`. The hot cell then has zero `Root::Cell` borrows left and is immediately
/// unboxed by [`unbox_cells`], while the cold snapshot box is sunk into the cold panic block.
fn sink_cold_cell_borrows(func: &mut FuncMut<'_>, table: &TypeTable) -> bool {
    let cold = cold_diverging_blocks(func);
    if cold.is_empty() {
        return false;
    }

    let num_cells = func.cells.len();
    let mut has_hot_access: BitSet<CellId> = BitSet::with_capacity(num_cells);
    let mut disqualified: BitSet<CellId> = BitSet::with_capacity(num_cells);
    let mut cold_borrows: IndexVec<CellId, BTreeMap<RBlockId, usize>> =
        IndexVec::from_elem(BTreeMap::new(), num_cells);

    for (id, cell) in func.cells.iter_enumerated() {
        if !cell.boxed || table.is_indirect(cell.ty) || table.needs_clone(cell.ty) {
            disqualified.insert(id);
        }
    }

    for (bb_id, block) in func.blocks.iter_enumerated() {
        let is_cold = cold.contains(bb_id);
        let plain_len = block.plain_ops.len();
        for (op_idx, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::CellLoad(cell) => {
                    if !is_cold {
                        has_hot_access.insert(*cell);
                    }
                }
                OpKind::CellStore { cell, .. } => {
                    if is_cold {
                        disqualified.insert(*cell);
                    } else {
                        has_hot_access.insert(*cell);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    mutable,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    mutable,
                    ..
                } => {
                    if !is_cold || *mutable || op_idx >= plain_len {
                        disqualified.insert(*cell);
                    } else {
                        cold_borrows[*cell].entry(bb_id).or_insert(op_idx);
                    }
                }
                OpKind::Drop {
                    root: Root::Cell(cell),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    disqualified.insert(*cell);
                }
                _ => {}
            }
        }
    }

    struct ColdCellSplit {
        hot_cell: CellId,
        cell_def: crate::jir::repr::CellDef,
        entries: Vec<(RBlockId, usize)>,
    }
    let mut planned_cells: Vec<ColdCellSplit> = Vec::new();
    for hot_cell in func.cells.indices() {
        if disqualified.contains(hot_cell)
            || !has_hot_access.contains(hot_cell)
            || cold_borrows[hot_cell].is_empty()
        {
            continue;
        }
        if targets_can_reach_each_other(func, &cold_borrows[hot_cell]) {
            continue;
        }
        let cell_def = func.cells[hot_cell];
        let entries: Vec<(RBlockId, usize)> = cold_borrows[hot_cell]
            .iter()
            .map(|(&bb_id, &first_idx)| (bb_id, first_idx))
            .collect();
        planned_cells.push(ColdCellSplit {
            hot_cell,
            cell_def,
            entries,
        });
    }

    if planned_cells.is_empty() {
        return false;
    }

    // Group eligible `(first_borrow_idx, hot_cell, cold_cell)` splices per cold block.
    let func = func.raw_mut();
    let mut per_block_remap: BTreeMap<RBlockId, BTreeMap<CellId, CellId>> = BTreeMap::new();
    let mut per_block_splices: BTreeMap<RBlockId, Vec<(usize, CellId, CellId)>> = BTreeMap::new();
    for ColdCellSplit {
        hot_cell,
        cell_def,
        entries,
    } in planned_cells
    {
        for (bb_id, first_idx) in entries {
            let cold_cell = func.cells.push(crate::jir::repr::CellDef {
                ty: cell_def.ty,
                boxed: true,
                preserve_identity: false,
                origin: cell_def.origin,
            });
            per_block_remap
                .entry(bb_id)
                .or_default()
                .insert(hot_cell, cold_cell);
            per_block_splices
                .entry(bb_id)
                .or_default()
                .push((first_idx, hot_cell, cold_cell));
        }
    }

    for (bb_id, remap) in per_block_remap {
        for op in &mut func.blocks[bb_id].plain_ops {
            match &mut op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    if let Some(&cold_cell) = remap.get(cell) {
                        *cell = cold_cell;
                    }
                }
                _ => {}
            }
        }
        if let Some(mut splices) = per_block_splices.remove(&bb_id) {
            // Splice back-to-front so earlier `first_idx` offsets stay exact.
            splices.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            for (first_idx, hot_cell, cold_cell) in splices {
                let origin = func.blocks[bb_id].plain_ops[first_idx].origin;
                let ty = func.cells[hot_cell].ty;
                let loaded = func.push_value(ty, Carrier::Baseline, origin);
                func.blocks[bb_id].plain_ops.splice(
                    first_idx..first_idx,
                    [
                        Op {
                            result: Some(loaded),
                            origin,
                            kind: OpKind::CellLoad(hot_cell),
                        },
                        Op {
                            result: None,
                            origin,
                            kind: OpKind::CellAlloc(cold_cell),
                        },
                        Op {
                            result: None,
                            origin,
                            kind: OpKind::CellStore {
                                cell: cold_cell,
                                v: loaded,
                            },
                        },
                    ],
                );
            }
        }
    }

    true
}

/// Demotes `CellDef { boxed: true }` to `boxed: false` when zero ops in `func` mention
/// `Root::Cell(c)` (no `BorrowView`, `RawView`, or `Drop` references the cell), first splitting
/// any cells that are only immutably borrowed inside acyclic cold diverging (panic) blocks.
pub(crate) fn unbox_cells(func: &mut Func, table: &TypeTable) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| unbox_cells_tracked(fm, table));
    changed
}

/// Whether a boxed cell with ZERO `Root::Cell` views/drops may be safely unboxed even when its
/// type is indirect or cloning (e.g., an enum `Result` cell only read via `CellLoad` + `Field` /
/// `Discriminant`).
///
/// Rejects transparent cloning wrappers (such as `MaybeUninit<Pair>`) and types crossing a
/// transparent union so their union/uninit lowering stays invariant.
#[inline]
fn is_unborrowed_unboxable_cell_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return true;
    };
    if desc.js.crosses_transparent_union {
        return false;
    }
    !(desc.js.transparent.is_some() && desc.js.needs_clone)
}

/// Dirty-tracking [`FuncMut`] entry point for cell unboxing.
pub(crate) fn unbox_cells_tracked(func: &mut FuncMut<'_>, table: &TypeTable) -> bool {
    let mut direct_eligible: BitSet<CellId> = BitSet::with_capacity(func.cells.len());
    let mut extra_eligible: BitSet<CellId> = BitSet::with_capacity(func.cells.len());
    for (ci, c) in func.cells.iter_enumerated() {
        if !c.boxed {
            continue;
        }
        if is_direct_non_cloning_cell(table, c.ty) {
            direct_eligible.insert(ci);
        } else if is_unborrowed_unboxable_cell_ty(table, c.ty) {
            extra_eligible.insert(ci);
        }
    }
    if direct_eligible.is_empty() && extra_eligible.is_empty() {
        return false;
    }
    let has_eligible_immut_view = !direct_eligible.is_empty()
        && func.blocks.len() > 1
        && func.blocks.iter().any(|block| {
            block.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        mutable: false,
                        ..
                    } | OpKind::RawView {
                        root: Root::Cell(cell),
                        mutable: false,
                        ..
                    } if direct_eligible.contains(cell)
                )
            })
        });
    let sunk = has_eligible_immut_view && sink_cold_cell_borrows(func, table);

    let has_extra = !extra_eligible.is_empty();
    let mut cell_rooted: BitSet<CellId> = BitSet::with_capacity(func.cells.len());
    let mut extra_store_counts: IndexVec<CellId, usize> = if has_extra {
        IndexVec::from_elem(0, func.cells.len())
    } else {
        IndexVec::new()
    };
    let mut load_of_extra: IndexVec<ValueId, Option<CellId>> = if has_extra {
        IndexVec::from_elem(None, func.values.len())
    } else {
        IndexVec::new()
    };
    let mut mutated_extra_load: BitSet<CellId> =
        BitSet::with_capacity(if has_extra { func.cells.len() } else { 0 });
    let mut set_bases: Vec<ValueId> = Vec::new();

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    if func.cells.get(*cell).is_some() {
                        cell_rooted.insert(*cell);
                    }
                }
                OpKind::Drop {
                    root: Root::Cell(cell),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) && func.cells.get(*cell).is_some() => {
                    cell_rooted.insert(*cell);
                }
                OpKind::CellStore { cell, .. } if has_extra && extra_eligible.contains(*cell) => {
                    extra_store_counts[*cell] += 1;
                }
                OpKind::CellLoad(cell) if has_extra && extra_eligible.contains(*cell) => {
                    if let Some(res) = op.result {
                        if let Some(slot) = load_of_extra.get_mut(res) {
                            *slot = Some(*cell);
                        }
                    }
                }
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. }
                    if has_extra =>
                {
                    set_bases.push(*base);
                }
                _ => {}
            }
        }
    }

    // Refuse unboxing indirect/cloning cells whose loaded value is mutated in place via
    // `SetField`/`SetDiscriminant` (so `lower/fuse.rs::fresh_cell_allocs` never fires on them).
    for base in set_bases {
        if let Some(Some(cell)) = load_of_extra.get(base).copied() {
            mutated_extra_load.insert(cell);
        }
    }

    // Refuse unboxing a multi-store `needs_clone` entry-param cell when `guard_mutated_param_cells`
    // cannot guard its formal parameter with `Move(param)` (i.e. `param` has more than one use).
    let mut unguardable_param_cell: BitSet<CellId> =
        BitSet::with_capacity(if has_extra { func.cells.len() } else { 0 });
    if has_extra && !func.blocks.is_empty() {
        let mut touched: BitSet<CellId> = BitSet::with_capacity(func.cells.len());
        for op in func.blocks[FuncBuilder::ENTRY].all_ops() {
            match &op.kind {
                OpKind::CellAlloc(_) => {}
                OpKind::CellStore { cell, v } if touched.insert(*cell) => {
                    if extra_eligible.contains(*cell)
                        && !cell_rooted.contains(*cell)
                        && extra_store_counts[*cell] > 1
                        && table.needs_clone(func.cells[*cell].ty)
                        && func.params().contains(v)
                        && count_value_uses(func, *v) != 1
                    {
                        unguardable_param_cell.insert(*cell);
                    }
                }
                OpKind::CellLoad(cell)
                | OpKind::CellStore { cell, .. }
                | OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::Drop {
                    root: Root::Cell(cell),
                    ..
                } => {
                    touched.insert(*cell);
                }
                _ => {}
            }
        }
    }

    let to_unbox: Vec<CellId> = func
        .cells
        .iter_enumerated()
        .filter_map(|(id, cell)| {
            if !cell.boxed || cell_rooted.contains(id) {
                return None;
            }
            if direct_eligible.contains(id) {
                return Some(id);
            }
            if extra_eligible.contains(id)
                && !mutated_extra_load.contains(id)
                && !unguardable_param_cell.contains(id)
            {
                return Some(id);
            }
            None
        })
        .collect();
    let changed = !to_unbox.is_empty();
    if changed {
        for id in to_unbox {
            func.cell_mut(id).boxed = false;
        }
        guard_mutated_param_cells(func.raw_mut(), table);
    }
    sunk || changed
}

fn count_value_uses(func: &Func, target: ValueId) -> usize {
    let mut count = 0usize;
    for block in &func.blocks {
        block.for_each_use(|v| {
            if v == target {
                count += 1;
            }
        });
    }
    count
}

/// Prevents `fuse.rs` / `emit.rs` from treating a mutated cell as a read-only `param_cells`
/// alias, because `emit.rs` drops `CellStore` writes on unboxed `param_cells`.
fn guard_mutated_param_cells(func: &mut Func, table: &TypeTable) {
    if func.blocks.is_empty() {
        return;
    }
    let mut store_counts: IndexVec<CellId, usize> = IndexVec::from_elem(0, func.cells.len());
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::CellStore { cell, .. } = op.kind {
                if let Some(slot) = store_counts.get_mut(cell) {
                    *slot += 1;
                }
            }
        }
    }

    let mut insertions: Vec<(usize, CellId, ValueId, bool)> = Vec::new();
    let mut touched = BTreeSet::new();
    for (op_idx, op) in func.blocks[FuncBuilder::ENTRY].all_ops().enumerate() {
        match &op.kind {
            OpKind::CellAlloc(_) => {}
            OpKind::CellStore { cell, v } if touched.insert(*cell) => {
                let count = store_counts.get(*cell).copied().unwrap_or(0);
                let cell_ty = func.cells[*cell].ty;
                if count > 1 && func.params().contains(v) {
                    if !table.needs_clone(cell_ty) {
                        insertions.push((op_idx, *cell, *v, false));
                    } else if !func.cells[*cell].boxed && count_value_uses(func, *v) == 1 {
                        insertions.push((op_idx, *cell, *v, true));
                    }
                }
            }
            other => match other {
                OpKind::CellLoad(cell) | OpKind::CellStore { cell, .. } => {
                    touched.insert(*cell);
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::Drop {
                    root: Root::Cell(cell),
                    ..
                } => {
                    touched.insert(*cell);
                }
                _ => {}
            },
        }
    }

    // Apply back-to-front so earlier indices stay valid.
    for (op_idx, _cell, param, needs_move) in insertions.into_iter().rev() {
        let param_def = func.values[param];
        let copy_id = func.push_value(param_def.ty, param_def.carrier, param_def.origin);
        let origin = func.blocks[FuncBuilder::ENTRY].plain_ops[op_idx].origin;
        if let OpKind::CellStore { v, .. } =
            &mut func.blocks[FuncBuilder::ENTRY].plain_ops[op_idx].kind
        {
            *v = copy_id;
        }
        let kind = if needs_move {
            OpKind::Move(param)
        } else {
            OpKind::Copy(param)
        };
        func.blocks[FuncBuilder::ENTRY].plain_ops.insert(
            op_idx,
            Op {
                result: Some(copy_id),
                origin,
                kind,
            },
        );
    }
}

/// A node index into `Analysis::nodes`.
type NodeId = usize;

/// What a tracked view names: either a whole node or one field/slot of it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ViewTarget {
    Whole(NodeId),
    Field { node: NodeId, field: u32 },
}

impl ViewTarget {
    const fn node(self) -> NodeId {
        match self {
            Self::Whole(node) | Self::Field { node, .. } => node,
        }
    }
}

/// The semantic type and physical carrier required by a value or virtual field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Shape {
    ty: TypeId,
    carrier: Carrier,
}

impl Shape {
    fn baseline(ty: TypeId) -> Self {
        Self {
            ty,
            carrier: Carrier::Baseline,
        }
    }

    fn of(func: &Func, value: ValueId) -> Self {
        let def = func.values[value];
        Self {
            ty: def.ty,
            carrier: def.carrier,
        }
    }
}

/// One variant's virtual slot layout within a scalarized multi-variant enum node.
#[derive(Clone, Debug, Eq, PartialEq)]
struct EnumVariantSlots {
    logical_discr: i128,
    slot_offset: usize,
    fields: Vec<TypeId>,
}

/// Slot layout for a multi-variant scalarized enum node (`Tag`, `IntTag`, `NullNiche`,
/// `SentinelNiche`, `ZeroNicheU32`, or `ErrBox`): slot `0` holds the virtual `tag` (`discr_ty`),
/// followed by each variant's payload slots.
#[derive(Clone, Debug, Eq, PartialEq)]
struct EnumInfo {
    discr_ty: TypeId,
    discr_bytes: u8,
    variants: Vec<EnumVariantSlots>,
    slots: Vec<Shape>,
    /// Whether every field of variant `i` has a synthesizable default `ConstTree`.
    variant_has_default: Vec<bool>,
    /// Whether every variant has synthesizable default `ConstTree`s (required for `BlockParam`s).
    all_fields_have_default: bool,
}

impl EnumInfo {
    /// Whether constructing `variant` can fill all inactive sibling variants' slots with defaults.
    #[inline]
    fn can_construct_variant(&self, variant: u32) -> bool {
        self.variant_has_default
            .iter()
            .enumerate()
            .all(|(idx, &ok)| idx == variant as usize || ok)
    }
}

/// Virtual slot layout of a tracked object node.
#[derive(Clone, Debug, Eq, PartialEq)]
enum NodeLayout {
    Single { variant: u32, fields: Vec<Shape> },
    MultiEnum(EnumInfo),
}

/// Provenance of a tracked object node (mutually exclusive: direct aggregate/param, copy of a
/// value, snapshot deref of a whole-object view, or synthetic default child attached to an
/// initially inactive `Const(Variant)` multi-enum slot).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NodeOrigin {
    Direct,
    CopyOf(ValueId),
    DerefEnum(NodeId),
    SyntheticDefault,
}

/// One object node: the shape it would have if it never escaped.
#[derive(Clone, Debug)]
struct Node {
    shape: Shape,
    layout: NodeLayout,
    /// The value the node came into existence as.
    def: ValueId,
    /// The block that value is defined in.
    block: RBlockId,
    /// How this node was constructed relative to another value or node.
    origin: NodeOrigin,
}

impl Node {
    fn slots(&self) -> &[Shape] {
        match &self.layout {
            NodeLayout::Single { fields, .. } => fields,
            NodeLayout::MultiEnum(info) => &info.slots,
        }
    }

    fn enum_info(&self) -> Option<&EnumInfo> {
        match &self.layout {
            NodeLayout::Single { .. } => None,
            NodeLayout::MultiEnum(info) => Some(info),
        }
    }

    fn single_variant(&self) -> Option<u32> {
        match &self.layout {
            NodeLayout::Single { variant, .. } => Some(*variant),
            NodeLayout::MultiEnum(_) => None,
        }
    }

    /// The `variant` a `Field`/`SetField` on a single-variant node has to name, as an op spells it.
    fn downcast(&self) -> Option<u32> {
        self.single_variant().filter(|&v| v != 0)
    }

    fn slot_of(&self, variant: Option<u32>, field: u32) -> Option<usize> {
        match &self.layout {
            NodeLayout::MultiEnum(info) => {
                let v = variant.unwrap_or(0) as usize;
                let vinfo = info.variants.get(v)?;
                (field as usize)
                    .checked_add(vinfo.slot_offset)
                    .filter(|_| (field as usize) < vinfo.fields.len())
            }
            NodeLayout::Single {
                variant: own,
                fields,
            } => (variant.unwrap_or(*own) == *own && (field as usize) < fields.len())
                .then_some(field as usize),
        }
    }

    fn variant_arity(&self, variant: Option<u32>) -> usize {
        match &self.layout {
            NodeLayout::MultiEnum(info) => info
                .variants
                .get(variant.unwrap_or(0) as usize)
                .map_or(0, |v| v.fields.len()),
            NodeLayout::Single { fields, .. } => fields.len(),
        }
    }
}

fn fits_int(value: i128, signed: bool, bits: u32) -> bool {
    if bits == 0 {
        return false;
    }
    if signed {
        bits >= 128 || {
            let bound = 1i128 << (bits - 1);
            value >= -bound && value < bound
        }
    } else {
        value >= 0 && (bits >= 128 || (value as u128) < (1u128 << bits))
    }
}

fn default_const_tree(table: &TypeTable, ty: TypeId) -> Option<ConstTree> {
    default_const_tree_at(table, ty, 0)
}

fn default_const_tree_at(table: &TypeTable, ty: TypeId, depth: u8) -> Option<ConstTree> {
    if depth >= 8 {
        return None;
    }
    let descriptor = table.get(ty)?;
    if descriptor.layout.is_zst() {
        return candidates::is_inhabited_zst(table, ty).then_some(ConstTree::Unit);
    }
    if let Some(inner) = descriptor.js.transparent {
        return default_const_tree_at(table, inner.ty, depth + 1);
    }
    match &descriptor.kind {
        TypeKind::Pattern(base) => default_const_tree_at(table, *base, depth + 1),
        TypeKind::Bool => Some(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W8,
        }),
        TypeKind::Char => Some(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        TypeKind::Integer { width, .. } => Some(ConstTree::Scalar {
            bits: 0,
            width: *width,
        }),
        TypeKind::Float(width) => Some(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::from_bytes(width.bytes())?,
        }),
        // Inactive enum payload slots holding references (e.g. `Option<&T>`, `Option<ContentMatch>`,
        // `Option<slice::Iter>`) are never dereferenced on the `None` path; `ConstTree::Unit`
        // lowers to `undefined` (`void 0`) in both baseline JS and `fast_dev` with zero allocation.
        // Downstream speculative-deref passes (`licm`, `slice_sink::promote_deref_only_ptr_block_params`)
        // and physical-lane lowerings (`assign_physical_slot`/`assign_physical_slice`) fail closed
        // on `OpKind::Const(_)` / `Expr::Undefined` so an inactive slot is never dereferenced.
        TypeKind::Reference { .. } => Some(ConstTree::Unit),
        TypeKind::FnPtr { .. } => Some(ConstTree::Address(0)),
        TypeKind::RawPointer { pointee, .. } => {
            if table.get(*pointee).is_some_and(|d| d.layout.is_sized()) {
                Some(ConstTree::Address(0))
            } else {
                Some(ConstTree::Unit)
            }
        }
        TypeKind::Tuple(elems) => elems
            .iter()
            .map(|elem| default_const_tree_at(table, *elem, depth + 1))
            .collect::<Option<Vec<_>>>()
            .map(ConstTree::Aggregate),
        TypeKind::Closure { upvars, .. } if upvars.len() <= MAX_PEA_FIELDS => upvars
            .iter()
            .map(|upvar| default_const_tree_at(table, *upvar, depth + 1))
            .collect::<Option<Vec<_>>>()
            .map(ConstTree::Aggregate),
        TypeKind::Array { element, length } if *length <= 16 => {
            let elem = default_const_tree_at(table, *element, depth + 1)?;
            Some(ConstTree::Aggregate(vec![elem; *length as usize]))
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields
            .iter()
            .map(|field| default_const_tree_at(table, field.ty, depth + 1))
            .collect::<Option<Vec<_>>>()
            .map(ConstTree::Aggregate),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if matches!(
            table.enum_repr(ty),
            Some(
                EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true })
                    | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true })
            )
        ) && !variants.is_empty() =>
        {
            for (idx, variant) in variants.iter_enumerated() {
                if let Some(fields) = variant
                    .fields
                    .iter()
                    .map(|field| default_const_tree_at(table, field.ty, depth + 1))
                    .collect::<Option<Vec<_>>>()
                {
                    return Some(ConstTree::Variant {
                        variant: idx,
                        fields,
                    });
                }
            }
            None
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if matches!(
            table.enum_repr(ty),
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::NullNiche { .. }
                    | SpecializedEnumRepr::SentinelNiche { .. }
                    | SpecializedEnumRepr::ZeroNicheU32 { .. }
            ))
        ) =>
        {
            let Some(EnumRepr::Specialized(
                SpecializedEnumRepr::NullNiche { none_variant, .. }
                | SpecializedEnumRepr::SentinelNiche { none_variant, .. }
                | SpecializedEnumRepr::ZeroNicheU32 { none_variant, .. },
            )) = table.enum_repr(ty)
            else {
                unreachable!()
            };
            let fields = variants
                .get(none_variant)?
                .fields
                .iter()
                .map(|field| default_const_tree_at(table, field.ty, depth + 1))
                .collect::<Option<Vec<_>>>()?;
            Some(ConstTree::Variant {
                variant: none_variant,
                fields,
            })
        }
        _ => None,
    }
}

/// Cached integer descriptors from `TypeTable::descriptors()`, built at most once per
/// [`Analysis`] to avoid repeated `O(|TypeTable|)` scans in [`DiscoverCx::enum_discr_type`].
struct IntTypeTableCache {
    /// First `TypeKind::Integer { signed: true, width: IntWidth::W32 }` with valid `int_info`.
    first_i32: Option<(TypeId, bool, u32, u8)>,
    /// First descriptor for each distinct `(signed, IntWidth)` pair in exact `descriptors()` order.
    first_by_int_kind: Vec<(TypeId, bool, u32, u8)>,
}

impl IntTypeTableCache {
    fn build(table: &TypeTable) -> Self {
        let mut first_i32 = None;
        let mut seen = [[false; 5]; 2];
        let mut seen_count = 0u8;
        let mut first_by_int_kind = Vec::with_capacity(10);
        for d in table.iter() {
            let Some(int) = d.js.int() else {
                continue;
            };
            let signed = int.signed;
            let bits = int.bits();
            let bytes = int.width.bytes();
            if first_i32.is_none()
                && matches!(
                    d.kind,
                    TypeKind::Integer {
                        signed: true,
                        width: IntWidth::W32,
                    }
                )
            {
                first_i32 = Some((d.id, signed, bits, bytes));
            }
            let width_idx = match int.width {
                IntWidth::W8 => 0,
                IntWidth::W16 => 1,
                IntWidth::W32 => 2,
                IntWidth::W64 => 3,
                IntWidth::W128 => 4,
            };
            let sign_idx = usize::from(signed);
            if !seen[sign_idx][width_idx] {
                seen[sign_idx][width_idx] = true;
                seen_count += 1;
                first_by_int_kind.push((d.id, signed, bits, bytes));
            }
            if seen_count == 10 && first_i32.is_some() {
                break;
            }
        }
        Self {
            first_i32,
            first_by_int_kind,
        }
    }
}

/// Precomputed single-pass function indices and caches used during [`Analysis::discover`].
struct DiscoverCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    built_variant: IndexVec<ValueId, Option<u32>>,
    /// Baseline values that originate from a real (non-node) producer (`Call`, `Field`, `Deref`,
    /// `CellLoad`, entry parameter, or `Move` chains thereof) whose local `OpKind::Copy` may be
    /// unpacked into virtual field copies when a field is accessed.
    is_copy_unpackable_src: IndexVec<ValueId, bool>,
    store_through_tys: LookupSet<TypeId>,
    /// Values placed into a struct/enum `Aggregate` or directly borrowed by a `BorrowView`
    /// (including through `Move` chains), used to restrict synthetic nested child attachment on
    /// `Const(Variant)` multi-enums to values that actually live in a container or view.
    synth_nested_candidates: BitSet<ValueId>,
    has_downcast_view: bool,
    discriminant_tys: LookupMap<TypeId, Vec<TypeId>>,
    const_uints: LookupMap<ValueId, u64>,
    fieldless_variant: LookupMap<ValueId, u32>,
    int_types: Option<IntTypeTableCache>,
    enum_info_cache: LookupMap<TypeId, Option<EnumInfo>>,
    agg_nodes: Vec<(NodeId, RBlockId, usize)>,
    phase1_ops: Vec<(RBlockId, usize)>,
    phase2_ops: Vec<(RBlockId, usize)>,
    post_scan: PeaPresence,
}

fn propagate_discover_move_pairs(
    func: &Func,
    move_pairs: &[(ValueId, ValueId)],
    is_copy_unpackable_src: &mut IndexVec<ValueId, bool>,
    synth_nested_candidates: &mut BitSet<ValueId>,
    fieldless_variant: &mut LookupMap<ValueId, u32>,
    mutated_fieldless_cand: &BitSet<ValueId>,
) {
    if !move_pairs.is_empty() {
        for _ in 0..4 {
            let mut grew = false;
            for &(res, src) in move_pairs {
                if !is_copy_unpackable_src[res]
                    && is_copy_unpackable_src[src]
                    && Shape::of(func, res) == Shape::of(func, src)
                {
                    is_copy_unpackable_src[res] = true;
                    grew = true;
                }
                if synth_nested_candidates.contains(res) && synth_nested_candidates.insert(src) {
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
    }
    if !fieldless_variant.is_empty() {
        fieldless_variant.retain(|v, _| !mutated_fieldless_cand.contains(*v));
        for _ in 0..4 {
            let mut moved_any = false;
            for &(res, src) in move_pairs {
                if fieldless_variant.contains_key(&res)
                    || mutated_fieldless_cand.contains(res)
                    || Shape::of(func, res) != Shape::of(func, src)
                {
                    continue;
                }
                if let Some(&fv) = fieldless_variant.get(&src) {
                    fieldless_variant.insert(res, fv);
                    moved_any = true;
                }
            }
            if !moved_any {
                break;
            }
        }
    }
}

impl<'a> DiscoverCx<'a> {
    fn new(func: &'a Func, table: &'a TypeTable) -> Self {
        let n_values = func.values.len();
        let mut built_variant: IndexVec<ValueId, Option<u32>> = IndexVec::from_elem(None, n_values);
        let mut is_copy_unpackable_src: IndexVec<ValueId, bool> =
            IndexVec::from_elem(false, n_values);
        for &param in &func.blocks[FuncBuilder::ENTRY].params {
            is_copy_unpackable_src[param] = true;
        }
        let mut store_through_tys: LookupSet<TypeId> = LookupSet::new();
        let mut synth_nested_candidates: BitSet<ValueId> = BitSet::with_capacity(n_values);
        let mut has_downcast_view = false;
        let mut discriminant_tys: LookupMap<TypeId, Vec<TypeId>> = LookupMap::new();
        let mut const_uints: LookupMap<ValueId, u64> = LookupMap::new();
        let mut fieldless_variant: LookupMap<ValueId, u32> = LookupMap::new();
        let mut mutated_fieldless_cand: BitSet<ValueId> = BitSet::with_capacity(n_values);
        let mut move_pairs: Vec<(ValueId, ValueId)> = Vec::new();
        let mut phase1_ops: Vec<(RBlockId, usize)> = Vec::new();
        let mut phase2_ops: Vec<(RBlockId, usize)> = Vec::new();
        let mut post_scan = PeaPresence::default();

        for (block_id, block) in func.blocks.iter_enumerated() {
            for (op_idx, op) in block.plain_ops.iter().enumerate() {
                match &op.kind {
                    OpKind::SetField { base, v, .. } => {
                        mutated_fieldless_cand.insert(*base);
                        store_through_tys.insert(func.values[*v].ty);
                        continue;
                    }
                    OpKind::SetDiscriminant { base, .. } => {
                        mutated_fieldless_cand.insert(*base);
                        continue;
                    }
                    OpKind::RawView {
                        root: Root::Value(v),
                        ..
                    } => {
                        mutated_fieldless_cand.insert(*v);
                        continue;
                    }
                    OpKind::StoreThrough { v, .. } => {
                        store_through_tys.insert(func.values[*v].ty);
                        continue;
                    }
                    OpKind::Copy(_) => {
                        if let Some(result) = op.result {
                            let def = func.values[result];
                            if def.carrier == Carrier::Baseline {
                                if !post_scan.has(PeaPresence::CLONE_COPY)
                                    && table.needs_clone(def.ty)
                                {
                                    post_scan.set(PeaPresence::CLONE_COPY);
                                }
                                phase1_ops.push((block_id, op_idx));
                            }
                        }
                        continue;
                    }
                    OpKind::Field { .. } => {
                        post_scan.set(PeaPresence::FIELD);
                        if let Some(r) = op.result {
                            is_copy_unpackable_src[r] = true;
                            if func.values[r].carrier == Carrier::Baseline {
                                phase1_ops.push((block_id, op_idx));
                            }
                        }
                        continue;
                    }
                    OpKind::CellLoad(_) => {
                        if let Some(r) = op.result {
                            is_copy_unpackable_src[r] = true;
                        }
                        continue;
                    }
                    OpKind::Aggregate {
                        variant,
                        active_field,
                        fields,
                        ..
                    } => {
                        post_scan.set(PeaPresence::AGGREGATE);
                        for &f in fields {
                            synth_nested_candidates.insert(f);
                        }
                        if active_field.is_none() {
                            if let Some(result) = op.result {
                                built_variant[result] = Some(*variant);
                                if func.values[result].carrier == Carrier::Baseline {
                                    if fields.is_empty() {
                                        fieldless_variant.insert(result, *variant);
                                    }
                                    phase1_ops.push((block_id, op_idx));
                                }
                            }
                        }
                        continue;
                    }
                    OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                        if let Some(result) = op.result {
                            if let Ok(v) = u64::try_from(*bits) {
                                const_uints.insert(result, v);
                            }
                        }
                        continue;
                    }
                    OpKind::Const(ConstTree::Aggregate(_)) => {
                        if let Some(result) = op.result {
                            built_variant[result] = Some(0);
                            if func.values[result].carrier == Carrier::Baseline {
                                phase1_ops.push((block_id, op_idx));
                            }
                        }
                        continue;
                    }
                    OpKind::Const(ConstTree::Variant { variant, fields }) => {
                        if let Some(result) = op.result {
                            built_variant[result] = Some(variant.0);
                            if func.values[result].carrier == Carrier::Baseline {
                                if fields.is_empty() {
                                    fieldless_variant.insert(result, variant.0);
                                }
                                phase1_ops.push((block_id, op_idx));
                            }
                        }
                        continue;
                    }
                    OpKind::Move(src) => {
                        if let Some(result) = op.result {
                            if func.values[result].carrier == Carrier::Baseline {
                                move_pairs.push((result, *src));
                                phase1_ops.push((block_id, op_idx));
                            }
                        }
                        continue;
                    }
                    OpKind::Deref(_) => {
                        if let Some(r) = op.result {
                            is_copy_unpackable_src[r] = true;
                            if func.values[r].carrier == Carrier::Baseline {
                                phase1_ops.push((block_id, op_idx));
                            }
                        }
                        continue;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(root_v),
                        path,
                        ..
                    } => {
                        mutated_fieldless_cand.insert(*root_v);
                        synth_nested_candidates.insert(*root_v);
                        if path.iter().any(|p| matches!(p, Proj::Downcast { .. })) {
                            has_downcast_view = true;
                        }
                        if op
                            .result
                            .is_some_and(|r| func.values[r].carrier == Carrier::Baseline)
                        {
                            phase2_ops.push((block_id, op_idx));
                        }
                        continue;
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::Subtype,
                        ..
                    } => {
                        if op
                            .result
                            .is_some_and(|r| func.values[r].carrier == Carrier::Baseline)
                        {
                            phase2_ops.push((block_id, op_idx));
                        }
                        continue;
                    }
                    OpKind::Call { .. } => {
                        if let Some(result) = op.result {
                            is_copy_unpackable_src[result] = true;
                        }
                        continue;
                    }
                    OpKind::Discriminant(v) => {
                        if let Some(result) = op.result {
                            if let Some(def) = func.values.get(*v) {
                                let res_ty = func.values[result].ty;
                                let entry = discriminant_tys.entry(def.ty).or_default();
                                if !entry.contains(&res_ty) {
                                    entry.push(res_ty);
                                }
                            }
                        }
                        continue;
                    }
                    _ => {}
                }
            }
            if let RTerm::Invoke { op, .. } = &block.term {
                if let Some(result) = op.result {
                    if matches!(op.kind, OpKind::Call { .. }) {
                        is_copy_unpackable_src[result] = true;
                    }
                }
            }
        }
        propagate_discover_move_pairs(
            func,
            &move_pairs,
            &mut is_copy_unpackable_src,
            &mut synth_nested_candidates,
            &mut fieldless_variant,
            &mutated_fieldless_cand,
        );
        Self {
            func,
            table,
            built_variant,
            is_copy_unpackable_src,
            store_through_tys,
            synth_nested_candidates,
            has_downcast_view,
            discriminant_tys,
            const_uints,
            fieldless_variant,
            int_types: None,
            enum_info_cache: LookupMap::new(),
            agg_nodes: Vec::new(),
            phase1_ops,
            phase2_ops,
            post_scan,
        }
    }

    fn enum_discr_type(
        &mut self,
        enum_ty: TypeId,
        shape: &candidates::EnumShape,
    ) -> Option<(TypeId, u8)> {
        let table = self.table;
        let fits_all_int = |signed: bool, bits: u32| -> bool {
            shape
                .variants
                .iter()
                .all(|v| fits_int(v.logical_discr, signed, bits))
        };
        if let Some(res_tys) = self.discriminant_tys.get(&enum_ty) {
            for &res_ty in res_tys {
                if let Some((signed, bits)) = table.int_info(res_ty) {
                    if let Ok(bytes) = u8::try_from((bits / 8).max(1)) {
                        if fits_all_int(signed, bits) {
                            return Some((res_ty, bytes));
                        }
                    }
                }
            }
        }
        let int_cache = self
            .int_types
            .get_or_insert_with(|| IntTypeTableCache::build(table));
        if let Some((ty, signed, bits, bytes)) = int_cache.first_i32 {
            if fits_all_int(signed, bits) {
                return Some((ty, bytes));
            }
        }
        for &(ty, signed, bits, bytes) in &int_cache.first_by_int_kind {
            if fits_all_int(signed, bits) {
                return Some((ty, bytes));
            }
        }
        None
    }

    fn enum_info(&mut self, ty: TypeId) -> Option<&EnumInfo> {
        if !self.enum_info_cache.contains_key(&ty) {
            let built = self.compute_enum_info(ty);
            self.enum_info_cache.insert(ty, built);
        }
        self.enum_info_cache.get(&ty).and_then(Option::as_ref)
    }

    fn compute_enum_info(&mut self, ty: TypeId) -> Option<EnumInfo> {
        let table = self.table;
        let shape = pea_enum_shape(table, ty)?;
        let variant_has_default: Vec<bool> = shape
            .variants
            .iter()
            .map(|variant| {
                variant
                    .fields
                    .iter()
                    .all(|&field_ty| default_const_tree(table, field_ty).is_some())
            })
            .collect();
        let non_default_count = variant_has_default.iter().filter(|&&ok| !ok).count();
        // If two or more variants lack defaults, no variant can be constructed without needing a
        // missing sibling default.
        if non_default_count > 1 {
            return None;
        }
        let all_fields_have_default = non_default_count == 0;
        let (discr_ty, discr_bytes) = self.enum_discr_type(ty, &shape)?;
        let mut offset = 1usize;
        let mut variants = Vec::with_capacity(shape.variants.len());
        let mut slots =
            Vec::with_capacity(1 + shape.variants.iter().map(|v| v.fields.len()).sum::<usize>());
        slots.push(Shape::baseline(discr_ty));
        for variant in shape.variants {
            let len = variant.fields.len();
            slots.extend(variant.fields.iter().copied().map(Shape::baseline));
            variants.push(EnumVariantSlots {
                logical_discr: variant.logical_discr,
                slot_offset: offset,
                fields: variant.fields,
            });
            offset += len;
        }
        Some(EnumInfo {
            discr_ty,
            discr_bytes,
            variants,
            slots,
            variant_has_default,
            all_fields_have_default,
        })
    }
}

/// Compact flat `[blocks × words]` bitset matrix over [`NodeId`]s (`0..n_nodes`).
struct NodeBitMatrix {
    words: usize,
    bits: Vec<u64>,
}

impl NodeBitMatrix {
    fn new(blocks: usize, n_nodes: usize) -> Self {
        let words = n_nodes.div_ceil(64);
        Self {
            words,
            bits: vec![0u64; blocks * words],
        }
    }

    #[inline]
    fn row_start(&self, block: RBlockId) -> usize {
        block.index() * self.words
    }

    #[inline]
    fn insert(&mut self, block: RBlockId, node: NodeId) -> bool {
        let idx = self.row_start(block) + (node / 64);
        let mask = 1u64 << (node % 64);
        let slot = &mut self.bits[idx];
        let fresh = (*slot & mask) == 0;
        *slot |= mask;
        fresh
    }

    fn iter_block(&self, block: RBlockId) -> impl Iterator<Item = NodeId> + '_ {
        let start = self.row_start(block);
        let row = &self.bits[start..start + self.words];
        row.iter().enumerate().flat_map(|(w_idx, &word)| {
            let base = w_idx * 64;
            let mut rem = word;
            std::iter::from_fn(move || {
                if rem == 0 {
                    None
                } else {
                    let tz = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    Some(base + tz)
                }
            })
        })
    }
}

/// Stack-allocated multiset of operand values allowed to use a node/view without escaping.
enum AllowedUses {
    None,
    One(ValueId),
    Two(ValueId, ValueId),
    Many(Vec<ValueId>),
}

impl AllowedUses {
    #[inline]
    fn single(value: ValueId, ok: bool) -> Self {
        if ok {
            Self::One(value)
        } else {
            Self::None
        }
    }

    #[inline]
    fn take(&mut self, target: ValueId) -> bool {
        match self {
            Self::None => false,
            Self::One(a) if *a == target => {
                *self = Self::None;
                true
            }
            Self::Two(a, b) if *a == target => {
                *self = Self::One(*b);
                true
            }
            Self::Two(a, b) if *b == target => {
                *self = Self::One(*a);
                true
            }
            Self::Many(values) => {
                if let Some(pos) = values.iter().position(|v| *v == target) {
                    values.remove(pos);
                    true
                } else {
                    false
                }
            }
            _ => false,
        }
    }
}

/// The escape fixpoint's result.
struct Analysis {
    nodes: Vec<Node>,
    /// Every value that is an alias of a node.
    node_of: IndexVec<ValueId, Option<NodeId>>,
    /// Every value that is a tracked view.
    view_of: IndexVec<ValueId, Option<ViewTarget>>,
    /// Whether any value was recorded in `view_of`.
    has_views: bool,
    /// The node a node's field holds, for the fields that hold one (lazily allocated per parent
    /// node; empty when no nested nodes exist; each inner list is sorted by field index).
    nested: Vec<Vec<(u32, NodeId)>>,
    has_nested: bool,
    /// `(child, parent)` links where a `BorrowView` rooted at `parent` stepped through `nested`
    /// into `child`; `child` and `parent` must agree on escape.
    view_parent_links: Vec<(NodeId, NodeId)>,
    /// `(snapshot, parent)` links where `OpKind::Field` created a `NodeOrigin::DerefEnum` snapshot
    /// of a nested child stored in `parent`; if `parent` escapes, `snapshot` must escape too.
    field_snapshot_parents: Vec<(NodeId, NodeId)>,
    /// Nested child reads `(result, def_block, def_op_idx, child)` aliased directly by
    /// `OpKind::Field` without snapshotting (because `child` contains `needs_clone` fields); if
    /// `child` is mutated, `result` must only be consumed strictly before any mutation in the same
    /// block or `child` must escape so `result` cannot observe post-read mutations.
    field_aliased_reads: Vec<(ValueId, RBlockId, usize, NodeId)>,
    /// Per-slot mutation bitmask per node (`1u64 << slot`, or `u64::MAX` for whole-node writes
    /// / slots `>= 64`). Lets loop-header unpinning and param creation stay per-slot so mutating
    /// one field (or an enum's tag slot) never unpins immutable sibling/nested slots.
    mutated_fields: Vec<u64>,
    /// Whether this node or any nested descendant is mutated (used by immutability predicates
    /// such as `can_late_materialize`, `can_unpack_loop_header_param`, and `deref_enum` checks).
    subtree_mutated: Vec<bool>,
    /// Nodes targeted by any mutable `BorrowView` or `RawView` (used to fail closed on loop-header
    /// real-arg unpacking).
    mut_borrowed_nodes: Vec<bool>,
    /// Loop-header block-parameter nodes whose non-`Invoke` preheader edges may unpack real
    /// incoming struct/tuple values via `OpKind::Field`.
    unpackable_header_params: Vec<bool>,
    /// Immutable fieldless-variant values (`Const(Variant { fields: [] })` / `Aggregate { fields: [] }`)
    /// eligible for tag-only `StoreThrough(Whole(enum_node), v)` writes.
    fieldless_variant: LookupMap<ValueId, u32>,
    escaped: Vec<bool>,
    escaped_count: usize,
    /// Cached all-node backward liveness computed when `func.has_invoke()`, reusable by
    /// `live_nodes` whenever no escaped parent owns a virtual nested child.
    invoke_bwd_live: Option<NodeBitMatrix>,
    /// Pre-scanned presence flags for post-PEA auxiliary-pass skipping.
    post_scan: PeaPresence,
}

/// Escape seeds, implications, and unpinned-slot constraints accumulated by [`Analysis::decide`].
struct EscapeConstraints {
    escaped: Vec<bool>,
    escaped_count: usize,
    worklist: Vec<NodeId>,
    implications: Vec<(NodeId, NodeId)>,
    /// Whether `self.nested` is non-empty and unpinned slots need tracking.
    track_unpinned: bool,
    /// Slots whose contents the analysis cannot pin to one node: a `Field` read of one is a
    /// value, so a node that lives there has to be a real object. Lookup-only (never iterated).
    unpinned: LookupSet<(NodeId, u32)>,
    deferred_unpinned: Vec<(NodeId, NodeId)>,
}

impl EscapeConstraints {
    fn new(n_nodes: usize, track_unpinned: bool) -> Self {
        Self {
            escaped: vec![false; n_nodes],
            escaped_count: 0,
            worklist: Vec::new(),
            implications: Vec::new(),
            track_unpinned,
            unpinned: LookupSet::new(),
            deferred_unpinned: Vec::new(),
        }
    }

    #[inline]
    fn seed_node(&mut self, node: NodeId) {
        if !self.escaped[node] {
            self.escaped[node] = true;
            self.escaped_count += 1;
            self.worklist.push(node);
        }
    }

    #[inline]
    fn unpin_slot(&mut self, node: NodeId, field: u32) {
        if self.track_unpinned {
            self.unpinned.insert((node, field));
        }
    }

    #[inline]
    fn unpin_all(&mut self, node: NodeId, arity: usize) {
        if self.track_unpinned {
            self.unpinned
                .extend((0..arity as u32).map(|field| (node, field)));
        }
    }

    fn build_edges(&self, n_nodes: usize) -> Vec<Vec<NodeId>> {
        let mut edges = vec![Vec::new(); n_nodes];
        for &(from, to) in &self.implications {
            edges[from].push(to);
        }
        edges
    }

    fn close_worklist(&mut self, edges: &[Vec<NodeId>]) {
        while let Some(node) = self.worklist.pop() {
            for &next in &edges[node] {
                if !self.escaped[next] {
                    self.escaped[next] = true;
                    self.escaped_count += 1;
                    self.worklist.push(next);
                }
            }
        }
    }
}

impl Analysis {
    fn of(func: &Func, table: &TypeTable, cfg: &Cfg) -> Self {
        let n_values = func.values.len();
        let mut analysis = Self {
            nodes: Vec::new(),
            node_of: IndexVec::from_elem(None, n_values),
            view_of: IndexVec::from_elem(None, n_values),
            has_views: false,
            nested: Vec::new(),
            has_nested: false,
            view_parent_links: Vec::new(),
            field_snapshot_parents: Vec::new(),
            field_aliased_reads: Vec::new(),
            mutated_fields: Vec::new(),
            subtree_mutated: Vec::new(),
            mut_borrowed_nodes: Vec::new(),
            unpackable_header_params: Vec::new(),
            fieldless_variant: LookupMap::new(),
            escaped: Vec::new(),
            escaped_count: 0,
            invoke_bwd_live: None,
            post_scan: PeaPresence::default(),
        };
        let has_param_target_edge = func.blocks.iter().any(|block| {
            block
                .term
                .edges()
                .iter()
                .any(|&(target, _)| !func.blocks[target].params.is_empty())
        });
        let incoming: IndexVec<RBlockId, Vec<(RBlockId, &[ValueId])>> = if has_param_target_edge {
            let mut map: IndexVec<RBlockId, Vec<(RBlockId, &[ValueId])>> =
                IndexVec::from_elem(Vec::new(), func.blocks.len());
            for &pred in &cfg.doms.rpo {
                for (target, args) in func.blocks[pred].term.edges() {
                    if !func.blocks[target].params.is_empty() {
                        map[target].push((pred, args));
                    }
                }
            }
            map
        } else {
            IndexVec::new()
        };
        analysis.discover(func, table, &incoming, cfg);
        if !analysis.nodes.is_empty() {
            analysis.decide(func, table, &incoming, cfg);
        }
        analysis
    }

    #[inline]
    fn is_node_mutated(&self, node: NodeId) -> bool {
        self.mutated_fields.get(node).copied().unwrap_or(0) != 0
    }

    #[inline]
    fn is_subtree_mutated(&self, node: NodeId) -> bool {
        self.subtree_mutated.get(node).copied().unwrap_or(false) || self.is_node_mutated(node)
    }

    #[inline]
    fn is_slot_mutated(&self, node: NodeId, slot: usize) -> bool {
        let mask = self.mutated_fields.get(node).copied().unwrap_or(0);
        if mask == 0 {
            return false;
        }
        if slot >= 64 {
            return true;
        }
        (mask & (1u64 << slot)) != 0
    }

    #[inline]
    fn mark_node_slot_mutated(&mut self, node: NodeId, slot: usize) {
        if slot >= 64 {
            self.mutated_fields[node] = u64::MAX;
        } else {
            self.mutated_fields[node] |= 1u64 << slot;
        }
    }

    /// Returns `Some(variant)` if `v` is an immutable fieldless variant of `target_node`'s
    /// `MultiEnum` type, allowing `StoreThrough(Whole(target_node), v)` to update only slot `0`
    /// (the discriminant tag) without touching or cloning payload slots.
    fn fieldless_store_variant(&self, func: &Func, target_node: NodeId, v: ValueId) -> Option<u32> {
        let info = self.nodes[target_node].enum_info()?;
        let &fv = self.fieldless_variant.get(&v)?;
        if Shape::of(func, v) != self.nodes[target_node].shape {
            return None;
        }
        info.variants
            .get(fv as usize)
            .is_some_and(|vi| vi.fields.is_empty())
            .then_some(fv)
    }

    /// Whether `target` is a loop-header parameter allowed to unpack a real incoming value on
    /// non-`Invoke` preheader edge `from -> to`.
    #[inline]
    fn can_unpack_on_edge(
        &self,
        target: NodeId,
        from: RBlockId,
        to: RBlockId,
        func: &Func,
        cfg: &Cfg,
    ) -> bool {
        self.unpackable_header_params
            .get(target)
            .copied()
            .unwrap_or(false)
            && !cfg.doms.dominates(to, from)
            && !matches!(func.blocks[from].term, RTerm::Invoke { .. })
    }

    #[inline]
    fn nested_get(&self, parent: NodeId, field: u32) -> Option<NodeId> {
        let row = self.nested.get(parent)?;
        if row.len() <= 8 {
            row.iter()
                .find_map(|&(f, child)| (f == field).then_some(child))
        } else {
            row.binary_search_by_key(&field, |&(f, _)| f)
                .ok()
                .map(|idx| row[idx].1)
        }
    }

    #[inline]
    fn nested_insert(&mut self, parent: NodeId, field: u32, child: NodeId) -> bool {
        if self.nested.len() <= parent {
            self.nested.resize_with(self.nodes.len(), Vec::new);
        }
        let row = &mut self.nested[parent];
        match row.binary_search_by_key(&field, |&(f, _)| f) {
            Ok(idx) => {
                row[idx].1 = child;
                false
            }
            Err(idx) => {
                row.insert(idx, (field, child));
                self.has_nested = true;
                true
            }
        }
    }

    fn iter_nested(&self) -> impl Iterator<Item = (NodeId, u32, NodeId)> + '_ {
        self.nested.iter().enumerate().flat_map(|(parent, row)| {
            row.iter()
                .map(move |&(field, child)| (parent, field, child))
        })
    }

    #[inline]
    fn node_of(&self, v: ValueId) -> Option<NodeId> {
        self.node_of.get(v).copied().flatten()
    }

    #[inline]
    fn view_of(&self, v: ValueId) -> Option<ViewTarget> {
        self.view_of.get(v).copied().flatten()
    }

    #[inline]
    fn is_escaped(&self, node: NodeId) -> bool {
        self.escaped.get(node).copied().unwrap_or(false)
    }

    #[inline]
    fn record_view(&mut self, value: ValueId, view: ViewTarget) {
        self.view_of[value] = Some(view);
        self.has_views = true;
    }

    /// Whether `node` is an immutable baseline single-variant aggregate of plain non-cloning
    /// fields (`Copy` scalar struct/tuple like `{ hi: u32, lo: u32 }`, `ContentMatch`, or a small
    /// closure) that can be materialized lazily at an escaping `OpKind::Aggregate`,
    /// `RTerm::Return`, or cold/exit `OpKind::Call` without escaping its defining block/loop.
    /// Read-only `BorrowView`s are allowed because they stay virtual and never mutate `node`.
    fn can_late_materialize(&self, node: NodeId, table: &TypeTable) -> bool {
        if self.is_subtree_mutated(node) {
            return false;
        }
        let info = &self.nodes[node];
        if matches!(info.origin, NodeOrigin::CopyOf(src) if self.node_of(src).is_none()) {
            return false;
        }
        let NodeLayout::Single { variant, fields } = &info.layout else {
            return false;
        };
        info.shape.carrier == Carrier::Baseline
            && !table.get(info.shape.ty).is_some_and(|d| {
                d.layout.needs_drop()
                    || !pea_allows_boundary_kind(d)
                    || (d.js.transparent.is_some()
                        && pea_transparent_wrapper_fields(table, d).is_none())
            })
            && !fields.is_empty()
            && fields
                .iter()
                .all(|f| f.carrier == Carrier::Baseline && !table.needs_clone(f.ty))
            && candidates::field_reads_resolve(table, info.shape.ty, *variant, fields.len())
    }

    /// Whether `node` may stay virtual on hot paths and materialize right before an escaping plain
    /// `OpKind::Call` in `call_bb`:
    /// - Small (`1..=4`-upvar) immutable baseline closures at any dominated `call_bb != info.block`
    ///   not inside a deeper loop than `info.block`.
    /// - Small (`1..=4`-field) immutable baseline structs/tuples (e.g. loop-header-unpacked
    ///   `ContentMatch`) at a dominated loop-exit `call_bb` strictly outside a loop containing
    ///   `info.block` (`loop_depths[call_bb] < loop_depths[info.block]`).
    fn can_late_materialize_at_call(
        &self,
        node: NodeId,
        call_bb: RBlockId,
        table: &TypeTable,
        cfg: &Cfg,
        loop_headers: &[RBlockId],
        loop_depths: &IndexVec<RBlockId, u32>,
    ) -> bool {
        if !self.can_late_materialize(node, table) {
            return false;
        }
        let info = &self.nodes[node];
        if call_bb == info.block || !cfg.doms.dominates(info.block, call_bb) {
            return false;
        }
        let is_small_closure = matches!(
            table.get(info.shape.ty).map(|d| &d.kind),
            Some(TypeKind::Closure { upvars, .. }) if !upvars.is_empty() && upvars.len() <= 4
        );
        if is_small_closure {
            return !loop_headers.iter().any(|&header| {
                info.block != header
                    && cfg.doms.dominates(info.block, header)
                    && cfg.doms.dominates(header, call_bb)
            });
        }
        let arity = info.slots().len();
        (1..=4).contains(&arity) && loop_depths[call_bb] < loop_depths[info.block]
    }

    /// The node `v` is an alias of, if the fixpoint kept it virtual.
    #[inline]
    fn live_node(&self, v: ValueId) -> Option<NodeId> {
        self.node_of(v).filter(|&node| !self.is_escaped(node))
    }

    /// The view `v` is, if its node stayed virtual.
    #[inline]
    fn live_view(&self, v: ValueId) -> Option<ViewTarget> {
        self.view_of(v).filter(|view| !self.is_escaped(view.node()))
    }

    fn arity(&self, node: NodeId) -> usize {
        self.nodes[node].slots().len()
    }

    /// Assigns nodes and views to values, to a fixpoint. Monotone and independent of escapes: a
    /// `Copy`, a `Move`, a `Deref` or a nested `BorrowView` is classified once its operand is.
    fn discover(
        &mut self,
        func: &Func,
        table: &TypeTable,
        incoming: &IndexVec<RBlockId, Vec<(RBlockId, &[ValueId])>>,
        cfg: &Cfg,
    ) {
        let mut cx = DiscoverCx::new(func, table);
        self.post_scan = cx.post_scan;
        self.fieldless_variant = std::mem::take(&mut cx.fieldless_variant);

        // A block parameter is a node by its type alone — but only where it really is bound from
        // an incoming edge. The entry parameters come from the caller, and an unreachable block's
        // come from nowhere.
        if !incoming.is_empty() {
            let mut last_pea_ty: Option<(TypeId, bool)> = None;
            for (block_id, block) in func.blocks.iter_enumerated().skip(1) {
                if block.params.is_empty() || incoming[block_id].is_empty() {
                    continue;
                }
                for (position, param) in block.params.iter().enumerate() {
                    // A value carrying a committed non-baseline representation is a pre-escaped
                    // root — never a node.
                    if func.values[*param].carrier != Carrier::Baseline {
                        continue;
                    }
                    let ty = func.values[*param].ty;
                    let is_pea = match last_pea_ty {
                        Some((cached_ty, cached_ok)) if cached_ty == ty => cached_ok,
                        _ => {
                            let ok = could_be_pea_type(table, ty);
                            last_pea_ty = Some((ty, ok));
                            ok
                        }
                    };
                    if !is_pea {
                        continue;
                    }
                    if let Some(fields) = pea_scalar_shape_allow_drop(table, ty) {
                        self.add_node(*param, block_id, ty, 0, fields, NodeOrigin::Direct);
                        continue;
                    }
                    if let Some(info) = cx
                        .enum_info(ty)
                        .filter(|i| i.all_fields_have_default)
                        .cloned()
                    {
                        self.add_enum_node(*param, block_id, ty, info, NodeOrigin::Direct);
                        continue;
                    }
                    // A multi-variant enum parameter, which `shape` refuses for its unknown variant,
                    // is still a candidate when every incoming edge passes the same statically built
                    // variant — the shape discriminant jump-threading leaves at each arm.
                    let mut agreed: Option<u32> = None;
                    let mut all_known = true;
                    for &(_, args) in &incoming[block_id] {
                        let Some(arg) = args.get(position) else {
                            all_known = false;
                            break;
                        };
                        if arg == param {
                            continue;
                        }
                        match (agreed, cx.built_variant.get(*arg).copied().flatten()) {
                            (None, Some(variant)) => agreed = Some(variant),
                            (Some(seen), Some(variant)) if seen == variant => {}
                            _ => {
                                all_known = false;
                                break;
                            }
                        }
                    }
                    let (true, Some(variant)) = (all_known, agreed) else {
                        continue;
                    };
                    if let Some(fields) = pea_variant_shape_allow_drop(table, ty, variant) {
                        self.add_node(*param, block_id, ty, variant, fields, NodeOrigin::Direct);
                    }
                }
            }
        }
        let phase1_ops = std::mem::take(&mut cx.phase1_ops);
        let phase2_ops = std::mem::take(&mut cx.phase2_ops);
        loop {
            // Phase 1: discover non-BorrowView nodes and populate `self.nested` to a fixpoint so
            // nested `BorrowView` classification always sees complete parent->child edges.
            loop {
                let mut changed = false;
                for &(parent, blk, op_idx) in &cx.agg_nodes {
                    if let OpKind::Aggregate {
                        variant, fields, ..
                    } = &func.blocks[blk].plain_ops[op_idx].kind
                    {
                        for (index, field) in fields.iter().enumerate() {
                            if let Some(child) = self.node_of(*field) {
                                if let Some(slot) =
                                    self.nodes[parent].slot_of(Some(*variant), index as u32)
                                {
                                    changed |= self.nested_insert(parent, slot as u32, child);
                                }
                            }
                        }
                    }
                }
                for &(block_id, op_idx) in &phase1_ops {
                    let op = &func.blocks[block_id].plain_ops[op_idx];
                    let Some(result) = op.result else {
                        continue;
                    };
                    if self.node_of[result].is_some() || self.view_of[result].is_some() {
                        continue;
                    }
                    changed |= self.discover_op(result, block_id, op_idx, &op.kind, &mut cx);
                }
                if !changed {
                    break;
                }
            }
            if self.nodes.is_empty() || phase2_ops.is_empty() {
                return;
            }
            // Phase 2: discover `BorrowView` and pointer `Cast` views now that `self.nested` is
            // settled for all currently discovered nodes. Also propagate single-owner tracked
            // views across non-entry block parameters (e.g. loop-carried `slice::Iter` borrows)
            // when every non-self incoming edge carries the exact same `ViewTarget` on a node
            // strictly dominating the block. Only loop back to Phase 1 when Phase 2 itself
            // classifies a new view.
            let mut phase2_changed = false;
            for &(block_id, op_idx) in &phase2_ops {
                let op = &func.blocks[block_id].plain_ops[op_idx];
                let Some(result) = op.result else {
                    continue;
                };
                if self.node_of[result].is_some() || self.view_of[result].is_some() {
                    continue;
                }
                phase2_changed |= self.discover_op(result, block_id, op_idx, &op.kind, &mut cx);
            }
            if self.has_views && !incoming.is_empty() {
                for (block_id, block) in func.blocks.iter_enumerated().skip(1) {
                    if block.params.is_empty()
                        || incoming[block_id].is_empty()
                        || !cfg.doms.is_reachable(block_id)
                        || incoming[block_id].iter().any(|&(pred, _)| {
                            matches!(func.blocks[pred].term, RTerm::Invoke { .. })
                        })
                    {
                        continue;
                    }
                    for (position, &param) in block.params.iter().enumerate() {
                        if self.node_of[param].is_some()
                            || self.view_of[param].is_some()
                            || func.values[param].carrier != Carrier::Baseline
                        {
                            continue;
                        }
                        let Some(param_pt) = table.pointee(func.values[param].ty) else {
                            continue;
                        };
                        let mut agreed: Option<ViewTarget> = None;
                        let mut all_ok = true;
                        for &(_, args) in &incoming[block_id] {
                            let Some(&arg) = args.get(position) else {
                                all_ok = false;
                                break;
                            };
                            if arg == param {
                                continue;
                            }
                            let Some(vt) = self.view_of(arg) else {
                                all_ok = false;
                                break;
                            };
                            if table.pointee(func.values[arg].ty) != Some(param_pt) {
                                all_ok = false;
                                break;
                            }
                            match agreed {
                                None => agreed = Some(vt),
                                Some(prev) if prev == vt => {}
                                _ => {
                                    all_ok = false;
                                    break;
                                }
                            }
                        }
                        let (true, Some(vt)) = (all_ok, agreed) else {
                            continue;
                        };
                        let target_node = vt.node();
                        let def_bb = self.nodes[target_node].block;
                        if def_bb != block_id && cfg.doms.dominates(def_bb, block_id) {
                            self.record_view(param, vt);
                            phase2_changed = true;
                        }
                    }
                }
            }
            if !phase2_changed {
                return;
            }
        }
    }

    /// One definition site. Returns whether it classified the result.
    fn discover_op(
        &mut self,
        result: ValueId,
        block: RBlockId,
        op_idx: usize,
        kind: &OpKind,
        cx: &mut DiscoverCx<'_>,
    ) -> bool {
        let func = cx.func;
        let table = cx.table;
        // A committed non-baseline value is a pre-escaped root, never a node or a view.
        if func.values[result].carrier != Carrier::Baseline {
            return false;
        }
        let ty = func.values[result].ty;
        match kind {
            OpKind::Aggregate {
                ty: aggregate_ty,
                variant,
                active_field: None,
                fields,
            } => {
                if let Some(info) = cx.enum_info(*aggregate_ty) {
                    if !info.can_construct_variant(*variant) {
                        return false;
                    }
                    let Some(vinfo) = info.variants.get(*variant as usize) else {
                        return false;
                    };
                    if vinfo.fields.len() != fields.len()
                        || !vinfo.fields.iter().zip(fields).all(|(declared, field)| {
                            Shape::of(func, *field) == Shape::baseline(*declared)
                        })
                    {
                        return false;
                    }
                    let info = info.clone();
                    let node_id =
                        self.add_enum_node(result, block, *aggregate_ty, info, NodeOrigin::Direct);
                    cx.agg_nodes.push((node_id, block, op_idx));
                    if fields.is_empty()
                        && cx.synth_nested_candidates.contains(result)
                        && (cx.has_downcast_view || cx.store_through_tys.contains(aggregate_ty))
                    {
                        self.attach_synthetic_enum_children(node_id, result, block, table, cx);
                    }
                    return true;
                }
                let Some(shape) = pea_variant_shape_allow_drop(table, *aggregate_ty, *variant)
                else {
                    return false;
                };
                if shape.len() != fields.len()
                    || !shape.iter().zip(fields).all(|(declared, field)| {
                        Shape::of(func, *field) == Shape::baseline(*declared)
                    })
                {
                    return false;
                }
                let node_id = self.add_node(
                    result,
                    block,
                    *aggregate_ty,
                    *variant,
                    shape,
                    NodeOrigin::Direct,
                );
                cx.agg_nodes.push((node_id, block, op_idx));
                true
            }
            OpKind::Const(tree) => {
                if let Some(inner) = table.transparent_field(ty) {
                    let Some(desc) = table.get(ty) else {
                        return false;
                    };
                    let Some(shape) = pea_transparent_wrapper_fields(table, desc) else {
                        return false;
                    };
                    if !shape.iter().enumerate().all(|(idx, &fty)| {
                        idx == inner.field.as_usize() || candidates::is_inhabited_zst(table, fty)
                    }) {
                        return false;
                    }
                    self.add_node(result, block, ty, 0, shape, NodeOrigin::Direct);
                    return true;
                }
                let (variant, arity) = match tree {
                    ConstTree::Aggregate(trees) => (0, trees.len()),
                    ConstTree::Variant { variant, fields } => (variant.0, fields.len()),
                    _ => return false,
                };
                if matches!(tree, ConstTree::Variant { .. }) {
                    if let Some(info) = cx.enum_info(ty) {
                        if !info.can_construct_variant(variant) {
                            return false;
                        }
                        let Some(vinfo) = info.variants.get(variant as usize) else {
                            return false;
                        };
                        if vinfo.fields.len() != arity {
                            return false;
                        }
                        let info = info.clone();
                        let node_id =
                            self.add_enum_node(result, block, ty, info, NodeOrigin::Direct);
                        if arity == 0
                            && cx.synth_nested_candidates.contains(result)
                            && (cx.has_downcast_view || cx.store_through_tys.contains(&ty))
                        {
                            self.attach_synthetic_enum_children(node_id, result, block, table, cx);
                        }
                        return true;
                    }
                }
                let Some(shape) = pea_variant_shape_allow_drop(table, ty, variant) else {
                    return false;
                };
                if shape.len() != arity {
                    return false;
                }
                self.add_node(result, block, ty, variant, shape, NodeOrigin::Direct);
                true
            }
            // A copy is a *fresh* node over the same field values: mutating it must not touch the
            // original. A move renames, so it stays the same node.
            OpKind::Copy(v) if Shape::of(func, *v) == Shape::of(func, result) => {
                self.discover_copy(result, block, *v, ty, cx)
            }
            OpKind::Move(v) if Shape::of(func, *v) == Shape::of(func, result) => {
                match (self.node_of(*v), self.view_of(*v)) {
                    (Some(node), _) => {
                        self.node_of[result] = Some(node);
                        true
                    }
                    (None, Some(view)) => {
                        self.record_view(result, view);
                        true
                    }
                    (None, None) => false,
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => self.discover_field_node(result, block, op_idx, ty, (*base, *variant, *field), cx),
            // Reading through a view of the whole object is the object itself (or a snapshot
            // node for a multi-variant enum or non-cloning Copy aggregate so later whole-object
            // `StoreThrough` writes do not alias the dereferenced snapshot).
            OpKind::Deref(pointer) => match self.view_of(*pointer) {
                Some(ViewTarget::Whole(node))
                    if self.nodes[node].shape == Shape::of(func, result) =>
                {
                    match self.nodes[node].layout.clone() {
                        NodeLayout::MultiEnum(info)
                            if !info.slots.iter().any(|s| table.needs_clone(s.ty)) =>
                        {
                            self.add_enum_node(
                                result,
                                block,
                                ty,
                                info,
                                NodeOrigin::DerefEnum(node),
                            );
                        }
                        NodeLayout::MultiEnum(_) => {
                            self.node_of[result] = Some(node);
                            self.field_aliased_reads.push((result, block, op_idx, node));
                        }
                        NodeLayout::Single { variant, fields }
                            if !fields.iter().any(|f| table.needs_clone(f.ty))
                                && cx.store_through_tys.contains(&ty) =>
                        {
                            self.add_node(
                                result,
                                block,
                                self.nodes[node].shape.ty,
                                variant,
                                fields.iter().map(|f| f.ty).collect(),
                                NodeOrigin::DerefEnum(node),
                            );
                        }
                        NodeLayout::Single { .. } => {
                            self.node_of[result] = Some(node);
                        }
                    }
                    true
                }
                _ => false,
            },
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype,
                v,
                from,
                to,
            } => {
                if let Some(view) = self.view_of(*v) {
                    if table.pointee(*from).is_some() && table.pointee(*from) == table.pointee(*to)
                    {
                        self.record_view(result, view);
                        return true;
                    }
                }
                false
            }
            OpKind::BorrowView {
                root: Root::Value(root),
                path,
                ..
            } => {
                let (view, parent_links) = if let Some(node) = self.node_of(*root) {
                    match self.resolve_view_path(node, path, table, &cx.const_uints) {
                        Some(found) => found,
                        None => return false,
                    }
                } else if let Some(target) = self.view_of(*root) {
                    match (target, path.split_first()) {
                        // Through a view of the whole object, the path names a field/nested child.
                        (ViewTarget::Whole(node), Some((Proj::Deref, rest))) => {
                            match self.resolve_view_path(node, rest, table, &cx.const_uints) {
                                Some(found) => found,
                                None => return false,
                            }
                        }
                        // A reborrow of a view of one field names the same field.
                        (ViewTarget::Field { .. }, Some((Proj::Deref, []))) => (target, Vec::new()),
                        _ => return false,
                    }
                } else {
                    return false;
                };
                if let ViewTarget::Field { node, field } = view {
                    if field as usize >= self.arity(node) {
                        return false;
                    }
                }
                self.view_parent_links.extend(parent_links);
                self.record_view(result, view);
                true
            }
            _ => false,
        }
    }

    /// A field that holds another node reads a by-value snapshot of that nested child.
    /// Snapshot `MultiEnum` and non-cloning `Single` children into their own
    /// `NodeOrigin::DerefEnum(child)` node so subsequent in-place mutations to `child`
    /// (such as `Option::take(&mut self.buf)` -> `Field(self, buf); StoreThrough(&mut self.buf, None)`)
    /// cannot retroactively overwrite the value already read by this `OpKind::Field`.
    fn discover_field_node(
        &mut self,
        result: ValueId,
        block: RBlockId,
        op_idx: usize,
        ty: TypeId,
        (base, variant, field): (ValueId, Option<u32>, u32),
        cx: &DiscoverCx<'_>,
    ) -> bool {
        let func = cx.func;
        let table = cx.table;
        let Some(parent) = self.node_of(base) else {
            return false;
        };
        let Some(slot) = self.nodes[parent].slot_of(variant, field) else {
            return false;
        };
        let Some(child) = self.nested_get(parent, slot as u32) else {
            return false;
        };
        if self.nodes[child].shape != Shape::of(func, result) {
            return false;
        }
        match self.nodes[child].layout.clone() {
            NodeLayout::MultiEnum(info) if !info.slots.iter().any(|s| table.needs_clone(s.ty)) => {
                let snap =
                    self.add_enum_node(result, block, ty, info, NodeOrigin::DerefEnum(child));
                self.field_snapshot_parents.push((snap, parent));
            }
            NodeLayout::Single { variant, fields }
                if !fields.iter().any(|f| table.needs_clone(f.ty)) =>
            {
                let snap = self.add_node(
                    result,
                    block,
                    self.nodes[child].shape.ty,
                    variant,
                    fields.iter().map(|f| f.ty).collect(),
                    NodeOrigin::DerefEnum(child),
                );
                self.field_snapshot_parents.push((snap, parent));
            }
            NodeLayout::MultiEnum(_) | NodeLayout::Single { .. } => {
                self.node_of[result] = Some(child);
                self.field_aliased_reads
                    .push((result, block, op_idx, child));
            }
        }
        true
    }

    fn discover_copy(
        &mut self,
        result: ValueId,
        block: RBlockId,
        src: ValueId,
        ty: TypeId,
        cx: &DiscoverCx<'_>,
    ) -> bool {
        let table = cx.table;
        match (self.node_of(src), self.view_of(src)) {
            (Some(node), _) => {
                let source = self.nodes[node].clone();
                match source.layout {
                    NodeLayout::MultiEnum(info) => {
                        self.add_enum_node(
                            result,
                            block,
                            source.shape.ty,
                            info,
                            NodeOrigin::CopyOf(src),
                        );
                    }
                    NodeLayout::Single { variant, fields } => {
                        self.add_node(
                            result,
                            block,
                            source.shape.ty,
                            variant,
                            fields.iter().map(|field| field.ty).collect(),
                            NodeOrigin::CopyOf(src),
                        );
                    }
                }
                true
            }
            (None, Some(view)) => {
                self.record_view(result, view);
                true
            }
            (None, None) => {
                // A real value (`Call`, `Field`, `Deref`, `CellLoad`, entry param, or `Move`
                // thereof) is not a node, but a local copy of its single-variant product can still
                // be virtual when a field of that copy (or of a block parameter / copy it flows
                // into) is accessed. Read and copy its fields once at the copy site; later field
                // mutation then changes only the virtual copy.
                if !cx.is_copy_unpackable_src.get(src).copied().unwrap_or(false) {
                    return false;
                }
                let Some(fields) = candidates::scalar_shape(table, ty)
                    .map(|s| s.fields)
                    .filter(|fields| candidates::field_reads_resolve(table, ty, 0, fields.len()))
                else {
                    return false;
                };
                self.add_node(result, block, ty, 0, fields, NodeOrigin::CopyOf(src));
                true
            }
        }
    }

    /// Resolves a `BorrowView` projection path rooted at `start_node`, supporting depth-0 (`[]`),
    /// depth-1 (`[Field]` / `[Downcast, Field]` / constant array index), and up to 9 nested
    /// `self.nested` hops (e.g. `Chain -> Option -> Rev -> Range -> start`, or
    /// `FlatMap -> FlattenCompat -> Fuse -> Option -> Map -> IntoIter -> Item -> opt`).
    fn resolve_view_path(
        &self,
        start_node: NodeId,
        path: &[Proj],
        table: &TypeTable,
        const_uints: &LookupMap<ValueId, u64>,
    ) -> Option<(ViewTarget, Vec<(NodeId, NodeId)>)> {
        let mut cur_node = start_node;
        let mut rest = path;
        let mut links: Vec<(NodeId, NodeId)> = Vec::new();
        for hop in 0..10 {
            if rest.is_empty() {
                return Some((ViewTarget::Whole(cur_node), links));
            }
            let (slot, tail) = step_node_proj(&self.nodes[cur_node], rest, table, const_uints)?;
            if hop < 9 {
                if let Some(child) = self.nested_get(cur_node, slot as u32) {
                    if child != cur_node {
                        links.push((child, cur_node));
                        cur_node = child;
                        rest = tail;
                        continue;
                    }
                }
            }
            if tail.is_empty() {
                return Some((
                    ViewTarget::Field {
                        node: cur_node,
                        field: slot as u32,
                    },
                    links,
                ));
            }
            return None;
        }
        None
    }

    fn add_node(
        &mut self,
        value: ValueId,
        block: RBlockId,
        ty: TypeId,
        variant: u32,
        fields: Vec<TypeId>,
        origin: NodeOrigin,
    ) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node {
            shape: Shape::baseline(ty),
            layout: NodeLayout::Single {
                variant,
                fields: fields.into_iter().map(Shape::baseline).collect(),
            },
            def: value,
            block,
            origin,
        });
        self.node_of[value] = Some(id);
        id
    }

    fn add_enum_node(
        &mut self,
        value: ValueId,
        block: RBlockId,
        ty: TypeId,
        info: EnumInfo,
        origin: NodeOrigin,
    ) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node {
            shape: Shape::baseline(ty),
            layout: NodeLayout::MultiEnum(info),
            def: value,
            block,
            origin,
        });
        self.node_of[value] = Some(id);
        id
    }

    /// Recursively constructs a synthetic exclusively-owned child node for a non-drop PEA
    /// single-variant struct, transparent wrapper, or `MultiEnum` (`NullNiche`/`SentinelNiche`/etc.)
    /// whose leaf fields are all `!needs_clone` with `default_const_tree` (e.g. `SliceIter`,
    /// `Range<isize>`, `Rev<Range<isize>>`, `Fuse<option::IntoIter<T>>`).
    fn create_synthetic_child(
        &mut self,
        parent_def: ValueId,
        block: RBlockId,
        ty: TypeId,
        table: &TypeTable,
        cx: &mut DiscoverCx<'_>,
        depth: u8,
    ) -> Option<NodeId> {
        if depth >= 5 {
            return None;
        }
        let desc = table.get(ty)?;
        if desc.layout.needs_drop() || table.crosses_transparent_union(ty) {
            return None;
        }
        if table.variant_count(ty) > 1 {
            let info = cx.enum_info(ty)?.clone();
            if !info.all_fields_have_default {
                return None;
            }
            let child_id = self.nodes.len();
            self.nodes.push(Node {
                shape: Shape::baseline(ty),
                layout: NodeLayout::MultiEnum(info.clone()),
                def: parent_def,
                block,
                origin: NodeOrigin::SyntheticDefault,
            });
            for (slot_idx, shape) in info.slots.iter().enumerate().skip(1) {
                if table.needs_clone(shape.ty) {
                    let Some(grand) = self.create_synthetic_child(
                        parent_def,
                        block,
                        shape.ty,
                        table,
                        cx,
                        depth + 1,
                    ) else {
                        self.nodes.truncate(child_id);
                        return None;
                    };
                    self.nested_insert(child_id, slot_idx as u32, grand);
                }
            }
            return Some(child_id);
        }
        let fields = pea_scalar_shape_allow_drop(table, ty)?;
        if fields.is_empty()
            || !candidates::field_reads_resolve(table, ty, 0, fields.len())
            || !fields
                .iter()
                .all(|&ft| default_const_tree(table, ft).is_some())
        {
            return None;
        }
        let is_transparent = desc.js.transparent.is_some();
        if !is_transparent && fields.iter().any(|&ft| table.needs_clone(ft)) {
            return None;
        }
        let child_id = self.nodes.len();
        self.nodes.push(Node {
            shape: Shape::baseline(ty),
            layout: NodeLayout::Single {
                variant: 0,
                fields: fields.iter().copied().map(Shape::baseline).collect(),
            },
            def: parent_def,
            block,
            origin: NodeOrigin::SyntheticDefault,
        });
        if is_transparent {
            let inner = desc.js.transparent?;
            if table.needs_clone(inner.ty) {
                let Some(grand) =
                    self.create_synthetic_child(parent_def, block, inner.ty, table, cx, depth + 1)
                else {
                    self.nodes.truncate(child_id);
                    return None;
                };
                self.nested_insert(child_id, inner.field.as_u32(), grand);
            }
        }
        Some(child_id)
    }

    /// Attaches synthetic exclusively-owned nested children to inactive `needs_clone` struct or
    /// `MultiEnum` payload slots of a `Const(Variant)` multi-enum (such as `FlatMap`'s
    /// `frontiter: None` of type `Option<slice::Iter>` or `Fuse<option::IntoIter<T>>`), enabling
    /// multi-level nested `BorrowView` projection and whole-enum `StoreThrough` updates without
    /// unpinning the payload slot.
    fn attach_synthetic_enum_children(
        &mut self,
        parent: NodeId,
        parent_def: ValueId,
        block: RBlockId,
        table: &TypeTable,
        cx: &mut DiscoverCx<'_>,
    ) {
        let slot_tys: Vec<(usize, TypeId)> = {
            let slots = self.nodes[parent].slots();
            slots
                .iter()
                .enumerate()
                .skip(1)
                .filter(|(_, s)| table.needs_clone(s.ty))
                .map(|(i, s)| (i, s.ty))
                .collect()
        };
        for (slot_idx, slot_ty) in slot_tys {
            if let Some(child) =
                self.create_synthetic_child(parent_def, block, slot_ty, table, cx, 0)
            {
                self.nested_insert(parent, slot_idx as u32, child);
            }
        }
    }

    /// Whether `dst_c` and `src_c` are same-shape non-drop `Single` or `MultiEnum` nodes whose
    /// leaf scalar slots are all `!needs_clone` (permitting up to 5 nested struct/transparent/
    /// `MultiEnum` hops, e.g. `Fuse<Map<option::IntoIter<T>>>`).
    fn can_copy_nested_tree(
        &self,
        dst_c: NodeId,
        src_c: NodeId,
        table: &TypeTable,
        depth: u8,
    ) -> bool {
        if depth >= 5 || dst_c == src_c || !self.same_shape(dst_c, src_c) {
            return false;
        }
        if table
            .get(self.nodes[dst_c].shape.ty)
            .is_some_and(|d| d.layout.needs_drop())
        {
            return false;
        }
        let slots = self.nodes[dst_c].slots();
        for (slot, shape) in slots.iter().enumerate() {
            let dst_sub = self.nested_get(dst_c, slot as u32);
            let src_sub = self.nested_get(src_c, slot as u32);
            match (dst_sub, src_sub) {
                (Some(dc), Some(sc)) => {
                    if !self.can_copy_nested_tree(dc, sc, table, depth + 1) {
                        return false;
                    }
                }
                (None, None) => {
                    if table.needs_clone(shape.ty) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    /// Whether whole-enum `StoreThrough { ptr: Whole(target_node), v: src_node }` can update
    /// `target_node`'s scalar slots and nested `Single`/`MultiEnum` child scalar slots in place
    /// without unpinning any nested child slot.
    fn can_store_nested_whole_enum(
        &self,
        target_node: NodeId,
        src_node: NodeId,
        table: &TypeTable,
    ) -> bool {
        if target_node == src_node
            || !self.same_shape(target_node, src_node)
            || self.nodes[target_node].enum_info().is_none()
        {
            return false;
        }
        let slots = self.nodes[target_node].slots();
        let mut saw_nested = false;
        for (slot, shape) in slots.iter().enumerate() {
            let dst_sub = self.nested_get(target_node, slot as u32);
            let src_sub = self.nested_get(src_node, slot as u32);
            match (dst_sub, src_sub) {
                (Some(dc), Some(sc)) => {
                    saw_nested = true;
                    if !self.can_copy_nested_tree(dc, sc, table, 0) {
                        return false;
                    }
                }
                (None, None) => {
                    if table.needs_clone(shape.ty) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        saw_nested
    }

    fn mark_nested_tree_leaves_mutated(&mut self, node: NodeId, depth: u8) {
        if depth >= 5 {
            self.mutated_fields[node] = u64::MAX;
            return;
        }
        let arity = self.arity(node);
        for slot in 0..arity {
            if let Some(child) = self.nested_get(node, slot as u32) {
                self.mark_nested_tree_leaves_mutated(child, depth + 1);
            } else {
                self.mark_node_slot_mutated(node, slot);
            }
        }
    }

    fn mark_live_or_escaped_tree_mutated(&mut self, node: NodeId, depth: u8) {
        if depth >= 5 {
            self.mutated_fields[node] = u64::MAX;
            return;
        }
        let arity = self.arity(node);
        for slot in 0..arity {
            if let Some(child) = self
                .nested_get(node, slot as u32)
                .filter(|&c| !self.is_escaped(c))
            {
                self.mark_live_or_escaped_tree_mutated(child, depth + 1);
            } else {
                self.mark_node_slot_mutated(node, slot);
            }
        }
    }

    /// Reconciles `mutated_fields` once final `self.escaped` decisions are known.
    ///
    /// Before escape solving, `collect_mutated_nodes` attributes `SetField` / whole-node
    /// `StoreThrough` writes on a nested slot `(node, slot)` to the nested `target_child` so an
    /// immutable parent slot stays pinned when `target_child` stays virtual. If `target_child`
    /// subsequently escapes (for instance when `node` is passed to an escaped block parameter and
    /// `unpin_merges_and_loops` seeds its children) while `node` stays virtual, `Rewriter::ops`
    /// falls back to writing `state[node][slot]` directly — which requires `(node, slot)` to be
    /// marked mutated so `Rewriter::enter` emits loop-header parameters for it.
    fn finalize_escaped_child_mutations(&mut self, func: &Func) {
        if !self.has_nested {
            return;
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::SetField {
                        base,
                        variant,
                        field,
                        ..
                    } => {
                        let Some(node) = self.live_node(*base) else {
                            continue;
                        };
                        match self.nodes[node].slot_of(*variant, *field) {
                            Some(slot) => {
                                if self
                                    .nested_get(node, slot as u32)
                                    .is_some_and(|child| self.is_escaped(child))
                                {
                                    self.mark_node_slot_mutated(node, slot);
                                }
                            }
                            None => self.mutated_fields[node] = u64::MAX,
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        if let Some(ViewTarget::Whole(node)) = self.live_view(*ptr) {
                            if self.fieldless_store_variant(func, node, *v).is_none() {
                                self.mark_live_or_escaped_tree_mutated(node, 0);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn unpin_and_link_nested_store_pair(
        &self,
        dst: NodeId,
        src: NodeId,
        constraints: &mut EscapeConstraints,
        depth: u8,
    ) {
        if depth >= 5 {
            return;
        }
        constraints.implications.push((dst, src));
        constraints.implications.push((src, dst));
        let arity = self.arity(dst);
        for slot in 0..arity {
            if let (Some(dc), Some(sc)) = (
                self.nested_get(dst, slot as u32),
                self.nested_get(src, slot as u32),
            ) {
                constraints.implications.push((dst, dc));
                constraints.implications.push((dc, dst));
                constraints.implications.push((src, sc));
                constraints.implications.push((sc, src));
                self.unpin_and_link_nested_store_pair(dc, sc, constraints, depth + 1);
            } else {
                constraints.unpin_slot(dst, slot as u32);
                constraints.unpin_slot(src, slot as u32);
            }
        }
    }

    /// Walks every use, seeds the nodes that need a real object, and closes the implications over
    /// block parameters and copies.
    fn decide(
        &mut self,
        func: &Func,
        table: &TypeTable,
        incoming: &IndexVec<RBlockId, Vec<(RBlockId, &[ValueId])>>,
        cfg: &Cfg,
    ) {
        let n_nodes = self.nodes.len();
        self.mutated_fields = vec![0u64; n_nodes];
        self.mut_borrowed_nodes = vec![false; n_nodes];
        self.unpackable_header_params = vec![false; n_nodes];
        self.collect_mutated_nodes(func, table);
        let mut subtree_mutated: Vec<bool> =
            (0..n_nodes).map(|n| self.is_node_mutated(n)).collect();
        if self.has_nested {
            loop {
                let mut changed = false;
                for (parent, _, child) in self.iter_nested() {
                    if subtree_mutated[child] && !subtree_mutated[parent] {
                        subtree_mutated[parent] = true;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        self.subtree_mutated = subtree_mutated;
        let mut constraints = EscapeConstraints::new(n_nodes, self.has_nested);
        let loop_headers = collect_loop_headers(func, &cfg.doms);
        let loop_depths = compute_loop_depths(func, cfg, &loop_headers);
        let invoke_bwd_live = self.seed_op_and_term_escapes(
            func,
            table,
            cfg,
            &loop_headers,
            &loop_depths,
            &mut constraints,
        );
        if self.has_nested {
            self.unpin_merges_and_loops(func, table, cfg, &loop_headers, &mut constraints);
        }
        // Avoid synthesizing wasted `Const(Aggregate)` dummy allocations on the `None` branch of a
        // `NullNiche`/`SentinelNiche`/`ZeroNicheU32` `MultiEnum` `BlockParam` whose indirect
        // payload immediately escapes as a whole object (so round 2 could not scalarize it away).
        self.escape_niche_params_with_escaping_indirect_payload(func, table, &mut constraints);
        self.add_param_and_copy_implications(func, table, cfg, incoming, &mut constraints);
        let edges = constraints.build_edges(n_nodes);
        constraints.close_worklist(&edges);
        if !constraints.deferred_unpinned.is_empty() {
            self.refine_late_materializable_parents(func, &edges, &mut constraints);
        }
        self.escaped = constraints.escaped;
        self.escaped_count = constraints.escaped_count;
        self.finalize_escaped_child_mutations(func);
        self.invoke_bwd_live = invoke_bwd_live;
    }

    fn collect_mutated_nodes(&mut self, func: &Func, table: &TypeTable) {
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::SetField {
                        base,
                        variant,
                        field,
                        v,
                    } => {
                        if let Some(node) = self.node_of(*base) {
                            match self.nodes[node].slot_of(*variant, *field) {
                                Some(slot) => {
                                    if let Some(target_child) = self.nested_get(node, slot as u32) {
                                        if self
                                            .fieldless_store_variant(func, target_child, *v)
                                            .is_some()
                                        {
                                            self.mark_node_slot_mutated(target_child, 0);
                                        } else if self.node_of(*v).is_some_and(|src| {
                                            self.can_store_nested_whole_enum(
                                                target_child,
                                                src,
                                                table,
                                            )
                                        }) {
                                            self.mark_nested_tree_leaves_mutated(target_child, 0);
                                        } else if self.node_of(*v).is_some_and(|src| {
                                            self.same_shape(target_child, src)
                                                && !self.nodes[src]
                                                    .slots()
                                                    .iter()
                                                    .any(|f| table.needs_clone(f.ty))
                                        }) || self.can_store_whole_value(
                                            target_child,
                                            *v,
                                            func,
                                            table,
                                        ) {
                                            for s in 0..self.arity(target_child) {
                                                self.mark_node_slot_mutated(target_child, s);
                                            }
                                        } else {
                                            self.mark_node_slot_mutated(node, slot);
                                        }
                                    } else {
                                        self.mark_node_slot_mutated(node, slot);
                                    }
                                }
                                None => self.mutated_fields[node] = u64::MAX,
                            }
                        }
                    }
                    OpKind::SetDiscriminant { base, .. } => {
                        if let Some(node) = self.node_of(*base) {
                            if self.nodes[node].enum_info().is_some() {
                                self.mark_node_slot_mutated(node, 0);
                            } else {
                                self.mutated_fields[node] = u64::MAX;
                            }
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => match self.view_of(*ptr) {
                        Some(ViewTarget::Field { node, field }) => {
                            self.mark_node_slot_mutated(node, field as usize);
                        }
                        Some(ViewTarget::Whole(node)) => {
                            if self.fieldless_store_variant(func, node, *v).is_some() {
                                self.mark_node_slot_mutated(node, 0);
                            } else if self.node_of(*v).is_some_and(|src| {
                                self.can_store_nested_whole_enum(node, src, table)
                            }) {
                                self.mark_nested_tree_leaves_mutated(node, 0);
                            } else {
                                self.mutated_fields[node] = u64::MAX;
                            }
                        }
                        None => {}
                    },
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        mutable: true,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        ..
                    } => {
                        if let Some(node) = self.node_of(*v) {
                            self.mut_borrowed_nodes[node] = true;
                        } else if let Some(view) = self.view_of(*v) {
                            self.mut_borrowed_nodes[view.node()] = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Whether `child` is exclusively owned by `parent`'s defining `Aggregate` (with optional
    /// `Move` chain) and has no pre-parent reads/borrows outside `parent`. Values projected *from*
    /// `parent` (`OpKind::Field(parent, ..)` or `Deref` of a view through `parent`) access `child`
    /// through `parent` and do not create an independent alias outside `parent`.
    fn child_exclusively_owned_by_parent(
        &self,
        func: &Func,
        child: NodeId,
        parent: NodeId,
    ) -> bool {
        let mut nest_count = 0usize;
        for (p, _, c) in self.iter_nested() {
            if c == child {
                if p != parent {
                    return false;
                }
                nest_count += 1;
            }
        }
        if nest_count != 1 {
            return false;
        }
        if matches!(self.nodes[child].origin, NodeOrigin::SyntheticDefault) {
            return true;
        }
        let child_def = self.nodes[child].def;
        let parent_def = self.nodes[parent].def;
        let mut pre_parent: BTreeSet<ValueId> = BTreeSet::new();
        pre_parent.insert(child_def);
        loop {
            let mut grew = false;
            for block in &func.blocks {
                for op in block.all_ops() {
                    if let (Some(res), OpKind::Move(src)) = (op.result, &op.kind) {
                        if pre_parent.contains(src) && pre_parent.insert(res) {
                            grew = true;
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }
        for block in &func.blocks {
            let mut bad = false;
            block.term.for_each_use(|v| {
                if pre_parent.contains(&v) {
                    bad = true;
                }
            });
            if bad {
                return false;
            }
            for op in block.all_ops() {
                let mut uses_child = 0usize;
                op.kind.for_each_use(|v| {
                    if pre_parent.contains(&v) {
                        uses_child += 1;
                    }
                });
                if uses_child == 0 {
                    continue;
                }
                let allowed = match &op.kind {
                    OpKind::Move(_) if uses_child == 1 => {
                        op.result.is_some_and(|r| pre_parent.contains(&r))
                    }
                    OpKind::Aggregate { .. } if uses_child == 1 => op.result == Some(parent_def),
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } if uses_child == 1 => true,
                    _ => false,
                };
                if !allowed {
                    return false;
                }
            }
        }
        true
    }

    fn can_store_whole_value(
        &self,
        target_node: NodeId,
        v: ValueId,
        func: &Func,
        table: &TypeTable,
    ) -> bool {
        if self.node_of(v).is_some() || self.view_of(v).is_some() {
            return false;
        }
        let target = &self.nodes[target_node];
        let NodeLayout::Single { variant, fields } = &target.layout else {
            return false;
        };
        target.shape == Shape::of(func, v)
            && !table
                .get(target.shape.ty)
                .is_some_and(|d| d.layout.needs_drop())
            && table.variant_count(target.shape.ty) <= 1
            && !fields.iter().any(|f| table.needs_clone(f.ty))
            && candidates::field_reads_resolve(table, target.shape.ty, *variant, fields.len())
    }

    fn seed_field_aliased_escapes(&self, func: &Func, constraints: &mut EscapeConstraints) {
        for &(snap, parent) in &self.field_snapshot_parents {
            constraints.implications.push((parent, snap));
        }
        for &(res, def_bb, def_oi, child) in &self.field_aliased_reads {
            let mut watched: Vec<NodeId> = vec![child];
            let mut wi = 0usize;
            while wi < watched.len() {
                let cur = watched[wi];
                wi += 1;
                if let Some(children) = self.nested.get(cur) {
                    for &(_, g) in children {
                        if !watched.contains(&g) {
                            watched.push(g);
                        }
                    }
                }
            }
            if !watched.iter().any(|&n| self.is_node_mutated(n)) {
                continue;
            }
            let op_mutates_watched = |op: &Op| -> bool {
                match &op.kind {
                    OpKind::SetField {
                        base,
                        variant,
                        field,
                        ..
                    } => self.node_of(*base).is_some_and(|n| {
                        watched.contains(&n)
                            || self.nodes[n].slot_of(*variant, *field).is_some_and(|slot| {
                                self.nested_get(n, slot as u32)
                                    .is_some_and(|c| watched.contains(&c))
                            })
                    }),
                    OpKind::SetDiscriminant { base, .. } => {
                        self.node_of(*base).is_some_and(|n| watched.contains(&n))
                    }
                    OpKind::StoreThrough { ptr, .. } => self
                        .view_of(*ptr)
                        .is_some_and(|v| watched.contains(&v.node())),
                    _ => false,
                }
            };
            let mut safe = true;
            for (bb, block) in func.blocks.iter_enumerated() {
                if bb != def_bb {
                    let mut used_outside = false;
                    for op in block.all_ops() {
                        if matches!(
                            &op.kind,
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue: DropGlue::None,
                            } if *r == res && path.is_empty()
                        ) {
                            continue;
                        }
                        op.kind.for_each_use(|u| {
                            if u == res {
                                used_outside = true;
                            }
                        });
                    }
                    block.term.for_each_use(|u| {
                        if u == res {
                            used_outside = true;
                        }
                    });
                    if used_outside {
                        safe = false;
                        break;
                    }
                    continue;
                }
                let mut mutated_since_def = false;
                for (oi, op) in block.plain_ops.iter().enumerate() {
                    if matches!(
                        &op.kind,
                        OpKind::Drop {
                            root: Root::Value(r),
                            path,
                            glue: DropGlue::None,
                        } if *r == res && path.is_empty()
                    ) {
                        continue;
                    }
                    let mut uses_res = false;
                    op.kind.for_each_use(|u| {
                        if u == res {
                            uses_res = true;
                        }
                    });
                    if uses_res {
                        let allowed_obs = matches!(op.kind, OpKind::Discriminant(v) if v == res);
                        if oi <= def_oi || mutated_since_def || !allowed_obs {
                            safe = false;
                            break;
                        }
                    }
                    if oi > def_oi && op_mutates_watched(op) {
                        mutated_since_def = true;
                    }
                }
                if !safe {
                    break;
                }
                let mut term_uses_res = false;
                if let Some(inv) = block.invoke_op() {
                    inv.kind.for_each_use(|u| {
                        if u == res {
                            term_uses_res = true;
                        }
                    });
                }
                block.term.for_each_use(|u| {
                    if u == res {
                        term_uses_res = true;
                    }
                });
                if term_uses_res {
                    safe = false;
                    break;
                }
            }
            if !safe {
                constraints.seed_node(child);
            }
        }
    }

    fn seed_whole_node_store(
        &self,
        target_node: usize,
        v: ValueId,
        func: &Func,
        table: &TypeTable,
        constraints: &mut EscapeConstraints,
    ) {
        if self.fieldless_store_variant(func, target_node, v).is_some() {
            constraints.unpin_slot(target_node, 0);
            if let Some(src_node) = self.node_of(v) {
                constraints.implications.push((target_node, src_node));
            }
        } else if let Some(src_node) = self.node_of(v) {
            if self.can_store_nested_whole_enum(target_node, src_node, table) {
                self.unpin_and_link_nested_store_pair(target_node, src_node, constraints, 0);
            } else if self.same_shape(target_node, src_node) {
                if self.nodes[src_node]
                    .slots()
                    .iter()
                    .any(|field| table.needs_clone(field.ty))
                {
                    constraints.seed_node(target_node);
                    constraints.seed_node(src_node);
                } else {
                    constraints.unpin_all(target_node, self.arity(target_node));
                    constraints.unpin_all(src_node, self.arity(src_node));
                    constraints.implications.push((target_node, src_node));
                    constraints.implications.push((src_node, target_node));
                }
            }
        } else if self.can_store_whole_value(target_node, v, func, table) {
            constraints.unpin_all(target_node, self.arity(target_node));
        }
    }

    fn seed_op_and_term_escapes(
        &self,
        func: &Func,
        table: &TypeTable,
        cfg: &Cfg,
        loop_headers: &[RBlockId],
        loop_depths: &IndexVec<RBlockId, u32>,
        constraints: &mut EscapeConstraints,
    ) -> Option<NodeBitMatrix> {
        if self.has_views && constraints.track_unpinned {
            for view in self.view_of.iter().flatten() {
                if let ViewTarget::Field { node, field } = *view {
                    constraints.unpin_slot(node, field);
                }
            }
        }
        if !self.view_parent_links.is_empty() {
            // Propagate mutations upward across nested links so mutating a depth-2/3 leaf
            // verifies exclusive ownership at every ancestor link along the chain.
            let mut mutated_in_subtree: Vec<bool> = (0..self.nodes.len())
                .map(|n| self.is_node_mutated(n))
                .collect();
            for _ in 0..10 {
                let mut changed = false;
                for &(child, parent) in &self.view_parent_links {
                    if mutated_in_subtree[child] && !mutated_in_subtree[parent] {
                        mutated_in_subtree[parent] = true;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            for &(child, parent) in &self.view_parent_links {
                constraints.implications.push((child, parent));
                constraints.implications.push((parent, child));
                if mutated_in_subtree[child]
                    && !self.child_exclusively_owned_by_parent(func, child, parent)
                {
                    constraints.seed_node(child);
                    constraints.seed_node(parent);
                }
            }
        }
        for (parent, _, child) in self.iter_nested() {
            if matches!(self.nodes[child].origin, NodeOrigin::SyntheticDefault) {
                constraints.implications.push((parent, child));
                constraints.implications.push((child, parent));
            }
        }
        self.seed_field_aliased_escapes(func, constraints);
        for (id, node) in self.nodes.iter().enumerate() {
            if let NodeOrigin::DerefEnum(src) = node.origin {
                if self.deref_enum_reads_only_scalar_slots(func, table, id, src) {
                    for slot in 0..self.arity(src) {
                        if self.nested_get(src, slot as u32).is_none() {
                            constraints.unpin_slot(src, slot as u32);
                        }
                    }
                } else {
                    constraints.unpin_all(src, self.arity(src));
                }
            }
        }
        let invoke_bwd_live = if func.has_invoke() {
            let all_active = vec![true; self.nodes.len()];
            let bwd_live = backward_node_liveness(func, self, cfg, &all_active);
            for &id in &cfg.doms.rpo {
                if let RTerm::Invoke { unwind, .. } = &func.blocks[id].term {
                    for &arg in &unwind.args {
                        self.seed(constraints, arg);
                    }
                    if func.blocks.get(unwind.block).is_some() {
                        for node in bwd_live.iter_block(unwind.block) {
                            constraints.seed_node(node);
                        }
                    }
                }
            }
            Some(bwd_live)
        } else {
            None
        };
        for (bb, block) in func.blocks.iter_enumerated() {
            let plain_len = block.plain_ops.len();
            for (op_idx, op) in block.all_ops().enumerate() {
                let mut has_tracked_use = false;
                op.kind.for_each_use(|used| {
                    if self.node_of(used).is_some() || self.view_of(used).is_some() {
                        has_tracked_use = true;
                    }
                });
                if !has_tracked_use {
                    continue;
                }
                if let OpKind::SetField {
                    base,
                    variant,
                    field,
                    v,
                } = &op.kind
                {
                    if let Some(node) = self.node_of(*base) {
                        if let Some(slot) = self.nodes[node].slot_of(*variant, *field) {
                            if let Some(target_child) = self.nested_get(node, slot as u32) {
                                self.seed_whole_node_store(
                                    target_child,
                                    *v,
                                    func,
                                    table,
                                    constraints,
                                );
                            } else {
                                constraints.unpin_slot(node, slot as u32);
                            }
                        }
                    }
                }
                if let OpKind::StoreThrough { ptr, v } = &op.kind {
                    if let Some(ViewTarget::Whole(target_node)) = self.view_of(*ptr) {
                        self.seed_whole_node_store(target_node, *v, func, table, constraints);
                    }
                }
                let mut allowed = self.allowed_uses(
                    op,
                    (bb, op_idx < plain_len),
                    func,
                    table,
                    cfg,
                    loop_headers,
                    loop_depths,
                );
                if let OpKind::Aggregate { fields, .. } = &op.kind {
                    if op.result.and_then(|r| self.node_of(r)).is_none() {
                        for v in fields {
                            if let Some(child) = self.node_of(*v) {
                                if self.can_late_materialize(child, table) {
                                    constraints.unpin_all(child, self.arity(child));
                                }
                            }
                        }
                    }
                } else if op_idx < plain_len {
                    if let OpKind::Call { args, .. } = &op.kind {
                        for v in args {
                            if let Some(child) = self.node_of(*v) {
                                if self.can_late_materialize_at_call(
                                    child,
                                    bb,
                                    table,
                                    cfg,
                                    loop_headers,
                                    loop_depths,
                                ) {
                                    constraints.unpin_all(child, self.arity(child));
                                }
                            }
                        }
                    }
                }
                op.kind.for_each_use(|used| {
                    if !allowed.take(used) {
                        self.seed(constraints, used);
                    }
                });
            }
            // Block arguments are fine for a node (the parameter links them below) and for a
            // tracked view flowing into a block parameter that exclusively tracks that exact
            // `ViewTarget`; every other terminator/edge use of a view escapes its node.
            if self.has_views {
                for (target, args) in block.term.edges() {
                    let target_params = &func.blocks[target].params;
                    for (pos, arg) in args.iter().enumerate() {
                        if let Some(view) = self.view_of(*arg) {
                            let tracked_param = target != FuncBuilder::ENTRY
                                && target_params.get(pos).and_then(|&p| self.view_of(p))
                                    == Some(view);
                            if !tracked_param {
                                constraints.seed_node(view.node());
                            }
                        }
                    }
                }
            }
            match &block.term {
                RTerm::Switch { scrut, .. } => self.seed(constraints, *scrut),
                RTerm::Return(Some(v)) => {
                    if let Some(node) = self.node_of(*v) {
                        if self.can_late_materialize(node, table) {
                            constraints.unpin_all(node, self.arity(node));
                        } else {
                            self.seed(constraints, *v);
                        }
                    } else {
                        self.seed(constraints, *v);
                    }
                }
                RTerm::Throw(Some(v)) => self.seed(constraints, *v),
                _ => {}
            }
        }
        invoke_bwd_live
    }

    fn unpin_merges_and_loops(
        &self,
        func: &Func,
        table: &TypeTable,
        cfg: &Cfg,
        headers: &[RBlockId],
        constraints: &mut EscapeConstraints,
    ) {
        let doms = &cfg.doms;
        // Nesting is not followed through a merge: a block parameter's fields are values, so a
        // node that would sit in one becomes a real object instead.
        for block in &func.blocks {
            for param in &block.params {
                if let Some(node) = self.node_of(*param) {
                    constraints.unpin_all(node, self.arity(node));
                }
            }
            for (_, args) in block.term.edges() {
                for arg in args {
                    if let Some(node) = self.node_of(*arg) {
                        constraints.unpin_all(node, self.arity(node));
                    }
                }
            }
        }

        // A merge cannot carry a nested node, and a loop header merges every mutated slot live at
        // it, so a node whose block strictly dominates a header unpins only its mutated slots —
        // keeping immutable nested-child slots pinned across the loop header.
        if !headers.is_empty() {
            for (index, node) in self.nodes.iter().enumerate() {
                if self.is_node_mutated(index)
                    && headers
                        .iter()
                        .any(|&header| node.block != header && doms.dominates(node.block, header))
                {
                    for slot in 0..node.slots().len() {
                        if self.is_slot_mutated(index, slot) {
                            constraints.unpin_slot(index, slot as u32);
                        }
                    }
                }
            }
        }

        // A node in another node's field lives exactly as long as the object holding it — unless
        // `child` is an immutable scalar `Copy` struct (`can_late_materialize`) that can be
        // materialized right at an escaping outer `OpKind::Aggregate` (e.g. `[Word; 8]` after
        // SHA-512's 80-round loop) without propagating escape back into the loop.
        // Note: if `parent` itself ends up escaping (e.g. `c6 = [p, E, ...]` dominating a later
        // loop), `unpinned` on `parent` is irrelevant because `ops()` materializes `child`
        // directly into `parent`'s `Aggregate`. We only seed `child` for `unpinned` after the
        // initial fixpoint if `parent` stayed virtual.
        for (parent, field, child) in self.iter_nested() {
            if self.can_late_materialize(child, table) {
                if constraints.unpinned.contains(&(parent, field)) {
                    constraints.deferred_unpinned.push((parent, child));
                }
            } else {
                constraints.implications.push((parent, child));
                if constraints.unpinned.contains(&(parent, field)) {
                    constraints.seed_node(child);
                }
            }
        }
    }

    /// Whether loop-header parameter `p` (at `block_id`, parameter slot `position`) is eligible
    /// for preheader virtual unpacking via `OpKind::Field`:
    /// - `block_id` is a loop header with at least one preheader edge and at least one backedge.
    /// - `p` is a small (`1..=4` fields), single-variant, non-union, non-pinned, `!needs_drop`,
    ///   unmutated, un-mutably-borrowed baseline aggregate whose fields are all `!needs_clone` and
    ///   resolvable by `OpKind::Field`.
    /// - Every backedge passes a same-shape virtual node (with at least one backedge `a != p`).
    /// - Every preheader edge either passes a same-shape node or terminates in a non-`Invoke`
    ///   terminator passing a matching-shape real value (unpackable via `OpKind::Field` at the end
    ///   of that preheader block).
    #[expect(
        clippy::too_many_arguments,
        reason = "loop-header virtual unpacking check needs CFG, type table, and incoming edge slices"
    )]
    fn can_unpack_loop_header_param(
        &self,
        func: &Func,
        table: &TypeTable,
        cfg: &Cfg,
        block_id: RBlockId,
        position: usize,
        p: NodeId,
        edges: &[(RBlockId, &[ValueId])],
    ) -> bool {
        if self.is_subtree_mutated(p) || self.mut_borrowed_nodes[p] {
            return false;
        }
        let info = &self.nodes[p];
        if info.shape.carrier != Carrier::Baseline {
            return false;
        }
        let NodeLayout::Single { variant, fields } = &info.layout else {
            return false;
        };
        if !(1..=4).contains(&fields.len()) {
            return false;
        }
        let ty = info.shape.ty;
        let Some(desc) = table.get(ty) else {
            return false;
        };
        if table.variant_count(ty) > 1
            || table.crosses_transparent_union(ty)
            || desc.layout.needs_drop()
            || desc.boundary() != PinnedBoundary::None
            || desc.boundary_kind() != BoundaryKind::None
            || desc.abi() == NominalAbi::C
            || desc.candidate().is_special_repr()
            || desc.js.transparent.is_some()
            || !candidates::field_reads_resolve(table, ty, *variant, fields.len())
            || fields
                .iter()
                .any(|f| f.carrier != Carrier::Baseline || table.needs_clone(f.ty))
        {
            return false;
        }

        let mut has_preheader = false;
        let mut has_varying_backedge = false;
        for &(pred, args) in edges {
            let Some(&arg) = args.get(position) else {
                return false;
            };
            let is_backedge = cfg.doms.dominates(block_id, pred);
            let arg_node = self.node_of(arg);
            if is_backedge {
                let Some(a) = arg_node else {
                    return false;
                };
                if !self.same_shape(p, a) {
                    return false;
                }
                if a != p {
                    has_varying_backedge = true;
                }
            } else {
                has_preheader = true;
                if Shape::of(func, arg) != info.shape {
                    return false;
                }
                if matches!(func.blocks[pred].term, RTerm::Invoke { .. }) {
                    // Never emit `OpKind::Field` into an `Invoke` preheader: only accept an
                    // `Invoke` preheader when it already passes a same-shape node.
                    if !arg_node.is_some_and(|a| self.same_shape(p, a)) {
                        return false;
                    }
                }
            }
        }
        has_preheader && has_varying_backedge
    }

    fn escape_niche_params_with_escaping_indirect_payload(
        &self,
        func: &Func,
        table: &TypeTable,
        constraints: &mut EscapeConstraints,
    ) {
        let mut candidate_param_nodes: LookupSet<NodeId> = LookupSet::new();
        for (block_id, block) in func.blocks.iter_enumerated().skip(1) {
            if block.params.is_empty() {
                continue;
            }
            for &param in &block.params {
                let Some(node_id) = self.node_of(param) else {
                    continue;
                };
                if constraints.escaped[node_id] || self.nodes[node_id].block != block_id {
                    continue;
                }
                let node = &self.nodes[node_id];
                let Some(info) = node.enum_info() else {
                    continue;
                };
                let is_niche = matches!(
                    table.enum_repr(node.shape.ty),
                    Some(EnumRepr::Specialized(
                        SpecializedEnumRepr::NullNiche { .. }
                            | SpecializedEnumRepr::SentinelNiche { .. }
                            | SpecializedEnumRepr::ZeroNicheU32 { .. }
                    ))
                );
                if !is_niche {
                    continue;
                }
                if info.slots[1..].iter().any(|s| table.is_indirect(s.ty)) {
                    candidate_param_nodes.insert(node_id);
                }
            }
        }
        if candidate_param_nodes.is_empty() {
            return;
        }
        // Collect every indirect payload `Field(param, ..)` read off a candidate niche `BlockParam`
        // (including through `Move` aliases mapped to the same `NodeId`).
        let mut payload_owner: LookupMap<ValueId, NodeId> = LookupMap::new();
        for block in &func.blocks {
            for op in &block.plain_ops {
                if let (Some(res), OpKind::Field { base, .. }) = (op.result, &op.kind) {
                    if let Some(owner) = self.node_of(*base) {
                        if candidate_param_nodes.contains(&owner)
                            && table.is_indirect(func.values[res].ty)
                        {
                            payload_owner.insert(res, owner);
                        }
                    }
                }
            }
        }
        if payload_owner.is_empty() {
            return;
        }
        for _ in 0..3 {
            let mut grew = false;
            for block in &func.blocks {
                for op in &block.plain_ops {
                    if let (Some(res), OpKind::Move(src)) = (op.result, &op.kind) {
                        if let Some(&owner) = payload_owner.get(src) {
                            if !payload_owner.contains_key(&res) {
                                payload_owner.insert(res, owner);
                                grew = true;
                            }
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                op.kind.for_each_use(|v| {
                    let Some(&owner) = payload_owner.get(&v) else {
                        return;
                    };
                    if constraints.escaped[owner] {
                        return;
                    }
                    let virtualizable_use = match &op.kind {
                        OpKind::Field { base, .. }
                        | OpKind::SetField { base, .. }
                        | OpKind::Discriminant(base)
                        | OpKind::SetDiscriminant { base, .. }
                            if *base == v =>
                        {
                            true
                        }
                        OpKind::Move(src) | OpKind::Copy(src) if *src == v => true,
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            ..
                        } if *r == v => true,
                        OpKind::Drop {
                            root: Root::Value(r),
                            glue: DropGlue::None,
                            ..
                        } if *r == v => true,
                        _ => false,
                    };
                    if !virtualizable_use {
                        constraints.seed_node(owner);
                    }
                });
            }
            match &block.term {
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                    if let Some(&owner) = payload_owner.get(v) {
                        constraints.seed_node(owner);
                    }
                }
                RTerm::Invoke { op, .. } => {
                    op.kind.for_each_use(|v| {
                        if let Some(&owner) = payload_owner.get(&v) {
                            constraints.seed_node(owner);
                        }
                    });
                }
                _ => {}
            }
            for (target, args) in block.term.edges() {
                let params = &func.blocks[target].params;
                for (pos, &arg) in args.iter().enumerate() {
                    let Some(&owner) = payload_owner.get(&arg) else {
                        continue;
                    };
                    let ok = params.get(pos).is_some_and(|&p| {
                        func.values[p].ty == func.values[arg].ty
                            && could_be_pea_type(table, func.values[p].ty)
                    });
                    if !ok {
                        constraints.seed_node(owner);
                    }
                }
            }
        }
    }

    fn add_param_and_copy_implications(
        &mut self,
        func: &Func,
        table: &TypeTable,
        cfg: &Cfg,
        incoming: &IndexVec<RBlockId, Vec<(RBlockId, &[ValueId])>>,
        constraints: &mut EscapeConstraints,
    ) {
        // A parameter follows its incoming arguments into escape, never the reverse: an escaped
        // argument has no field state for an edge to pass on, but a virtual argument reaching a
        // parameter that is real — escaped for reasons of its own, of another shape, or not a
        // node at all — is *materialized on that edge* by the rewrite instead of escaping
        // everywhere. A parameter whose incoming values disagree in shape can only be a real
        // object, so it is seeded; its virtual arguments stay virtual.
        //
        // Exception: a small non-mutated loop-header parameter receiving real/escaped values on
        // non-`Invoke` preheader edge(s) and same-shape virtual nodes on backedge(s) unpacks its
        // preheader incoming values via `OpKind::Field` into scalar loop-carried parameters.
        if !incoming.is_empty() {
            for (block_id, block) in func.blocks.iter_enumerated() {
                if block.params.is_empty() || incoming[block_id].is_empty() {
                    continue;
                }
                for (position, param) in block.params.iter().enumerate() {
                    let param_node = self.node_of(*param);
                    let unpack_header = param_node.is_some_and(|p| {
                        self.can_unpack_loop_header_param(
                            func,
                            table,
                            cfg,
                            block_id,
                            position,
                            p,
                            &incoming[block_id],
                        )
                    });
                    if unpack_header {
                        if let Some(p) = param_node {
                            self.unpackable_header_params[p] = true;
                        }
                    }
                    for &(pred, args) in &incoming[block_id] {
                        let arg_node = args.get(position).and_then(|arg| self.node_of(*arg));
                        match (param_node, arg_node) {
                            (Some(p), Some(a)) if self.same_shape(p, a) => {
                                let unpackable_preheader = unpack_header
                                    && !cfg.doms.dominates(block_id, pred)
                                    && !matches!(func.blocks[pred].term, RTerm::Invoke { .. });
                                if !unpackable_preheader {
                                    constraints.implications.push((a, p));
                                }
                                if self.nodes[a].enum_info().is_some() {
                                    constraints.implications.push((p, a));
                                }
                            }
                            (Some(p), _) => {
                                let unpackable_preheader = unpack_header
                                    && !cfg.doms.dominates(block_id, pred)
                                    && !matches!(func.blocks[pred].term, RTerm::Invoke { .. });
                                if !unpackable_preheader {
                                    constraints.seed_node(p);
                                }
                            }
                            (None, Some(a)) if self.nodes[a].enum_info().is_some() => {
                                constraints.seed_node(a);
                            }
                            (None, _) => {}
                        }
                    }
                }
            }
        }

        // A `CopyOf(source)` node splits a real `source` (either a non-node call result or a node
        // whose `from` escapes during solving) into baseline `Field(0..N)` reads. Only allow
        // reading from a real `source` when `func` actually accesses a field of that node;
        // otherwise leave `OpKind::Copy(source)` intact so we neither fabricate redundant
        // `Field(0..N)` + `Aggregate` splits nor break opaque native carriers (e.g. native
        // collection iterators) whose runtime fields differ from baseline Rust structs.
        let has_copy_of = self
            .nodes
            .iter()
            .any(|node| matches!(node.origin, NodeOrigin::CopyOf(_)));
        let node_has_field_access = if has_copy_of {
            let n_nodes = self.nodes.len();
            let mut flags = vec![false; n_nodes];
            let mut rev_edges: Vec<Vec<NodeId>> = vec![Vec::new(); n_nodes];
            for block in &func.blocks {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Field { base, .. } | OpKind::SetField { base, .. } => {
                            if let Some(n) = self.node_of(*base) {
                                flags[n] = true;
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(v),
                            path,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(v),
                            path,
                            ..
                        } if path.iter().any(|p| {
                            matches!(
                                p,
                                Proj::Field { .. }
                                    | Proj::Index(_)
                                    | Proj::ConstantIndex { .. }
                                    | Proj::Downcast { .. }
                            )
                        }) =>
                        {
                            if let Some(n) = self.node_of(*v) {
                                flags[n] = true;
                            } else if let Some(vw) = self.view_of(*v) {
                                flags[vw.node()] = true;
                            }
                        }
                        OpKind::StoreThrough { ptr, v } => {
                            if let (Some(ViewTarget::Whole(dst)), Some(src)) =
                                (self.view_of(*ptr), self.node_of(*v))
                            {
                                if self.same_shape(dst, src) {
                                    rev_edges[dst].push(src);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            // Propagate field-access demand backward across same-shape BlockParam, CopyOf,
            // DerefEnum, and whole-object StoreThrough edges so a loop-backedge copy like
            // `v72 = Copy(v71); Goto bb1([v72, ...])` inherits field accesses performed on `bb1`'s
            // loop-header parameter `v10`.
            if !incoming.is_empty() {
                for (block_id, block) in func.blocks.iter_enumerated() {
                    if block.params.is_empty() || incoming[block_id].is_empty() {
                        continue;
                    }
                    for (position, param) in block.params.iter().enumerate() {
                        let Some(p) = self.node_of(*param) else {
                            continue;
                        };
                        for &(_, args) in &incoming[block_id] {
                            if let Some(a) = args.get(position).and_then(|arg| self.node_of(*arg)) {
                                if self.same_shape(p, a) {
                                    rev_edges[p].push(a);
                                }
                            }
                        }
                    }
                }
            }
            for (id, node) in self.nodes.iter().enumerate() {
                match node.origin {
                    NodeOrigin::CopyOf(source) => {
                        if let Some(from) = self.node_of(source) {
                            rev_edges[id].push(from);
                        }
                    }
                    NodeOrigin::DerefEnum(src) => {
                        rev_edges[id].push(src);
                    }
                    NodeOrigin::Direct | NodeOrigin::SyntheticDefault => {}
                }
            }
            let mut work: Vec<NodeId> = (0..n_nodes).filter(|&n| flags[n]).collect();
            while let Some(dst) = work.pop() {
                for &src in &rev_edges[dst] {
                    if !flags[src] {
                        flags[src] = true;
                        work.push(src);
                    }
                }
            }
            flags
        } else {
            Vec::new()
        };

        // A copy of an object that escaped reads its fields back out, which needs `Field` to name
        // them; a copy that escapes itself needs the original to still exist.
        for (id, node) in self.nodes.iter().enumerate() {
            match node.origin {
                NodeOrigin::Direct | NodeOrigin::SyntheticDefault => {}
                NodeOrigin::DerefEnum(src) => {
                    let has_mutated_nested = self.nested.get(src).is_some_and(|children| {
                        children.iter().any(|&(_, grand)| {
                            self.is_node_mutated(grand)
                                || !self.nested.get(grand).is_none_or(Vec::is_empty)
                        })
                    });
                    let scalar_only_snapshot = has_mutated_nested
                        && self.deref_enum_reads_only_scalar_slots(func, table, id, src);
                    if (has_mutated_nested && !scalar_only_snapshot)
                        || node.slots().iter().any(|field| table.needs_clone(field.ty))
                    {
                        constraints.seed_node(id);
                        constraints.seed_node(src);
                    } else {
                        constraints.implications.push((id, src));
                        constraints.implications.push((src, id));
                    }
                }
                NodeOrigin::CopyOf(source) => {
                    // Sharing the field values is a duplicate only when no field is an object of its own.
                    let Some(from) = self.node_of(source) else {
                        if !node_has_field_access[id] {
                            constraints.seed_node(id);
                        }
                        continue;
                    };
                    if table
                        .get(node.shape.ty)
                        .is_some_and(|d| d.layout.needs_drop())
                        || node.slots().iter().any(|field| table.needs_clone(field.ty))
                    {
                        constraints.seed_node(id);
                        constraints.seed_node(from);
                        continue;
                    }
                    constraints.implications.push((id, from));
                    // A copy fixes its variant at the copy site. An object the copy reads its fields back
                    // out of can be *given another variant* behind its back — `*r = None`, a `&mut` call,
                    // `mem::replace` — and the copy would then read the old variant's fields off the new
                    // object. Only a shape with one variant is safe to copy out of a real object, and
                    // only when `func` actually accesses a field of `id` (otherwise reading `Field(0..N)`
                    // out of an escaped `from` fabricates redundant field splits and breaks opaque native
                    // carriers such as native collection iterators whose runtime fields differ from
                    // baseline Rust structs).
                    let can_read_from_real = node_has_field_access[id]
                        && match &node.layout {
                            NodeLayout::Single { variant, fields } => {
                                candidates::field_reads_resolve(
                                    table,
                                    node.shape.ty,
                                    *variant,
                                    fields.len(),
                                ) && table.variant_count(node.shape.ty) <= 1
                            }
                            NodeLayout::MultiEnum(_) => false,
                        };
                    if !can_read_from_real {
                        constraints.implications.push((from, id));
                    }
                }
            }
        }
    }

    /// Strictly verifies that a `NodeOrigin::DerefEnum(src)` snapshot `id` ONLY reads non-nested
    /// `!needs_clone` scalar slots of `src` (such as `Discriminant(d)` on `Fuse<Map<...>>`) and
    /// never reads any nested child slot, escapes, mutates, or crosses a block edge — ensuring
    /// post-`Deref` mutations to nested children of `src` can never be observed through `id`.
    fn deref_enum_reads_only_scalar_slots(
        &self,
        func: &Func,
        table: &TypeTable,
        id: NodeId,
        src: NodeId,
    ) -> bool {
        if self.is_subtree_mutated(id) || self.mut_borrowed_nodes[id] {
            return false;
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                let mut uses_id = false;
                op.kind.for_each_use(|v| {
                    if self.node_of(v) == Some(id) {
                        uses_id = true;
                    }
                });
                if !uses_id {
                    continue;
                }
                let ok = match &op.kind {
                    OpKind::Discriminant(base) => self.node_of(*base) == Some(id),
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } if self.node_of(*base) == Some(id) => self.nodes[src]
                        .slot_of(*variant, *field)
                        .is_some_and(|slot| {
                            self.nested_get(src, slot as u32).is_none()
                                && self.nodes[src]
                                    .slots()
                                    .get(slot)
                                    .is_some_and(|s| !table.needs_clone(s.ty))
                        }),
                    OpKind::Move(v) if self.node_of(*v) == Some(id) => {
                        op.result.is_some_and(|r| self.node_of(r) == Some(id))
                    }
                    OpKind::Drop {
                        root: Root::Value(v),
                        path,
                        glue: DropGlue::None,
                    } if self.node_of(*v) == Some(id) && path.is_empty() => true,
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
            let mut term_uses_id = false;
            block.term.for_each_use(|v| {
                if self.node_of(v) == Some(id) {
                    term_uses_id = true;
                }
            });
            if term_uses_id {
                return false;
            }
        }
        true
    }

    fn refine_late_materializable_parents(
        &self,
        func: &Func,
        edges: &[Vec<NodeId>],
        constraints: &mut EscapeConstraints,
    ) {
        // If a virtual `parent` holding late-materializable children is itself a pure packaging
        // `Aggregate` passed into an escaped/real block parameter (e.g. `[a, b, c, d, e, f, g, h]`
        // handed to `IntoIter` right after SHA-512's 80-round loop), it is going to be
        // materialized on that edge anyway. Escaping `parent` directly keeps all its
        // `can_late_materialize` children virtual (materialized once at `parent`'s `Aggregate` in
        // `ops()`) instead of escaping them back into their defining loop.
        if !constraints.deferred_unpinned.is_empty() {
            let n_nodes = self.nodes.len();
            let mut is_candidate = vec![false; n_nodes];
            let mut any_candidate = false;
            for &(parent, _) in &constraints.deferred_unpinned {
                if !constraints.escaped[parent] {
                    is_candidate[parent] = true;
                    any_candidate = true;
                }
            }
            if any_candidate {
                let mut aggregate_defined = vec![false; n_nodes];
                let mut has_virtual_access = vec![false; n_nodes];
                for block in &func.blocks {
                    for op in block.all_ops() {
                        if let (Some(res), OpKind::Aggregate { .. }) = (op.result, &op.kind) {
                            if let Some(node) = self.node_of(res) {
                                if is_candidate[node] {
                                    aggregate_defined[node] = true;
                                }
                            }
                        }
                        match &op.kind {
                            OpKind::Field { base, .. }
                            | OpKind::SetField { base, .. }
                            | OpKind::Discriminant(base)
                            | OpKind::SetDiscriminant { base, .. }
                            | OpKind::Copy(base) => {
                                if let Some(node) = self.node_of(*base) {
                                    has_virtual_access[node] = true;
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(base),
                                ..
                            } => {
                                if let Some(node) = self.node_of(*base) {
                                    has_virtual_access[node] = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let mut edge_materialized = vec![false; n_nodes];
                for block in &func.blocks {
                    if let RTerm::Return(Some(ret_v)) = block.term {
                        if let Some(ret_node) = self.node_of(ret_v) {
                            if is_candidate[ret_node] {
                                edge_materialized[ret_node] = true;
                            }
                        }
                    }
                    for (target, args) in block.term.edges() {
                        let target_params = &func.blocks[target].params;
                        for (pos, arg) in args.iter().enumerate() {
                            let Some(arg_node) = self.node_of(*arg) else {
                                continue;
                            };
                            if !is_candidate[arg_node] {
                                continue;
                            }
                            let param_virtual_same = target_params
                                .get(pos)
                                .and_then(|p| self.node_of(*p))
                                .is_some_and(|p| {
                                    !constraints.escaped[p] && self.same_shape(arg_node, p)
                                });
                            if !param_virtual_same {
                                edge_materialized[arg_node] = true;
                            }
                        }
                    }
                }
                for parent in 0..n_nodes {
                    if is_candidate[parent]
                        && aggregate_defined[parent]
                        && edge_materialized[parent]
                        && !has_virtual_access[parent]
                    {
                        constraints.seed_node(parent);
                    }
                }
                constraints.close_worklist(edges);
            }
        }
        // Any late-materializable child nested inside an unpinned field of a *virtual* parent must
        // still escape so the parent's merge/loop-header state carries a plain value rather than
        // `FieldVal::Node`. Escaped parents materialize the child directly in `ops()`.
        let deferred = std::mem::take(&mut constraints.deferred_unpinned);
        for (parent, child) in deferred {
            if !constraints.escaped[parent] {
                constraints.seed_node(child);
            }
        }
        constraints.close_worklist(edges);
    }

    /// Marks whatever `v` names — a node or a view's node — as needing a real object.
    #[inline]
    fn seed(&self, constraints: &mut EscapeConstraints, v: ValueId) {
        if let Some(node) = self.node_of(v) {
            constraints.seed_node(node);
        }
        if let Some(view) = self.view_of(v) {
            constraints.seed_node(view.node());
        }
    }

    fn same_shape(&self, a: NodeId, b: NodeId) -> bool {
        let (a, b) = (&self.nodes[a], &self.nodes[b]);
        a.shape == b.shape && a.layout == b.layout
    }

    /// The operands of `kind` a node or a view may sit in without escaping.
    ///
    /// Anything not listed here escapes, which is the point: a use this pass has never heard of
    /// falls through to the default arm and the object stays an object.
    #[expect(
        clippy::too_many_arguments,
        reason = "PEA allowed-use audit needs op location, CFG, loop depths, and type table"
    )]
    fn allowed_uses(
        &self,
        op: &Op,
        (bb, is_plain): (RBlockId, bool),
        func: &Func,
        table: &TypeTable,
        cfg: &Cfg,
        loop_headers: &[RBlockId],
        loop_depths: &IndexVec<RBlockId, u32>,
    ) -> AllowedUses {
        let shape_of = |v| Shape::of(func, v);
        // A virtual field has one physical shape. Unsupported reads or writes leave the object
        // materialized; they cannot relabel its saved field values or introduce an implicit
        // conversion when a merge or copy reconstructs it.
        let field_ok = |base: ValueId, variant: &Option<u32>, field: u32, shape: Shape| -> bool {
            let Some(id) = self.node_of(base) else {
                return false;
            };
            let node = &self.nodes[id];
            let Some(slot) = node.slot_of(*variant, field) else {
                return false;
            };
            let v = match &node.layout {
                NodeLayout::MultiEnum(_) => variant.unwrap_or(0),
                NodeLayout::Single { variant: own, .. } => *own,
            };
            node.slots().get(slot) == Some(&shape)
                && candidates::field_reads_resolve(
                    table,
                    node.shape.ty,
                    v,
                    node.variant_arity(*variant),
                )
        };
        match &op.kind {
            OpKind::Copy(v) | OpKind::Move(v) => AllowedUses::single(
                *v,
                op.result
                    .is_some_and(|result| shape_of(result) == shape_of(*v)),
            ),
            OpKind::Discriminant(v) => AllowedUses::single(
                *v,
                self.node_of(*v).is_some_and(|id| {
                    op.result.is_some_and(|result| {
                        let shape = shape_of(result);
                        shape.carrier == Carrier::Baseline
                            && (self.nodes[id].enum_info().is_none()
                                || table.int_info(shape.ty).is_some())
                    })
                }),
            ),
            OpKind::SetDiscriminant { base, variant } => AllowedUses::single(
                *base,
                op.result.is_none()
                    && self.node_of(*base).is_some_and(|id| {
                        self.nodes[id]
                            .enum_info()
                            .is_some_and(|info| (*variant as usize) < info.variants.len())
                    }),
            ),
            OpKind::Field {
                base,
                variant,
                field,
            } => AllowedUses::single(
                *base,
                op.result
                    .is_some_and(|result| field_ok(*base, variant, *field, shape_of(result))),
            ),
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => {
                if !field_ok(*base, variant, *field, shape_of(*v)) {
                    AllowedUses::None
                } else if let Some((node, slot)) = self
                    .node_of(*base)
                    .and_then(|n| self.nodes[n].slot_of(*variant, *field).map(|s| (n, s)))
                {
                    if let Some(target_child) = self.nested_get(node, slot as u32) {
                        if self
                            .fieldless_store_variant(func, target_child, *v)
                            .is_some()
                        {
                            if self.node_of(*v).is_some() {
                                AllowedUses::Two(*base, *v)
                            } else {
                                AllowedUses::One(*base)
                            }
                        } else if let Some(src_node) = self.node_of(*v) {
                            if self.can_store_nested_whole_enum(target_child, src_node, table)
                                || (self.same_shape(target_child, src_node)
                                    && !self.nodes[src_node]
                                        .slots()
                                        .iter()
                                        .any(|f| table.needs_clone(f.ty)))
                            {
                                AllowedUses::Two(*base, *v)
                            } else {
                                AllowedUses::None
                            }
                        } else if self.can_store_whole_value(target_child, *v, func, table) {
                            AllowedUses::One(*base)
                        } else {
                            AllowedUses::None
                        }
                    } else {
                        AllowedUses::One(*base)
                    }
                } else {
                    AllowedUses::None
                }
            }
            // A view was recorded during discovery exactly when its shape is one this pass
            // follows, so a recorded result is the whole condition.
            OpKind::BorrowView {
                root: Root::Value(root),
                ..
            } => AllowedUses::single(
                *root,
                op.result
                    .is_some_and(|result| self.view_of(result).is_some()),
            ),
            OpKind::Deref(pointer) => AllowedUses::single(
                *pointer,
                match (self.view_of(*pointer), op.result) {
                    // Through a whole-object view the result is the object itself.
                    (Some(ViewTarget::Whole(node)), Some(result)) => {
                        self.nodes[node].shape == shape_of(result)
                    }
                    (Some(ViewTarget::Field { node, field }), Some(result)) => {
                        self.nodes[node].slots().get(field as usize) == Some(&shape_of(result))
                    }
                    _ => false,
                },
            ),
            OpKind::StoreThrough { ptr, v } => match self.view_of(*ptr) {
                Some(ViewTarget::Field { node, field }) => {
                    let field_shape = self.nodes[node].slots().get(field as usize);
                    let ok = field_shape == Some(&shape_of(*v))
                        && field_shape.is_some_and(|s| !table.is_indirect(s.ty));
                    AllowedUses::single(*ptr, ok)
                }
                Some(ViewTarget::Whole(target_node)) => {
                    if self
                        .fieldless_store_variant(func, target_node, *v)
                        .is_some()
                    {
                        if self.node_of(*v).is_some() {
                            AllowedUses::Two(*ptr, *v)
                        } else {
                            AllowedUses::One(*ptr)
                        }
                    } else if let Some(src_node) = self.node_of(*v) {
                        if self.can_store_nested_whole_enum(target_node, src_node, table)
                            || (self.same_shape(target_node, src_node)
                                && !self.nodes[src_node]
                                    .slots()
                                    .iter()
                                    .any(|field| table.needs_clone(field.ty)))
                        {
                            AllowedUses::Two(*ptr, *v)
                        } else {
                            AllowedUses::None
                        }
                    } else if self.can_store_whole_value(target_node, *v, func, table) {
                        AllowedUses::One(*ptr)
                    } else {
                        AllowedUses::None
                    }
                }
                None => AllowedUses::None,
            },
            // A node in another node's field: the outer object holding it is what decides.
            // If the outer `Aggregate` is not a tracked node (e.g. a `[Word; 8]` array built
            // after an 80-round loop), an immutable scalar `Copy` struct can be materialized
            // right at this aggregate site without escaping its defining loop.
            OpKind::Aggregate {
                variant, fields, ..
            } => {
                let mut out = AllowedUses::None;
                let push_allowed = |out: &mut AllowedUses, v: ValueId| match out {
                    AllowedUses::None => *out = AllowedUses::One(v),
                    AllowedUses::One(a) => *out = AllowedUses::Two(*a, v),
                    AllowedUses::Two(a, b) => *out = AllowedUses::Many(vec![*a, *b, v]),
                    AllowedUses::Many(list) => list.push(v),
                };
                match op.result.and_then(|r| self.node_of(r)) {
                    Some(parent) => {
                        for (index, v) in fields.iter().enumerate() {
                            // `None == None` would let a *view* sit here unnoticed, and the
                            // rewrite has no value to put in its place.
                            if let Some(slot) =
                                self.nodes[parent].slot_of(Some(*variant), index as u32)
                            {
                                if matches!(
                                    self.nested_get(parent, slot as u32),
                                    Some(child) if self.node_of(*v) == Some(child)
                                ) {
                                    push_allowed(&mut out, *v);
                                }
                            }
                        }
                    }
                    None => {
                        for &v in fields {
                            if self
                                .node_of(v)
                                .is_some_and(|child| self.can_late_materialize(child, table))
                            {
                                push_allowed(&mut out, v);
                            }
                        }
                    }
                }
                out
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype,
                v,
                ..
            } => AllowedUses::single(
                *v,
                op.result
                    .is_some_and(|result| self.view_of(result).is_some()),
            ),
            // `[u8; N]` to `uN`: the bytes are consumed one at a time, so the array never exists.
            OpKind::Cast {
                kind: CastKind::Transmute,
                v,
                to,
                ..
            } => AllowedUses::single(
                *v,
                self.node_of(*v).is_some_and(|node| {
                    op.result
                        .is_some_and(|result| shape_of(result) == Shape::baseline(*to))
                        && candidates::byte_array_transmute(table, self.nodes[node].shape.ty, *to)
                            .is_some()
                }),
            ),
            OpKind::Call { args, .. } if is_plain => {
                let mut out = AllowedUses::None;
                for &v in args {
                    if self.node_of(v).is_some_and(|child| {
                        self.can_late_materialize_at_call(
                            child,
                            bb,
                            table,
                            cfg,
                            loop_headers,
                            loop_depths,
                        )
                    }) {
                        match &mut out {
                            AllowedUses::None => out = AllowedUses::One(v),
                            AllowedUses::One(a) => out = AllowedUses::Two(*a, v),
                            AllowedUses::Two(a, b) => out = AllowedUses::Many(vec![*a, *b, v]),
                            AllowedUses::Many(list) => list.push(v),
                        }
                    }
                }
                out
            }
            OpKind::Drop {
                root: Root::Value(v),
                path,
                glue: DropGlue::None,
            } if path.is_empty() && self.node_of(*v).is_some() => AllowedUses::One(*v),
            _ => AllowedUses::None,
        }
    }
}

fn collect_loop_headers(func: &Func, doms: &crate::jir::repr::Dominators) -> Vec<RBlockId> {
    let mut is_header: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, func.blocks.len());
    let mut headers: Vec<RBlockId> = Vec::new();
    for (block_id, succs) in doms.succs.iter_enumerated() {
        for &target in succs {
            if doms.dominates(target, block_id) && !is_header[target] {
                is_header[target] = true;
                headers.push(target);
            }
        }
    }
    headers
}

/// Computes each block's natural-loop nesting depth across `loop_headers`.
fn compute_loop_depths(
    func: &Func,
    cfg: &Cfg,
    loop_headers: &[RBlockId],
) -> IndexVec<RBlockId, u32> {
    let n = func.blocks.len();
    let mut depths: IndexVec<RBlockId, u32> = IndexVec::from_elem(0, n);
    if loop_headers.is_empty() {
        return depths;
    }
    let mut in_loop: BitSet<RBlockId> = BitSet::with_capacity(n);
    let mut stack: Vec<RBlockId> = Vec::new();
    for &header in loop_headers {
        in_loop.clear();
        stack.clear();
        in_loop.insert(header);
        for pred in cfg.reachable_preds(header) {
            if cfg.doms.dominates(header, pred) && in_loop.insert(pred) {
                stack.push(pred);
            }
        }
        while let Some(bb) = stack.pop() {
            for pred in cfg.reachable_preds(bb) {
                if in_loop.insert(pred) {
                    stack.push(pred);
                }
            }
        }
        for bb in in_loop.iter() {
            depths[bb] = depths[bb].saturating_add(1);
        }
    }
    depths
}

/// Consumes one leading projection step (`Field`, `[Downcast, Field]`, or constant array
/// `ConstantIndex`/`Index`) on `node`, returning `(slot_index, remaining_path)`.
fn step_node_proj<'p>(
    node: &Node,
    path: &'p [Proj],
    table: &TypeTable,
    const_uints: &LookupMap<ValueId, u64>,
) -> Option<(usize, &'p [Proj])> {
    match path {
        [Proj::Field { field, .. }, tail @ ..] => match &node.layout {
            NodeLayout::MultiEnum(_) => node.slot_of(None, *field).map(|slot| (slot, tail)),
            NodeLayout::Single { variant: 0, fields } if (*field as usize) < fields.len() => {
                Some((*field as usize, tail))
            }
            NodeLayout::Single { .. } => None,
        },
        [Proj::Downcast { variant: k }, Proj::Field { field, .. }, tail @ ..] => {
            match &node.layout {
                NodeLayout::MultiEnum(_) => node.slot_of(Some(*k), *field).map(|slot| (slot, tail)),
                NodeLayout::Single { variant, fields }
                    if *k == *variant && (*field as usize) < fields.len() =>
                {
                    Some((*field as usize, tail))
                }
                NodeLayout::Single { .. } => None,
            }
        }
        [Proj::ConstantIndex {
            offset, from_end, ..
        }, tail @ ..] => {
            let NodeLayout::Single { variant: 0, fields } = &node.layout else {
                return None;
            };
            let Some(TypeKind::Array { length, .. }) =
                peeled_desc(table, node.shape.ty).map(|d| &d.kind)
            else {
                return None;
            };
            let idx = if *from_end {
                if *offset == 0 {
                    return None;
                }
                length.checked_sub(*offset)?
            } else {
                *offset
            };
            if idx < *length && (idx as usize) < fields.len() {
                Some((idx as usize, tail))
            } else {
                None
            }
        }
        [Proj::Index(idx_val), tail @ ..] => {
            let NodeLayout::Single { variant: 0, fields } = &node.layout else {
                return None;
            };
            let Some(TypeKind::Array { length, .. }) =
                peeled_desc(table, node.shape.ty).map(|d| &d.kind)
            else {
                return None;
            };
            let &idx = const_uints.get(idx_val)?;
            if idx < *length && (idx as usize) < fields.len() {
                Some((idx as usize, tail))
            } else {
                None
            }
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// The rewrite
// ---------------------------------------------------------------------------------------------

/// The whole rewrite. `None` means the function was in a shape the rewrite does not model, and the
/// caller keeps the original.
fn rewrite(func: &Func, table: &TypeTable, analysis: &Analysis, cfg: &Cfg) -> Option<(Func, u32)> {
    let mut virt_idx = vec![u32::MAX; analysis.nodes.len()];
    let mut n_virt = 0u32;
    let mut track_constants = false;
    for (node_id, node) in analysis.nodes.iter().enumerate() {
        if !analysis.is_escaped(node_id) {
            virt_idx[node_id] = n_virt;
            n_virt += 1;
            if !track_constants
                && (node.enum_info().is_some()
                    || matches!(
                        table.get(table.peeled(node.shape.ty)).map(|d| &d.kind),
                        Some(TypeKind::Array { .. })
                    ))
            {
                track_constants = true;
            }
        }
    }
    let invoke_ops: IndexVec<RBlockId, Option<InvokeOp>> = if func.has_invoke() {
        IndexVec::from_elem(None, func.blocks.len())
    } else {
        IndexVec::new()
    };
    let mut rewriter = Rewriter {
        old: func,
        table,
        analysis,
        cfg,
        virt_idx,
        n_virt: n_virt as usize,
        track_constants,
        builder: FuncBuilder::new(func.item, func.sig.clone()),
        map: IndexVec::from_elem(None, func.values.len()),
        carriers: IndexVec::new(),
        exit: IndexVec::from_elem(Vec::new(), func.blocks.len()),
        merged: IndexVec::from_elem(Vec::new(), func.blocks.len()),
        live_in: live_nodes(func, analysis, cfg),
        constants: LookupMap::new(),
        materialized: LookupMap::new(),
        unpacked: LookupMap::new(),
        unpacked_header_field_params: BTreeSet::new(),
        enum_payload_slot_params: BTreeSet::new(),
        dummy_enum_consts: LookupSet::new(),
        invoke_ops,
        params_added: 0,
    };
    rewriter.run()?;
    let mut built = rewriter.builder.finish();
    for (val_id, &carrier) in rewriter.carriers.iter_enumerated() {
        if carrier != Carrier::Baseline {
            built.values[val_id].carrier = carrier;
        }
    }
    // Eliminating a projection may alias an existing field, but cannot relabel it. Newly
    // generated fields already have their reconstruction shape, independently of their readers.
    for (old, new) in rewriter.map.iter_enumerated() {
        if let Some(new) = *new {
            if Shape::of(func, old) != Shape::of(&built, new) {
                return None;
            }
        }
    }
    if (!rewriter.unpacked_header_field_params.is_empty()
        || !rewriter.enum_payload_slot_params.is_empty())
        && collapse_invariant_unpacked_params(
            &mut built,
            &rewriter.unpacked_header_field_params,
            &rewriter.enum_payload_slot_params,
            &rewriter.dummy_enum_consts,
        )
    {
        crate::opt::dce::cleanup::compact_values(&mut built);
    }
    let input_policy = func
        .values
        .iter()
        .fold(CarrierPolicy::BASELINE, |policy, def| {
            policy.with(def.carrier)
        });
    built.verify_carriers(table, input_policy).ok()?;
    Some((built, rewriter.params_added))
}

/// Collapses:
/// 1. loop-invariant field parameters introduced by loop-header real-argument unpacking (where
///    every incoming edge passes either `param` itself or the exact same strictly-dominating
///    preheader value `v`, such as `schema: &Schema` in `ContentMatch`), and
/// 2. `MultiEnum` payload slot parameters where every incoming edge passes either `param`, a
///    PEA-synthesized inactive-variant dummy constant (`dummy_enum_consts`), or the exact same
///    strictly-dominating non-mutated value `v` (e.g. `Option<&T>` merges in slice-iterator loops
///    such as `if x == None { None } else { Some(slot_ptr) }`), collapsing straight to `v`.
///
/// Running immediately after rewrite lets `opt::licm` and `slice_sink` see the unmerged value in
/// the same round without waiting for `dce`.
fn collapse_invariant_unpacked_params(
    func: &mut Func,
    unpacked_params: &BTreeSet<(RBlockId, ValueId)>,
    enum_payload_params: &BTreeSet<(RBlockId, ValueId)>,
    dummy_enum_consts: &LookupSet<ValueId>,
) -> bool {
    if unpacked_params.is_empty() && enum_payload_params.is_empty() {
        return false;
    }
    let cfg = Cfg::of(func);
    let mut def_block: IndexVec<ValueId, Option<RBlockId>> =
        IndexVec::from_elem(None, func.values.len());
    let mut moved: BitSet<ValueId> = BitSet::with_capacity(func.values.len());
    let mut mutated: BitSet<ValueId> = BitSet::with_capacity(func.values.len());
    for (bb, block) in func.blocks.iter_enumerated() {
        for &p in &block.params {
            def_block[p] = Some(bb);
        }
        for op in block.all_ops() {
            if let Some(res) = op.result {
                def_block[res] = Some(bb);
            }
            if let Some(m) = op.kind.moved() {
                moved.insert(m);
            }
            match &op.kind {
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    mutated.insert(*base);
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    ..
                } => {
                    mutated.insert(*v);
                }
                _ => {}
            }
        }
    }

    let mut target_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    for &(bb, _) in unpacked_params.iter().chain(enum_payload_params.iter()) {
        target_blocks.insert(bb);
    }

    let mut any_changed = false;
    for _ in 0..3 {
        let mut removals: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
        let mut replacements: Vec<(ValueId, ValueId)> = Vec::new();

        for &bb in &target_blocks {
            let mut incoming: Vec<Vec<ValueId>> = Vec::new();
            for block in &func.blocks {
                for (target, args) in block.term.edges() {
                    if target == bb {
                        incoming.push(args.to_vec());
                    }
                }
            }
            if incoming.is_empty() {
                continue;
            }
            for (pos, &param) in func.blocks[bb].params.iter().enumerate() {
                let is_unpacked = unpacked_params.contains(&(bb, param));
                let is_enum_payload = enum_payload_params.contains(&(bb, param));
                if (!is_unpacked && !is_enum_payload) || moved.contains(param) {
                    continue;
                }
                let mut single: Option<ValueId> = None;
                let mut ok = true;
                for args in &incoming {
                    let Some(&arg) = args.get(pos) else {
                        ok = false;
                        break;
                    };
                    if arg == param || (is_enum_payload && dummy_enum_consts.contains(&arg)) {
                        continue;
                    }
                    match single {
                        None => single = Some(arg),
                        Some(prev) if prev == arg => {}
                        Some(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                let Some(val) = single else {
                    continue;
                };
                if val == param
                    || moved.contains(val)
                    || (is_enum_payload && (mutated.contains(val) || mutated.contains(param)))
                    || func.values[val].ty != func.values[param].ty
                    || func.values[val].carrier != func.values[param].carrier
                {
                    continue;
                }
                let Some(val_bb) = def_block[val] else {
                    continue;
                };
                if val_bb == bb || !cfg.doms.dominates(val_bb, bb) {
                    continue;
                }
                replacements.push((param, val));
                removals.entry(bb).or_default().push(pos);
            }
        }

        if replacements.is_empty() {
            break;
        }
        any_changed = true;
        substitute_dense(func, &replacements);
        for (bb, mut positions) in removals {
            positions.sort_unstable();
            positions.dedup();
            for &pos in positions.iter().rev() {
                func.blocks[bb].params.remove(pos);
            }
            for block in &mut func.blocks {
                block.term.for_each_target_mut(|target| {
                    if target.block == bb {
                        for &pos in positions.iter().rev() {
                            if pos < target.args.len() {
                                target.args.remove(pos);
                            }
                        }
                    }
                });
            }
        }
    }
    any_changed
}

/// Backward node liveness over `active` nodes: `live_in[b]` contains every `node ∈ active`
/// defined outside `b` that is used (directly, via a tracked view, or via a nested parent) in `b`
/// or in a block reachable from `b`.
fn backward_node_liveness(
    func: &Func,
    analysis: &Analysis,
    cfg: &Cfg,
    active: &[bool],
) -> NodeBitMatrix {
    let blocks = func.blocks.len();
    let n_nodes = analysis.nodes.len();
    let mut live_in = NodeBitMatrix::new(blocks, n_nodes);
    let words = live_in.words;
    if words == 0 {
        return live_in;
    }
    let has_nested = analysis.has_nested;
    let nested_children: Vec<Vec<NodeId>> = if has_nested {
        let mut children = vec![Vec::new(); n_nodes];
        for (parent, _, child) in analysis.iter_nested() {
            if active[child] {
                children[parent].push(child);
            }
        }
        children
    } else {
        Vec::new()
    };
    let mut used = NodeBitMatrix::new(blocks, n_nodes);
    let mut defined = NodeBitMatrix::new(blocks, n_nodes);
    for (node, &is_active) in active.iter().enumerate() {
        if is_active {
            let def_bb = analysis.nodes[node].block;
            if func.blocks.get(def_bb).is_some() {
                defined.insert(def_bb, node);
            }
        }
    }
    let mut work: Vec<NodeId> = Vec::new();
    for &id in &cfg.doms.rpo {
        let block = &func.blocks[id];
        work.clear();
        let mut record = |v: ValueId| {
            if let Some(n) = analysis.node_of(v) {
                if active[n] && used.insert(id, n) && has_nested {
                    work.push(n);
                }
            }
            if let Some(view) = analysis.view_of(v) {
                let n = view.node();
                if active[n] && used.insert(id, n) && has_nested {
                    work.push(n);
                }
            }
        };
        for op in block.all_ops() {
            op.kind.for_each_use(&mut record);
        }
        block.term.for_each_use(record);
        // Close `used[id]` under nested children so any parent use keeps its nested children live.
        if has_nested {
            while let Some(parent) = work.pop() {
                for &child in &nested_children[parent] {
                    if used.insert(id, child) {
                        work.push(child);
                    }
                }
            }
        }
    }
    loop {
        let mut changed = false;
        for &id in cfg.doms.rpo.iter().rev() {
            let row = live_in.row_start(id);
            let succs = &cfg.doms.succs[id];
            for w in 0..words {
                let mut next = used.bits[row + w];
                for &succ in succs {
                    next |= live_in.bits[live_in.row_start(succ) + w];
                }
                next &= !defined.bits[row + w];
                let slot = &mut live_in.bits[row + w];
                if *slot != next {
                    *slot = next;
                    changed = true;
                }
            }
        }
        if !changed {
            return live_in;
        }
    }
}

/// The live-node dataflow: which virtual nodes have field values on entry to each block.
///
/// Intersects strict forward dominance ("created in a block that strictly dominates this one")
/// with backward liveness ("reachable from this block to an actual use"), so dead virtual nodes
/// never acquire superfluous merge/unwind block parameters.
fn live_nodes(func: &Func, analysis: &Analysis, cfg: &Cfg) -> IndexVec<RBlockId, Vec<NodeId>> {
    let blocks = func.blocks.len();
    let n_nodes = analysis.nodes.len();
    let mut result: IndexVec<RBlockId, Vec<NodeId>> = IndexVec::from_elem(Vec::new(), blocks);
    if n_nodes == 0 {
        return result;
    }
    let can_reuse_invoke_bwd = analysis.invoke_bwd_live.is_some()
        && !analysis
            .iter_nested()
            .any(|(parent, _, child)| analysis.is_escaped(parent) && !analysis.is_escaped(child));
    let owned_bwd;
    let bwd = if can_reuse_invoke_bwd {
        analysis
            .invoke_bwd_live
            .as_ref()
            .expect("checked invoke_bwd_live is_some")
    } else {
        let active: Vec<bool> = (0..n_nodes).map(|n| !analysis.is_escaped(n)).collect();
        owned_bwd = backward_node_liveness(func, analysis, cfg, &active);
        &owned_bwd
    };
    for &id in &cfg.doms.rpo {
        if id.0 == 0 {
            continue;
        }
        for node in bwd.iter_block(id) {
            if analysis.is_escaped(node) {
                continue;
            }
            let def_block = analysis.nodes[node].block;
            if def_block != id && cfg.doms.dominates(def_block, id) {
                result[id].push(node);
            }
        }
    }
    result
}

struct Rewriter<'a> {
    old: &'a Func,
    table: &'a TypeTable,
    analysis: &'a Analysis,
    cfg: &'a Cfg,
    /// Dense virtual-node index `0..n_virt` for non-escaped nodes (`u32::MAX` if escaped).
    virt_idx: Vec<u32>,
    n_virt: usize,
    track_constants: bool,
    builder: FuncBuilder,
    /// Old value to new value, for every value that survives.
    map: IndexVec<ValueId, Option<ValueId>>,
    /// Lazily populated dense carrier table (empty when all values keep `Carrier::Baseline`).
    carriers: IndexVec<ValueId, Carrier>,
    /// Per block, the compact sorted `(virt_idx, field_values)` of every live node on exit.
    exit: IndexVec<RBlockId, ExitState>,
    /// Per block, the merged nodes that introduced field parameters and their passed field indices.
    merged: IndexVec<RBlockId, Vec<(NodeId, Vec<u32>)>>,
    live_in: IndexVec<RBlockId, Vec<NodeId>>,
    /// Lookup-only bit pattern of scalar constants emitted during rewrite (only populated when
    /// `track_constants` is true).
    constants: LookupMap<ValueId, u128>,
    /// Per predecessor block, the real object built for a virtual node one of its edges passes
    /// into a real parameter — one `Aggregate` per block however many edges share it (lookup-only).
    materialized: LookupMap<(RBlockId, NodeId), ValueId>,
    /// Per preheader block, the unpacked scalar `OpKind::Field` values read out of a real incoming
    /// struct/tuple value for an unpackable loop-header parameter (lookup-only).
    unpacked: LookupMap<(RBlockId, ValueId, Option<u32>), Vec<ValueId>>,
    /// `(header_bb, field_param)` pairs created for unpackable loop-header parameters so
    /// loop-invariant unpacked fields (e.g. `schema: &Schema`) collapse straight to their
    /// preheader value for LICM.
    unpacked_header_field_params: BTreeSet<(RBlockId, ValueId)>,
    /// `(block, payload_param)` pairs created for `MultiEnum` payload slots (`slot >= 1`), so
    /// merges receiving only inactive-variant dummy constants and a single dominating value
    /// collapse directly to that dominating value.
    enum_payload_slot_params: BTreeSet<(RBlockId, ValueId)>,
    /// Inactive-variant dummy constant values emitted by `define_enum_slots`.
    dummy_enum_consts: LookupSet<ValueId>,
    /// Remapped protected ops for `RTerm::Invoke` blocks, prepared during the RPO op walk so
    /// their result values are mapped before `normal` successors run.
    invoke_ops: IndexVec<RBlockId, Option<InvokeOp>>,
    params_added: u32,
}

/// One field of a live node: an ordinary value, or another node this one holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FieldVal {
    Value(ValueId),
    Node(NodeId),
}

impl FieldVal {
    /// The value this field is, when it is one. A nested node is not a value at all, so anything
    /// that needs one — a block argument, a `Deref` result — fails the rewrite instead.
    #[inline]
    fn value(self) -> Option<ValueId> {
        match self {
            FieldVal::Value(value) => Some(value),
            FieldVal::Node(_) => None,
        }
    }
}

/// Compact sorted `(virt_idx, field_values)` snapshot saved at block exit.
type ExitState = Vec<(u32, Vec<FieldVal>)>;

/// Reusable O(1)-indexed active field state for the block currently being rewritten.
struct ActiveState {
    slots: Vec<Option<Vec<FieldVal>>>,
    present: Vec<u32>,
}

impl ActiveState {
    fn new(n_virt: usize) -> Self {
        Self {
            slots: vec![None; n_virt],
            present: Vec::new(),
        }
    }

    #[inline]
    fn get(&self, vi: u32) -> Option<&[FieldVal]> {
        self.slots.get(vi as usize)?.as_deref()
    }

    #[inline]
    fn get_mut(&mut self, vi: u32) -> Option<&mut Vec<FieldVal>> {
        self.slots.get_mut(vi as usize)?.as_mut()
    }

    #[inline]
    fn insert(&mut self, vi: u32, values: Vec<FieldVal>) {
        let slot = &mut self.slots[vi as usize];
        if slot.is_none() {
            self.present.push(vi);
        }
        *slot = Some(values);
    }

    fn drain_to_exit(&mut self) -> ExitState {
        if self.present.is_empty() {
            return Vec::new();
        }
        if self.present.len() > 1 {
            self.present.sort_unstable();
        }
        let mut out = Vec::with_capacity(self.present.len());
        for vi in self.present.drain(..) {
            if let Some(vals) = self.slots[vi as usize].take() {
                out.push((vi, vals));
            }
        }
        out
    }
}

impl Rewriter<'_> {
    #[inline]
    fn exit_get(&self, bb: RBlockId, vi: u32) -> Option<&[FieldVal]> {
        let entries = &self.exit[bb];
        if entries.len() <= 8 {
            entries
                .iter()
                .find_map(|(k, v)| (*k == vi).then_some(v.as_slice()))
        } else {
            entries
                .binary_search_by_key(&vi, |(k, _)| *k)
                .ok()
                .map(|idx| entries[idx].1.as_slice())
        }
    }

    fn run(&mut self) -> Option<()> {
        let old = self.old;
        let cfg = self.cfg;
        for _ in 1..old.blocks.len() {
            self.builder.block();
        }
        for cell in &old.cells {
            if cell.preserve_identity {
                self.builder
                    .cell_preserving_identity(cell.ty, cell.boxed, cell.origin);
            } else {
                self.builder.cell(cell.ty, cell.boxed, cell.origin);
            }
        }
        for &param in &old.blocks[FuncBuilder::ENTRY].params {
            let def = old.values[param];
            let new = self.builder.param(def.ty, def.origin);
            self.retain(param, new);
        }
        let mut state = ActiveState::new(self.n_virt);
        let mut processed_buf: Vec<RBlockId> = Vec::new();
        for &id in &cfg.doms.rpo {
            self.enter(id, &mut state, &mut processed_buf)?;
            self.ops(id, &mut state)?;
            self.exit[id] = state.drain_to_exit();
        }
        // Terminators last: an edge needs the target's parameter layout, which is decided when
        // the target is walked, and a back edge's target is walked first.
        for &id in &cfg.doms.rpo {
            let term = self.term(id)?;
            self.builder.terminate(id, term);
        }
        Some(())
    }

    /// The block's parameters, and the field values every live node enters it with.
    fn enter(
        &mut self,
        id: RBlockId,
        state: &mut ActiveState,
        processed: &mut Vec<RBlockId>,
    ) -> Option<()> {
        if id.0 == 0 {
            return Some(());
        }
        let old = self.old;
        let analysis = self.analysis;
        let header = self.incoming_blocks(id, processed);
        for &param in &old.blocks[id].params {
            let def = old.values[param];
            match analysis.live_node(param) {
                Some(node) => {
                    let values = self.fresh_params(id, node, def.origin);
                    state.insert(self.virt_idx[node], values);
                }
                None if analysis.live_view(param).is_some() => {
                    // Tracked single-owner view parameter: derefs/stores/reborrows lower directly
                    // against the target virtual node's fields.
                }
                None => {
                    let new = self.builder.block_param(id, def.ty, def.origin);
                    self.retain(param, new);
                }
            }
        }
        if processed.is_empty() {
            return Some(());
        }
        let live_nodes = std::mem::take(&mut self.live_in[id]);
        for node in live_nodes {
            let vi = self.virt_idx[node];
            let arity = analysis.arity(node);
            if processed.len() == 1 && (!header || !analysis.is_node_mutated(node)) {
                let pred_vals = self.exit_get(processed[0], vi)?;
                if pred_vals.len() < arity {
                    return None;
                }
                state.insert(vi, pred_vals[..arity].to_vec());
                continue;
            }
            let origin = old.values[analysis.nodes[node].def].origin;
            let mut passed_fields: Vec<u32> = Vec::new();
            let mut values = Vec::with_capacity(arity);
            for field in 0..arity {
                let first = *self.exit_get(processed[0], vi)?.get(field)?;
                let force_param = header && analysis.is_slot_mutated(node, field);
                let mut all_same = !force_param;
                let mut all_values = first.value().is_some();
                for &pred in &processed[1..] {
                    let val = *self.exit_get(pred, vi)?.get(field)?;
                    if val != first {
                        all_same = false;
                    }
                    if val.value().is_none() {
                        all_values = false;
                    }
                }
                if all_same {
                    values.push(first);
                } else {
                    // A parameter carries a value; a nested node cannot be one, so a slot holding
                    // one that reaches a merge is a shape the rewrite does not model.
                    if !all_values {
                        return None;
                    }
                    let shape = analysis.nodes[node].slots()[field];
                    passed_fields.push(field as u32);
                    values.push(FieldVal::Value(self.field_param(id, shape, origin)));
                    self.params_added += 1;
                }
            }
            if !passed_fields.is_empty() {
                self.merged[id].push((node, passed_fields));
            }
            state.insert(vi, values);
        }
        Some(())
    }

    /// Populates `processed` with the reachable predecessors of `id` already walked, and returns
    /// whether any is a back edge — which makes `id` a loop header.
    fn incoming_blocks(&self, id: RBlockId, processed: &mut Vec<RBlockId>) -> bool {
        processed.clear();
        let my_order = self.cfg.doms.order[id];
        let mut header = false;
        for pred in self.cfg.reachable_preds(id) {
            if self.cfg.doms.order[pred] < my_order {
                processed.push(pred);
            } else {
                header = true;
            }
        }
        header
    }

    /// One block parameter per field of `node`.
    fn fresh_params(&mut self, id: RBlockId, node: NodeId, origin: OriginId) -> Vec<FieldVal> {
        let fields = self.analysis.nodes[node].slots();
        let is_multi_enum = self.analysis.nodes[node].enum_info().is_some();
        let track_unpacked = self
            .analysis
            .unpackable_header_params
            .get(node)
            .copied()
            .unwrap_or(false);
        self.params_added += fields.len() as u32;
        let mut out = Vec::with_capacity(fields.len());
        for (slot_idx, &shape) in fields.iter().enumerate() {
            let p = self.field_param(id, shape, origin);
            if track_unpacked {
                self.unpacked_header_field_params.insert((id, p));
            }
            if is_multi_enum && slot_idx > 0 {
                self.enum_payload_slot_params.insert((id, p));
            }
            out.push(FieldVal::Value(p));
        }
        out
    }

    #[inline]
    fn set_carrier(&mut self, value: ValueId, carrier: Carrier) {
        if carrier != Carrier::Baseline {
            let needed = value.index() + 1;
            if self.carriers.len() < needed {
                self.carriers.resize(needed, Carrier::Baseline);
            }
            self.carriers[value] = carrier;
        }
    }

    #[inline]
    fn field_param(&mut self, id: RBlockId, shape: Shape, origin: OriginId) -> ValueId {
        let value = self.builder.block_param(id, shape.ty, origin);
        self.set_carrier(value, shape.carrier);
        value
    }

    /// A freshly emitted retained definition keeps its selected carrier. Projection aliases
    /// bypass this method because their field's carrier is already fixed.
    #[inline]
    fn retain(&mut self, old: ValueId, new: ValueId) {
        self.set_carrier(new, self.old.values[old].carrier);
        self.map[old] = Some(new);
    }

    #[inline]
    fn shape(&self, value: ValueId) -> Shape {
        let mut shape = Shape::of(self.builder.func(), value);
        if !self.carriers.is_empty() {
            if let Some(&carrier) = self.carriers.get(value) {
                if carrier != Carrier::Baseline {
                    shape.carrier = carrier;
                }
            }
        }
        shape
    }

    /// Validates `values` against `node`'s expected field shapes.
    fn field_values_from(&self, node: NodeId, values: &[FieldVal]) -> Option<Vec<ValueId>> {
        let fields = self.analysis.nodes[node].slots();
        if values.len() != fields.len() {
            return None;
        }
        let mut out = Vec::with_capacity(fields.len());
        for (value, shape) in values.iter().zip(fields) {
            let value = value.value()?;
            if self.shape(value) != *shape {
                return None;
            }
            out.push(value);
        }
        Some(out)
    }

    #[inline]
    fn value(&self, old: ValueId) -> Option<ValueId> {
        self.map.get(old).copied().flatten()
    }

    /// [`Rewriter::value`] over an optional operand: `None` stays `None`, and a value that did not
    /// survive fails the rewrite.
    fn optional(&self, old: Option<ValueId>) -> Option<Option<ValueId>> {
        match old {
            Some(old) => Some(Some(self.value(old)?)),
            None => Some(None),
        }
    }

    /// Walks a block's operations, updating the state and emitting what survives.
    fn ops(&mut self, id: RBlockId, state: &mut ActiveState) -> Option<()> {
        let old = self.old;
        let analysis = self.analysis;
        for op in &old.blocks[id].plain_ops {
            if let Some(result) = op.result {
                // A definition of a virtual node: the object is never built.
                if let Some(node) = analysis.live_node(result) {
                    if self.define(id, node, result, &op.kind, state)? {
                        continue;
                    }
                }
                // A view of a node that stayed virtual is not a value at all. A view of one that
                // escaped is an ordinary reference to an ordinary object, and is emitted as it
                // stands — dropping it would leave its uses with nothing to read.
                if analysis.live_view(result).is_some() {
                    continue;
                }
            }
            if self.consume(id, op, state)? {
                continue;
            }
            let mut kind = op.kind.clone();
            match &mut kind {
                OpKind::Aggregate { fields, .. } => {
                    for field in fields.iter_mut() {
                        if let Some(new) = self.value(*field) {
                            *field = new;
                        } else {
                            let child = analysis.live_node(*field)?;
                            *field = self.materialize_at(id, child, state)?;
                        }
                    }
                }
                OpKind::Call { callee, args, .. } => {
                    match callee {
                        RCallee::Indirect { function, .. } => {
                            *function = self.value(*function)?;
                        }
                        RCallee::Direct { .. }
                        | RCallee::Foreign { .. }
                        | RCallee::Virtual { .. }
                        | RCallee::Runtime { .. }
                        | RCallee::Nop => {}
                    }
                    for arg in args.iter_mut() {
                        if let Some(new) = self.value(*arg) {
                            *arg = new;
                        } else {
                            let child = analysis.live_node(*arg)?;
                            *arg = self.materialize_at(id, child, state)?;
                        }
                    }
                }
                _ => {
                    self.remap(&mut kind)?;
                }
            }
            match op.result {
                Some(result) => {
                    let ty = old.values[result].ty;
                    let bits = if self.track_constants {
                        match kind {
                            OpKind::Const(ConstTree::Scalar { bits, .. }) => Some(bits),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let new = self.builder.op(id, kind, ty, op.origin);
                    if let Some(bits) = bits {
                        self.constants.insert(new, bits);
                    }
                    self.retain(result, new);
                }
                None => self.builder.effect(id, kind, op.origin),
            }
        }
        if let RTerm::Invoke { op, .. } = &old.blocks[id].term {
            let mut kind = op.kind.clone();
            self.remap(&mut kind)?;
            let new_result = match op.result {
                Some(old_res) => {
                    let ty = old.values[old_res].ty;
                    let new_res = self.builder.value(ty, op.origin);
                    self.retain(old_res, new_res);
                    Some(new_res)
                }
                None => None,
            };
            let invoke_op = InvokeOp::try_from_op(Op {
                result: new_result,
                origin: op.origin,
                kind,
            })
            .ok()?;
            self.invoke_ops[id] = Some(invoke_op);
        }
        Some(())
    }

    fn emit_const(
        &mut self,
        id: RBlockId,
        tree: ConstTree,
        ty: TypeId,
        origin: OriginId,
    ) -> ValueId {
        let bits = if self.track_constants {
            match tree {
                ConstTree::Scalar { bits, .. } => Some(bits),
                _ => None,
            }
        } else {
            None
        };
        let value = self.builder.op(id, OpKind::Const(tree), ty, origin);
        if let Some(bits) = bits {
            self.constants.insert(value, bits);
        }
        value
    }

    fn init_synthetic_child(
        &mut self,
        id: RBlockId,
        child: NodeId,
        origin: OriginId,
        state: &mut ActiveState,
    ) -> Option<()> {
        let enum_tag = self.analysis.nodes[child].enum_info().and_then(|info| {
            let v0 = info.variants.first()?;
            Some((
                ConstTree::Scalar {
                    bits: mask(v0.logical_discr as u128, info.discr_bytes),
                    width: IntWidth::from_bytes(info.discr_bytes)?,
                },
                info.discr_ty,
            ))
        });
        let slots = self.analysis.nodes[child].slots();
        let mut vals = Vec::with_capacity(slots.len());
        for (slot_idx, shape) in slots.iter().enumerate() {
            if slot_idx == 0 {
                if let Some((tag_tree, discr_ty)) = &enum_tag {
                    let val = self.emit_const(id, tag_tree.clone(), *discr_ty, origin);
                    self.dummy_enum_consts.insert(val);
                    vals.push(FieldVal::Value(val));
                    continue;
                }
            }
            if let Some(grand) = self.analysis.nested_get(child, slot_idx as u32) {
                if !self.analysis.is_escaped(grand)
                    && matches!(
                        self.analysis.nodes[grand].origin,
                        NodeOrigin::SyntheticDefault
                    )
                {
                    self.init_synthetic_child(id, grand, origin, state)?;
                    vals.push(FieldVal::Node(grand));
                    continue;
                }
            }
            let default_tree = default_const_tree(self.table, shape.ty)?;
            let val = self.emit_const(id, default_tree, shape.ty, origin);
            self.dummy_enum_consts.insert(val);
            vals.push(FieldVal::Value(val));
        }
        state.insert(self.virt_idx[child], vals);
        Some(())
    }

    fn copy_nested_node_state(
        &self,
        dst: NodeId,
        src: NodeId,
        state: &mut ActiveState,
        depth: u8,
    ) -> Option<()> {
        if depth >= 5 {
            return None;
        }
        let src_slots = state.get(self.virt_idx[src])?.to_vec();
        let arity = src_slots.len();
        if state.get(self.virt_idx[dst])?.len() != arity {
            return None;
        }
        for (slot, &src_slot) in src_slots.iter().enumerate().take(arity) {
            if let (Some(dc), Some(sc)) = (
                self.analysis.nested_get(dst, slot as u32),
                self.analysis.nested_get(src, slot as u32),
            ) {
                if state.get(self.virt_idx[dst])?[slot] != FieldVal::Node(dc)
                    || src_slot != FieldVal::Node(sc)
                {
                    return None;
                }
                self.copy_nested_node_state(dc, sc, state, depth + 1)?;
            } else {
                state.get_mut(self.virt_idx[dst])?[slot] = src_slot;
            }
        }
        Some(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "enum slot materialization needs block, node, enum layout, active variant/values, origin, and live state"
    )]
    fn define_enum_slots(
        &mut self,
        id: RBlockId,
        node: NodeId,
        info: &EnumInfo,
        active_variant: u32,
        active_values: &[FieldVal],
        origin: OriginId,
        state: &mut ActiveState,
    ) -> Option<Vec<FieldVal>> {
        let active = active_variant as usize;
        let vinfo = info.variants.get(active)?;
        if active_values.len() != vinfo.fields.len() {
            return None;
        }
        let mut out =
            Vec::with_capacity(1 + info.variants.iter().map(|v| v.fields.len()).sum::<usize>());
        let tag_tree = ConstTree::Scalar {
            bits: mask(vinfo.logical_discr as u128, info.discr_bytes),
            width: IntWidth::from_bytes(info.discr_bytes)?,
        };
        out.push(FieldVal::Value(self.emit_const(
            id,
            tag_tree,
            info.discr_ty,
            origin,
        )));
        for (idx, variant) in info.variants.iter().enumerate() {
            if idx == active {
                out.extend_from_slice(active_values);
            } else {
                for &field_ty in &variant.fields {
                    let slot_idx = out.len();
                    if let Some(child) = self.analysis.nested_get(node, slot_idx as u32) {
                        if !self.analysis.is_escaped(child)
                            && matches!(
                                self.analysis.nodes[child].origin,
                                NodeOrigin::SyntheticDefault
                            )
                        {
                            self.init_synthetic_child(id, child, origin, state)?;
                            out.push(FieldVal::Node(child));
                            continue;
                        }
                    }
                    let default_tree = default_const_tree(self.table, field_ty)?;
                    let val = self.emit_const(id, default_tree, field_ty, origin);
                    self.dummy_enum_consts.insert(val);
                    out.push(FieldVal::Value(val));
                }
            }
        }
        Some(out)
    }

    /// A node's creation site. Returns whether the op was consumed.
    fn define(
        &mut self,
        id: RBlockId,
        node: NodeId,
        result: ValueId,
        kind: &OpKind,
        state: &mut ActiveState,
    ) -> Option<bool> {
        let analysis = self.analysis;
        let origin = self.old.values[result].origin;
        let node_info = &analysis.nodes[node];
        let fields = node_info.slots();
        let enum_info = node_info.enum_info();
        let deref_from = match node_info.origin {
            NodeOrigin::DerefEnum(src) => Some(src),
            NodeOrigin::Direct | NodeOrigin::CopyOf(_) | NodeOrigin::SyntheticDefault => None,
        };
        let values: Vec<FieldVal> = match kind {
            OpKind::Aggregate {
                variant, fields, ..
            } => {
                if let Some(info) = enum_info {
                    let mapped: Vec<FieldVal> = fields
                        .iter()
                        .enumerate()
                        .map(|(index, field)| {
                            let slot = node_info.slot_of(Some(*variant), index as u32)?;
                            match analysis.nested_get(node, slot as u32) {
                                Some(child) if analysis.live_node(*field) == Some(child) => {
                                    Some(FieldVal::Node(child))
                                }
                                _ => self.value(*field).map(FieldVal::Value),
                            }
                        })
                        .collect::<Option<_>>()?;
                    self.define_enum_slots(id, node, info, *variant, &mapped, origin, state)?
                } else {
                    fields
                        .iter()
                        .enumerate()
                        .map(|(index, field)| {
                            // A field the analysis pinned to a node is that node, already in the state.
                            match analysis.nested_get(node, index as u32) {
                                Some(child) if analysis.live_node(*field) == Some(child) => {
                                    Some(FieldVal::Node(child))
                                }
                                _ => self.value(*field).map(FieldVal::Value),
                            }
                        })
                        .collect::<Option<_>>()?
                }
            }
            OpKind::Const(tree) => {
                if let Some(inner) = self.table.transparent_field(node_info.shape.ty) {
                    fields
                        .iter()
                        .enumerate()
                        .map(|(idx, shape)| {
                            let t = if idx == inner.field.as_usize() {
                                tree.clone()
                            } else {
                                ConstTree::Unit
                            };
                            FieldVal::Value(self.emit_const(id, t, shape.ty, origin))
                        })
                        .collect()
                } else {
                    let (variant, trees): (u32, &[ConstTree]) = match tree {
                        ConstTree::Aggregate(trees) => (0, trees.as_slice()),
                        ConstTree::Variant { variant, fields } => (variant.0, fields.as_slice()),
                        _ => return Some(false),
                    };
                    if let Some(info) = enum_info {
                        let vinfo = info.variants.get(variant as usize)?;
                        if trees.len() != vinfo.fields.len() {
                            return None;
                        }
                        let active_values: Vec<FieldVal> = trees
                            .iter()
                            .zip(&vinfo.fields)
                            .map(|(t, &ty)| {
                                FieldVal::Value(self.emit_const(id, t.clone(), ty, origin))
                            })
                            .collect();
                        self.define_enum_slots(
                            id,
                            node,
                            info,
                            variant,
                            &active_values,
                            origin,
                            state,
                        )?
                    } else {
                        trees
                            .iter()
                            .zip(fields)
                            .map(|(tree, shape)| {
                                FieldVal::Value(self.emit_const(id, tree.clone(), shape.ty, origin))
                            })
                            .collect()
                    }
                }
            }
            // A copy of a node that is still virtual shares its field values; a copy of one that
            // escaped reads them back out of the real object.
            OpKind::Copy(source) => match analysis.live_node(*source) {
                Some(from) => state.get(self.virt_idx[from])?.to_vec(),
                None => {
                    if enum_info.is_some() {
                        return None;
                    }
                    let base = self.value(*source)?;
                    let downcast = node_info.downcast();
                    let mut out = Vec::with_capacity(fields.len());
                    for (field, shape) in fields.iter().enumerate() {
                        let read = self.builder.op(
                            id,
                            OpKind::Field {
                                base,
                                variant: downcast,
                                field: field as u32,
                            },
                            shape.ty,
                            origin,
                        );
                        // Only clone fields whose JavaScript representation has mutable identity;
                        // scalar and pointer fields have no identity to alias and stay unwrapped
                        // so invariant loop-header parameters collapse immediately.
                        let val = if self.table.needs_clone(shape.ty) {
                            self.builder.op(id, OpKind::Copy(read), shape.ty, origin)
                        } else {
                            read
                        };
                        out.push(FieldVal::Value(val));
                    }
                    out
                }
            },
            OpKind::Deref(_) if deref_from.is_some() => {
                state.get(self.virt_idx[deref_from?])?.to_vec()
            }
            // A move renames, a deref of a whole-object view reads it, and a `Field` naming a
            // nested node names the node: either way it is already in the state under this id.
            OpKind::Move(_) | OpKind::Deref(_) => return Some(true),
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let base = analysis.live_node(*base)?;
                let slot = analysis.nodes[base].slot_of(*variant, *field)?;
                let slot_val = *state.get(self.virt_idx[base])?.get(slot)?;
                if let Some(src) = deref_from {
                    if slot_val != FieldVal::Node(src) {
                        return None;
                    }
                    state.get(self.virt_idx[src])?.to_vec()
                } else {
                    return (slot_val == FieldVal::Node(node)).then_some(true);
                }
            }
            _ => return Some(false),
        };
        if values.len() != fields.len() {
            return None;
        }
        for (value, shape) in values.iter().zip(fields) {
            let actual = match value {
                FieldVal::Value(value) => self.shape(*value),
                FieldVal::Node(node) => analysis.nodes[*node].shape,
            };
            if actual != *shape {
                return None;
            }
        }
        state.insert(self.virt_idx[node], values);
        Some(true)
    }

    /// An op that reads or writes a virtual node. Returns whether it was consumed.
    fn consume(&mut self, id: RBlockId, op: &Op, state: &mut ActiveState) -> Option<bool> {
        let analysis = self.analysis;
        match &op.kind {
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let Some(node) = analysis.live_node(*base) else {
                    return Some(false);
                };
                let slot = analysis.nodes[node].slot_of(*variant, *field)?;
                let value = state.get(self.virt_idx[node])?.get(slot)?.value()?;
                self.map[op.result?] = Some(value);
            }
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => {
                let Some(node) = analysis.live_node(*base) else {
                    return Some(false);
                };
                let slot = analysis.nodes[node].slot_of(*variant, *field)?;
                if let Some(target_child) = analysis
                    .nested_get(node, slot as u32)
                    .filter(|&c| !analysis.is_escaped(c))
                {
                    if let Some(fv) = analysis.fieldless_store_variant(self.old, target_child, *v) {
                        let info = analysis.nodes[target_child].enum_info()?;
                        let discr = info.variants.get(fv as usize)?.logical_discr;
                        let tag_tree = ConstTree::Scalar {
                            bits: mask(discr as u128, info.discr_bytes),
                            width: IntWidth::from_bytes(info.discr_bytes)?,
                        };
                        let new_tag = self.emit_const(id, tag_tree, info.discr_ty, op.origin);
                        *state.get_mut(self.virt_idx[target_child])?.get_mut(0)? =
                            FieldVal::Value(new_tag);
                    } else if let Some(src_node) = analysis.live_node(*v) {
                        if analysis.can_store_nested_whole_enum(target_child, src_node, self.table)
                        {
                            self.copy_nested_node_state(target_child, src_node, state, 0)?;
                        } else {
                            if !analysis.same_shape(target_child, src_node) {
                                return Some(false);
                            }
                            let new_slots = state.get(self.virt_idx[src_node])?.to_vec();
                            *state.get_mut(self.virt_idx[target_child])? = new_slots;
                        }
                    } else if analysis.nodes[target_child].enum_info().is_none() {
                        let base_v = self.value(*v)?;
                        let downcast = analysis.nodes[target_child].downcast();
                        let fields = analysis.nodes[target_child].slots();
                        let mut new_slots = Vec::with_capacity(fields.len());
                        for (f_idx, shape) in fields.iter().enumerate() {
                            let read = self.builder.op(
                                id,
                                OpKind::Field {
                                    base: base_v,
                                    variant: downcast,
                                    field: f_idx as u32,
                                },
                                shape.ty,
                                op.origin,
                            );
                            new_slots.push(FieldVal::Value(read));
                        }
                        *state.get_mut(self.virt_idx[target_child])? = new_slots;
                    } else {
                        return Some(false);
                    }
                } else {
                    let value = FieldVal::Value(self.value(*v)?);
                    *state.get_mut(self.virt_idx[node])?.get_mut(slot)? = value;
                }
            }
            OpKind::Deref(pointer) => {
                let Some(ViewTarget::Field { node, field }) = analysis.live_view(*pointer) else {
                    return Some(false);
                };
                let value = state
                    .get(self.virt_idx[node])?
                    .get(field as usize)?
                    .value()?;
                self.map[op.result?] = Some(value);
            }
            OpKind::StoreThrough { ptr, v } => match analysis.live_view(*ptr) {
                Some(ViewTarget::Field { node, field }) => {
                    let value = FieldVal::Value(self.value(*v)?);
                    *state
                        .get_mut(self.virt_idx[node])?
                        .get_mut(field as usize)? = value;
                }
                Some(ViewTarget::Whole(target_node)) => {
                    if let Some(fv) = analysis.fieldless_store_variant(self.old, target_node, *v) {
                        let info = analysis.nodes[target_node].enum_info()?;
                        let discr = info.variants.get(fv as usize)?.logical_discr;
                        let tag_tree = ConstTree::Scalar {
                            bits: mask(discr as u128, info.discr_bytes),
                            width: IntWidth::from_bytes(info.discr_bytes)?,
                        };
                        let new_tag = self.emit_const(id, tag_tree, info.discr_ty, op.origin);
                        *state.get_mut(self.virt_idx[target_node])?.get_mut(0)? =
                            FieldVal::Value(new_tag);
                    } else if let Some(src_node) = analysis.live_node(*v) {
                        if analysis.can_store_nested_whole_enum(target_node, src_node, self.table) {
                            self.copy_nested_node_state(target_node, src_node, state, 0)?;
                        } else {
                            if !analysis.same_shape(target_node, src_node) {
                                return Some(false);
                            }
                            let new_slots = state.get(self.virt_idx[src_node])?.to_vec();
                            *state.get_mut(self.virt_idx[target_node])? = new_slots;
                        }
                    } else if analysis.nodes[target_node].enum_info().is_none() {
                        let base = self.value(*v)?;
                        let downcast = analysis.nodes[target_node].downcast();
                        let fields = analysis.nodes[target_node].slots();
                        let mut new_slots = Vec::with_capacity(fields.len());
                        for (field, shape) in fields.iter().enumerate() {
                            let read = self.builder.op(
                                id,
                                OpKind::Field {
                                    base,
                                    variant: downcast,
                                    field: field as u32,
                                },
                                shape.ty,
                                op.origin,
                            );
                            new_slots.push(FieldVal::Value(read));
                        }
                        *state.get_mut(self.virt_idx[target_node])? = new_slots;
                    } else {
                        return Some(false);
                    }
                }
                None => return Some(false),
            },
            OpKind::Discriminant(base) => {
                let Some(node) = analysis.live_node(*base) else {
                    return Some(false);
                };
                let result = op.result?;
                let ty = self.old.values[result].ty;
                match &analysis.nodes[node].layout {
                    NodeLayout::MultiEnum(info) => {
                        let tag = state.get(self.virt_idx[node])?.first()?.value()?;
                        let out = if ty == info.discr_ty {
                            tag
                        } else {
                            self.table.int_info(ty)?;
                            self.builder.op(
                                id,
                                OpKind::Cast {
                                    kind: CastKind::IntToInt,
                                    v: tag,
                                    from: info.discr_ty,
                                    to: ty,
                                },
                                ty,
                                op.origin,
                            )
                        };
                        self.map[result] = Some(out);
                    }
                    NodeLayout::Single { variant, .. } => {
                        let (_, bits) = self.table.int_info(ty)?;
                        let node_ty = analysis.nodes[node].shape.ty;
                        let discriminant = self
                            .table
                            .logical_discriminant(node_ty, VariantIdx(*variant))?;
                        let width = IntWidth::from_bits(bits)?;
                        let kind = OpKind::Const(ConstTree::Scalar {
                            bits: mask(discriminant as u128, width.bytes()),
                            width,
                        });
                        let new = self.builder.op(id, kind, ty, op.origin);
                        self.map[result] = Some(new);
                    }
                }
            }
            OpKind::SetDiscriminant { base, variant } => {
                let Some(node) = analysis.live_node(*base) else {
                    return Some(false);
                };
                let Some(info) = analysis.nodes[node].enum_info() else {
                    return Some(false);
                };
                let discr = info.variants.get(*variant as usize)?.logical_discr;
                let tag_tree = ConstTree::Scalar {
                    bits: mask(discr as u128, info.discr_bytes),
                    width: IntWidth::from_bytes(info.discr_bytes)?,
                };
                let new_tag = self.emit_const(id, tag_tree, info.discr_ty, op.origin);
                *state.get_mut(self.virt_idx[node])?.get_mut(0)? = FieldVal::Value(new_tag);
            }
            OpKind::Drop {
                root: Root::Value(v),
                path,
                glue: DropGlue::None,
            } if path.is_empty() && analysis.live_node(*v).is_some() => {}
            OpKind::Cast {
                kind: CastKind::Transmute,
                v,
                to,
                ..
            } => {
                let Some(node) = analysis.live_node(*v) else {
                    return Some(false);
                };
                let ty = analysis.nodes[node].shape.ty;
                let Some((element, bits)) = candidates::byte_array_transmute(self.table, ty, *to)
                else {
                    return Some(false);
                };
                let bytes: Vec<ValueId> = state
                    .get(self.virt_idx[node])?
                    .iter()
                    .map(|field| field.value())
                    .collect::<Option<_>>()?;
                let result = op.result?;
                let value = self.bytes_to_int(id, &bytes, (element, *to, bits), op.origin)?;
                self.map[result] = Some(value);
            }
            _ => return Some(false),
        }
        Some(true)
    }

    /// `bytes[0] | bytes[1] << 8 | ..`, the chain `js/unsize.rs::bytes_to_int` prints for a real
    /// array, over the values that array would have held.
    fn bytes_to_int(
        &mut self,
        id: RBlockId,
        bytes: &[ValueId],
        types: (TypeId, TypeId, u32),
        origin: OriginId,
    ) -> Option<ValueId> {
        let (element, to, bits) = types;
        let int_width = IntWidth::from_bits(bits)?;
        let width = usize::from(int_width.bytes());
        // Every byte is a literal: fold the whole chain into one constant (for example,
        // `u32::from_le_bytes([..])` over a constant array).
        let literals: Option<Vec<u128>> = bytes
            .get(..width)?
            .iter()
            .map(|byte| self.constants.get(byte).copied())
            .collect();
        if let Some(literals) = literals {
            let folded = literals
                .iter()
                .enumerate()
                .fold(0u128, |acc, (index, byte)| {
                    acc | (mask(*byte, 1) << (index * 8))
                });
            let kind = OpKind::Const(ConstTree::Scalar {
                bits: folded,
                width: int_width,
            });
            let value = self.builder.op(id, kind, to, origin);
            if self.track_constants {
                self.constants.insert(value, folded);
            }
            return Some(value);
        }
        let widen = |rewriter: &mut Self, byte: ValueId| {
            rewriter.builder.op(
                id,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: byte,
                    from: element,
                    to,
                },
                to,
                origin,
            )
        };
        // `bytes` already holds *new* value ids: the state is built as the rewrite goes.
        let first = *bytes.first()?;
        let mut combined = widen(self, first);
        for index in 1..width {
            let byte = *bytes.get(index)?;
            let wide = widen(self, byte);
            // The shift amount is spelled at the shifted type, so a `BigInt` target gets a
            // `BigInt` literal without this pass having to find a `u32` in the table.
            let amount = self.builder.op(
                id,
                OpKind::Const(ConstTree::Scalar {
                    bits: (index * 8) as u128,
                    width: int_width,
                }),
                to,
                origin,
            );
            let shifted = self.builder.op(
                id,
                OpKind::Binary {
                    op: BinaryOp::Shl,
                    l: wide,
                    r: amount,
                    ty: to,
                },
                to,
                origin,
            );
            combined = self.builder.op(
                id,
                OpKind::Binary {
                    op: BinaryOp::BitOr,
                    l: combined,
                    r: shifted,
                    ty: to,
                },
                to,
                origin,
            );
        }
        Some(combined)
    }

    fn term(&mut self, id: RBlockId) -> Option<RTerm> {
        let old = self.old;
        Some(match &old.blocks[id].term {
            RTerm::Goto(target) => {
                let args = self.edge(id, target.block, &target.args)?;
                RTerm::Goto(BlockTarget::new(target.block, args))
            }
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => {
                let mut new_cases = Vec::with_capacity(cases.len());
                for case in cases {
                    let args = self.edge(id, case.target.block, &case.target.args)?;
                    new_cases.push(SwitchCase::new(
                        case.value,
                        BlockTarget::new(case.target.block, args),
                    ));
                }
                let default_args = self.edge(id, default.block, &default.args)?;
                RTerm::Switch {
                    scrut: self.value(*scrut)?,
                    scrut_ty: *scrut_ty,
                    cases: new_cases,
                    default: BlockTarget::new(default.block, default_args),
                }
            }
            RTerm::Invoke { normal, unwind, .. } => {
                let op = self.invoke_ops.get_mut(id)?.take()?;
                let normal_args = self.edge(id, normal.block, &normal.args)?;
                let unwind_args = self.edge(id, unwind.block, &unwind.args)?;
                RTerm::Invoke {
                    op: Box::new(op),
                    normal: BlockTarget::new(normal.block, normal_args),
                    unwind: BlockTarget::new(unwind.block, unwind_args),
                }
            }
            RTerm::Return(v) => RTerm::Return(match *v {
                Some(old_v) => Some(if let Some(new) = self.value(old_v) {
                    new
                } else {
                    let node = self.analysis.live_node(old_v)?;
                    self.materialize(id, node)?
                }),
                None => None,
            }),
            RTerm::Throw(v) => RTerm::Throw(self.optional(*v)?),
            RTerm::Unreachable => RTerm::Unreachable,
        })
    }

    /// The arguments one edge passes: the surviving originals, then the merged nodes' fields.
    ///
    /// A virtual node passed into a parameter that is *not* virtual — escaped for its own
    /// reasons, of another shape, or no node at all — is materialized here rather than escaping
    /// everywhere: the edge gets a real object built from the node's exit-state fields.
    fn edge(&mut self, from: RBlockId, to: RBlockId, args: &[ValueId]) -> Option<Vec<ValueId>> {
        let old = self.old;
        let analysis = self.analysis;
        let mut out = Vec::with_capacity(args.len() + self.merged[to].len());
        for (position, &param) in old.blocks[to].params.iter().enumerate() {
            let arg = *args.get(position)?;
            match analysis.live_node(param) {
                Some(target) => match analysis.live_node(arg) {
                    Some(node) => {
                        if !analysis.same_shape(node, target) {
                            return None;
                        }
                        let values = self.exit_get(from, self.virt_idx[node])?;
                        out.extend(self.field_values_from(node, values)?);
                    }
                    None => {
                        if !analysis.can_unpack_on_edge(target, from, to, old, self.cfg) {
                            return None;
                        }
                        out.extend(self.unpack_real_arg(from, arg, target)?);
                    }
                },
                None if analysis.live_view(param).is_some() => {
                    // Omit edge argument for elided tracked view parameter.
                }
                None => match analysis.live_node(arg) {
                    Some(node) => {
                        if analysis.nodes[node].shape != Shape::of(old, param) {
                            return None;
                        }
                        out.push(self.materialize(from, node)?);
                    }
                    None => out.push(self.value(arg)?),
                },
            }
        }
        for (node, passed_fields) in &self.merged[to] {
            let values = self.exit_get(from, self.virt_idx[*node])?;
            let slots = analysis.nodes[*node].slots();
            for &field in passed_fields {
                let value = values.get(field as usize)?.value()?;
                if self.shape(value) != slots[field as usize] {
                    return None;
                }
                out.push(value);
            }
        }
        Some(out)
    }

    /// Unpacks a real incoming struct/tuple argument on a non-`Invoke` loop-preheader edge via
    /// `OpKind::Field`, caching once per `(from, base, downcast)` in `from`.
    fn unpack_real_arg(
        &mut self,
        from: RBlockId,
        old_arg: ValueId,
        target_node: NodeId,
    ) -> Option<Vec<ValueId>> {
        let base = self.value(old_arg)?;
        let info = &self.analysis.nodes[target_node];
        if info.shape.carrier != Carrier::Baseline || self.shape(base) != info.shape {
            return None;
        }
        let downcast = info.downcast();
        let cache_key = (from, base, downcast);
        if let Some(cached) = self.unpacked.get(&cache_key) {
            return Some(cached.clone());
        }
        let fields = info.slots();
        let origin = self.old.values[old_arg].origin;
        let mut out = Vec::with_capacity(fields.len());
        for (field, shape) in fields.iter().enumerate() {
            let read = self.builder.op(
                from,
                OpKind::Field {
                    base,
                    variant: downcast,
                    field: field as u32,
                },
                shape.ty,
                origin,
            );
            out.push(read);
        }
        self.unpacked.insert(cache_key, out.clone());
        Some(out)
    }

    /// The real object for a virtual node an edge passes into a real parameter: an `Aggregate`
    /// over the node's exit-state field values, built once per predecessor block.
    ///
    /// The node itself stays virtual. This is a by-value snapshot at the edge — exactly what the
    /// per-field parameters of a virtual merge already pass — boxed because the consumer needs a
    /// real object. Its fields are always plain values: a node used as a block argument has its
    /// slots unpinned during the analysis, so a nested node never sits in one (the `?` on
    /// `value()` is the backstop, and fails the rewrite rather than guessing).
    fn materialize(&mut self, from: RBlockId, node: NodeId) -> Option<ValueId> {
        if let Some(&value) = self.materialized.get(&(from, node)) {
            return Some(value);
        }
        let values = self.exit_get(from, self.virt_idx[node])?;
        let fields = self.field_values_from(node, values)?;
        let info = &self.analysis.nodes[node];
        // Aggregate construction implements the baseline layout. A different outer carrier
        // needs its own constructor or a proven explicit adapter before it can be virtualized.
        if info.shape.carrier != Carrier::Baseline {
            return None;
        }
        let (variant, fields) = match &info.layout {
            NodeLayout::MultiEnum(ei) => {
                let tag_val = *fields.first()?;
                let tag_bits = self.constants.get(&tag_val).copied()?;
                let mut found = None;
                for (v_idx, vinfo) in ei.variants.iter().enumerate() {
                    if mask(vinfo.logical_discr as u128, ei.discr_bytes) == tag_bits {
                        if found.is_some() {
                            return None;
                        }
                        found = Some((
                            v_idx as u32,
                            fields[vinfo.slot_offset..vinfo.slot_offset + vinfo.fields.len()]
                                .to_vec(),
                        ));
                    }
                }
                found?
            }
            NodeLayout::Single { variant, .. } => (*variant, fields),
        };
        let kind = OpKind::Aggregate {
            ty: info.shape.ty,
            variant,
            active_field: None,
            fields,
        };
        let def = self.old.values[info.def];
        let value = self.builder.op(from, kind, def.ty, def.origin);
        self.materialized.insert((from, node), value);
        Some(value)
    }

    /// Materializes a virtual single-variant baseline node from the current mid-block `state`
    /// right before an escaping `OpKind::Aggregate`.
    fn materialize_at(
        &mut self,
        block: RBlockId,
        node: NodeId,
        state: &ActiveState,
    ) -> Option<ValueId> {
        let values = state.get(self.virt_idx[node])?;
        let fields = self.field_values_from(node, values)?;
        let info = &self.analysis.nodes[node];
        let NodeLayout::Single { variant, .. } = info.layout else {
            return None;
        };
        if info.shape.carrier != Carrier::Baseline {
            return None;
        }
        let kind = OpKind::Aggregate {
            ty: info.shape.ty,
            variant,
            active_field: None,
            fields,
        };
        let def = self.old.values[info.def];
        Some(self.builder.op(block, kind, def.ty, def.origin))
    }

    /// Rewrites every value an op reads to its new id.
    fn remap(&self, kind: &mut OpKind) -> Option<()> {
        let mut all_mapped = true;
        kind.for_each_use(|v| {
            if self.value(v).is_none() {
                all_mapped = false;
            }
        });
        if !all_mapped {
            return None;
        }
        kind.visit_values_mut(|v| {
            if let Some(new) = self.value(*v) {
                *v = new;
            }
        });
        Some(())
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod guard_tests {
    use super::*;
    use std::num::NonZeroU64;

    use crate::jir::interns::StrId;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, BinaryOp, DefinitionId, ItemId, Signature};
    use crate::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        PointerForm, StructMeta, TypeDescriptor, TypeKind,
    };

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const INNER: TypeId = TypeId(2);
    const OUTER: TypeId = TypeId(3);
    const MUT_REF_U32: TypeId = TypeId(4);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts::plain(id)
    }

    fn make_table() -> TypeTable {
        let mut t = TypeTable::new();
        let align4 = NonZeroU64::new(4).unwrap();
        let mut u32_js = base_js(U32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        t.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: u32_js,
        });
        let inner_fields = IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Name(StrId(0)),
            ty: U32,
            offset: 0,
        }]);
        let mut inner_js = base_js(INNER);
        inner_js.is_indirect = true;
        inner_js.needs_clone = true;
        t.insert(TypeDescriptor {
            id: INNER,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(1),
                    fields: inner_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: inner_js,
        });
        let outer_fields = IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Name(StrId(2)),
            ty: INNER,
            offset: 0,
        }]);
        let mut outer_js = base_js(OUTER);
        outer_js.is_indirect = true;
        outer_js.needs_clone = true;
        t.insert(TypeDescriptor {
            id: OUTER,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(3),
                    fields: outer_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: outer_js,
        });
        let mut ref_js = base_js(MUT_REF_U32);
        ref_js.shape = JsShape::Pointer(PointerForm::Slot);
        t.insert(TypeDescriptor {
            id: MUT_REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_js,
        });
        t
    }

    fn make_builder(args: Vec<TypeId>, result: TypeId) -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    ..AbiSignature::default()
                },
                arguments: args,
                result,
            },
        )
    }

    #[test]
    fn guard_mutated_param_cells_only_clones_when_cell_has_multiple_stores() {
        let table = make_table();

        // 1. Read-only param cell (`store_count == 1`): must NOT insert a spurious `Copy(param)`.
        {
            let mut b = make_builder(vec![U32], U32);
            let entry = FuncBuilder::ENTRY;
            let p = b.param(U32, O);
            let cell = b.cell(U32, false, O);
            b.effect(entry, OpKind::CellAlloc(cell), O);
            b.effect(entry, OpKind::CellStore { cell, v: p }, O);
            let loaded = b.op(entry, OpKind::CellLoad(cell), U32, O);
            b.terminate(entry, RTerm::Return(Some(loaded)));
            let mut func = b.finish();
            guard_mutated_param_cells(&mut func, &table);
            assert!(
                !func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Copy(_) | OpKind::Move(_))),
                "single-store param cell must remain a direct param alias"
            );
            assert!(func.blocks[entry].plain_ops.iter().any(
                |op| matches!(op.kind, OpKind::CellStore { cell: c, v } if c == cell && v == p)
            ));
        }

        // 2. Mutated param cell (`store_count == 2`): MUST insert `Copy(param)` before first store.
        {
            let mut b = make_builder(vec![U32, U32], U32);
            let entry = FuncBuilder::ENTRY;
            let p = b.param(U32, O);
            let q = b.param(U32, O);
            let cell = b.cell(U32, false, O);
            b.effect(entry, OpKind::CellAlloc(cell), O);
            b.effect(entry, OpKind::CellStore { cell, v: p }, O);
            b.effect(entry, OpKind::CellStore { cell, v: q }, O);
            let loaded = b.op(entry, OpKind::CellLoad(cell), U32, O);
            b.terminate(entry, RTerm::Return(Some(loaded)));
            let mut func = b.finish();
            guard_mutated_param_cells(&mut func, &table);
            assert!(
                func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Copy(v) if v == p)),
                "mutated param cell must guard its initial store with Copy(param)"
            );
        }
    }

    #[test]
    fn fits_int_rejects_zero_bits_and_checks_signed_unsigned_boundaries() {
        assert!(!fits_int(0, true, 0));
        assert!(!fits_int(0, false, 0));
        assert!(!fits_int(1, false, 0));
        assert!(fits_int(127, true, 8));
        assert!(!fits_int(128, true, 8));
        assert!(fits_int(-128, true, 8));
        assert!(!fits_int(-129, true, 8));
        assert!(fits_int(0, false, 8));
        assert!(fits_int(255, false, 8));
        assert!(!fits_int(256, false, 8));
        assert!(!fits_int(-1, false, 8));
        assert!(fits_int(i128::MAX, true, 128));
        assert!(fits_int(i128::MIN, true, 128));
        assert!(fits_int(i128::MAX, false, 128));
        assert!(!fits_int(-1, false, 128));
    }

    #[test]
    fn depth_two_mutation_on_child_shared_between_two_parents_refuses_scalarization() {
        let table = make_table();
        let mut b = make_builder(vec![U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let init = b.param(U32, O);
        let new_val = b.param(U32, O);

        // `child` is nested into BOTH `parent1` AND `parent2`. Mutating `parent1.inner.x`
        // through a depth-2 mutable borrow must NOT allow PEA to scalarize `parent1`/`child`
        // as if `child` were exclusively owned by `parent1` (otherwise mutating `parent1.inner.x`
        // would corrupt `parent2.inner.x`!).
        let child = b.op(
            entry,
            OpKind::Aggregate {
                ty: INNER,
                variant: 0,
                active_field: None,
                fields: vec![init],
            },
            INNER,
            O,
        );
        let parent1 = b.op(
            entry,
            OpKind::Aggregate {
                ty: OUTER,
                variant: 0,
                active_field: None,
                fields: vec![child],
            },
            OUTER,
            O,
        );
        let parent2 = b.op(
            entry,
            OpKind::Aggregate {
                ty: OUTER,
                variant: 0,
                active_field: None,
                fields: vec![child],
            },
            OUTER,
            O,
        );
        let p1_x_mut = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(parent1),
                path: vec![
                    Proj::Field {
                        field: 0,
                        ty: INNER,
                    },
                    Proj::Field { field: 0, ty: U32 },
                ],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: p1_x_mut,
                v: new_val,
            },
            O,
        );
        let p1_inner = b.op(
            entry,
            OpKind::Field {
                base: parent1,
                variant: None,
                field: 0,
            },
            INNER,
            O,
        );
        let p1_x = b.op(
            entry,
            OpKind::Field {
                base: p1_inner,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );
        let p2_inner = b.op(
            entry,
            OpKind::Field {
                base: parent2,
                variant: None,
                field: 0,
            },
            INNER,
            O,
        );
        let p2_x = b.op(
            entry,
            OpKind::Field {
                base: p2_inner,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: p1_x,
                r: p2_x,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));

        let mut func = b.finish();
        func.verify(&table).expect("pre-PEA verifies");
        let _stats = run(&mut func, &table);
        func.verify(&table).expect("post-PEA verifies");

        // `parent1`'s `StoreThrough` must NOT be scalarized away when `child` is shared with `parent2`.
        assert!(
            func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::StoreThrough { .. })),
            "depth-2 StoreThrough on shared child must keep parent1/child escaped"
        );
    }

    #[test]
    fn needs_drop_aggregate_scalarizes_on_none_drop_and_escapes_on_direct_drop() {
        const DROPPED: TypeId = TypeId(10);
        let mut table = make_table();
        let align4 = NonZeroU64::new(4).unwrap();
        let fields = IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Name(StrId(0)),
            ty: U32,
            offset: 0,
        }]);
        let mut js = base_js(DROPPED);
        js.is_indirect = true;
        js.needs_clone = true;
        let layout =
            LayoutFacts::sized(4, align4).with_drop(crate::jir::types::DropKind::Structural);
        table.insert(TypeDescriptor {
            id: DROPPED,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 4,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(4),
                    fields,
                    meta: StructMeta::default(),
                },
            },
            layout,
            js,
        });

        let build = |glue: DropGlue| {
            let mut b = make_builder(vec![U32], U32);
            let entry = FuncBuilder::ENTRY;
            let p = b.param(U32, O);
            let agg = b.op(
                entry,
                OpKind::Aggregate {
                    ty: DROPPED,
                    variant: 0,
                    active_field: None,
                    fields: vec![p],
                },
                DROPPED,
                O,
            );
            let f = b.op(
                entry,
                OpKind::Field {
                    base: agg,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            b.effect(
                entry,
                OpKind::Drop {
                    root: Root::Value(agg),
                    path: Vec::new(),
                    glue,
                },
                O,
            );
            b.terminate(entry, RTerm::Return(Some(f)));
            b.finish()
        };

        // 1. `DropGlue::None`: effective no-op drop lets PEA eliminate the `needs_drop` wrapper.
        let mut f_none = build(DropGlue::None);
        f_none.verify(&table).expect("pre-PEA DropGlue::None");
        let stats_none = run(&mut f_none, &table);
        f_none.verify(&table).expect("post-PEA DropGlue::None");
        assert_eq!(stats_none.scalarized, 1);
        assert!(
            !f_none.blocks[FuncBuilder::ENTRY]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Aggregate { .. } | OpKind::Drop { .. })),
            "DropGlue::None aggregate and its no-op drop should both disappear"
        );

        // 2. Live `DropGlue::Direct`: must escape and preserve both `Aggregate` and `Drop`.
        let mut f_live = build(DropGlue::Direct(crate::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 777,
                },
                instantiation: 0,
            },
            link_name: StrId(5),
        }));
        f_live.verify(&table).expect("pre-PEA DropGlue::Direct");
        let stats_live = run(&mut f_live, &table);
        f_live.verify(&table).expect("post-PEA DropGlue::Direct");
        assert_eq!(stats_live.scalarized, 0);
        assert!(
            f_live.blocks[FuncBuilder::ENTRY]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Drop { .. })),
            "live DropGlue::Direct must escape and remain intact"
        );
    }

    fn make_content_match_interns() -> (Interns, crate::jir::interns::StrId) {
        use crate::jir::types::{EnumMeta, VariantDescriptor};

        const BOOL: TypeId = TypeId(20);
        const STATES_VEC: TypeId = TypeId(21);
        const SCHEMA: TypeId = TypeId(22);
        const REF_SCHEMA: TypeId = TypeId(23);
        const CONTENT_MATCH: TypeId = TypeId(24);
        const OPT_CM: TypeId = TypeId(25);

        let mut interns = Interns::new();
        let align4 = NonZeroU64::new(4).unwrap();
        let align8 = NonZeroU64::new(8).unwrap();

        let mut u32_js = base_js(U32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        u32_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: u32_js,
        });
        let mut bool_js = base_js(BOOL);
        bool_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: bool_js,
        });

        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_states = interns.intern_str("states");
        let s_schema = interns.intern_str("schema");
        let s_id = interns.intern_str("id");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("0");
        let s_sv = interns.intern_str("StatesVec");
        let s_sc = interns.intern_str("Schema");
        let s_cm = interns.intern_str("ContentMatch");
        let s_opaque = interns.intern_str("opaque_step");

        let mut sv_js = base_js(STATES_VEC);
        sv_js.is_indirect = true;
        sv_js.needs_clone = true;
        sv_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: STATES_VEC,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 21,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_sv,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: sv_js,
        });

        let mut schema_js = base_js(SCHEMA);
        schema_js.is_indirect = true;
        schema_js.needs_clone = true;
        schema_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: SCHEMA,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 22,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_sc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_states),
                        ty: STATES_VEC,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: schema_js,
        });

        let mut ref_schema_js = base_js(REF_SCHEMA);
        ref_schema_js.shape = JsShape::Pointer(PointerForm::Thin);
        ref_schema_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: REF_SCHEMA,
            name: None,
            kind: TypeKind::Reference {
                pointee: SCHEMA,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align8),
            js: ref_schema_js,
        });

        let mut cm_js = base_js(CONTENT_MATCH);
        cm_js.is_indirect = true;
        cm_js.needs_clone = true;
        cm_js.is_freeze = true;
        interns.intern_type(TypeDescriptor {
            id: CONTENT_MATCH,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 24,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_cm,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_schema),
                            ty: REF_SCHEMA,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_id),
                            ty: U32,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align8),
            js: cm_js,
        });

        let mut opt_js = base_js(OPT_CM);
        opt_js.is_indirect = true;
        opt_js.needs_clone = true;
        opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(TypeDescriptor {
            id: OPT_CM,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 25,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: CONTENT_MATCH,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, align8),
            js: opt_js,
        });
        (interns, s_opaque)
    }

    #[test]
    fn loop_header_real_param_unpacking_collapses_invariant_field_and_enables_licm() {
        use crate::jir::origin::CallerLocation;
        use crate::jir::semantic::{CallSemantic, DirectItemRef};

        const BOOL: TypeId = TypeId(20);
        const STATES_VEC: TypeId = TypeId(21);
        const SCHEMA: TypeId = TypeId(22);
        const REF_SCHEMA: TypeId = TypeId(23);
        const CONTENT_MATCH: TypeId = TypeId(24);
        const OPT_CM: TypeId = TypeId(25);

        let (interns, s_opaque) = make_content_match_interns();

        let mut b = make_builder(vec![CONTENT_MATCH, U32], OPT_CM);
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();

        let self_cm = b.param(CONTENT_MATCH, O);
        let limit = b.param(U32, O);
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let d = b.block_param(header, CONTENT_MATCH, O);
        let i = b.block_param(header, U32, O);
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![self_cm, c0])),
        );

        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: limit,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        let schema_ref = b.op(
            body,
            OpKind::Field {
                base: d,
                variant: None,
                field: 0,
            },
            REF_SCHEMA,
            O,
        );
        let cur_id = b.op(
            body,
            OpKind::Field {
                base: d,
                variant: None,
                field: 1,
            },
            U32,
            O,
        );
        let schema_val = b.op(body, OpKind::Deref(schema_ref), SCHEMA, O);
        let states_val = b.op(
            body,
            OpKind::Field {
                base: schema_val,
                variant: None,
                field: 0,
            },
            STATES_VEC,
            O,
        );
        let states_len = b.op(
            body,
            OpKind::Field {
                base: states_val,
                variant: None,
                field: 1,
            },
            U32,
            O,
        );
        let next_id = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 26,
                            },
                            instantiation: 0,
                        },
                        link_name: s_opaque,
                    }
                    .item,
                    link_name: s_opaque,
                },
                args: vec![cur_id, states_len],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        let next_cm = b.op(
            body,
            OpKind::Aggregate {
                ty: CONTENT_MATCH,
                variant: 0,
                active_field: None,
                fields: vec![schema_ref, next_id],
            },
            CONTENT_MATCH,
            O,
        );
        let c1 = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: c1,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_cm, next_i])),
        );

        let opt_ret = b.op(
            exit,
            OpKind::Aggregate {
                ty: OPT_CM,
                variant: 1,
                active_field: None,
                fields: vec![d],
            },
            OPT_CM,
            O,
        );
        b.terminate(exit, RTerm::Return(Some(opt_ret)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-PEA verifies");

        let stats = run(&mut func, &interns.types);
        func.verify(&interns.types).expect("post-PEA verifies");
        assert!(
            stats.scalarized >= 2,
            "loop-header ContentMatch and backedge Aggregate must both scalarize, got {stats:?}"
        );
        // Zero `ContentMatch` allocations inside the loop!
        assert!(
            !func.blocks[body]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Aggregate { .. })),
            "loop body must contain ZERO Aggregate allocations after PEA unpacking"
        );
        // Materialized ONLY in `exit`!
        assert!(
            func.blocks[exit].plain_ops.iter().any(|op| matches!(
                op.kind,
                OpKind::Aggregate {
                    ty,
                    ..
                } if ty == CONTENT_MATCH
            )),
            "exit block must materialize ContentMatch once for Return(Some(d))"
        );

        // Run DCE: trivial loop-invariant `schema` param collapses directly to preheader `Field(self_cm, 0)`.
        let mut witnesses = Vec::new();
        crate::opt::dce::run_with(
            &mut func,
            &interns.types,
            &crate::opt::dce::Options::default(),
            &mut witnesses,
        );
        func.verify(&interns.types).expect("post-DCE verifies");
        assert_eq!(
            func.blocks[header].params.len(),
            2,
            "loop-invariant schema field param must collapse, leaving only (id, i)"
        );

        // Run LICM: `Deref(schema)`, `Field(states)`, and `Field(len)` all hoist to preheader!
        assert!(
            crate::opt::licm::run(&mut func, &interns.types, Some(&interns), None),
            "LICM must hoist schema.states.len out of loop across opaque call"
        );
        func.verify(&interns.types).expect("post-LICM verifies");
        assert!(
            !func.blocks[body]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Deref(_) | OpKind::Field { .. })),
            "Deref(schema), Field(states), and Field(len) must all hoist out of loop body"
        );
    }

    #[test]
    fn loop_header_unpacking_fails_closed_on_mutation_escape_and_wide_or_cloning_struct() {
        use crate::jir::origin::CallerLocation;
        use crate::jir::semantic::CallSemantic;

        const BOOL: TypeId = TypeId(30);
        const PAIR: TypeId = TypeId(31);
        const WIDE5: TypeId = TypeId(32);
        const CLONE_WRAP: TypeId = TypeId(33);

        let mut table = make_table();
        let align4 = NonZeroU64::new(4).unwrap();
        let bool_js = base_js(BOOL);
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: bool_js,
        });

        let add_struct = |table: &mut TypeTable, id: TypeId, hash: u64, field_tys: Vec<TypeId>| {
            let fields = IndexVec::from(
                field_tys
                    .iter()
                    .enumerate()
                    .map(|(i, &ty)| FieldDescriptor {
                        key: FieldKey::Name(StrId(100 + i as u32)),
                        ty,
                        offset: (i * 4) as u64,
                    })
                    .collect::<Vec<_>>(),
            );
            let mut js = base_js(id);
            js.is_indirect = true;
            js.needs_clone = true;
            table.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: StrId(hash as u32),
                        fields,
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized((field_tys.len() * 4) as u64, align4),
                js,
            });
        };
        add_struct(&mut table, PAIR, 31, vec![U32, U32]);
        add_struct(&mut table, WIDE5, 32, vec![U32, U32, U32, U32, U32]);
        add_struct(&mut table, CLONE_WRAP, 33, vec![INNER, U32]);

        #[derive(Clone, Copy)]
        enum Neg {
            MutatedInLoop,
            MutBorrowInLoop,
            EscapesInLoopCall,
            Wide5Fields,
            CloningField,
        }

        for neg in [
            Neg::MutatedInLoop,
            Neg::MutBorrowInLoop,
            Neg::EscapesInLoopCall,
            Neg::Wide5Fields,
            Neg::CloningField,
        ] {
            let sty = match neg {
                Neg::Wide5Fields => WIDE5,
                Neg::CloningField => CLONE_WRAP,
                _ => PAIR,
            };
            let arity = match neg {
                Neg::Wide5Fields => 5,
                _ => 2,
            };
            let mut b = make_builder(vec![sty, BOOL], U32);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let p_init = b.param(sty, O);
            let p_cond = b.param(BOOL, O);
            let d = b.block_param(header, sty, O);

            b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![p_init])));

            b.terminate(
                header,
                RTerm::Switch {
                    scrut: p_cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, body)],
                    default: BlockTarget::bare(exit),
                },
            );

            let mut fields_out = Vec::with_capacity(arity);
            for fi in 0..arity {
                let fty = if matches!(neg, Neg::CloningField) && fi == 0 {
                    INNER
                } else {
                    U32
                };
                let fv = b.op(
                    body,
                    OpKind::Field {
                        base: d,
                        variant: None,
                        field: fi as u32,
                    },
                    fty,
                    O,
                );
                fields_out.push(fv);
            }
            if matches!(neg, Neg::MutatedInLoop) {
                b.effect(
                    body,
                    OpKind::SetField {
                        base: d,
                        variant: None,
                        field: 0,
                        v: fields_out[1],
                    },
                    O,
                );
            } else if matches!(neg, Neg::MutBorrowInLoop) {
                let mv = b.op(
                    body,
                    OpKind::BorrowView {
                        root: Root::Value(d),
                        path: vec![Proj::Field { field: 0, ty: U32 }],
                        mutable: true,
                    },
                    MUT_REF_U32,
                    O,
                );
                let _ = b.op(body, OpKind::Deref(mv), U32, O);
            } else if matches!(neg, Neg::EscapesInLoopCall) {
                let _ = b.op(
                    body,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 500,
                                },
                                instantiation: 0,
                            },
                            link_name: StrId(50),
                        },
                        args: vec![d],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    U32,
                    O,
                );
            }
            let next = b.op(
                body,
                OpKind::Aggregate {
                    ty: sty,
                    variant: 0,
                    active_field: None,
                    fields: fields_out,
                },
                sty,
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            let out_v = b.op(
                exit,
                OpKind::Field {
                    base: d,
                    variant: None,
                    field: 1,
                },
                U32,
                O,
            );
            b.terminate(exit, RTerm::Return(Some(out_v)));

            let mut func = b.finish();
            func.verify(&table).expect("pre verify");
            let _stats = run(&mut func, &table);
            func.verify(&table).expect("post verify");
            assert!(
                func.blocks[header].params.len() == 1
                    && func.values[func.blocks[header].params[0]].ty == sty,
                "negative loop-header unpacking case must stay escaped and NOT unpack param"
            );
        }
    }

    fn make_chain_option_range_table() -> TypeTable {
        use crate::jir::types::{EnumMeta, VariantDescriptor};

        const BOOL: TypeId = TypeId(40);
        const I32: TypeId = TypeId(41);
        const RANGE: TypeId = TypeId(42);
        const OPT_RANGE: TypeId = TypeId(43);
        const CHAIN: TypeId = TypeId(44);
        const MUT_REF_CHAIN: TypeId = TypeId(45);
        const MUT_REF_OPT: TypeId = TypeId(46);

        let mut table = make_table();
        let align4 = NonZeroU64::new(4).unwrap();
        let bool_js = base_js(BOOL);
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: bool_js,
        });
        let mut i32_js = base_js(I32);
        i32_js.shape = JsShape::Int(IntFacts {
            signed: true,
            width: IntWidth::W32,
        });
        table.insert(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: i32_js,
        });

        let mut range_js = base_js(RANGE);
        range_js.is_indirect = true;
        range_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: RANGE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 42,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(42),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(420)),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(421)),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: range_js,
        });

        let mut opt_js = base_js(OPT_RANGE);
        opt_js.is_indirect = false; // NullNiche specialized representation!
        opt_js.needs_clone = true; // payload Range has needs_clone = true!
        opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        table.insert(TypeDescriptor {
            id: OPT_RANGE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 43,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(430),
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: StrId(431),
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(StrId(432)),
                                ty: RANGE,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: opt_js,
        });
        table.set_specialized_enum_repr(
            OPT_RANGE,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );

        let mut chain_js = base_js(CHAIN);
        chain_js.is_indirect = true;
        chain_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: CHAIN,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 44,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(44),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(440)),
                            ty: OPT_RANGE,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(441)),
                            ty: OPT_RANGE,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, align4),
            js: chain_js,
        });

        let mut ref_chain_js = base_js(MUT_REF_CHAIN);
        ref_chain_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: MUT_REF_CHAIN,
            name: None,
            kind: TypeKind::Reference {
                pointee: CHAIN,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_chain_js,
        });
        let mut ref_opt_js = base_js(MUT_REF_OPT);
        ref_opt_js.shape = JsShape::Pointer(PointerForm::Slot);
        table.insert(TypeDescriptor {
            id: MUT_REF_OPT,
            name: None,
            kind: TypeKind::Reference {
                pointee: OPT_RANGE,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_opt_js,
        });
        table
    }

    fn emit_chain_option_range_cell(
        b: &mut FuncBuilder,
        entry: RBlockId,
        (range_ty, opt_ty, chain_ty): (TypeId, TypeId, TypeId),
        (end_a, end_b): (ValueId, ValueId),
    ) -> (CellId, ValueId, ValueId) {
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c1 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let r_a = b.op(
            entry,
            OpKind::Aggregate {
                ty: range_ty,
                variant: 0,
                active_field: None,
                fields: vec![c0, end_a],
            },
            range_ty,
            O,
        );
        let r_b = b.op(
            entry,
            OpKind::Aggregate {
                ty: range_ty,
                variant: 0,
                active_field: None,
                fields: vec![c0, end_b],
            },
            range_ty,
            O,
        );
        let opt_a = b.op(
            entry,
            OpKind::Aggregate {
                ty: opt_ty,
                variant: 1,
                active_field: None,
                fields: vec![r_a],
            },
            opt_ty,
            O,
        );
        let opt_b = b.op(
            entry,
            OpKind::Aggregate {
                ty: opt_ty,
                variant: 1,
                active_field: None,
                fields: vec![r_b],
            },
            opt_ty,
            O,
        );
        let chain_agg = b.op(
            entry,
            OpKind::Aggregate {
                ty: chain_ty,
                variant: 0,
                active_field: None,
                fields: vec![opt_a, opt_b],
            },
            chain_ty,
            O,
        );
        let cell_c = b.cell(chain_ty, true, O);
        b.effect(entry, OpKind::CellAlloc(cell_c), O);
        b.effect(
            entry,
            OpKind::CellStore {
                cell: cell_c,
                v: chain_agg,
            },
            O,
        );
        (cell_c, c0, c1)
    }

    #[test]
    fn nested_chain_null_niche_option_range_in_single_store_cell_scalarizes_completely() {
        const BOOL: TypeId = TypeId(40);
        const I32: TypeId = TypeId(41);
        const RANGE: TypeId = TypeId(42);
        const OPT_RANGE: TypeId = TypeId(43);
        const CHAIN: TypeId = TypeId(44);
        const MUT_REF_CHAIN: TypeId = TypeId(45);
        const MUT_REF_OPT: TypeId = TypeId(46);

        let table = make_chain_option_range_table();

        // Build `let mut chain = Chain { a: Some(Range { start: 0, end: n }), b: Some(Range { start: 0, end: m }) };`
        // inside a single-store `Cell`, and iterate via `&mut chain` mutating `a.Some.start += 1`
        // and clearing `*(&mut chain.a) = None` when exhausted!
        let mut b = make_builder(vec![U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let step_a = b.block();
        let clear_a = b.block();
        let exit = b.block();

        let end_a = b.param(U32, O);
        let end_b = b.param(U32, O);
        let (cell_c, c0, c1) =
            emit_chain_option_range_cell(&mut b, entry, (RANGE, OPT_RANGE, CHAIN), (end_a, end_b));
        let acc = b.block_param(header, U32, O);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c0])));

        let chain_mut = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Cell(cell_c),
                path: vec![],
                mutable: true,
            },
            MUT_REF_CHAIN,
            O,
        );
        let a_ref = b.op(
            header,
            OpKind::BorrowView {
                root: Root::Value(chain_mut),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: OPT_RANGE,
                    },
                ],
                mutable: true,
            },
            MUT_REF_OPT,
            O,
        );
        let a_tag_val = b.op(header, OpKind::Deref(chain_mut), CHAIN, O);
        let a_field = b.op(
            header,
            OpKind::Field {
                base: a_tag_val,
                variant: None,
                field: 0,
            },
            OPT_RANGE,
            O,
        );
        let discr = b.op(header, OpKind::Discriminant(a_field), I32, O);
        b.terminate(
            header,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(1, step_a)],
                default: BlockTarget::bare(exit),
            },
        );

        let start_ptr = b.op(
            step_a,
            OpKind::BorrowView {
                root: Root::Value(a_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 1 },
                    Proj::Field {
                        field: 0,
                        ty: RANGE,
                    },
                    Proj::Field { field: 0, ty: U32 },
                ],
                mutable: true,
            },
            MUT_REF_U32,
            O,
        );
        let end_ptr = b.op(
            step_a,
            OpKind::BorrowView {
                root: Root::Value(a_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 1 },
                    Proj::Field {
                        field: 0,
                        ty: RANGE,
                    },
                    Proj::Field { field: 1, ty: U32 },
                ],
                mutable: false,
            },
            MUT_REF_U32,
            O,
        );
        let cur_start = b.op(step_a, OpKind::Deref(start_ptr), U32, O);
        let cur_end = b.op(step_a, OpKind::Deref(end_ptr), U32, O);
        let has_more = b.op(
            step_a,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: cur_start,
                r: cur_end,
                ty: U32,
            },
            BOOL,
            O,
        );
        let next_start = b.op(
            step_a,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cur_start,
                r: c1,
                ty: U32,
            },
            U32,
            O,
        );
        b.effect(
            step_a,
            OpKind::StoreThrough {
                ptr: start_ptr,
                v: next_start,
            },
            O,
        );
        let next_acc = b.op(
            step_a,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: cur_start,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            step_a,
            RTerm::Switch {
                scrut: has_more,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(1, BlockTarget::new(header, vec![next_acc]))],
                default: BlockTarget::bare(clear_a),
            },
        );

        let none_const = b.op(
            clear_a,
            OpKind::Const(ConstTree::Variant {
                variant: VariantIdx(0),
                fields: vec![],
            }),
            OPT_RANGE,
            O,
        );
        b.effect(
            clear_a,
            OpKind::StoreThrough {
                ptr: a_ref,
                v: none_const,
            },
            O,
        );
        b.terminate(clear_a, RTerm::Goto(BlockTarget::new(header, vec![acc])));
        b.terminate(exit, RTerm::Return(Some(acc)));

        let mut func = b.finish();
        func.verify(&table).expect("pre-PEA Chain verifies");
        let stats = run(&mut func, &table);
        func.verify(&table).expect("post-PEA Chain verifies");
        assert!(
            stats.scalarized >= 5,
            "Chain, both NullNiche Options, and both Ranges must all scalarize, got {stats:?}"
        );
        assert!(
            !func.blocks.iter().any(|blk| blk.plain_ops.iter().any(|op| matches!(
                op.kind,
                OpKind::Aggregate { .. }
                    | OpKind::StoreThrough { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellStore { .. }
            ))),
            "ZERO Aggregates, StoreThroughs, or CellAlloc/CellStore may survive after 2-level Chain SROA"
        );
    }

    #[test]
    fn closure_capturing_mut_cells_through_loop_params_unboxes_and_fails_closed_on_realloc() {
        const BOOL: TypeId = TypeId(50);
        const CLOSURE_Y: TypeId = TypeId(51);
        const MUT_REF_Y: TypeId = TypeId(52);

        let mut table = make_table();
        let align4 = NonZeroU64::new(4).unwrap();
        let bool_js = base_js(BOOL);
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: bool_js,
        });
        let mut cl_js = base_js(CLOSURE_Y);
        cl_js.is_indirect = true;
        cl_js.needs_clone = true;
        cl_js.shape = JsShape::PositionalFields(IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: MUT_REF_U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: MUT_REF_U32,
                offset: 4,
            },
        ]));
        table.insert(TypeDescriptor {
            id: CLOSURE_Y,
            name: None,
            kind: TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 51,
                },
                upvars: vec![MUT_REF_U32, MUT_REF_U32],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, align4),
            js: cl_js,
        });
        let mut ref_y_js = base_js(MUT_REF_Y);
        ref_y_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: MUT_REF_Y,
            name: None,
            kind: TypeKind::Reference {
                pointee: CLOSURE_Y,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_y_js,
        });

        let build = |realloc_q_in_loop: bool| {
            let mut b = make_builder(vec![U32, U32], U32);
            let entry = FuncBuilder::ENTRY;
            let header = b.block();
            let body = b.block();
            let exit = b.block();

            let n = b.param(U32, O);
            let init_r = b.param(U32, O);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let q = b.cell(U32, true, O);
            let r = b.cell(U32, true, O);
            let c_y = b.cell(CLOSURE_Y, true, O);
            b.effect(entry, OpKind::CellAlloc(q), O);
            b.effect(entry, OpKind::CellStore { cell: q, v: c0 }, O);
            b.effect(entry, OpKind::CellAlloc(r), O);
            b.effect(entry, OpKind::CellStore { cell: r, v: init_r }, O);

            let q_mut = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Cell(q),
                    path: vec![],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            let r_mut = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Cell(r),
                    path: vec![],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            let y_agg = b.op(
                entry,
                OpKind::Aggregate {
                    ty: CLOSURE_Y,
                    variant: 0,
                    active_field: None,
                    fields: vec![q_mut, r_mut],
                },
                CLOSURE_Y,
                O,
            );
            b.effect(entry, OpKind::CellAlloc(c_y), O);
            b.effect(
                entry,
                OpKind::CellStore {
                    cell: c_y,
                    v: y_agg,
                },
                O,
            );
            let y_ref = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Cell(c_y),
                    path: vec![],
                    mutable: true,
                },
                MUT_REF_Y,
                O,
            );
            let y_val = b.op(entry, OpKind::Deref(y_ref), CLOSURE_Y, O);
            let y_q = b.op(
                entry,
                OpKind::Field {
                    base: y_val,
                    variant: None,
                    field: 0,
                },
                MUT_REF_U32,
                O,
            );
            let y_r = b.op(
                entry,
                OpKind::Field {
                    base: y_val,
                    variant: None,
                    field: 1,
                },
                MUT_REF_U32,
                O,
            );

            let i = b.block_param(header, U32, O);
            let pq = b.block_param(header, MUT_REF_U32, O);
            let pr = b.block_param(header, MUT_REF_U32, O);
            b.terminate(
                entry,
                RTerm::Goto(BlockTarget::new(header, vec![c0, y_q, y_r])),
            );

            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: n,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, body)],
                    default: BlockTarget::bare(exit),
                },
            );

            let qv = b.op(body, OpKind::Deref(pq), U32, O);
            let rv = b.op(body, OpKind::Deref(pr), U32, O);
            let sum = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: qv,
                    r: rv,
                    ty: U32,
                },
                U32,
                O,
            );
            b.effect(body, OpKind::StoreThrough { ptr: pq, v: sum }, O);
            b.effect(body, OpKind::StoreThrough { ptr: pr, v: qv }, O);
            if realloc_q_in_loop {
                b.effect(body, OpKind::CellAlloc(q), O);
            }
            let next_i = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(
                body,
                RTerm::Goto(BlockTarget::new(header, vec![next_i, pq, pr])),
            );

            let res_q = b.op(exit, OpKind::CellLoad(q), U32, O);
            b.terminate(exit, RTerm::Return(Some(res_q)));
            (b.finish(), q, r)
        };

        // Positive: Y promotes + scalarizes, and Q & R both promote through loop-header params
        // and unbox!
        let (mut f_ok, q_ok, r_ok) = build(false);
        f_ok.verify(&table).expect("pre verify ok");
        let stats = run(&mut f_ok, &table);
        f_ok.verify(&table).expect("post verify ok");
        assert!(stats.scalarized >= 1, "closure Y must scalarize");
        assert!(
            !f_ok.cells[q_ok].boxed,
            "cell Q must unbox after loop-param StoreThrough promotion"
        );
        assert!(
            !f_ok.cells[r_ok].boxed,
            "cell R must unbox after loop-param StoreThrough promotion"
        );

        // Negative: CellAlloc(Q) inside the loop must keep Q boxed (fail closed)!
        let (mut f_bad, q_bad, r_bad) = build(true);
        f_bad.verify(&table).expect("pre verify bad");
        let _ = run(&mut f_bad, &table);
        f_bad.verify(&table).expect("post verify bad");
        assert!(
            f_bad.cells[q_bad].boxed,
            "cell Q with CellAlloc inside loop must remain boxed (fail closed)"
        );
        assert!(
            !f_bad.cells[r_bad].boxed,
            "unrelated cell R without realloc may still unbox"
        );
    }

    #[test]
    fn constant_indexed_array_scalarizes_in_pea() {
        const ARR3: TypeId = TypeId(60);
        let mut table = make_table();
        let align4 = NonZeroU64::new(4).unwrap();
        let mut arr_js = base_js(ARR3);
        arr_js.is_indirect = true;
        arr_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: ARR3,
            name: None,
            kind: TypeKind::Array {
                element: U32,
                length: 3,
            },
            layout: LayoutFacts::sized(12, align4),
            js: arr_js,
        });

        let mut b = make_builder(vec![U32, U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let a0 = b.param(U32, O);
        let a1 = b.param(U32, O);
        let a2 = b.param(U32, O);
        let arr = b.op(
            entry,
            OpKind::Aggregate {
                ty: ARR3,
                variant: 0,
                active_field: None,
                fields: vec![a0, a1, a2],
            },
            ARR3,
            O,
        );
        let r0 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 3,
                    from_end: false,
                }],
                mutable: false,
            },
            MUT_REF_U32,
            O,
        );
        let c2 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let r2 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![Proj::Index(c2)],
                mutable: false,
            },
            MUT_REF_U32,
            O,
        );
        let v0 = b.op(entry, OpKind::Deref(r0), U32, O);
        let v2 = b.op(entry, OpKind::Deref(r2), U32, O);
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v0,
                r: v2,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));
        let mut func = b.finish();
        func.verify(&table).expect("pre verify");
        let stats = run(&mut func, &table);
        func.verify(&table).expect("post verify");
        assert_eq!(
            stats.scalarized, 1,
            "constant-indexed array must scalarize in PEA"
        );
        assert!(
            !func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Aggregate { .. } | OpKind::Deref(_))),
            "constant-indexed array Aggregate and Derefs must disappear"
        );
    }

    #[test]
    fn loop_header_unpacking_supports_multi_preheader_nested_loops_and_exit_call() {
        use crate::jir::origin::CallerLocation;
        use crate::jir::semantic::CallSemantic;

        const BOOL: TypeId = TypeId(70);
        const PAIR: TypeId = TypeId(71);

        let mut table = make_table();
        let align4 = NonZeroU64::new(4).unwrap();
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: base_js(BOOL),
        });
        let mut pair_js = base_js(PAIR);
        pair_js.is_indirect = true;
        pair_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: PAIR,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 71,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(71),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(710)),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(711)),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: pair_js,
        });

        // Multi-preheader (`pre_real` passes real entry param `p_real`, `pre_virt` passes virtual
        // `Aggregate`), entering `outer_hdr` -> `inner_hdr` (nested loop!) -> `exit_bb` calling
        // `finish(d)` at shallower loop depth.
        let mut b = make_builder(vec![PAIR, BOOL, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let pre_real = b.block();
        let pre_virt = b.block();
        let outer_hdr = b.block();
        let inner_hdr = b.block();
        let inner_body = b.block();
        let outer_latch = b.block();
        let exit_bb = b.block();

        let p_real = b.param(PAIR, O);
        let p_cond = b.param(BOOL, O);
        let p_n = b.param(U32, O);

        b.terminate(
            entry,
            RTerm::Switch {
                scrut: p_cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, pre_real)],
                default: BlockTarget::bare(pre_virt),
            },
        );

        let d_out = b.block_param(outer_hdr, PAIR, O);
        let c0 = b.op(
            pre_virt,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let virt_init = b.op(
            pre_virt,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![c0, p_n],
            },
            PAIR,
            O,
        );
        b.terminate(
            pre_real,
            RTerm::Goto(BlockTarget::new(outer_hdr, vec![p_real])),
        );
        b.terminate(
            pre_virt,
            RTerm::Goto(BlockTarget::new(outer_hdr, vec![virt_init])),
        );

        let d_in = b.block_param(inner_hdr, PAIR, O);
        b.terminate(
            outer_hdr,
            RTerm::Switch {
                scrut: p_cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(1, BlockTarget::new(inner_hdr, vec![d_out]))],
                default: BlockTarget::bare(exit_bb),
            },
        );
        b.terminate(
            inner_hdr,
            RTerm::Switch {
                scrut: p_cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, inner_body)],
                default: BlockTarget::bare(outer_latch),
            },
        );

        let in_a = b.op(
            inner_body,
            OpKind::Field {
                base: d_in,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );
        let in_b = b.op(
            inner_body,
            OpKind::Field {
                base: d_in,
                variant: None,
                field: 1,
            },
            U32,
            O,
        );
        let sum = b.op(
            inner_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: in_a,
                r: in_b,
                ty: U32,
            },
            U32,
            O,
        );
        let next_in = b.op(
            inner_body,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![in_a, sum],
            },
            PAIR,
            O,
        );
        b.terminate(
            inner_body,
            RTerm::Goto(BlockTarget::new(inner_hdr, vec![next_in])),
        );
        b.terminate(
            outer_latch,
            RTerm::Goto(BlockTarget::new(outer_hdr, vec![d_in])),
        );

        let finished = b.op(
            exit_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 72,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(72),
                },
                args: vec![d_out],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        b.terminate(exit_bb, RTerm::Return(Some(finished)));

        let mut func = b.finish();
        func.verify(&table).expect("pre verify nested");
        let stats = run(&mut func, &table);
        func.verify(&table).expect("post verify nested");
        assert!(
            stats.scalarized >= 4,
            "multi-preheader outer + nested inner loop params & Aggregates must all scalarize, got {stats:?}"
        );
        for loop_bb in [outer_hdr, inner_hdr, inner_body, outer_latch] {
            assert!(
                !func.blocks[loop_bb]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Aggregate { .. })),
                "ZERO Aggregate allocations inside outer or inner loops"
            );
        }
        assert!(
            func.blocks[exit_bb]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Aggregate { ty, .. } if ty == PAIR)),
            "exit_bb must late-materialize PAIR once right before finish(d_out)"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "bundled NullNiche Option<SmallStruct>, Option<&T>, transparent wrapper, and escaping-payload fail-closed tests"
    )]
    fn pea_scalarizes_loop_carried_null_niche_option_small_struct_and_ref_slot_and_transparent_wrapper(
    ) {
        use crate::jir::origin::CallerLocation;
        use crate::jir::semantic::CallSemantic;
        use mires_object::jir::types::{
            EnumMeta, EnumTagLayout, FieldIdx, TransparentField, VariantDescriptor, VariantIdx,
            WireEnumRepr,
        };

        const BOOL: TypeId = TypeId(40);
        const REF_SCHEMA: TypeId = TypeId(41);
        const CMATCH: TypeId = TypeId(42);
        const OPT_CMATCH: TypeId = TypeId(43);
        const OPT_REF: TypeId = TypeId(44);
        const RANGE: TypeId = TypeId(45);
        const REV_RANGE: TypeId = TypeId(46);
        const CHAIN: TypeId = TypeId(47);

        let mut table = make_table();
        let align4 = NonZeroU64::new(4).unwrap();
        let align8 = NonZeroU64::new(8).unwrap();

        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: base_js(BOOL),
        });
        let mut ref_js = base_js(REF_SCHEMA);
        ref_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: REF_SCHEMA,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align8),
            js: ref_js,
        });

        let mut cmatch_js = base_js(CMATCH);
        cmatch_js.is_indirect = true;
        cmatch_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: CMATCH,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 420,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(420),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(421)),
                            ty: REF_SCHEMA,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(422)),
                            ty: U32,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align8),
            js: cmatch_js,
        });

        let mk_null_niche_opt = |id: TypeId, hash: u64, payload_ty: TypeId, needs_clone: bool| {
            let mut js = base_js(id);
            js.is_indirect = true;
            js.needs_clone = needs_clone;
            js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: StrId(100),
                                fields: IndexVec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: StrId(101),
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: payload_ty,
                                    offset: 0,
                                }]),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(16, align8),
                js,
            }
        };
        table.insert(mk_null_niche_opt(OPT_CMATCH, 430, CMATCH, true));
        table.set_specialized_enum_repr(
            OPT_CMATCH,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        table.insert(mk_null_niche_opt(OPT_REF, 440, REF_SCHEMA, false));
        table.set_specialized_enum_repr(
            OPT_REF,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );

        // Range { start: u32, end: u32 }, transparent Rev(Range), Chain { a: Rev, b: Range }
        let mut range_js = base_js(RANGE);
        range_js.is_indirect = true;
        range_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: RANGE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 450,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(450),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(451)),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(452)),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: range_js,
        });
        let mut rev_js = base_js(REV_RANGE);
        rev_js.is_indirect = true;
        rev_js.needs_clone = true;
        rev_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: RANGE,
        });
        rev_js.peeled = RANGE;
        table.insert(TypeDescriptor {
            id: REV_RANGE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 460,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(460),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(StrId(461)),
                        ty: RANGE,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: rev_js,
        });
        let mut chain_js = base_js(CHAIN);
        chain_js.is_indirect = true;
        chain_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: CHAIN,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 470,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(470),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(471)),
                            ty: REV_RANGE,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(472)),
                            ty: RANGE,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align4),
            js: chain_js,
        });

        // 1. Positive: loop-carried NullNiche `Option<ContentMatch { schema: &u32, id: u32 }>`
        //    scalarizes across both enum + payload struct in a single `partial_escape::run`.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 480,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![REF_SCHEMA, U32, BOOL],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let schema = b.param(REF_SCHEMA, O);
            let init_id = b.param(U32, O);
            let cont_flag = b.param(BOOL, O);
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let cm0 = b.op(
                entry,
                OpKind::Aggregate {
                    ty: CMATCH,
                    variant: 0,
                    active_field: None,
                    fields: vec![schema, init_id],
                },
                CMATCH,
                O,
            );
            let opt0 = b.op(
                entry,
                OpKind::Aggregate {
                    ty: OPT_CMATCH,
                    variant: 1,
                    active_field: None,
                    fields: vec![cm0],
                },
                OPT_CMATCH,
                O,
            );
            let hdr = b.block();
            let cur_opt = b.block_param(hdr, OPT_CMATCH, O);
            let acc = b.block_param(hdr, U32, O);
            b.terminate(
                entry,
                RTerm::Goto(BlockTarget::new(hdr, vec![opt0, init_id])),
            );

            let some_bb = b.block();
            let next_some = b.block();
            let next_none = b.block();
            let exit_bb = b.block();

            let tag = b.op(hdr, OpKind::Discriminant(cur_opt), U32, O);
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: tag,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(1, some_bb)],
                    default: BlockTarget::bare(exit_bb),
                },
            );
            let cm = b.op(
                some_bb,
                OpKind::Field {
                    base: cur_opt,
                    variant: Some(1),
                    field: 0,
                },
                CMATCH,
                O,
            );
            let cm_schema = b.op(
                some_bb,
                OpKind::Field {
                    base: cm,
                    variant: None,
                    field: 0,
                },
                REF_SCHEMA,
                O,
            );
            let cm_id = b.op(
                some_bb,
                OpKind::Field {
                    base: cm,
                    variant: None,
                    field: 1,
                },
                U32,
                O,
            );
            let next_id = b.op(
                some_bb,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cm_id,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(
                some_bb,
                RTerm::Switch {
                    scrut: cont_flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, next_some)],
                    default: BlockTarget::bare(next_none),
                },
            );
            let cm1 = b.op(
                next_some,
                OpKind::Aggregate {
                    ty: CMATCH,
                    variant: 0,
                    active_field: None,
                    fields: vec![cm_schema, next_id],
                },
                CMATCH,
                O,
            );
            let opt1 = b.op(
                next_some,
                OpKind::Aggregate {
                    ty: OPT_CMATCH,
                    variant: 1,
                    active_field: None,
                    fields: vec![cm1],
                },
                OPT_CMATCH,
                O,
            );
            b.terminate(
                next_some,
                RTerm::Goto(BlockTarget::new(hdr, vec![opt1, next_id])),
            );
            let opt_none = b.op(
                next_none,
                OpKind::Aggregate {
                    ty: OPT_CMATCH,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                OPT_CMATCH,
                O,
            );
            b.terminate(
                next_none,
                RTerm::Goto(BlockTarget::new(hdr, vec![opt_none, next_id])),
            );
            b.terminate(exit_bb, RTerm::Return(Some(acc)));

            let mut func = b.finish();
            func.verify(&table).expect("pre verify NullNiche CMATCH");
            let stats = run(&mut func, &table);
            func.verify(&table).expect("post verify NullNiche CMATCH");
            assert!(
                stats.scalarized >= 4,
                "loop-carried NullNiche Option<CMATCH> must scalarize across enum and payload, got {stats:?}"
            );
            for bb in [entry, hdr, some_bb, next_some, next_none] {
                assert!(
                    !func.blocks[bb]
                        .plain_ops
                        .iter()
                        .any(|op| matches!(op.kind, OpKind::Aggregate { .. })),
                    "expected zero Aggregates in bb{} after NullNiche PEA",
                    bb.0
                );
            }
        }

        // 2. Positive: `Option<&u32>` loop merge (`phi(None, Some(ptr))`) collapses its payload
        //    param directly to the invariant dominating `ptr` (no dummy `Const(Unit)` phi).
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 481,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![REF_SCHEMA, BOOL],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let ptr = b.param(REF_SCHEMA, O);
            let flag = b.param(BOOL, O);
            let opt_some = b.op(
                entry,
                OpKind::Aggregate {
                    ty: OPT_REF,
                    variant: 1,
                    active_field: None,
                    fields: vec![ptr],
                },
                OPT_REF,
                O,
            );
            let hdr = b.block();
            let cur = b.block_param(hdr, OPT_REF, O);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![opt_some])));
            let some_bb = b.block();
            let none_bb = b.block();
            let tag = b.op(hdr, OpKind::Discriminant(cur), U32, O);
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: tag,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(1, some_bb)],
                    default: BlockTarget::bare(none_bb),
                },
            );
            let p_out = b.op(
                some_bb,
                OpKind::Field {
                    base: cur,
                    variant: Some(1),
                    field: 0,
                },
                REF_SCHEMA,
                O,
            );
            let loaded = b.op(some_bb, OpKind::Deref(p_out), U32, O);
            let back_none = b.op(
                some_bb,
                OpKind::Aggregate {
                    ty: OPT_REF,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                OPT_REF,
                O,
            );
            let ret_bb = b.block();
            b.terminate(
                some_bb,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::new(1, BlockTarget::new(hdr, vec![back_none]))],
                    default: BlockTarget::bare(ret_bb),
                },
            );
            b.terminate(ret_bb, RTerm::Return(Some(loaded)));
            let z = b.op(
                none_bb,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.terminate(none_bb, RTerm::Return(Some(z)));

            let mut func = b.finish();
            func.verify(&table).expect("pre verify Option<&u32>");
            let stats = run(&mut func, &table);
            func.verify(&table).expect("post verify Option<&u32>");
            assert!(
                stats.scalarized >= 2,
                "Option<&u32> NullNiche must scalarize, got {stats:?}"
            );
            assert!(
                !func.blocks[hdr]
                    .params
                    .iter()
                    .any(|&p| func.values[p].ty == REF_SCHEMA),
                "invariant Option<&u32> payload param must collapse to dominating ptr"
            );
        }

        // 3. Positive: `Chain { a: Rev(Range), b: Range }` with transparent 1-field `Rev` wrapper
        //    scalarizes completely.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 482,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![U32, U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let s = b.param(U32, O);
            let e = b.param(U32, O);
            let r1 = b.op(
                entry,
                OpKind::Aggregate {
                    ty: RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![s, e],
                },
                RANGE,
                O,
            );
            let rev = b.op(
                entry,
                OpKind::Aggregate {
                    ty: REV_RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![r1],
                },
                REV_RANGE,
                O,
            );
            let r2 = b.op(
                entry,
                OpKind::Aggregate {
                    ty: RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![s, e],
                },
                RANGE,
                O,
            );
            let chain = b.op(
                entry,
                OpKind::Aggregate {
                    ty: CHAIN,
                    variant: 0,
                    active_field: None,
                    fields: vec![rev, r2],
                },
                CHAIN,
                O,
            );
            let p_rev = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(chain),
                    path: vec![
                        Proj::Field {
                            field: 0,
                            ty: REV_RANGE,
                        },
                        Proj::Field {
                            field: 0,
                            ty: RANGE,
                        },
                        Proj::Field { field: 1, ty: U32 },
                    ],
                    mutable: false,
                },
                MUT_REF_U32,
                O,
            );
            let v = b.op(entry, OpKind::Deref(p_rev), U32, O);
            b.terminate(entry, RTerm::Return(Some(v)));

            let mut func = b.finish();
            func.verify(&table).expect("pre verify Chain<Rev<Range>>");
            let stats = run(&mut func, &table);
            func.verify(&table).expect("post verify Chain<Rev<Range>>");
            assert!(
                stats.scalarized >= 3,
                "Chain<Rev<Range>, Range> must scalarize through transparent Rev wrapper, got {stats:?}"
            );
            assert!(
                !func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Aggregate { .. })),
                "zero Aggregates should remain after scalarizing Chain<Rev<Range>, Range>"
            );
        }

        // 4. Negative: NullNiche `Option<CMATCH>` whose `Some` payload immediately escapes as a
        //    whole object to a `Call` must fail closed (do NOT synthesize wasted `Const(Aggregate)`
        //    on the `None` branch!).
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 483,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![REF_SCHEMA, U32, BOOL],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let schema = b.param(REF_SCHEMA, O);
            let id = b.param(U32, O);
            let flag = b.param(BOOL, O);
            let b_some = b.block();
            let b_none = b.block();
            let merge = b.block();
            let opt_p = b.block_param(merge, OPT_CMATCH, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, b_some)],
                    default: BlockTarget::bare(b_none),
                },
            );
            let cm = b.op(
                b_some,
                OpKind::Aggregate {
                    ty: CMATCH,
                    variant: 0,
                    active_field: None,
                    fields: vec![schema, id],
                },
                CMATCH,
                O,
            );
            let opt_s = b.op(
                b_some,
                OpKind::Aggregate {
                    ty: OPT_CMATCH,
                    variant: 1,
                    active_field: None,
                    fields: vec![cm],
                },
                OPT_CMATCH,
                O,
            );
            b.terminate(b_some, RTerm::Goto(BlockTarget::new(merge, vec![opt_s])));
            let opt_n = b.op(
                b_none,
                OpKind::Aggregate {
                    ty: OPT_CMATCH,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                OPT_CMATCH,
                O,
            );
            b.terminate(b_none, RTerm::Goto(BlockTarget::new(merge, vec![opt_n])));

            let use_some = b.block();
            let use_none = b.block();
            let tag = b.op(merge, OpKind::Discriminant(opt_p), U32, O);
            b.terminate(
                merge,
                RTerm::Switch {
                    scrut: tag,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(1, use_some)],
                    default: BlockTarget::bare(use_none),
                },
            );
            let extracted = b.op(
                use_some,
                OpKind::Field {
                    base: opt_p,
                    variant: Some(1),
                    field: 0,
                },
                CMATCH,
                O,
            );
            let res = b.op(
                use_some,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 484,
                            },
                            instantiation: 0,
                        },
                        link_name: StrId(484),
                    },
                    args: vec![extracted],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(use_some, RTerm::Return(Some(res)));
            b.terminate(use_none, RTerm::Return(Some(id)));

            let mut func = b.finish();
            func.verify(&table).expect("pre verify neg NullNiche");
            let _stats = run(&mut func, &table);
            func.verify(&table).expect("post verify neg NullNiche");
            assert!(
                !func.blocks[b_none]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Const(ConstTree::Aggregate { .. }))),
                "escaping indirect NullNiche payload must NOT synthesize wasted Const(Aggregate) on None edge"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end BoundaryKind::Option, match_nodes zero-alloc loop, Copy(Field) backedge, Option<Slot>, Option<Rev<Range>>, and fail-closed tests"
    )]
    fn pea_allows_boundary_kind_option_and_scalarizes_match_nodes_exact_loop() {
        use crate::jir::origin::CallerLocation;
        use crate::jir::semantic::CallSemantic;
        use mires_object::jir::types::{
            EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldIdx, TransparentField,
            VariantDescriptor, VariantIdx, WireEnumRepr,
        };

        const BOOL: TypeId = TypeId(60);
        const REF_SCHEMA: TypeId = TypeId(61);
        const SLOT_REF_U32: TypeId = TypeId(62);
        const CMATCH: TypeId = TypeId(63);
        const OPT_CMATCH: TypeId = TypeId(64);
        const OPT_SLOT_REF: TypeId = TypeId(65);
        const OPT_OPAQUE: TypeId = TypeId(66);
        const OPT_EXPORT: TypeId = TypeId(67);
        const RANGE: TypeId = TypeId(68);
        const REV_RANGE: TypeId = TypeId(69);
        const OPT_REV_RANGE: TypeId = TypeId(70);

        let mut table = make_table();
        let align4 = NonZeroU64::new(4).unwrap();
        let align8 = NonZeroU64::new(8).unwrap();

        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: base_js(BOOL),
        });
        let mut ref_js = base_js(REF_SCHEMA);
        ref_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: REF_SCHEMA,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align8),
            js: ref_js,
        });
        let mut slot_ref_js = base_js(SLOT_REF_U32);
        slot_ref_js.shape = JsShape::Pointer(PointerForm::Slot);
        table.insert(TypeDescriptor {
            id: SLOT_REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align8),
            js: slot_ref_js,
        });

        let mut cmatch_js = base_js(CMATCH);
        cmatch_js.is_indirect = true;
        cmatch_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: CMATCH,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 630,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(630),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(631)),
                            ty: REF_SCHEMA,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(632)),
                            ty: U32,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align8),
            js: cmatch_js,
        });

        let mut range_js = base_js(RANGE);
        range_js.is_indirect = true;
        range_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: RANGE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 680,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(680),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(681)),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(682)),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: range_js,
        });
        let mut rev_js = base_js(REV_RANGE);
        rev_js.is_indirect = true;
        rev_js.needs_clone = true;
        rev_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: RANGE,
        });
        rev_js.peeled = RANGE;
        table.insert(TypeDescriptor {
            id: REV_RANGE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 690,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(690),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(StrId(691)),
                        ty: RANGE,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: rev_js,
        });

        let mk_opt = |id: TypeId,
                      hash: u64,
                      payload_ty: TypeId,
                      needs_clone: bool,
                      bk: EnumBoundaryKind,
                      pinned: PinnedBoundary| {
            let mut js = base_js(id);
            js.is_indirect = false;
            js.needs_clone = needs_clone;
            js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: pinned,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: StrId(200),
                                fields: IndexVec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: StrId(201),
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: payload_ty,
                                    offset: 0,
                                }]),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            boundary_kind: bk,
                            ..EnumMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(16, align8),
                js,
            }
        };

        for (id, hash, payload, nc, bk, pinned) in [
            (
                OPT_CMATCH,
                640,
                CMATCH,
                true,
                EnumBoundaryKind::Option,
                PinnedBoundary::None,
            ),
            (
                OPT_SLOT_REF,
                650,
                SLOT_REF_U32,
                false,
                EnumBoundaryKind::Option,
                PinnedBoundary::None,
            ),
            (
                OPT_OPAQUE,
                660,
                SLOT_REF_U32,
                false,
                EnumBoundaryKind::Opaque,
                PinnedBoundary::None,
            ),
            (
                OPT_EXPORT,
                670,
                SLOT_REF_U32,
                false,
                EnumBoundaryKind::Option,
                PinnedBoundary::Host,
            ),
            (
                OPT_REV_RANGE,
                700,
                REV_RANGE,
                true,
                EnumBoundaryKind::Option,
                PinnedBoundary::None,
            ),
        ] {
            table.insert(mk_opt(id, hash, payload, nc, bk, pinned));
            table.set_specialized_enum_repr(
                id,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
        }

        // 1. Positive (Gates 1 + 2): exact `ContentMatch::match_nodes` SSA loop with
        //    `EnumBoundaryKind::Option` (`NullNiche`), `v68 = Option<ContentMatch>`, `v69 = Move(v68)`,
        //    `v71 = Field(v69, Some(1), 0)`, `v72 = Copy(v71)`, and `bb1(v10: ContentMatch, v11: u32)`.
        //    ZERO `Aggregate` and ZERO `Const(Aggregate)` allocations may remain inside the loop!
        {
            let mut b = make_builder(vec![CMATCH, U32, BOOL], OPT_CMATCH);
            let bb0 = FuncBuilder::ENTRY;
            let v0 = b.param(CMATCH, O);
            let limit = b.param(U32, O);
            let flag = b.param(BOOL, O);
            let c0 = b.op(
                bb0,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                bb0,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let v9 = b.op(bb0, OpKind::Move(v0), CMATCH, O);

            let bb1 = b.block();
            let v10 = b.block_param(bb1, CMATCH, O);
            let v11 = b.block_param(bb1, U32, O);
            b.terminate(bb0, RTerm::Goto(BlockTarget::new(bb1, vec![v9, c0])));

            let bb_step = b.block();
            let bb_exit = b.block();
            let cond = b.op(
                bb1,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: v11,
                    r: limit,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                bb1,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, bb_step)],
                    default: BlockTarget::bare(bb_exit),
                },
            );

            let v26 = b.op(
                bb_step,
                OpKind::Field {
                    base: v10,
                    variant: None,
                    field: 0,
                },
                REF_SCHEMA,
                O,
            );
            let cur_id = b.op(
                bb_step,
                OpKind::Field {
                    base: v10,
                    variant: None,
                    field: 1,
                },
                U32,
                O,
            );
            let v65 = b.op(
                bb_step,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cur_id,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            let v48 = b.op(
                bb_step,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: v11,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );

            let bb15 = b.block();
            let bb14 = b.block();
            let bb10 = b.block();
            let v68 = b.block_param(bb10, OPT_CMATCH, O);
            b.terminate(
                bb_step,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, bb15)],
                    default: BlockTarget::bare(bb14),
                },
            );

            let v66 = b.op(
                bb15,
                OpKind::Aggregate {
                    ty: CMATCH,
                    variant: 0,
                    active_field: None,
                    fields: vec![v26, v65],
                },
                CMATCH,
                O,
            );
            let v67 = b.op(
                bb15,
                OpKind::Aggregate {
                    ty: OPT_CMATCH,
                    variant: 1,
                    active_field: None,
                    fields: vec![v66],
                },
                OPT_CMATCH,
                O,
            );
            b.terminate(bb15, RTerm::Goto(BlockTarget::new(bb10, vec![v67])));

            let v51 = b.op(
                bb14,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                OPT_CMATCH,
                O,
            );
            b.terminate(bb14, RTerm::Goto(BlockTarget::new(bb10, vec![v51])));

            let bb2 = b.block();
            let v69 = b.op(bb10, OpKind::Move(v68), OPT_CMATCH, O);
            b.terminate(bb10, RTerm::Goto(BlockTarget::bare(bb2)));

            let bb3 = b.block();
            let bb4 = b.block();
            let v70 = b.op(bb2, OpKind::Discriminant(v69), U32, O);
            b.terminate(
                bb2,
                RTerm::Switch {
                    scrut: v70,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(1, bb4)],
                    default: BlockTarget::bare(bb3),
                },
            );

            let ret_none = b.op(
                bb3,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                OPT_CMATCH,
                O,
            );
            b.terminate(bb3, RTerm::Return(Some(ret_none)));

            let v71 = b.op(
                bb4,
                OpKind::Field {
                    base: v69,
                    variant: Some(1),
                    field: 0,
                },
                CMATCH,
                O,
            );
            let v72 = b.op(bb4, OpKind::Copy(v71), CMATCH, O);
            b.terminate(bb4, RTerm::Goto(BlockTarget::new(bb1, vec![v72, v48])));

            let ret_some = b.op(
                bb_exit,
                OpKind::Aggregate {
                    ty: OPT_CMATCH,
                    variant: 1,
                    active_field: None,
                    fields: vec![v10],
                },
                OPT_CMATCH,
                O,
            );
            b.terminate(bb_exit, RTerm::Return(Some(ret_some)));

            let mut func = b.finish();
            func.verify(&table).expect("pre verify match_nodes");
            let stats = run(&mut func, &table);
            func.verify(&table).expect("post verify match_nodes");
            assert!(
                stats.scalarized >= 6,
                "match_nodes must scalarize Option<ContentMatch>, ContentMatch loop param, and payload, got {stats:?}"
            );
            assert!(
                !func.blocks[bb1]
                    .params
                    .iter()
                    .any(|&p| func.values[p].ty == CMATCH),
                "bb1 must unpack ContentMatch into scalar params"
            );
            for bb in [bb1, bb_step, bb15, bb14, bb10, bb2, bb4] {
                assert!(
                    !func.blocks[bb].plain_ops.iter().any(|op| matches!(
                        op.kind,
                        OpKind::Aggregate { .. } | OpKind::Const(ConstTree::Aggregate(_))
                    )),
                    "expected zero Aggregate or Const(Aggregate) allocations in loop block bb{}",
                    bb.0
                );
            }
        }

        // 2. Positive (Gate 2.1 + 2.2): even when `Option<ContentMatch>` comes from an opaque call,
        //    `v72 = Copy(Field(call_res, Some, 0))` unpacks `bb1(v10: ContentMatch)` via backward
        //    `node_has_field_access` propagation.
        {
            let mut b = make_builder(vec![CMATCH, U32], U32);
            let bb0 = FuncBuilder::ENTRY;
            let v0 = b.param(CMATCH, O);
            let limit = b.param(U32, O);
            let c0 = b.op(
                bb0,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                bb0,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let bb1 = b.block();
            let v10 = b.block_param(bb1, CMATCH, O);
            let v11 = b.block_param(bb1, U32, O);
            b.terminate(bb0, RTerm::Goto(BlockTarget::new(bb1, vec![v0, c0])));

            let bb_step = b.block();
            let bb_exit = b.block();
            let cond = b.op(
                bb1,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: v11,
                    r: limit,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                bb1,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, bb_step)],
                    default: BlockTarget::bare(bb_exit),
                },
            );
            let s = b.op(
                bb_step,
                OpKind::Field {
                    base: v10,
                    variant: None,
                    field: 0,
                },
                REF_SCHEMA,
                O,
            );
            let id = b.op(
                bb_step,
                OpKind::Field {
                    base: v10,
                    variant: None,
                    field: 1,
                },
                U32,
                O,
            );
            let next_i = b.op(
                bb_step,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: v11,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            let opt_res = b.op(
                bb_step,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 641,
                            },
                            instantiation: 0,
                        },
                        link_name: StrId(641),
                    },
                    args: vec![s, id],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OPT_CMATCH,
                O,
            );
            let bb_some = b.block();
            let d = b.op(bb_step, OpKind::Discriminant(opt_res), U32, O);
            b.terminate(
                bb_step,
                RTerm::Switch {
                    scrut: d,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(1, bb_some)],
                    default: BlockTarget::bare(bb_exit),
                },
            );
            let f_cm = b.op(
                bb_some,
                OpKind::Field {
                    base: opt_res,
                    variant: Some(1),
                    field: 0,
                },
                CMATCH,
                O,
            );
            let cp_cm = b.op(bb_some, OpKind::Copy(f_cm), CMATCH, O);
            b.terminate(
                bb_some,
                RTerm::Goto(BlockTarget::new(bb1, vec![cp_cm, next_i])),
            );

            let out_id = b.op(
                bb_exit,
                OpKind::Field {
                    base: v10,
                    variant: None,
                    field: 1,
                },
                U32,
                O,
            );
            b.terminate(bb_exit, RTerm::Return(Some(out_id)));

            let mut func = b.finish();
            func.verify(&table).expect("pre verify Copy(Field) loop");
            let stats = run(&mut func, &table);
            func.verify(&table).expect("post verify Copy(Field) loop");
            assert!(
                stats.scalarized >= 2,
                "Copy(Field) backedge must unpack loop-header ContentMatch, got {stats:?}"
            );
            assert!(
                !func.blocks[bb1]
                    .params
                    .iter()
                    .any(|&p| func.values[p].ty == CMATCH),
                "bb1 must carry scalar fields instead of boxed ContentMatch"
            );
        }

        // 3. Positive (Gate 1): `BoundaryKind::Option` `Option<Slot>` (`OPT_SLOT_REF`) diamond
        //    scalarizes into `(tag, slot_ref)` with zero enum aggregates; `OPT_OPAQUE` and
        //    `OPT_EXPORT` fail closed.
        let run_opt_slot_diamond = |opt_ty: TypeId| {
            let mut b = make_builder(vec![SLOT_REF_U32, BOOL], U32);
            let entry = FuncBuilder::ENTRY;
            let slot_p = b.param(SLOT_REF_U32, O);
            let flag = b.param(BOOL, O);
            let b_some = b.block();
            let b_none = b.block();
            let merge = b.block();
            let opt_p = b.block_param(merge, opt_ty, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, b_some)],
                    default: BlockTarget::bare(b_none),
                },
            );
            let some_v = b.op(
                b_some,
                OpKind::Aggregate {
                    ty: opt_ty,
                    variant: 1,
                    active_field: None,
                    fields: vec![slot_p],
                },
                opt_ty,
                O,
            );
            b.terminate(b_some, RTerm::Goto(BlockTarget::new(merge, vec![some_v])));
            let none_v = b.op(
                b_none,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                opt_ty,
                O,
            );
            b.terminate(b_none, RTerm::Goto(BlockTarget::new(merge, vec![none_v])));
            let use_some = b.block();
            let use_none = b.block();
            let tag = b.op(merge, OpKind::Discriminant(opt_p), U32, O);
            b.terminate(
                merge,
                RTerm::Switch {
                    scrut: tag,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(1, use_some)],
                    default: BlockTarget::bare(use_none),
                },
            );
            let extracted = b.op(
                use_some,
                OpKind::Field {
                    base: opt_p,
                    variant: Some(1),
                    field: 0,
                },
                SLOT_REF_U32,
                O,
            );
            let loaded = b.op(use_some, OpKind::Deref(extracted), U32, O);
            b.terminate(use_some, RTerm::Return(Some(loaded)));
            let z = b.op(
                use_none,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.terminate(use_none, RTerm::Return(Some(z)));
            let mut func = b.finish();
            func.verify(&table).expect("pre verify opt_slot");
            let stats = run(&mut func, &table);
            func.verify(&table).expect("post verify opt_slot");
            (func, stats, b_some, merge)
        };

        let (func_ok, stats_ok, b_some_ok, merge_ok) = run_opt_slot_diamond(OPT_SLOT_REF);
        assert!(
            stats_ok.scalarized >= 3,
            "BoundaryKind::Option Option<Slot> must scalarize, got {stats_ok:?}"
        );
        assert!(
            !func_ok.blocks[b_some_ok]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Aggregate { .. }))
                && !func_ok.blocks[merge_ok]
                    .params
                    .iter()
                    .any(|&p| func_ok.values[p].ty == OPT_SLOT_REF),
            "Option<Slot> must scalarize across diamond merge"
        );
        for (label, bad_ty) in [
            ("EnumBoundaryKind::Opaque", OPT_OPAQUE),
            ("PinnedBoundary::Export Option", OPT_EXPORT),
        ] {
            let (_, stats_bad, _, _) = run_opt_slot_diamond(bad_ty);
            assert_eq!(stats_bad.scalarized, 0, "{label} must fail closed");
        }

        // 4. Positive (Gate 1 + transparent Const cascade): `BoundaryKind::Option`
        //    `Option<Rev<Range>>` cascades cleanly across rounds with zero Aggregates left.
        {
            let mut b = make_builder(vec![U32, U32, BOOL], U32);
            let entry = FuncBuilder::ENTRY;
            let a = b.param(U32, O);
            let b_end = b.param(U32, O);
            let flag = b.param(BOOL, O);
            let b_some = b.block();
            let b_none = b.block();
            let merge = b.block();
            let opt_p = b.block_param(merge, OPT_REV_RANGE, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, b_some)],
                    default: BlockTarget::bare(b_none),
                },
            );
            let r = b.op(
                b_some,
                OpKind::Aggregate {
                    ty: RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![a, b_end],
                },
                RANGE,
                O,
            );
            let rev = b.op(
                b_some,
                OpKind::Aggregate {
                    ty: REV_RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![r],
                },
                REV_RANGE,
                O,
            );
            let some_v = b.op(
                b_some,
                OpKind::Aggregate {
                    ty: OPT_REV_RANGE,
                    variant: 1,
                    active_field: None,
                    fields: vec![rev],
                },
                OPT_REV_RANGE,
                O,
            );
            b.terminate(b_some, RTerm::Goto(BlockTarget::new(merge, vec![some_v])));
            let none_v = b.op(
                b_none,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
                OPT_REV_RANGE,
                O,
            );
            b.terminate(b_none, RTerm::Goto(BlockTarget::new(merge, vec![none_v])));
            let use_some = b.block();
            let use_none = b.block();
            let tag = b.op(merge, OpKind::Discriminant(opt_p), U32, O);
            b.terminate(
                merge,
                RTerm::Switch {
                    scrut: tag,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(1, use_some)],
                    default: BlockTarget::bare(use_none),
                },
            );
            let rev_out = b.op(
                use_some,
                OpKind::Field {
                    base: opt_p,
                    variant: Some(1),
                    field: 0,
                },
                REV_RANGE,
                O,
            );
            let rng_out = b.op(
                use_some,
                OpKind::Field {
                    base: rev_out,
                    variant: None,
                    field: 0,
                },
                RANGE,
                O,
            );
            let start_out = b.op(
                use_some,
                OpKind::Field {
                    base: rng_out,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            b.terminate(use_some, RTerm::Return(Some(start_out)));
            let z = b.op(
                use_none,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.terminate(use_none, RTerm::Return(Some(z)));

            let mut func = b.finish();
            func.verify(&table).expect("pre verify Option<Rev<Range>>");
            let stats = run(&mut func, &table);
            func.verify(&table).expect("post verify Option<Rev<Range>>");
            assert!(
                stats.scalarized >= 5,
                "Option<Rev<Range>> must cascade cleanly across rounds, got {stats:?}"
            );
            for bb in [b_some, b_none, merge, use_some] {
                assert!(
                    !func.blocks[bb].plain_ops.iter().any(|op| matches!(
                        op.kind,
                        OpKind::Aggregate { .. } | OpKind::Const(ConstTree::Aggregate(_))
                    )),
                    "zero Aggregates or Const(Aggregate) should remain in bb{}",
                    bb.0
                );
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds full loop-carried Option::take JIR fixture and verifies before/after under interpreter"
    )]
    fn option_take_inside_loop_carried_struct_snapshots_before_store_through() {
        use crate::jir::interns::Interns;
        use mires_object::jir::types::{EnumMeta, EnumTagLayout, StructMeta, VariantDescriptor};

        const BOOL: TypeId = TypeId(70);
        const I32: TypeId = TypeId(71);
        const OPT_U32: TypeId = TypeId(72);
        const DECODE: TypeId = TypeId(73);
        const MUT_REF_DECODE: TypeId = TypeId(74);
        const MUT_REF_OPT: TypeId = TypeId(75);

        let mut table = make_table();
        let align4 = NonZeroU64::new(4).unwrap();
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: base_js(BOOL),
        });
        let mut i32_js = base_js(I32);
        i32_js.shape = JsShape::Int(IntFacts {
            signed: true,
            width: IntWidth::W32,
        });
        table.insert(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: i32_js,
        });
        let mut opt_js = base_js(OPT_U32);
        opt_js.is_indirect = true;
        opt_js.needs_clone = true;
        opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        table.insert(TypeDescriptor {
            id: OPT_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 72,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: StrId(720),
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: StrId(721),
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: U32,
                                offset: 4,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: opt_js,
        });
        let mut dec_js = base_js(DECODE);
        dec_js.is_indirect = true;
        dec_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: DECODE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 73,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(73),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(730)),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(731)),
                            ty: OPT_U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: dec_js,
        });
        let mut ref_dec_js = base_js(MUT_REF_DECODE);
        ref_dec_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: MUT_REF_DECODE,
            name: None,
            kind: TypeKind::Reference {
                pointee: DECODE,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_dec_js,
        });
        let mut ref_opt_js = base_js(MUT_REF_OPT);
        ref_opt_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: MUT_REF_OPT,
            name: None,
            kind: TypeKind::Reference {
                pointee: OPT_U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_opt_js,
        });

        // Models `DecodeUtf16::buf` / `Peekable::peeked` `Option::take(&mut self.buf)` inside a
        // 2-iteration loop:
        //   v_old = Field(Deref(self_ptr), 1);
        //   StoreThrough(BorrowView(self_ptr, [Deref, Field(1)]), Const(None));
        //   match Discriminant(v_old) { Some => acc += Field(v_old, Some, 0), None => acc += 100 }
        // Iteration 0 MUST observe `Some(init_buf)`, iteration 1 MUST observe `None` -> `init_buf + 100`!
        let mut b = make_builder(vec![U32], U32);
        let entry = FuncBuilder::ENTRY;
        let hdr = b.block();
        let body = b.block();
        let arm_some = b.block();
        let arm_none = b.block();
        let exit = b.block();

        let init_buf = b.param(U32, O);
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c1 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c2 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c100 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 100,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let opt_init = b.op(
            entry,
            OpKind::Aggregate {
                ty: OPT_U32,
                variant: 1,
                active_field: None,
                fields: vec![init_buf],
            },
            OPT_U32,
            O,
        );
        let dec_init = b.op(
            entry,
            OpKind::Aggregate {
                ty: DECODE,
                variant: 0,
                active_field: None,
                fields: vec![c0, opt_init],
            },
            DECODE,
            O,
        );
        let cell = b.cell(DECODE, true, O);
        b.effect(entry, OpKind::CellAlloc(cell), O);
        b.effect(entry, OpKind::CellStore { cell, v: dec_init }, O);
        let i_p = b.block_param(hdr, U32, O);
        let acc_p = b.block_param(hdr, U32, O);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![c0, c0])));

        let cond = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i_p,
                r: c2,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::bare(exit),
            },
        );

        let self_ptr = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![],
                mutable: true,
            },
            MUT_REF_DECODE,
            O,
        );
        let self_val = b.op(body, OpKind::Deref(self_ptr), DECODE, O);
        let v_old = b.op(
            body,
            OpKind::Field {
                base: self_val,
                variant: None,
                field: 1,
            },
            OPT_U32,
            O,
        );
        let buf_ptr = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(self_ptr),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: OPT_U32,
                    },
                ],
                mutable: true,
            },
            MUT_REF_OPT,
            O,
        );
        let none_v = b.op(
            body,
            OpKind::Const(ConstTree::Variant {
                variant: VariantIdx(0),
                fields: vec![],
            }),
            OPT_U32,
            O,
        );
        b.effect(
            body,
            OpKind::StoreThrough {
                ptr: buf_ptr,
                v: none_v,
            },
            O,
        );
        let discr = b.op(body, OpKind::Discriminant(v_old), I32, O);
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i_p,
                r: c1,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: I32,
                cases: vec![SwitchCase::bare(1, arm_some)],
                default: BlockTarget::bare(arm_none),
            },
        );

        let payload = b.op(
            arm_some,
            OpKind::Field {
                base: v_old,
                variant: Some(1),
                field: 0,
            },
            U32,
            O,
        );
        let acc_some = b.op(
            arm_some,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc_p,
                r: payload,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            arm_some,
            RTerm::Goto(BlockTarget::new(hdr, vec![next_i, acc_some])),
        );

        let acc_none = b.op(
            arm_none,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc_p,
                r: c100,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            arm_none,
            RTerm::Goto(BlockTarget::new(hdr, vec![next_i, acc_none])),
        );
        b.terminate(exit, RTerm::Return(Some(acc_p)));

        let before = b.finish();
        before.verify(&table).expect("pre verify Option::take");
        let mut after = before.clone();
        let stats = run(&mut after, &table);
        after.verify(&table).expect("post verify Option::take");
        assert!(
            stats.scalarized >= 3,
            "Option::take loop struct and snapshot must scalarize cleanly, got {stats:?}"
        );
        assert!(
            !after
                .blocks
                .iter()
                .any(|blk| blk.plain_ops.iter().any(|op| matches!(
                    op.kind,
                    OpKind::Aggregate { .. } | OpKind::StoreThrough { .. } | OpKind::CellAlloc(_)
                ))),
            "Option::take loop struct must leave zero Aggregate/StoreThrough/CellAlloc"
        );

        let interns = Interns::default();
        for input in [0u32, 7, 42] {
            let arg = mires_interp::Value::from_int(
                u128::from(input),
                mires_interp::IntWidth::W32,
                false,
            );
            let verdict = crate::lower::ssa::check::compare_funcs(
                &before,
                &after,
                &table,
                &interns,
                &BTreeMap::new(),
                &[(arg.clone(), None)],
                500,
            );
            assert!(
                matches!(verdict, crate::lower::ssa::check::Verdict::Agree),
                "Option::take snapshot diverged for input {input}: {verdict:?}"
            );
            let hook = |_c: &mires_object::jir::semantic::DirectItemRef,
                        _a: Vec<mires_interp::Value>|
             -> Result<mires_interp::Value, mires_interp::Trap> {
                Err(mires_interp::Trap::Hook("unexpected call".to_owned()))
            };
            let hooks = mires_interp::Hooks::new(&hook);
            let mut heap = mires_interp::Heap::new();
            let mut interp =
                mires_interp::ReprInterpreter::new(&after, &table, &interns, &hooks, &mut heap);
            let out = interp.run(vec![arg]).expect("interp after Option::take");
            assert_eq!(
                out,
                mires_interp::Value::from_int(
                    u128::from(input + 100),
                    mires_interp::IntWidth::W32,
                    false
                ),
                "Option::take must observe pre-mutation Some({input}) then None (+100)"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "interpreter-verified positive and fail-closed negative tests for 2-level nested Option<Struct> PEA"
    )]
    fn nested_chain_rev_range_and_flatmap_scalarize_and_fail_closed_in_interpreter() {
        use crate::jir::interns::Interns;
        use mires_object::jir::types::{
            EnumMeta, EnumTagLayout, StructMeta, TransparentField, VariantDescriptor,
        };

        const BOOL: TypeId = TypeId(80);
        const I32: TypeId = TypeId(81);
        const RANGE: TypeId = TypeId(82);
        const REV_RANGE: TypeId = TypeId(83);
        const OPT_REV_RANGE: TypeId = TypeId(84);
        const OPT_RANGE: TypeId = TypeId(85);
        const CHAIN: TypeId = TypeId(86);
        const MUT_REF_CHAIN: TypeId = TypeId(87);
        const MUT_REF_OPT_REV: TypeId = TypeId(88);
        const MUT_REF_OPT_RANGE: TypeId = TypeId(89);
        const MUT_REF_REV: TypeId = TypeId(90);
        const MUT_REF_RANGE: TypeId = TypeId(91);
        const FLATMAP: TypeId = TypeId(92);
        const MUT_REF_FLATMAP: TypeId = TypeId(93);

        let mut table = make_table();
        let align4 = NonZeroU64::new(4).unwrap();
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: base_js(BOOL),
        });
        let mut i32_js = base_js(I32);
        i32_js.shape = JsShape::Int(IntFacts {
            signed: true,
            width: IntWidth::W32,
        });
        table.insert(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: i32_js,
        });
        let mut range_js = base_js(RANGE);
        range_js.is_indirect = true;
        range_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: RANGE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 82,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(82),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(820)),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(821)),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: range_js,
        });
        let mut rev_js = base_js(REV_RANGE);
        rev_js.peeled = RANGE;
        rev_js.is_indirect = true;
        rev_js.needs_clone = true;
        rev_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: RANGE,
        });
        table.insert(TypeDescriptor {
            id: REV_RANGE,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 83,
                },
                args: vec![RANGE],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(83),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: RANGE,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: rev_js,
        });
        for (opt_id, hash, inner_ty) in
            [(OPT_REV_RANGE, 84u64, REV_RANGE), (OPT_RANGE, 85u64, RANGE)]
        {
            let mut opt_js = base_js(opt_id);
            opt_js.is_indirect = false;
            opt_js.needs_clone = true;
            opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            table.insert(TypeDescriptor {
                id: opt_id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    args: vec![inner_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: StrId(840),
                                logical_discr: 0,
                                fields: IndexVec::new(),
                            },
                            VariantDescriptor {
                                name: StrId(841),
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: inner_ty,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(12, align4),
                js: opt_js,
            });
            table.set_specialized_enum_repr(
                opt_id,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
        }
        let mut chain_js = base_js(CHAIN);
        chain_js.is_indirect = true;
        chain_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: CHAIN,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 86,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(86),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(860)),
                            ty: OPT_REV_RANGE,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(861)),
                            ty: OPT_RANGE,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, align4),
            js: chain_js,
        });
        let mut fm_js = base_js(FLATMAP);
        fm_js.is_indirect = true;
        fm_js.needs_clone = true;
        table.insert(TypeDescriptor {
            id: FLATMAP,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 92,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(92),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(920)),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(StrId(921)),
                            ty: OPT_RANGE,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align4),
            js: fm_js,
        });
        for (ref_id, pt, form) in [
            (MUT_REF_CHAIN, CHAIN, PointerForm::Thin),
            (MUT_REF_OPT_REV, OPT_REV_RANGE, PointerForm::Slot),
            (MUT_REF_OPT_RANGE, OPT_RANGE, PointerForm::Slot),
            (MUT_REF_REV, REV_RANGE, PointerForm::Thin),
            (MUT_REF_RANGE, RANGE, PointerForm::Thin),
            (MUT_REF_FLATMAP, FLATMAP, PointerForm::Thin),
        ] {
            let mut rjs = base_js(ref_id);
            rjs.shape = JsShape::Pointer(form);
            table.insert(TypeDescriptor {
                id: ref_id,
                name: None,
                kind: TypeKind::Reference {
                    pointee: pt,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, align4),
                js: rjs,
            });
        }

        let interns = Interns::default();

        // 1. Positive (`preact` `find_matching_index` `Chain<Rev<Range>, Range>`):
        //    Checks `Discriminant(Deref(a_ptr))`, borrows `&mut Rev<Range>` -> `&mut Range`,
        //    mutates `end -= 1` in a loop, clears `*a_ptr = None`, then sums `b: Option<Range>`.
        {
            let mut b = make_builder(vec![U32, U32], U32);
            let entry = FuncBuilder::ENTRY;
            let loop_a = b.block();
            let clear_a = b.block();
            let check_b = b.block();
            let loop_b = b.block();
            let exit = b.block();

            let end_a = b.param(U32, O);
            let end_b = b.param(U32, O);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let r_a = b.op(
                entry,
                OpKind::Aggregate {
                    ty: RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![c0, end_a],
                },
                RANGE,
                O,
            );
            let rev_a = b.op(
                entry,
                OpKind::Aggregate {
                    ty: REV_RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![r_a],
                },
                REV_RANGE,
                O,
            );
            let opt_a = b.op(
                entry,
                OpKind::Aggregate {
                    ty: OPT_REV_RANGE,
                    variant: 1,
                    active_field: None,
                    fields: vec![rev_a],
                },
                OPT_REV_RANGE,
                O,
            );
            let r_b = b.op(
                entry,
                OpKind::Aggregate {
                    ty: RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![c0, end_b],
                },
                RANGE,
                O,
            );
            let opt_b = b.op(
                entry,
                OpKind::Aggregate {
                    ty: OPT_RANGE,
                    variant: 1,
                    active_field: None,
                    fields: vec![r_b],
                },
                OPT_RANGE,
                O,
            );
            let chain_agg = b.op(
                entry,
                OpKind::Aggregate {
                    ty: CHAIN,
                    variant: 0,
                    active_field: None,
                    fields: vec![opt_a, opt_b],
                },
                CHAIN,
                O,
            );
            let cell = b.cell(CHAIN, true, O);
            b.effect(entry, OpKind::CellAlloc(cell), O);
            b.effect(entry, OpKind::CellStore { cell, v: chain_agg }, O);
            let chain_mut = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: vec![],
                    mutable: true,
                },
                MUT_REF_CHAIN,
                O,
            );
            let a_ptr = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(chain_mut),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: OPT_REV_RANGE,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_OPT_REV,
                O,
            );
            // Real MIR pattern: `Deref(a_ptr)` followed by `Discriminant`!
            let a_val = b.op(entry, OpKind::Deref(a_ptr), OPT_REV_RANGE, O);
            let a_discr = b.op(entry, OpKind::Discriminant(a_val), I32, O);
            let acc_a = b.block_param(loop_a, U32, O);
            let acc_b_in = b.block_param(check_b, U32, O);
            let acc_b = b.block_param(loop_b, U32, O);
            let ret_v = b.block_param(exit, U32, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: a_discr,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::new(1, BlockTarget::new(loop_a, vec![c0]))],
                    default: BlockTarget::new(check_b, vec![c0]),
                },
            );

            let rev_ptr = b.op(
                loop_a,
                OpKind::BorrowView {
                    root: Root::Value(a_ptr),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: REV_RANGE,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_REV,
                O,
            );
            let ra_ptr = b.op(
                loop_a,
                OpKind::BorrowView {
                    root: Root::Value(rev_ptr),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: RANGE,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_RANGE,
                O,
            );
            let ra_start_p = b.op(
                loop_a,
                OpKind::BorrowView {
                    root: Root::Value(ra_ptr),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                    mutable: false,
                },
                MUT_REF_U32,
                O,
            );
            let ra_end_p = b.op(
                loop_a,
                OpKind::BorrowView {
                    root: Root::Value(ra_ptr),
                    path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            let ra_s = b.op(loop_a, OpKind::Deref(ra_start_p), U32, O);
            let ra_e = b.op(loop_a, OpKind::Deref(ra_end_p), U32, O);
            let ra_more = b.op(
                loop_a,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: ra_s,
                    r: ra_e,
                    ty: U32,
                },
                BOOL,
                O,
            );
            let step_a = b.block();
            b.terminate(
                loop_a,
                RTerm::Switch {
                    scrut: ra_more,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, step_a)],
                    default: BlockTarget::bare(clear_a),
                },
            );
            let new_e = b.op(
                step_a,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: ra_e,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.effect(
                step_a,
                OpKind::StoreThrough {
                    ptr: ra_end_p,
                    v: new_e,
                },
                O,
            );
            let next_acc_a = b.op(
                step_a,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc_a,
                    r: new_e,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(
                step_a,
                RTerm::Goto(BlockTarget::new(loop_a, vec![next_acc_a])),
            );

            let none_a = b.op(
                clear_a,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: vec![],
                }),
                OPT_REV_RANGE,
                O,
            );
            b.effect(
                clear_a,
                OpKind::StoreThrough {
                    ptr: a_ptr,
                    v: none_a,
                },
                O,
            );
            b.terminate(clear_a, RTerm::Goto(BlockTarget::new(check_b, vec![acc_a])));

            let b_ptr = b.op(
                check_b,
                OpKind::BorrowView {
                    root: Root::Value(chain_mut),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: OPT_RANGE,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_OPT_RANGE,
                O,
            );
            let b_val = b.op(check_b, OpKind::Deref(b_ptr), OPT_RANGE, O);
            let b_discr = b.op(check_b, OpKind::Discriminant(b_val), I32, O);
            b.terminate(
                check_b,
                RTerm::Switch {
                    scrut: b_discr,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::new(1, BlockTarget::new(loop_b, vec![acc_b_in]))],
                    default: BlockTarget::new(exit, vec![acc_b_in]),
                },
            );

            let rb_s_p = b.op(
                loop_b,
                OpKind::BorrowView {
                    root: Root::Value(b_ptr),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: RANGE,
                        },
                        Proj::Field { field: 0, ty: U32 },
                    ],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            let rb_e_p = b.op(
                loop_b,
                OpKind::BorrowView {
                    root: Root::Value(b_ptr),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: RANGE,
                        },
                        Proj::Field { field: 1, ty: U32 },
                    ],
                    mutable: false,
                },
                MUT_REF_U32,
                O,
            );
            let rb_s = b.op(loop_b, OpKind::Deref(rb_s_p), U32, O);
            let rb_e = b.op(loop_b, OpKind::Deref(rb_e_p), U32, O);
            let rb_more = b.op(
                loop_b,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: rb_s,
                    r: rb_e,
                    ty: U32,
                },
                BOOL,
                O,
            );
            let step_b = b.block();
            b.terminate(
                loop_b,
                RTerm::Switch {
                    scrut: rb_more,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, step_b)],
                    default: BlockTarget::new(exit, vec![acc_b]),
                },
            );
            let next_s = b.op(
                step_b,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: rb_s,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.effect(
                step_b,
                OpKind::StoreThrough {
                    ptr: rb_s_p,
                    v: next_s,
                },
                O,
            );
            let next_acc_b = b.op(
                step_b,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc_b,
                    r: rb_s,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(
                step_b,
                RTerm::Goto(BlockTarget::new(loop_b, vec![next_acc_b])),
            );
            b.terminate(exit, RTerm::Return(Some(ret_v)));

            let before = b.finish();
            before
                .verify(&table)
                .expect("pre verify Chain<Rev<Range>, Range>");
            let mut after = before.clone();
            let stats = run(&mut after, &table);
            after
                .verify(&table)
                .expect("post verify Chain<Rev<Range>, Range>");
            assert!(
                stats.scalarized >= 6,
                "Chain<Rev<Range>, Range> with Deref(a_ptr)->Discriminant must scalarize completely, got {stats:?}"
            );
            assert!(
                !after
                    .blocks
                    .iter()
                    .any(|blk| blk.plain_ops.iter().any(|op| matches!(
                        op.kind,
                        OpKind::Aggregate { .. }
                            | OpKind::StoreThrough { .. }
                            | OpKind::CellAlloc(_)
                    ))),
                "zero Aggregate/StoreThrough/CellAlloc may survive in Chain<Rev<Range>, Range>"
            );
            for (ea, eb) in [(0u32, 0u32), (4, 3), (5, 0)] {
                let args = vec![
                    (
                        mires_interp::Value::from_int(
                            u128::from(ea),
                            mires_interp::IntWidth::W32,
                            false,
                        ),
                        None,
                    ),
                    (
                        mires_interp::Value::from_int(
                            u128::from(eb),
                            mires_interp::IntWidth::W32,
                            false,
                        ),
                        None,
                    ),
                ];
                let v = crate::lower::ssa::check::compare_funcs(
                    &before,
                    &after,
                    &table,
                    &interns,
                    &BTreeMap::new(),
                    &args,
                    500,
                );
                assert!(
                    matches!(v, crate::lower::ssa::check::Verdict::Agree),
                    "Chain<Rev<Range>, Range> diverged for ({ea}, {eb}): {v:?}"
                );
            }
        }

        // 2. Positive (`FlatMap` with initially `None` `frontiter: Option<Range>` populated via
        //    `StoreThrough(Some(Range))`, mutated via `start += 1`, and cleared to `None`):
        {
            let mut b = make_builder(vec![U32, U32], U32);
            let entry = FuncBuilder::ENTRY;
            let hdr = b.block();
            let has_front = b.block();
            let step_front = b.block();
            let clear_front = b.block();
            let refill = b.block();
            let exit = b.block();

            let outer_n = b.param(U32, O);
            let inner_n = b.param(U32, O);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let front_none = b.op(
                entry,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: vec![],
                }),
                OPT_RANGE,
                O,
            );
            let fm_agg = b.op(
                entry,
                OpKind::Aggregate {
                    ty: FLATMAP,
                    variant: 0,
                    active_field: None,
                    fields: vec![outer_n, front_none],
                },
                FLATMAP,
                O,
            );
            let cell = b.cell(FLATMAP, true, O);
            b.effect(entry, OpKind::CellAlloc(cell), O);
            b.effect(entry, OpKind::CellStore { cell, v: fm_agg }, O);
            let fm_mut = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: vec![],
                    mutable: true,
                },
                MUT_REF_FLATMAP,
                O,
            );
            let cnt_ptr = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(fm_mut),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            let front_ptr = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(fm_mut),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: OPT_RANGE,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_OPT_RANGE,
                O,
            );
            let acc_p = b.block_param(hdr, U32, O);
            b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![c0])));

            let fv = b.op(hdr, OpKind::Deref(front_ptr), OPT_RANGE, O);
            let fd = b.op(hdr, OpKind::Discriminant(fv), I32, O);
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: fd,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(1, has_front)],
                    default: BlockTarget::bare(refill),
                },
            );

            let fs_p = b.op(
                has_front,
                OpKind::BorrowView {
                    root: Root::Value(front_ptr),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: RANGE,
                        },
                        Proj::Field { field: 0, ty: U32 },
                    ],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            let fe_p = b.op(
                has_front,
                OpKind::BorrowView {
                    root: Root::Value(front_ptr),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: RANGE,
                        },
                        Proj::Field { field: 1, ty: U32 },
                    ],
                    mutable: false,
                },
                MUT_REF_U32,
                O,
            );
            let fs = b.op(has_front, OpKind::Deref(fs_p), U32, O);
            let fe = b.op(has_front, OpKind::Deref(fe_p), U32, O);
            let f_more = b.op(
                has_front,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: fs,
                    r: fe,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                has_front,
                RTerm::Switch {
                    scrut: f_more,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, step_front)],
                    default: BlockTarget::bare(clear_front),
                },
            );

            let next_fs = b.op(
                step_front,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: fs,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.effect(
                step_front,
                OpKind::StoreThrough {
                    ptr: fs_p,
                    v: next_fs,
                },
                O,
            );
            let next_acc = b.op(
                step_front,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc_p,
                    r: fs,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(
                step_front,
                RTerm::Goto(BlockTarget::new(hdr, vec![next_acc])),
            );

            let clear_none = b.op(
                clear_front,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: vec![],
                }),
                OPT_RANGE,
                O,
            );
            b.effect(
                clear_front,
                OpKind::StoreThrough {
                    ptr: front_ptr,
                    v: clear_none,
                },
                O,
            );
            b.terminate(clear_front, RTerm::Goto(BlockTarget::bare(refill)));

            let rem = b.op(refill, OpKind::Deref(cnt_ptr), U32, O);
            let has_outer = b.op(
                refill,
                OpKind::Binary {
                    op: BinaryOp::Gt,
                    l: rem,
                    r: c0,
                    ty: U32,
                },
                BOOL,
                O,
            );
            let do_refill = b.block();
            b.terminate(
                refill,
                RTerm::Switch {
                    scrut: has_outer,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, do_refill)],
                    default: BlockTarget::bare(exit),
                },
            );
            let next_rem = b.op(
                do_refill,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: rem,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.effect(
                do_refill,
                OpKind::StoreThrough {
                    ptr: cnt_ptr,
                    v: next_rem,
                },
                O,
            );
            let new_rng = b.op(
                do_refill,
                OpKind::Aggregate {
                    ty: RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![c0, inner_n],
                },
                RANGE,
                O,
            );
            let new_some = b.op(
                do_refill,
                OpKind::Aggregate {
                    ty: OPT_RANGE,
                    variant: 1,
                    active_field: None,
                    fields: vec![new_rng],
                },
                OPT_RANGE,
                O,
            );
            b.effect(
                do_refill,
                OpKind::StoreThrough {
                    ptr: front_ptr,
                    v: new_some,
                },
                O,
            );
            b.terminate(do_refill, RTerm::Goto(BlockTarget::new(hdr, vec![acc_p])));
            b.terminate(exit, RTerm::Return(Some(acc_p)));

            let before = b.finish();
            before.verify(&table).expect("pre verify FlatMap");
            let mut after = before.clone();
            let stats = run(&mut after, &table);
            after.verify(&table).expect("post verify FlatMap");
            assert!(
                stats.scalarized >= 5,
                "FlatMap with Const(None) frontiter + StoreThrough(Some(Range)) must scalarize completely, got {stats:?}"
            );
            assert!(
                !after
                    .blocks
                    .iter()
                    .any(|blk| blk.plain_ops.iter().any(|op| matches!(
                        op.kind,
                        OpKind::Aggregate { .. }
                            | OpKind::StoreThrough { .. }
                            | OpKind::CellAlloc(_)
                    ))),
                "zero Aggregate/StoreThrough/CellAlloc may survive in FlatMap"
            );
            for (o_n, i_n) in [(0u32, 3u32), (3, 4), (2, 0)] {
                let args = vec![
                    (
                        mires_interp::Value::from_int(
                            u128::from(o_n),
                            mires_interp::IntWidth::W32,
                            false,
                        ),
                        None,
                    ),
                    (
                        mires_interp::Value::from_int(
                            u128::from(i_n),
                            mires_interp::IntWidth::W32,
                            false,
                        ),
                        None,
                    ),
                ];
                let v = crate::lower::ssa::check::compare_funcs(
                    &before,
                    &after,
                    &table,
                    &interns,
                    &BTreeMap::new(),
                    &args,
                    500,
                );
                assert!(
                    matches!(v, crate::lower::ssa::check::Verdict::Agree),
                    "FlatMap diverged for ({o_n}, {i_n}): {v:?}"
                );
            }
        }

        // 3. Negative (fail-closed): `Deref(a_ptr)` on `Option<Rev<Range>>` read by `Discriminant`
        //    AFTER `StoreThrough(a_ptr, None)` MUST fail closed so it still observes the
        //    pre-mutation `Some` discriminant (never miscompiled to `None`)!
        {
            let mut b = make_builder(vec![U32], U32);
            let entry = FuncBuilder::ENTRY;
            let end_a = b.param(U32, O);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let r_a = b.op(
                entry,
                OpKind::Aggregate {
                    ty: RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![c0, end_a],
                },
                RANGE,
                O,
            );
            let rev_a = b.op(
                entry,
                OpKind::Aggregate {
                    ty: REV_RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![r_a],
                },
                REV_RANGE,
                O,
            );
            let opt_a = b.op(
                entry,
                OpKind::Aggregate {
                    ty: OPT_REV_RANGE,
                    variant: 1,
                    active_field: None,
                    fields: vec![rev_a],
                },
                OPT_REV_RANGE,
                O,
            );
            let opt_b = b.op(
                entry,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: vec![],
                }),
                OPT_RANGE,
                O,
            );
            let chain_agg = b.op(
                entry,
                OpKind::Aggregate {
                    ty: CHAIN,
                    variant: 0,
                    active_field: None,
                    fields: vec![opt_a, opt_b],
                },
                CHAIN,
                O,
            );
            let chain_mut = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(chain_agg),
                    path: vec![],
                    mutable: true,
                },
                MUT_REF_CHAIN,
                O,
            );
            let a_ptr = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(chain_mut),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: OPT_REV_RANGE,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_OPT_REV,
                O,
            );
            let a_old = b.op(entry, OpKind::Deref(a_ptr), OPT_REV_RANGE, O);
            let none_a = b.op(
                entry,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: vec![],
                }),
                OPT_REV_RANGE,
                O,
            );
            b.effect(
                entry,
                OpKind::StoreThrough {
                    ptr: a_ptr,
                    v: none_a,
                },
                O,
            );
            let d = b.op(entry, OpKind::Discriminant(a_old), U32, O);
            b.terminate(entry, RTerm::Return(Some(d)));

            let before = b.finish();
            before.verify(&table).expect("pre verify fail-closed deref");
            let mut after = before.clone();
            let _stats = run(&mut after, &table);
            after.verify(&table).expect("post verify fail-closed deref");
            let arg = mires_interp::Value::from_int(5, mires_interp::IntWidth::W32, false);
            let v = crate::lower::ssa::check::compare_funcs(
                &before,
                &after,
                &table,
                &interns,
                &BTreeMap::new(),
                &[(arg, None)],
                500,
            );
            assert!(
                matches!(v, crate::lower::ssa::check::Verdict::Agree),
                "post-mutation Discriminant(Deref(a_ptr)) must fail closed and agree in interpreter: {v:?}"
            );
        }

        // 4. Wave 6 Task 5b (`set_styles` `FlatMap` shape):
        //    `frontiter` initialized via empty `OpKind::Aggregate { variant: 0, fields: [] }`
        //    (instead of `Const`), mutated via `OpKind::SetField` on nested child, and read
        //    through a 7-hop `BorrowView` chain -> scalarizes completely and agrees in interpreter!
        {
            let mut b = make_builder(vec![U32, U32], U32);
            let entry = FuncBuilder::ENTRY;
            let hdr = b.block();
            let acc_p = b.block_param(hdr, U32, O);
            let some_front = b.block();
            let do_step = b.block();
            let clear_front = b.block();
            let refill = b.block();
            let do_refill = b.block();
            let exit = b.block();

            let outer_n = b.param(U32, O);
            let inner_n = b.param(U32, O);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            // `None` built via empty `OpKind::Aggregate` (not `Const`)!
            let front_none = b.op(
                entry,
                OpKind::Aggregate {
                    ty: OPT_RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![],
                },
                OPT_RANGE,
                O,
            );
            let fm_agg = b.op(
                entry,
                OpKind::Aggregate {
                    ty: FLATMAP,
                    variant: 0,
                    active_field: None,
                    fields: vec![outer_n, front_none],
                },
                FLATMAP,
                O,
            );
            // 7-hop view chain (`fm_mut -> c1 -> c2 -> c3 -> c4 -> c5 -> c6 -> front_ptr`)
            // exercises raised hop bound `> 6`.
            let fm_mut = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(fm_agg),
                    path: vec![],
                    mutable: true,
                },
                MUT_REF_FLATMAP,
                O,
            );
            let mut cur_fm = fm_mut;
            for _ in 0..6 {
                cur_fm = b.op(
                    entry,
                    OpKind::BorrowView {
                        root: Root::Value(cur_fm),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    MUT_REF_FLATMAP,
                    O,
                );
            }
            let cnt_ptr = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(cur_fm),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            let front_ptr = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(cur_fm),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: OPT_RANGE,
                        },
                    ],
                    mutable: true,
                },
                MUT_REF_OPT_RANGE,
                O,
            );
            b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![c0])));

            let fv = b.op(hdr, OpKind::Deref(front_ptr), OPT_RANGE, O);
            let fd = b.op(hdr, OpKind::Discriminant(fv), I32, O);
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: fd,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(1, some_front)],
                    default: BlockTarget::bare(refill),
                },
            );
            let s_p = b.op(
                some_front,
                OpKind::BorrowView {
                    root: Root::Value(front_ptr),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: RANGE,
                        },
                        Proj::Field { field: 0, ty: U32 },
                    ],
                    mutable: true,
                },
                MUT_REF_U32,
                O,
            );
            let e_p = b.op(
                some_front,
                OpKind::BorrowView {
                    root: Root::Value(front_ptr),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: RANGE,
                        },
                        Proj::Field { field: 1, ty: U32 },
                    ],
                    mutable: false,
                },
                MUT_REF_U32,
                O,
            );
            let s_v = b.op(some_front, OpKind::Deref(s_p), U32, O);
            let e_v = b.op(some_front, OpKind::Deref(e_p), U32, O);
            let has_item = b.op(
                some_front,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: s_v,
                    r: e_v,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                some_front,
                RTerm::Switch {
                    scrut: has_item,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, do_step)],
                    default: BlockTarget::bare(clear_front),
                },
            );
            let next_s = b.op(
                do_step,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: s_v,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.effect(
                do_step,
                OpKind::StoreThrough {
                    ptr: s_p,
                    v: next_s,
                },
                O,
            );
            let next_acc = b.op(
                do_step,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc_p,
                    r: s_v,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(do_step, RTerm::Goto(BlockTarget::new(hdr, vec![next_acc])));

            // Clear `frontiter` via `OpKind::SetField` on `fm_agg` directly!
            let clear_none = b.op(
                clear_front,
                OpKind::Aggregate {
                    ty: OPT_RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![],
                },
                OPT_RANGE,
                O,
            );
            b.effect(
                clear_front,
                OpKind::SetField {
                    base: fm_agg,
                    variant: None,
                    field: 1,
                    v: clear_none,
                },
                O,
            );
            b.terminate(clear_front, RTerm::Goto(BlockTarget::bare(refill)));

            let rem = b.op(refill, OpKind::Deref(cnt_ptr), U32, O);
            let more = b.op(
                refill,
                OpKind::Binary {
                    op: BinaryOp::Gt,
                    l: rem,
                    r: c0,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                refill,
                RTerm::Switch {
                    scrut: more,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, do_refill)],
                    default: BlockTarget::bare(exit),
                },
            );
            let next_rem = b.op(
                do_refill,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: rem,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.effect(
                do_refill,
                OpKind::StoreThrough {
                    ptr: cnt_ptr,
                    v: next_rem,
                },
                O,
            );
            let new_rng = b.op(
                do_refill,
                OpKind::Aggregate {
                    ty: RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![c0, inner_n],
                },
                RANGE,
                O,
            );
            let new_some = b.op(
                do_refill,
                OpKind::Aggregate {
                    ty: OPT_RANGE,
                    variant: 1,
                    active_field: None,
                    fields: vec![new_rng],
                },
                OPT_RANGE,
                O,
            );
            b.effect(
                do_refill,
                OpKind::SetField {
                    base: fm_agg,
                    variant: None,
                    field: 1,
                    v: new_some,
                },
                O,
            );
            b.terminate(do_refill, RTerm::Goto(BlockTarget::new(hdr, vec![acc_p])));
            b.terminate(exit, RTerm::Return(Some(acc_p)));

            let before = b.finish();
            before.verify(&table).expect("pre verify FlatMap SetField");
            let mut after = before.clone();
            let stats = run(&mut after, &table);
            after.verify(&table).expect("post verify FlatMap SetField");
            assert!(
                stats.scalarized >= 5,
                "FlatMap with Aggregate(None, []), SetField, and 7-hop BorrowView must scalarize completely: {stats:?}"
            );
            assert!(
                !after
                    .blocks
                    .iter()
                    .any(|blk| blk.plain_ops.iter().any(|op| matches!(
                        op.kind,
                        OpKind::Aggregate { .. }
                            | OpKind::StoreThrough { .. }
                            | OpKind::SetField { .. }
                    ))),
                "zero Aggregate/StoreThrough/SetField may survive in FlatMap SetField"
            );
            for (o_n, i_n) in [(0u32, 3u32), (3, 4), (2, 0)] {
                let args = vec![
                    (
                        mires_interp::Value::from_int(
                            u128::from(o_n),
                            mires_interp::IntWidth::W32,
                            false,
                        ),
                        None,
                    ),
                    (
                        mires_interp::Value::from_int(
                            u128::from(i_n),
                            mires_interp::IntWidth::W32,
                            false,
                        ),
                        None,
                    ),
                ];
                let v = crate::lower::ssa::check::compare_funcs(
                    &before,
                    &after,
                    &table,
                    &interns,
                    &BTreeMap::new(),
                    &args,
                    500,
                );
                assert!(
                    matches!(v, crate::lower::ssa::check::Verdict::Agree),
                    "FlatMap SetField diverged for ({o_n}, {i_n}): {v:?}"
                );
            }
        }

        // 5. Escaped nested child mutated via `SetField` inside a loop (`regex-syntax`
        //    `Flags::from_ast` shape): `fm_agg` holds nested `Const(Variant(0))` (`OPT_RANGE`),
        //    is mutated via `SetField(fm_agg, 1, Some(rng))` inside loop `hdr`, and is passed as a
        //    block argument on loop exit `exit -> sink` to an escaped block parameter (`sink_p`).
        //    `unpin_merges_and_loops` seeds `OPT_RANGE` as escaped while `fm_agg` stays virtual;
        //    `finalize_escaped_child_mutations` must still mark `(fm_agg, 1)` mutated so `hdr`
        //    emits a loop-carried parameter and `exit` materializes the updated variant!
        {
            let mut b = make_builder(vec![U32], U32);
            let entry = FuncBuilder::ENTRY;
            let hdr = b.block();
            let i_p = b.block_param(hdr, U32, O);
            let body = b.block();
            let exit = b.block();
            let sink = b.block();
            let sink_p = b.block_param(sink, FLATMAP, O);

            let n = b.param(U32, O);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let none_opt = b.op(
                entry,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: vec![],
                }),
                OPT_RANGE,
                O,
            );
            let fm_agg = b.op(
                entry,
                OpKind::Aggregate {
                    ty: FLATMAP,
                    variant: 0,
                    active_field: None,
                    fields: vec![c0, none_opt],
                },
                FLATMAP,
                O,
            );
            b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![c0])));

            let done = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: i_p,
                    r: n,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: done,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget::new(body, vec![]),
                    }],
                    default: BlockTarget::new(exit, vec![]),
                },
            );

            let next_i = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i_p,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            let rng = b.op(
                body,
                OpKind::Aggregate {
                    ty: RANGE,
                    variant: 0,
                    active_field: None,
                    fields: vec![i_p, next_i],
                },
                RANGE,
                O,
            );
            let some_opt = b.op(
                body,
                OpKind::Aggregate {
                    ty: OPT_RANGE,
                    variant: 1,
                    active_field: None,
                    fields: vec![rng],
                },
                OPT_RANGE,
                O,
            );
            b.effect(
                body,
                OpKind::SetField {
                    base: fm_agg,
                    variant: None,
                    field: 1,
                    v: some_opt,
                },
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next_i])));

            b.terminate(exit, RTerm::Goto(BlockTarget::new(sink, vec![fm_agg])));

            // Escape `sink_p` via a mutable `RawView` so `sink_p` stays real and `exit -> sink`
            // materializes `fm_agg`.
            let raw = b.op(
                sink,
                OpKind::RawView {
                    root: Root::Value(sink_p),
                    path: vec![],
                    mutable: true,
                },
                MUT_REF_FLATMAP,
                O,
            );
            let loaded = b.op(sink, OpKind::Deref(raw), FLATMAP, O);
            let opt_f = b.op(
                sink,
                OpKind::Field {
                    base: loaded,
                    variant: None,
                    field: 1,
                },
                OPT_RANGE,
                O,
            );
            let discr = b.op(sink, OpKind::Discriminant(opt_f), U32, O);
            b.terminate(sink, RTerm::Return(Some(discr)));

            let before = b.finish();
            before
                .verify(&table)
                .expect("pre verify escaped nested SetField");
            let mut after = before.clone();
            let _stats = run(&mut after, &table);
            after
                .verify(&table)
                .expect("post verify escaped nested SetField");
            for n_val in [0u32, 1, 3] {
                let args = vec![(
                    mires_interp::Value::from_int(
                        u128::from(n_val),
                        mires_interp::IntWidth::W32,
                        false,
                    ),
                    None,
                )];
                let v = crate::lower::ssa::check::compare_funcs(
                    &before,
                    &after,
                    &table,
                    &interns,
                    &BTreeMap::new(),
                    &args,
                    500,
                );
                assert!(
                    matches!(v, crate::lower::ssa::check::Verdict::Agree),
                    "escaped nested SetField diverged for n={n_val}: {v:?}"
                );
            }
        }
    }
}
