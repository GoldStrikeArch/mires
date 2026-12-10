//! Whole-program flat interleaved `Int32Array(2 * N)` layout plan for concrete `[u64; N]` /
//! `[i64; N]` arrays (`1 <= N <= 256`).
//!
//! Selected array [`TypeId`]s lower to flat interleaved `Int32Array(2 * N)` storage (`[lo0, hi0,
//! lo1, hi1, ...]`) across all functions and structs in the program, allowing `&[u64; N]` /
//! `&mut [u64; N]` reads, writes, and whole-array transfers to operate directly in signed `Int32`
//! lanes with zero `BigInt` allocations.
//!
//! Fail-closed whole-program audit: any candidate `TypeId` that crosses an export/host/FFI/opaque
//! boundary, participates in non-`PtrMetadata` pointer coercions or reinterpreting casts, touches
//! raw pointers / `PointerForm::Slot` / raw-memory / volatile / atomic / comparison intrinsics,
//! produces an escaping element pointer, appears inside a `Union` / transparent union /
//! `UnsafeCell` / `Vtable`, or undergoes `SliceView` / `Subslice` / `Offset` / `RawView` is
//! disqualified independently of other distinct `[u64; M]` `TypeId`s.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{
    BinaryOp, Body, CastKind, ConstTree, DropGlue, StaticRef, StaticStep, TypeId, UnaryOp,
};
use rcgjs_object::jir::types::{
    AdtKind, BoundaryKind, FieldDescriptor, FieldKey, IntRepr, IntWidth, IteratorIdentity,
    PinnedBoundary, PointerForm, RepresentationCandidate, TypeDescriptor, TypeKind, TypeTable,
};
use rcgjs_object::object::ItemKind;

use crate::analysis::byte_views::reachable_blocks;
use crate::analysis::heap::{is_unsafe_cell_descriptor, peel_ptr_pointee};
use crate::analysis::type_escape::{
    audit_post_ssa_boundaries, for_each_child_type, lookup_desc, peel_global,
    visit_reachable_types, ChildTypeMode, InternsKey, PostSsaBoundaryAudit, TypeCycleGuard,
    TypeEscapeAudit, TypeEscapeFlags,
};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opts::Opts;

/// Whole-program toggle enabling interleaved `Int32Array(2 * N)` lowering for `[u64; N]`/`[i64; N]`.
pub(crate) const FLAT_I64_ARRAY_LOWERING_READY: bool = true;

/// Maximum element count `N` eligible for interleaved `Int32Array(2 * N)` storage.
pub(crate) const MAX_FLAT_I64_ARRAY_LEN: usize = 256;

fn flat_i64_array_debug() -> bool {
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var_os("RCGJS_FLAT_I64_ARRAY_DEBUG").is_some())
}

/// Layout metadata for one committed `[u64; N]` or `[i64; N]` [`TypeId`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FlatI64ArrayInfo {
    /// Element count `N` (`1..=256`); backing `Int32Array` has `2 * len` signed 32-bit lanes.
    pub len: usize,
    /// `false` for `u64`, `true` for `i64`.
    pub signed: bool,
    /// Canonical `u64` or `i64` element [`TypeId`].
    pub elem_ty: TypeId,
}

/// Whole-program plan of `[u64; N]` / `[i64; N]` types lowered as interleaved `Int32Array(2 * N)`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FlatI64ArrayPlan {
    infos: BTreeMap<TypeId, FlatI64ArrayInfo>,
}

impl FlatI64ArrayPlan {
    #[cfg(test)]
    pub(crate) fn from_infos(infos: BTreeMap<TypeId, FlatI64ArrayInfo>) -> Self {
        Self { infos }
    }

    pub fn is_empty(&self) -> bool {
        self.infos.is_empty()
    }

    pub fn contains(&self, table: &TypeTable, ty: TypeId) -> bool {
        self.info(table, ty).is_some()
    }

    pub fn info(&self, table: &TypeTable, ty: TypeId) -> Option<FlatI64ArrayInfo> {
        if self.infos.is_empty() || table.crosses_transparent_union(ty) {
            return None;
        }
        self.infos.get(&table.peeled(ty)).copied()
    }

    pub fn types(&self) -> impl Iterator<Item = TypeId> + '_ {
        self.infos.keys().copied()
    }

    #[cfg(test)]
    pub fn committed_types(&self) -> &BTreeMap<TypeId, FlatI64ArrayInfo> {
        &self.infos
    }

    /// Computes the fail-closed whole-program [`FlatI64ArrayPlan`] over post-SSA `live` items.
    pub fn analyze<F: Borrow<Func>, V>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, V>,
        live: &BTreeSet<JsName>,
        opts: &Opts,
    ) -> Self {
        let debug = flat_i64_array_debug();

        // 1. Fast read-only candidate pre-check across live universes (<1 ms when none exist,
        //    avoiding `audit_post_ssa_boundaries` and `merge_universes` descriptor cloning).
        let universes = collect_unique_universes(table, live);
        if universes.is_empty() || !universes_have_any_candidate(&universes) {
            return Self::default();
        }

        // 2. Fail-closed item-boundary audit: any live opaque item clears the entire plan.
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
                    eprintln!("[flat_i64_array] CLEAR ALL: {reason} ({item})");
                }
                return Self::default();
            }
        };

        // 3. Merge global descriptors across live universes and discover `[u64|i64; 1..=256]`
        //    candidates.
        let MergedUniverse {
            global,
            unsafe_cells,
            export_schema_roots,
            mut disqualified,
        } = merge_universes(&universes);

        let mut candidates = discover_candidates(&global, &unsafe_cells);
        for &bad in &disqualified {
            candidates.remove(&bad);
        }
        if candidates.is_empty() {
            return Self::default();
        }

        // 4. Cross-universe layout consistency.
        check_universe_consistency(&universes, &candidates, &mut disqualified);

        // Precompute the exact set of `TypeId`s from which any candidate is transitively reachable
        // under `ChildTypeMode::Full` so unrelated descriptor/op/function audits short-circuit in
        // O(1) without traversing large unrelated AST type graphs.
        let candidate_bearing = compute_candidate_bearing(&universes, &candidates);

        // 5. Structural descriptor disqualifiers: unions, transparent unions, `UnsafeCell`,
        //    raw pointers to candidate arrays/slices, and `PointerForm::Slot` references.
        audit_descriptor_disqualifiers(
            &global,
            &unsafe_cells,
            &candidates,
            &candidate_bearing,
            &mut disqualified,
        );

        // 6. Export/host/vtable boundary propagation + whole-program SSA & static audit.
        for (ty, interns) in export_schema_roots {
            if candidate_bearing.contains(&ty) {
                boundary_audit.mark_closure(ty, TypeEscapeFlags::EXPORTED, interns, &global);
            }
        }
        audit_live_items(
            table,
            funcs,
            repr_bodies,
            live,
            &global,
            &candidates,
            &candidate_bearing,
            &mut boundary_audit,
            &mut disqualified,
        );

        let escape_mask = TypeEscapeFlags::BOUNDARY_WALK | TypeEscapeFlags::VTABLE_CONCRETE;
        let boundary_seeds: Vec<TypeId> = boundary_audit
            .types_with_closure_flags(escape_mask)
            .filter(|ty| candidate_bearing.contains(ty))
            .collect();
        for ty in boundary_seeds {
            boundary_audit.mark_closure_global(ty, escape_mask, &global);
        }
        for &ty in candidates.keys() {
            if boundary_audit.intersects(ty, escape_mask) {
                disqualified.insert(ty);
            }
        }

        for &bad in &disqualified {
            candidates.remove(&bad);
        }
        if debug && !candidates.is_empty() {
            for (ty, info) in &candidates {
                eprintln!(
                    "[flat_i64_array] SELECTED {:?}: len={} signed={}",
                    ty, info.len, info.signed,
                );
            }
        }
        Self { infos: candidates }
    }
}

/// Extracts exact 64-bit element bit patterns for a constant [`ConstTree`] at a committed
/// [`FlatI64ArrayInfo`], or returns `None` if `tree` contains non-scalar/unsupported leaves.
///
/// Shared between [`FlatI64ArrayPlan::analyze`] (fail-closed audit) and
/// `lower::js::constant::flat_i64_array_const_expr` so both agree 100% on accepted constants.
pub(crate) fn extract_const_i64_array_bits(
    info: FlatI64ArrayInfo,
    tree: &ConstTree,
    table: &TypeTable,
) -> Option<Vec<u64>> {
    match tree {
        ConstTree::Unit => Some(vec![0u64; info.len]),
        ConstTree::Scalar { bits, .. } if info.len == 1 => Some(vec![*bits as u64]),
        ConstTree::Aggregate(elems) | ConstTree::Slice(elems) if elems.len() == info.len => {
            let mut out = Vec::with_capacity(info.len);
            for elem in elems {
                out.push(extract_const_i64_elem_bits(elem, info.elem_ty, table)?);
            }
            Some(out)
        }
        _ => None,
    }
}

fn extract_const_i64_elem_bits(
    mut tree: &ConstTree,
    mut ty: TypeId,
    table: &TypeTable,
) -> Option<u64> {
    for _ in 0..16 {
        let desc = table.get(ty)?;
        if desc.js.crosses_transparent_union {
            return None;
        }
        if let Some(inner) = desc.js.transparent {
            if let ConstTree::Aggregate(fields) = tree {
                if let TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                } = &desc.kind
                {
                    if fields.len() == sfields.len() {
                        if let Some(sub) = fields.get(inner.field as usize) {
                            tree = sub;
                        }
                    }
                }
            }
            ty = inner.ty;
            continue;
        }
        if let TypeKind::Pattern(base) = desc.kind {
            ty = base;
            continue;
        }
        break;
    }
    let desc = table.get(ty)?;
    if !matches!(
        desc.kind,
        TypeKind::Integer {
            width: IntWidth::W64,
            ..
        }
    ) {
        return None;
    }
    match tree {
        ConstTree::Scalar { bits, .. } => Some(*bits as u64),
        ConstTree::Unit => Some(0),
        _ => None,
    }
}

fn is_synthesized_opaque(name: &str, item: &LinkItem) -> bool {
    match item.kind {
        ItemKind::Fn => crate::lower::js::i64_pair::HELPER_NAMES.contains(&name),
        _ => {
            crate::lower::js::i64_pair::HELPER_NAMES.contains(&name)
                || (item.jir.summary().is_none() && item.jir.interns().is_none())
        }
    }
}

fn is_raw_alloc_symbol(name: &str) -> bool {
    (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
        || name.contains("__rust_dealloc")
        || name.contains("__rust_realloc")
}

fn universes_have_any_candidate(universes: &[&Interns]) -> bool {
    for &interns in universes {
        let types = &interns.types;
        for desc in types.iter() {
            let TypeKind::Array { element, length } = desc.kind else {
                continue;
            };
            if !(1..=MAX_FLAT_I64_ARRAY_LEN as u64).contains(&length) {
                continue;
            }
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
            {
                continue;
            }
            let elem_ok = types.get(element).is_none_or(|ed| {
                matches!(
                    ed.kind,
                    TypeKind::Integer {
                        width: IntWidth::W64,
                        ..
                    }
                ) && ed.js.peeled == ed.id
                    && ed.js.transparent.is_none()
                    && !ed.js.crosses_transparent_union
                    && ed.layout.size() == Some(8)
                    && !ed.layout.needs_drop()
                    && !ed.layout.has_own_drop()
            });
            if elem_ok {
                return true;
            }
        }
    }
    false
}

fn compute_candidate_bearing(
    universes: &[&Interns],
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
) -> BTreeSet<TypeId> {
    let mut rev: BTreeMap<TypeId, Vec<TypeId>> = BTreeMap::new();
    for &interns in universes {
        for desc in interns.types.iter() {
            let parent = desc.id;
            for_each_child_type(desc, Some(interns), ChildTypeMode::Full, |child| {
                if child != parent {
                    rev.entry(child).or_default().push(parent);
                }
            });
        }
    }
    let mut bearing: BTreeSet<TypeId> = candidates.keys().copied().collect();
    let mut stack: Vec<TypeId> = candidates.keys().copied().collect();
    while let Some(ty) = stack.pop() {
        if let Some(parents) = rev.get(&ty) {
            for &parent in parents {
                if bearing.insert(parent) {
                    stack.push(parent);
                }
            }
        }
    }
    bearing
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

fn descriptors_structurally_agree(a: &TypeDescriptor, b: &TypeDescriptor) -> bool {
    if a.layout != b.layout
        || a.js.is_indirect != b.js.is_indirect
        || a.js.transparent != b.js.transparent
        || a.js.peeled != b.js.peeled
        || a.js.unsized_tail != b.js.unsized_tail
        || a.js.crosses_transparent_union != b.js.crosses_transparent_union
        || a.js.pointer_form != b.js.pointer_form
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

fn classify_flat_i64_array<'a>(
    desc: &'a TypeDescriptor,
    lookup: &impl Fn(TypeId) -> Option<&'a TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
) -> Option<FlatI64ArrayInfo> {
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
    let TypeKind::Array { element, length } = desc.kind else {
        return None;
    };
    if length == 0 || length > MAX_FLAT_I64_ARRAY_LEN as u64 {
        return None;
    }
    let expected_bytes = length.checked_mul(8)?;
    if desc.layout.size() != Some(expected_bytes) {
        return None;
    }
    if unsafe_cells.contains(&element) {
        return None;
    }
    let elem_desc = lookup(element)?;
    if elem_desc.js.peeled != elem_desc.id
        || elem_desc.js.transparent.is_some()
        || elem_desc.js.crosses_transparent_union
        || elem_desc.layout.size() != Some(8)
        || elem_desc.layout.needs_drop()
        || elem_desc.layout.has_own_drop()
    {
        return None;
    }
    let TypeKind::Integer {
        width: IntWidth::W64,
        signed,
    } = elem_desc.kind
    else {
        return None;
    };
    Some(FlatI64ArrayInfo {
        len: length as usize,
        signed,
        elem_ty: element,
    })
}

fn discover_candidates(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
) -> BTreeMap<TypeId, FlatI64ArrayInfo> {
    let mut candidates = BTreeMap::new();
    for desc in global.values() {
        if let Some(info) = classify_flat_i64_array(desc, &|ty| global.get(&ty), unsafe_cells) {
            candidates.insert(desc.id, info);
        }
    }
    candidates
}

fn check_universe_consistency(
    universes: &[&Interns],
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    for &interns in universes {
        let types = &interns.types;
        let local_cells: BTreeSet<TypeId> = types
            .iter()
            .filter(|d| is_unsafe_cell_descriptor(d, interns))
            .map(|d| d.id)
            .collect();
        for (&ty, &expected) in candidates {
            if disqualified.contains(&ty) {
                continue;
            }
            let Some(local_desc) = types.get(ty) else {
                continue;
            };
            let local_ok = !types.crosses_transparent_union(ty)
                && !types.crosses_transparent_union(expected.elem_ty)
                && value::size_of(types, ty) == Some(8 * expected.len as u64)
                && classify_flat_i64_array(local_desc, &|t| types.get(t), &local_cells)
                    == Some(expected);
            if !local_ok {
                disqualified.insert(ty);
            }
        }
    }
}

fn disqualify_inline_contained(
    root: TypeId,
    local_table: Option<&TypeTable>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    if !candidate_bearing.contains(&root) {
        return;
    }
    let mut stack = vec![root];
    let mut seen = BTreeSet::new();
    while let Some(ty) = stack.pop() {
        if !candidate_bearing.contains(&ty) || !seen.insert(ty) {
            continue;
        }
        if candidates.contains_key(&ty) {
            disqualified.insert(ty);
        }
        let peeled = local_table
            .map(|t| t.peeled(ty))
            .unwrap_or_else(|| peel_global(ty, global));
        if peeled != ty && candidates.contains_key(&peeled) {
            disqualified.insert(peeled);
        }
        let desc = match local_table {
            Some(lt) => lookup_desc(peeled, lt, global),
            None => global.get(&peeled),
        };
        let Some(desc) = desc else {
            continue;
        };
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
        }
        if let Some(tail) = desc.js.unsized_tail {
            stack.push(tail.ty);
        }
        match &desc.kind {
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => {
                stack.push(*element);
            }
            TypeKind::Tuple(elems) => {
                stack.extend(elems.iter().copied());
            }
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    stack.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants {
                        stack.extend(variant.fields.iter().map(|f| f.ty));
                    }
                }
                AdtKind::Opaque => {}
            },
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|sl| sl.ty));
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
}

fn disqualify_direct_or_array_elem(
    ty: TypeId,
    local_table: Option<&TypeTable>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    if !candidate_bearing.contains(&ty) {
        return;
    }
    let mut cur = ty;
    let mut guard = TypeCycleGuard::default();
    while guard.insert(cur) {
        let peeled = local_table
            .map(|t| t.peeled(cur))
            .unwrap_or_else(|| peel_global(cur, global));
        if candidates.contains_key(&cur) {
            disqualified.insert(cur);
        }
        if candidates.contains_key(&peeled) {
            disqualified.insert(peeled);
        }
        let desc = match local_table {
            Some(lt) => lookup_desc(peeled, lt, global),
            None => global.get(&peeled),
        };
        match desc.map(|d| &d.kind) {
            Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) => {
                cur = *el;
            }
            _ => break,
        }
    }
}

fn audit_descriptor_disqualifiers(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    for desc in global.values() {
        if !candidate_bearing.contains(&desc.id) {
            continue;
        }
        // Any candidate appearing inside a `Union` (including `MaybeUninit<[u64; N]>`) or behind
        // a `transparent` union cannot use interleaved `Int32Array(2 * N)`.
        if desc.js.crosses_transparent_union
            || matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                }
            )
            || unsafe_cells.contains(&desc.id)
        {
            disqualify_inline_contained(
                desc.id,
                None,
                global,
                candidates,
                candidate_bearing,
                disqualified,
            );
        }
        // Any candidate behind a raw pointer (`*const [u64; N]`, `*mut [u64; N]`, `*const [[u64; N]]`)
        // or `PointerForm::Slot` reference is disqualified.
        match desc.kind {
            TypeKind::RawPointer { pointee, .. } => {
                disqualify_direct_or_array_elem(
                    pointee,
                    None,
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
            }
            TypeKind::Reference { pointee, .. }
                if desc.js.pointer_form == Some(PointerForm::Slot) =>
            {
                disqualify_direct_or_array_elem(
                    pointee,
                    None,
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
            }
            _ => {}
        }
    }
}

struct FuncUseInfo {
    val_uses: Vec<Vec<(RBlockId, usize)>>,
    term_used: Vec<bool>,
}

impl FuncUseInfo {
    fn build(func: &Func) -> Self {
        let mut val_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.values.len()];
        let mut term_used = vec![false; func.values.len()];
        for (bi, block) in func.blocks.iter_enumerated() {
            block.term.for_each_use(|u| {
                if let Some(slot) = term_used.get_mut(u.0 as usize) {
                    *slot = true;
                }
            });
            for (oi, op) in block.all_ops().enumerate() {
                op.kind.for_each_use(|u| {
                    if let Some(list) = val_uses.get_mut(u.0 as usize) {
                        if list.last().copied() != Some((bi, oi)) {
                            list.push((bi, oi));
                        }
                    }
                });
            }
        }
        Self {
            val_uses,
            term_used,
        }
    }
}

#[derive(Default)]
struct FuncAuditDelta {
    disqualified: BTreeSet<TypeId>,
    escape_roots: Vec<(TypeId, TypeEscapeFlags)>,
}

fn const_tree_has_static_or_dyn(root: &ConstTree) -> bool {
    let mut stack = vec![root];
    while let Some(tree) = stack.pop() {
        match tree {
            ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::Global { .. }
            | ConstTree::Dyn { .. } => return true,
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Aggregate(subs)
            | ConstTree::Variant { fields: subs, .. }
            | ConstTree::Slice(subs)
            | ConstTree::ConstSlot { elements: subs, .. } => {
                stack.extend(subs.iter());
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. } => {}
        }
    }
    false
}

#[expect(
    clippy::too_many_arguments,
    reason = "whole-program item audit threads immutable plan tables and mutable audit accumulators explicitly"
)]
fn audit_live_items<F: Borrow<Func>, V>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    live: &BTreeSet<JsName>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    boundary_audit: &mut TypeEscapeAudit,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let mut fn_items: Vec<(&Func, &Interns)> = Vec::new();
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
                    if static_body.mutable {
                        disqualify_inline_contained(
                            static_body.ty,
                            Some(&interns.types),
                            global,
                            candidates,
                            candidate_bearing,
                            disqualified,
                        );
                    }
                    let mut static_escapes = Vec::new();
                    audit_const_tree(
                        &static_body.init,
                        static_body.ty,
                        interns,
                        table,
                        global,
                        candidates,
                        candidate_bearing,
                        &mut static_escapes,
                        disqualified,
                    );
                    for (ty, flags) in static_escapes {
                        boundary_audit.mark_closure(ty, flags, interns, global);
                    }
                }
            }
            ItemKind::Fn => {
                let Some(Ok(func)) = funcs.get(name) else {
                    continue;
                };
                fn_items.push((func.borrow(), interns));
            }
            _ => {}
        }
    }

    let deltas = crate::par::map(&fn_items, |&(func, interns)| {
        audit_live_func(func, interns, table, global, candidates, candidate_bearing)
    });
    for ((_, interns), delta) in fn_items.iter().zip(deltas) {
        disqualified.extend(delta.disqualified);
        for (ty, flags) in delta.escape_roots {
            boundary_audit.mark_closure(ty, flags, interns, global);
        }
    }
}

fn audit_live_func(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
) -> FuncAuditDelta {
    let mut delta = FuncAuditDelta::default();
    let types = &interns.types;
    let mut touches_candidate = false;

    // Check function signature, values, and cells for raw pointers / Slot refs to candidates,
    // while determining whether the function references any candidate-bearing type at all.
    for &ty in func
        .sig
        .arguments
        .iter()
        .chain(std::iter::once(&func.sig.result))
        .chain(func.values.iter().map(|v| &v.ty))
        .chain(func.cells.iter().map(|c| &c.ty))
    {
        if !candidate_bearing.contains(&ty) {
            continue;
        }
        touches_candidate = true;
        let peeled = types.peeled(ty);
        if let Some(desc) = lookup_desc(peeled, types, global) {
            match desc.kind {
                TypeKind::RawPointer { pointee, .. } => {
                    disqualify_direct_or_array_elem(
                        pointee,
                        Some(types),
                        global,
                        candidates,
                        candidate_bearing,
                        &mut delta.disqualified,
                    );
                }
                TypeKind::Reference { pointee, .. }
                    if desc.js.pointer_form == Some(PointerForm::Slot) =>
                {
                    disqualify_direct_or_array_elem(
                        pointee,
                        Some(types),
                        global,
                        candidates,
                        candidate_bearing,
                        &mut delta.disqualified,
                    );
                }
                _ => {}
            }
        }
    }

    if !touches_candidate {
        let needs_cfg_scan = func.blocks.iter().any(|block| {
            block.all_ops().any(|op| match &op.kind {
                OpKind::Const(tree) => const_tree_has_static_or_dyn(tree),
                OpKind::Intrinsic {
                    name,
                    types: itypes,
                    ..
                } => {
                    !interns.str(*name).is_some_and(is_safe_non_memory_intrinsic)
                        && itypes.iter().any(|t| candidate_bearing.contains(t))
                }
                _ => false,
            })
        });
        if !needs_cfg_scan {
            return delta;
        }
    }

    let mut uses: Option<FuncUseInfo> = None;
    for block_id in reachable_blocks(func, types) {
        let Some(block) = func.blocks.get(block_id) else {
            continue;
        };
        for op in block.all_ops() {
            audit_func_op(
                func,
                block_id,
                op,
                &mut uses,
                interns,
                table,
                global,
                candidates,
                candidate_bearing,
                &mut delta,
            );
        }
    }
    delta
}

#[expect(
    clippy::too_many_arguments,
    reason = "per-op audit helper takes immutable function/plan context and mutable audit accumulators"
)]
fn audit_func_op(
    func: &Func,
    block_id: RBlockId,
    op: &Op,
    uses: &mut Option<FuncUseInfo>,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    delta: &mut FuncAuditDelta,
) {
    let types = &interns.types;
    let disqualified = &mut delta.disqualified;
    match &op.kind {
        OpKind::Const(tree) => {
            if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                if candidate_bearing.contains(&res_ty) || const_tree_has_static_or_dyn(tree) {
                    audit_const_tree(
                        tree,
                        res_ty,
                        interns,
                        table,
                        global,
                        candidates,
                        candidate_bearing,
                        &mut delta.escape_roots,
                        disqualified,
                    );
                }
            }
        }
        OpKind::Cast { kind, from, to, .. } => {
            if candidate_bearing.contains(from) || candidate_bearing.contains(to) {
                audit_cast_op(
                    func,
                    op,
                    *kind,
                    *from,
                    *to,
                    uses,
                    interns,
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
            }
        }
        OpKind::BorrowView { root, path, .. } => {
            if func
                .root_ty(*root)
                .is_some_and(|rt| candidate_bearing.contains(&rt))
            {
                audit_borrow_view_op(
                    func,
                    block_id,
                    op,
                    *root,
                    path,
                    uses,
                    types,
                    global,
                    candidates,
                    disqualified,
                );
            }
        }
        OpKind::RawView { root, path, .. } => {
            let touches = op
                .result
                .and_then(|r| func.ty(r))
                .is_some_and(|rt| candidate_bearing.contains(&rt))
                || func
                    .root_ty(*root)
                    .is_some_and(|rt| candidate_bearing.contains(&rt));
            if touches {
                audit_raw_view_op(
                    func,
                    op,
                    *root,
                    path,
                    types,
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
            }
        }
        OpKind::SliceView { ptr, .. } => {
            if let Some(ptr_ty) = func.ty(*ptr) {
                if candidate_bearing.contains(&ptr_ty) {
                    let p = value::pointee_of(types, ptr_ty).unwrap_or(ptr_ty);
                    disqualify_inline_contained(
                        p,
                        Some(types),
                        global,
                        candidates,
                        candidate_bearing,
                        disqualified,
                    );
                }
            }
            if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                if candidate_bearing.contains(&res_ty) {
                    let p = value::pointee_of(types, res_ty).unwrap_or(res_ty);
                    disqualify_inline_contained(
                        p,
                        Some(types),
                        global,
                        candidates,
                        candidate_bearing,
                        disqualified,
                    );
                }
            }
        }
        OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            ty,
            ..
        } => {
            for t in [Some(*ty), func.ty(*l), op.result.and_then(|r| func.ty(r))]
                .into_iter()
                .flatten()
            {
                if candidate_bearing.contains(&t) {
                    let p = value::pointee_of(types, t).unwrap_or(t);
                    disqualify_direct_or_array_elem(
                        p,
                        Some(types),
                        global,
                        candidates,
                        candidate_bearing,
                        disqualified,
                    );
                }
            }
        }
        OpKind::Field { base, field, .. } => {
            if let Some(base_ty) = func.ty(*base) {
                let peeled = types.peeled(base_ty);
                if candidates.contains_key(&peeled)
                    && !types
                        .field(base_ty, None, *field)
                        .is_some_and(|f| f.key == FieldKey::Transparent)
                {
                    disqualified.insert(peeled);
                }
            }
        }
        OpKind::SetField { base, .. } => {
            if let Some(base_ty) = func.ty(*base) {
                let peeled = types.peeled(base_ty);
                if candidates.contains_key(&peeled) {
                    disqualified.insert(peeled);
                }
            }
        }
        OpKind::Drop { root, path, glue } => {
            if !matches!(glue, DropGlue::None)
                && func
                    .root_ty(*root)
                    .is_some_and(|rt| candidate_bearing.contains(&rt))
            {
                audit_drop_op(func, *root, path, types, global, candidates, disqualified);
            }
        }
        OpKind::Intrinsic {
            name,
            types: itypes,
            args,
            ..
        } => {
            audit_intrinsic_op(
                func,
                op,
                interns.str(*name),
                itypes,
                args,
                types,
                global,
                candidates,
                candidate_bearing,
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
                        if !interns.str(*symbol).is_some_and(is_raw_alloc_symbol)
                );
            if crosses_host {
                for &arg in args {
                    if let Some(ty) = func.ty(arg) {
                        if candidate_bearing.contains(&ty) {
                            delta
                                .escape_roots
                                .push((ty, TypeEscapeFlags::HOST_BOUNDARY));
                        }
                    }
                }
                if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                    if candidate_bearing.contains(&res_ty) {
                        delta
                            .escape_roots
                            .push((res_ty, TypeEscapeFlags::HOST_BOUNDARY));
                    }
                }
            }
        }
        OpKind::Host { args, .. } => {
            for &arg in args {
                if let Some(ty) = func.ty(arg) {
                    if candidate_bearing.contains(&ty) {
                        delta
                            .escape_roots
                            .push((ty, TypeEscapeFlags::HOST_BOUNDARY));
                    }
                }
            }
            if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                if candidate_bearing.contains(&res_ty) {
                    delta
                        .escape_roots
                        .push((res_ty, TypeEscapeFlags::HOST_BOUNDARY));
                }
            }
        }
        _ => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "cast audit helper checks PointerCoercion local read-only slice exception and reinterpreting casts"
)]
fn audit_cast_op(
    func: &Func,
    op: &Op,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
    uses: &mut Option<FuncUseInfo>,
    interns: &Interns,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let types = &interns.types;
    match kind {
        CastKind::Subtype
        | CastKind::IntToInt
        | CastKind::FloatToInt
        | CastKind::FloatToFloat
        | CastKind::IntToFloat
        | CastKind::FnPtrToPtr
        | CastKind::DynUpcast { .. } => {}
        CastKind::PointerCoercion => {
            let from_p = types.peeled(from);
            let to_p = types.peeled(to);
            let (Some(from_desc), Some(to_desc)) = (
                lookup_desc(from_p, types, global),
                lookup_desc(to_p, types, global),
            ) else {
                disqualify_inline_contained(
                    from,
                    Some(types),
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
                disqualify_inline_contained(
                    to,
                    Some(types),
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
                return;
            };
            if let (
                TypeKind::Reference { pointee: fp, .. },
                TypeKind::Reference {
                    pointee: tp,
                    mutable: to_mut,
                },
            ) = (&from_desc.kind, &to_desc.kind)
            {
                let fp_p = types.peeled(*fp);
                let tp_p = types.peeled(*tp);
                // Safe `&mut T -> &T` mutability coercion on identical pointee.
                if fp_p == tp_p {
                    return;
                }
                // Safe `&[u64; N] -> &[u64]` coercion when consumed strictly by local read-only
                // slice operations (or `PtrMetadata`-only when mutable).
                if let Some(&info) = candidates.get(&fp_p) {
                    let is_matching_slice = matches!(
                        lookup_desc(tp_p, types, global).map(|d| &d.kind),
                        Some(TypeKind::Slice(el)) if types.peeled(*el) == info.elem_ty
                    );
                    if is_matching_slice {
                        let uses_info = uses.get_or_insert_with(|| FuncUseInfo::build(func));
                        let ok = if *to_mut {
                            op.result.is_some_and(|r| {
                                value_used_only_by_ptr_metadata(func, uses_info, interns, r)
                            })
                        } else {
                            let src_v = match op.kind {
                                OpKind::Cast { v, .. } => Some(v),
                                _ => None,
                            };
                            op.result.zip(src_v).is_some_and(|(r, src)| {
                                value_used_only_by_local_readonly_slice_ops(
                                    func, uses_info, types, interns, global, src, r, info,
                                )
                            })
                        };
                        if ok {
                            return;
                        }
                    }
                    disqualified.insert(fp_p);
                    return;
                }
                // Unsizing to `dyn Trait` or unsized-tail DST struct: disqualify inline candidates.
                if let Some(tp_desc) = lookup_desc(tp_p, types, global) {
                    if matches!(tp_desc.kind, TypeKind::Dynamic { .. })
                        || !tp_desc.layout.is_sized()
                        || tp_desc.js.unsized_tail.is_some()
                    {
                        disqualify_inline_contained(
                            fp_p,
                            Some(types),
                            global,
                            candidates,
                            candidate_bearing,
                            disqualified,
                        );
                    }
                }
                return;
            }
            // Any other pointer coercion (e.g. ref-to-raw, raw array-to-slice, closure-to-fn):
            for t in [
                from,
                to,
                value::pointee_of(types, from).unwrap_or(from),
                value::pointee_of(types, to).unwrap_or(to),
            ] {
                disqualify_inline_contained(
                    t,
                    Some(types),
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
            }
        }
        CastKind::PtrToPtr => {
            let fp = value::pointee_of(types, from).or_else(|| peel_ptr_pointee(types, from));
            let tp = value::pointee_of(types, to).or_else(|| peel_ptr_pointee(types, to));
            match (fp, tp) {
                (Some(a), Some(b)) if types.peeled(a) == types.peeled(b) => {
                    // Same-pointee mutability cast (e.g. `*mut S -> *const S`): only disqualify
                    // if the pointee itself is a candidate array.
                    disqualify_direct_or_array_elem(
                        a,
                        Some(types),
                        global,
                        candidates,
                        candidate_bearing,
                        disqualified,
                    );
                }
                _ => {
                    for t in [from, to].into_iter().chain(fp).chain(tp) {
                        disqualify_inline_contained(
                            t,
                            Some(types),
                            global,
                            candidates,
                            candidate_bearing,
                            disqualified,
                        );
                    }
                }
            }
        }
        CastKind::Transmute
        | CastKind::PointerExposeProvenance
        | CastKind::PointerWithExposedProvenance => {
            let fp = value::pointee_of(types, from).or_else(|| peel_ptr_pointee(types, from));
            let tp = value::pointee_of(types, to).or_else(|| peel_ptr_pointee(types, to));
            for t in [from, to].into_iter().chain(fp).chain(tp) {
                disqualify_inline_contained(
                    t,
                    Some(types),
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
            }
        }
    }
}

/// Returns `true` iff `root` (and any transitive `Copy`/`Move`/`Cast(Subtype)` alias) is consumed
/// strictly by `UnaryOp::PtrMetadata`, `Intrinsic("ptr_metadata")`, or `Drop::None`.
fn value_used_only_by_ptr_metadata(
    func: &Func,
    uses: &FuncUseInfo,
    interns: &Interns,
    root: ValueId,
) -> bool {
    let mut queue = vec![root];
    let mut seen = BTreeSet::new();
    seen.insert(root);
    while let Some(v) = queue.pop() {
        if uses.term_used.get(v.0 as usize).copied().unwrap_or(true) {
            return false;
        }
        let Some(use_list) = uses.val_uses.get(v.0 as usize) else {
            return false;
        };
        for &(bi, oi) in use_list {
            let Some(uop) = func.blocks.get(bi).and_then(|b| b.op(oi)) else {
                return false;
            };
            match &uop.kind {
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: uv,
                    ..
                } if *uv == v => {}
                OpKind::Intrinsic { name, args, .. }
                    if args.as_slice() == [v] && interns.str(*name) == Some("ptr_metadata") => {}
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == v && path.is_empty() => {}
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src == v => {
                    let Some(res) = uop.result else {
                        return false;
                    };
                    if seen.insert(res) {
                        queue.push(res);
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum LocalReadOnlySliceRole {
    /// Immutable slice reference / raw slice pointer / transparent wrapper (`&[T]`, `*const [T]`,
    /// `NonNull<[T]>`).
    Slice,
    /// Base element-0 pointer (`*const T`, `*mut T`, `NonNull<T>`) derived from the slice; permits
    /// a single `Offset`/`offset`/`arith_offset` step.
    BaseElemPtr,
    /// Indexed/offset element pointer (`&T`, `*const T`, `*mut T`, `NonNull<T>`) feeding read-only
    /// `Deref` / `read_via_copy`.
    OffsetElemPtr,
}

fn is_mut_ref_ty(types: &TypeTable, global: &BTreeMap<TypeId, TypeDescriptor>, ty: TypeId) -> bool {
    matches!(
        lookup_desc(types.peeled(ty), types, global).map(|d| &d.kind),
        Some(TypeKind::Reference { mutable: true, .. })
    )
}

fn ptr_pointee_peeled(
    types: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    ty: TypeId,
) -> Option<TypeId> {
    let peeled = types.peeled(ty);
    let pointee = match lookup_desc(peeled, types, global)?.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => pointee,
        _ => return None,
    };
    if types.crosses_transparent_union(pointee) {
        return None;
    }
    Some(types.peeled(pointee))
}

fn is_transparent_wrap(
    func: &Func,
    types: &TypeTable,
    ty: TypeId,
    fields: &[ValueId],
    v: ValueId,
) -> bool {
    if types.crosses_transparent_union(ty) {
        return false;
    }
    let Some(tf) = types.transparent_field(ty) else {
        return false;
    };
    let tf_idx = tf.field as usize;
    fields.get(tf_idx) == Some(&v)
        && fields
            .iter()
            .enumerate()
            .all(|(i, &f)| i == tf_idx || (f != v && types.is_zst(func.values[f].ty)))
}

fn is_transparent_extract(
    func: &Func,
    types: &TypeTable,
    base: ValueId,
    variant: Option<u32>,
    field: u32,
) -> bool {
    if variant.is_some() {
        return false;
    }
    let base_ty = func.values[base].ty;
    !types.crosses_transparent_union(base_ty)
        && types
            .transparent_field(base_ty)
            .is_some_and(|tf| tf.field == field)
}

fn is_pure_flat_ref_source(func: &Func, v: ValueId) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            if op.result == Some(v) {
                return matches!(
                    op.kind,
                    OpKind::Const(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Field { .. }
                        | OpKind::BorrowView { .. }
                        | OpKind::Cast {
                            kind: CastKind::Subtype | CastKind::PointerCoercion,
                            ..
                        }
                );
            }
        }
    }
    // Block/entry parameters are always pure local bindings.
    true
}

enum SliceStepOutcome {
    Accepted,
    Unhandled,
    Rejected,
}

struct LocalReadOnlySliceAudit<'a> {
    func: &'a Func,
    uses: &'a FuncUseInfo,
    types: &'a TypeTable,
    interns: &'a Interns,
    global: &'a BTreeMap<TypeId, TypeDescriptor>,
    info: FlatI64ArrayInfo,
    roles: BTreeMap<ValueId, LocalReadOnlySliceRole>,
    queue: Vec<ValueId>,
    has_elem_access: bool,
}

impl<'a> LocalReadOnlySliceAudit<'a> {
    fn record(&mut self, res: ValueId, next_role: LocalReadOnlySliceRole) -> bool {
        match self.roles.get(&res) {
            Some(&existing) => existing == next_role,
            None => {
                self.roles.insert(res, next_role);
                self.queue.push(res);
                true
            }
        }
    }

    fn step_common(
        &mut self,
        v: ValueId,
        role: LocalReadOnlySliceRole,
        uop: &Op,
    ) -> SliceStepOutcome {
        match &uop.kind {
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if *r == v && path.is_empty() => SliceStepOutcome::Accepted,
            OpKind::Copy(src) | OpKind::Move(src) if *src == v => match uop.result {
                Some(res) if self.record(res, role) => SliceStepOutcome::Accepted,
                _ => SliceStepOutcome::Rejected,
            },
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields,
            } if is_transparent_wrap(self.func, self.types, *ty, fields, v)
                && !is_mut_ref_ty(self.types, self.global, *ty) =>
            {
                match uop.result {
                    Some(res) if self.record(res, role) => SliceStepOutcome::Accepted,
                    _ => SliceStepOutcome::Rejected,
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if *base == v
                && is_transparent_extract(self.func, self.types, *base, *variant, *field) =>
            {
                match uop.result {
                    Some(res)
                        if !is_mut_ref_ty(self.types, self.global, self.func.values[res].ty)
                            && self.record(res, role) =>
                    {
                        SliceStepOutcome::Accepted
                    }
                    _ => SliceStepOutcome::Rejected,
                }
            }
            _ => SliceStepOutcome::Unhandled,
        }
    }

    fn step_slice_use(&mut self, v: ValueId, uop: &Op) -> bool {
        match &uop.kind {
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: uv,
                ..
            } if *uv == v => true,
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v] && self.interns.str(*name) == Some("ptr_metadata") =>
            {
                true
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == v => {
                let Some(res) = uop.result else {
                    return false;
                };
                let res_ty = self.func.values[res].ty;
                if is_mut_ref_ty(self.types, self.global, res_ty) {
                    return false;
                }
                let Some(res_pt) = ptr_pointee_peeled(self.types, self.global, res_ty) else {
                    return false;
                };
                match path.as_slice() {
                    [Proj::Deref] => {
                        let is_slice = matches!(
                            lookup_desc(res_pt, self.types, self.global).map(|d| &d.kind),
                            Some(TypeKind::Slice(el)) if self.types.peeled(*el) == self.info.elem_ty
                        );
                        is_slice && self.record(res, LocalReadOnlySliceRole::Slice)
                    }
                    [Proj::Deref, step] => {
                        if res_pt != self.info.elem_ty {
                            return false;
                        }
                        let step_ok = match *step {
                            Proj::Index(idx_v) => {
                                idx_v != v
                                    && self.types.int_repr(self.func.values[idx_v].ty)
                                        == IntRepr::Number
                            }
                            Proj::ConstantIndex {
                                offset, from_end, ..
                            } => {
                                let len = self.info.len as u64;
                                let idx = if from_end {
                                    len.checked_sub(offset)
                                } else {
                                    Some(offset)
                                };
                                idx.is_some_and(|k| k < len)
                            }
                            _ => false,
                        };
                        step_ok && self.record(res, LocalReadOnlySliceRole::OffsetElemPtr)
                    }
                    _ => false,
                }
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[0] == v
                    && args[1] != v
                    && self.interns.str(*name) == Some("slice_get_unchecked") =>
            {
                let Some(res) = uop.result else {
                    return false;
                };
                let res_ty = self.func.values[res].ty;
                self.types.int_repr(self.func.values[args[1]].ty) == IntRepr::Number
                    && !is_mut_ref_ty(self.types, self.global, res_ty)
                    && ptr_pointee_peeled(self.types, self.global, res_ty)
                        == Some(self.info.elem_ty)
                    && self.record(res, LocalReadOnlySliceRole::OffsetElemPtr)
            }
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PtrToPtr | CastKind::PointerCoercion,
                v: src,
                to,
                ..
            } if *src == v => {
                let Some(res) = uop.result else {
                    return false;
                };
                if is_mut_ref_ty(self.types, self.global, *to) {
                    return false;
                }
                let Some(to_pt) = ptr_pointee_peeled(self.types, self.global, *to) else {
                    return false;
                };
                let next_role = if matches!(
                    lookup_desc(to_pt, self.types, self.global).map(|d| &d.kind),
                    Some(TypeKind::Slice(el)) if self.types.peeled(*el) == self.info.elem_ty
                ) {
                    LocalReadOnlySliceRole::Slice
                } else if to_pt == self.info.elem_ty {
                    LocalReadOnlySliceRole::BaseElemPtr
                } else {
                    return false;
                };
                self.record(res, next_role)
            }
            _ => false,
        }
    }

    fn step_base_offset(&mut self, idx_v: ValueId, uop: &Op) -> bool {
        let Some(res) = uop.result else {
            return false;
        };
        let res_ty = self.func.values[res].ty;
        self.types.int_repr(self.func.values[idx_v].ty) == IntRepr::Number
            && !is_mut_ref_ty(self.types, self.global, res_ty)
            && ptr_pointee_peeled(self.types, self.global, res_ty) == Some(self.info.elem_ty)
            && self.record(res, LocalReadOnlySliceRole::OffsetElemPtr)
    }

    fn step_elem_use(&mut self, v: ValueId, role: LocalReadOnlySliceRole, uop: &Op) -> bool {
        match &uop.kind {
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == v && path.as_slice() == [Proj::Deref] => {
                let Some(res) = uop.result else {
                    return false;
                };
                let res_ty = self.func.values[res].ty;
                !is_mut_ref_ty(self.types, self.global, res_ty)
                    && ptr_pointee_peeled(self.types, self.global, res_ty)
                        == Some(self.info.elem_ty)
                    && self.record(res, role)
            }
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PtrToPtr | CastKind::PointerCoercion,
                v: src,
                to,
                ..
            } if *src == v => {
                let Some(res) = uop.result else {
                    return false;
                };
                !is_mut_ref_ty(self.types, self.global, *to)
                    && ptr_pointee_peeled(self.types, self.global, *to) == Some(self.info.elem_ty)
                    && self.record(res, role)
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } if role == LocalReadOnlySliceRole::BaseElemPtr && *l == v && *r != v => {
                self.step_base_offset(*r, uop)
            }
            OpKind::Intrinsic { name, args, .. }
                if role == LocalReadOnlySliceRole::BaseElemPtr
                    && args.len() == 2
                    && args[0] == v
                    && args[1] != v
                    && matches!(self.interns.str(*name), Some("offset" | "arith_offset")) =>
            {
                self.step_base_offset(args[1], uop)
            }
            OpKind::Deref(ptr) if *ptr == v => {
                let Some(res) = uop.result else {
                    return false;
                };
                if self.types.peeled(self.func.values[res].ty) != self.info.elem_ty {
                    return false;
                }
                self.has_elem_access = true;
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v] && self.interns.str(*name) == Some("read_via_copy") =>
            {
                let Some(res) = uop.result else {
                    return false;
                };
                if self.types.peeled(self.func.values[res].ty) != self.info.elem_ty {
                    return false;
                }
                self.has_elem_access = true;
                true
            }
            _ => false,
        }
    }

    fn run(&mut self, src_arr_ref: ValueId) -> bool {
        while let Some(v) = self.queue.pop() {
            if self
                .uses
                .term_used
                .get(v.0 as usize)
                .copied()
                .unwrap_or(true)
            {
                return false;
            }
            let Some(use_list) = self.uses.val_uses.get(v.0 as usize) else {
                return false;
            };
            let role = self.roles[&v];
            for &(bi, oi) in use_list {
                let Some(uop) = self.func.blocks.get(bi).and_then(|b| b.op(oi)) else {
                    return false;
                };
                match self.step_common(v, role, uop) {
                    SliceStepOutcome::Accepted => continue,
                    SliceStepOutcome::Rejected => return false,
                    SliceStepOutcome::Unhandled => {}
                }
                let ok = match role {
                    LocalReadOnlySliceRole::Slice => self.step_slice_use(v, uop),
                    LocalReadOnlySliceRole::BaseElemPtr | LocalReadOnlySliceRole::OffsetElemPtr => {
                        self.step_elem_use(v, role, uop)
                    }
                };
                if !ok {
                    return false;
                }
            }
        }
        !self.has_elem_access || is_pure_flat_ref_source(self.func, src_arr_ref)
    }
}

/// Fail-closed check matching `i64_pair::arrays::collect_flat_readonly_slice_closure` 1:1:
/// returns `true` iff an immutable `&[u64; N] -> &[u64]` coercion `root` stays strictly within
/// local non-escaping read-only slice/iterator operations that lower directly to `Int32Array(2 * N)`.
#[expect(
    clippy::too_many_arguments,
    reason = "fail-closed local read-only slice audit mirrors i64_pair::arrays lowering requirements"
)]
fn value_used_only_by_local_readonly_slice_ops(
    func: &Func,
    uses: &FuncUseInfo,
    types: &TypeTable,
    interns: &Interns,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    src_arr_ref: ValueId,
    root: ValueId,
    info: FlatI64ArrayInfo,
) -> bool {
    let mut roles = BTreeMap::new();
    roles.insert(root, LocalReadOnlySliceRole::Slice);
    let mut audit = LocalReadOnlySliceAudit {
        func,
        uses,
        types,
        interns,
        global,
        info,
        roles,
        queue: vec![root],
        has_elem_access: false,
    };
    audit.run(src_arr_ref)
}

#[expect(
    clippy::too_many_arguments,
    reason = "BorrowView audit walks projection path and checks element-pointer non-escape"
)]
fn audit_borrow_view_op(
    func: &Func,
    def_block: RBlockId,
    op: &Op,
    root: Root,
    path: &[Proj],
    uses: &mut Option<FuncUseInfo>,
    types: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let Some(mut cur_ty) = func.root_ty(root) else {
        return;
    };
    let mut prefix_has_raw_deref = false;
    let mut prefix_has_subslice = false;
    let mut prefix_has_dyn_index = false;

    for (step_idx, step) in path.iter().enumerate() {
        let peeled = types.peeled(cur_ty);
        match *step {
            Proj::Deref => {
                if let Some(desc) = lookup_desc(peeled, types, global) {
                    match desc.kind {
                        TypeKind::Reference { pointee, .. } => {
                            if desc.js.pointer_form == Some(PointerForm::Slot)
                                && candidates.contains_key(&types.peeled(pointee))
                            {
                                disqualified.insert(types.peeled(pointee));
                            }
                            cur_ty = pointee;
                        }
                        TypeKind::RawPointer { pointee, .. } => {
                            prefix_has_raw_deref = true;
                            if candidates.contains_key(&types.peeled(pointee)) {
                                disqualified.insert(types.peeled(pointee));
                            }
                            cur_ty = pointee;
                        }
                        _ => return,
                    }
                } else {
                    return;
                }
            }
            Proj::Field { ty, .. } => {
                cur_ty = ty;
            }
            Proj::Downcast { .. } => {}
            Proj::Subslice { .. } => {
                if candidates.contains_key(&peeled) {
                    disqualified.insert(peeled);
                }
                prefix_has_subslice = true;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                if let Some(&info) = candidates.get(&peeled) {
                    let uses_info = uses.get_or_insert_with(|| FuncUseInfo::build(func));
                    let tail_empty = step_idx + 1 == path.len();
                    let prefix_ok = !prefix_has_raw_deref
                        && !prefix_has_subslice
                        && (!prefix_has_dyn_index
                            || op.result.is_some_and(|ep| {
                                elem_ptr_stays_in_block(func, uses_info, ep, def_block)
                            }));
                    let elem_ok = tail_empty
                        && prefix_ok
                        && op.result.is_some_and(|ep| {
                            elem_ptr_is_local_only(func, uses_info, types, ep, info.elem_ty)
                        });
                    if !elem_ok {
                        disqualified.insert(peeled);
                    }
                    return;
                }
                if matches!(*step, Proj::Index(_)) {
                    prefix_has_dyn_index = true;
                }
                let Some(elem) = lookup_desc(peeled, types, global).and_then(|d| match d.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => Some(element),
                    _ => None,
                }) else {
                    return;
                };
                cur_ty = elem;
            }
        }
    }
}

fn elem_ptr_stays_in_block(
    func: &Func,
    uses: &FuncUseInfo,
    ep: ValueId,
    def_block: RBlockId,
) -> bool {
    let mut queue = vec![ep];
    let mut seen = BTreeSet::new();
    seen.insert(ep);
    while let Some(p) = queue.pop() {
        if uses.term_used.get(p.0 as usize).copied().unwrap_or(true) {
            return false;
        }
        let Some(use_list) = uses.val_uses.get(p.0 as usize) else {
            return false;
        };
        for &(bi, oi) in use_list {
            if bi != def_block {
                return false;
            }
            let Some(uop) = func.blocks.get(bi).and_then(|b| b.op(oi)) else {
                return false;
            };
            if let OpKind::Copy(s)
            | OpKind::Move(s)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: s,
                ..
            } = &uop.kind
            {
                if *s == p {
                    if let Some(res) = uop.result {
                        if seen.insert(res) {
                            queue.push(res);
                        }
                    }
                }
            }
        }
    }
    true
}

/// Returns `true` iff element pointer `ep` (into a `[u64; N]`/`[i64; N]`) only ever feeds local
/// single-element `Deref`, `StoreThrough`, `Drop::None`, or safe non-escaping aliases
/// (`Copy`/`Move`/`Cast(Subtype)`/reborrow `BorrowView([Deref])`).
fn elem_ptr_is_local_only(
    func: &Func,
    uses: &FuncUseInfo,
    types: &TypeTable,
    ep: ValueId,
    elem_ty: TypeId,
) -> bool {
    let peeled_elem = types.peeled(elem_ty);
    let mut queue = vec![ep];
    let mut seen = BTreeSet::new();
    seen.insert(ep);
    while let Some(p) = queue.pop() {
        if uses.term_used.get(p.0 as usize).copied().unwrap_or(true) {
            return false;
        }
        let Some(use_list) = uses.val_uses.get(p.0 as usize) else {
            return false;
        };
        for &(bi, oi) in use_list {
            let Some(uop) = func.blocks.get(bi).and_then(|b| b.op(oi)) else {
                return false;
            };
            match &uop.kind {
                OpKind::Deref(ptr) if *ptr == p => {
                    let Some(res) = uop.result else {
                        return false;
                    };
                    if types.peeled(func.values[res].ty) != peeled_elem {
                        return false;
                    }
                }
                OpKind::StoreThrough { ptr, v } if *ptr == p && *v != p => {
                    if types.peeled(func.values[*v].ty) != peeled_elem {
                        return false;
                    }
                }
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == p && path.is_empty() => {}
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src == p => {
                    let Some(res) = uop.result else {
                        return false;
                    };
                    if seen.insert(res) {
                        queue.push(res);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } if *r == p && path.as_slice() == [Proj::Deref] => {
                    let Some(res) = uop.result else {
                        return false;
                    };
                    if seen.insert(res) {
                        queue.push(res);
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "RawView audit walks path and disqualifies any touched candidate array"
)]
fn audit_raw_view_op(
    func: &Func,
    op: &Op,
    root: Root,
    path: &[Proj],
    types: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
        if let Some(pt) = value::pointee_of(types, res_ty) {
            disqualify_direct_or_array_elem(
                pt,
                Some(types),
                global,
                candidates,
                candidate_bearing,
                disqualified,
            );
        }
    }
    let Some(mut cur_ty) = func.root_ty(root) else {
        return;
    };
    for step in path {
        let peeled = types.peeled(cur_ty);
        if candidates.contains_key(&peeled) {
            disqualified.insert(peeled);
        }
        match *step {
            Proj::Deref => {
                let Some(pt) = value::pointee_of(types, cur_ty) else {
                    return;
                };
                cur_ty = pt;
            }
            Proj::Field { ty, .. } => {
                cur_ty = ty;
            }
            Proj::Downcast { .. } | Proj::Subslice { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(elem) = lookup_desc(peeled, types, global).and_then(|d| match d.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => Some(element),
                    _ => None,
                }) else {
                    return;
                };
                cur_ty = elem;
            }
        }
    }
    let final_peeled = types.peeled(cur_ty);
    if candidates.contains_key(&final_peeled) {
        disqualified.insert(final_peeled);
    }
}

fn audit_drop_op(
    func: &Func,
    root: Root,
    path: &[Proj],
    types: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let Some(mut cur_ty) = func.root_ty(root) else {
        return;
    };
    for step in path {
        let peeled = types.peeled(cur_ty);
        if candidates.contains_key(&peeled) {
            disqualified.insert(peeled);
        }
        match *step {
            Proj::Deref => {
                let Some(pt) = value::pointee_of(types, cur_ty) else {
                    return;
                };
                cur_ty = pt;
            }
            Proj::Field { ty, .. } => cur_ty = ty,
            Proj::Downcast { .. } | Proj::Subslice { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(elem) = lookup_desc(peeled, types, global).and_then(|d| match d.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => Some(element),
                    _ => None,
                }) else {
                    return;
                };
                cur_ty = elem;
            }
        }
    }
    let final_peeled = types.peeled(cur_ty);
    if candidates.contains_key(&final_peeled) {
        disqualified.insert(final_peeled);
    }
}

fn is_safe_non_memory_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "ptr_metadata"
            | "black_box"
            | "likely"
            | "unlikely"
            | "rustc_peek"
            | "assume"
            | "cold_path"
            | "abort"
            | "unreachable"
            | "caller_location"
            | "type_id"
            | "type_name"
            | "size_of"
            | "min_align_of"
            | "align_of"
            | "needs_drop"
            | "discriminant_value"
            | "forget"
            | "const_eval_select"
            | "ub_checks"
            | "contract_checks"
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "intrinsic audit checks memory/volatile/atomic/transmute/raw-eq intrinsics fail-closed"
)]
fn audit_intrinsic_op(
    func: &Func,
    op: &Op,
    name: Option<&str>,
    itypes: &[TypeId],
    args: &[ValueId],
    types: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    if name.is_some_and(is_safe_non_memory_intrinsic) {
        return;
    }
    // Fail-closed: any raw-memory, volatile, atomic, transmute, copy, swap, comparison, offset,
    // or unknown intrinsic disqualifies all candidates structurally reachable from its type
    // arguments, operand types, pointee types, and result type.
    let all_tys = itypes
        .iter()
        .copied()
        .chain(args.iter().filter_map(|&a| func.ty(a)))
        .chain(op.result.and_then(|r| func.ty(r)));
    for ty in all_tys {
        if !candidate_bearing.contains(&ty) {
            continue;
        }
        disqualify_inline_contained(
            ty,
            Some(types),
            global,
            candidates,
            candidate_bearing,
            disqualified,
        );
        if let Some(pt) = value::pointee_of(types, ty).or_else(|| peel_ptr_pointee(types, ty)) {
            disqualify_inline_contained(
                pt,
                Some(types),
                global,
                candidates,
                candidate_bearing,
                disqualified,
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "ConstTree audit verifies static paths, Dyn vtables, and scalar constant representability"
)]
fn audit_const_tree(
    root: &ConstTree,
    root_ty: TypeId,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    escape_roots: &mut Vec<(TypeId, TypeEscapeFlags)>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let types = &interns.types;
    let mut stack: Vec<(&ConstTree, Option<TypeId>)> = vec![(root, Some(root_ty))];
    while let Some((tree, ty_opt)) = stack.pop() {
        if let Some(ty) = ty_opt {
            let peeled = types.peeled(ty);
            if let Some(&info) = candidates.get(&peeled) {
                if extract_const_i64_array_bits(info, tree, types).is_none() {
                    disqualified.insert(peeled);
                }
            }
        }
        match tree {
            ConstTree::StaticField { target, path } => {
                audit_static_path(
                    target,
                    path.iter(),
                    false,
                    interns,
                    table,
                    global,
                    candidates,
                    disqualified,
                );
            }
            ConstTree::StaticSlice { target, path, .. } => {
                audit_static_path(
                    target,
                    path.iter(),
                    true,
                    interns,
                    table,
                    global,
                    candidates,
                    disqualified,
                );
            }
            ConstTree::Global { target, offset } => {
                if *offset != 0 {
                    if let rcgjs_object::jir::semantic::GlobalReference::Static(stat) = target {
                        if let Some(s_item) = interns.str(stat.link_name).and_then(|n| table.get(n))
                        {
                            if let (Some(s_body), Some(s_interns)) = (
                                s_item.jir.body().and_then(Body::as_static),
                                s_item.jir.interns(),
                            ) {
                                disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                            }
                        }
                    }
                }
            }
            ConstTree::Dyn { data, concrete, .. } => {
                if candidate_bearing.contains(concrete) {
                    escape_roots.push((*concrete, TypeEscapeFlags::VTABLE_CONCRETE));
                }
                stack.push((data, Some(*concrete)));
            }
            ConstTree::Reference(inner) => {
                let inner_ty = ty_opt.and_then(|t| value::pointee_of(types, t));
                stack.push((inner, inner_ty));
            }
            ConstTree::Aggregate(subs) => {
                let sub_tys = ty_opt.and_then(|t| {
                    let desc = lookup_desc(types.peeled(t), types, global)?;
                    match &desc.kind {
                        TypeKind::Adt {
                            kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                            ..
                        } => Some(fields.iter().map(|f| f.ty).collect::<Vec<_>>()),
                        TypeKind::Tuple(elems)
                        | TypeKind::Closure { upvars: elems, .. }
                        | TypeKind::CoroutineClosure { upvars: elems, .. } => Some(elems.clone()),
                        TypeKind::Array { element, .. } => Some(vec![*element; subs.len()]),
                        _ => None,
                    }
                });
                match sub_tys {
                    Some(ts) if ts.len() == subs.len() => {
                        for (sub, st) in subs.iter().zip(ts) {
                            stack.push((sub, Some(st)));
                        }
                    }
                    _ => {
                        for sub in subs {
                            stack.push((sub, None));
                        }
                    }
                }
            }
            ConstTree::Variant { variant, fields } => {
                let field_tys = ty_opt.and_then(|t| {
                    let desc = lookup_desc(types.peeled(t), types, global)?;
                    if let TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    } = &desc.kind
                    {
                        variants
                            .get(*variant as usize)
                            .map(|v| v.fields.iter().map(|f| f.ty).collect::<Vec<_>>())
                    } else {
                        None
                    }
                });
                match field_tys {
                    Some(ts) if ts.len() == fields.len() => {
                        for (sub, st) in fields.iter().zip(ts) {
                            stack.push((sub, Some(st)));
                        }
                    }
                    _ => {
                        for sub in fields {
                            stack.push((sub, None));
                        }
                    }
                }
            }
            ConstTree::Slice(subs) | ConstTree::ConstSlot { elements: subs, .. } => {
                let elem_ty = ty_opt.map(|t| {
                    let pt = value::pointee_of(types, t).unwrap_or(t);
                    match lookup_desc(types.peeled(pt), types, global).map(|d| &d.kind) {
                        Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) => *el,
                        _ => pt,
                    }
                });
                for sub in subs {
                    stack.push((sub, elem_ty));
                }
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. } => {}
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "static path audit checks StaticField/StaticSlice traversals through candidate arrays"
)]
fn audit_static_path<'p>(
    target: &StaticRef,
    path: impl IntoIterator<Item = &'p StaticStep>,
    is_slice: bool,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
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
                // Indexing into a candidate `[u64; N]` via a `ConstTree::StaticField`/`StaticSlice`
                // emits direct `STATIC[idx]` expecting `BigInt[]`; disqualify the array.
                if candidates.contains_key(&peeled) {
                    disqualified.insert(peeled);
                }
                let Some(desc) = lookup_desc(peeled, &s_interns.types, global) else {
                    disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                    return;
                };
                match &desc.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                        cur = *element;
                    }
                    TypeKind::Tuple(elems) => {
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
    if is_slice {
        let final_peeled = peel_global(cur, global);
        if candidates.contains_key(&final_peeled) {
            disqualified.insert(final_peeled);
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
    visit_reachable_types(
        [root],
        |ty| lookup_desc(ty, &interns.types, global),
        Some(interns),
        ChildTypeMode::Full,
        &mut visited,
        |ty, _| {
            disqualified.insert(ty);
            true
        },
    );
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_jir_ssa::repr::{Carrier, CellDef, CellId, Op, RBlock, RTerm, ValueDef, ValueId};
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use rcgjs_object::jir::semantic::{
        AbiSignature, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId, Signature,
        VtableBody,
    };
    use rcgjs_object::jir::summary::ItemSummary;
    use rcgjs_object::jir::types::{AdtMeta, IntFacts, JsFacts, LayoutFacts};

    use super::*;
    use crate::item::{ItemMap, LinkJir, Linkage};

    const UNIT: TypeId = TypeId(1);
    const USIZE: TypeId = TypeId(2);
    const U64: TypeId = TypeId(3);
    const I64: TypeId = TypeId(4);
    const U8: TypeId = TypeId(5);
    const ARR_U64_8: TypeId = TypeId(10);
    const ARR_I64_4: TypeId = TypeId(11);
    const ARR_U64_80: TypeId = TypeId(12);
    const REF_ARR8: TypeId = TypeId(20);
    const MUT_ARR8: TypeId = TypeId(21);
    const REF_ARR4: TypeId = TypeId(22);
    const MUT_ARR4: TypeId = TypeId(23);
    const REF_ARR80: TypeId = TypeId(24);
    const RAW_ARR80: TypeId = TypeId(25);
    const REF_U64: TypeId = TypeId(30);
    const MUT_U64: TypeId = TypeId(31);
    const REF_I64: TypeId = TypeId(32);
    const MUT_I64: TypeId = TypeId(33);
    const SLICE_U64: TypeId = TypeId(40);
    const REF_SLICE_U64: TypeId = TypeId(41);
    const RAW_U8: TypeId = TypeId(42);
    const STATE_STRUCT: TypeId = TypeId(50);
    const MUT_STATE_STRUCT: TypeId = TypeId(51);
    const UNION_WITH_ARR8: TypeId = TypeId(60);

    fn base_js(id: TypeId, is_indirect: bool) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect,
            needs_clone: is_indirect,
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

    fn mk_int(id: TypeId, width: IntWidth, signed: bool) -> TypeDescriptor {
        let mut js = base_js(id, false);
        js.int = Some(IntFacts { width, signed });
        let sz = u64::from(width.bytes());
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(sz, NonZeroU64::new(sz).unwrap()),
            js,
        }
    }

    fn mk_arr(id: TypeId, element: TypeId, length: u64) -> TypeDescriptor {
        let mut js = base_js(id, true);
        js.fields = vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: element,
            offset: 0,
        }];
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Array { element, length },
            layout: LayoutFacts::sized(length * 8, NonZeroU64::new(8).unwrap()),
            js,
        }
    }

    fn mk_ref(id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm) -> TypeDescriptor {
        let mut js = base_js(id, false);
        js.pointer_form = Some(form);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn mk_raw(id: TypeId, pointee: TypeId, mutable: bool) -> TypeDescriptor {
        let mut js = base_js(id, false);
        js.pointer_form = Some(PointerForm::Thin);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer { pointee, mutable },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn base_interns() -> Interns {
        let mut interns = Interns::new();
        let f_state = interns.intern_str("state");
        let s_name = interns.intern_str("StateBox");
        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(UNIT, false),
        });
        interns.intern_type(mk_int(USIZE, IntWidth::W32, false));
        interns.intern_type(mk_int(U64, IntWidth::W64, false));
        interns.intern_type(mk_int(I64, IntWidth::W64, true));
        interns.intern_type(mk_int(U8, IntWidth::W8, false));
        interns.intern_type(mk_arr(ARR_U64_8, U64, 8));
        interns.intern_type(mk_arr(ARR_I64_4, I64, 4));
        interns.intern_type(mk_arr(ARR_U64_80, U64, 80));
        interns.intern_type(mk_ref(REF_ARR8, ARR_U64_8, false, PointerForm::Thin));
        interns.intern_type(mk_ref(MUT_ARR8, ARR_U64_8, true, PointerForm::Thin));
        interns.intern_type(mk_ref(REF_ARR4, ARR_I64_4, false, PointerForm::Thin));
        interns.intern_type(mk_ref(MUT_ARR4, ARR_I64_4, true, PointerForm::Thin));
        interns.intern_type(mk_ref(REF_ARR80, ARR_U64_80, false, PointerForm::Thin));
        interns.intern_type(mk_raw(RAW_ARR80, ARR_U64_80, false));
        interns.intern_type(mk_ref(REF_U64, U64, false, PointerForm::Slot));
        interns.intern_type(mk_ref(MUT_U64, U64, true, PointerForm::Slot));
        interns.intern_type(mk_ref(REF_I64, I64, false, PointerForm::Slot));
        interns.intern_type(mk_ref(MUT_I64, I64, true, PointerForm::Slot));
        interns.intern_type(TypeDescriptor {
            id: SLICE_U64,
            name: None,
            kind: TypeKind::Slice(U64),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(8).unwrap()),
            js: base_js(SLICE_U64, true),
        });
        interns.intern_type(mk_ref(
            REF_SLICE_U64,
            SLICE_U64,
            false,
            PointerForm::FatSlice,
        ));
        interns.intern_type(mk_raw(RAW_U8, U8, false));
        let fields = vec![FieldDescriptor {
            key: FieldKey::Name(f_state),
            ty: ARR_U64_8,
            offset: 0,
        }];
        let mut st_js = base_js(STATE_STRUCT, true);
        st_js.fields = fields.clone();
        interns.intern_type(TypeDescriptor {
            id: STATE_STRUCT,
            name: Some(s_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 100,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_name,
                    fields,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(64, NonZeroU64::new(8).unwrap()),
            js: st_js,
        });
        interns.intern_type(mk_ref(
            MUT_STATE_STRUCT,
            STATE_STRUCT,
            true,
            PointerForm::Thin,
        ));
        interns
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "unit-test LinkItem/Func fixture builder"
    )]
    fn mk_fn_item(
        name: &str,
        item_hash: u64,
        interns: Arc<Interns>,
        args: Vec<TypeId>,
        result: TypeId,
        exported: bool,
        ops: Vec<Op>,
        values: Vec<TypeId>,
        cells: Vec<TypeId>,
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
        let mut func_cells = IndexVec::new();
        for ty in cells {
            func_cells.push(CellDef {
                ty,
                boxed: false,
                origin: OriginId(0),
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
            cells: func_cells,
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
            OriginTable::empty(rcgjs_object::jir::StrId(0)),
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

    fn run_plan(items: Vec<(JsName, LinkItem, Option<Func>)>) -> FlatI64ArrayPlan {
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
        FlatI64ArrayPlan::analyze(&table, &funcs, &repr_bodies, &live, &Opts::default())
    }

    #[test]
    fn commits_internal_u64_and_i64_arrays_with_struct_field_copy_and_const_dyn_indexing() {
        let interns = Arc::new(base_interns());
        // Internal function working on `&mut StateBox`, `&mut [u64; 8]`, `&mut [i64; 4]`:
        // copies `*state` into local cell, reads/writes const & dynamic indices, and checks
        // `PtrMetadata` on a coerced `&[u64]` slice (allowed!).
        let ops = vec![
            // v3 = BorrowView(v0, [Deref, Field(0)]) -> &mut [u64; 8]
            Op {
                result: Some(ValueId(3)),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: ARR_U64_8,
                        },
                    ],
                    mutable: true,
                },
                origin: OriginId(0),
            },
            // v4 = Deref(v3) -> [u64; 8]
            Op {
                result: Some(ValueId(4)),
                kind: OpKind::Deref(ValueId(3)),
                origin: OriginId(0),
            },
            // CellAlloc(0); CellStore(0, v4)
            Op {
                result: None,
                kind: OpKind::CellAlloc(CellId(0)),
                origin: OriginId(0),
            },
            Op {
                result: None,
                kind: OpKind::CellStore {
                    cell: CellId(0),
                    v: ValueId(4),
                },
                origin: OriginId(0),
            },
            // v5 = BorrowView(v3, [Deref, Index(v2)]) -> &mut u64 (dynamic index)
            Op {
                result: Some(ValueId(5)),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(3)),
                    path: vec![Proj::Deref, Proj::Index(ValueId(2))],
                    mutable: true,
                },
                origin: OriginId(0),
            },
            // v6 = Deref(v5) -> u64
            Op {
                result: Some(ValueId(6)),
                kind: OpKind::Deref(ValueId(5)),
                origin: OriginId(0),
            },
            // StoreThrough(v5, v6)
            Op {
                result: None,
                kind: OpKind::StoreThrough {
                    ptr: ValueId(5),
                    v: ValueId(6),
                },
                origin: OriginId(0),
            },
            // v7 = Cast(PointerCoercion, v3 -> &[u64]) consumed ONLY by PtrMetadata!
            Op {
                result: Some(ValueId(7)),
                kind: OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ValueId(3),
                    from: MUT_ARR8,
                    to: REF_SLICE_U64,
                },
                origin: OriginId(0),
            },
            // v8 = Unary(PtrMetadata, v7) -> usize
            Op {
                result: Some(ValueId(8)),
                kind: OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: ValueId(7),
                    ty: REF_SLICE_U64,
                },
                origin: OriginId(0),
            },
            // v9 = BorrowView(v1, [Deref, ConstantIndex(2)]) -> &mut i64
            Op {
                result: Some(ValueId(9)),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(1)),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 2,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: true,
                },
                origin: OriginId(0),
            },
            // v10 = Deref(v9) -> i64
            Op {
                result: Some(ValueId(10)),
                kind: OpKind::Deref(ValueId(9)),
                origin: OriginId(0),
            },
            // StoreThrough(v9, v10)
            Op {
                result: None,
                kind: OpKind::StoreThrough {
                    ptr: ValueId(9),
                    v: ValueId(10),
                },
                origin: OriginId(0),
            },
        ];
        let values = vec![
            MUT_STATE_STRUCT, // 0
            MUT_ARR4,         // 1
            USIZE,            // 2
            MUT_ARR8,         // 3
            ARR_U64_8,        // 4
            MUT_U64,          // 5
            U64,              // 6
            REF_SLICE_U64,    // 7
            USIZE,            // 8
            MUT_I64,          // 9
            I64,              // 10
        ];
        let (n, item, func) = mk_fn_item(
            "compress",
            1,
            interns.clone(),
            vec![MUT_STATE_STRUCT, MUT_ARR4, USIZE],
            UNIT,
            false,
            ops,
            values,
            vec![ARR_U64_8],
        );
        let plan = run_plan(vec![(n, item, Some(func))]);
        assert_eq!(
            plan.info(&interns.types, ARR_U64_8),
            Some(FlatI64ArrayInfo {
                len: 8,
                signed: false,
                elem_ty: U64,
            })
        );
        assert_eq!(
            plan.info(&interns.types, ARR_I64_4),
            Some(FlatI64ArrayInfo {
                len: 4,
                signed: true,
                elem_ty: I64,
            })
        );
        // `RAW_ARR80` exists in the interns table so ARR_U64_80 is cleanly disqualified without
        // affecting distinct ARR_U64_8 or ARR_I64_4!
        const { assert!(FLAT_I64_ARRAY_LOWERING_READY) };
        assert!(!plan.contains(&interns.types, ARR_U64_80));
        assert_eq!(plan.types().collect::<Vec<_>>(), vec![ARR_U64_8, ARR_I64_4]);
        assert_eq!(plan.committed_types().len(), 2);
    }

    #[test]
    fn declines_on_export_escaping_slice_and_escaping_elem_ref() {
        // 1. Exported function taking `&[u64; 8]` disqualifies ARR_U64_8 (but keeps ARR_I64_4).
        {
            let interns = Arc::new(base_interns());
            let (n, item, func) = mk_fn_item(
                "exported_api",
                10,
                interns.clone(),
                vec![REF_ARR8],
                UNIT,
                true,
                Vec::new(),
                vec![REF_ARR8],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(!plan.contains(&interns.types, ARR_U64_8));
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }

        // 2. PointerCoercion `&[u64; 8] -> &[u64]` passed to a call (not PtrMetadata-only) declines.
        {
            let mut interns_raw = base_interns();
            let sink_sym = interns_raw.intern_str("consume_slice");
            let interns = Arc::new(interns_raw);
            let ops = vec![
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 7,
                                    local_hash: 99,
                                },
                                instantiation: 0,
                            },
                            link_name: sink_sym,
                        },
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    origin: OriginId(0),
                },
            ];
            let (n, item, func) = mk_fn_item(
                "coerce_escape",
                11,
                interns.clone(),
                vec![REF_ARR8],
                UNIT,
                false,
                ops,
                vec![REF_ARR8, REF_SLICE_U64],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(!plan.contains(&interns.types, ARR_U64_8));
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }

        // 3. Escaping `&mut u64` element ref passed to a call declines ARR_U64_8.
        {
            let mut interns_raw = base_interns();
            let mutate_sym = interns_raw.intern_str("mutate_elem");
            let interns = Arc::new(interns_raw);
            let ops = vec![
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::ConstantIndex {
                                offset: 1,
                                min_length: 8,
                                from_end: false,
                            },
                        ],
                        mutable: true,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 7,
                                    local_hash: 98,
                                },
                                instantiation: 0,
                            },
                            link_name: mutate_sym,
                        },
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    origin: OriginId(0),
                },
            ];
            let (n, item, func) = mk_fn_item(
                "elem_escape",
                12,
                interns.clone(),
                vec![MUT_ARR8],
                UNIT,
                false,
                ops,
                vec![MUT_ARR8, MUT_U64],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(!plan.contains(&interns.types, ARR_U64_8));
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }
    }

    #[test]
    fn declines_on_intrinsics_raw_cast_union_and_vtable() {
        // 4. `volatile_load` / `copy_nonoverlapping` / raw `*const u8` PtrToPtr declines ARR_U64_8.
        for intrinsic_name in ["volatile_load", "copy_nonoverlapping"] {
            let mut interns_raw = base_interns();
            let iname = interns_raw.intern_str(intrinsic_name);
            let interns = Arc::new(interns_raw);
            let ops = vec![Op {
                result: Some(ValueId(1)),
                kind: OpKind::Intrinsic {
                    name: iname,
                    types: vec![ARR_U64_8],
                    fallback: None,
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                },
                origin: OriginId(0),
            }];
            let (n, item, func) = mk_fn_item(
                "intrinsic_touch",
                13,
                interns.clone(),
                vec![REF_ARR8],
                UNIT,
                false,
                ops,
                vec![REF_ARR8, ARR_U64_8],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                !plan.contains(&interns.types, ARR_U64_8),
                "{intrinsic_name} must disqualify ARR_U64_8"
            );
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }

        // 5. Raw `*const u8` cast on enclosing struct `&mut StateBox` declines ARR_U64_8.
        {
            let interns = Arc::new(base_interns());
            let ops = vec![Op {
                result: Some(ValueId(1)),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: MUT_STATE_STRUCT,
                    to: RAW_U8,
                },
                origin: OriginId(0),
            }];
            let (n, item, func) = mk_fn_item(
                "struct_raw_cast",
                14,
                interns.clone(),
                vec![MUT_STATE_STRUCT],
                UNIT,
                false,
                ops,
                vec![MUT_STATE_STRUCT, RAW_U8],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(!plan.contains(&interns.types, ARR_U64_8));
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }

        // 6. `AdtKind::Union` containing ARR_U64_8 declines ARR_U64_8.
        {
            let mut interns_raw = base_interns();
            let u_name = interns_raw.intern_str("UnionArr");
            let f_a = interns_raw.intern_str("a");
            let u_fields = vec![FieldDescriptor {
                key: FieldKey::Name(f_a),
                ty: ARR_U64_8,
                offset: 0,
            }];
            let mut u_js = base_js(UNION_WITH_ARR8, true);
            u_js.fields = u_fields.clone();
            interns_raw.intern_type(TypeDescriptor {
                id: UNION_WITH_ARR8,
                name: Some(u_name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 200,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Union {
                        name: u_name,
                        fields: u_fields,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(64, NonZeroU64::new(8).unwrap()),
                js: u_js,
            });
            let interns = Arc::new(interns_raw);
            let (n, item, func) = mk_fn_item(
                "uses_union",
                15,
                interns.clone(),
                vec![],
                UNIT,
                false,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(!plan.contains(&interns.types, ARR_U64_8));
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }

        // 7. `Vtable` referencing `StateBox` (which contains ARR_U64_8) declines ARR_U64_8.
        {
            let interns = Arc::new(base_interns());
            let (fn_name, fn_item, fn_func) = mk_fn_item(
                "internal_fn",
                16,
                interns.clone(),
                vec![],
                UNIT,
                false,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            let vt_name = JsName::new("vtable_state".to_owned());
            let vt_body = Body::Vtable(VtableBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash: 900,
                    },
                    instantiation: 0,
                },
                concrete: STATE_STRUCT,
                trait_ref: None,
                size: 64,
                align: NonZeroU64::new(8).unwrap(),
                drop_in_place: None,
                methods: Vec::new(),
            });
            let vt_summary =
                ItemSummary::synthetic_available(vt_name.clone(), None).with_kind(ItemKind::Vtable);
            let vt_item = LinkItem {
                name: vt_name.clone(),
                kind: ItemKind::Vtable,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "vtable_state".to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_decoded(
                    vt_summary,
                    vt_body,
                    OriginTable::empty(rcgjs_object::jir::StrId(0)),
                    interns.clone(),
                ),
            };
            let plan = run_plan(vec![
                (fn_name, fn_item, Some(fn_func)),
                (vt_name, vt_item, None),
            ]);
            assert!(!plan.contains(&interns.types, ARR_U64_8));
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "multi-case test fixture verifying accepted and rejected coercion shapes"
    )]
    fn flat_i64_array_accepts_local_readonly_slice_iter_coercion_and_rejects_mut_or_escaping() {
        const RAW_SLICE_U64: TypeId = TypeId(70);
        const RAW_U64: TypeId = TypeId(71);
        const MUT_RAW_U64: TypeId = TypeId(72);
        const NONNULL_U64: TypeId = TypeId(73);
        const MUT_SLICE_U64: TypeId = TypeId(74);

        let mk_iter_interns = || {
            let mut interns = base_interns();
            let nn_name = interns.intern_str("NonNull");
            let ptr_field = interns.intern_str("pointer");
            interns.intern_type(mk_raw(RAW_SLICE_U64, SLICE_U64, false));
            interns.intern_type(mk_raw(RAW_U64, U64, false));
            interns.intern_type(mk_raw(MUT_RAW_U64, U64, true));
            interns.intern_type(mk_ref(
                MUT_SLICE_U64,
                SLICE_U64,
                true,
                PointerForm::FatSlice,
            ));
            let nn_fields = vec![FieldDescriptor {
                key: FieldKey::Name(ptr_field),
                ty: RAW_U64,
                offset: 0,
            }];
            let mut nn_js = base_js(NONNULL_U64, false);
            nn_js.transparent = Some(rcgjs_object::jir::types::TransparentField {
                field: 0,
                ty: RAW_U64,
            });
            nn_js.peeled = RAW_U64;
            nn_js.fields = nn_fields.clone();
            interns.intern_type(TypeDescriptor {
                id: NONNULL_U64,
                name: Some(nn_name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 200,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: nn_name,
                        fields: nn_fields,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: nn_js,
            });
            interns
        };

        // 1. Accepted: `&[u64; 8] -> &[u64]` feeding `PtrMetadata`, `RawView([Deref])`,
        //    `Cast(PtrToPtr -> *const u64)`, `NonNull` (`Aggregate`/`Field`), `BinaryOp::Offset`,
        //    `BorrowView([Deref])`, `Deref`, `BorrowView([Deref, Index])`, and `slice_get_unchecked`.
        {
            let mut interns_raw = mk_iter_interns();
            let sym_sgu = interns_raw.intern_str("slice_get_unchecked");
            let sym_rvc = interns_raw.intern_str("read_via_copy");
            let interns = Arc::new(interns_raw);
            let ops = vec![
                // v2 = Cast(PointerCoercion, v0: &[u64; 8] -> &[u64])
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                // v3 = PtrMetadata(v2)
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: ValueId(2),
                        ty: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                // v4 = RawView(v2, [Deref]) -> *const [u64]
                Op {
                    result: Some(ValueId(4)),
                    kind: OpKind::RawView {
                        root: Root::Value(ValueId(2)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    origin: OriginId(0),
                },
                // v5 = Cast(PtrToPtr, v4 -> *const u64)
                Op {
                    result: Some(ValueId(5)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(4),
                        from: RAW_SLICE_U64,
                        to: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                // v6 = Aggregate(NonNull<u64>, [v5])
                Op {
                    result: Some(ValueId(6)),
                    kind: OpKind::Aggregate {
                        ty: NONNULL_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(5)],
                    },
                    origin: OriginId(0),
                },
                // v7 = Field(v6, 0) -> *const u64
                Op {
                    result: Some(ValueId(7)),
                    kind: OpKind::Field {
                        base: ValueId(6),
                        variant: None,
                        field: 0,
                    },
                    origin: OriginId(0),
                },
                // v8 = Binary(Offset, v7, v1: usize) -> *const u64
                Op {
                    result: Some(ValueId(8)),
                    kind: OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(7),
                        r: ValueId(1),
                        ty: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                // v9 = BorrowView(v8, [Deref], mutable: false) -> &u64
                Op {
                    result: Some(ValueId(9)),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(8)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    origin: OriginId(0),
                },
                // v10 = Deref(v9) -> u64
                Op {
                    result: Some(ValueId(10)),
                    kind: OpKind::Deref(ValueId(9)),
                    origin: OriginId(0),
                },
                // v11 = Intrinsic("slice_get_unchecked", [v2, v1]) -> *const u64
                Op {
                    result: Some(ValueId(11)),
                    kind: OpKind::Intrinsic {
                        name: sym_sgu,
                        types: vec![U64],
                        fallback: None,
                        args: vec![ValueId(2), ValueId(1)],
                        track_caller: CallerLocation::None,
                    },
                    origin: OriginId(0),
                },
                // v12 = Intrinsic("read_via_copy", [v11]) -> u64
                Op {
                    result: Some(ValueId(12)),
                    kind: OpKind::Intrinsic {
                        name: sym_rvc,
                        types: vec![U64],
                        fallback: None,
                        args: vec![ValueId(11)],
                        track_caller: CallerLocation::None,
                    },
                    origin: OriginId(0),
                },
            ];
            let values = vec![
                REF_ARR8,      // 0
                USIZE,         // 1
                REF_SLICE_U64, // 2
                USIZE,         // 3
                RAW_SLICE_U64, // 4
                RAW_U64,       // 5
                NONNULL_U64,   // 6
                RAW_U64,       // 7
                RAW_U64,       // 8
                REF_U64,       // 9
                U64,           // 10
                RAW_U64,       // 11
                U64,           // 12
            ];
            let (n, item, func) = mk_fn_item(
                "readonly_slice_iter",
                21,
                interns.clone(),
                vec![REF_ARR8, USIZE],
                UNIT,
                false,
                ops,
                values,
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                plan.contains(&interns.types, ARR_U64_8),
                "local read-only slice iter coercion must commit ARR_U64_8"
            );
        }

        // 2. Rejected: mutable `&mut [u64; 8] -> &mut [u64]` slice indexing must fail closed!
        {
            let interns = Arc::new(mk_iter_interns());
            let ops = vec![
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: MUT_ARR8,
                        to: MUT_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                        mutable: false,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(4)),
                    kind: OpKind::Deref(ValueId(3)),
                    origin: OriginId(0),
                },
            ];
            let values = vec![MUT_ARR8, USIZE, MUT_SLICE_U64, REF_U64, U64];
            let (n, item, func) = mk_fn_item(
                "mut_slice_coerce",
                22,
                interns.clone(),
                vec![MUT_ARR8, USIZE],
                UNIT,
                false,
                ops,
                values,
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                !plan.contains(&interns.types, ARR_U64_8),
                "&mut [u64] slice coercion must be rejected"
            );
        }

        // 3. Rejected: writing through `*mut u64` derived from `&[u64; 8] -> &[u64]` fails closed!
        {
            let interns = Arc::new(mk_iter_interns());
            let ops = vec![
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: REF_SLICE_U64,
                        to: MUT_RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::StoreThrough {
                        ptr: ValueId(3),
                        v: ValueId(1),
                    },
                    origin: OriginId(0),
                },
            ];
            let values = vec![REF_ARR8, U64, REF_SLICE_U64, MUT_RAW_U64];
            let (n, item, func) = mk_fn_item(
                "store_through_coerced",
                23,
                interns.clone(),
                vec![REF_ARR8, U64],
                UNIT,
                false,
                ops,
                values,
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                !plan.contains(&interns.types, ARR_U64_8),
                "StoreThrough on coerced slice element pointer must be rejected"
            );
        }

        // 4. Rejected: escaping `*const u64` derived from `&[u64; 8] -> &[u64]` into a call!
        {
            let mut interns_raw = mk_iter_interns();
            let sink_sym = interns_raw.intern_str("consume_raw_u64");
            let interns = Arc::new(interns_raw);
            let ops = vec![
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: REF_SLICE_U64,
                        to: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 7,
                                    local_hash: 299,
                                },
                                instantiation: 0,
                            },
                            link_name: sink_sym,
                        },
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    origin: OriginId(0),
                },
            ];
            let values = vec![REF_ARR8, REF_SLICE_U64, RAW_U64];
            let (n, item, func) = mk_fn_item(
                "escaping_raw_ptr",
                24,
                interns.clone(),
                vec![REF_ARR8],
                UNIT,
                false,
                ops,
                values,
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                !plan.contains(&interns.types, ARR_U64_8),
                "escaping element pointer from coerced slice must be rejected"
            );
        }
    }
}
