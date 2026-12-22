//! `String` and `Vec<T, Global>` internal-access auditing, drop-glue classification,
//! TypedArray element planning, `packed_arr_vec_types` planning, and post-SSA Smi `u32` field
//! filtering.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::ControlFlow;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RCallee, Root, ValueId};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BodySemantic, CallSemantic, CastKind, ConstTree, DropGlue};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, FloatWidth, IntWidth,
    PinnedBoundary, RepresentationCandidate, TypeDescriptor, TypeId, TypeKind, TypeTable,
};

use crate::analysis::byte_views::reachable_blocks;
use crate::analysis::vocab::Types;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::ptr_key::TypeTableKey;

use super::{peel_ptr_pointee, walk_place_fields, HeapPlan, TrackedSet};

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
/// Filters candidate `(struct_ty, field_idx)` entries (for `smi_u32_fields` / `split_i64_fields`)
/// under `ByteViewMode::RawByteDerefs`, preserving every pure World-1 struct whose pointer never
/// escapes into a `RawByteDerefs` / raw-byte component.
pub fn filter_ptr_world_escaped_fields(
    table: &BTreeMap<JsName, LinkItem>,
    ptr_world: Option<&crate::analysis::ptr_world::PtrWorldPlan>,
    raw_byte_derefs: bool,
    candidates: &BTreeSet<(TypeId, u32)>,
) -> BTreeSet<(TypeId, u32)> {
    if candidates.is_empty() {
        return BTreeSet::new();
    }
    if !raw_byte_derefs {
        return candidates.clone();
    }
    let Some(pw) = ptr_world else {
        return BTreeSet::new();
    };
    let candidate_tys: BTreeSet<TypeId> = candidates.iter().map(|&(ty, _)| ty).collect();
    let mut resolved_tys: BTreeSet<TypeId> = BTreeSet::new();
    let mut escaped_tys: BTreeSet<TypeId> = BTreeSet::new();
    let mut seen_tables = BTreeSet::new();
    for item in table.values() {
        let Some(types) = item.jir.interns().map(|i| &i.types) else {
            continue;
        };
        if !seen_tables.insert(TypeTableKey::of(types)) {
            continue;
        }
        for &ty in &candidate_tys {
            if escaped_tys.contains(&ty) {
                continue;
            }
            if let Some(TypeKind::Adt { def, .. }) = types.get(types.peeled(ty)).map(|d| &d.kind) {
                resolved_tys.insert(ty);
                if pw.struct_escapes_to_raw_byte_derefs(*def) {
                    escaped_tys.insert(ty);
                }
            }
        }
    }
    candidates
        .iter()
        .copied()
        .filter(|&(ty, _)| resolved_tys.contains(&ty) && !escaped_tys.contains(&ty))
        .collect()
}

pub fn filter_smi_u32_fields_post_ssa<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    candidates: &BTreeSet<(TypeId, u32)>,
) -> BTreeSet<(TypeId, u32)> {
    if candidates.is_empty() {
        return BTreeSet::new();
    }
    let work: Vec<(&Func, &TypeTable)> = funcs
        .iter()
        .filter_map(|(name, res)| {
            let func = res.as_ref().ok()?.borrow();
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

/// Post-SSA defense-in-depth filter for `split_i64_fields`: removes any `(struct_ty, field)`
/// whose `BorrowView`/`RawView` escapes beyond direct `Deref`/`StoreThrough`/no-op `Drop`, and
/// disqualifies every split field on any struct that participates in a field `RawView` (which
/// could enter `classify_pod_elem_dag`) or a `raw_eq`/`compare_bytes` intrinsic by value.
pub fn filter_split_i64_fields_post_ssa<F: std::borrow::Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    candidates: &BTreeSet<(TypeId, u32)>,
) -> BTreeSet<(TypeId, u32)> {
    if candidates.is_empty() {
        return BTreeSet::new();
    }
    let candidate_structs: BTreeSet<TypeId> = candidates.iter().map(|&(ty, _)| ty).collect();
    let work: Vec<(&Func, &Interns)> = funcs
        .iter()
        .filter_map(|(name, res)| {
            let func = res.as_ref().ok()?.borrow();
            let interns = table.get(name)?.jir.interns()?;
            Some((func, interns))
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
    let disqualified = crate::par::map(&chunks, |range| {
        let mut dropped_fields = Vec::new();
        let mut dropped_structs = Vec::new();
        for &(func, interns) in &work_ref[range.clone()] {
            let types = &interns.types;
            let mut field_views: Vec<Option<(TypeId, u32)>> = Vec::new();
            for block in &func.blocks {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::BorrowView { root, path, .. }
                        | OpKind::RawView { root, path, .. } => {
                            let Some(pair) = view_final_struct_field(func, types, root, path)
                            else {
                                continue;
                            };
                            if matches!(op.kind, OpKind::RawView { .. })
                                && candidate_structs.contains(&pair.0)
                            {
                                dropped_structs.push(pair.0);
                            }
                            if let Some(res_v) = op.result {
                                if candidates.contains(&pair) {
                                    if field_views.is_empty() {
                                        field_views.resize(func.values.len(), None);
                                    }
                                    field_views[res_v.0 as usize] = Some(pair);
                                }
                            }
                        }
                        OpKind::Intrinsic { name, args, .. }
                            if matches!(interns.str(*name), Some("raw_eq" | "compare_bytes")) =>
                        {
                            for &arg in args {
                                if let Some(arg_ty) = func.values.get(arg).map(|v| v.ty) {
                                    if let Some(pt) = value::pointee_of(types, arg_ty) {
                                        types.visit_types(
                                            pt,
                                            mires_object::jir::types::TypeWalk::ByValue,
                                            &mut |cur| {
                                                let p = types.peeled(cur);
                                                if candidate_structs.contains(&p) {
                                                    dropped_structs.push(p);
                                                }
                                            },
                                        );
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            if field_views.is_empty() {
                continue;
            }
            for block in &func.blocks {
                block.term.for_each_use(|u| {
                    if let Some(pair) = field_views[u.0 as usize] {
                        dropped_fields.push(pair);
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
                            dropped_fields.push(pair);
                        }
                    });
                }
            }
        }
        (dropped_fields, dropped_structs)
    });
    let mut surviving = candidates.clone();
    let mut bad_structs = BTreeSet::new();
    for (fields, structs) in disqualified {
        for pair in fields {
            surviving.remove(&pair);
        }
        bad_structs.extend(structs);
    }
    if !bad_structs.is_empty() {
        surviving.retain(|(ty, _)| !bad_structs.contains(ty));
    }
    surviving
}

fn is_string_ty(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(table.peeled(ty))
        .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
}

/// Whether `ty` is *directly* `alloc::string::String` without peeling `#[repr(transparent)]`
/// wrappers (`MaybeUninit<String>`, `ManuallyDrop<String>`, newtype structs). Used when
/// detecting direct `.vec` field access, `String` aggregate construction, or `String` drop glue
/// so wrapper operations (like `MaybeUninit::<String>::write`) do not falsely block native String.
fn is_direct_string_ty(table: &TypeTable, ty: TypeId) -> bool {
    table
        .get(ty)
        .is_some_and(|d| d.candidate() == RepresentationCandidate::String)
}

pub fn is_string_drop_glue(item: Option<&LinkItem>) -> bool {
    let Some(item) = item else {
        return false;
    };
    match item.jir.semantic() {
        Some(BodySemantic::Standard(
            mires_object::jir::semantic::StandardOperation::StringDrop,
        )) => true,
        Some(BodySemantic::DropGlue { ty, .. }) => item
            .jir
            .interns()
            .is_some_and(|interns| is_direct_string_ty(&interns.types, ty)),
        _ => false,
    }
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
        mires_object::jir::types::TypeWalk::ByValue,
        &mut |cur| {
            if !found && pred(table, table.peeled(cur)) {
                found = true;
            }
        },
    );
    found
}

/// Whether `from -> to` is lowered opaquely by `lower/js/unsize.rs::try_transmute` without
/// inspecting or forging any private fields of `String` or `Vec<T, Global>`:
/// - peeled equality (`MaybeUninit<T>` / `ManuallyDrop<T>` / transparent wrappers),
/// - same-length arrays of recursively opaque-transmutable elements (`[MaybeUninit<T>; N] <-> [T; N]`),
/// - 1-element array wrap/unwrap (`T <-> [MaybeUninit<T>; 1]`, e.g. `[x].into_iter()`).
fn transmute_is_container_opaque(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
    depth: usize,
) -> bool {
    if depth >= 16 {
        return false;
    }
    let f = table.peeled(from);
    let t = table.peeled(to);
    if f == t {
        return true;
    }
    let f_kind = table.get(f).map(|d| &d.kind);
    let t_kind = table.get(t).map(|d| &d.kind);
    match (f_kind, t_kind) {
        (
            Some(TypeKind::Array {
                element: fe,
                length: fl,
            }),
            Some(TypeKind::Array {
                element: te,
                length: tl,
            }),
        ) if fl == tl => transmute_is_container_opaque(table, *fe, *te, depth + 1),
        (
            _,
            Some(TypeKind::Array {
                element: te,
                length: 1,
            }),
        ) if !table.is_zst(from) && !table.is_zst(to) && f == table.peeled(*te) => true,
        (
            Some(TypeKind::Array {
                element: fe,
                length: 1,
            }),
            _,
        ) if !table.is_zst(from) && !table.is_zst(to) && table.peeled(*fe) == t => true,
        _ => false,
    }
}

/// Whether transmuting `from -> to` could observe or forge the private layout of a container type
/// matching `pred`.
fn transmute_exposes_layout(
    table: &TypeTable,
    from: TypeId,
    to: TypeId,
    pred: fn(&TypeTable, TypeId) -> bool,
) -> bool {
    if transmute_is_container_opaque(table, from, to, 0) {
        return false;
    }
    let f = table.peeled(from);
    let t = table.peeled(to);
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
        (
            ConstTree::Aggregate(fields),
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields: af, .. } | AdtKind::Union { fields: af, .. },
                ..
            }),
        ) => fields
            .iter()
            .zip(af)
            .any(|(f, fd)| const_has_nonempty_container(table, f, fd.ty, pred)),
        (
            ConstTree::Aggregate(fields),
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }),
        ) => variants.first().is_some_and(|v| {
            fields
                .iter()
                .zip(&v.fields)
                .any(|(f, fd)| const_has_nonempty_container(table, f, fd.ty, pred))
        }),
        (ConstTree::Aggregate(fields), Some(TypeKind::Tuple(elems))) => fields
            .iter()
            .zip(elems)
            .any(|(f, et)| const_has_nonempty_container(table, f, *et, pred)),
        (ConstTree::Aggregate(fields), Some(TypeKind::Array { element, .. })) => fields
            .iter()
            .any(|f| const_has_nonempty_container(table, f, *element, pred)),
        (
            ConstTree::Variant { variant, fields },
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }),
        ) => variants.get(*variant).is_some_and(|v| {
            fields
                .iter()
                .zip(&v.fields)
                .any(|(f, fd)| const_has_nonempty_container(table, f, fd.ty, pred))
        }),
        (
            ConstTree::Reference(inner),
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }),
        ) => const_has_nonempty_container(table, inner, *pointee, pred),
        _ => false,
    }
}

fn find_container_internals_use<'a>(
    func: &'a Func,
    table: &TypeTable,
    interns: &Interns,
    is_direct: fn(&TypeTable, TypeId) -> bool,
    is_peeled: fn(&TypeTable, TypeId) -> bool,
    is_forbidden_field: impl Fn(TypeId, u32) -> bool,
) -> Option<&'a Op> {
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
                        return Some(op);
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
                        return Some(op);
                    }
                }
                OpKind::Aggregate { ty, .. } => {
                    if is_direct(table, *ty) {
                        return Some(op);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    from,
                    to,
                    ..
                } => {
                    if transmute_exposes_layout(table, *from, *to, is_peeled) {
                        return Some(op);
                    }
                }
                OpKind::Intrinsic { name, types, .. } => {
                    if matches!(
                        interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) {
                        if let [from, to] = types.as_slice() {
                            if transmute_exposes_layout(table, *from, *to, is_peeled) {
                                return Some(op);
                            }
                        } else if types
                            .iter()
                            .any(|&t| ty_contains_by_value(table, t, is_peeled))
                        {
                            return Some(op);
                        }
                    }
                }
                OpKind::Const(tree) => {
                    if let Some(ty) = op.result.and_then(|res| func.ty(res)) {
                        if const_has_nonempty_container(table, tree, ty, is_peeled) {
                            return Some(op);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    None
}

fn format_container_internal_op(
    op: &Op,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> String {
    let ty_name = |ty: TypeId| -> String {
        table
            .get(ty)
            .and_then(|d| d.name)
            .and_then(|s| interns.str(s))
            .map_or_else(|| format!("{ty:?}"), ToOwned::to_owned)
    };
    match &op.kind {
        OpKind::Field { base, field, .. } | OpKind::SetField { base, field, .. } => {
            format!(
                "Field/SetField field={field} base_ty={}",
                func.ty(*base).map_or_else(|| "?".to_owned(), ty_name)
            )
        }
        OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
            format!(
                "BorrowView/RawView root={root:?} root_ty={} path={path:?}",
                func.root_ty(*root).map_or_else(|| "?".to_owned(), ty_name)
            )
        }
        OpKind::Aggregate { ty, .. } => format!("Aggregate ty={}", ty_name(*ty)),
        OpKind::Cast { from, to, .. } => {
            format!("Cast::Transmute {} -> {}", ty_name(*from), ty_name(*to))
        }
        OpKind::Intrinsic { types, .. } => {
            if let [from, to] = types.as_slice() {
                format!(
                    "Intrinsic::transmute {} -> {}",
                    ty_name(*from),
                    ty_name(*to)
                )
            } else {
                format!("Intrinsic::transmute types={types:?}")
            }
        }
        OpKind::Const(tree) => format!(
            "Const ty={} tree={tree:?}",
            op.result
                .and_then(|res| func.ty(res))
                .map_or_else(|| "?".to_owned(), ty_name)
        ),
        _ => format!("{:?}", op.kind),
    }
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
pub(super) fn func_uses_string_internals(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> bool {
    find_container_internals_use(
        func,
        table,
        interns,
        is_direct_string_ty,
        is_string_ty,
        |cur, _| is_direct_string_ty(table, cur),
    )
    .is_some()
}

pub(super) fn describe_string_internals_use(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> Option<String> {
    find_container_internals_use(
        func,
        table,
        interns,
        is_direct_string_ty,
        is_string_ty,
        |cur, _| is_direct_string_ty(table, cur),
    )
    .map(|op| format_container_internal_op(op, func, table, interns))
}

pub(super) fn describe_vec_internals_use(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> Option<String> {
    find_container_internals_use(
        func,
        table,
        interns,
        is_direct_global_vec_ty,
        is_global_vec_ty,
        |cur, field| {
            is_direct_global_vec_ty(table, cur) && !is_vec_len_field(table, interns, cur, field)
        },
    )
    .map(|op| format_container_internal_op(op, func, table, interns))
}

/// If `item` is `DropGlue(Vec<T, Global>)` under `heap.is_native_vec_ty(table, ty)`, returns
/// `Some(T)` so callers can follow only `DropGlue(T)` instead of the dead `RawVec::deallocate`
/// fallback body.
pub fn native_vec_drop_glue_elem(heap: &HeapPlan, item: &LinkItem) -> Option<TypeId> {
    if !heap.native_vec_enabled() || !is_global_vec_drop_glue(Some(item)) {
        return None;
    }
    let BodySemantic::DropGlue { ty, .. } = item.jir.semantic()? else {
        return None;
    };
    let table = &item.jir.interns()?.types;
    if !heap.is_native_vec_ty(table, ty) {
        return None;
    }
    let TypeKind::Adt { args, .. } = &table.get(table.peeled(ty))?.kind else {
        return None;
    };
    args.first().copied()
}

/// Extracts the peeled `Vec<T, Global>` `TypeId` targeted by a `Vec` stdlib hook or `DropGlue`
/// item, if any.
pub(crate) fn vec_item_ty(item: Option<&LinkItem>) -> Option<TypeId> {
    let item = item?;
    let table = &item.jir.interns()?.types;
    match item.jir.semantic()? {
        BodySemantic::DropGlue { ty, .. } if is_direct_global_vec_ty(table, ty) => {
            Some(table.peeled(ty))
        }
        BodySemantic::Standard(op) => {
            let sig = item.jir.fn_signature()?;
            match op {
                mires_object::jir::semantic::StandardOperation::VecNew
                | mires_object::jir::semantic::StandardOperation::VecWithCapacity
                | mires_object::jir::semantic::StandardOperation::NativeVecNew
                | mires_object::jir::semantic::StandardOperation::NativeVecWithCapacity
                | mires_object::jir::semantic::StandardOperation::NativeVecFromElemZeroed
                | mires_object::jir::semantic::StandardOperation::NativeVecFromArray
                | mires_object::jir::semantic::StandardOperation::NativeVecFromRawParts => {
                    is_global_vec_ty(table, sig.result).then(|| table.peeled(sig.result))
                }
                _ if super::super::ptr_world::is_vec_op_for_heap(op) => {
                    sig.arguments.first().and_then(|&arg_ty| {
                        let cand = value::pointee_of(table, table.peeled(arg_ty)).unwrap_or(arg_ty);
                        is_global_vec_ty(table, cand).then(|| table.peeled(cand))
                    })
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Extracts the peeled `RcInner<T>` and leaf unsized tail `TypeId`s targeted by an
/// `RcAllocSlice`/`ArcAllocSlice` hook item, if any.
pub(crate) fn rc_alloc_slice_item_tys(item: Option<&LinkItem>) -> Option<(TypeId, Option<TypeId>)> {
    let item = item?;
    let BodySemantic::Standard(
        mires_object::jir::semantic::StandardOperation::RcAllocSlice
        | mires_object::jir::semantic::StandardOperation::ArcAllocSlice,
    ) = item.jir.semantic()?
    else {
        return None;
    };
    let table = &item.jir.interns()?.types;
    let sig = item.jir.fn_signature()?;
    let rc_inner = value::pointee_of(table, sig.result)?;
    let mut cur = rc_inner;
    let mut tail_leaf = None;
    for _ in 0..8 {
        let Some(t) = table.unsized_tail(cur) else {
            break;
        };
        tail_leaf = Some(table.peeled(t.ty));
        cur = t.ty;
    }
    Some((table.peeled(rc_inner), tail_leaf))
}

/// Whether `ty` (after peeling transparent wrappers) is `alloc::vec::Vec<T, Global>`.
pub fn is_global_vec_ty(table: &TypeTable, ty: TypeId) -> bool {
    table.get(table.peeled(ty)).is_some_and(|d| {
        d.candidate() == RepresentationCandidate::Vec && d.allocator() == AllocatorIdentity::Global
    })
}

/// Whether `ty` is *directly* `alloc::vec::Vec<T, Global>` without peeling transparent wrappers.
pub fn is_direct_global_vec_ty(table: &TypeTable, ty: TypeId) -> bool {
    table.get(ty).is_some_and(|d| {
        d.candidate() == RepresentationCandidate::Vec && d.allocator() == AllocatorIdentity::Global
    })
}

/// Extracts the element `TypeId` `T` of a `Vec<T, Global>` (peeling transparent wrappers).
pub fn global_vec_elem_ty(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let desc = table.get(peeled)?;
    if desc.candidate() != RepresentationCandidate::Vec
        || desc.allocator() != AllocatorIdentity::Global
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
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { name, fields, .. },
            ..
        } => {
            if fields.is_empty() && desc.js.transparent.is_some() {
                return true;
            }
            if matches!(interns.str(*name), Some("UnsafeCell" | "SyncUnsafeCell")) {
                return true;
            }
        }
        TypeKind::Adt {
            kind: AdtKind::Opaque,
            ..
        } if desc.js.transparent.is_some() => {
            return true;
        }
        _ => {}
    }
    false
}

/// ES2018 TypedArray kind tag (`0..8`) and element byte size `(kind, bytes)` for an element type
/// `ty` after safely peeling transparent newtypes and `TypeKind::Pattern` wrappers.
///
/// Enforces fail-closed invariants at every peeling step (rejecting host/boundary/candidate types,
/// transparent unions such as `MaybeUninit`, `UnsafeCell`, ZSTs, unsized types, and drop types)
/// and requires `outer.layout.size() == Some(bytes) && outer.layout.align() == Some(bytes)` so linear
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
        if desc.boundary() != PinnedBoundary::None
            || desc.boundary_kind() != BoundaryKind::None
            || desc.candidate().is_special_repr()
            || desc.js.crosses_transparent_union
            || desc.layout.is_zst()
            || !desc.layout.is_sized()
            || desc.layout.needs_drop()
            || desc.layout.has_own_drop()
            || matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. },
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
    let (kind, bytes) = match (&desc.kind, table.enum_repr(desc.id)) {
        (
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            _,
        ) => (0u8, 1u64),
        (
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            },
            _,
        ) => (1u8, 1u64),
        (
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            _,
        ) => (2u8, 2u64),
        (
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W16,
            },
            _,
        ) => (3u8, 2u64),
        (
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            _,
        ) => (4u8, 4u64),
        (
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            _,
        ) => (5u8, 4u64),
        (TypeKind::Float(FloatWidth::F32), _) => (6u8, 4u64),
        (TypeKind::Float(FloatWidth::F64), _) => (7u8, 8u64),
        (TypeKind::Char, _) => (4u8, 4u64),
        (
            TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            },
            Some(EnumRepr::Wire(mires_object::jir::types::WireEnumRepr::Number { width, signed })),
        ) => match (width, signed) {
            (IntWidth::W8, false) => (0u8, 1u64),
            (IntWidth::W8, true) => (1u8, 1u64),
            (IntWidth::W16, false) => (2u8, 2u64),
            (IntWidth::W16, true) => (3u8, 2u64),
            (IntWidth::W32, false) => (4u8, 4u64),
            (IntWidth::W32, true) => (5u8, 4u64),
            _ => return None,
        },
        (
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            },
            Some(EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::IntTag {
                fieldless: true,
            })),
        ) => match desc.layout.size() {
            Some(1) if variants.len() <= u8::MAX as usize + 1 => (0u8, 1u64),
            Some(2) if variants.len() <= u16::MAX as usize + 1 => (2u8, 2u64),
            Some(4) if variants.len() <= u32::MAX as usize => (4u8, 4u64),
            _ => return None,
        },
        _ => return None,
    };
    if outer.layout.size() == Some(bytes) && outer.layout.align() == Some(bytes) {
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
        Some(mires_jsast::jsast::Expr::Num(n)) => n == 0.0 && n.is_sign_positive(),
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
/// Recurses into built-in structural types (`Vec<T, Global>`, `String`, tuples, arrays, slices)
/// and non-`DropKind::Own` structs and enums (checking all fields including ZSTs).
pub fn ty_effectively_needs_drop(
    table: &TypeTable,
    ty: TypeId,
    native_string: bool,
    native_vec_no_raw: bool,
) -> bool {
    ty_effectively_needs_drop_with_rcfree(
        table,
        ty,
        native_string,
        native_vec_no_raw,
        &BTreeSet::new(),
    )
}

/// Like [`ty_effectively_needs_drop`], also treating `Rc<T>`/`Arc<T>` types committed to
/// `rcfree` (`committed_rcfree`) as having zero observable drop effect.
pub fn ty_effectively_needs_drop_with_rcfree(
    table: &TypeTable,
    ty: TypeId,
    native_string: bool,
    native_vec_no_raw: bool,
    committed_rcfree: &BTreeSet<TypeId>,
) -> bool {
    fn go(
        table: &TypeTable,
        ty: TypeId,
        native_string: bool,
        native_vec_no_raw: bool,
        committed_rcfree: &BTreeSet<TypeId>,
        visiting: &mut BTreeSet<TypeId>,
        known_no_drop: &mut BTreeSet<TypeId>,
    ) -> bool {
        // Inspect the unpeeled descriptor first: single-field newtype erasure (e.g. `Box<T>`,
        // `Rc<T>`, `Arc<T>`, or user `#[repr(transparent)]` wrappers with `impl Drop` or ZST
        // drop fields) peels to an inner pointer/scalar with `needs_drop == false`, even though
        // dropping the wrapper itself executes real drop glue.
        let Some(desc) = table.get(ty) else {
            return true;
        };
        if !desc.layout.needs_drop()
            || known_no_drop.contains(&ty)
            || (!committed_rcfree.is_empty()
                && (committed_rcfree.contains(&ty) || committed_rcfree.contains(&table.peeled(ty))))
        {
            return false;
        }
        if !visiting.insert(ty) {
            return true;
        }
        let res = if desc.candidate() == RepresentationCandidate::String {
            !native_string
        } else if desc.candidate() == RepresentationCandidate::Vec {
            if native_vec_no_raw && desc.allocator() == AllocatorIdentity::Global {
                match &desc.kind {
                    TypeKind::Adt { args, .. } => args.first().is_none_or(|&elem| {
                        go(
                            table,
                            elem,
                            native_string,
                            native_vec_no_raw,
                            committed_rcfree,
                            visiting,
                            known_no_drop,
                        )
                    }),
                    _ => true,
                }
            } else {
                true
            }
        } else if desc.layout.has_own_drop() {
            true
        } else {
            match &desc.kind {
                TypeKind::Tuple(elems) => {
                    elems.is_empty()
                        || elems.iter().any(|&e| {
                            go(
                                table,
                                e,
                                native_string,
                                native_vec_no_raw,
                                committed_rcfree,
                                visiting,
                                known_no_drop,
                            )
                        })
                }
                TypeKind::Array { element, .. } | TypeKind::Slice(element) => go(
                    table,
                    *element,
                    native_string,
                    native_vec_no_raw,
                    committed_rcfree,
                    visiting,
                    known_no_drop,
                ),
                // Plain and transparent structs without their own `Drop` impl
                // (`DropKind::Structural`) only run structural drop on their fields (check ALL
                // fields, including ZST fields that may implement `Drop`).
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => {
                    fields.is_empty()
                        || fields.iter().any(|f| {
                            go(
                                table,
                                f.ty,
                                native_string,
                                native_vec_no_raw,
                                committed_rcfree,
                                visiting,
                                known_no_drop,
                            )
                        })
                }
                // Enums without their own `Drop` impl (`DropKind::Structural`) only run
                // structural drop on their variant fields (check ALL fields of ALL variants,
                // including ZST fields).
                TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } => {
                    variants.iter().all(|v| v.fields.is_empty())
                        || variants.iter().any(|v| {
                            v.fields.iter().any(|f| {
                                go(
                                    table,
                                    f.ty,
                                    native_string,
                                    native_vec_no_raw,
                                    committed_rcfree,
                                    visiting,
                                    known_no_drop,
                                )
                            })
                        })
                }
                TypeKind::Closure { upvars, .. } => {
                    upvars.is_empty()
                        || upvars.iter().any(|&u| {
                            go(
                                table,
                                u,
                                native_string,
                                native_vec_no_raw,
                                committed_rcfree,
                                visiting,
                                known_no_drop,
                            )
                        })
                }
                _ => true,
            }
        };
        visiting.remove(&ty);
        if !res {
            known_no_drop.insert(ty);
        }
        res
    }
    let mut visiting = BTreeSet::new();
    let mut known_no_drop = BTreeSet::new();
    go(
        table,
        ty,
        native_string,
        native_vec_no_raw,
        committed_rcfree,
        &mut visiting,
        &mut known_no_drop,
    )
}

/// Like [`ty_effectively_needs_drop_with_rcfree`], consulting per-`TypeId`
/// [`super::HeapPlan::is_native_vec_ty`] on every `Vec<T, Global>` so disqualified `Vec`s always
/// retain their drop glue while qualified `Vec`s recurse into their element type.
pub fn ty_effectively_needs_drop_for_heap(
    table: &TypeTable,
    ty: TypeId,
    heap: &super::HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
) -> bool {
    fn go(
        table: &TypeTable,
        ty: TypeId,
        heap: &super::HeapPlan,
        committed_rcfree: &BTreeSet<TypeId>,
        visiting: &mut BTreeSet<TypeId>,
        known_no_drop: &mut BTreeSet<TypeId>,
    ) -> bool {
        let Some(desc) = table.get(ty) else {
            return true;
        };
        if !desc.layout.needs_drop()
            || known_no_drop.contains(&ty)
            || (!committed_rcfree.is_empty()
                && (committed_rcfree.contains(&ty) || committed_rcfree.contains(&table.peeled(ty))))
        {
            return false;
        }
        if !visiting.insert(ty) {
            return true;
        }
        let res = if desc.candidate() == RepresentationCandidate::String {
            !heap.native_string_enabled()
        } else if desc.candidate() == RepresentationCandidate::Vec {
            if desc.allocator() == AllocatorIdentity::Global && heap.is_native_vec_ty(table, ty) {
                match &desc.kind {
                    TypeKind::Adt { args, .. } => args.first().is_none_or(|&elem| {
                        go(table, elem, heap, committed_rcfree, visiting, known_no_drop)
                    }),
                    _ => true,
                }
            } else {
                true
            }
        } else if desc.layout.has_own_drop() {
            true
        } else {
            match &desc.kind {
                TypeKind::Tuple(elems) => {
                    elems.is_empty()
                        || elems
                            .iter()
                            .any(|&e| go(table, e, heap, committed_rcfree, visiting, known_no_drop))
                }
                TypeKind::Array { element, .. } | TypeKind::Slice(element) => go(
                    table,
                    *element,
                    heap,
                    committed_rcfree,
                    visiting,
                    known_no_drop,
                ),
                TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } => {
                    fields.is_empty()
                        || fields.iter().any(|f| {
                            go(table, f.ty, heap, committed_rcfree, visiting, known_no_drop)
                        })
                }
                TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                } => {
                    variants.iter().all(|v| v.fields.is_empty())
                        || variants.iter().any(|v| {
                            v.fields.iter().any(|f| {
                                go(table, f.ty, heap, committed_rcfree, visiting, known_no_drop)
                            })
                        })
                }
                TypeKind::Closure { upvars, .. } => {
                    upvars.is_empty()
                        || upvars
                            .iter()
                            .any(|&u| go(table, u, heap, committed_rcfree, visiting, known_no_drop))
                }
                _ => true,
            }
        };
        visiting.remove(&ty);
        if !res {
            known_no_drop.insert(ty);
        }
        res
    }
    let mut visiting = BTreeSet::new();
    let mut known_no_drop = BTreeSet::new();
    go(
        table,
        ty,
        heap,
        committed_rcfree,
        &mut visiting,
        &mut known_no_drop,
    )
}

pub fn is_global_vec_drop_glue(item: Option<&LinkItem>) -> bool {
    let Some(item) = item else {
        return false;
    };
    match item.jir.semantic() {
        Some(BodySemantic::DropGlue { ty, .. }) => item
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
    is_noop_global_vec_drop_glue_with_rcfree(
        item,
        native_string,
        native_vec_no_raw,
        &BTreeSet::new(),
    )
}

pub fn is_noop_global_vec_drop_glue_with_rcfree(
    item: Option<&LinkItem>,
    native_string: bool,
    native_vec_no_raw: bool,
    committed_rcfree: &BTreeSet<TypeId>,
) -> bool {
    let Some(item) = item else {
        return false;
    };
    match item.jir.semantic() {
        Some(BodySemantic::DropGlue { ty, .. }) => item.jir.interns().is_some_and(|interns| {
            is_direct_global_vec_ty(&interns.types, ty)
                && !ty_effectively_needs_drop_with_rcfree(
                    &interns.types,
                    ty,
                    native_string,
                    native_vec_no_raw,
                    committed_rcfree,
                )
        }),
        _ => false,
    }
}

pub(crate) fn is_raw_vec_drop_glue(item: Option<&LinkItem>) -> bool {
    let Some(item) = item else {
        return false;
    };
    if !matches!(item.jir.semantic(), Some(BodySemantic::DropGlue { .. })) {
        return false;
    }
    item.debug_path.contains("raw_vec::RawVec") || item.name.as_str().contains("raw_vec$RawVec")
}

pub fn is_vec_len_field(table: &TypeTable, interns: &Interns, ty: TypeId, field: u32) -> bool {
    table
        .field(ty, None, mires_object::jir::types::FieldIdx(field))
        .is_some_and(|f| matches!(f.key, FieldKey::Name(id) if interns.str(id) == Some("len")))
}

/// Native-container drop-elision policy for [`drop_targets_noop_native_vec_with_rcfree`].
#[derive(Clone, Copy)]
pub struct NoopVecDropPolicy<'a> {
    pub native_string: bool,
    pub native_vec_no_raw: bool,
    pub committed_rcfree: &'a BTreeSet<TypeId>,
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
    let empty_rcfree = BTreeSet::new();
    drop_targets_noop_native_vec_with_rcfree(
        func,
        Types { table, interns },
        root,
        path,
        NoopVecDropPolicy {
            native_string,
            native_vec_no_raw,
            committed_rcfree: &empty_rcfree,
        },
    )
}

pub fn drop_targets_noop_native_vec_with_rcfree(
    func: &Func,
    types: Types<'_>,
    root: &Root,
    path: &[Proj],
    policy: NoopVecDropPolicy<'_>,
) -> bool {
    let Types { table, interns } = types;
    let NoopVecDropPolicy {
        native_string,
        native_vec_no_raw,
        committed_rcfree,
    } = policy;
    let (ty, crosses_vec_buf) =
        place_ty_and_forbidden_field_proj(func, table, root, path, |cur, field| {
            is_direct_global_vec_ty(table, cur) && !is_vec_len_field(table, interns, cur, field)
        });
    if crosses_vec_buf {
        return true;
    }
    ty.is_some_and(|t| {
        is_direct_global_vec_ty(table, t)
            && !ty_effectively_needs_drop_with_rcfree(
                table,
                t,
                native_string,
                native_vec_no_raw,
                committed_rcfree,
            )
    })
}

/// Per-`TypeId` variant of [`drop_targets_noop_native_vec`] that consults
/// [`super::HeapPlan::is_native_vec_ty`] so disqualified `Vec<B, Global>` drops are never elided.
pub fn drop_targets_noop_native_vec_for_heap(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    root: &Root,
    path: &[Proj],
    heap: &super::HeapPlan,
) -> bool {
    if !heap.native_vec_enabled() || heap.non_rc_raw_alloc_reachable() {
        return false;
    }
    let (ty, crosses_vec_buf) =
        place_ty_and_forbidden_field_proj(func, table, root, path, |cur, field| {
            is_direct_global_vec_ty(table, cur)
                && heap.is_native_vec_ty(table, cur)
                && !is_vec_len_field(table, interns, cur, field)
        });
    if crosses_vec_buf {
        return true;
    }
    let Some(t) = ty else {
        return false;
    };
    is_direct_global_vec_ty(table, t)
        && heap.is_native_vec_ty(table, t)
        && !ty_effectively_needs_drop_for_heap(table, t, heap, &BTreeSet::new())
}

pub(super) fn collect_vec_internals_uses(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    out: &mut TrackedSet<TypeId>,
) {
    let collect_by_val = |ty: TypeId, out: &mut TrackedSet<TypeId>| -> bool {
        let mut found = false;
        table.visit_types(
            ty,
            mires_object::jir::types::TypeWalk::ByValue,
            &mut |cur| {
                let p = table.peeled(cur);
                if is_global_vec_ty(table, p) {
                    found = true;
                    out.insert(p);
                }
            },
        );
        found
    };
    for b_id in reachable_blocks(func, table) {
        if out.is_all() {
            return;
        }
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            if out.is_all() {
                return;
            }
            match &op.kind {
                OpKind::Field { base, field, .. } | OpKind::SetField { base, field, .. } => {
                    if let Some(ty) = func.ty(*base) {
                        if is_direct_global_vec_ty(table, ty)
                            && !is_vec_len_field(table, interns, ty, *field)
                        {
                            out.insert(table.peeled(ty));
                        }
                    }
                }
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                    let mut cur_ty = match func.root_ty(*root) {
                        Some(t) => t,
                        None => continue,
                    };
                    for proj in path {
                        match proj {
                            Proj::Deref => {
                                let Some(pt) = value::pointee_of(table, cur_ty) else {
                                    break;
                                };
                                cur_ty = pt;
                            }
                            Proj::Field { field, ty } => {
                                if is_direct_global_vec_ty(table, cur_ty)
                                    && !is_vec_len_field(table, interns, cur_ty, *field)
                                {
                                    out.insert(table.peeled(cur_ty));
                                }
                                cur_ty = *ty;
                            }
                            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                                cur_ty = match value::kind(table, cur_ty) {
                                    Some(
                                        TypeKind::Array { element, .. } | TypeKind::Slice(element),
                                    ) => *element,
                                    _ => break,
                                };
                            }
                            Proj::Subslice { .. } | Proj::Downcast { .. } => {}
                        }
                    }
                }
                OpKind::Aggregate { ty, .. } => {
                    if is_direct_global_vec_ty(table, *ty) {
                        out.insert(table.peeled(*ty));
                    }
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    from,
                    to,
                    ..
                } => {
                    if transmute_exposes_layout(table, *from, *to, is_global_vec_ty) {
                        let found_from = collect_by_val(*from, out);
                        let found_to = collect_by_val(*to, out);
                        if !found_from && !found_to {
                            out.mark_all();
                        }
                    }
                }
                OpKind::Intrinsic { name, types, .. } => {
                    if matches!(
                        interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) {
                        if let [from, to] = types.as_slice() {
                            if transmute_exposes_layout(table, *from, *to, is_global_vec_ty) {
                                let found_from = collect_by_val(*from, out);
                                let found_to = collect_by_val(*to, out);
                                if !found_from && !found_to {
                                    out.mark_all();
                                }
                            }
                        } else if types
                            .iter()
                            .any(|&t| ty_contains_by_value(table, t, is_global_vec_ty))
                        {
                            let mut found_any = false;
                            for &t in types {
                                found_any |= collect_by_val(t, out);
                            }
                            if !found_any {
                                out.mark_all();
                            }
                        }
                    }
                }
                OpKind::Const(tree) => {
                    if let Some(ty) = op.result.and_then(|res| func.ty(res)) {
                        if const_has_nonempty_container(table, tree, ty, is_global_vec_ty) {
                            let _ = collect_by_val(ty, out);
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// Collects peeled `Vec<T, Global>` types that cross unowned global `heap.native_vec_enabled`
/// boundaries (`OpKind::Const`, `OpKind::Host`, `OpKind::NativeMap`, `#[js_export]` signatures,
/// or `NativeVecAsMutSlice`/`NativeVecAsMutPtr` on TypedArray elements) so that disqualifying any
/// such `Vec<B>` fails closed on the global `native_vec_enabled` flag rather than silently
/// mismatching an unowned lowerer.
pub(super) fn collect_unowned_vec_consumers(
    item: &LinkItem,
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    out_types: &mut BTreeSet<TypeId>,
) {
    let record_vecs = |ty: TypeId, out: &mut BTreeSet<TypeId>| {
        table.visit_types(
            ty,
            mires_object::jir::types::TypeWalk::ByValue,
            &mut |cur| {
                let p = table.peeled(cur);
                if is_global_vec_ty(table, p) {
                    out.insert(p);
                }
            },
        );
    };
    if matches!(
        item.jir.semantic(),
        Some(
            BodySemantic::JsExport
                | BodySemantic::JsExportUnchecked
                | BodySemantic::JsExportOut
                | BodySemantic::JsMarshalToJs
                | BodySemantic::JsMarshalFromJs
                | BodySemantic::JsCodecToJs
        )
    ) {
        for &arg in &func.sig.arguments {
            record_vecs(arg, out_types);
        }
        record_vecs(func.sig.result, out_types);
    }
    for b_id in reachable_blocks(func, table) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(_) => {
                    if let Some(ty) = op.result.and_then(|r| func.ty(r)) {
                        record_vecs(ty, out_types);
                    }
                }
                OpKind::Host { args, .. }
                | OpKind::Call {
                    semantic: CallSemantic::Host(_),
                    args,
                    ..
                } => {
                    for &a in args {
                        if let Some(ty) = func.ty(a) {
                            record_vecs(ty, out_types);
                        }
                    }
                    if let Some(ty) = op.result.and_then(|r| func.ty(r)) {
                        record_vecs(ty, out_types);
                    }
                }
                OpKind::NativeMap(_) => {
                    if let Some(ty) = op.result.and_then(|r| func.ty(r)) {
                        record_vecs(ty, out_types);
                    }
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            mires_object::jir::semantic::StandardOperation::NativeVecAsMutSlice
                            | mires_object::jir::semantic::StandardOperation::NativeVecAsMutPtr,
                        ),
                    args,
                    ..
                } => {
                    if let Some(&a0) = args.first() {
                        if let Some(ty) = func.ty(a0) {
                            let cand = value::pointee_of(table, table.peeled(ty)).unwrap_or(ty);
                            if let Some(elem) = global_vec_elem_ty(table, cand) {
                                if native_vec_ta_kind(table, interns, elem).is_some() {
                                    out_types.insert(table.peeled(cand));
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

pub(super) fn arr_global_vec_ty(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let elem = global_vec_elem_ty(table, peeled)?;
    let elem_desc = table.get(elem)?;
    if elem_desc.layout.is_zst() || native_vec_ta_kind(table, interns, elem).is_some() {
        return None;
    }
    Some(peeled)
}

fn peel_simple_wrapper_to_leaf(table: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..8 {
        let desc = table.get(ty)?;
        match &desc.kind {
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => return None,
            TypeKind::Tuple(elems) if elems.is_empty() => return None,
            TypeKind::Tuple(elems) if elems.len() == 1 => ty = elems[0],
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element)
            | TypeKind::Reference {
                pointee: element, ..
            }
            | TypeKind::RawPointer {
                pointee: element, ..
            } => ty = *element,
            _ => return Some(ty),
        }
    }
    Some(ty)
}

/// Memoizes [`collect_embedded_arr_vecs`] per `(TypeTableKey<'a>, TypeId)` across functions in a
/// single immutable scan.
#[derive(Default)]
pub(super) struct EmbeddedArrVecCache<'a> {
    entries: HashMap<(TypeTableKey<'a>, TypeId), Vec<TypeId>>,
}

pub(super) fn collect_embedded_arr_vecs(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    out: &mut BTreeSet<TypeId>,
) {
    let Some(root) = peel_simple_wrapper_to_leaf(table, ty) else {
        return;
    };
    table.visit_types(
        root,
        mires_object::jir::types::TypeWalk::ThroughPointers,
        &mut |cur| {
            if let Some(vec_ty) = arr_global_vec_ty(table, interns, cur) {
                out.insert(vec_ty);
            }
        },
    );
}

pub(super) fn collect_embedded_arr_vecs_cached<'a>(
    table: &'a TypeTable,
    interns: &Interns,
    ty: TypeId,
    cache: &mut EmbeddedArrVecCache<'a>,
    out: &mut BTreeSet<TypeId>,
) {
    let Some(root) = peel_simple_wrapper_to_leaf(table, ty) else {
        return;
    };
    let key = (TypeTableKey::of(table), root);
    let found = cache.entries.entry(key).or_insert_with(|| {
        let mut local = BTreeSet::new();
        table.visit_types(
            root,
            mires_object::jir::types::TypeWalk::ThroughPointers,
            &mut |cur| {
                if let Some(vec_ty) = arr_global_vec_ty(table, interns, cur) {
                    local.insert(vec_ty);
                }
            },
        );
        local.into_iter().collect()
    });
    out.extend(found.iter().copied());
}

fn native_vec_call_vec_ty(
    func: &Func,
    table: &TypeTable,
    op_result: Option<ValueId>,
    std_op: mires_object::jir::semantic::StandardOperation,
    args: &[ValueId],
) -> Option<TypeId> {
    use mires_object::jir::semantic::StandardOperation as SO;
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

/// Walks the actual `ConstTree` value of an `OpKind::Const` to disqualify only `Vec<T, Global>`
/// types that could actually be materialized inside that constant (failing closed to
/// [`collect_embedded_arr_vecs_cached`] on opaque/global/static/mismatched nodes).
///
/// Avoiding a blanket `TypeWalk::ThroughPointers` on `ConstTree::Variant { fields: [] }` (e.g.
/// `Option::None` or fieldless enum variants) and empty `&[]` slices prevents recursive AST enums
/// from transitively disqualifying every `Vec` in the program from dense `PACKED_ELEMENTS` storage.
fn collect_const_arr_vecs<'a>(
    table: &'a TypeTable,
    interns: &Interns,
    tree: &ConstTree,
    ty: TypeId,
    cache: &mut EmbeddedArrVecCache<'a>,
    out: &mut BTreeSet<TypeId>,
    depth: usize,
) {
    if depth >= 32 {
        collect_embedded_arr_vecs_cached(table, interns, ty, cache, out);
        return;
    }
    if let Some(vec_ty) = arr_global_vec_ty(table, interns, ty) {
        out.insert(vec_ty);
        return;
    }
    let peeled = table.peeled(ty);
    match tree {
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => {}
        ConstTree::Aggregate(fields) => match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields: af, .. },
                ..
            }) if fields.len() == af.len() => {
                for (f, fd) in fields.iter().zip(af) {
                    collect_const_arr_vecs(table, interns, f, fd.ty, cache, out, depth + 1);
                }
            }
            Some(TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            }) if variants
                .first()
                .is_some_and(|v| v.fields.len() == fields.len()) =>
            {
                for (f, fd) in fields
                    .iter()
                    .zip(&variants[mires_object::jir::types::VariantIdx(0)].fields)
                {
                    collect_const_arr_vecs(table, interns, f, fd.ty, cache, out, depth + 1);
                }
            }
            Some(TypeKind::Tuple(elems)) if fields.len() == elems.len() => {
                for (f, &et) in fields.iter().zip(elems) {
                    collect_const_arr_vecs(table, interns, f, et, cache, out, depth + 1);
                }
            }
            Some(TypeKind::Array { element, .. }) => {
                for f in fields {
                    collect_const_arr_vecs(table, interns, f, *element, cache, out, depth + 1);
                }
            }
            _ => collect_embedded_arr_vecs_cached(table, interns, ty, cache, out),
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
                    collect_const_arr_vecs(table, interns, f, fd.ty, cache, out, depth + 1);
                }
            }
            _ => collect_embedded_arr_vecs_cached(table, interns, ty, cache, out),
        },
        ConstTree::Reference(inner) => match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                collect_const_arr_vecs(table, interns, inner, *pointee, cache, out, depth + 1);
            }
            _ => collect_embedded_arr_vecs_cached(table, interns, ty, cache, out),
        },
        ConstTree::Slice(elems) => {
            if elems.is_empty() {
                return;
            }
            let elem_ty = match table.get(peeled).map(|d| &d.kind) {
                Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) => match table.get(table.peeled(*pointee)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) => Some(*el),
                    _ => None,
                },
                _ => None,
            };
            if let Some(el) = elem_ty {
                for f in elems {
                    collect_const_arr_vecs(table, interns, f, el, cache, out, depth + 1);
                }
            } else {
                collect_embedded_arr_vecs_cached(table, interns, ty, cache, out);
            }
        }
        ConstTree::ConstSlot { elements, .. } => {
            if elements.is_empty() {
                return;
            }
            match table.get(peeled).map(|d| &d.kind) {
                Some(
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                ) => {
                    for f in elements {
                        collect_const_arr_vecs(table, interns, f, *pointee, cache, out, depth + 1);
                    }
                }
                _ => collect_embedded_arr_vecs_cached(table, interns, ty, cache, out),
            }
        }
        ConstTree::Dyn { concrete, .. } => {
            collect_embedded_arr_vecs_cached(table, interns, *concrete, cache, out);
        }
        ConstTree::Global { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. } => {
            collect_embedded_arr_vecs_cached(table, interns, ty, cache, out);
        }
    }
}

pub(super) fn scan_func_for_packed_arr_vecs_cached<'a>(
    func: &Func,
    table: &'a TypeTable,
    interns: &Interns,
    candidates: &mut BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
    cache: &mut EmbeddedArrVecCache<'a>,
) {
    use mires_object::jir::semantic::StandardOperation as SO;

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
                        RCallee::Foreign { .. } | RCallee::Runtime { sysroot: false, .. }
                    ) {
                        for &arg in args {
                            if let Some(ty) = func.ty(arg) {
                                collect_embedded_arr_vecs_cached(
                                    table,
                                    interns,
                                    ty,
                                    cache,
                                    disqualified,
                                );
                            }
                        }
                        if let Some(res) = op.result {
                            if let Some(ty) = func.ty(res) {
                                collect_embedded_arr_vecs_cached(
                                    table,
                                    interns,
                                    ty,
                                    cache,
                                    disqualified,
                                );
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
                OpKind::Const(tree) => {
                    if let Some(res) = op.result {
                        if let Some(ty) = func.ty(res) {
                            collect_const_arr_vecs(
                                table,
                                interns,
                                tree,
                                ty,
                                cache,
                                disqualified,
                                0,
                            );
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

pub(super) fn vec_resize_is_ta(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    args: &[ValueId],
) -> bool {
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
    table.get(elem_ty).is_some_and(|d| !d.layout.is_zst())
        && native_vec_ta_kind(table, interns, elem_ty).is_some()
}
