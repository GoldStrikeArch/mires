//! `String` and `Vec<T, Global>` internal-access auditing, drop-glue classification,
//! TypedArray element planning, `packed_arr_vec_types` planning, and post-SSA Smi `u32` field
//! filtering.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::ControlFlow;

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp};
use mires_marker_abi::host::{HostIntrinsic, MapIntrinsic};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, HostPayload,
    VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, BoundaryKind, EnumRepr, FieldKey, FloatWidth, IntWidth,
    PinnedBoundary, PointerForm, RepresentationCandidate, SpecializedEnumRepr, TypeDescriptor,
    TypeId, TypeKind, TypeTable, TypeofTag, VariantIdx, WireEnumRepr,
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
                | mires_object::jir::semantic::StandardOperation::NativeVecFromRawParts
                | mires_object::jir::semantic::StandardOperation::SliceToVec => {
                    is_global_vec_ty(table, sig.result).then(|| table.peeled(sig.result))
                }
                mires_object::jir::semantic::StandardOperation::VecClear
                | mires_object::jir::semantic::StandardOperation::VecTruncate
                | mires_object::jir::semantic::StandardOperation::VecRemove
                | mires_object::jir::semantic::StandardOperation::VecSwapRemove
                | mires_object::jir::semantic::StandardOperation::VecInsert
                | mires_object::jir::semantic::StandardOperation::VecSplitOff
                | mires_object::jir::semantic::StandardOperation::VecExtendFromSlice
                | mires_object::jir::semantic::StandardOperation::VecClone
                | mires_object::jir::semantic::StandardOperation::VecResize => {
                    sig.arguments.first().and_then(|&arg_ty| {
                        let cand = value::pointee_of(table, table.peeled(arg_ty)).unwrap_or(arg_ty);
                        is_global_vec_ty(table, cand).then(|| table.peeled(cand))
                    })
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
        let is_zero_niche_u32 = matches!(
            table.enum_repr(desc.id),
            Some(EnumRepr::Specialized(
                SpecializedEnumRepr::ZeroNicheU32 { .. }
            ))
        );
        if desc.boundary() != PinnedBoundary::None
            || (desc.boundary_kind() != BoundaryKind::None
                && !(is_zero_niche_u32 && desc.boundary_kind() == BoundaryKind::Option))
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
        )
        | (
            TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            },
            Some(EnumRepr::Specialized(SpecializedEnumRepr::ZeroNicheU32 { .. })),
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

/// Peels transparent single-field wrappers from `ty` while verifying that no wrapper along the
/// chain defines its own `impl Drop` (`has_own_drop`). Returns `None` if a wrapper has its own
/// drop, a cycle occurs, or a type descriptor is missing.
fn peel_transparent_without_own_drop(table: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..16 {
        let desc = table.get(ty)?;
        // `TypeKind::Dynamic` itself carries `DropKind::Own`; return it intact so callers can
        // consult closed-world CHA while transparent ADT wrappers with `impl Drop` still fail closed.
        if matches!(desc.kind, TypeKind::Dynamic { .. }) {
            return Some(ty);
        }
        if desc.layout.has_own_drop() {
            return None;
        }
        if let Some(inner) = desc.js.transparent {
            if inner.ty != ty {
                ty = inner.ty;
                continue;
            }
        }
        return Some(ty);
    }
    None
}

/// Like [`ty_effectively_needs_drop_with_rcfree`], consulting per-`TypeId`
/// [`super::HeapPlan::is_native_vec_ty`] on every `Vec<T, Global>`,
/// [`super::HeapPlan::native_rc_is_count_observed`] on every `NativeRc<T>`,
/// [`super::HeapPlan::typed_heap_enabled`] on every `Box<T, Global>`, and closed-world CHA
/// [`super::HeapPlan::is_noop_drop_dyn_principal`] on every `dyn Trait` payload.
///
/// Uses an iterative coinductive worklist so recursive structs/enums/boxes/vecs/rcs terminate
/// cleanly without stack overflow while failing closed on any custom `impl Drop`, non-native
/// container, count-observed `Rc`/`Arc`, or unverified/droppable `dyn Trait`.
pub fn ty_effectively_needs_drop_for_heap(
    table: &TypeTable,
    ty: TypeId,
    heap: &super::HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
) -> bool {
    ty_effectively_needs_drop_for_heap_with_rc_plan(
        table,
        ty,
        heap,
        committed_rcfree,
        heap.native_rc_plan(),
    )
}

pub(super) fn ty_effectively_needs_drop_for_heap_with_rc_plan(
    table: &TypeTable,
    ty: TypeId,
    heap: &super::HeapPlan,
    committed_rcfree: &BTreeSet<TypeId>,
    rc_plan: Option<&super::native_rc::NativeRcPlan>,
) -> bool {
    fn push_pointee(
        table: &TypeTable,
        heap: &super::HeapPlan,
        pointee: TypeId,
        work: &mut Vec<TypeId>,
    ) -> bool {
        let Some(desc) = table.get(pointee) else {
            return false;
        };
        if desc.layout.is_sized() {
            work.push(pointee);
            return true;
        }
        let Some(inner) = peel_transparent_without_own_drop(table, pointee) else {
            return false;
        };
        match table.get(inner).map(|d| &d.kind) {
            Some(TypeKind::Str) => true,
            Some(TypeKind::Slice(elem)) => {
                work.push(*elem);
                true
            }
            Some(TypeKind::Dynamic {
                principal: Some(_), ..
            }) => heap.is_noop_drop_dyn_ty(table, inner),
            // Auto-trait-only `dyn` (`principal: None`), custom DSTs, and opaque/foreign types
            // must fail closed.
            _ => false,
        }
    }

    let mut visited = BTreeSet::new();
    let mut work = vec![ty];
    while let Some(cur) = work.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let Some(desc) = table.get(cur) else {
            return true;
        };
        if !desc.layout.needs_drop()
            || (!committed_rcfree.is_empty()
                && (committed_rcfree.contains(&cur)
                    || committed_rcfree.contains(&table.peeled(cur))))
        {
            continue;
        }
        if desc.candidate() == RepresentationCandidate::String {
            if !heap.native_string_enabled() {
                return true;
            }
            continue;
        }
        if desc.candidate() == RepresentationCandidate::Vec {
            if desc.allocator() == AllocatorIdentity::Global && heap.is_native_vec_ty(table, cur) {
                match &desc.kind {
                    TypeKind::Adt { args, .. } => {
                        let Some(&elem) = args.first() else {
                            return true;
                        };
                        work.push(elem);
                        continue;
                    }
                    _ => return true,
                }
            }
            return true;
        }
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        ) {
            if heap.is_native_rc_ty(table, cur)
                && rc_plan.is_some_and(|plan| !plan.is_count_observed(cur))
            {
                match &desc.kind {
                    TypeKind::Adt { args, .. } => {
                        let Some(&pointee) = args.first() else {
                            return true;
                        };
                        if !push_pointee(table, heap, pointee, &mut work) {
                            return true;
                        }
                        continue;
                    }
                    _ => return true,
                }
            }
            return true;
        }
        if desc.candidate() == RepresentationCandidate::Box {
            if desc.allocator() == AllocatorIdentity::Global
                && heap.typed_heap_enabled()
                && !heap.non_rc_raw_alloc_reachable()
            {
                match &desc.kind {
                    TypeKind::Adt { args, .. } => {
                        let Some(&pointee) = args.first() else {
                            return true;
                        };
                        if !push_pointee(table, heap, pointee, &mut work) {
                            return true;
                        }
                        continue;
                    }
                    _ => return true,
                }
            }
            return true;
        }
        // JS-backed `HostHashMap`/`HostHashSet` and default-allocator `StdHashMap`/`StdHashSet`
        // under unregistered typed heap only need dropping when their keys/values/hasher do.
        if let TypeKind::Adt { args, .. } = &desc.kind {
            match desc.boundary_kind() {
                BoundaryKind::HostHashMap if args.len() == 2 => {
                    work.push(args[0]);
                    work.push(args[1]);
                    continue;
                }
                BoundaryKind::HostHashSet if args.len() == 1 => {
                    work.push(args[0]);
                    continue;
                }
                BoundaryKind::StdHashMap
                    if args.len() == 3
                        && desc.allocator() != AllocatorIdentity::Custom
                        && heap.typed_heap_enabled()
                        && !heap.non_rc_raw_alloc_reachable() =>
                {
                    work.push(args[0]);
                    work.push(args[1]);
                    work.push(args[2]);
                    continue;
                }
                BoundaryKind::StdHashSet
                    if args.len() == 2
                        && desc.allocator() != AllocatorIdentity::Custom
                        && heap.typed_heap_enabled()
                        && !heap.non_rc_raw_alloc_reachable() =>
                {
                    work.push(args[0]);
                    work.push(args[1]);
                    continue;
                }
                _ => {}
            }
        }
        // Check `TypeKind::Dynamic` before `has_own_drop()` because trait objects may carry
        // `DropKind::Own`; closed-world CHA proves every concrete vtable's drop is a no-op.
        if let TypeKind::Dynamic {
            principal: Some(_), ..
        } = &desc.kind
        {
            if !heap.is_noop_drop_dyn_ty(table, cur) {
                return true;
            }
            continue;
        }
        if desc.layout.has_own_drop() {
            return true;
        }
        match &desc.kind {
            TypeKind::Tuple(elems) => {
                if elems.is_empty() {
                    return true;
                }
                work.extend(elems.iter().copied());
            }
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                work.push(*element);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if fields.is_empty() {
                    return true;
                }
                work.extend(fields.iter().map(|f| f.ty));
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if variants.iter().all(|v| v.fields.is_empty()) {
                    return true;
                }
                for v in variants {
                    work.extend(v.fields.iter().map(|f| f.ty));
                }
            }
            TypeKind::Closure { upvars, .. } => {
                if upvars.is_empty() {
                    return true;
                }
                work.extend(upvars.iter().copied());
            }
            TypeKind::Str => {}
            _ => return true,
        }
    }
    false
}

// -------------------------------------------------------------------------------------------
// Closed-world CHA `dyn Trait` drop-freeness analysis (Monolithic + ThinLTO shared core)
// -------------------------------------------------------------------------------------------

/// Static drop-effect dependencies of one reachable vtable's `drop_in_place` glue, extracted
/// from its `TypeTable` so Monolithic and ThinLTO run the exact same fixpoint solver.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "four orthogonal static container-mode requirements for vtable drop-freeness"
)]
pub(super) struct VtableDropDeps {
    pub(super) always_needs_drop: bool,
    pub(super) needs_native_string: bool,
    pub(super) needs_unregistered_box: bool,
    pub(super) needs_non_fat_rc: bool,
    pub(super) req_native_vecs: Vec<TypeId>,
    pub(super) req_unobserved_native_rcs: Vec<TypeId>,
    pub(super) req_noop_dyn_principals: Vec<DefinitionId>,
    /// Monomorphized `(dyn_ty, principal_def)` dependencies for per-signature CHA solving.
    pub(super) req_noop_dyn_tys: Vec<(TypeId, DefinitionId)>,
}

/// Per-item `dyn Trait` drop-freeness hazard facts scanned from one reachable function or static.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct DynDropFuncFacts {
    pub(super) fail_closed_all: bool,
    pub(super) disqualified: Vec<DefinitionId>,
    pub(super) upcast_edges: Vec<(DefinitionId, DefinitionId)>,
    /// Specific monomorphized `dyn Trait<Args>` `TypeId`s disqualified by boundary/forging hazards.
    pub(super) disqualified_dyn_tys: Vec<TypeId>,
    /// Observed concrete-to-`dyn` unsize edges `(dyn_ty, principal_def, concrete_ty)` from
    /// `CastKind::PointerCoercion` and `ConstTree::Dyn`.
    pub(super) unsize_edges: Vec<(TypeId, DefinitionId, TypeId)>,
    /// Monomorphized `DynUpcast` edges `((from_dyn_ty, from_def), (to_dyn_ty, to_def))`.
    pub(super) dyn_ty_upcast_edges: Vec<((TypeId, DefinitionId), (TypeId, DefinitionId))>,
    /// Principals whose `dyn` coercions had an unresolvable target shape (fail closed for all
    /// monomorphizations of that principal).
    pub(super) opaque_unsize_principals: Vec<DefinitionId>,
}

impl DynDropFuncFacts {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        !self.fail_closed_all
            && self.disqualified.is_empty()
            && self.upcast_edges.is_empty()
            && self.disqualified_dyn_tys.is_empty()
            && self.unsize_edges.is_empty()
            && self.dyn_ty_upcast_edges.is_empty()
            && self.opaque_unsize_principals.is_empty()
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.fail_closed_all |= other.fail_closed_all;
        self.disqualified.extend(other.disqualified);
        self.upcast_edges.extend(other.upcast_edges);
        self.disqualified_dyn_tys.extend(other.disqualified_dyn_tys);
        self.unsize_edges.extend(other.unsize_edges);
        self.dyn_ty_upcast_edges.extend(other.dyn_ty_upcast_edges);
        self.opaque_unsize_principals
            .extend(other.opaque_unsize_principals);
    }
}

/// Per-vtable `dyn Trait` drop-freeness fact parameterized by supertrait vtable reference type
/// (`JsName` in Monolithic, `u32` string-pool index in ThinLTO).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct DynDropVtableFact<N> {
    pub(super) concrete: Option<TypeId>,
    pub(super) trait_ref: Option<DefinitionId>,
    pub(super) opaque: bool,
    pub(super) drop_deps: VtableDropDeps,
    pub(super) super_vtables: Vec<N>,
}

/// Extracts static [`VtableDropDeps`] for `concrete_ty` using the same coinductive structural
/// rules as [`ty_effectively_needs_drop_for_heap`].
pub(super) fn extract_vtable_drop_deps(table: &TypeTable, concrete_ty: TypeId) -> VtableDropDeps {
    fn push_pointee(
        table: &TypeTable,
        pointee: TypeId,
        work: &mut Vec<TypeId>,
        deps: &mut VtableDropDeps,
    ) -> bool {
        let Some(desc) = table.get(pointee) else {
            return false;
        };
        if desc.layout.is_sized() {
            work.push(pointee);
            return true;
        }
        let Some(inner) = peel_transparent_without_own_drop(table, pointee) else {
            return false;
        };
        match table.get(inner).map(|d| &d.kind) {
            Some(TypeKind::Str) => true,
            Some(TypeKind::Slice(elem)) => {
                work.push(*elem);
                true
            }
            Some(TypeKind::Dynamic {
                principal: Some(key),
                ..
            }) => {
                deps.req_noop_dyn_principals.push(key.def);
                deps.req_noop_dyn_tys.push((inner, key.def));
                true
            }
            _ => false,
        }
    }

    let mut deps = VtableDropDeps::default();
    let mut visited = BTreeSet::new();
    let mut work = vec![concrete_ty];
    while let Some(cur) = work.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let Some(desc) = table.get(cur) else {
            deps.always_needs_drop = true;
            return deps;
        };
        if !desc.layout.needs_drop() {
            continue;
        }
        if desc.candidate() == RepresentationCandidate::String {
            deps.needs_native_string = true;
            continue;
        }
        if desc.candidate() == RepresentationCandidate::Vec {
            if desc.allocator() == AllocatorIdentity::Global {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if let Some(&elem) = args.first() {
                        deps.req_native_vecs.push(table.peeled(cur));
                        work.push(elem);
                        continue;
                    }
                }
            }
            deps.always_needs_drop = true;
            return deps;
        }
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        ) {
            if desc.allocator() == AllocatorIdentity::Global {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if let Some(&pointee) = args.first() {
                        // Fail closed on `Rc<[u16]>` so late `utf16_str` activation can never
                        // invalidate solved `noop_drop_dyn_principals`, and require `!fat_str`
                        // whenever `Rc<str>` is present.
                        let Some(pt_desc) = table.get(pointee) else {
                            deps.always_needs_drop = true;
                            return deps;
                        };
                        if !pt_desc.layout.is_sized() {
                            match table.get(table.peeled(pointee)).map(|d| &d.kind) {
                                Some(TypeKind::Str) => {
                                    deps.needs_non_fat_rc = true;
                                }
                                Some(TypeKind::Slice(elem)) => {
                                    if !table.get(*elem).is_some_and(|d| d.layout.is_sized())
                                        || crate::analysis::utf16_str::is_u16_ty(table, *elem)
                                    {
                                        deps.always_needs_drop = true;
                                        return deps;
                                    }
                                }
                                Some(TypeKind::Dynamic {
                                    principal: Some(_), ..
                                }) => {}
                                _ => {
                                    deps.always_needs_drop = true;
                                    return deps;
                                }
                            }
                        }
                        deps.req_unobserved_native_rcs.push(cur);
                        if !push_pointee(table, pointee, &mut work, &mut deps) {
                            deps.always_needs_drop = true;
                            return deps;
                        }
                        continue;
                    }
                }
            }
            deps.always_needs_drop = true;
            return deps;
        }
        if desc.candidate() == RepresentationCandidate::Box {
            if desc.allocator() == AllocatorIdentity::Global {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if let Some(&pointee) = args.first() {
                        deps.needs_unregistered_box = true;
                        if !push_pointee(table, pointee, &mut work, &mut deps) {
                            deps.always_needs_drop = true;
                            return deps;
                        }
                        continue;
                    }
                }
            }
            deps.always_needs_drop = true;
            return deps;
        }
        if let TypeKind::Adt { args, .. } = &desc.kind {
            match desc.boundary_kind() {
                BoundaryKind::HostHashMap if args.len() == 2 => {
                    work.push(args[0]);
                    work.push(args[1]);
                    continue;
                }
                BoundaryKind::HostHashSet if args.len() == 1 => {
                    work.push(args[0]);
                    continue;
                }
                BoundaryKind::StdHashMap
                    if args.len() == 3 && desc.allocator() != AllocatorIdentity::Custom =>
                {
                    deps.needs_unregistered_box = true;
                    work.push(args[0]);
                    work.push(args[1]);
                    work.push(args[2]);
                    continue;
                }
                BoundaryKind::StdHashSet
                    if args.len() == 2 && desc.allocator() != AllocatorIdentity::Custom =>
                {
                    deps.needs_unregistered_box = true;
                    work.push(args[0]);
                    work.push(args[1]);
                    continue;
                }
                _ => {}
            }
        }
        if let TypeKind::Dynamic {
            principal: Some(key),
            ..
        } = &desc.kind
        {
            deps.req_noop_dyn_principals.push(key.def);
            deps.req_noop_dyn_tys.push((table.peeled(cur), key.def));
            continue;
        }
        if desc.layout.has_own_drop() {
            deps.always_needs_drop = true;
            return deps;
        }
        match &desc.kind {
            TypeKind::Tuple(elems) => {
                if elems.is_empty() {
                    deps.always_needs_drop = true;
                    return deps;
                }
                work.extend(elems.iter().copied());
            }
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                work.push(*element);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if fields.is_empty() {
                    deps.always_needs_drop = true;
                    return deps;
                }
                work.extend(fields.iter().map(|f| f.ty));
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if variants.iter().all(|v| v.fields.is_empty()) {
                    deps.always_needs_drop = true;
                    return deps;
                }
                for v in variants {
                    work.extend(v.fields.iter().map(|f| f.ty));
                }
            }
            TypeKind::Closure { upvars, .. } => {
                if upvars.is_empty() {
                    deps.always_needs_drop = true;
                    return deps;
                }
                work.extend(upvars.iter().copied());
            }
            TypeKind::Str => {}
            _ => {
                deps.always_needs_drop = true;
                return deps;
            }
        }
    }
    deps.req_native_vecs.sort_unstable();
    deps.req_native_vecs.dedup();
    deps.req_unobserved_native_rcs.sort_unstable();
    deps.req_unobserved_native_rcs.dedup();
    deps.req_noop_dyn_principals.sort_unstable();
    deps.req_noop_dyn_principals.dedup();
    deps.req_noop_dyn_tys.sort_unstable();
    deps.req_noop_dyn_tys.dedup();
    deps
}

/// Scans one `ItemKind::Vtable` item into a [`DynDropVtableFact`]. Fails closed (`opaque: true`)
/// whenever the vtable body, interns, or any `TraitVPtr` supertrait link name is unavailable.
pub(super) fn scan_vtable_dyn_drop_fact(item: &LinkItem) -> DynDropVtableFact<JsName> {
    let (Some(vt), Some(interns)) = (
        item.jir.body().and_then(Body::as_vtable),
        item.jir.interns(),
    ) else {
        let thin_vt = item
            .jir
            .summary()
            .and_then(|s| s.thin())
            .and_then(mires_object::jir::summary::ThinSummary::as_vtable);
        let trait_ref = thin_vt.and_then(|v| v.trait_def());
        let concrete = thin_vt.map(|v| v.concrete);
        return DynDropVtableFact {
            concrete,
            trait_ref,
            opaque: true,
            drop_deps: VtableDropDeps {
                always_needs_drop: true,
                ..VtableDropDeps::default()
            },
            super_vtables: Vec::new(),
        };
    };
    let mut opaque = false;
    let mut super_vtables = Vec::new();
    for m in &vt.methods {
        if let VtableMethod::TraitVPtr(super_name) = m {
            if let Some(s) = interns.str(*super_name) {
                super_vtables.push(JsName::new(s.to_owned()));
            } else {
                opaque = true;
            }
        }
    }
    let drop_deps = extract_vtable_drop_deps(&interns.types, vt.concrete);
    DynDropVtableFact {
        concrete: Some(vt.concrete),
        trait_ref: vt.trait_def(),
        opaque,
        drop_deps,
        super_vtables,
    }
}

fn collect_dyn_principals_in_types(
    types: &TypeTable,
    interns: &Interns,
    roots: impl IntoIterator<Item = TypeId>,
    disqualified: &mut BTreeSet<DefinitionId>,
    disqualified_dyn_tys: &mut BTreeSet<TypeId>,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack: Vec<TypeId> = roots.into_iter().collect();
    let mut ok = true;
    while let Some(ty) = stack.pop() {
        if !visited.insert(ty) {
            continue;
        }
        let Some(desc) = types.get(ty) else {
            ok = false;
            continue;
        };
        if let Some(inner) = desc.js.transparent {
            if inner.ty != ty {
                stack.push(inner.ty);
            }
        }
        match &desc.kind {
            TypeKind::Dynamic { principal, .. } => match principal {
                Some(key) => {
                    disqualified.insert(key.def);
                    disqualified_dyn_tys.insert(types.peeled(ty));
                }
                None => {
                    ok = false;
                }
            },
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee) => {
                stack.push(*pointee);
            }
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt { args, kind, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        stack.extend(fields.iter().map(|f| f.ty));
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(cd) => {
                stack.extend(cd.upvars.iter().copied());
                stack.extend(cd.saved_locals.iter().map(|l| l.ty));
            }
            TypeKind::FnPtr { sig } => {
                if let Some(sd) = interns.sig(*sig) {
                    stack.extend(sd.inputs.iter().copied());
                    stack.push(sd.output);
                } else {
                    ok = false;
                }
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
    ok
}

fn direct_dyn_ty_and_principal(
    types: &TypeTable,
    mut ty: TypeId,
) -> Option<(TypeId, DefinitionId)> {
    let mut seen = BTreeSet::new();
    while seen.insert(ty) {
        let peeled = types.peeled(ty);
        let desc = types.get(peeled)?;
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Box
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
        ) {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                ty = *args.first()?;
                continue;
            }
            return None;
        }
        match &desc.kind {
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            TypeKind::Pattern(base) => {
                ty = *base;
            }
            TypeKind::Dynamic {
                principal: Some(key),
                ..
            } => return Some((peeled, key.def)),
            _ => {
                if let Some(tail) = types.unsized_tail(peeled) {
                    ty = tail.ty;
                    continue;
                }
                return None;
            }
        }
    }
    None
}

type DynTyUpcastEdge = ((TypeId, DefinitionId), (TypeId, DefinitionId));

struct DynUnsizeAcc<'a> {
    unsize_edges: &'a mut BTreeSet<(TypeId, DefinitionId, TypeId)>,
    dyn_ty_upcast_edges: &'a mut BTreeSet<DynTyUpcastEdge>,
    upcast_edges: &'a mut BTreeSet<(DefinitionId, DefinitionId)>,
    opaque_unsize_principals: &'a mut BTreeSet<DefinitionId>,
}

/// Extracts monomorphized `(dyn_ty, principal_def, concrete_ty)` edges from a
/// `CastKind::PointerCoercion` (mirroring `collect_unsize_vtables_with` across `&`/`*`,
/// smart pointers `Box`/`Rc`/`Arc`, `CoerceUnsized` wrappers, and unsized DST tails).
fn collect_dyn_unsize_edges(
    types: &TypeTable,
    src_ty: TypeId,
    dst_ty: TypeId,
    acc: &mut DynUnsizeAcc<'_>,
    depth: u32,
) -> bool {
    if depth >= 8 || src_ty == dst_ty {
        return false;
    }
    let check_pointee = |concrete: TypeId, target: TypeId, acc: &mut DynUnsizeAcc<'_>| -> bool {
        let dst_peeled = types.peeled(target);
        let Some(TypeKind::Dynamic {
            principal: Some(key),
            ..
        }) = types.get(dst_peeled).map(|d| &d.kind)
        else {
            return false;
        };
        let def = key.def;
        let conc_peeled = types.peeled(concrete);
        if conc_peeled == dst_peeled {
            return true;
        }
        match types.get(conc_peeled).map(|d| &d.kind) {
            Some(TypeKind::Dynamic {
                principal: Some(from_key),
                ..
            }) => {
                acc.upcast_edges.insert((from_key.def, def));
                acc.dyn_ty_upcast_edges
                    .insert(((conc_peeled, from_key.def), (dst_peeled, def)));
            }
            Some(TypeKind::Dynamic {
                principal: None, ..
            })
            | None => {
                acc.opaque_unsize_principals.insert(def);
            }
            Some(_) => {
                acc.unsize_edges.insert((dst_peeled, def, concrete));
            }
        }
        true
    };

    if let (Some(src_pt), Some(dst_pt)) = (
        value::pointee_of(types, src_ty),
        value::pointee_of(types, dst_ty),
    ) {
        let mut matched = false;
        let (mut source, mut target) = (src_pt, dst_pt);
        for _ in 0..16 {
            if check_pointee(source, target, acc) {
                matched = true;
            }
            let step_pair = |a_id: TypeId, b_id: TypeId| -> Option<(TypeId, TypeId)> {
                let (a, b) = (types.get(a_id)?, types.get(b_id)?);
                match (&a.kind, &b.kind) {
                    (
                        TypeKind::Adt {
                            def: def_a,
                            kind: AdtKind::Struct { fields: fa, .. },
                            ..
                        },
                        TypeKind::Adt {
                            def: def_b,
                            kind: AdtKind::Struct { fields: fb, .. },
                            ..
                        },
                    ) if def_a == def_b => Some((fa.last()?.ty, fb.last()?.ty)),
                    (TypeKind::Tuple(ta), TypeKind::Tuple(tb)) if ta.len() == tb.len() => {
                        Some((*ta.last()?, *tb.last()?))
                    }
                    _ => None,
                }
            };
            if let Some((ns, nt)) = step_pair(source, target) {
                source = ns;
                target = nt;
                continue;
            }
            let (ps, pt) = (types.peeled(source), types.peeled(target));
            if let Some((ns, nt)) = step_pair(ps, pt) {
                source = ns;
                target = nt;
                continue;
            }
            break;
        }
        if let (Some(st), Some(dt)) = (types.unsized_tail(src_pt), types.unsized_tail(dst_pt)) {
            if check_pointee(st.ty, dt.ty, acc) {
                matched = true;
            }
        }
        return matched;
    }

    let s_peeled = types.peeled(src_ty);
    let d_peeled = types.peeled(dst_ty);
    if let (Some(s_fields), Some(d_fields)) =
        (types.struct_fields(s_peeled), types.struct_fields(d_peeled))
    {
        if !s_fields.is_empty() && s_fields.len() == d_fields.len() {
            let mut matched = false;
            for (sf, df) in s_fields.iter().zip(d_fields.iter()) {
                if sf.ty != df.ty && collect_dyn_unsize_edges(types, sf.ty, df.ty, acc, depth + 1) {
                    matched = true;
                }
            }
            if matched {
                return true;
            }
        }
    }
    // Synthetic/opaque-field smart-pointer coercions (`Box<C> -> Box<dyn Tr>`, `Rc<C> -> Rc<dyn Tr>`).
    if let (Some(sd), Some(dd)) = (types.get(s_peeled), types.get(d_peeled)) {
        if sd.candidate() == dd.candidate()
            && matches!(
                sd.candidate(),
                RepresentationCandidate::Box
                    | RepresentationCandidate::Rc
                    | RepresentationCandidate::Arc
            )
        {
            if let (TypeKind::Adt { args: sa, .. }, TypeKind::Adt { args: da, .. }) =
                (&sd.kind, &dd.kind)
            {
                if let (Some(&s0), Some(&d0)) = (sa.first(), da.first()) {
                    if check_pointee(s0, d0, acc) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Scans a `ConstTree` alongside its expected `TypeId` (when known) for `ConstTree::Dyn` sites,
/// recording exact `(dyn_ty, principal_def, concrete)` edges or failing closed when the target
/// `dyn` type cannot be resolved.
fn scan_const_tree_dyn_facts(
    types: &TypeTable,
    interns: &Interns,
    root: &ConstTree,
    root_ty: Option<TypeId>,
    unsize_edges: &mut BTreeSet<(TypeId, DefinitionId, TypeId)>,
    opaque_unsize_principals: &mut BTreeSet<DefinitionId>,
    fail_closed_all: &mut bool,
) {
    let mut stack: Vec<(&ConstTree, Option<TypeId>)> = vec![(root, root_ty)];
    while let Some((node, ty_opt)) = stack.pop() {
        match node {
            ConstTree::Dyn {
                data,
                concrete,
                vtable,
            } => {
                if interns.str(*vtable).is_none() {
                    *fail_closed_all = true;
                } else if let Some((dyn_ty, def)) =
                    ty_opt.and_then(|t| direct_dyn_ty_and_principal(types, t))
                {
                    unsize_edges.insert((dyn_ty, def, *concrete));
                } else {
                    *fail_closed_all = true;
                }
                stack.push((data, Some(*concrete)));
            }
            ConstTree::Aggregate(fs) => {
                let mut pushed = false;
                if let Some(ty) = ty_opt {
                    let peeled = types.peeled(ty);
                    for check_ty in [ty, peeled] {
                        let Some(desc) = types.get(check_ty) else {
                            continue;
                        };
                        match &desc.kind {
                            TypeKind::Adt {
                                kind: AdtKind::Struct { fields, .. },
                                ..
                            } if fields.len() == fs.len() => {
                                for (f_node, f_desc) in fs.iter().zip(fields) {
                                    stack.push((f_node, Some(f_desc.ty)));
                                }
                                pushed = true;
                                break;
                            }
                            TypeKind::Tuple(elems) if elems.len() == fs.len() => {
                                for (f_node, &e_ty) in fs.iter().zip(elems) {
                                    stack.push((f_node, Some(e_ty)));
                                }
                                pushed = true;
                                break;
                            }
                            TypeKind::Array { element, .. } => {
                                for f_node in fs {
                                    stack.push((f_node, Some(*element)));
                                }
                                pushed = true;
                                break;
                            }
                            TypeKind::Closure { upvars, .. }
                            | TypeKind::CoroutineClosure { upvars, .. }
                                if upvars.len() == fs.len() =>
                            {
                                for (f_node, &u_ty) in fs.iter().zip(upvars) {
                                    stack.push((f_node, Some(u_ty)));
                                }
                                pushed = true;
                                break;
                            }
                            _ => {}
                        }
                    }
                }
                if !pushed {
                    for f_node in fs {
                        stack.push((f_node, None));
                    }
                }
            }
            ConstTree::Variant { variant, fields } => {
                let mut pushed = false;
                if let Some(ty) = ty_opt {
                    if let Some(TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    }) = types.get(types.peeled(ty)).map(|d| &d.kind)
                    {
                        if let Some(v) = variants.get(*variant) {
                            if v.fields.len() == fields.len() {
                                for (f_node, f_desc) in fields.iter().zip(&v.fields) {
                                    stack.push((f_node, Some(f_desc.ty)));
                                }
                                pushed = true;
                            }
                        }
                    }
                }
                if !pushed {
                    for f_node in fields {
                        stack.push((f_node, None));
                    }
                }
            }
            ConstTree::Slice(fs) => {
                let elem_ty =
                    ty_opt.and_then(|ty| match types.get(types.peeled(ty)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => Some(*e),
                        _ => None,
                    });
                for f_node in fs {
                    stack.push((f_node, elem_ty));
                }
            }
            ConstTree::ConstSlot { elements, .. } => {
                let elem_ty = ty_opt.and_then(|ty| {
                    let pt = value::pointee_of(types, ty)?;
                    match types.get(types.peeled(pt)).map(|d| &d.kind) {
                        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => Some(*e),
                        _ => Some(pt),
                    }
                });
                for f_node in elements {
                    stack.push((f_node, elem_ty));
                }
            }
            ConstTree::Reference(inner) => {
                let pt = ty_opt.and_then(|ty| value::pointee_of(types, ty));
                stack.push((inner, pt));
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::Global { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. } => {}
        }
    }
    let _ = opaque_unsize_principals;
}

fn same_dyn_pointee_pointer(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    fn direct_dyn_pointee(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
        let peeled = types.peeled(ty);
        let desc = types.get(peeled)?;
        let inner = if desc.candidate() == RepresentationCandidate::Box {
            let TypeKind::Adt { args, .. } = &desc.kind else {
                return None;
            };
            *args.first()?
        } else {
            match &desc.kind {
                TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                    *pointee
                }
                _ => return None,
            }
        };
        let inner_peeled = types.peeled(inner);
        matches!(
            types.get(inner_peeled).map(|d| &d.kind),
            Some(TypeKind::Dynamic {
                principal: Some(_),
                ..
            })
        )
        .then_some(inner_peeled)
    }
    matches!(
        (direct_dyn_pointee(types, from), direct_dyn_pointee(types, to)),
        (Some(pf), Some(pt)) if pf == pt
    )
}

/// True iff `payload` is a representation-opaque Rust-owned carrier (`HostBox`, `Callback*`,
/// `mires.map.*`, async/module markers, or pure primitive/one-way ops) that can never forge or
/// synthesize a Rust `dyn Trait` fat-pointer vtable from untrusted JavaScript.
fn host_payload_cannot_forge_dyn(interns: &Interns, payload: &HostPayload) -> bool {
    match payload {
        HostPayload::Map { marker } => interns
            .str(*marker)
            .and_then(MapIntrinsic::from_marker)
            .is_some(),
        HostPayload::Marker { section, .. } => interns
            .str(*section)
            .and_then(HostIntrinsic::from_section)
            .is_some_and(|intrinsic| {
                matches!(
                    intrinsic,
                    HostIntrinsic::BoxNew
                        | HostIntrinsic::BoxRef
                        | HostIntrinsic::BoxMut
                        | HostIntrinsic::BoxVal
                        | HostIntrinsic::BoxTake
                        | HostIntrinsic::BoxDrop
                        | HostIntrinsic::BoxAlive
                        | HostIntrinsic::Callback0
                        | HostIntrinsic::Callback1
                        | HostIntrinsic::Callback2
                        | HostIntrinsic::Callback3
                        | HostIntrinsic::Callback4
                        | HostIntrinsic::CallbackMut
                        | HostIntrinsic::CallbackOnce
                        | HostIntrinsic::CallbackDisposable
                        | HostIntrinsic::CallbackScoped
                        | HostIntrinsic::CallbackScopedMut
                        | HostIntrinsic::CallbackScopedOnce
                        | HostIntrinsic::Try
                        | HostIntrinsic::Settled
                        | HostIntrinsic::Task
                        | HostIntrinsic::Spawn
                        | HostIntrinsic::FuturePromise
                        | HostIntrinsic::Init
                        | HostIntrinsic::Once
                        | HostIntrinsic::NoMemo
                        | HostIntrinsic::Undefined
                        | HostIntrinsic::Null
                        | HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsNull
                        | HostIntrinsic::Truthy
                        | HostIntrinsic::StrictEq
                        | HostIntrinsic::IsBoolean
                        | HostIntrinsic::IsNumber
                        | HostIntrinsic::IsBigInt
                        | HostIntrinsic::IsString
                        | HostIntrinsic::IsFunction
                        | HostIntrinsic::IsObject
                        | HostIntrinsic::IsError
                        | HostIntrinsic::IsInteger
                        | HostIntrinsic::BigIntRange
                        | HostIntrinsic::Throw
                        | HostIntrinsic::Abort
                        | HostIntrinsic::Uint8ArrayFromBytes
                        | HostIntrinsic::Uint8ArrayLength
                        | HostIntrinsic::Uint8ArrayIntoBytes
                        | HostIntrinsic::OpaqueToJs
                        | HostIntrinsic::OpaqueFromJs
                        | HostIntrinsic::Map(_)
                )
            }),
        HostPayload::Extern(_) | HostPayload::Block(_) => false,
    }
}

/// Scans one `ItemKind::Static` item for boundary `dyn Trait` exposure and `ConstTree::Dyn`
/// concrete-to-`dyn` coercions.
pub(super) fn scan_static_dyn_drop_facts(item: &LinkItem) -> DynDropFuncFacts {
    let is_boundary = item.linkage.is_root() || item.linkage.is_exported();
    let (Some(st), Some(interns)) = (
        item.jir.body().and_then(Body::as_static),
        item.jir.interns(),
    ) else {
        if is_boundary || !item.js.is_empty() {
            return DynDropFuncFacts {
                fail_closed_all: true,
                ..DynDropFuncFacts::default()
            };
        }
        return DynDropFuncFacts::default();
    };
    let mut disq = BTreeSet::new();
    let mut disq_tys = BTreeSet::new();
    let mut unsize_edges = BTreeSet::new();
    let mut opaque_unsize_principals = BTreeSet::new();
    let mut fail_closed_all = false;
    if is_boundary
        && !collect_dyn_principals_in_types(
            &interns.types,
            interns,
            [st.ty],
            &mut disq,
            &mut disq_tys,
        )
    {
        fail_closed_all = true;
    }
    scan_const_tree_dyn_facts(
        &interns.types,
        interns,
        &st.init,
        Some(st.ty),
        &mut unsize_edges,
        &mut opaque_unsize_principals,
        &mut fail_closed_all,
    );
    DynDropFuncFacts {
        fail_closed_all,
        disqualified: disq.into_iter().collect(),
        upcast_edges: Vec::new(),
        disqualified_dyn_tys: disq_tys.into_iter().collect(),
        unsize_edges: unsize_edges.into_iter().collect(),
        dyn_ty_upcast_edges: Vec::new(),
        opaque_unsize_principals: opaque_unsize_principals.into_iter().collect(),
    }
}

/// Scans one lowered JIR function for `dyn Trait` forging/boundary hazards, concrete unsize edges,
/// and `DynUpcast` edges.
pub(super) fn scan_func_dyn_drop_facts(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
) -> DynDropFuncFacts {
    let types = &interns.types;
    let mut disq = BTreeSet::new();
    let mut disq_tys = BTreeSet::new();
    let mut upcast_edges = BTreeSet::new();
    let mut unsize_edges = BTreeSet::new();
    let mut dyn_ty_upcast_edges = BTreeSet::new();
    let mut opaque_unsize_principals = BTreeSet::new();
    let mut fail_closed_all = false;

    if item.linkage.is_root() || item.linkage.is_exported() {
        let sig_tys = func
            .sig
            .arguments
            .iter()
            .copied()
            .chain(std::iter::once(func.sig.result));
        if !collect_dyn_principals_in_types(types, interns, sig_tys, &mut disq, &mut disq_tys) {
            fail_closed_all = true;
        }
    }

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Host { payload, args } => {
                    if !host_payload_cannot_forge_dyn(interns, payload) {
                        let tys = args
                            .iter()
                            .filter_map(|v| func.ty(*v))
                            .chain(op.result.and_then(|r| func.ty(r)));
                        if !collect_dyn_principals_in_types(
                            types,
                            interns,
                            tys,
                            &mut disq,
                            &mut disq_tys,
                        ) {
                            fail_closed_all = true;
                        }
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let CallSemantic::Host(payload) = semantic {
                        if !host_payload_cannot_forge_dyn(interns, payload) {
                            let tys = args
                                .iter()
                                .filter_map(|v| func.ty(*v))
                                .chain(op.result.and_then(|r| func.ty(r)));
                            if !collect_dyn_principals_in_types(
                                types,
                                interns,
                                tys,
                                &mut disq,
                                &mut disq_tys,
                            ) {
                                fail_closed_all = true;
                            }
                        }
                        continue;
                    }
                    if matches!(callee, RCallee::Foreign { .. } | RCallee::Runtime { .. }) {
                        let tys = args
                            .iter()
                            .filter_map(|v| func.ty(*v))
                            .chain(op.result.and_then(|r| func.ty(r)));
                        if !collect_dyn_principals_in_types(
                            types,
                            interns,
                            tys,
                            &mut disq,
                            &mut disq_tys,
                        ) {
                            fail_closed_all = true;
                        }
                    }
                }
                OpKind::Cast { kind, from, to, .. } => match kind {
                    CastKind::PointerCoercion => {
                        let mut acc = DynUnsizeAcc {
                            unsize_edges: &mut unsize_edges,
                            dyn_ty_upcast_edges: &mut dyn_ty_upcast_edges,
                            upcast_edges: &mut upcast_edges,
                            opaque_unsize_principals: &mut opaque_unsize_principals,
                        };
                        let matched = collect_dyn_unsize_edges(types, *from, *to, &mut acc, 0);
                        if !matched && !same_dyn_pointee_pointer(types, *from, *to) {
                            if let Some((_, def)) = direct_dyn_ty_and_principal(types, *to) {
                                opaque_unsize_principals.insert(def);
                            }
                        }
                    }
                    CastKind::Transmute => {
                        if !same_dyn_pointee_pointer(types, *from, *to)
                            && !collect_dyn_principals_in_types(
                                types,
                                interns,
                                [*from, *to],
                                &mut disq,
                                &mut disq_tys,
                            )
                        {
                            fail_closed_all = true;
                        }
                    }
                    CastKind::PointerWithExposedProvenance => {
                        if !collect_dyn_principals_in_types(
                            types,
                            interns,
                            [*from, *to],
                            &mut disq,
                            &mut disq_tys,
                        ) {
                            fail_closed_all = true;
                        }
                    }
                    CastKind::PtrToPtr => {
                        let from_p = direct_dyn_ty_and_principal(types, *from);
                        let to_p = direct_dyn_ty_and_principal(types, *to);
                        if (to_p.is_none() || from_p != to_p)
                            && !collect_dyn_principals_in_types(
                                types,
                                interns,
                                [*to],
                                &mut disq,
                                &mut disq_tys,
                            )
                        {
                            fail_closed_all = true;
                        }
                    }
                    CastKind::DynUpcast { .. } => match (
                        direct_dyn_ty_and_principal(types, *from),
                        direct_dyn_ty_and_principal(types, *to),
                    ) {
                        (Some((ft, fd)), Some((tt, td))) => {
                            upcast_edges.insert((fd, td));
                            dyn_ty_upcast_edges.insert(((ft, fd), (tt, td)));
                        }
                        _ => {
                            if !collect_dyn_principals_in_types(
                                types,
                                interns,
                                [*from, *to],
                                &mut disq,
                                &mut disq_tys,
                            ) {
                                fail_closed_all = true;
                            }
                        }
                    },
                    _ => {}
                },
                OpKind::Intrinsic {
                    name,
                    types: ity,
                    args,
                    ..
                } => {
                    if matches!(
                        interns.str(*name),
                        Some("transmute" | "transmute_unchecked" | "aggregate_raw_ptr")
                    ) {
                        let tys = args
                            .iter()
                            .filter_map(|v| func.ty(*v))
                            .chain(op.result.and_then(|r| func.ty(r)))
                            .chain(ity.iter().copied());
                        if !collect_dyn_principals_in_types(
                            types,
                            interns,
                            tys,
                            &mut disq,
                            &mut disq_tys,
                        ) {
                            fail_closed_all = true;
                        }
                    }
                }
                OpKind::Const(tree) => {
                    scan_const_tree_dyn_facts(
                        types,
                        interns,
                        tree,
                        op.result.and_then(|r| func.ty(r)),
                        &mut unsize_edges,
                        &mut opaque_unsize_principals,
                        &mut fail_closed_all,
                    );
                }
                _ => {}
            }
        }
    }

    DynDropFuncFacts {
        fail_closed_all,
        disqualified: disq.into_iter().collect(),
        upcast_edges: upcast_edges.into_iter().collect(),
        disqualified_dyn_tys: disq_tys.into_iter().collect(),
        unsize_edges: unsize_edges.into_iter().collect(),
        dyn_ty_upcast_edges: dyn_ty_upcast_edges.into_iter().collect(),
        opaque_unsize_principals: opaque_unsize_principals.into_iter().collect(),
    }
}

/// Finalized heap-mode inputs for [`solve_noop_drop_dyn_principals`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "bundles independent finalized heap-mode predicates shared by monolithic and ThinLTO dyn-drop solving"
)]
pub(super) struct DynDropSolveEnv<'a> {
    pub(super) has_fallback_fn: bool,
    pub(super) native_string_enabled: bool,
    pub(super) native_vec_enabled: bool,
    pub(super) vec_internally_accessed: &'a TrackedSet<TypeId>,
    pub(super) vec_from_raw_disqualified: &'a TrackedSet<TypeId>,
    pub(super) unregistered_box_enabled: bool,
    pub(super) native_rc_enabled: bool,
    pub(super) rc_retyped: &'a TrackedSet<TypeId>,
    pub(super) native_rc_plan: &'a super::native_rc::NativeRcPlan,
    pub(super) fat_str: bool,
}

/// Solves the joint greatest fixpoint of:
/// 1. bare `dyn Trait` principal `DefinitionId`s (`noop_drop_dyn_principals`), and
/// 2. exact monomorphized `dyn Trait<Args> + Auto` `TypeId`s (`noop_drop_dyn_tys`)
///    whose every reachable concrete implementor has zero observable drop side effects under `env`.
///
/// Fails closed on `has_fallback_fn`, any principal-less `dyn` hazard, any opaque vtable without a
/// principal, any unresolved `TraitVPtr` supertrait target of a non-noop vtable, or any
/// unaccounted droppable vtable for a trait principal.
pub(super) fn solve_noop_drop_dyn_principals<N: Ord>(
    env: &DynDropSolveEnv<'_>,
    func_facts: &[&DynDropFuncFacts],
    vtables: &[(N, &DynDropVtableFact<N>)],
) -> (BTreeSet<DefinitionId>, BTreeSet<TypeId>) {
    if env.has_fallback_fn || vtables.is_empty() {
        return (BTreeSet::new(), BTreeSet::new());
    }
    let mut disqualified_defs: BTreeSet<DefinitionId> = BTreeSet::new();
    let mut upcast_edges: Vec<(DefinitionId, DefinitionId)> = Vec::new();
    let mut disqualified_dyn_tys: BTreeSet<TypeId> = BTreeSet::new();
    let mut unsize_edges: Vec<(TypeId, DefinitionId, TypeId)> = Vec::new();
    let mut dyn_ty_upcast_edges: Vec<((TypeId, DefinitionId), (TypeId, DefinitionId))> = Vec::new();
    let mut opaque_unsize_principals: BTreeSet<DefinitionId> = BTreeSet::new();
    for ff in func_facts {
        if ff.fail_closed_all {
            return (BTreeSet::new(), BTreeSet::new());
        }
        disqualified_defs.extend(ff.disqualified.iter().copied());
        upcast_edges.extend(ff.upcast_edges.iter().copied());
        disqualified_dyn_tys.extend(ff.disqualified_dyn_tys.iter().copied());
        unsize_edges.extend(ff.unsize_edges.iter().copied());
        dyn_ty_upcast_edges.extend(ff.dyn_ty_upcast_edges.iter().copied());
        opaque_unsize_principals.extend(ff.opaque_unsize_principals.iter().copied());
    }

    let mut vtable_idx_by_name: BTreeMap<&N, usize> = BTreeMap::new();
    let mut vtable_trait_by_name: BTreeMap<&N, Option<DefinitionId>> = BTreeMap::new();
    let mut vtable_by_key: BTreeMap<(TypeId, DefinitionId), Vec<usize>> = BTreeMap::new();
    let mut seen_principals: BTreeSet<DefinitionId> = BTreeSet::new();
    for (idx, (name, vt)) in vtables.iter().enumerate() {
        vtable_idx_by_name.insert(name, idx);
        vtable_trait_by_name.insert(name, vt.trait_ref);
        if let Some(def) = vt.trait_ref {
            seen_principals.insert(def);
            if let Some(conc) = vt.concrete {
                vtable_by_key.entry((conc, def)).or_default().push(idx);
            }
        }
        if vt.opaque {
            match vt.trait_ref {
                Some(def) => {
                    disqualified_defs.insert(def);
                    opaque_unsize_principals.insert(def);
                }
                None => return (BTreeSet::new(), BTreeSet::new()),
            }
        }
    }

    // Map each observed monomorphized `dyn_ty` to its principal and its concrete vtables, and mark
    // every vtable accounted for by an observed `unsize_edge` (plus its transitive `TraitVPtr`
    // supertrait vtables, which are only reachable via `CastKind::DynUpcast`).
    let mut dyn_ty_principal: BTreeMap<TypeId, DefinitionId> = BTreeMap::new();
    let mut dyn_ty_vtables: BTreeMap<TypeId, Vec<usize>> = BTreeMap::new();
    let mut accounted_vtables = vec![false; vtables.len()];
    let mut account_queue: Vec<usize> = Vec::new();
    for &(dyn_ty, def, concrete) in &unsize_edges {
        dyn_ty_principal.insert(dyn_ty, def);
        match vtable_by_key.get(&(concrete, def)) {
            Some(indices) if !indices.is_empty() => {
                let entry = dyn_ty_vtables.entry(dyn_ty).or_default();
                for &vi in indices {
                    entry.push(vi);
                    if !accounted_vtables[vi] {
                        accounted_vtables[vi] = true;
                        account_queue.push(vi);
                    }
                }
            }
            _ => {
                // Concrete vtable missing from reachable vtables: fail closed for `dyn_ty`.
                disqualified_dyn_tys.insert(dyn_ty);
            }
        }
    }
    for &((ft, fd), (tt, td)) in &dyn_ty_upcast_edges {
        dyn_ty_principal.insert(ft, fd);
        dyn_ty_principal.insert(tt, td);
    }
    while let Some(vi) = account_queue.pop() {
        for super_name in &vtables[vi].1.super_vtables {
            if let Some(&sup_idx) = vtable_idx_by_name.get(super_name) {
                if !accounted_vtables[sup_idx] {
                    accounted_vtables[sup_idx] = true;
                    account_queue.push(sup_idx);
                }
            }
        }
    }

    let mut cand_defs: BTreeSet<DefinitionId> = seen_principals
        .into_iter()
        .filter(|def| !disqualified_defs.contains(def))
        .collect();
    let mut cand_tys: BTreeSet<TypeId> = dyn_ty_principal
        .iter()
        .filter(|&(&dyn_ty, def)| {
            !disqualified_dyn_tys.contains(&dyn_ty) && !opaque_unsize_principals.contains(def)
        })
        .map(|(&dyn_ty, _)| dyn_ty)
        .collect();
    if cand_defs.is_empty() && cand_tys.is_empty() {
        return (BTreeSet::new(), BTreeSet::new());
    }

    let mut dyn_tys_by_principal: BTreeMap<DefinitionId, Vec<TypeId>> = BTreeMap::new();
    for (&dyn_ty, &def) in &dyn_ty_principal {
        dyn_tys_by_principal.entry(def).or_default().push(dyn_ty);
    }

    let vtable_needs_drop = |vt: &DynDropVtableFact<N>,
                             c_defs: &BTreeSet<DefinitionId>,
                             c_tys: &BTreeSet<TypeId>|
     -> bool {
        if vt.opaque || vt.drop_deps.always_needs_drop {
            return true;
        }
        if vt.drop_deps.needs_native_string && !env.native_string_enabled {
            return true;
        }
        if vt.drop_deps.needs_unregistered_box && !env.unregistered_box_enabled {
            return true;
        }
        if vt.drop_deps.needs_non_fat_rc && env.fat_str {
            return true;
        }
        for &vec_ty in &vt.drop_deps.req_native_vecs {
            if !env.native_vec_enabled
                || env.vec_internally_accessed.contains(&vec_ty)
                || env.vec_from_raw_disqualified.contains(&vec_ty)
            {
                return true;
            }
        }
        for &rc_ty in &vt.drop_deps.req_unobserved_native_rcs {
            if !env.native_rc_enabled
                || env.rc_retyped.contains(&rc_ty)
                || env.native_rc_plan.is_count_observed(rc_ty)
            {
                return true;
            }
        }
        if !vt.drop_deps.req_noop_dyn_tys.is_empty() {
            for &(dep_ty, dep_def) in &vt.drop_deps.req_noop_dyn_tys {
                if !c_tys.contains(&dep_ty) && !c_defs.contains(&dep_def) {
                    return true;
                }
            }
        } else {
            for &dep_def in &vt.drop_deps.req_noop_dyn_principals {
                if !c_defs.contains(&dep_def) {
                    return true;
                }
            }
        }
        false
    };

    loop {
        let mut changed = false;
        let mut vt_needs_drop = vec![false; vtables.len()];
        for (vi, (_, vt)) in vtables.iter().enumerate() {
            let needs = vtable_needs_drop(vt, &cand_defs, &cand_tys);
            vt_needs_drop[vi] = needs;
            if needs {
                if let Some(def) = vt.trait_ref {
                    if cand_defs.remove(&def) {
                        changed = true;
                    }
                    if !accounted_vtables[vi] {
                        if let Some(tys) = dyn_tys_by_principal.get(&def) {
                            for &t in tys {
                                if cand_tys.remove(&t) {
                                    changed = true;
                                }
                            }
                        }
                    }
                } else if !accounted_vtables[vi] {
                    return (BTreeSet::new(), BTreeSet::new());
                }
                for super_name in &vt.super_vtables {
                    match vtable_trait_by_name.get(super_name).copied().flatten() {
                        Some(sup_def) => {
                            if cand_defs.remove(&sup_def) {
                                changed = true;
                            }
                        }
                        None => return (BTreeSet::new(), BTreeSet::new()),
                    }
                }
            }
        }
        for &(from_def, to_def) in &upcast_edges {
            if !cand_defs.contains(&from_def) && cand_defs.remove(&to_def) {
                changed = true;
            }
        }
        if !cand_tys.is_empty() {
            let mut drop_tys = Vec::new();
            for &dyn_ty in &cand_tys {
                if let Some(v_indices) = dyn_ty_vtables.get(&dyn_ty) {
                    if v_indices.iter().any(|&vi| vt_needs_drop[vi]) {
                        drop_tys.push(dyn_ty);
                    }
                }
            }
            for t in drop_tys {
                if cand_tys.remove(&t) {
                    changed = true;
                }
            }
            for &((from_ty, _), (to_ty, _)) in &dyn_ty_upcast_edges {
                if !cand_tys.contains(&from_ty) && cand_tys.remove(&to_ty) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    (cand_defs, cand_tys)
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
                OpKind::NativeMap(m) => {
                    m.action.for_each_use(|u| {
                        if let Some(ty) = func.ty(u) {
                            record_vecs(ty, out_types);
                        }
                    });
                    record_vecs(m.meta.key_ty, out_types);
                    if let Some(val_ty) = m.meta.val_ty() {
                        record_vecs(val_ty, out_types);
                    }
                    if let Some(ty) = op.result.and_then(|r| func.ty(r)) {
                        record_vecs(ty, out_types);
                    }
                }
                OpKind::NativeRc(rc) => {
                    rc.for_each_use(|u| {
                        if let Some(ty) = func.ty(u) {
                            record_vecs(ty, out_types);
                        }
                    });
                    if let Some(ty) = op.result.and_then(|r| func.ty(r)) {
                        record_vecs(ty, out_types);
                    }
                }
                OpKind::NativeVec(nv) => {
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutPtr { .. }
                    ) {
                        if let Some(elem) = global_vec_elem_ty(table, nv.meta.vec_ty) {
                            if native_vec_ta_kind(table, interns, elem).is_some() {
                                out_types.insert(table.peeled(nv.meta.vec_ty));
                            }
                        }
                    }
                }
                OpKind::SoaVec(soa) => {
                    if matches!(
                        soa.action,
                        mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                            | mires_jir_ssa::repr::SoaVecAction::AsMutPtr { .. }
                    ) {
                        if let Some(vec_ty) = soa.meta.vec_ty {
                            if let Some(elem) = global_vec_elem_ty(table, vec_ty) {
                                if native_vec_ta_kind(table, interns, elem).is_some() {
                                    out_types.insert(table.peeled(vec_ty));
                                }
                            }
                        }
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
    /// Lazy index mapping `(alloc_crate_id, peeled_elem_ty)` -> matching `arr_global_vec_ty`s in
    /// `table`, populated only when a function reads `IntoIter.cap` outside deallocation.
    vecs_by_elem: HashMap<TypeTableKey<'a>, HashMap<(u64, TypeId), Vec<TypeId>>>,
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

/// Returns `Some((alloc_crate_id, elem_ty, buf_field_idx, cap_field_idx))` when `ty` (after
/// peeling transparent wrappers) is `alloc::vec::into_iter::IntoIter<T, A>`.
///
/// Requires the exact structural fields (`buf`, `cap`, `end`, and `pos` or `ptr`) so unrelated
/// `IntoIter` structs in `alloc` (such as `vec_deque::IntoIter` or `btree_map::IntoIter`) never
/// match. Callers further pin `alloc_crate_id == vec_def.crate_id` against `Vec<T, Global>` so no
/// user-defined struct in another crate can match.
fn vec_into_iter_info(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<(u64, TypeId, u32, u32)> {
    let peeled = table.peeled(ty);
    let TypeKind::Adt {
        def,
        args,
        kind: AdtKind::Struct { name, fields, .. },
        ..
    } = &table.get(peeled)?.kind
    else {
        return None;
    };
    if interns.str(*name) != Some("IntoIter") {
        return None;
    }
    let &elem_ty = args.first()?;
    let mut buf_idx = None;
    let mut cap_idx = None;
    let mut has_cursor = false;
    let mut has_end = false;
    for (idx, field) in fields.iter().enumerate() {
        let FieldKey::Name(sym) = field.key else {
            continue;
        };
        match interns.str(sym) {
            Some("buf") => buf_idx = Some(idx as u32),
            Some("cap") => cap_idx = Some(idx as u32),
            Some("pos" | "ptr") => has_cursor = true,
            Some("end") => has_end = true,
            _ => {}
        }
    }
    if !has_cursor || !has_end {
        return None;
    }
    Some((def.crate_id, elem_ty, buf_idx?, cap_idx?))
}

fn vec_alloc_crate_and_elem(table: &TypeTable, vec_ty: TypeId) -> Option<(u64, TypeId)> {
    let peeled = table.peeled(vec_ty);
    let desc = table.get(peeled)?;
    if desc.candidate() != RepresentationCandidate::Vec
        || desc.allocator() != AllocatorIdentity::Global
    {
        return None;
    }
    match &desc.kind {
        TypeKind::Adt { def, args, .. } => Some((def.crate_id, *args.first()?)),
        _ => None,
    }
}

fn vec_into_iter_field_indices(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
    alloc_crate_id: u64,
    elem_ty: TypeId,
) -> Option<(u32, u32)> {
    let (cid, iter_elem, buf_idx, cap_idx) = vec_into_iter_info(table, interns, ty)?;
    (cid == alloc_crate_id && table.peeled(iter_elem) == table.peeled(elem_ty))
        .then_some((buf_idx, cap_idx))
}

fn is_alloc_raw_vec_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    table
        .get(peeled)
        .and_then(mires_object::jir::types::TypeDescriptor::well_known)
        .is_some_and(|wk| {
            matches!(
                wk,
                mires_object::jir::types::WellKnownAdt::RawVec
                    | mires_object::jir::types::WellKnownAdt::RawVecInner
            )
        })
}

fn func_escaping_cells(func: &Func) -> BTreeSet<mires_jir_ssa::repr::CellId> {
    let mut escaped = BTreeSet::new();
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
                    escaped.insert(*cell);
                }
                _ => {}
            }
        }
    }
    escaped
}

fn find_op_def(func: &Func, v: ValueId) -> Option<&mires_jir_ssa::repr::Op> {
    for block in &func.blocks {
        for op in block.all_ops() {
            if op.result == Some(v) {
                return Some(op);
            }
        }
    }
    None
}

fn find_block_param_slot(func: &Func, v: ValueId) -> Option<(RBlockId, usize)> {
    for (b_id, block) in func.blocks.iter_enumerated() {
        if let Some(idx) = block.params.iter().position(|&p| p == v) {
            return Some((b_id, idx));
        }
    }
    None
}

fn value_is_vec_len_of_receiver(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    len_val: ValueId,
    recv_val: Option<ValueId>,
    vec_ty: TypeId,
) -> bool {
    use mires_object::jir::semantic::StandardOperation as SO;

    let peeled_vec = table.peeled(vec_ty);
    let mut seen = BTreeSet::from([len_val]);
    let mut work = vec![len_val];
    let mut saw_matched_origin = false;

    while let Some(cur) = work.pop() {
        if seen.len() > 32 {
            return false;
        }
        let Some(op) = find_op_def(func, cur) else {
            let Some((target_bb, param_idx)) = find_block_param_slot(func, cur) else {
                return false;
            };
            let mut found_edge = false;
            let mut push_edge = |target: &mires_jir_ssa::repr::BlockTarget| -> bool {
                if target.block != target_bb {
                    return true;
                }
                let Some(&arg) = target.args.get(param_idx) else {
                    return false;
                };
                found_edge = true;
                if seen.insert(arg) {
                    work.push(arg);
                }
                true
            };
            for b_id in reachable_blocks(func, table) {
                let Some(block) = func.blocks.get(b_id) else {
                    continue;
                };
                let ok = match &block.term {
                    RTerm::Goto(t) => push_edge(t),
                    RTerm::Switch { cases, default, .. } => {
                        cases.iter().all(|c| push_edge(&c.target)) && push_edge(default)
                    }
                    RTerm::Invoke { normal, unwind, .. } => push_edge(normal) && push_edge(unwind),
                    RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => true,
                };
                if !ok {
                    return false;
                }
            }
            if !found_edge {
                return false;
            }
            continue;
        };
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } => {
                if seen.insert(*src) {
                    work.push(*src);
                }
            }
            OpKind::Field { base, field, .. } => {
                let Some(base_ty) = func.ty(*base) else {
                    return false;
                };
                let vec_base_ty = if is_direct_global_vec_ty(table, base_ty) {
                    base_ty
                } else if let Some(pt) = value::pointee_of(table, base_ty) {
                    pt
                } else {
                    return false;
                };
                if is_direct_global_vec_ty(table, vec_base_ty)
                    && table.peeled(vec_base_ty) == peeled_vec
                    && is_vec_len_field(table, interns, vec_base_ty, *field)
                {
                    if let Some(recv) = recv_val {
                        if !same_vec_receiver(func, *base, recv) {
                            return false;
                        }
                    }
                    saw_matched_origin = true;
                } else {
                    return false;
                }
            }
            OpKind::Deref(ptr) => {
                let mut pcur = *ptr;
                let mut deref_matched = false;
                for _ in 0..8 {
                    let Some(pop) = find_op_def(func, pcur) else {
                        return false;
                    };
                    match &pop.kind {
                        OpKind::Copy(src)
                        | OpKind::Move(src)
                        | OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::Subtype,
                            v: src,
                            ..
                        } => pcur = *src,
                        OpKind::BorrowView { root, path, .. }
                        | OpKind::RawView { root, path, .. } => {
                            let Some((parent_ty, field_idx)) =
                                place_trailing_field_parent(func, table, root, path)
                            else {
                                return false;
                            };
                            let matched = is_direct_global_vec_ty(table, parent_ty)
                                && table.peeled(parent_ty) == peeled_vec
                                && is_vec_len_field(table, interns, parent_ty, field_idx);
                            if !matched {
                                return false;
                            }
                            if let Some(recv) = recv_val {
                                if !same_vec_receiver_root_path(
                                    func,
                                    root,
                                    &path[..path.len() - 1],
                                    recv,
                                ) {
                                    return false;
                                }
                            }
                            deref_matched = true;
                            break;
                        }
                        _ => return false,
                    }
                }
                if !deref_matched {
                    return false;
                }
                saw_matched_origin = true;
            }
            OpKind::Call {
                semantic: CallSemantic::Standard(SO::VecLen),
                args,
                ..
            } => {
                let Some(&arg0) = args.first() else {
                    return false;
                };
                let matches_ty = func
                    .ty(arg0)
                    .and_then(|t| value::pointee_of(table, t))
                    .is_some_and(|v| table.peeled(v) == peeled_vec);
                if matches_ty {
                    if let Some(recv) = recv_val {
                        if !same_vec_receiver(func, arg0, recv) {
                            return false;
                        }
                    }
                    saw_matched_origin = true;
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
    saw_matched_origin
}

/// Walks `root` + `path` and returns `(parent_ty, field_idx)` when `path` ends with `Proj::Field`.
fn place_trailing_field_parent(
    func: &Func,
    table: &TypeTable,
    root: &Root,
    path: &[Proj],
) -> Option<(TypeId, u32)> {
    let (Proj::Field { field, .. }, prefix) = path.split_last()? else {
        return None;
    };
    let mut cur = func.root_ty(*root)?;
    for proj in prefix {
        let peeled = table.peeled(cur);
        match proj {
            Proj::Deref => cur = value::pointee_of(table, peeled)?,
            Proj::Downcast { .. } => {}
            Proj::Field { ty, .. } => cur = *ty,
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                cur = match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
            }
            Proj::Subslice { .. } => return None,
        }
    }
    Some((cur, *field))
}

#[derive(Clone, Eq, PartialEq)]
enum VecPlaceStep {
    Field(u32),
    Downcast(u32),
    Index(ValueId),
    ConstIndex(u64, u64, bool),
}

#[derive(Clone, Eq, PartialEq)]
enum VecRootOrigin {
    Value(ValueId),
    Cell(mires_jir_ssa::repr::CellId),
}

#[derive(Clone, Eq, PartialEq)]
struct VecRecvOrigin {
    root: VecRootOrigin,
    steps: Vec<VecPlaceStep>,
}

fn push_place_steps(path: &[Proj], out: &mut Vec<VecPlaceStep>) -> bool {
    for proj in path {
        match *proj {
            Proj::Deref => {}
            Proj::Field { field, .. } => out.push(VecPlaceStep::Field(field)),
            Proj::Downcast { variant } => out.push(VecPlaceStep::Downcast(variant)),
            Proj::Index(idx) => out.push(VecPlaceStep::Index(idx)),
            Proj::ConstantIndex {
                offset,
                min_length,
                from_end,
            } => out.push(VecPlaceStep::ConstIndex(offset, min_length, from_end)),
            Proj::Subslice { .. } => return false,
        }
    }
    true
}

fn resolve_vec_receiver_with_tail(
    func: &Func,
    mut v: ValueId,
    mut tail_steps: Vec<VecPlaceStep>,
) -> Option<VecRecvOrigin> {
    for _ in 0..16 {
        let Some(op) = find_op_def(func, v) else {
            break;
        };
        let next = match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Deref(src)
            | OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype,
                v: src,
                ..
            } => Some(*src),
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let mut prefix = Vec::with_capacity(tail_steps.len() + 2);
                if let Some(var) = variant {
                    prefix.push(VecPlaceStep::Downcast(*var));
                }
                prefix.push(VecPlaceStep::Field(*field));
                prefix.extend(tail_steps);
                tail_steps = prefix;
                Some(*base)
            }
            OpKind::CellLoad(cell) => {
                return Some(VecRecvOrigin {
                    root: VecRootOrigin::Cell(*cell),
                    steps: tail_steps,
                });
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                let mut prefix = Vec::new();
                if !push_place_steps(path, &mut prefix) {
                    return None;
                }
                prefix.extend(tail_steps);
                tail_steps = prefix;
                match root {
                    Root::Value(src) => Some(*src),
                    Root::Cell(cell) => {
                        return Some(VecRecvOrigin {
                            root: VecRootOrigin::Cell(*cell),
                            steps: tail_steps,
                        });
                    }
                }
            }
            _ => None,
        };
        match next {
            Some(n) if n != v => v = n,
            _ => break,
        }
    }
    Some(VecRecvOrigin {
        root: VecRootOrigin::Value(v),
        steps: tail_steps,
    })
}

fn resolve_vec_receiver(func: &Func, v: ValueId) -> Option<VecRecvOrigin> {
    resolve_vec_receiver_with_tail(func, v, Vec::new())
}

fn same_vec_receiver(func: &Func, a: ValueId, b: ValueId) -> bool {
    matches!(
        (resolve_vec_receiver(func, a), resolve_vec_receiver(func, b)),
        (Some(oa), Some(ob)) if oa == ob
    )
}

fn same_vec_receiver_root_path(func: &Func, root: &Root, path: &[Proj], b: ValueId) -> bool {
    let mut steps = Vec::new();
    if !push_place_steps(path, &mut steps) {
        return false;
    }
    let origin = match root {
        Root::Value(v) => resolve_vec_receiver_with_tail(func, *v, steps),
        Root::Cell(c) => Some(VecRecvOrigin {
            root: VecRootOrigin::Cell(*c),
            steps,
        }),
    };
    matches!((origin, resolve_vec_receiver(func, b)), (Some(oa), Some(ob)) if oa == ob)
}

/// Whether `cap_val` (result of `NativeVecCapacity` or `VecCapacity` on `vec_ty`) is provably
/// consumed ONLY to populate `alloc::vec::into_iter::IntoIter<T, Global>.cap` or to compute a
/// Verifies that a bounded pure CFG subgraph rooted at `start_target` performs ONLY pure value
/// computation plus `NativeVecShrinkTo` calls on `peeled_vec`, and exits exclusively to
/// `join_target` with identical block-parameter arguments (the `if self.capacity() > bound {
/// mires_vec_shrink_to(self, ...); }` pattern in `Vec::shrink_to_fit` / `Vec::shrink_to`).
fn is_pure_shrink_subgraph(
    func: &Func,
    table: &TypeTable,
    start_target: &mires_jir_ssa::repr::BlockTarget,
    join_target: &mires_jir_ssa::repr::BlockTarget,
    peeled_vec: TypeId,
) -> bool {
    use mires_object::jir::semantic::StandardOperation as SO;

    if start_target.block == join_target.block || !start_target.args.is_empty() {
        return false;
    }
    let mut visited = BTreeSet::from([start_target.block]);
    let mut work = vec![start_target.block];
    let mut saw_shrink = false;

    while let Some(b_id) = work.pop() {
        if visited.len() > 8 {
            return false;
        }
        let Some(block) = func.blocks.get(b_id) else {
            return false;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Const(_)
                | OpKind::Field { .. }
                | OpKind::Deref(_)
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::BorrowView { .. }
                | OpKind::Aggregate { .. }
                | OpKind::CellLoad(_)
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Call {
                    semantic: CallSemantic::Standard(SO::NativeVecShrinkTo),
                    args,
                    ..
                } => {
                    let Some(v_ty) =
                        native_vec_call_vec_ty(func, table, op.result, SO::NativeVecShrinkTo, args)
                    else {
                        return false;
                    };
                    if table.peeled(v_ty) != peeled_vec {
                        return false;
                    }
                    saw_shrink = true;
                }
                _ => return false,
            }
        }
        let mut check_edge = |target: &mires_jir_ssa::repr::BlockTarget| -> bool {
            if target.block == join_target.block {
                return target.args == join_target.args;
            }
            if !target.args.is_empty() {
                return false;
            }
            if visited.insert(target.block) {
                work.push(target.block);
            }
            true
        };
        let term_ok = match &block.term {
            RTerm::Goto(t) => check_edge(t),
            RTerm::Switch { cases, default, .. } => {
                cases.iter().all(|c| check_edge(&c.target)) && check_edge(default)
            }
            _ => false,
        };
        if !term_ok {
            return false;
        }
    }
    saw_shrink
}

/// Returns `true` iff `cmp_val` (a comparison of `Vec::capacity()` against a bound) is used
/// exclusively as the scrutinee of a 2-way `Switch` whose shrink branch only executes
/// `NativeVecShrinkTo` on `peeled_vec` before rejoining the no-op branch.
fn is_shrink_only_cap_cmp(
    func: &Func,
    table: &TypeTable,
    cmp_val: Option<ValueId>,
    peeled_vec: TypeId,
) -> bool {
    let Some(root) = cmp_val else {
        return false;
    };
    let mut seen = BTreeSet::from([root]);
    let mut work = vec![root];
    let mut saw_switch = false;

    while let Some(v) = work.pop() {
        for block in &func.blocks {
            match &block.term {
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } if *scrut == v => {
                    if cases.len() != 1 {
                        return false;
                    }
                    let t_a = &cases[0].target;
                    let t_b = default;
                    if t_a.args.contains(&v) || t_b.args.contains(&v) {
                        return false;
                    }
                    let ok = is_pure_shrink_subgraph(func, table, t_a, t_b, peeled_vec)
                        || is_pure_shrink_subgraph(func, table, t_b, t_a, peeled_vec);
                    if !ok {
                        return false;
                    }
                    saw_switch = true;
                }
                term => {
                    let mut used = false;
                    term.for_each_use(|u| {
                        if u == v {
                            used = true;
                        }
                    });
                    if used {
                        return false;
                    }
                }
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Unary {
                        op: mires_object::jir::semantic::UnaryOp::Not,
                        v: src,
                        ..
                    } if *src == v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    _ => return false,
                }
            }
        }
    }
    saw_switch
}

/// Propagates `v` through `Goto` / non-scrutinee `Switch` block arguments into `seen`/`work`.
/// Returns `false` if `term` observes `v` in any other position (e.g. `Return`, `Switch`
/// scrutinee, `TailCall`, or an out-of-range block parameter).
fn propagate_block_arg_uses(
    func: &Func,
    term: &RTerm,
    v: ValueId,
    seen: &mut BTreeSet<ValueId>,
    work: &mut Vec<ValueId>,
) -> bool {
    let mut push_target = |block: RBlockId, args: &[ValueId]| -> bool {
        for (idx, &arg) in args.iter().enumerate() {
            if arg == v {
                let Some(&param) = func.blocks.get(block).and_then(|tb| tb.params.get(idx)) else {
                    return false;
                };
                if seen.insert(param) {
                    work.push(param);
                }
            }
        }
        true
    };
    match term {
        RTerm::Goto(target) => push_target(target.block, &target.args),
        RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } => {
            *scrut != v
                && cases
                    .iter()
                    .map(|c| &c.target)
                    .chain(std::iter::once(default))
                    .all(|t| push_target(t.block, &t.args))
        }
        other => {
            let mut used = false;
            other.for_each_use(|u| {
                if u == v {
                    used = true;
                }
            });
            !used
        }
    }
}

/// Returns `true` if `cap_val` (the return value of `NativeVecCapacity` or `VecCapacity` on
/// `vec_ty`) flows ONLY into initializing `alloc::vec::IntoIter<T>`'s `cap` field, into a
/// `TypedDealloc` layout, or into a `cap > bound` guard around `NativeVecShrinkTo`, never escaping
/// to user code.
///
/// Fails closed (`false`) on zero uses (preserving synthetic disqualifier tests), terminators,
/// arbitrary calls, comparisons, or writes outside `IntoIter.cap`.
fn is_into_iter_or_dealloc_only_cap(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    cap_val: Option<ValueId>,
    vec_ty: TypeId,
) -> bool {
    use mires_object::jir::semantic::{BinaryOp, StandardOperation as SO};

    let Some(root) = cap_val else {
        return false;
    };
    let Some((alloc_crate_id, elem_ty)) = vec_alloc_crate_and_elem(table, vec_ty) else {
        return false;
    };
    let peeled_vec = table.peeled(vec_ty);
    let mut escaped_cells: Option<BTreeSet<mires_jir_ssa::repr::CellId>> = None;
    let mut seen = BTreeSet::from([root]);
    let mut work = vec![root];
    let mut has_safe_terminal = false;

    while let Some(v) = work.pop() {
        if seen.len() > 64 {
            return false;
        }
        for block in &func.blocks {
            if !propagate_block_arg_uses(func, &block.term, v, &mut seen, &mut work) {
                return false;
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if *src == v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Mul | BinaryOp::Shl,
                        ..
                    } => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Gt | BinaryOp::Ge | BinaryOp::Lt | BinaryOp::Le,
                        l,
                        r,
                        ..
                    } if (*l == v) != (*r == v) => {
                        if !is_shrink_only_cap_cmp(func, table, op.result, peeled_vec) {
                            return false;
                        }
                        has_safe_terminal = true;
                    }
                    OpKind::Aggregate { ty, fields, .. } => {
                        if let Some((_, cap_idx)) = vec_into_iter_field_indices(
                            table,
                            interns,
                            *ty,
                            alloc_crate_id,
                            elem_ty,
                        ) {
                            let ok = fields
                                .iter()
                                .enumerate()
                                .all(|(idx, &f)| f != v || idx == cap_idx as usize);
                            if !ok {
                                return false;
                            }
                            has_safe_terminal = true;
                        } else if is_alloc_raw_vec_ty(table, *ty)
                            || (table.get(*ty).is_some_and(|d| d.js.transparent.is_some())
                                && fields.iter().filter(|&&f| f == v).count() == 1)
                        {
                            let Some(res) = op.result else {
                                return false;
                            };
                            if seen.insert(res) {
                                work.push(res);
                            }
                        } else {
                            return false;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue,
                        ..
                    } if *r == v
                        && (matches!(glue, DropGlue::None)
                            || func.ty(*r).is_some_and(|ty| is_alloc_raw_vec_ty(table, ty))) =>
                    {
                        if !matches!(glue, DropGlue::None) {
                            has_safe_terminal = true;
                        }
                    }
                    OpKind::SetField {
                        base,
                        field,
                        v: val,
                        ..
                    } if *val == v && *base != v => {
                        let Some(base_ty) = func.ty(*base) else {
                            return false;
                        };
                        let target_ty = value::pointee_of(table, base_ty).unwrap_or(base_ty);
                        if vec_into_iter_field_indices(
                            table,
                            interns,
                            target_ty,
                            alloc_crate_id,
                            elem_ty,
                        )
                        .is_some_and(|(_, cap_idx)| *field == cap_idx)
                        {
                            has_safe_terminal = true;
                        } else {
                            return false;
                        }
                    }
                    OpKind::CellStore { cell, v: val } if *val == v => {
                        let escaped =
                            escaped_cells.get_or_insert_with(|| func_escaping_cells(func));
                        if escaped.contains(cell) {
                            return false;
                        }
                        for b2 in &func.blocks {
                            for op2 in b2.all_ops() {
                                if matches!(op2.kind, OpKind::CellLoad(c) if c == *cell) {
                                    let Some(res) = op2.result else {
                                        return false;
                                    };
                                    if seen.insert(res) {
                                        work.push(res);
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Call {
                        semantic: CallSemantic::Standard(SO::TypedDealloc | SO::TypedDeallocRaw),
                        ..
                    } => {
                        has_safe_terminal = true;
                    }
                    OpKind::Call {
                        semantic: CallSemantic::Standard(SO::DropInPlace),
                        ..
                    } if func.ty(v).is_some_and(|ty| is_alloc_raw_vec_ty(table, ty)) => {
                        has_safe_terminal = true;
                    }
                    OpKind::Call { .. }
                        if op
                            .result
                            .and_then(|r| func.ty(r))
                            .is_some_and(|rty| is_alloc_raw_vec_ty(table, rty)) =>
                    {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    _ => return false,
                }
            }
        }
    }
    has_safe_terminal
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum MutPtrUseMode {
    Base,
    DropSlice,
    OffsetReadOnly,
    DropElem,
}

fn is_safe_elem_drop_call(_callee: &RCallee, semantic: &CallSemantic, _interns: &Interns) -> bool {
    use mires_object::jir::semantic::StandardOperation as SO;
    matches!(
        semantic,
        CallSemantic::Standard(
            SO::RcDrop
                | SO::BoxDrop
                | SO::VecDrop
                | SO::StringDrop
                | SO::BTreeMapDrop
                | SO::DropInPlace
        )
    )
}

fn enqueue_block_target_params(
    func: &Func,
    target: &mires_jir_ssa::repr::BlockTarget,
    v: ValueId,
    mode: MutPtrUseMode,
    seen: &mut BTreeSet<(ValueId, MutPtrUseMode)>,
    work: &mut Vec<(ValueId, MutPtrUseMode)>,
) -> bool {
    for (idx, &arg) in target.args.iter().enumerate() {
        if arg == v {
            let Some(&param) = func
                .blocks
                .get(target.block)
                .and_then(|b| b.params.get(idx))
            else {
                return false;
            };
            if seen.insert((param, mode)) {
                work.push((param, mode));
            }
        }
    }
    true
}

fn proj_path_uses_value_as_index(path: &[Proj], v: ValueId) -> bool {
    path.iter()
        .any(|p| matches!(p, Proj::Index(idx) if *idx == v))
}

/// Extracts the length operand when `kind` forms a raw slice from data pointer `v`
/// (`SliceView { ptr: v, len }` or `Intrinsic("aggregate_raw_ptr", [v, len])`).
fn mut_ptr_slice_len_operand(kind: &OpKind, interns: &Interns, v: ValueId) -> Option<ValueId> {
    match kind {
        OpKind::SliceView { ptr, len } if *ptr == v && *len != v => Some(*len),
        OpKind::Intrinsic { name, args, .. }
            if interns.str(*name) == Some("aggregate_raw_ptr")
                && matches!(args.as_slice(), [p, l] if *p == v && *l != v) =>
        {
            Some(args[1])
        }
        _ => None,
    }
}

struct MutPtrUseCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    recv_val: Option<ValueId>,
    vec_ty: TypeId,
    alloc_crate_id: u64,
    elem_ty: TypeId,
    peeled_elem: TypeId,
}

struct MutPtrUseState {
    escaped_cells: Option<BTreeSet<mires_jir_ssa::repr::CellId>>,
    seen: BTreeSet<(ValueId, MutPtrUseMode)>,
    work: Vec<(ValueId, MutPtrUseMode)>,
    /// Pointer-comparison `(l, r)` pairs provisionally accepted during worklist traversal and
    /// verified after convergence to both originate from THIS `NativeVecAsMutPtr` root (e.g.
    /// pointer-bumping drop loops `while cur != end`).
    same_root_cmps: Vec<(ValueId, ValueId)>,
    has_safe_terminal: bool,
}

impl MutPtrUseState {
    fn enqueue(&mut self, res: Option<ValueId>, mode: MutPtrUseMode) -> bool {
        let Some(res) = res else {
            return false;
        };
        if self.seen.insert((res, mode)) {
            self.work.push((res, mode));
        }
        true
    }
}

fn propagate_mut_ptr_term_uses(
    func: &Func,
    term: &mires_jir_ssa::repr::RTerm,
    v: ValueId,
    mode: MutPtrUseMode,
    state: &mut MutPtrUseState,
) -> bool {
    use mires_jir_ssa::repr::RTerm;

    match term {
        RTerm::Goto(target) => {
            enqueue_block_target_params(func, target, v, mode, &mut state.seen, &mut state.work)
        }
        RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } => {
            if *scrut == v {
                return false;
            }
            for case in cases {
                if !enqueue_block_target_params(
                    func,
                    &case.target,
                    v,
                    mode,
                    &mut state.seen,
                    &mut state.work,
                ) {
                    return false;
                }
            }
            enqueue_block_target_params(func, default, v, mode, &mut state.seen, &mut state.work)
        }
        RTerm::Invoke { normal, unwind, .. } => {
            enqueue_block_target_params(func, normal, v, mode, &mut state.seen, &mut state.work)
                && enqueue_block_target_params(
                    func,
                    unwind,
                    v,
                    mode,
                    &mut state.seen,
                    &mut state.work,
                )
        }
        RTerm::Return(Some(u)) | RTerm::Throw(Some(u)) if *u == v => false,
        RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => true,
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "single exhaustive OpKind x MutPtrUseMode audit for Vec::into_iter and Vec::drop pointer uses"
)]
fn check_mut_ptr_op_use(
    cx: &MutPtrUseCx<'_>,
    op: &mires_jir_ssa::repr::Op,
    v: ValueId,
    mode: MutPtrUseMode,
    state: &mut MutPtrUseState,
) -> bool {
    use mires_object::jir::semantic::{BinaryOp, StandardOperation as SO};

    match (mode, &op.kind) {
        (_, OpKind::Copy(src) | OpKind::Move(src)) if *src == v => state.enqueue(op.result, mode),
        (
            _,
            OpKind::Drop {
                root: Root::Value(r),
                glue: DropGlue::None,
                ..
            },
        ) if *r == v => true,
        (
            MutPtrUseMode::Base | MutPtrUseMode::OffsetReadOnly,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Transmute | CastKind::Subtype,
                from,
                to,
                v: src,
            },
        ) if *src == v => {
            peel_ptr_pointee(cx.table, *from) == Some(cx.peeled_elem)
                && peel_ptr_pointee(cx.table, *to) == Some(cx.peeled_elem)
                && state.enqueue(op.result, mode)
        }
        (
            MutPtrUseMode::DropSlice,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype,
                v: src,
                ..
            },
        ) if *src == v => state.enqueue(op.result, MutPtrUseMode::DropSlice),
        (
            MutPtrUseMode::DropElem,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                to,
                v: src,
                ..
            },
        ) if *src == v && value::pointee_of(cx.table, *to).is_some() => {
            state.enqueue(op.result, MutPtrUseMode::DropElem)
        }
        (
            MutPtrUseMode::DropSlice | MutPtrUseMode::DropElem,
            OpKind::Unary {
                op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
                v: p,
                ..
            },
        ) if *p == v => true,
        (MutPtrUseMode::Base, OpKind::Field { base, field: 0, .. }) if *base == v => {
            let Some(base_ty) = cx.func.ty(*base) else {
                return false;
            };
            let Some(res) = op.result else {
                return false;
            };
            let Some(res_ty) = cx.func.ty(res) else {
                return false;
            };
            if peel_ptr_pointee(cx.table, base_ty) != Some(cx.peeled_elem)
                || peel_ptr_pointee(cx.table, res_ty) != Some(cx.peeled_elem)
            {
                return false;
            }
            state.enqueue(Some(res), MutPtrUseMode::Base)
        }
        (MutPtrUseMode::Base, OpKind::Aggregate { ty, fields, .. }) => {
            if let Some((buf_idx, _)) = vec_into_iter_field_indices(
                cx.table,
                cx.interns,
                *ty,
                cx.alloc_crate_id,
                cx.elem_ty,
            ) {
                let ok = fields
                    .iter()
                    .enumerate()
                    .all(|(idx, &f)| f != v || idx == buf_idx as usize);
                if ok {
                    state.has_safe_terminal = true;
                }
                ok
            } else if peel_ptr_pointee(cx.table, *ty) == Some(cx.peeled_elem)
                && fields.iter().filter(|&&f| f == v).count() == 1
            {
                state.enqueue(op.result, MutPtrUseMode::Base)
            } else {
                false
            }
        }
        (
            MutPtrUseMode::Base,
            OpKind::SetField {
                base,
                field,
                v: val,
                ..
            },
        ) if *val == v && *base != v => {
            let Some(base_ty) = cx.func.ty(*base) else {
                return false;
            };
            let target_ty = value::pointee_of(cx.table, base_ty).unwrap_or(base_ty);
            if vec_into_iter_field_indices(
                cx.table,
                cx.interns,
                target_ty,
                cx.alloc_crate_id,
                cx.elem_ty,
            )
            .is_some_and(|(buf_idx, _)| *field == buf_idx)
            {
                state.has_safe_terminal = true;
                true
            } else {
                false
            }
        }
        (
            mode @ (MutPtrUseMode::Base
            | MutPtrUseMode::DropSlice
            | MutPtrUseMode::OffsetReadOnly
            | MutPtrUseMode::DropElem),
            OpKind::CellStore { cell, v: val },
        ) if *val == v => {
            let escaped = state
                .escaped_cells
                .get_or_insert_with(|| func_escaping_cells(cx.func));
            if escaped.contains(cell) {
                return false;
            }
            for b2 in &cx.func.blocks {
                for op2 in b2.all_ops() {
                    if matches!(op2.kind, OpKind::CellLoad(c) if c == *cell)
                        && !state.enqueue(op2.result, mode)
                    {
                        return false;
                    }
                }
            }
            true
        }
        (MutPtrUseMode::Base, kind) if mut_ptr_slice_len_operand(kind, cx.interns, v).is_some() => {
            let Some(len) = mut_ptr_slice_len_operand(kind, cx.interns, v) else {
                return false;
            };
            if !value_is_vec_len_of_receiver(
                cx.func,
                cx.table,
                cx.interns,
                len,
                cx.recv_val,
                cx.vec_ty,
            ) {
                return false;
            }
            state.enqueue(op.result, MutPtrUseMode::DropSlice)
        }
        (
            MutPtrUseMode::Base | MutPtrUseMode::OffsetReadOnly,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            },
        ) if *l == v && *r != v => state.enqueue(op.result, MutPtrUseMode::OffsetReadOnly),
        (
            MutPtrUseMode::Base | MutPtrUseMode::OffsetReadOnly,
            OpKind::Binary {
                op:
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge,
                l,
                r,
                ..
            },
        ) if *l == v || *r == v => {
            state.same_root_cmps.push((*l, *r));
            true
        }
        (
            _,
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                ..
            },
        ) if *r == v
            && path.first() == Some(&Proj::Deref)
            && !proj_path_uses_value_as_index(path, v) =>
        {
            let next_mode = if matches!(mode, MutPtrUseMode::DropSlice)
                && (path.len() == 1 || matches!(path.get(1), Some(Proj::Subslice { .. })))
            {
                MutPtrUseMode::DropSlice
            } else {
                MutPtrUseMode::DropElem
            };
            state.enqueue(op.result, next_mode)
        }
        (
            MutPtrUseMode::Base | MutPtrUseMode::OffsetReadOnly,
            OpKind::Intrinsic { name, args, .. },
        ) if matches!(cx.interns.str(*name), Some("offset" | "arith_offset"))
            && matches!(args.as_slice(), [p, n] if *p == v && *n != v) =>
        {
            state.enqueue(op.result, MutPtrUseMode::OffsetReadOnly)
        }
        (
            MutPtrUseMode::Base | MutPtrUseMode::OffsetReadOnly | MutPtrUseMode::DropElem,
            OpKind::Intrinsic { name, args, .. },
        ) if matches!(cx.interns.str(*name), Some("read" | "read_via_copy"))
            && args.as_slice() == [v] =>
        {
            state.has_safe_terminal = true;
            true
        }
        (
            MutPtrUseMode::Base | MutPtrUseMode::OffsetReadOnly | MutPtrUseMode::DropElem,
            OpKind::Deref(ptr),
        )
        | (
            MutPtrUseMode::OffsetReadOnly | MutPtrUseMode::DropElem,
            OpKind::Discriminant(ptr) | OpKind::Field { base: ptr, .. },
        ) if *ptr == v => {
            state.has_safe_terminal = true;
            true
        }
        (
            _,
            OpKind::Drop {
                root: Root::Value(r),
                path,
                ..
            },
        ) if *r == v
            && path.first() == Some(&Proj::Deref)
            && !proj_path_uses_value_as_index(path, v) =>
        {
            state.has_safe_terminal = true;
            true
        }
        (
            MutPtrUseMode::Base
            | MutPtrUseMode::DropSlice
            | MutPtrUseMode::OffsetReadOnly
            | MutPtrUseMode::DropElem,
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            },
        ) if args.as_slice() == [v] && is_safe_elem_drop_call(callee, semantic, cx.interns) => {
            state.has_safe_terminal = true;
            true
        }
        (
            MutPtrUseMode::Base,
            OpKind::Call {
                semantic: CallSemantic::Standard(SO::TypedDealloc | SO::TypedDeallocRaw),
                args,
                ..
            },
        ) if args.first() == Some(&v) => {
            state.has_safe_terminal = true;
            true
        }
        _ => false,
    }
}

/// Returns `true` if `ptr_val` (the return value of `NativeVecAsMutPtr` on `vec_ty`) is used
/// exclusively to initialize `alloc::vec::IntoIter<T>`'s `buf` field, to run `Vec::drop`'s
/// `drop_in_place(slice_from_raw_parts_mut(as_mut_ptr(), self.len))` / post-Phase-O inlined
/// element drop loops (reading element values/discriminants and dropping elements, never mutating
/// through raw pointers), or to deallocate the buffer via `TypedDealloc`/`TypedDeallocRaw`.
///
/// Fails closed (`false`) on zero uses, `StoreThrough`, `SetField` outside `IntoIter.buf`,
/// `PtrToInt`, pointer comparisons, escaping calls, or arbitrary `SliceView` lengths.
fn is_into_iter_or_drop_only_mut_ptr(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    ptr_val: Option<ValueId>,
    recv_val: Option<ValueId>,
    vec_ty: TypeId,
) -> bool {
    let Some(root) = ptr_val else {
        return false;
    };
    let Some((alloc_crate_id, elem_ty)) = vec_alloc_crate_and_elem(table, vec_ty) else {
        return false;
    };
    let cx = MutPtrUseCx {
        func,
        table,
        interns,
        recv_val,
        vec_ty,
        alloc_crate_id,
        elem_ty,
        peeled_elem: table.peeled(elem_ty),
    };
    let mut state = MutPtrUseState {
        escaped_cells: None,
        seen: BTreeSet::from([(root, MutPtrUseMode::Base)]),
        work: vec![(root, MutPtrUseMode::Base)],
        same_root_cmps: Vec::new(),
        has_safe_terminal: false,
    };

    while let Some((v, mode)) = state.work.pop() {
        for block in &func.blocks {
            if !propagate_mut_ptr_term_uses(func, &block.term, v, mode, &mut state) {
                return false;
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                if !check_mut_ptr_op_use(&cx, op, v, mode, &mut state) {
                    return false;
                }
            }
        }
    }
    let in_same_root = |val: ValueId| {
        state.seen.contains(&(val, MutPtrUseMode::Base))
            || state.seen.contains(&(val, MutPtrUseMode::OffsetReadOnly))
    };
    if state
        .same_root_cmps
        .iter()
        .any(|&(l, r)| !in_same_root(l) || !in_same_root(r))
    {
        return false;
    }
    state.has_safe_terminal
}

/// Whether `view_val` (result of an immutable `RawView`) is provably consumed ONLY by read-only
/// `OpKind::Deref` loads (through `Copy`/`Move`/`Cast(PtrToPtr|Subtype)` and no-op drops only,
/// never `StoreThrough`, `Call`, or terminators), so reading `(*self).len` via
/// `&raw const (*self).len` cannot mutate `Vec.len`.
fn is_read_only_deref_raw_view(func: &Func, view_val: Option<ValueId>) -> bool {
    let Some(root) = view_val else {
        return false;
    };
    let mut seen = BTreeSet::from([root]);
    let mut work = vec![root];
    let mut saw_deref = false;
    while let Some(v) = work.pop() {
        for block in &func.blocks {
            let mut term_uses = false;
            block.term.for_each_use(|u| {
                if u == v {
                    term_uses = true;
                }
            });
            if term_uses {
                return false;
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::Subtype,
                        v: src,
                        ..
                    } if *src == v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    } if *r == v => {}
                    OpKind::Deref(ptr) if *ptr == v => {
                        saw_deref = true;
                    }
                    _ => return false,
                }
            }
        }
    }
    saw_deref
}

/// Stronger variant of [`is_read_only_deref_raw_view`] proving that `view_val` (an immutable
/// `RawView` on `Vec.len`) has all uses strictly inside its defining block `def_block` and
/// reaches an unconditional same-block `OpKind::Deref` before any potentially throwing op —
/// matching `lower/js/place/borrow.rs`'s `elide_field_ptr` condition so `place/walk.rs` lowers
/// `Vec.len` to `.length` (never `FieldPtr(..., "len")`).
fn is_same_block_read_only_deref_raw_view(
    func: &Func,
    table: &TypeTable,
    def_block: RBlockId,
    view_val: Option<ValueId>,
) -> bool {
    let Some(root) = view_val else {
        return false;
    };
    let Some(seed_pt) = func
        .ty(root)
        .and_then(|ty| value::pointee_of(table, table.peeled(ty)))
        .map(|pt| table.peeled(pt))
    else {
        return false;
    };
    let Some(block) = func.blocks.get(def_block) else {
        return false;
    };
    let Some(def_op_idx) = block.plain_ops.iter().position(|o| o.result == Some(root)) else {
        return false;
    };

    let mut seen = BTreeSet::from([root]);
    let mut work = vec![root];
    let mut saw_deref = false;
    while let Some(v) = work.pop() {
        for (b_id, blk) in func.blocks.iter_enumerated() {
            let mut term_uses = false;
            blk.term.for_each_use(|u| {
                if u == v {
                    term_uses = true;
                }
            });
            if term_uses {
                return false;
            }
            for op in blk.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                if b_id != def_block {
                    return false;
                }
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if *src == v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: src,
                        to,
                        ..
                    } if *src == v => {
                        let Some(to_pt) = value::pointee_of(table, table.peeled(*to)) else {
                            return false;
                        };
                        if table.crosses_transparent_union(to_pt) || table.peeled(to_pt) != seed_pt
                        {
                            return false;
                        }
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    } if *r == v => {}
                    OpKind::Deref(ptr) if *ptr == v => {
                        saw_deref = true;
                    }
                    _ => return false,
                }
            }
        }
    }
    if !saw_deref {
        return false;
    }

    let mut aliases = BTreeSet::from([root]);
    for next_op in &block.plain_ops[def_op_idx + 1..] {
        match &next_op.kind {
            OpKind::Deref(p) if aliases.contains(p) => return true,
            OpKind::Copy(src) | OpKind::Move(src) if aliases.contains(src) => {
                if let Some(r) = next_op.result {
                    aliases.insert(r);
                }
            }
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PtrToPtr,
                v: src,
                ..
            } if aliases.contains(src) => {
                if let Some(r) = next_op.result {
                    aliases.insert(r);
                }
            }
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Const(_)
            | OpKind::Aggregate { .. }
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::CellLoad(_)
            | OpKind::CellAlloc(_)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                ..
            }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            _ => return false,
        }
    }
    false
}

/// Whether `cap_val` (read from `alloc::vec::into_iter::IntoIter<T, Global>.cap`) is provably
/// used ONLY for buffer deallocation (`RawVec` drop or `TypedDealloc`), NOT observed for capacity
/// preservation (such as `IntoIter::into_vecdeque`, `SpecFromIter`, or `in_place_collect`).
fn is_dealloc_only_into_iter_cap_read(
    func: &Func,
    table: &TypeTable,
    cap_val: Option<ValueId>,
) -> bool {
    use mires_object::jir::semantic::{BinaryOp, StandardOperation as SO};

    let Some(root) = cap_val else {
        return true;
    };
    let mut escaped_cells: Option<BTreeSet<mires_jir_ssa::repr::CellId>> = None;
    let mut seen = BTreeSet::from([root]);
    let mut work = vec![root];

    while let Some(v) = work.pop() {
        for block in &func.blocks {
            let mut term_uses = false;
            block.term.for_each_use(|u| {
                if u == v {
                    term_uses = true;
                }
            });
            if term_uses {
                return false;
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) if *src == v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Mul | BinaryOp::Shl,
                        ..
                    } => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Aggregate { ty, .. }
                        if is_alloc_raw_vec_ty(table, *ty)
                            || table.get(*ty).is_some_and(|d| d.js.transparent.is_some()) =>
                    {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(r),
                        ..
                    } if *r == v => {}
                    OpKind::CellStore { cell, v: val } if *val == v => {
                        let escaped =
                            escaped_cells.get_or_insert_with(|| func_escaping_cells(func));
                        if escaped.contains(cell) {
                            return false;
                        }
                        for b2 in &func.blocks {
                            for op2 in b2.all_ops() {
                                if matches!(op2.kind, OpKind::CellLoad(c) if c == *cell) {
                                    let Some(res) = op2.result else {
                                        return false;
                                    };
                                    if seen.insert(res) {
                                        work.push(res);
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Call {
                        semantic: CallSemantic::Standard(SO::TypedDealloc | SO::TypedDeallocRaw),
                        ..
                    } => {}
                    OpKind::Call {
                        semantic: CallSemantic::Standard(SO::DropInPlace),
                        ..
                    } => {}
                    OpKind::Call { .. }
                        if op
                            .result
                            .and_then(|r| func.ty(r))
                            .is_some_and(|rty| is_alloc_raw_vec_ty(table, rty)) =>
                    {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    _ => return false,
                }
            }
        }
    }
    true
}

fn native_vec_op_disqualifies_packed_or_smi(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    op_result: Option<ValueId>,
    std_op: mires_object::jir::semantic::StandardOperation,
    args: &[ValueId],
    peeled_vec: TypeId,
) -> bool {
    use mires_object::jir::semantic::StandardOperation as SO;

    match std_op {
        SO::NativeVecFromRawParts | SO::NativeVecGrowOne => true,
        SO::NativeVecCapacity => {
            !is_into_iter_or_dealloc_only_cap(func, table, interns, op_result, peeled_vec)
        }
        SO::NativeVecAsPtr | SO::NativeVecAsMutPtr => !is_into_iter_or_drop_only_mut_ptr(
            func,
            table,
            interns,
            op_result,
            args.first().copied(),
            peeled_vec,
        ),
        _ => false,
    }
}

fn disqualify_arr_vecs_for_into_iter_elem<'a>(
    table: &'a TypeTable,
    interns: &Interns,
    alloc_crate_id: u64,
    elem_ty: TypeId,
    cache: &mut EmbeddedArrVecCache<'a>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let key = TypeTableKey::of(table);
    let by_elem = cache.vecs_by_elem.entry(key).or_insert_with(|| {
        let mut map: HashMap<(u64, TypeId), Vec<TypeId>> = HashMap::new();
        for desc in table.iter() {
            if let Some(peeled_vec) = arr_global_vec_ty(table, interns, desc.id) {
                if let Some((cid, el)) = vec_alloc_crate_and_elem(table, peeled_vec) {
                    map.entry((cid, table.peeled(el)))
                        .or_default()
                        .push(peeled_vec);
                }
            }
        }
        map
    });
    if let Some(vecs) = by_elem.get(&(alloc_crate_id, table.peeled(elem_ty))) {
        disqualified.extend(vecs.iter().copied());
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
                                    if native_vec_op_disqualifies_packed_or_smi(
                                        func, table, interns, op.result, *std_op, args, peeled_vec,
                                    ) {
                                        disqualified.insert(peeled_vec);
                                    }
                                }
                            }
                        } else if let Some((vec_ty, _)) =
                            vec_method_intercept(func, table, interns, op.result, *std_op, args)
                        {
                            if let Some(peeled_vec) = arr_global_vec_ty(table, interns, vec_ty) {
                                candidates.insert(peeled_vec);
                            }
                        } else if *std_op == SO::VecCapacity {
                            if let Some(arg_ty) = args.first().and_then(|&a| func.ty(a)) {
                                if let Some(vec_ty) = value::pointee_of(table, arg_ty) {
                                    if let Some(peeled_vec) =
                                        arr_global_vec_ty(table, interns, vec_ty)
                                    {
                                        if !is_into_iter_or_dealloc_only_cap(
                                            func, table, interns, op.result, peeled_vec,
                                        ) {
                                            disqualified.insert(peeled_vec);
                                        }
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
                OpKind::Field { base, field, .. } => {
                    if let Some(base_ty) = func.ty(*base) {
                        let target_ty = value::pointee_of(table, base_ty).unwrap_or(base_ty);
                        if let Some((cid, elem_ty, _, cap_idx)) =
                            vec_into_iter_info(table, interns, target_ty)
                        {
                            if *field == cap_idx
                                && !is_dealloc_only_into_iter_cap_read(func, table, op.result)
                            {
                                disqualify_arr_vecs_for_into_iter_elem(
                                    table,
                                    interns,
                                    cid,
                                    elem_ty,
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
                    mutable,
                } => {
                    if *mutable {
                        record_place_arr_vec_field_crossings(
                            func,
                            table,
                            interns,
                            root,
                            path,
                            disqualified,
                        );
                    }
                    walk_place_fields(func, table, root, path, |cur, field| {
                        if let Some((cid, elem_ty, _, cap_idx)) =
                            vec_into_iter_info(table, interns, cur)
                        {
                            if field == cap_idx {
                                disqualify_arr_vecs_for_into_iter_elem(
                                    table,
                                    interns,
                                    cid,
                                    elem_ty,
                                    cache,
                                    disqualified,
                                );
                            }
                        }
                        ControlFlow::Continue(())
                    });
                }
                OpKind::RawView {
                    root,
                    path,
                    mutable,
                } => {
                    let read_only_len = !*mutable && is_read_only_deref_raw_view(func, op.result);
                    walk_place_fields(func, table, root, path, |cur, field| {
                        if is_direct_global_vec_ty(table, cur)
                            && (!read_only_len || !is_vec_len_field(table, interns, cur, field))
                        {
                            if let Some(vec_ty) = arr_global_vec_ty(table, interns, cur) {
                                disqualified.insert(vec_ty);
                            }
                        }
                        if let Some((cid, elem_ty, _, cap_idx)) =
                            vec_into_iter_info(table, interns, cur)
                        {
                            if field == cap_idx {
                                disqualify_arr_vecs_for_into_iter_elem(
                                    table,
                                    interns,
                                    cid,
                                    elem_ty,
                                    cache,
                                    disqualified,
                                );
                            }
                        }
                        ControlFlow::Continue(())
                    });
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

pub(super) fn vec_resize_is_ta_or_copy_prim(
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
        && (native_vec_ta_kind(table, interns, elem_ty).is_some()
            || is_trivial_copy_primitive_vec_elem(table, interns, elem_ty))
}

fn is_static_immutable_unit_enum_variant(
    table: &TypeTable,
    peeled_elem: TypeId,
    variant: VariantIdx,
) -> bool {
    let Some(v_desc) = table.variants(peeled_elem).get(variant.as_usize()) else {
        return false;
    };
    if v_desc.fields.iter().any(|f| !table.is_zst(f.ty)) {
        return false;
    }
    // Fail closed on `SentinelNiche` (which depends on `_boxes` tracking state unavailable here).
    match table.enum_repr(peeled_elem) {
        Some(EnumRepr::Specialized(
            SpecializedEnumRepr::NullNiche { none_variant, .. }
            | SpecializedEnumRepr::ZeroNicheU32 { none_variant, .. },
        )) => variant == none_variant,
        Some(EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(tu))) => tu
            .variant(variant)
            .is_some_and(|tv| tv.field_idx().is_none() && tv.tag == TypeofTag::Null),
        Some(EnumRepr::Specialized(SpecializedEnumRepr::TaggedInt(ti))) => ti
            .variant(variant)
            .is_some_and(|tv| tv.field_idx().is_none()),
        Some(
            EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true })
            | EnumRepr::Wire(WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true }),
        ) => true,
        _ => false,
    }
}

/// Static mirror of `native_vec.rs::is_const_immutable_vec_fill_val` with `tracked = true`
/// (independent of `_boxes` tracking state), proving `lower_native_vec_from_elem` is guaranteed
/// to intercept `VecFromElem` on `JsArray` storage.
fn is_static_const_immut_vec_fill_val(
    func: &Func,
    table: &TypeTable,
    mut val_v: ValueId,
    peeled_elem: TypeId,
) -> bool {
    for _ in 0..8 {
        let Some(def) = find_op_def(func, val_v) else {
            return false;
        };
        match &def.kind {
            OpKind::Copy(src) | OpKind::Move(src) => val_v = *src,
            OpKind::Const(ConstTree::Variant { variant, fields }) => {
                return fields.iter().all(|f| matches!(f, ConstTree::Unit))
                    && is_static_immutable_unit_enum_variant(table, peeled_elem, *variant);
            }
            OpKind::Aggregate {
                ty,
                variant,
                fields,
                ..
            } => {
                return table.peeled(*ty) == peeled_elem
                    && matches!(
                        table.get(peeled_elem).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Enum { .. },
                            ..
                        })
                    )
                    && fields
                        .iter()
                        .all(|&f| func.ty(f).is_some_and(|fty| table.is_zst(fty)))
                    && is_static_immutable_unit_enum_variant(
                        table,
                        peeled_elem,
                        VariantIdx(*variant),
                    );
            }
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                let Some(desc) = table.get(peeled_elem) else {
                    return false;
                };
                return match &desc.kind {
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Float(_)
                    | TypeKind::Integer {
                        width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                        ..
                    } => true,
                    TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    } => match table.enum_repr(peeled_elem) {
                        Some(EnumRepr::Specialized(
                            SpecializedEnumRepr::NullNiche { none_variant, .. }
                            | SpecializedEnumRepr::ZeroNicheU32 { none_variant, .. },
                        )) => {
                            *bits == 0
                                && table
                                    .variants(peeled_elem)
                                    .get(none_variant.as_usize())
                                    .is_some_and(|v| {
                                        v.fields.iter().all(|f| table.is_zst(f.ty))
                                            && v.logical_discr == 0
                                    })
                        }
                        Some(
                            EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true })
                            | EnumRepr::Wire(
                                WireEnumRepr::Number { .. } | WireEnumRepr::Tag { fieldless: true },
                            ),
                        ) => true,
                        _ => false,
                    },
                    _ => false,
                };
            }
            _ => return false,
        }
    }
    false
}

/// Reachability interception condition for a natively-lowered `Vec<T, Global>` method call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum VecMethodIntercept {
    /// Intercepted whenever `native_vec` is active (and the target `Vec` is not disqualified).
    NativeVec,
    /// Intercepted whenever BOTH `native_vec` and `native_string` are active (required for drop-free
    /// `Vec<String>` / structs containing `String` in `clear`/`truncate`/`insert`).
    NativeVecAndString,
}

/// Whether `elem` is an unpeeled built-in primitive (`bool`, `char`, integers, floats) whose
/// `Clone` impl is guaranteed trivial bitwise copy with zero side effects.
///
/// Soundness: inspects UNPEELED `elem_desc.kind` rather than `table.peeled(elem)` so single-field
/// transparent wrappers (`struct Wrap(u32)`) and user enums with custom `impl Clone` never bypass
/// `Clone::clone` (verified pure transparent wrappers must flow through `PureTransparentClone`).
pub fn is_trivial_copy_primitive_vec_elem(
    table: &TypeTable,
    interns: &Interns,
    elem: TypeId,
) -> bool {
    let Some(elem_desc) = table.get(elem) else {
        return false;
    };
    if elem_desc.layout.is_zst()
        || !elem_desc.layout.is_sized()
        || elem_desc.layout.needs_drop()
        || elem_desc.layout.has_own_drop()
        || elem_desc.js.is_indirect
        || elem_desc.js.needs_clone
        || elem_desc.js.crosses_transparent_union
        || elem_desc.boundary() != PinnedBoundary::None
        || elem_desc.boundary_kind() != BoundaryKind::None
        || elem_desc.candidate().is_special_repr()
        || is_unsafe_cell_descriptor(elem_desc, interns)
    {
        return false;
    }
    matches!(
        elem_desc.kind,
        TypeKind::Bool | TypeKind::Char | TypeKind::Float(_) | TypeKind::Integer { .. }
    )
}

/// Whether dropping `ty` can execute ONLY built-in `Global` container drops (`String`,
/// `Vec<T, Global>`, sized `Rc<T, Global>`, sized `Arc<T, Global>`, sized/`str`/`[Sized]`
/// `Box<T, Global>`) and structural field/variant drops (including recursive cycles through those
/// containers), with ZERO custom user `Drop::drop` impls, `dyn Trait` / unsized `Rc`/`Arc`
/// pointees, unions, or opaque types.
///
/// Allows `vec_method_intercept` to intercept `VecClear`/`VecTruncate` on recursive or
/// `Rc`/`Arc`/`Box`-bearing structs (without losing heap/repr reachability for arbitrary user
/// `impl Drop` types when a `Vec<UserDrop>` is `ManuallyDrop`ped or forgotten).
pub(crate) fn ty_drop_is_std_container_only(
    table: &TypeTable,
    ty: TypeId,
    native_string: bool,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut work = vec![ty];
    while let Some(cur) = work.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let Some(desc) = table.get(cur) else {
            return false;
        };
        if !desc.layout.needs_drop() {
            continue;
        }
        match desc.candidate() {
            RepresentationCandidate::String => {
                if !native_string {
                    return false;
                }
                continue;
            }
            RepresentationCandidate::Vec => {
                if desc.allocator() != AllocatorIdentity::Global {
                    return false;
                }
                let TypeKind::Adt { args, .. } = &desc.kind else {
                    return false;
                };
                let Some(&elem) = args.first() else {
                    return false;
                };
                work.push(elem);
                continue;
            }
            RepresentationCandidate::Rc | RepresentationCandidate::Arc => {
                if desc.allocator() != AllocatorIdentity::Global {
                    return false;
                }
                let TypeKind::Adt { args, .. } = &desc.kind else {
                    return false;
                };
                let Some(&inner) = args.first() else {
                    return false;
                };
                let Some(inner_desc) = table.get(inner) else {
                    return false;
                };
                if !inner_desc.layout.is_sized() {
                    return false;
                }
                work.push(inner);
                continue;
            }
            RepresentationCandidate::Box => {
                if desc.allocator() != AllocatorIdentity::Global {
                    return false;
                }
                let TypeKind::Adt { args, .. } = &desc.kind else {
                    return false;
                };
                let Some(&inner) = args.first() else {
                    return false;
                };
                let Some(inner_desc) = table.get(inner) else {
                    return false;
                };
                if inner_desc.layout.is_sized() {
                    work.push(inner);
                    continue;
                }
                match &inner_desc.kind {
                    TypeKind::Str => continue,
                    TypeKind::Slice(el) if table.get(*el).is_some_and(|d| d.layout.is_sized()) => {
                        work.push(*el);
                        continue;
                    }
                    _ => return false,
                }
            }
            _ => {}
        }
        if desc.layout.has_own_drop() {
            return false;
        }
        match &desc.kind {
            TypeKind::Tuple(elems) => {
                if elems.is_empty() {
                    return false;
                }
                work.extend(elems.iter().copied());
            }
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                work.push(*element);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if fields.is_empty() {
                    return false;
                }
                work.extend(fields.iter().map(|f| f.ty));
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } => {
                if variants.iter().all(|v| v.fields.is_empty()) {
                    return false;
                }
                for v in variants {
                    work.extend(v.fields.iter().map(|f| f.ty));
                }
            }
            TypeKind::Closure { upvars, .. } => {
                if upvars.is_empty() {
                    return false;
                }
                work.extend(upvars.iter().copied());
            }
            _ => return false,
        }
    }
    true
}

/// Walks `RcInner<T>` / `ArcInner<T>`'s offset-0 `strong` field through single-non-ZST-field
/// wrappers (`Cell<usize>`, `AtomicUsize`, `Atomic<usize>`, `UnsafeCell<usize>`) down to a
/// 32-bit unsigned integer leaf.
///
/// Static mirror of `lower/js/call/native_vec.rs::resolve_rc_inner_strong_path`.
fn resolve_rc_inner_strong_path(
    table: &TypeTable,
    interns: &Interns,
    inner_ty: TypeId,
) -> Option<Vec<String>> {
    let inner_peeled = table.peeled(inner_ty);
    if !table.is_indirect(inner_peeled) {
        return None;
    }
    let fields = table.struct_fields(inner_peeled)?;
    let strong_field = fields.iter().find(|f| {
        f.offset == 0
            && matches!(
                f.key,
                FieldKey::Name(id) if interns.str(id) == Some("strong")
            )
    })?;
    let mut path = vec!["strong".to_owned()];
    let mut cur = strong_field.ty;
    for _ in 0..4 {
        if table
            .get(cur)
            .is_none_or(|d| d.js.crosses_transparent_union)
        {
            return None;
        }
        let peeled = table.peeled(cur);
        let desc = table.get(peeled)?;
        if desc.js.crosses_transparent_union {
            return None;
        }
        match &desc.kind {
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            } => return Some(path),
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } if desc.js.is_indirect => {
                let mut non_zst = fields.iter().filter(|f| !table.is_zst(f.ty));
                let only = non_zst.next()?;
                if non_zst.next().is_some() || only.offset != 0 {
                    return None;
                }
                let key = value::key_name(interns, only.key)?;
                path.push(key);
                cur = only.ty;
            }
            _ => return None,
        }
    }
    None
}

/// Whether `elem_ty` (strictly unpeeled — never peeling user `#[repr(transparent)]` newtypes that
/// may carry a custom `impl Clone` or `impl Drop`) is a direct (`!is_indirect`) `Rc<T, Global>` /
/// `Arc<T, Global>` with sized payload `T`, or a `NullNiche` `Option<R>` thereof, whose peeled
/// raw pointer targets `RcInner<T>` / `ArcInner<T>` via `PointerForm::Slot` with a statically
/// known 32-bit unsigned `strong` counter path.
///
/// Static mirror of `lower/js/call/native_vec.rs::direct_global_rc_elem_meta`: guarantees that
/// `lower_native_vec_clone`, `lower_native_vec_extend_from_slice`, `lower_native_slice_to_vec`,
/// and `lower_native_vec_resize` intercept `Vec<elem_ty>` natively across ALL `Rc`/`Arc` lowering
/// modes (`rcfree`, `rc_counted` intrusive/boxed, and uncommitted standard `RcInner`/`ArcInner`).
fn is_direct_global_rc_or_opt_rc_vec_elem(
    table: &TypeTable,
    interns: &Interns,
    elem_ty: TypeId,
) -> bool {
    let Some(elem_desc) = table.get(elem_ty) else {
        return false;
    };
    if table.is_indirect(elem_ty)
        || table.is_indirect(table.peeled(elem_ty))
        || !elem_desc.layout.is_sized()
        || elem_desc.layout.is_zst()
        || elem_desc.boundary() != PinnedBoundary::None
        || elem_desc.js.crosses_transparent_union
    {
        return false;
    }
    let rc_ty = match elem_desc.candidate() {
        RepresentationCandidate::Rc | RepresentationCandidate::Arc => elem_ty,
        _ => {
            if elem_desc.boundary_kind() != BoundaryKind::Option || elem_desc.layout.has_own_drop()
            {
                return false;
            }
            let Some(EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
                none_variant,
                some_variant,
            })) = table.enum_repr(elem_ty)
            else {
                return false;
            };
            let TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            } = &elem_desc.kind
            else {
                return false;
            };
            let (Some(none_v), Some(some_v)) =
                (variants.get(none_variant), variants.get(some_variant))
            else {
                return false;
            };
            if !none_v.fields.is_empty() || some_v.fields.len() != 1 {
                return false;
            }
            let Some(payload) = some_v.fields.iter().next() else {
                return false;
            };
            payload.ty
        }
    };
    let Some(rc_desc) = table.get(rc_ty) else {
        return false;
    };
    if !matches!(
        rc_desc.candidate(),
        RepresentationCandidate::Rc | RepresentationCandidate::Arc
    ) || rc_desc.allocator() != AllocatorIdentity::Global
        || rc_desc.boundary() != PinnedBoundary::None
        || rc_desc.boundary_kind() != BoundaryKind::None
        || rc_desc.js.is_indirect
        || rc_desc.js.needs_clone
        || rc_desc.js.crosses_transparent_union
        || !rc_desc.layout.is_sized()
        || rc_desc.layout.is_zst()
    {
        return false;
    }
    let TypeKind::Adt { args, .. } = &rc_desc.kind else {
        return false;
    };
    let Some(&payload_ty) = args.first() else {
        return false;
    };
    if !table.get(payload_ty).is_some_and(|d| d.layout.is_sized()) {
        return false;
    }
    let peeled_rc = table.peeled(rc_ty);
    if table.pointer_form(peeled_rc) != Some(PointerForm::Slot) {
        return false;
    }
    let Some(TypeKind::RawPointer {
        pointee: inner_ty, ..
    }) = table.get(peeled_rc).map(|d| &d.kind)
    else {
        return false;
    };
    resolve_rc_inner_strong_path(table, interns, *inner_ty).is_some()
}

fn vec_drop_intercept_guard(table: &TypeTable, elem_ty: TypeId) -> Option<VecMethodIntercept> {
    if !ty_effectively_needs_drop(table, elem_ty, false, true)
        || ty_drop_is_std_container_only(table, elem_ty, false)
    {
        Some(VecMethodIntercept::NativeVec)
    } else if !ty_effectively_needs_drop(table, elem_ty, true, true)
        || ty_drop_is_std_container_only(table, elem_ty, true)
    {
        Some(VecMethodIntercept::NativeVecAndString)
    } else {
        None
    }
}

/// Classifies whether a `StandardOperation` call on `Vec<T, Global>` (or `[T]::to_vec`) is
/// lowered natively at the call site without invoking its Rust `alloc::vec::Vec` fallback body.
///
/// Returns `Some((peeled_vec_ty, guard))` when natively intercepted.
pub(crate) fn vec_method_intercept(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    op_result: Option<ValueId>,
    std_op: mires_object::jir::semantic::StandardOperation,
    args: &[ValueId],
) -> Option<(TypeId, VecMethodIntercept)> {
    use mires_object::jir::semantic::StandardOperation as SO;

    match std_op {
        SO::VecLen | SO::VecIsEmpty | SO::VecShrinkToFit => {
            if args.len() != 1 {
                return None;
            }
            let vec_ty = value::pointee_of(table, func.ty(args[0])?)?;
            let _elem_ty = global_vec_elem_ty(table, vec_ty)?;
            Some((table.peeled(vec_ty), VecMethodIntercept::NativeVec))
        }
        SO::VecResize => {
            if args.len() != 3 {
                return None;
            }
            let vec_ty = value::pointee_of(table, func.ty(args[0])?)?;
            if vec_resize_is_ta_or_copy_prim(func, table, interns, args) {
                return Some((table.peeled(vec_ty), VecMethodIntercept::NativeVec));
            }
            let elem_ty = global_vec_elem_ty(table, vec_ty)?;
            if table.get(elem_ty).is_none_or(|d| d.layout.is_zst()) {
                return None;
            }
            let peeled_elem = table.peeled(elem_ty);
            let fill_ok = is_direct_global_rc_or_opt_rc_vec_elem(table, interns, elem_ty)
                || (func
                    .ty(args[2])
                    .is_some_and(|t| table.peeled(t) == peeled_elem)
                    && is_static_const_immut_vec_fill_val(func, table, args[2], peeled_elem));
            if !fill_ok {
                return None;
            }
            let guard = vec_drop_intercept_guard(table, elem_ty)?;
            Some((table.peeled(vec_ty), guard))
        }
        SO::VecFromElem => {
            let elem_v = match args {
                [e, _n] => *e,
                [e, _n, alloc] if func.ty(*alloc).is_some_and(|ty| table.is_zst(ty)) => *e,
                _ => return None,
            };
            let vec_ty = func.ty(op_result?)?;
            let elem_ty = global_vec_elem_ty(table, vec_ty)?;
            let peeled_elem = table.peeled(elem_ty);
            if table.peeled(func.ty(elem_v)?) != peeled_elem {
                return None;
            }
            // `Utf16Str` returns `Ok(None)` from `lower_native_vec_from_elem`; never drop fallback
            // for `Vec<u16>`.
            if crate::analysis::utf16_str::is_u16_ty(table, elem_ty) {
                return None;
            }
            let elem_desc = table.get(elem_ty)?;
            let guaranteed = if elem_desc.layout.is_zst() {
                !elem_desc.layout.needs_drop()
            } else {
                native_vec_ta_kind(table, interns, elem_ty).is_some()
                    || is_trivial_copy_primitive_vec_elem(table, interns, elem_ty)
                    || is_static_const_immut_vec_fill_val(func, table, elem_v, peeled_elem)
            };
            guaranteed.then_some((table.peeled(vec_ty), VecMethodIntercept::NativeVec))
        }
        SO::VecClear | SO::VecTruncate => {
            let expected_args = if std_op == SO::VecClear { 1 } else { 2 };
            if args.len() != expected_args {
                return None;
            }
            let vec_ty = value::pointee_of(table, func.ty(args[0])?)?;
            let elem_ty = global_vec_elem_ty(table, vec_ty)?;
            Some((
                table.peeled(vec_ty),
                vec_drop_intercept_guard(table, elem_ty)?,
            ))
        }
        SO::VecInsert => {
            if args.len() != 3 {
                return None;
            }
            let vec_ty = value::pointee_of(table, func.ty(args[0])?)?;
            let elem_ty = global_vec_elem_ty(table, vec_ty)?;
            Some((
                table.peeled(vec_ty),
                vec_drop_intercept_guard(table, elem_ty)?,
            ))
        }
        SO::VecRemove | SO::VecSwapRemove | SO::VecSplitOff => {
            if args.len() != 2 {
                return None;
            }
            let vec_ty = value::pointee_of(table, func.ty(args[0])?)?;
            let _elem_ty = global_vec_elem_ty(table, vec_ty)?;
            Some((table.peeled(vec_ty), VecMethodIntercept::NativeVec))
        }
        SO::VecAppend => {
            if args.len() != 2 {
                return None;
            }
            let dst_vec_ty = value::pointee_of(table, func.ty(args[0])?)?;
            let src_vec_ty = value::pointee_of(table, func.ty(args[1])?)?;
            let dst_peeled = table.peeled(dst_vec_ty);
            if dst_peeled != table.peeled(src_vec_ty) {
                return None;
            }
            let elem_ty = global_vec_elem_ty(table, dst_vec_ty)?;
            // `Utf16Str` returns `Ok(None)` from `lower_native_vec_method_call`; never drop
            // fallback for `Vec<u16>`.
            if crate::analysis::utf16_str::is_u16_ty(table, elem_ty) {
                return None;
            }
            Some((dst_peeled, VecMethodIntercept::NativeVec))
        }
        SO::VecExtendFromSlice => {
            if args.len() != 2 {
                return None;
            }
            let vec_ty = value::pointee_of(table, func.ty(args[0])?)?;
            let elem_ty = global_vec_elem_ty(table, vec_ty)?;
            if !is_trivial_copy_primitive_vec_elem(table, interns, elem_ty)
                && !is_direct_global_rc_or_opt_rc_vec_elem(table, interns, elem_ty)
            {
                return None;
            }
            let slice_arg_ty = func.ty(args[1])?;
            let slice_pt = table.peeled(value::pointee_of(table, slice_arg_ty)?);
            match table.get(slice_pt).map(|d| &d.kind) {
                Some(TypeKind::Slice(s_elem)) if table.peeled(*s_elem) == table.peeled(elem_ty) => {
                    Some((table.peeled(vec_ty), VecMethodIntercept::NativeVec))
                }
                _ => None,
            }
        }
        SO::VecClone => {
            if args.len() != 1 {
                return None;
            }
            let vec_ty = value::pointee_of(table, func.ty(args[0])?)?;
            let elem_ty = global_vec_elem_ty(table, vec_ty)?;
            if !is_trivial_copy_primitive_vec_elem(table, interns, elem_ty)
                && !is_direct_global_rc_or_opt_rc_vec_elem(table, interns, elem_ty)
            {
                return None;
            }
            Some((table.peeled(vec_ty), VecMethodIntercept::NativeVec))
        }
        SO::SliceToVec => {
            if args.len() != 1 {
                return None;
            }
            let vec_ty = func.ty(op_result?)?;
            let elem_ty = global_vec_elem_ty(table, vec_ty)?;
            if !is_trivial_copy_primitive_vec_elem(table, interns, elem_ty)
                && !is_direct_global_rc_or_opt_rc_vec_elem(table, interns, elem_ty)
            {
                return None;
            }
            let slice_arg_ty = func.ty(args[0])?;
            let slice_pt = table.peeled(value::pointee_of(table, slice_arg_ty)?);
            match table.get(slice_pt).map(|d| &d.kind) {
                Some(TypeKind::Slice(s_elem)) if table.peeled(*s_elem) == table.peeled(elem_ty) => {
                    Some((table.peeled(vec_ty), VecMethodIntercept::NativeVec))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Returns `Some(peeled_vec_ty)` iff `ty` is `Vec<i32, Global>` or `Vec<u32, Global>` (or a
/// transparent newtype thereof) with a pure 32-bit integer element and no pinned/boundary
/// annotations, making it eligible for the `PACKED_SMI` JS `Array` representation when stored
/// inside a recursive or `Rc`/`Arc`-shared ADT and cloned via `Vec::clone` / `[T]::to_vec`.
pub(super) fn smi_i32_u32_vec_ty(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<TypeId> {
    let peeled = table.peeled(ty);
    let vec_desc = table.get(peeled)?;
    if vec_desc.boundary() != PinnedBoundary::None
        || !matches!(
            vec_desc.boundary_kind(),
            BoundaryKind::None | BoundaryKind::Vec
        )
        || vec_desc.js.crosses_transparent_union
    {
        return None;
    }
    let elem = global_vec_elem_ty(table, peeled)?;
    let (kind, bytes) = peeled_typed_array_kind(table, interns, elem)?;
    if bytes != 4 || (kind != 4 && kind != 5) {
        return None;
    }
    let elem_leaf = table.peeled(elem);
    match table.get(elem_leaf).map(|d| &d.kind) {
        Some(TypeKind::Integer {
            width: IntWidth::W32,
            ..
        }) => Some(peeled),
        _ => None,
    }
}

/// Memoizes [`collect_embedded_smi_vecs`] per `(TypeTableKey<'a>, TypeId)` across functions in a
/// single immutable scan.
#[derive(Default)]
pub(super) struct EmbeddedSmiVecCache<'a> {
    entries: HashMap<(TypeTableKey<'a>, TypeId), Vec<TypeId>>,
    /// Lazy index mapping `(alloc_crate_id, peeled_elem_ty)` -> matching `smi_i32_u32_vec_ty`s in
    /// `table`, populated only when a function reads `IntoIter.cap` outside deallocation.
    vecs_by_elem: HashMap<TypeTableKey<'a>, HashMap<(u64, TypeId), Vec<TypeId>>>,
}

fn disqualify_smi_vecs_for_into_iter_elem<'a>(
    table: &'a TypeTable,
    interns: &Interns,
    alloc_crate_id: u64,
    elem_ty: TypeId,
    cache: &mut EmbeddedSmiVecCache<'a>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let key = TypeTableKey::of(table);
    let by_elem = cache.vecs_by_elem.entry(key).or_insert_with(|| {
        let mut map: HashMap<(u64, TypeId), Vec<TypeId>> = HashMap::new();
        for desc in table.iter() {
            if let Some(peeled_vec) = smi_i32_u32_vec_ty(table, interns, desc.id) {
                if let Some((cid, el)) = vec_alloc_crate_and_elem(table, peeled_vec) {
                    map.entry((cid, table.peeled(el)))
                        .or_default()
                        .push(peeled_vec);
                }
            }
        }
        map
    });
    if let Some(vecs) = by_elem.get(&(alloc_crate_id, table.peeled(elem_ty))) {
        disqualified.extend(vecs.iter().copied());
    }
}

fn record_place_smi_vec_and_into_iter_cap<'a>(
    func: &Func,
    table: &'a TypeTable,
    interns: &Interns,
    place: (&Root, &[Proj], bool),
    cache: &mut EmbeddedSmiVecCache<'a>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let (root, path, disqualify_vec_field) = place;
    walk_place_fields(func, table, root, path, |cur, field| {
        if disqualify_vec_field && is_direct_global_vec_ty(table, cur) {
            if let Some(vec_ty) = smi_i32_u32_vec_ty(table, interns, cur) {
                disqualified.insert(vec_ty);
            }
        }
        if let Some((cid, elem_ty, _, cap_idx)) = vec_into_iter_info(table, interns, cur) {
            if field == cap_idx {
                disqualify_smi_vecs_for_into_iter_elem(
                    table,
                    interns,
                    cid,
                    elem_ty,
                    cache,
                    disqualified,
                );
            }
        }
        ControlFlow::Continue(())
    });
}

pub(super) fn collect_embedded_smi_vecs(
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
            if let Some(vec_ty) = smi_i32_u32_vec_ty(table, interns, cur) {
                out.insert(vec_ty);
            }
        },
    );
}

pub(super) fn collect_embedded_smi_vecs_cached<'a>(
    table: &'a TypeTable,
    interns: &Interns,
    ty: TypeId,
    cache: &mut EmbeddedSmiVecCache<'a>,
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
                if let Some(vec_ty) = smi_i32_u32_vec_ty(table, interns, cur) {
                    local.insert(vec_ty);
                }
            },
        );
        local.into_iter().collect()
    });
    out.extend(found.iter().copied());
}

fn collect_const_smi_vecs<'a>(
    table: &'a TypeTable,
    interns: &Interns,
    tree: &ConstTree,
    ty: TypeId,
    cache: &mut EmbeddedSmiVecCache<'a>,
    out: &mut BTreeSet<TypeId>,
    depth: usize,
) {
    if depth >= 32 {
        collect_embedded_smi_vecs_cached(table, interns, ty, cache, out);
        return;
    }
    if let Some(vec_ty) = smi_i32_u32_vec_ty(table, interns, ty) {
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
                    collect_const_smi_vecs(table, interns, f, fd.ty, cache, out, depth + 1);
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
                    collect_const_smi_vecs(table, interns, f, fd.ty, cache, out, depth + 1);
                }
            }
            Some(TypeKind::Tuple(elems)) if fields.len() == elems.len() => {
                for (f, &et) in fields.iter().zip(elems) {
                    collect_const_smi_vecs(table, interns, f, et, cache, out, depth + 1);
                }
            }
            Some(TypeKind::Array { element, .. }) => {
                for f in fields {
                    collect_const_smi_vecs(table, interns, f, *element, cache, out, depth + 1);
                }
            }
            _ => collect_embedded_smi_vecs_cached(table, interns, ty, cache, out),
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
                    collect_const_smi_vecs(table, interns, f, fd.ty, cache, out, depth + 1);
                }
            }
            _ => collect_embedded_smi_vecs_cached(table, interns, ty, cache, out),
        },
        ConstTree::Reference(inner) => match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
                collect_const_smi_vecs(table, interns, inner, *pointee, cache, out, depth + 1);
            }
            _ => collect_embedded_smi_vecs_cached(table, interns, ty, cache, out),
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
                    collect_const_smi_vecs(table, interns, f, el, cache, out, depth + 1);
                }
            } else {
                collect_embedded_smi_vecs_cached(table, interns, ty, cache, out);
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
                        collect_const_smi_vecs(table, interns, f, *pointee, cache, out, depth + 1);
                    }
                }
                _ => collect_embedded_smi_vecs_cached(table, interns, ty, cache, out),
            }
        }
        ConstTree::Dyn { concrete, .. } => {
            collect_embedded_smi_vecs_cached(table, interns, *concrete, cache, out);
        }
        ConstTree::Global { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. } => {
            collect_embedded_smi_vecs_cached(table, interns, ty, cache, out);
        }
    }
}

/// Identifies `Vec<i32, Global>` / `Vec<u32, Global>` (and transparent 32-bit integer newtype)
/// types stored by value as dynamic sub-collections inside:
/// 1. An `Rc<T>` / `Arc<T>` shared-ownership wrapper (directly or transitively by value), OR
/// 2. A recursive user ADT (`struct`/`enum` whose field graph reaches its own `DefinitionId`
///    through pointers/containers, e.g., persistent trees/lists/chunks), OR
/// 3. A map container value (`HashMap<K, V>` / `BTreeMap<K, V>` value type `args[1]`, e.g.,
///    `HashMap<usize, Vec<usize>>` per-bucket index lists), OR
/// 4. An outer `Vec<E>` element (`args[0]`, e.g., `Vec<Vec<usize>>` or `Vec<(Term, Vec<FieldId>)>`).
///
/// Bulk top-level or bulk-filled (`vec![x; n]` / `resize`) numeric `Vec<i32>` / `Vec<u32>`
/// containers are excluded or disqualified during scanning and stay on `Int32Array` / `Uint32Array`.
pub(super) fn collect_adt_contained_smi_vecs(
    table: &TypeTable,
    interns: &Interns,
    out: &mut BTreeSet<TypeId>,
) {
    let mut has_any_smi_vec = false;
    for desc in table.iter() {
        if smi_i32_u32_vec_ty(table, interns, desc.id).is_some() {
            has_any_smi_vec = true;
            break;
        }
    }
    if !has_any_smi_vec {
        return;
    }

    let mut recursive_cache: HashMap<mires_object::jir::semantic::DefinitionId, bool> =
        HashMap::new();

    for desc in table.iter() {
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        ) {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                if let Some(&inner) = args.first() {
                    table.visit_types(
                        inner,
                        mires_object::jir::types::TypeWalk::ByValue,
                        &mut |cur| {
                            if let Some(vec_ty) = smi_i32_u32_vec_ty(table, interns, cur) {
                                out.insert(vec_ty);
                            }
                        },
                    );
                }
            }
            continue;
        }
        if matches!(
            desc.boundary_kind(),
            BoundaryKind::StdHashMap | BoundaryKind::HostHashMap | BoundaryKind::BTreeMap
        ) || desc.candidate() == RepresentationCandidate::BTreeMap
        {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                if let Some(&val_ty) = args.get(1) {
                    table.visit_types(
                        val_ty,
                        mires_object::jir::types::TypeWalk::ByValue,
                        &mut |cur| {
                            if let Some(vec_ty) = smi_i32_u32_vec_ty(table, interns, cur) {
                                out.insert(vec_ty);
                            }
                        },
                    );
                }
            }
            continue;
        }
        if desc.candidate() == RepresentationCandidate::Vec {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                if let Some(&elem_ty) = args.first() {
                    table.visit_types(
                        elem_ty,
                        mires_object::jir::types::TypeWalk::ByValue,
                        &mut |cur| {
                            if let Some(vec_ty) = smi_i32_u32_vec_ty(table, interns, cur) {
                                out.insert(vec_ty);
                            }
                        },
                    );
                }
            }
            continue;
        }

        if desc.candidate().is_special_repr() {
            continue;
        }
        let TypeKind::Adt { def, kind, .. } = &desc.kind else {
            continue;
        };
        if !matches!(kind, AdtKind::Struct { .. } | AdtKind::Enum { .. }) {
            continue;
        }
        let mut embedded_vecs = Vec::new();
        table.visit_types(
            desc.id,
            mires_object::jir::types::TypeWalk::ByValue,
            &mut |cur| {
                if let Some(vec_ty) = smi_i32_u32_vec_ty(table, interns, cur) {
                    embedded_vecs.push(vec_ty);
                }
            },
        );
        if embedded_vecs.is_empty() {
            continue;
        }
        let is_rec = *recursive_cache
            .entry(*def)
            .or_insert_with(|| adt_reaches_own_def_through_pointers(table, desc.id, *def));
        if is_rec {
            out.extend(embedded_vecs);
        }
    }
}

fn adt_reaches_own_def_through_pointers(
    table: &TypeTable,
    root_ty: TypeId,
    target_def: mires_object::jir::semantic::DefinitionId,
) -> bool {
    let Some(desc) = table.get(root_ty) else {
        return false;
    };
    let mut stack = Vec::new();
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            for f in fields {
                stack.push(f.ty);
            }
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            for v in variants {
                for f in &v.fields {
                    stack.push(f.ty);
                }
            }
        }
        _ => return false,
    }
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let Some(cur_desc) = table.get(cur) else {
            continue;
        };
        match &cur_desc.kind {
            TypeKind::Adt {
                def, args, kind, ..
            } => {
                if *def == target_def {
                    return true;
                }
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        for f in fields {
                            stack.push(f.ty);
                        }
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            for f in &v.fields {
                                stack.push(f.ty);
                            }
                        }
                    }
                    AdtKind::Opaque => {}
                }
            }
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                stack.push(*pointee);
            }
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                stack.push(*element);
            }
            TypeKind::Tuple(elems) => {
                stack.extend(elems.iter().copied());
            }
            TypeKind::Closure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            _ => {}
        }
    }
    false
}

/// Scans a reachable JIR function for stack/worklist usage (`push` + `pop` without bulk numeric
/// allocation via `VecFromElem` / `NativeVecFromElemZeroed` / `VecResize`) of `Vec<i32 | u32 |
/// Newtype(i32|u32), Global>` so short-lived local worklist stacks can promote to dense SMI /
/// bare JS `Array`s without requiring `Rc`/recursive-ADT containment + `Vec::clone`.
pub(super) fn scan_func_for_smi_stack_vecs(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    pushed: &mut BTreeSet<TypeId>,
    popped: &mut BTreeSet<TypeId>,
    bulk: &mut BTreeSet<TypeId>,
) {
    use mires_object::jir::semantic::StandardOperation as SO;

    for b_id in reachable_blocks(func, table) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        for op in block.all_ops() {
            let OpKind::Call {
                args,
                semantic: CallSemantic::Standard(std_op),
                ..
            } = &op.kind
            else {
                continue;
            };
            let target_vec = match std_op {
                SO::NativeVecPush | SO::NativeVecPushMut | SO::NativeVecPop | SO::VecResize => args
                    .first()
                    .and_then(|&a| func.ty(a))
                    .and_then(|ty| value::pointee_of(table, ty)),
                SO::NativeVecFromElemZeroed | SO::VecFromElem => op.result.and_then(|r| func.ty(r)),
                _ => None,
            };
            let Some(peeled_vec) = target_vec.and_then(|vt| smi_i32_u32_vec_ty(table, interns, vt))
            else {
                continue;
            };
            match std_op {
                SO::NativeVecPush | SO::NativeVecPushMut => {
                    pushed.insert(peeled_vec);
                }
                SO::NativeVecPop => {
                    popped.insert(peeled_vec);
                }
                SO::NativeVecFromElemZeroed | SO::VecFromElem | SO::VecResize => {
                    bulk.insert(peeled_vec);
                }
                _ => {}
            }
        }
    }
}

/// Scans a reachable JIR function for `Vec<i32, Global>` / `Vec<u32, Global>` clone usage and
/// disqualifying operations (raw pointers, capacity observation, host/export/FFI boundaries,
/// transmutes, constants, direct field writes).
#[expect(
    clippy::too_many_lines,
    reason = "single exhaustive op audit matching all SMI-array Vec layout consumers"
)]
pub(super) fn scan_func_for_smi_arr_vecs_cached<'a>(
    item: &LinkItem,
    func: &Func,
    table: &'a TypeTable,
    interns: &Interns,
    cloned: &mut BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
    cache: &mut EmbeddedSmiVecCache<'a>,
) {
    use mires_object::jir::semantic::StandardOperation as SO;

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
            collect_embedded_smi_vecs_cached(table, interns, arg, cache, disqualified);
        }
        collect_embedded_smi_vecs_cached(table, interns, func.sig.result, cache, disqualified);
    }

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
                                if let Some(peeled_vec) = smi_i32_u32_vec_ty(table, interns, vec_ty)
                                {
                                    if native_vec_op_disqualifies_packed_or_smi(
                                        func, table, interns, op.result, *std_op, args, peeled_vec,
                                    ) || *std_op == SO::NativeVecFromElemZeroed
                                    {
                                        disqualified.insert(peeled_vec);
                                    } else if matches!(
                                        std_op,
                                        SO::NativeVecPush | SO::NativeVecPushMut
                                    ) {
                                        cloned.insert(peeled_vec);
                                    }
                                }
                            }
                        } else if matches!(std_op, SO::VecClone | SO::SliceToVec) {
                            if let Some((vec_ty, _)) =
                                vec_method_intercept(func, table, interns, op.result, *std_op, args)
                            {
                                if let Some(peeled_vec) = smi_i32_u32_vec_ty(table, interns, vec_ty)
                                {
                                    cloned.insert(peeled_vec);
                                }
                            }
                        } else if matches!(
                            std_op,
                            SO::VecInsert | SO::VecRemove | SO::VecSwapRemove
                        ) {
                            if let Some(arg_ty) = args.first().and_then(|&a| func.ty(a)) {
                                if let Some(vec_ty) = value::pointee_of(table, arg_ty) {
                                    if let Some(peeled_vec) =
                                        smi_i32_u32_vec_ty(table, interns, vec_ty)
                                    {
                                        cloned.insert(peeled_vec);
                                    }
                                }
                            }
                        } else if *std_op == SO::VecFromElem {
                            if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                                if let Some(peeled_vec) = smi_i32_u32_vec_ty(table, interns, res_ty)
                                {
                                    disqualified.insert(peeled_vec);
                                }
                            }
                        } else if *std_op == SO::VecResize {
                            if let Some(arg_ty) = args.first().and_then(|&a| func.ty(a)) {
                                if let Some(vec_ty) = value::pointee_of(table, arg_ty) {
                                    if let Some(peeled_vec) =
                                        smi_i32_u32_vec_ty(table, interns, vec_ty)
                                    {
                                        disqualified.insert(peeled_vec);
                                    }
                                }
                            }
                        } else if *std_op == SO::VecCapacity {
                            if let Some(arg_ty) = args.first().and_then(|&a| func.ty(a)) {
                                if let Some(vec_ty) = value::pointee_of(table, arg_ty) {
                                    if let Some(peeled_vec) =
                                        smi_i32_u32_vec_ty(table, interns, vec_ty)
                                    {
                                        if !is_into_iter_or_dealloc_only_cap(
                                            func, table, interns, op.result, peeled_vec,
                                        ) {
                                            disqualified.insert(peeled_vec);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if semantic.is_host()
                        || matches!(
                            callee,
                            RCallee::Foreign { .. } | RCallee::Runtime { sysroot: false, .. }
                        )
                    {
                        for &arg in args {
                            if let Some(ty) = func.ty(arg) {
                                collect_embedded_smi_vecs_cached(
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
                                collect_embedded_smi_vecs_cached(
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
                OpKind::Host { args, .. } => {
                    for &arg in args {
                        if let Some(ty) = func.ty(arg) {
                            collect_embedded_smi_vecs_cached(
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
                            collect_embedded_smi_vecs_cached(
                                table,
                                interns,
                                ty,
                                cache,
                                disqualified,
                            );
                        }
                    }
                }
                OpKind::Field { base, field, .. } => {
                    if let Some(base_ty) = func.ty(*base) {
                        let target_ty = value::pointee_of(table, base_ty).unwrap_or(base_ty);
                        if let Some((cid, elem_ty, _, cap_idx)) =
                            vec_into_iter_info(table, interns, target_ty)
                        {
                            if *field == cap_idx
                                && !is_dealloc_only_into_iter_cap_read(func, table, op.result)
                            {
                                disqualify_smi_vecs_for_into_iter_elem(
                                    table,
                                    interns,
                                    cid,
                                    elem_ty,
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
                            if let Some(vec_ty) = smi_i32_u32_vec_ty(table, interns, ty) {
                                disqualified.insert(vec_ty);
                            }
                        }
                    }
                }
                OpKind::BorrowView {
                    root,
                    path,
                    mutable,
                } => {
                    record_place_smi_vec_and_into_iter_cap(
                        func,
                        table,
                        interns,
                        (root, path, *mutable),
                        cache,
                        disqualified,
                    );
                }
                OpKind::RawView {
                    root,
                    path,
                    mutable,
                } => {
                    let read_only_len = !*mutable && is_read_only_deref_raw_view(func, op.result);
                    walk_place_fields(func, table, root, path, |cur, field| {
                        if is_direct_global_vec_ty(table, cur)
                            && (!read_only_len || !is_vec_len_field(table, interns, cur, field))
                        {
                            if let Some(vec_ty) = smi_i32_u32_vec_ty(table, interns, cur) {
                                disqualified.insert(vec_ty);
                            }
                        }
                        if let Some((cid, elem_ty, _, cap_idx)) =
                            vec_into_iter_info(table, interns, cur)
                        {
                            if field == cap_idx {
                                disqualify_smi_vecs_for_into_iter_elem(
                                    table,
                                    interns,
                                    cid,
                                    elem_ty,
                                    cache,
                                    disqualified,
                                );
                            }
                        }
                        ControlFlow::Continue(())
                    });
                }
                OpKind::Cast {
                    kind: kind @ (CastKind::Transmute | CastKind::PtrToPtr),
                    from,
                    to,
                    ..
                } => {
                    disqualify_smi_vecs_for_cast_or_transmute(
                        func,
                        table,
                        interns,
                        op.result,
                        matches!(kind, CastKind::Transmute),
                        *from,
                        *to,
                        cache,
                        disqualified,
                    );
                }
                OpKind::Intrinsic {
                    name, types, args, ..
                } => match interns.str(*name) {
                    Some("transmute" | "transmute_unchecked") => {
                        let pair = match (types.as_slice(), args.as_slice(), op.result) {
                            ([from, to], _, _) => Some((*from, *to)),
                            (_, [arg], Some(res)) => func.ty(*arg).zip(func.ty(res)),
                            _ => None,
                        };
                        if let Some((from, to)) = pair {
                            disqualify_smi_vecs_for_cast_or_transmute(
                                func,
                                table,
                                interns,
                                op.result,
                                true,
                                from,
                                to,
                                cache,
                                disqualified,
                            );
                        } else {
                            for &ty in types {
                                collect_embedded_smi_vecs_cached(
                                    table,
                                    interns,
                                    ty,
                                    cache,
                                    disqualified,
                                );
                            }
                            for &arg in args {
                                if let Some(ty) = func.ty(arg) {
                                    collect_embedded_smi_vecs_cached(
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
                    Some("raw_eq" | "compare_bytes") => {
                        for &ty in types {
                            collect_embedded_smi_vecs_cached(
                                table,
                                interns,
                                ty,
                                cache,
                                disqualified,
                            );
                        }
                        for &arg in args {
                            if let Some(ty) = func.ty(arg) {
                                collect_embedded_smi_vecs_cached(
                                    table,
                                    interns,
                                    ty,
                                    cache,
                                    disqualified,
                                );
                            }
                        }
                    }
                    _ => {}
                },
                OpKind::Const(tree) => {
                    if let Some(res) = op.result {
                        if let Some(ty) = func.ty(res) {
                            collect_const_smi_vecs(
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

/// Returns `Some(peeled_vec_ty)` iff `ty` is eligible for bare JS `Array` erasure
/// (`{ buf: arr, len: n } -> arr`), i.e., a candidate for either `packed_arr_vec_types` or
/// `smi_arr_vec_types`.
pub(super) fn bare_eligible_vec_ty(
    table: &TypeTable,
    interns: &Interns,
    ty: TypeId,
) -> Option<TypeId> {
    arr_global_vec_ty(table, interns, ty).or_else(|| smi_i32_u32_vec_ty(table, interns, ty))
}

fn collect_embedded_bare_vecs_cached<'a>(
    table: &'a TypeTable,
    interns: &Interns,
    ty: TypeId,
    arr_cache: &mut EmbeddedArrVecCache<'a>,
    smi_cache: &mut EmbeddedSmiVecCache<'a>,
    out: &mut BTreeSet<TypeId>,
) {
    collect_embedded_arr_vecs_cached(table, interns, ty, arr_cache, out);
    collect_embedded_smi_vecs_cached(table, interns, ty, smi_cache, out);
}

/// Whether `op` is a React memoization anchor (`react/compiler-runtime::c(N)` or any direct
/// `module = "react"` call such as hooks), in which case `opt/react_memo/eq_synth.rs` may
/// synthesize `mires.host.propget(v, "len" | "buf")` on `Vec<T>` values after `HeapPlan` is built.
fn is_react_memo_anchor_op(op: &Op, interns: &Interns) -> bool {
    if crate::opt::memo_slots::is_memo_cache_alloc(op, interns).is_some() {
        return true;
    }
    let OpKind::Call { semantic, .. } = &op.kind else {
        return false;
    };
    let Some(HostPayload::Extern(bytes_id)) = semantic.host_payload() else {
        return false;
    };
    let Some(text) = interns
        .bytes(*bytes_id)
        .and_then(|b| std::str::from_utf8(b).ok())
    else {
        return false;
    };
    let Ok(desc) = Descriptor::decode(text) else {
        return false;
    };
    matches!(
        desc.op,
        JsOp::Call {
            root: BindingRoot::Module(ref spec),
            ..
        } if spec.as_str() == "react" || spec.as_str() == "react/compiler-runtime"
    )
}

/// Peels transparent wrappers on `ty` and returns `Some(table.peeled(pointee))` iff the
/// peeled type is directly a `Reference` or `RawPointer` (never looking through non-transparent
/// structs, unlike `peel_ptr_pointee`).
fn direct_peeled_ptr_pointee(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    match table.get(table.peeled(ty)).map(|d| &d.kind)? {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
            Some(table.peeled(*pointee))
        }
        _ => None,
    }
}

fn is_u8_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        })
    )
}

fn is_int_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Integer { .. })
    )
}

fn is_opaque_ptr_pointee(table: &TypeTable, pt: TypeId) -> bool {
    table.is_zst(pt) || is_u8_ty(table, pt)
}

fn is_slice_or_array_to_elem_pair(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    let elem_of = |t: TypeId| match table.get(table.peeled(t)).map(|d| &d.kind) {
        Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => Some(table.peeled(*e)),
        _ => None,
    };
    elem_of(a) == Some(table.peeled(b)) || elem_of(b) == Some(table.peeled(a))
}

/// Proves that an opaque pointer result (`*const/*mut ()`, ZST, or `*const/*mut u8`) produced by
/// casting a pointer to a non-`Vec` aggregate NEVER dereferences, indexes, writes, escapes, or
/// casts back to a non-opaque pointer type, flowing only into deallocation (`TypedDealloc` /
/// `TypedDeallocRaw`), pointer-to-integer address reads, or pointer ordering/equality checks.
fn is_non_deref_opaque_ptr_use(func: &Func, table: &TypeTable, ptr_val: Option<ValueId>) -> bool {
    use mires_object::jir::semantic::{BinaryOp, StandardOperation as SO};

    let Some(root) = ptr_val else {
        return false;
    };
    let mut escaped_cells: Option<BTreeSet<mires_jir_ssa::repr::CellId>> = None;
    let mut seen = BTreeSet::from([root]);
    let mut work = vec![root];
    let mut has_safe_terminal = false;

    while let Some(v) = work.pop() {
        for block in &func.blocks {
            let mut term_uses = false;
            block.term.for_each_use(|u| {
                if u == v {
                    term_uses = true;
                }
            });
            if term_uses {
                return false;
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if *src == v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: src,
                        ..
                    } if *src == v => {
                        has_safe_terminal = true;
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::Transmute,
                        v: src,
                        to,
                        ..
                    } if *src == v => {
                        if is_int_ty(table, *to) {
                            has_safe_terminal = true;
                        } else if direct_peeled_ptr_pointee(table, *to)
                            .is_some_and(|pt| is_opaque_ptr_pointee(table, pt))
                        {
                            let Some(res) = op.result else {
                                return false;
                            };
                            if seen.insert(res) {
                                work.push(res);
                            }
                        } else {
                            return false;
                        }
                    }
                    OpKind::Aggregate { ty, fields, .. }
                        if fields.contains(&v)
                            && table.get(*ty).is_some_and(|d| d.js.transparent.is_some()) =>
                    {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::CellStore { cell, v: val } if *val == v => {
                        let escaped =
                            escaped_cells.get_or_insert_with(|| func_escaping_cells(func));
                        if escaped.contains(cell) {
                            return false;
                        }
                        for b2 in &func.blocks {
                            for op2 in b2.all_ops() {
                                if matches!(op2.kind, OpKind::CellLoad(c) if c == *cell) {
                                    let Some(res) = op2.result else {
                                        return false;
                                    };
                                    if seen.insert(res) {
                                        work.push(res);
                                    }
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
                            | BinaryOp::Ge,
                        ..
                    } => {
                        has_safe_terminal = true;
                    }
                    OpKind::Call {
                        semantic: CallSemantic::Standard(SO::TypedDealloc | SO::TypedDeallocRaw),
                        ..
                    } => {
                        has_safe_terminal = true;
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        root: Root::Value(r),
                        ..
                    } if *r == v => {}
                    _ => return false,
                }
            }
        }
    }
    has_safe_terminal
}

/// Whether `from -> to` (`PtrToPtr` or `Transmute`) can be proven not to inspect or forge any
/// embedded `Vec<T>` behind pointers (`slice::iter()` `*const [T] -> *const T`,
/// `NonNull<RcInner<T>> <-> *mut RcInner<T>`, `Rc::drop_slow` `*mut RcInner<T> -> *mut u8` into
/// `TypedDeallocRaw`, `*const T -> *const () -> usize`, opaque container transmutes).
///
/// Callers MUST independently disqualify direct pointers to `Vec<T>` on `from`/`to` before
/// relying on this predicate.
fn cast_or_transmute_is_safe_for_embedded_vecs(
    func: &Func,
    table: &TypeTable,
    op_result: Option<ValueId>,
    is_transmute: bool,
    from: TypeId,
    to: TypeId,
) -> bool {
    if is_transmute && transmute_is_container_opaque(table, from, to, 0) {
        return true;
    }
    match (
        direct_peeled_ptr_pointee(table, from),
        direct_peeled_ptr_pointee(table, to),
    ) {
        (Some(a), Some(b)) => {
            a == b
                || is_slice_or_array_to_elem_pair(table, a, b)
                || (is_opaque_ptr_pointee(table, b)
                    && is_non_deref_opaque_ptr_use(func, table, op_result))
        }
        (Some(_), None) => is_transmute && is_int_ty(table, to),
        (None, Some(_)) => is_transmute && is_int_ty(table, from),
        (None, None) => false,
    }
}

/// Proves that a same-pointee (`*mut Vec<T> <-> NonNull<Vec<T>> <-> *const Vec<T>`) or
/// slice-to-element (`*const [Vec<T>] -> *const Vec<T>`) pointer cast targeting a `Vec<T>` element
/// inside an outer `Vec<Vec<T>>` / `&[Vec<T>]` flows ONLY through pure pointer arithmetic and
/// read-only `Deref` loads (e.g. post-SROA `Vec<Vec<T>>::into_iter()` / `slice::iter()`), never
/// mutating (`StoreThrough`/`SetField`), projecting fields, escaping to calls/returns, or casting
/// to another pointee type.
fn is_read_only_vec_elem_ptr_use(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    ptr_val: Option<ValueId>,
    peeled_vec: TypeId,
) -> bool {
    use mires_object::jir::semantic::BinaryOp;

    let Some(root) = ptr_val else {
        return false;
    };
    let mut escaped_cells: Option<BTreeSet<mires_jir_ssa::repr::CellId>> = None;
    let mut seen = BTreeSet::from([root]);
    let mut work = vec![root];
    let mut has_safe_terminal = false;

    while let Some(v) = work.pop() {
        if seen.len() > 64 {
            return false;
        }
        for block in &func.blocks {
            if !propagate_block_arg_uses(func, &block.term, v, &mut seen, &mut work) {
                return false;
            }
            for op in block.all_ops() {
                let mut used = false;
                op.kind.for_each_use(|u| {
                    if u == v {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if *src == v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Transmute | CastKind::PtrToPtr,
                        v: src,
                        to,
                        ..
                    } if *src == v && direct_peeled_ptr_pointee(table, *to) == Some(peeled_vec) => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l,
                        r,
                        ..
                    } if *l == v && *r != v => {
                        let Some(res) = op.result else {
                            return false;
                        };
                        if seen.insert(res) {
                            work.push(res);
                        }
                    }
                    OpKind::Binary {
                        op:
                            BinaryOp::Eq
                            | BinaryOp::Ne
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge,
                        ..
                    } => {
                        has_safe_terminal = true;
                    }
                    OpKind::Deref(ptr) if *ptr == v => {
                        has_safe_terminal = true;
                    }
                    OpKind::Aggregate { ty, fields, .. } => {
                        if let Some((_, elem_ty, buf_idx, _)) =
                            vec_into_iter_info(table, interns, *ty)
                        {
                            if table.peeled(elem_ty) == peeled_vec
                                && fields
                                    .iter()
                                    .enumerate()
                                    .all(|(idx, &f)| f != v || idx == buf_idx as usize)
                            {
                                has_safe_terminal = true;
                            } else {
                                return false;
                            }
                        } else if direct_peeled_ptr_pointee(table, *ty) == Some(peeled_vec)
                            && fields.iter().filter(|&&f| f == v).count() == 1
                        {
                            let Some(res) = op.result else {
                                return false;
                            };
                            if seen.insert(res) {
                                work.push(res);
                            }
                        } else {
                            return false;
                        }
                    }
                    OpKind::CellStore { cell, v: val } if *val == v => {
                        let escaped =
                            escaped_cells.get_or_insert_with(|| func_escaping_cells(func));
                        if escaped.contains(cell) {
                            return false;
                        }
                        for b2 in &func.blocks {
                            for op2 in b2.all_ops() {
                                if matches!(op2.kind, OpKind::CellLoad(c) if c == *cell) {
                                    let Some(res) = op2.result else {
                                        return false;
                                    };
                                    if seen.insert(res) {
                                        work.push(res);
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        root: Root::Value(r),
                        ..
                    } if *r == v => {}
                    _ => return false,
                }
            }
        }
    }
    has_safe_terminal
}

/// Disqualifies `smi_arr_vec_types` exposed by `PtrToPtr` or `Transmute` casts while avoiding
/// false-positive `ThroughPointers` poisoning from standard pointer idioms (`slice::iter()`,
/// `Rc::drop_slow`, `NonNull` conversions, and read-only `Vec<Vec<i32>>::into_iter()` element
/// loads). Always fails closed on mutating/escaping direct `Vec` pointers and any non-opaque /
/// cross-type cast.
#[expect(
    clippy::too_many_arguments,
    reason = "shares per-scan SMI-Vec cache with scan_func_for_smi_arr_vecs_cached"
)]
fn disqualify_smi_vecs_for_cast_or_transmute<'a>(
    func: &Func,
    table: &'a TypeTable,
    interns: &Interns,
    op_result: Option<ValueId>,
    is_transmute: bool,
    from: TypeId,
    to: TypeId,
    cache: &mut EmbeddedSmiVecCache<'a>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let safe_embedded =
        cast_or_transmute_is_safe_for_embedded_vecs(func, table, op_result, is_transmute, from, to);
    let direct_pt_f = direct_peeled_ptr_pointee(table, from);
    let direct_pt_t = direct_peeled_ptr_pointee(table, to);
    for ty in [from, to] {
        for pt in [
            peel_ptr_pointee(table, ty),
            direct_peeled_ptr_pointee(table, ty),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(vec_ty) = smi_i32_u32_vec_ty(table, interns, pt) {
                let is_safe_ro_elem = safe_embedded
                    && direct_pt_t == Some(vec_ty)
                    && direct_pt_f.is_some_and(|a| {
                        a == vec_ty || is_slice_or_array_to_elem_pair(table, a, vec_ty)
                    })
                    && is_read_only_vec_elem_ptr_use(func, table, interns, op_result, vec_ty);
                if !is_safe_ro_elem {
                    disqualified.insert(vec_ty);
                }
            }
        }
    }
    if !safe_embedded {
        collect_embedded_smi_vecs_cached(table, interns, from, cache, disqualified);
        collect_embedded_smi_vecs_cached(table, interns, to, cache, disqualified);
    }
}

/// Disqualifies bare-array `Vec<T>`s exposed by `PtrToPtr` or `Transmute` casts while avoiding
/// false-positive `ThroughPointers` poisoning from standard pointer idioms (`slice::iter()`
/// `*const [T] -> *const T`, `NonNull<RcInner<T>> <-> *mut RcInner<T>`, `Rc::drop_slow`
/// `*mut RcInner<T> -> *mut u8` into `TypedDeallocRaw`, `*const T -> *const () -> usize`, and
/// read-only `Vec<Vec<T>>::into_iter()` element loads).
///
/// Always fails closed: any mutating/escaping direct pointer to `Vec<T>` disqualifies that
/// `Vec<T>`, and any non-opaque by-value transmute or cross-type / dereferenced pointer cast falls
/// back to `collect_embedded_bare_vecs_cached` on both endpoints.
#[expect(
    clippy::too_many_arguments,
    reason = "shares per-scan bare-Vec caches with scan_func_for_bare_arr_vecs_cached"
)]
fn disqualify_bare_vecs_for_cast_or_transmute<'a>(
    func: &Func,
    table: &'a TypeTable,
    interns: &Interns,
    op_result: Option<ValueId>,
    is_transmute: bool,
    from: TypeId,
    to: TypeId,
    arr_cache: &mut EmbeddedArrVecCache<'a>,
    smi_cache: &mut EmbeddedSmiVecCache<'a>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let safe_embedded =
        cast_or_transmute_is_safe_for_embedded_vecs(func, table, op_result, is_transmute, from, to);
    let direct_pt_f = direct_peeled_ptr_pointee(table, from);
    let direct_pt_t = direct_peeled_ptr_pointee(table, to);
    // Disqualify any direct raw/ref pointer to a bare-eligible `Vec<T>`, except proven read-only
    // same-pointee / slice-to-element loads (`Vec<Vec<T>>::into_iter()`, `&[Vec<T>]::iter()`).
    for ty in [from, to] {
        for pt in [
            peel_ptr_pointee(table, ty),
            direct_peeled_ptr_pointee(table, ty),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(vec_ty) = bare_eligible_vec_ty(table, interns, pt) {
                let is_safe_ro_elem = safe_embedded
                    && direct_pt_t == Some(vec_ty)
                    && direct_pt_f.is_some_and(|a| {
                        a == vec_ty || is_slice_or_array_to_elem_pair(table, a, vec_ty)
                    })
                    && is_read_only_vec_elem_ptr_use(func, table, interns, op_result, vec_ty);
                if !is_safe_ro_elem {
                    disqualified.insert(vec_ty);
                }
            }
        }
    }

    if !safe_embedded {
        collect_embedded_bare_vecs_cached(table, interns, from, arr_cache, smi_cache, disqualified);
        collect_embedded_bare_vecs_cached(table, interns, to, arr_cache, smi_cache, disqualified);
    }
}

/// Scans a reachable JIR function for hazards that disqualify a `Vec<T, Global>` from bare JS
/// `Array` erasure (`{ buf: arr, len: n } -> arr`).
///
/// `bare_arr_vec_types` is a strict fail-closed subset of `packed_arr_vec_types ∪ smi_arr_vec_types`,
/// so every packed/SMI invariant (no `Const`/`Static`/FFI, no `.capacity()` observation, no
/// `as_ptr`/`from_raw_parts`/`grow_one`, no direct `.len` mutation) is already enforced. This
/// scanner additionally disqualifies any `Vec<T>` that reaches:
/// - Export/marshal/codec boundaries or `Host` ops/calls (unowned `export_boundary/*`, `bstr`, `host.rs`),
/// - Direct `Field`/`SetField`/`BorrowView`/`RawView` projections on `Vec<T>` fields including `.len`
///   (unowned `emit/places.rs`, `place/walk.rs`),
/// - Whole-`Vec` in-place overwrites (`StoreThrough`, identity-preserving `CellStore` with >1 stores,
///   `RawView` producing `*const/*mut Vec<T>`, `VecReplace`, `VecMemSwap`, memory/copy/swap intrinsics),
/// - `RcFromVec` (unowned `lower/js/call/mod.rs::lower_rc_from_vec` reading `v.buf`/`v.len`),
/// - `VecClear`/`VecTruncate`/`VecInsert`/`VecResize` on elements that effectively need drop (so
///   ThinLTO `VecElemDrop::Unavailable` fallback can never invoke Rust `Vec` bodies on a bare array),
/// - `NativeVecAsPtr`/`NativeVecAsMutPtr` on 1-byte non-indirect elements (e.g. `Vec<bool>`),
///   where unowned `lower/js/intrinsics/mod.rs` may emit `vec_name.buf` for `SliceView` copies,
/// - `DropGlue::Dynamic` targeting `Vec<T>`, or `Transmute`/`PtrToPtr`/`raw_eq`/`compare_bytes`,
/// - Any React memo anchor (`*has_react_memo_anchor = true`, saturating bare-array erasure when
///   unowned `opt/react_memo/eq_synth.rs` may synthesize `propget(v, "len"|"buf")`).
#[expect(
    clippy::too_many_arguments,
    reason = "shares per-scan EmbeddedArrVecCache and EmbeddedSmiVecCache across monolithic and partition_facts scanners"
)]
#[expect(
    clippy::too_many_lines,
    reason = "single exhaustive op audit matching all unowned bare-array Vec layout consumers"
)]
pub(super) fn scan_func_for_bare_arr_vecs_cached<'a>(
    item: &LinkItem,
    func: &Func,
    table: &'a TypeTable,
    interns: &Interns,
    disqualified: &mut BTreeSet<TypeId>,
    has_react_memo_anchor: &mut bool,
    arr_cache: &mut EmbeddedArrVecCache<'a>,
    smi_cache: &mut EmbeddedSmiVecCache<'a>,
) {
    use mires_object::jir::semantic::StandardOperation as SO;

    let is_boundary_fn = item.linkage.is_exported()
        || matches!(
            item.jir.semantic(),
            Some(
                BodySemantic::JsExport
                    | BodySemantic::JsExportUnchecked
                    | BodySemantic::JsExportOut
                    | BodySemantic::JsMarshalToJs
                    | BodySemantic::JsMarshalFromJs
                    | BodySemantic::JsCodecToJs
                    | BodySemantic::JsCodecFromJs
            )
        );
    if is_boundary_fn {
        for &arg in &func.sig.arguments {
            collect_embedded_bare_vecs_cached(
                table,
                interns,
                arg,
                arr_cache,
                smi_cache,
                disqualified,
            );
        }
        collect_embedded_bare_vecs_cached(
            table,
            interns,
            func.sig.result,
            arr_cache,
            smi_cache,
            disqualified,
        );
    }

    let cell_bare_vecs: Vec<Option<TypeId>> = func
        .cells
        .iter()
        .map(|c| bare_eligible_vec_ty(table, interns, c.ty))
        .collect();
    let has_vec_cells = cell_bare_vecs.iter().any(Option::is_some);
    let mut cell_stores = if has_vec_cells {
        vec![0u32; cell_bare_vecs.len()]
    } else {
        Vec::new()
    };
    let mut cell_borrowed = if has_vec_cells {
        vec![false; cell_bare_vecs.len()]
    } else {
        Vec::new()
    };

    let in_loop = if has_vec_cells {
        crate::analysis::graph::cyclic_cfg_blocks(func)
    } else {
        Vec::new()
    };

    for b_id in reachable_blocks(func, table) {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        let store_weight: u32 = if in_loop.get(b_id.0 as usize).copied().unwrap_or(false) {
            2
        } else {
            1
        };
        for op in block.all_ops() {
            if !*has_react_memo_anchor && is_react_memo_anchor_op(op, interns) {
                *has_react_memo_anchor = true;
            }
            match &op.kind {
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if semantic.is_host()
                        || matches!(
                            callee,
                            RCallee::Foreign { .. } | RCallee::Runtime { sysroot: false, .. }
                        )
                    {
                        for &arg in args {
                            if let Some(ty) = func.ty(arg) {
                                collect_embedded_bare_vecs_cached(
                                    table,
                                    interns,
                                    ty,
                                    arr_cache,
                                    smi_cache,
                                    disqualified,
                                );
                            }
                        }
                        if let Some(res) = op.result {
                            if let Some(ty) = func.ty(res) {
                                collect_embedded_bare_vecs_cached(
                                    table,
                                    interns,
                                    ty,
                                    arr_cache,
                                    smi_cache,
                                    disqualified,
                                );
                            }
                        }
                    }
                    if let CallSemantic::Standard(std_op) = semantic {
                        match std_op {
                            SO::VecReplace | SO::VecMemSwap => {
                                for &arg in args {
                                    if let Some(ty) = func.ty(arg) {
                                        let target = value::pointee_of(table, ty).unwrap_or(ty);
                                        if let Some(vec_ty) =
                                            bare_eligible_vec_ty(table, interns, target)
                                        {
                                            disqualified.insert(vec_ty);
                                        }
                                    }
                                }
                            }
                            SO::VecClear | SO::VecTruncate => {
                                if let Some(arg_ty) = args.first().and_then(|&a| func.ty(a)) {
                                    if let Some(vec_ty) = value::pointee_of(table, arg_ty) {
                                        if let Some(peeled_vec) =
                                            bare_eligible_vec_ty(table, interns, vec_ty)
                                        {
                                            let elem_ok = global_vec_elem_ty(table, vec_ty)
                                                .is_some_and(|elem| {
                                                    !ty_effectively_needs_drop(
                                                        table, elem, true, true,
                                                    ) || ty_drop_is_std_container_only(
                                                        table, elem, true,
                                                    )
                                                });
                                            if !elem_ok {
                                                disqualified.insert(peeled_vec);
                                            }
                                        }
                                    }
                                }
                            }
                            SO::VecInsert => {
                                if let Some(arg_ty) = args.first().and_then(|&a| func.ty(a)) {
                                    if let Some(vec_ty) = value::pointee_of(table, arg_ty) {
                                        if let Some(peeled_vec) =
                                            bare_eligible_vec_ty(table, interns, vec_ty)
                                        {
                                            let elem_ok = global_vec_elem_ty(table, vec_ty)
                                                .is_some_and(|elem| {
                                                    !ty_effectively_needs_drop(
                                                        table, elem, true, true,
                                                    ) || (is_direct_global_rc_or_opt_rc_vec_elem(
                                                        table, interns, elem,
                                                    ) && ty_drop_is_std_container_only(
                                                        table, elem, true,
                                                    ))
                                                });
                                            if !elem_ok {
                                                disqualified.insert(peeled_vec);
                                            }
                                        }
                                    }
                                }
                            }
                            SO::VecResize => {
                                if let Some(arg_ty) = args.first().and_then(|&a| func.ty(a)) {
                                    if let Some(vec_ty) = value::pointee_of(table, arg_ty) {
                                        if let Some(peeled_vec) =
                                            bare_eligible_vec_ty(table, interns, vec_ty)
                                        {
                                            let resize_ok = args.len() == 3
                                                && global_vec_elem_ty(table, vec_ty).is_some_and(
                                                    |elem| {
                                                        let drop_ok = !ty_effectively_needs_drop(
                                                            table, elem, true, true,
                                                        )
                                                            || ty_drop_is_std_container_only(
                                                                table, elem, true,
                                                            );
                                                        if !drop_ok {
                                                            return false;
                                                        }
                                                        let peeled_elem = table.peeled(elem);
                                                        vec_resize_is_ta_or_copy_prim(
                                                            func, table, interns, args,
                                                        ) || is_direct_global_rc_or_opt_rc_vec_elem(
                                                            table, interns, elem,
                                                        ) || (func.ty(args[2]).is_some_and(|t| {
                                                            table.peeled(t) == peeled_elem
                                                        })
                                                            && is_static_const_immut_vec_fill_val(
                                                                func,
                                                                table,
                                                                args[2],
                                                                peeled_elem,
                                                            ))
                                                    },
                                                );
                                            if !resize_ok {
                                                disqualified.insert(peeled_vec);
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                OpKind::Host { args, .. } => {
                    for &arg in args {
                        if let Some(ty) = func.ty(arg) {
                            collect_embedded_bare_vecs_cached(
                                table,
                                interns,
                                ty,
                                arr_cache,
                                smi_cache,
                                disqualified,
                            );
                        }
                    }
                    if let Some(res) = op.result {
                        if let Some(ty) = func.ty(res) {
                            collect_embedded_bare_vecs_cached(
                                table,
                                interns,
                                ty,
                                arr_cache,
                                smi_cache,
                                disqualified,
                            );
                        }
                    }
                }
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    if let Some(base_ty) = func.ty(*base) {
                        let target_ty = value::pointee_of(table, base_ty).unwrap_or(base_ty);
                        if is_direct_global_vec_ty(table, target_ty) {
                            let is_len_read = variant.is_none()
                                && table
                                    .field(
                                        table.peeled(target_ty),
                                        None,
                                        mires_object::jir::types::FieldIdx(*field),
                                    )
                                    .is_some_and(|fd| {
                                        matches!(
                                            fd.key,
                                            mires_object::jir::types::FieldKey::Name(id)
                                                if interns.str(id) == Some("len")
                                        )
                                    });
                            if !is_len_read {
                                if let Some(vec_ty) =
                                    bare_eligible_vec_ty(table, interns, target_ty)
                                {
                                    disqualified.insert(vec_ty);
                                }
                            }
                        }
                    }
                }
                OpKind::SetField { base, .. } => {
                    if let Some(base_ty) = func.ty(*base) {
                        let target_ty = value::pointee_of(table, base_ty).unwrap_or(base_ty);
                        if is_direct_global_vec_ty(table, target_ty) {
                            if let Some(vec_ty) = bare_eligible_vec_ty(table, interns, target_ty) {
                                disqualified.insert(vec_ty);
                            }
                        }
                    }
                }
                OpKind::BorrowView {
                    root,
                    path,
                    mutable,
                } => {
                    if has_vec_cells {
                        if let Root::Cell(c) = root {
                            let idx = c.0 as usize;
                            if idx < cell_borrowed.len() && cell_bare_vecs[idx].is_some() {
                                cell_borrowed[idx] = true;
                            }
                        }
                    }
                    walk_place_fields(func, table, root, path, |cur, field| {
                        if is_direct_global_vec_ty(table, cur) {
                            let is_immut_len = !*mutable
                                && table
                                    .field(
                                        table.peeled(cur),
                                        None,
                                        mires_object::jir::types::FieldIdx(field),
                                    )
                                    .is_some_and(|fd| {
                                        matches!(
                                            fd.key,
                                            mires_object::jir::types::FieldKey::Name(id)
                                                if interns.str(id) == Some("len")
                                        )
                                    });
                            if !is_immut_len {
                                if let Some(vec_ty) = bare_eligible_vec_ty(table, interns, cur) {
                                    disqualified.insert(vec_ty);
                                }
                            }
                        }
                        ControlFlow::Continue(())
                    });
                }
                OpKind::RawView {
                    root,
                    path,
                    mutable,
                } => {
                    if has_vec_cells {
                        if let Root::Cell(c) = root {
                            let idx = c.0 as usize;
                            if idx < cell_borrowed.len() && cell_bare_vecs[idx].is_some() {
                                cell_borrowed[idx] = true;
                            }
                        }
                    }
                    let read_only_len = !*mutable
                        && is_same_block_read_only_deref_raw_view(func, table, b_id, op.result);
                    walk_place_fields(func, table, root, path, |cur, field| {
                        if is_direct_global_vec_ty(table, cur)
                            && (!read_only_len || !is_vec_len_field(table, interns, cur, field))
                        {
                            if let Some(vec_ty) = bare_eligible_vec_ty(table, interns, cur) {
                                disqualified.insert(vec_ty);
                            }
                        }
                        ControlFlow::Continue(())
                    });
                    if let Some(res_pt) = op
                        .result
                        .and_then(|r| func.ty(r))
                        .and_then(|t| value::pointee_of(table, t))
                    {
                        if let Some(vec_ty) = bare_eligible_vec_ty(table, interns, res_pt) {
                            disqualified.insert(vec_ty);
                        }
                    }
                }
                OpKind::CellStore { cell, .. } if has_vec_cells => {
                    let idx = cell.0 as usize;
                    if idx < cell_stores.len() && cell_bare_vecs[idx].is_some() {
                        cell_stores[idx] = cell_stores[idx].saturating_add(store_weight);
                    }
                }
                OpKind::StoreThrough { ptr, v } => {
                    if let Some(pt) = func.ty(*ptr).and_then(|t| value::pointee_of(table, t)) {
                        if let Some(vec_ty) = bare_eligible_vec_ty(table, interns, pt) {
                            disqualified.insert(vec_ty);
                        }
                    }
                    if let Some(vty) = func.ty(*v) {
                        if let Some(vec_ty) = bare_eligible_vec_ty(table, interns, vty) {
                            disqualified.insert(vec_ty);
                        }
                    }
                }
                OpKind::Drop {
                    root,
                    path,
                    glue: DropGlue::Dynamic,
                } => {
                    if let Some(drop_ty) =
                        walk_place_fields(func, table, root, path, |_, _| ControlFlow::Continue(()))
                            .0
                    {
                        if let Some(vec_ty) = bare_eligible_vec_ty(table, interns, drop_ty) {
                            disqualified.insert(vec_ty);
                        }
                    }
                }
                OpKind::Cast {
                    kind: kind @ (CastKind::Transmute | CastKind::PtrToPtr),
                    from,
                    to,
                    ..
                } => {
                    disqualify_bare_vecs_for_cast_or_transmute(
                        func,
                        table,
                        interns,
                        op.result,
                        matches!(kind, CastKind::Transmute),
                        *from,
                        *to,
                        arr_cache,
                        smi_cache,
                        disqualified,
                    );
                }
                OpKind::Intrinsic {
                    name, types, args, ..
                } => match interns.str(*name) {
                    Some("transmute" | "transmute_unchecked") => {
                        let pair = match (types.as_slice(), args.as_slice(), op.result) {
                            ([from, to], _, _) => Some((*from, *to)),
                            (_, [arg], Some(res)) => func.ty(*arg).zip(func.ty(res)),
                            _ => None,
                        };
                        if let Some((from, to)) = pair {
                            disqualify_bare_vecs_for_cast_or_transmute(
                                func,
                                table,
                                interns,
                                op.result,
                                true,
                                from,
                                to,
                                arr_cache,
                                smi_cache,
                                disqualified,
                            );
                        } else {
                            for &ty in types {
                                collect_embedded_bare_vecs_cached(
                                    table,
                                    interns,
                                    ty,
                                    arr_cache,
                                    smi_cache,
                                    disqualified,
                                );
                            }
                            for &arg in args {
                                if let Some(ty) = func.ty(arg) {
                                    collect_embedded_bare_vecs_cached(
                                        table,
                                        interns,
                                        ty,
                                        arr_cache,
                                        smi_cache,
                                        disqualified,
                                    );
                                }
                            }
                            if let Some(res) = op.result {
                                if let Some(ty) = func.ty(res) {
                                    collect_embedded_bare_vecs_cached(
                                        table,
                                        interns,
                                        ty,
                                        arr_cache,
                                        smi_cache,
                                        disqualified,
                                    );
                                }
                            }
                        }
                    }
                    Some("raw_eq" | "compare_bytes") => {
                        for &ty in types {
                            collect_embedded_bare_vecs_cached(
                                table,
                                interns,
                                ty,
                                arr_cache,
                                smi_cache,
                                disqualified,
                            );
                        }
                        for &arg in args {
                            if let Some(ty) = func.ty(arg) {
                                collect_embedded_bare_vecs_cached(
                                    table,
                                    interns,
                                    ty,
                                    arr_cache,
                                    smi_cache,
                                    disqualified,
                                );
                            }
                        }
                        if let Some(res) = op.result {
                            if let Some(ty) = func.ty(res) {
                                collect_embedded_bare_vecs_cached(
                                    table,
                                    interns,
                                    ty,
                                    arr_cache,
                                    smi_cache,
                                    disqualified,
                                );
                            }
                        }
                    }
                    Some(
                        "copy"
                        | "copy_nonoverlapping"
                        | "write_bytes"
                        | "volatile_load"
                        | "volatile_store"
                        | "unaligned_volatile_load"
                        | "unaligned_volatile_store"
                        | "typed_swap_nonoverlapping"
                        | "typed_swap"
                        | "read_via_copy"
                        | "write_via_move"
                        | "nontemporal_store"
                        | "volatile_copy_memory"
                        | "volatile_copy_nonoverlapping_memory"
                        | "volatile_set_memory",
                    ) => {
                        let mut check_ty = |ty: TypeId| {
                            if let Some(vec_ty) = bare_eligible_vec_ty(table, interns, ty) {
                                disqualified.insert(vec_ty);
                            }
                            if let Some(pt) = value::pointee_of(table, ty) {
                                if let Some(vec_ty) = bare_eligible_vec_ty(table, interns, pt) {
                                    disqualified.insert(vec_ty);
                                }
                            }
                        };
                        for &ty in types {
                            check_ty(ty);
                        }
                        for &arg in args {
                            if let Some(ty) = func.ty(arg) {
                                check_ty(ty);
                            }
                        }
                        if let Some(res) = op.result {
                            if let Some(ty) = func.ty(res) {
                                check_ty(ty);
                            }
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }

    if has_vec_cells {
        for (idx, vec_opt) in cell_bare_vecs.into_iter().enumerate() {
            if let Some(vec_ty) = vec_opt {
                let preserve_identity = func
                    .cells
                    .get(mires_jir_ssa::repr::CellId(idx as u32))
                    .is_some_and(|c| c.preserve_identity);
                if (preserve_identity || cell_stores[idx] > 1) && cell_borrowed[idx] {
                    disqualified.insert(vec_ty);
                }
            }
        }
    }
}

#[cfg(test)]
mod packed_drop_loop_tests {
    use super::*;
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RBlockId, RTerm, SwitchCase};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, DefinitionId, DirectItemRef, DropGlue, ItemId,
        Signature, StandardOperation as SO, UnaryOp,
    };
    use mires_object::jir::types::{
        AdtKind, DropKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, HeapAllocator,
        IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
        SpecializedEnumRepr, StructCandidate, StructMeta, TypeDescriptor, TypeId, TypeKind,
        VariantDescriptor, VariantIdx, WireEnumRepr,
    };

    const O: OriginId = OriginId(0);

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests post-Phase-O inlined drop_in_place<[Option<Rc<Node>>]> loops, nested Vec field drops, and raw StoreThrough/mut-RawView fail-closed cases"
    )]
    fn packed_arr_vec_survives_inlined_slice_drop_loop_and_rejects_raw_store_through() {
        let align4 = std::num::NonZeroU64::new(4).unwrap();
        let mut interns = Interns::new();
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_items = interns.intern_str("items");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_rc_drop = interns.intern_str("alloc$rc$Rc$drop");
        let s_as_mut_ptr = interns.intern_str("mires_vec_as_mut_ptr");

        let unit = TypeId(1);
        let usize_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let node_ty = TypeId(4);
        let rc_ty = TypeId(5);
        let opt_rc_ty = TypeId(6);
        let mut_opt_rc = TypeId(7);
        let raw_opt_rc = TypeId(8);
        let slice_opt_rc = TypeId(9);
        let raw_slice_opt_rc = TypeId(10);
        let vec_ty = TypeId(11);
        let mut_vec_ty = TypeId(12);
        let raw_usize = TypeId(13);
        let holder_ty = TypeId(14);
        let mut_holder_ty = TypeId(15);
        let mut_rc_ty = TypeId(16);

        interns.intern_type(TypeDescriptor {
            id: unit,
            name: None,
            kind: TypeKind::Tuple(vec![]),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(unit),
        });
        interns.intern_type(TypeDescriptor {
            id: usize_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts::plain(usize_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(bool_ty),
        });
        let mut node_js = JsFacts::plain(node_ty);
        node_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: node_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 4,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_f0,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
            js: node_js,
        });
        interns.intern_type(TypeDescriptor {
            id: rc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 5,
                },
                args: vec![node_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
            js: JsFacts::plain(rc_ty),
        });
        let mut opt_js = JsFacts::plain(opt_rc_ty);
        opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(TypeDescriptor {
            id: opt_rc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 6,
                },
                args: vec![rc_ty],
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
                                ty: rc_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Structural),
            js: opt_js,
        });
        interns.types.set_specialized_enum_repr(
            opt_rc_ty,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        let mut vec_js = JsFacts::plain(vec_ty);
        vec_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: vec_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 11,
                },
                args: vec![opt_rc_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: raw_opt_rc,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, align4).with_drop(DropKind::Own),
            js: vec_js,
        });
        let mut holder_js = JsFacts::plain(holder_ty);
        holder_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: holder_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 14,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_items,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_items),
                        ty: vec_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, align4).with_drop(DropKind::Structural),
            js: holder_js,
        });
        interns.intern_type(TypeDescriptor {
            id: slice_opt_rc,
            name: None,
            kind: TypeKind::Slice(opt_rc_ty),
            layout: LayoutFacts::unsized_layout(0, align4),
            js: JsFacts::plain(slice_opt_rc),
        });
        for (id, kind, form) in [
            (
                mut_opt_rc,
                TypeKind::Reference {
                    pointee: opt_rc_ty,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
            (
                raw_opt_rc,
                TypeKind::RawPointer {
                    pointee: opt_rc_ty,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
            (
                raw_slice_opt_rc,
                TypeKind::RawPointer {
                    pointee: slice_opt_rc,
                    mutable: true,
                },
                PointerForm::FatSlice,
            ),
            (
                mut_vec_ty,
                TypeKind::Reference {
                    pointee: vec_ty,
                    mutable: true,
                },
                PointerForm::Thin,
            ),
            (
                raw_usize,
                TypeKind::RawPointer {
                    pointee: usize_ty,
                    mutable: false,
                },
                PointerForm::Slot,
            ),
            (
                mut_holder_ty,
                TypeKind::Reference {
                    pointee: holder_ty,
                    mutable: true,
                },
                PointerForm::Thin,
            ),
            (
                mut_rc_ty,
                TypeKind::Reference {
                    pointee: rc_ty,
                    mutable: true,
                },
                PointerForm::Slot,
            ),
        ] {
            let mut pjs = JsFacts::plain(id);
            pjs.shape = JsShape::Pointer(form);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(
                    if form == PointerForm::FatSlice { 8 } else { 4 },
                    align4,
                ),
                js: pjs,
            });
        }

        let dummy_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };

        let run_scan = |func: &Func| -> (bool, bool) {
            let mut cands = BTreeSet::new();
            let mut disq = BTreeSet::new();
            let mut cache = EmbeddedArrVecCache::default();
            scan_func_for_packed_arr_vecs_cached(
                func,
                &interns.types,
                &interns,
                &mut cands,
                &mut disq,
                &mut cache,
            );
            (cands.contains(&vec_ty), disq.contains(&vec_ty))
        };

        // 1. Positive: inlined `drop_in_place::<[Option<Rc<Node>>]>` loop with immutable RawView(len),
        //    loop-carried slice block param, `PtrMetadata`, `BorrowView([Deref, Index])`, `Discriminant`,
        //    and `Call(RcDrop)`.
        let build_loop_drop = |store_through_elem: bool, mut_raw_len: bool| -> Func {
            let mut b = FuncBuilder::new(
                dummy_item(1),
                Signature {
                    arguments: vec![mut_vec_ty],
                    result: unit,
                    abi: AbiSignature {
                        parameters: 1,
                        ..Default::default()
                    },
                },
            );
            let bb0 = FuncBuilder::ENTRY;
            let bb_hdr = b.block();
            let bb_body = b.block();
            let bb_exit = b.block();
            let self_p = b.param(mut_vec_ty, O);
            let ptr = b.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(2),
                        link_name: s_as_mut_ptr,
                    },
                    args: vec![self_p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(SO::NativeVecAsMutPtr),
                },
                raw_opt_rc,
                O,
            );
            let len_ptr = b.op(
                bb0,
                OpKind::RawView {
                    root: Root::Value(self_p),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: usize_ty,
                        },
                    ],
                    mutable: mut_raw_len,
                },
                raw_usize,
                O,
            );
            let len = b.op(bb0, OpKind::Deref(len_ptr), usize_ty, O);
            let slice = b.op(bb0, OpKind::SliceView { ptr, len }, raw_slice_opt_rc, O);
            let zero = b.op(
                bb0,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                O,
            );
            b.terminate(
                bb0,
                RTerm::Goto(BlockTarget {
                    block: bb_hdr,
                    args: vec![slice, zero],
                }),
            );

            let p_slice = b.block_param(bb_hdr, raw_slice_opt_rc, O);
            let p_idx = b.block_param(bb_hdr, usize_ty, O);
            let sl_len = b.op(
                bb_hdr,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: p_slice,
                    ty: raw_slice_opt_rc,
                },
                usize_ty,
                O,
            );
            let cond = b.op(
                bb_hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: p_idx,
                    r: sl_len,
                    ty: bool_ty,
                },
                bool_ty,
                O,
            );
            b.terminate(
                bb_hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: bb_body,
                            args: vec![],
                        },
                    }],
                    default: BlockTarget {
                        block: bb_exit,
                        args: vec![],
                    },
                },
            );

            let elem_ref = b.op(
                bb_body,
                OpKind::BorrowView {
                    root: Root::Value(p_slice),
                    path: vec![Proj::Deref, Proj::Index(p_idx)],
                    mutable: true,
                },
                mut_opt_rc,
                O,
            );
            if store_through_elem {
                let none_v = b.op(
                    bb_body,
                    OpKind::Aggregate {
                        ty: opt_rc_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![],
                    },
                    opt_rc_ty,
                    O,
                );
                b.effect(
                    bb_body,
                    OpKind::StoreThrough {
                        ptr: elem_ref,
                        v: none_v,
                    },
                    O,
                );
            } else {
                let _discr = b.op(bb_body, OpKind::Discriminant(elem_ref), usize_ty, O);
                let rc_ref = b.op(
                    bb_body,
                    OpKind::BorrowView {
                        root: Root::Value(elem_ref),
                        path: vec![
                            Proj::Deref,
                            Proj::Downcast { variant: 1 },
                            Proj::Field {
                                field: 0,
                                ty: rc_ty,
                            },
                        ],
                        mutable: true,
                    },
                    mut_rc_ty,
                    O,
                );
                b.effect(
                    bb_body,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: dummy_item(3),
                            link_name: s_rc_drop,
                        },
                        args: vec![rc_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(SO::RcDrop),
                    },
                    O,
                );
            }
            let one = b.op(
                bb_body,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                usize_ty,
                O,
            );
            let next_i = b.op(
                bb_body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p_idx,
                    r: one,
                    ty: usize_ty,
                },
                usize_ty,
                O,
            );
            b.terminate(
                bb_body,
                RTerm::Goto(BlockTarget {
                    block: bb_hdr,
                    args: vec![p_slice, next_i],
                }),
            );
            b.terminate(bb_exit, RTerm::Return(None));
            b.finish()
        };

        let (cand_ok, disq_ok) = run_scan(&build_loop_drop(false, false));
        assert!(
            cand_ok && !disq_ok,
            "inlined drop_in_place<[Option<Rc<Node>>]> loop must keep Vec in packed_arr_vec_types"
        );

        let (_, disq_store) = run_scan(&build_loop_drop(true, false));
        assert!(
            disq_store,
            "StoreThrough on BorrowView derived from NativeVecAsMutPtr must still disqualify"
        );

        let (_, disq_mut_len) = run_scan(&build_loop_drop(false, true));
        assert!(
            disq_mut_len,
            "mutable RawView on Vec.len must still disqualify"
        );

        // 2. Positive: `Vec::drop` inlined into `DropGlue(Holder)` where the `Vec` is a nested field
        //    (`BorrowView([Deref, Field(items)])` + `BorrowView([Deref, Field(items), Field(len)])`).
        let mut hb = FuncBuilder::new(
            dummy_item(10),
            Signature {
                arguments: vec![mut_holder_ty],
                result: unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..Default::default()
                },
            },
        );
        let h0 = FuncBuilder::ENTRY;
        let hp = hb.param(mut_holder_ty, O);
        let vec_field_ref = hb.op(
            h0,
            OpKind::BorrowView {
                root: Root::Value(hp),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: vec_ty,
                    },
                ],
                mutable: true,
            },
            mut_vec_ty,
            O,
        );
        let h_ptr = hb.op(
            h0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dummy_item(2),
                    link_name: s_as_mut_ptr,
                },
                args: vec![vec_field_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecAsMutPtr),
            },
            raw_opt_rc,
            O,
        );
        let h_len_ref = hb.op(
            h0,
            OpKind::BorrowView {
                root: Root::Value(hp),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: vec_ty,
                    },
                    Proj::Field {
                        field: 1,
                        ty: usize_ty,
                    },
                ],
                mutable: false,
            },
            raw_usize,
            O,
        );
        let h_len = hb.op(h0, OpKind::Deref(h_len_ref), usize_ty, O);
        let h_slice = hb.op(
            h0,
            OpKind::SliceView {
                ptr: h_ptr,
                len: h_len,
            },
            raw_slice_opt_rc,
            O,
        );
        let idx0 = hb.op(
            h0,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            usize_ty,
            O,
        );
        hb.effect(
            h0,
            OpKind::Drop {
                root: Root::Value(h_slice),
                path: vec![Proj::Deref, Proj::Index(idx0)],
                glue: DropGlue::Direct(DirectItemRef {
                    item: dummy_item(3),
                    link_name: s_rc_drop,
                }),
            },
            O,
        );
        hb.terminate(h0, RTerm::Return(None));
        let (cand_nested, disq_nested) = run_scan(&hb.finish());
        assert!(
            cand_nested && !disq_nested,
            "nested field Vec::drop inlined into DropGlue(Holder) must keep Vec in packed_arr_vec_types"
        );

        // Inlined `Vec::drop` inside an `enum` variant (`Node::Branch { tag, nodes: Vec<Option<Rc<Node>>> }`):
        // `BorrowView([Deref, Downcast(1), Field(1)])` paired with
        // `Field(Field(Deref(p), Some(1), 1), None, 1)` (Vec.len) must match identically via
        // `resolve_vec_receiver_with_tail` and fail closed on variant/field mismatch.
        let s_leaf = interns.intern_str("Leaf");
        let s_branch = interns.intern_str("Branch");
        let s_tag = interns.intern_str("tag");
        let s_nodes = interns.intern_str("nodes");
        let enum_node_ty = TypeId(17);
        let mut_enum_node_ty = TypeId(18);
        let mut enum_js = JsFacts::plain(enum_node_ty);
        enum_js.is_indirect = true;
        enum_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(TypeDescriptor {
            id: enum_node_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 17,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_leaf,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_nodes),
                                ty: vec_ty,
                                offset: 0,
                            }]),
                        },
                        VariantDescriptor {
                            name: s_branch,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_tag),
                                    ty: usize_ty,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_nodes),
                                    ty: vec_ty,
                                    offset: 4,
                                },
                            ]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align4).with_drop(DropKind::Structural),
            js: enum_js,
        });
        let mut ptr_enum_js = JsFacts::plain(mut_enum_node_ty);
        ptr_enum_js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(TypeDescriptor {
            id: mut_enum_node_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: enum_node_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ptr_enum_js,
        });

        let build_enum_drop = |len_variant: u32, len_field: u32| {
            let mut eb = FuncBuilder::new(
                dummy_item(21),
                Signature {
                    arguments: vec![mut_enum_node_ty],
                    result: unit,
                    abi: AbiSignature::default(),
                },
            );
            let e0 = FuncBuilder::ENTRY;
            let ep = eb.param(mut_enum_node_ty, O);
            let vec_ref = eb.op(
                e0,
                OpKind::BorrowView {
                    root: Root::Value(ep),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 1,
                            ty: vec_ty,
                        },
                    ],
                    mutable: true,
                },
                mut_vec_ty,
                O,
            );
            let e_ptr = eb.op(
                e0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dummy_item(2),
                        link_name: s_as_mut_ptr,
                    },
                    args: vec![vec_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(SO::NativeVecAsMutPtr),
                },
                raw_opt_rc,
                O,
            );
            let deref_enum = eb.op(e0, OpKind::Deref(ep), enum_node_ty, O);
            let vec_val = eb.op(
                e0,
                OpKind::Field {
                    base: deref_enum,
                    variant: Some(len_variant),
                    field: len_field,
                },
                vec_ty,
                O,
            );
            let vec_len = eb.op(
                e0,
                OpKind::Field {
                    base: vec_val,
                    variant: None,
                    field: 1,
                },
                usize_ty,
                O,
            );
            let e_slice = eb.op(
                e0,
                OpKind::SliceView {
                    ptr: e_ptr,
                    len: vec_len,
                },
                raw_slice_opt_rc,
                O,
            );
            let e_idx0 = eb.op(
                e0,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                O,
            );
            eb.effect(
                e0,
                OpKind::Drop {
                    root: Root::Value(e_slice),
                    path: vec![Proj::Deref, Proj::Index(e_idx0)],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: dummy_item(3),
                        link_name: s_rc_drop,
                    }),
                },
                O,
            );
            eb.terminate(e0, RTerm::Return(None));
            eb.finish()
        };

        let run_scan_enum = |func: &Func| -> (bool, bool) {
            let mut candidates = BTreeSet::new();
            let mut disqualified = BTreeSet::new();
            let mut cache = EmbeddedArrVecCache::default();
            scan_func_for_packed_arr_vecs_cached(
                func,
                &interns.types,
                &interns,
                &mut candidates,
                &mut disqualified,
                &mut cache,
            );
            (candidates.contains(&vec_ty), disqualified.contains(&vec_ty))
        };
        let (cand_enum_ok, disq_enum_ok) = run_scan_enum(&build_enum_drop(1, 1));
        assert!(
            cand_enum_ok && !disq_enum_ok,
            "enum-variant field Vec::drop (`Field(Field(Deref(p), Some(1), 1), None, len)`) must keep Vec in packed_arr_vec_types"
        );
        let (cand_enum_bad_var, disq_enum_bad_var) = run_scan_enum(&build_enum_drop(0, 0));
        assert!(
            cand_enum_bad_var && disq_enum_bad_var,
            "mismatched enum variant between as_mut_ptr and len read MUST fail closed"
        );
        let (cand_enum_bad_field, disq_enum_bad_field) = run_scan_enum(&build_enum_drop(1, 0));
        assert!(
            cand_enum_bad_field && disq_enum_bad_field,
            "mismatched field index between as_mut_ptr and len read MUST fail closed"
        );
        let _ = RBlockId(0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests read-only as_ptr loop, escaping as_ptr fail-closed, and VecAppend interception"
    )]
    fn packed_arr_vec_admits_readonly_as_ptr_loop_and_fails_closed_on_escape() {
        use mires_jir_ssa::repr::{FuncBuilder, OpKind, RCallee, RTerm};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, CallSemantic, DefinitionId, ItemId, Signature, StandardOperation,
        };
        use mires_object::jir::types::{
            AdtKind, HeapAllocator, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, PointerForm, StructBoundaryKind, StructCandidate, StructMeta,
            TypeDescriptor, TypeKind,
        };

        let mut interns = Interns::new();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let t_unit = TypeId(1);
        let t_elem = TypeId(2);
        let t_ptr_elem = TypeId(3);
        let t_vec = TypeId(4);
        let t_ref_vec = TypeId(5);
        let t_mut_vec = TypeId(6);
        let t_isize = TypeId(7);
        let s_elem = interns.intern_str("Elem");
        let s_vec = interns.intern_str("Vec");
        let s_as_ptr = interns.intern_str("as_ptr");
        let s_offset = interns.intern_str("offset");
        let s_read = interns.intern_str("read");
        let s_escape = interns.intern_str("escape");
        let s_append = interns.intern_str("append");

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_isize,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(t_isize),
        });
        interns.types.insert(TypeDescriptor {
            id: t_elem,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_elem,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_elem)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_ptr_elem,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_elem,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(t_ptr_elem)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_vec,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: vec![t_elem],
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
        for (tid, mutable) in [(t_ref_vec, false), (t_mut_vec, true)] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_vec,
                    mutable,
                },
                layout: LayoutFacts::sized(4, nz4),
                js: JsFacts::plain(tid),
            });
        }

        let run_case = |escape_ptr: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 88,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_vec, t_mut_vec, t_isize],
                    result: t_elem,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let rv = b.param(t_ref_vec, OriginId(0));
            let mv = b.param(t_mut_vec, OriginId(0));
            let idx = b.param(t_isize, OriginId(0));
            let e = FuncBuilder::ENTRY;
            let p = b.op(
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
                        link_name: s_as_ptr,
                    },
                    args: vec![rv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsPtr),
                },
                t_ptr_elem,
                OriginId(0),
            );
            let p2 = b.op(
                e,
                OpKind::Intrinsic {
                    name: s_offset,
                    types: vec![t_elem],
                    args: vec![p, idx],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                t_ptr_elem,
                OriginId(0),
            );
            let elem = b.op(
                e,
                OpKind::Intrinsic {
                    name: s_read,
                    types: vec![t_elem],
                    args: vec![p2],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                t_elem,
                OriginId(0),
            );
            if escape_ptr {
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 99,
                                },
                                instantiation: 0,
                            },
                            link_name: s_escape,
                        },
                        args: vec![p],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    OriginId(0),
                );
            } else {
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
                            link_name: s_append,
                        },
                        args: vec![mv, mv],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecAppend),
                    },
                    OriginId(0),
                );
            }
            b.terminate(e, RTerm::Return(Some(elem)));
            let func = b.finish();
            let mut candidates = BTreeSet::new();
            let mut disqualified = BTreeSet::new();
            let mut cache = EmbeddedArrVecCache::default();
            scan_func_for_packed_arr_vecs_cached(
                &func,
                &interns.types,
                &interns,
                &mut candidates,
                &mut disqualified,
                &mut cache,
            );
            let intercept = vec_method_intercept(
                &func,
                &interns.types,
                &interns,
                None,
                StandardOperation::VecAppend,
                &[mv, mv],
            );
            (
                candidates.contains(&t_vec),
                disqualified.contains(&t_vec),
                intercept,
            )
        };

        let (cand_ok, disq_ok, intercept_ok) = run_case(false);
        assert!(
            cand_ok && !disq_ok,
            "read-only as_ptr + offset + read + Vec::append must preserve packed_arr_vec"
        );
        assert_eq!(intercept_ok, Some((t_vec, VecMethodIntercept::NativeVec)));

        let (cand_bad, disq_bad, _) = run_case(true);
        assert!(
            cand_bad && disq_bad,
            "escaping as_ptr pointer must disqualify packed_arr_vec"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies HostHashMap/HostHashSet/StdHashMap/StdHashSet and committed rcfree Rc<dyn Trait> drop elision and fail-closed controls"
    )]
    fn host_hash_containers_and_rcfree_dyn_elide_drop_and_fail_closed() {
        use mires_object::jir::types::{
            DropKind, HeapAllocator, LayoutShape, StructBoundaryKind, StructCandidate,
        };
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let nz1 = NonZeroU64::new(1).unwrap();
        let nz4 = NonZeroU64::new(4).unwrap();
        let nz8 = NonZeroU64::new(8).unwrap();

        let u32_ty = TypeId(1);
        let drop_ty = TypeId(2);
        let dyn_ty = TypeId(3);
        let rc_dyn_ty = TypeId(4);
        let holder_rc_dyn = TypeId(5);
        let host_map_clean = TypeId(6);
        let host_map_drop = TypeId(7);
        let host_set_clean = TypeId(8);
        let std_map_clean = TypeId(9);
        let std_set_clean = TypeId(10);
        let std_map_drop_hasher = TypeId(11);

        let s_drop = interns.intern_str("CustomDrop");
        let s_rc = interns.intern_str("Rc");
        let s_holder = interns.intern_str("Holder");
        let s_f = interns.intern_str("f");
        let s_hm = interns.intern_str("HostMap");
        let s_hs = interns.intern_str("HostSet");
        let s_sm = interns.intern_str("StdMap");
        let s_ss = interns.intern_str("StdSet");

        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(u32_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: drop_ty,
            name: Some(s_drop),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_drop,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
            js: JsFacts::plain(drop_ty),
        });
        interns.types.insert(TypeDescriptor {
            id: dyn_ty,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    DefinitionId {
                        crate_id: 1,
                        local_hash: 3,
                    },
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts {
                shape: LayoutShape::Unsized {
                    prefix_size: 0,
                    align: nz1,
                },
                drop: DropKind::None,
            },
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(dyn_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: rc_dyn_ty,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 4,
                },
                args: vec![dyn_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, nz8).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(rc_dyn_ty)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: holder_rc_dyn,
            name: Some(s_holder),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 5,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_holder,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f),
                        ty: rc_dyn_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz8).with_drop(DropKind::Structural),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(holder_rc_dyn)
            },
        });

        for (id, hash, name_s, bk, args) in [
            (
                host_map_clean,
                6u64,
                s_hm,
                StructBoundaryKind::HostHashMap,
                vec![u32_ty, u32_ty],
            ),
            (
                host_map_drop,
                7u64,
                s_hm,
                StructBoundaryKind::HostHashMap,
                vec![u32_ty, drop_ty],
            ),
            (
                host_set_clean,
                8u64,
                s_hs,
                StructBoundaryKind::HostHashSet,
                vec![u32_ty],
            ),
            (
                std_map_clean,
                9u64,
                s_sm,
                StructBoundaryKind::StdHashMap,
                vec![u32_ty, u32_ty, u32_ty],
            ),
            (
                std_set_clean,
                10u64,
                s_ss,
                StructBoundaryKind::StdHashSet,
                vec![u32_ty, u32_ty],
            ),
            (
                std_map_drop_hasher,
                11u64,
                s_sm,
                StructBoundaryKind::StdHashMap,
                vec![u32_ty, u32_ty, drop_ty],
            ),
        ] {
            interns.types.insert(TypeDescriptor {
                id,
                name: Some(name_s),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 3,
                        local_hash: hash,
                    },
                    args,
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: name_s,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: bk,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(8, nz8).with_drop(DropKind::Own),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(id)
                },
            });
        }

        let unreg_heap = HeapPlan::test_unregistered();
        let default_heap = HeapPlan::default();
        let empty_rcfree = BTreeSet::new();
        let with_rcfree_dyn = BTreeSet::from([rc_dyn_ty]);

        assert!(!ty_effectively_needs_drop_for_heap(
            &interns.types,
            host_map_clean,
            &default_heap,
            &empty_rcfree,
        ));
        assert!(!ty_effectively_needs_drop_for_heap(
            &interns.types,
            host_set_clean,
            &default_heap,
            &empty_rcfree,
        ));
        assert!(
            ty_effectively_needs_drop_for_heap(
                &interns.types,
                host_map_drop,
                &unreg_heap,
                &empty_rcfree,
            ),
            "HostHashMap<u32, CustomDrop> MUST fail closed and retain drop obligation"
        );
        assert!(!ty_effectively_needs_drop_for_heap(
            &interns.types,
            std_map_clean,
            &unreg_heap,
            &empty_rcfree,
        ));
        assert!(!ty_effectively_needs_drop_for_heap(
            &interns.types,
            std_set_clean,
            &unreg_heap,
            &empty_rcfree,
        ));
        assert!(
            ty_effectively_needs_drop_for_heap(
                &interns.types,
                std_map_drop_hasher,
                &unreg_heap,
                &empty_rcfree,
            ),
            "StdHashMap<u32, u32, CustomDrop> MUST fail closed and retain drop obligation"
        );
        assert!(
            ty_effectively_needs_drop_for_heap(
                &interns.types,
                std_map_clean,
                &default_heap,
                &empty_rcfree,
            ),
            "StdHashMap when unregistered_box_enabled = false MUST fail closed"
        );
        assert!(
            !ty_effectively_needs_drop_for_heap(
                &interns.types,
                holder_rc_dyn,
                &unreg_heap,
                &with_rcfree_dyn,
            ),
            "struct holding committed rcfree Rc<dyn Trait> must need zero drop / FinalizationRegistry"
        );
        assert!(
            ty_effectively_needs_drop_for_heap(
                &interns.types,
                holder_rc_dyn,
                &unreg_heap,
                &empty_rcfree,
            ),
            "struct holding uncommitted non-noop Rc<dyn Trait> MUST fail closed"
        );
    }

    #[test]
    fn host_payload_opaque_from_js_cannot_forge_dyn_while_raw_from_js_fails_closed() {
        let mut interns = Interns::new();
        let mk_marker = |section| HostPayload::Marker {
            section,
            def: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            helpers: vec![],
        };
        let opaque_to = mk_marker(interns.intern_str("mires.host.opaquetojs"));
        let opaque_from = mk_marker(interns.intern_str("mires.host.opaquefromjs"));
        let raw_to = mk_marker(interns.intern_str("mires.host.rawtojs"));
        let raw_from = mk_marker(interns.intern_str("mires.host.rawfromjs"));
        let extern_payload = HostPayload::Extern(mires_object::jir::BytesId(0));
        let block_payload = HostPayload::Block(mires_object::jir::BytesId(1));

        assert!(
            host_payload_cannot_forge_dyn(&interns, &opaque_to),
            "OpaqueToJs transports a closed-world Rust value without forging a dyn vtable"
        );
        assert!(
            host_payload_cannot_forge_dyn(&interns, &opaque_from),
            "OpaqueFromJs recovers a closed-world Rust value without forging a dyn vtable"
        );
        assert!(
            !host_payload_cannot_forge_dyn(&interns, &raw_to),
            "SOUNDNESS: RawToJs MUST fail closed for dyn vtable forging"
        );
        assert!(
            !host_payload_cannot_forge_dyn(&interns, &raw_from),
            "SOUNDNESS: RawFromJs MUST fail closed for dyn vtable forging"
        );
        assert!(
            !host_payload_cannot_forge_dyn(&interns, &extern_payload),
            "SOUNDNESS: HostPayload::Extern MUST fail closed"
        );
        assert!(
            !host_payload_cannot_forge_dyn(&interns, &block_payload),
            "SOUNDNESS: HostPayload::Block MUST fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs synthetic map-value, nested-Vec, bulk-zeroed, and u8 Vec descriptors to test 32-bit SMI Array promotion and fail-closed TypedArray guards"
    )]
    fn map_value_and_nested_vec_32bit_ints_promote_while_bulk_and_u8_stay_typed_array() {
        use crate::item::{ItemKind, Linkage};
        use mires_jir_ssa::repr::FuncBuilder;
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::origin::{CallerLocation, OriginId};
        use mires_object::jir::semantic::{
            AbiSignature, Body, BodySemantic, CallSemantic, FnBody, ItemId, Signature,
            StandardOperation as SO,
        };
        use mires_object::jir::types::{
            FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts, LayoutFacts, NominalAbi,
            PinnedBoundary, StructBoundaryKind, StructCandidate, StructMeta, TypeDescriptor,
        };
        use std::sync::Arc;

        let mut interns = Interns::new();
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let nz1 = std::num::NonZeroU64::new(1).unwrap();
        let s_vec = interns.intern_str("Vec");
        let s_map = interns.intern_str("HashMap");
        let s_line = interns.intern_str("BufferLine");
        let s_data = interns.intern_str("data");
        let s_op = interns.intern_str("vec_op");

        let t_unit = TypeId(1);
        let t_usize = TypeId(2);
        let t_u32 = TypeId(3);
        let t_u8 = TypeId(4);
        let t_vec_usize = TypeId(5);
        let t_mut_vec_usize = TypeId(6);
        let t_vec_u32 = TypeId(7);
        let t_mut_vec_u32 = TypeId(8);
        let t_vec_u8 = TypeId(9);
        let t_mut_vec_u8 = TypeId(10);
        let t_map_lanes = TypeId(11);
        let t_line = TypeId(12);
        let t_vec_lines = TypeId(13);
        let t_map_bytes = TypeId(14);

        let vec_def = DefinitionId {
            crate_id: 2,
            local_hash: 1,
        };
        let map_def = DefinitionId {
            crate_id: 3,
            local_hash: 2,
        };
        let line_def = DefinitionId {
            crate_id: 1,
            local_hash: 3,
        };

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, nz1),
            js: JsFacts::plain(t_unit),
        });
        for (id, width, size, align) in [
            (t_usize, IntWidth::W32, 4, nz4),
            (t_u32, IntWidth::W32, 4, nz4),
            (t_u8, IntWidth::W8, 1, nz1),
        ] {
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width,
                },
                layout: LayoutFacts::sized(size, align),
                js: JsFacts::plain(id),
            });
        }
        for (vid, mid, elem) in [
            (t_vec_usize, t_mut_vec_usize, t_usize),
            (t_vec_u32, t_mut_vec_u32, t_u32),
            (t_vec_u8, t_mut_vec_u8, t_u8),
        ] {
            interns.types.insert(TypeDescriptor {
                id: vid,
                name: None,
                kind: TypeKind::Adt {
                    def: vec_def,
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
        // `HashMap<usize, Vec<usize>>` and `HashMap<usize, Vec<u8>>`.
        for (mid, val_ty) in [(t_map_lanes, t_vec_usize), (t_map_bytes, t_vec_u8)] {
            interns.types.insert(TypeDescriptor {
                id: mid,
                name: None,
                kind: TypeKind::Adt {
                    def: map_def,
                    args: vec![t_usize, val_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_map,
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::StdHashMap,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(24, nz4),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(mid)
                },
            });
        }
        // `Vec<BufferLine { data: Vec<u32> }>`.
        let mut line_fields = IndexVec::new();
        line_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_data),
            ty: t_vec_u32,
            offset: 0,
        });
        interns.types.insert(TypeDescriptor {
            id: t_line,
            name: None,
            kind: TypeKind::Adt {
                def: line_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_line,
                    fields: line_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_line)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_vec_lines,
            name: None,
            kind: TypeKind::Adt {
                def: vec_def,
                args: vec![t_line],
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
                ..JsFacts::plain(t_vec_lines)
            },
        });

        let mut adt_contained = BTreeSet::new();
        collect_adt_contained_smi_vecs(&interns.types, &interns, &mut adt_contained);
        assert!(
            adt_contained.contains(&t_vec_usize),
            "HashMap<usize, Vec<usize>> value Vec must be collected for SMI evaluation"
        );
        assert!(
            adt_contained.contains(&t_vec_u32),
            "Vec<BufferLine {{ data: Vec<u32> }}> nested Vec must be collected for SMI evaluation"
        );
        assert!(
            !adt_contained.contains(&t_vec_u8),
            "Vec<u8> must NEVER enter smi_arr_adt_contained (stays Uint8Array)"
        );

        let fn_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            fn_item,
            Signature {
                arguments: vec![t_mut_vec_usize, t_usize, t_mut_vec_u32, t_u32],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 4,
                    ..AbiSignature::default()
                },
            },
        );
        let r_lanes = b.param(t_mut_vec_usize, OriginId(0));
        let p_idx = b.param(t_usize, OriginId(0));
        let r_line = b.param(t_mut_vec_u32, OriginId(0));
        let p_u32 = b.param(t_u32, OriginId(0));
        let e = FuncBuilder::ENTRY;
        let mk_callee = |h: u64| RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: h,
                },
                instantiation: 0,
            },
            link_name: s_op,
        };
        // Dynamic lane bucket: insert + push (NO bulk resize/from_elem).
        b.effect(
            e,
            OpKind::Call {
                callee: mk_callee(10),
                args: vec![r_lanes, p_idx, p_idx],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecInsert),
            },
            OriginId(0),
        );
        // Bulk buffer line: vec![0; n] (`NativeVecFromElemZeroed`) + resize + push -> MUST stay Uint32Array!
        let _bulk = b.op(
            e,
            OpKind::Call {
                callee: mk_callee(11),
                args: vec![p_idx],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecFromElemZeroed),
            },
            t_vec_u32,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_callee(12),
                args: vec![r_line, p_u32],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecPush),
            },
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(None));
        let func = b.finish();
        let link_item = LinkItem {
            name: JsName::new("test_fn".to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: crate::item::ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from("test_fn"),
                    Some(fn_item),
                ),
                Body::Function(FnBody {
                    item: fn_item,
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                    signature: func.sig.clone(),
                }),
                crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                Arc::new(interns.clone()),
            ),
        };
        let mut promoted = BTreeSet::new();
        let mut disq = BTreeSet::new();
        let mut cache = EmbeddedSmiVecCache::default();
        scan_func_for_smi_arr_vecs_cached(
            &link_item,
            &func,
            &interns.types,
            &interns,
            &mut promoted,
            &mut disq,
            &mut cache,
        );
        assert!(
            adt_contained.contains(&t_vec_usize)
                && promoted.contains(&t_vec_usize)
                && !disq.contains(&t_vec_usize),
            "HashMap<usize, Vec<usize>> with VecInsert must promote to SMI array"
        );
        assert!(
            disq.contains(&t_vec_u32),
            "FAIL-CLOSED: bulk-initialized Vec<u32> (NativeVecFromElemZeroed) must stay Uint32Array"
        );
    }
}
