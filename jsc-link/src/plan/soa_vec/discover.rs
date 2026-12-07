//! Candidate discovery, nested flat-aggregate extraction, and SoA layout assignment.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;

use rcgjs_object::index_vec::IndexVec;

use crate::analysis::heap::{global_vec_elem_ty, is_direct_global_vec_ty, HeapPlan};
use crate::analysis::reach::{self, InterceptedOpPolicy};
use crate::analysis::type_escape::{
    audit_post_ssa_boundaries, descriptor_escape_flags, func_referenced_types,
    is_root_or_js_boundary_item, transparent_step, visit_reachable_types, ChildTypeMode,
    PostSsaBoundaryAudit, TypeCycleGuard, TypeEscapeFlags,
};
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, Op, Proj, Root, ValueId};
use crate::jir::semantic::{Body, BodySemantic, StandardOperation};
use crate::jir::types::{
    AdtKind, BoundaryKind, EnumRepr, FieldKey, FloatWidth, IntWidth, IteratorIdentity, NominalAbi,
    RepresentationCandidate, TypeId, TypeKind, TypeTable,
};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::names::NamePool;

use super::audit::{audit_const_tree_with, ConstTreeAuditCx, SoaFuncAuditor};
use super::{
    soa_debug, CandidateSet, CandidateShape, SoaAggregate, SoaAggregateKind, SoaChild,
    SoaChildKind, SoaColIdx, SoaField, SoaFieldKey, SoaFields, SoaLayout, SoaPlan, SoaScalar,
    MAX_SOA_DEPTH, MAX_SOA_FIELDS, MIN_SOA_FIELDS,
};

/// Phase 1: discover every structurally eligible `T` appearing as `Vec<T, Global>` in an
/// effective-live JIR function.
pub(super) fn discover_candidates<F: std::borrow::Borrow<Func>, V>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    effective_live: &BTreeSet<JsName>,
    heap: &HeapPlan,
) -> CandidateSet {
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str);
    let debug = soa_debug();
    let mut state = CandidateSet::default();

    for name in effective_live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if repr_bodies.contains_key(name) || item.kind != ItemKind::Fn {
            continue;
        }
        let Some(Ok(func)) = funcs.get(name) else {
            continue;
        };
        let func: &Func = func.borrow();
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if reach::item_standard_op(item).is_some_and(|op| op_policy.is_intercepted_native_vec(op)) {
            continue;
        }
        let types = &interns.types;
        for ty in func_referenced_types(func) {
            if !is_direct_global_vec_ty(types, ty) {
                continue;
            }
            let Some(raw_elem) = global_vec_elem_ty(types, ty) else {
                continue;
            };
            let elem_ty = types.peeled(raw_elem);
            if state.disqualified.contains(&elem_ty) {
                continue;
            }
            match extract_candidate_shape(types, interns, elem_ty, heap) {
                Some(shape) => {
                    if let Some(existing) = state.candidates.get(&elem_ty) {
                        if existing != &shape {
                            if debug {
                                eprintln!(
                                    "[soa] disqualify {:?} (shape mismatch in {})",
                                    elem_ty, name
                                );
                            }
                            state.disqualify(elem_ty);
                        }
                    } else {
                        if debug {
                            let fields_dbg: Vec<String> = shape
                                .fields
                                .iter()
                                .map(|f| format!("{}:{:?}", f.col_name, f.scalar))
                                .collect();
                            let ty_name = types
                                .get(elem_ty)
                                .and_then(|d| d.name)
                                .and_then(|s| interns.str(s))
                                .unwrap_or("<anon>");
                            eprintln!(
                                "[soa] candidate {} ({:?}) from {} ({} cols: [{}])",
                                ty_name,
                                elem_ty,
                                name,
                                shape.fields.len(),
                                fields_dbg.join(", ")
                            );
                        }
                        state.candidates.insert(elem_ty, shape);
                    }
                }
                None => state.disqualify(elem_ty),
            }
        }
    }

    state
}

/// Phase 2: whole-program fail-closed audit across every effective-live item.
pub(super) fn audit_live_items<F: std::borrow::Borrow<Func>, V>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    effective_live: &BTreeSet<JsName>,
    opts: &Opts,
    heap: &HeapPlan,
    state: &mut CandidateSet,
) {
    let debug = soa_debug();

    // 2a. Whole-program item-boundary audit via shared `TypeEscapeAudit` (exports, roots,
    //     imports, vtables, boundary statics, `repr_bodies`, declined functions, missing interns).
    let boundary_audit = match audit_post_ssa_boundaries(
        table,
        funcs,
        repr_bodies,
        effective_live,
        opts,
        |name, item| match item.kind {
            ItemKind::Fn => is_known_synthesized_fn(name),
            _ => is_known_synthesized_static(name, item),
        },
    ) {
        PostSsaBoundaryAudit::Complete(audit) => audit,
        PostSsaBoundaryAudit::OpaqueItem { item, reason } => {
            if debug {
                eprintln!("[soa] CLEAR ALL: {reason} ({item})");
            }
            state.candidates.clear();
            return;
        }
    };
    let boundary_flagged: Vec<TypeId> = state
        .candidates
        .keys()
        .copied()
        .filter(|&ty| boundary_audit.is_soa_boundary_disqualified(ty))
        .collect();
    for ty in boundary_flagged {
        if debug {
            eprintln!(
                "[soa] disqualify {:?} (boundary audit: {:?})",
                ty,
                boundary_audit.flags(ty)
            );
        }
        state.disqualify(ty);
    }
    if state.candidates.is_empty() {
        return;
    }

    // 2b. Per-item SoA-specific audits: internal `Static` `ConstTree` initializers, cross-crate
    //     shape consistency, `SliceSort` bodies, and intra-function SSA op auditing.
    let op_policy = InterceptedOpPolicy::from_heap(heap, heap.fat_str);
    for name in effective_live {
        if state.candidates.is_empty() {
            break;
        }
        let Some(item) = table.get(name) else {
            continue;
        };
        if repr_bodies.contains_key(name) {
            continue;
        }

        if item.kind == ItemKind::Static {
            if !is_root_or_js_boundary_item(item, opts) {
                if let (Some(static_body), Some(interns)) = (
                    item.jir.body().and_then(Body::as_static),
                    item.jir.interns(),
                ) {
                    let types = &interns.types;
                    let mut to_disqualify = BTreeSet::new();
                    let res_ty = static_body.ty;
                    if let Some(t) = is_soa_elem(types, res_ty, &state.candidates)
                        .or_else(|| is_soa_slice(types, res_ty, &state.candidates))
                        .or_else(|| is_soa_vec(types, res_ty, &state.candidates))
                        .or_else(|| is_soa_elem_ptr(types, res_ty, &state.candidates))
                        .or_else(|| is_soa_slice_ptr(types, res_ty, &state.candidates))
                    {
                        to_disqualify.insert(t);
                    } else {
                        audit_const_tree_with(
                            ConstTreeAuditCx {
                                table,
                                types,
                                interns,
                                candidates: &state.candidates,
                                op_policy,
                            },
                            &static_body.init,
                            res_ty,
                            1,
                            &mut to_disqualify,
                        );
                    }
                    for t in to_disqualify {
                        if debug {
                            eprintln!("[soa] disqualify {:?} (static init in {})", t, name);
                        }
                        state.disqualify(t);
                    }
                }
            }
            continue;
        }

        if item.kind != ItemKind::Fn {
            continue;
        }
        let Some(Ok(func)) = funcs.get(name) else {
            continue;
        };
        let func: &Func = func.borrow();
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        let types = &interns.types;

        // Consistency check across every live item whose TypeTable defines a candidate `elem_ty`.
        let mismatch: Vec<TypeId> = state
            .candidates
            .iter()
            .filter_map(|(&elem_ty, expected)| {
                types.get(elem_ty)?;
                let got = extract_candidate_shape(types, interns, elem_ty, heap);
                (got.as_ref() != Some(expected)).then_some(elem_ty)
            })
            .collect();
        for ty in mismatch {
            if debug {
                eprintln!(
                    "[soa] disqualify {:?} (cross-crate shape mismatch in {})",
                    ty, name
                );
            }
            state.disqualify(ty);
        }
        if state.candidates.is_empty() {
            break;
        }

        if let Some(BodySemantic::Standard(
            StandardOperation::SliceSort | StandardOperation::SliceSortCmp,
        )) = item.jir.body().and_then(Body::semantic)
        {
            state.disqualify_func_mentions(name, func, types, "slice_sort_body");
            continue;
        }

        SoaFuncAuditor {
            fn_name: name,
            func,
            types,
            interns,
            table,
            funcs,
            repr_bodies,
            op_policy,
            state,
        }
        .audit();
    }
}

/// Phase 3: allocate collision-free helper names via [`NamePool`] and build [`SoaPlan`].
pub(super) fn assign_soa_layouts(
    table: &BTreeMap<JsName, LinkItem>,
    candidates: BTreeMap<TypeId, CandidateShape>,
) -> SoaPlan {
    if soa_debug() {
        for (ty, shape) in &candidates {
            let fields_dbg: Vec<String> = shape
                .fields
                .iter()
                .map(|f| format!("{}:{:?}", f.col_name, f.scalar))
                .collect();
            eprintln!("[soa] SELECTED {:?}: [{}]", ty, fields_dbg.join(", "));
        }
    }

    let prefix = NamePool::from_table(table).alloc_unused_prefix("$__mires_soa_");
    let mut layouts = BTreeMap::new();
    for (idx, (elem_ty, shape)) in candidates.into_iter().enumerate() {
        let id = idx as u32;
        let elem_bytes = shape.elem_size.get();
        let min_cap: u64 = if elem_bytes == 1 {
            8
        } else if elem_bytes <= 1024 {
            4
        } else {
            1
        };
        let max_elems: u64 = 2_147_483_647u64 / elem_bytes;
        let layout = SoaLayout {
            elem_ty,
            root: shape.root,
            fields: SoaFields::from(shape.fields),
            elem_size: shape.elem_size,
            min_cap,
            max_elems,
            id,
            empty_name: JsName::new(format!("{prefix}e{id}")),
            alloc_name: JsName::new(format!("{prefix}alloc_{id}")),
            zeroed_name: JsName::new(format!("{prefix}zeroed_{id}")),
            grow_name: JsName::new(format!("{prefix}grow_{id}")),
            reserve_name: JsName::new(format!("{prefix}res_{id}")),
            try_reserve_name: JsName::new(format!("{prefix}try_res_{id}")),
            shrink_name: JsName::new(format!("{prefix}shrink_{id}")),
            copy_name: JsName::new(format!("{prefix}copy_{id}")),
        };
        layouts.insert(elem_ty, layout);
    }

    SoaPlan::new(layouts)
}

pub(super) fn is_known_synthesized_fn(name: &str) -> bool {
    crate::lower::js::i64_pair::HELPER_NAMES.contains(&name)
}

pub(super) fn is_known_synthesized_static(name: &str, item: &LinkItem) -> bool {
    crate::lower::js::i64_pair::HELPER_NAMES.contains(&name)
        || (item.jir.summary().is_none() && item.jir.interns().is_none())
}

pub(super) fn extract_candidate_shape(
    types: &TypeTable,
    interns: &Interns,
    elem_ty: TypeId,
    heap: &HeapPlan,
) -> Option<CandidateShape> {
    let desc = types.get(elem_ty)?;
    let elem_size = NonZeroU64::new(desc.layout.size()?)?;

    let mut fields: IndexVec<SoaColIdx, SoaField> = IndexVec::new();
    let mut path = Vec::new();
    let mut visiting = BTreeSet::new();
    let root = extract_aggregate(
        types,
        interns,
        elem_ty,
        0,
        heap,
        &mut fields,
        &mut path,
        &mut visiting,
    )?;

    if !(MIN_SOA_FIELDS..=MAX_SOA_FIELDS).contains(&fields.len()) {
        return None;
    }

    Some(CandidateShape {
        elem_ty,
        root,
        fields,
        elem_size,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive aggregate flattener threads path, columns, and cycle guard"
)]
pub(super) fn extract_aggregate(
    types: &TypeTable,
    interns: &Interns,
    agg_ty: TypeId,
    depth: usize,
    heap: &HeapPlan,
    cols: &mut IndexVec<SoaColIdx, SoaField>,
    path: &mut Vec<u32>,
    visiting: &mut BTreeSet<TypeId>,
) -> Option<SoaAggregate> {
    if depth >= MAX_SOA_DEPTH || !visiting.insert(agg_ty) {
        return None;
    }
    let desc = types.get(agg_ty)?;
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.layout.has_own_drop()
        || !desc.js.is_indirect
        || desc.js.unsized_tail.is_some()
        || desc.js.transparent.is_some()
        || desc.js.crosses_transparent_union
        || desc.candidate().is_special_repr()
        || desc.iterator() != IteratorIdentity::None
        || desc.boundary_kind() != BoundaryKind::None
        || desc.abi() != NominalAbi::Rust
        || !descriptor_escape_flags(desc, interns).is_empty()
    {
        visiting.remove(&agg_ty);
        return None;
    }

    let (agg_kind, raw_fields) = match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => (SoaAggregateKind::Struct, fields.as_slice()),
        TypeKind::Tuple(elems) => (
            SoaAggregateKind::Tuple {
                total_fields: elems.len(),
            },
            desc.js.fields.as_slice(),
        ),
        _ => {
            visiting.remove(&agg_ty);
            return None;
        }
    };

    if let SoaAggregateKind::Tuple { total_fields } = agg_kind {
        if raw_fields.len() != total_fields {
            visiting.remove(&agg_ty);
            return None;
        }
    }

    let mut children = Vec::new();
    let mut field_to_child = BTreeMap::new();
    for (fi, field) in raw_fields.iter().enumerate() {
        if types.is_zst(field.ty) {
            continue;
        }
        let key = match agg_kind {
            SoaAggregateKind::Tuple { .. } => SoaFieldKey::TuplePos(fi as u32),
            SoaAggregateKind::Struct => {
                let key_name = match field.key {
                    FieldKey::Name(id) => interns.str(id)?.to_owned(),
                    FieldKey::Index(i) => format!("_{i}"),
                    FieldKey::Transparent => {
                        visiting.remove(&agg_ty);
                        return None;
                    }
                };
                SoaFieldKey::StructProp(key_name)
            }
        };
        path.push(fi as u32);
        let child_kind = if let Some(scalar) =
            classify_raw_scalar(types, interns, field.ty, agg_ty, fi as u32, heap)
        {
            if cols.len() >= MAX_SOA_FIELDS {
                path.pop();
                visiting.remove(&agg_ty);
                return None;
            }
            let non_zero_zeroed =
                match value::zero_value_for_heap(types, interns, field.ty, false, false) {
                    Some(mires_jsast::jsast::Expr::Num(n)) if n != 0.0 && n.is_finite() => {
                        Some(n as i64)
                    }
                    _ => None,
                };
            let next_col = cols.next_idx();
            let col_idx = cols.push(SoaField {
                field_path: path.clone(),
                col_name: format!("f{}", next_col.as_u32()),
                ty: field.ty,
                scalar,
                non_zero_zeroed,
            });
            SoaChildKind::Leaf { col_idx }
        } else if depth + 1 < MAX_SOA_DEPTH {
            let Some(sub) = extract_aggregate(
                types,
                interns,
                field.ty,
                depth + 1,
                heap,
                cols,
                path,
                visiting,
            ) else {
                path.pop();
                visiting.remove(&agg_ty);
                return None;
            };
            SoaChildKind::Nested(Box::new(sub))
        } else {
            path.pop();
            visiting.remove(&agg_ty);
            return None;
        };
        path.pop();
        let child_idx = children.len();
        field_to_child.insert(fi as u32, child_idx);
        children.push(SoaChild {
            field_idx: fi as u32,
            key,
            ty: field.ty,
            kind: child_kind,
        });
    }

    visiting.remove(&agg_ty);
    if children.is_empty() {
        return None;
    }

    Some(SoaAggregate {
        ty: agg_ty,
        kind: agg_kind,
        children,
        field_to_child,
    })
}

pub(super) fn classify_raw_scalar(
    types: &TypeTable,
    interns: &Interns,
    field_ty: TypeId,
    owner_struct_ty: TypeId,
    field_idx: u32,
    heap: &HeapPlan,
) -> Option<SoaScalar> {
    let mut cur = field_ty;
    let mut leaf = None;
    let mut seen = TypeCycleGuard::default();
    while seen.insert(cur) {
        let desc = types.get(cur)?;
        if !desc.layout.is_sized()
            || desc.layout.is_zst()
            || desc.layout.needs_drop()
            || desc.layout.has_own_drop()
            || desc.js.crosses_transparent_union
            || desc.boundary_kind() != BoundaryKind::None
            || desc.candidate().is_special_repr()
            || matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                }
            )
            || descriptor_escape_flags(desc, interns)
                .intersects(TypeEscapeFlags::HOST_BOUNDARY | TypeEscapeFlags::UNSAFE_CELL)
        {
            return None;
        }
        if let Some(next) = transparent_step(desc) {
            cur = next;
            continue;
        }
        if desc.js.transparent.is_some() || matches!(desc.kind, TypeKind::Pattern(_)) {
            return None;
        }
        leaf = Some(desc);
        break;
    }
    let desc = leaf?;
    match (&desc.kind, types.enum_repr(desc.id)) {
        (TypeKind::Float(FloatWidth::F64), _) => Some(SoaScalar::F64),
        (TypeKind::Float(FloatWidth::F32), _) => Some(SoaScalar::F32),
        (
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            _,
        ) => Some(SoaScalar::I32),
        (
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            _,
        ) => {
            if heap.smi_u32_fields.contains(&(owner_struct_ty, field_idx)) {
                Some(SoaScalar::SmiU32)
            } else {
                Some(SoaScalar::U32)
            }
        }
        (
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W16,
            },
            _,
        ) => Some(SoaScalar::I16),
        (
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            _,
        ) => Some(SoaScalar::U16),
        (
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            },
            _,
        ) => Some(SoaScalar::I8),
        (
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            _,
        ) => Some(SoaScalar::U8),
        (TypeKind::Bool, _) => Some(SoaScalar::Bool),
        (TypeKind::Char, _) => Some(SoaScalar::U32),
        (
            TypeKind::Adt {
                kind: AdtKind::Enum { .. },
                ..
            },
            Some(EnumRepr::Number { width, signed }),
        ) => match (width, signed) {
            (IntWidth::W8, false) => Some(SoaScalar::U8),
            (IntWidth::W8, true) => Some(SoaScalar::I8),
            (IntWidth::W16, false) => Some(SoaScalar::U16),
            (IntWidth::W16, true) => Some(SoaScalar::I16),
            (IntWidth::W32, false) => Some(SoaScalar::U32),
            (IntWidth::W32, true) => Some(SoaScalar::I32),
            _ => None,
        },
        (
            TypeKind::Adt {
                kind: AdtKind::Enum { variants, .. },
                ..
            },
            Some(EnumRepr::IntTag { fieldless: true }),
        ) => match desc.layout.size() {
            Some(1) if variants.len() <= u8::MAX as usize + 1 => Some(SoaScalar::U8),
            Some(2) if variants.len() <= u16::MAX as usize + 1 => Some(SoaScalar::U16),
            Some(4) if variants.len() <= u32::MAX as usize => Some(SoaScalar::U32),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn is_soa_elem(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    let p = types.peeled(ty);
    candidates.contains_key(&p).then_some(p)
}

pub(super) fn is_soa_vec(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    if !is_direct_global_vec_ty(types, ty) {
        return None;
    }
    let elem = global_vec_elem_ty(types, ty)?;
    is_soa_elem(types, elem, candidates)
}

pub(super) fn is_soa_slice(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    match value::kind(types, types.peeled(ty)) {
        Some(TypeKind::Slice(elem)) => is_soa_elem(types, *elem, candidates),
        _ => None,
    }
}

pub(super) fn is_soa_elem_ptr(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    let pointee = value::pointee_of(types, ty)?;
    is_soa_elem(types, pointee, candidates)
}

pub(super) fn is_soa_slice_ptr(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
) -> Option<TypeId> {
    let pointee = value::pointee_of(types, ty)?;
    is_soa_slice(types, pointee, candidates)
}

/// Collects every candidate `T` reachable anywhere in `ty` (by value, pointer, slice, or container).
pub(super) fn collect_any_soa_mentions(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
    out: &mut BTreeSet<TypeId>,
) {
    types.visit_types(
        ty,
        rcgjs_object::jir::types::TypeWalk::WithAdtArgs,
        &mut |current| {
            let peeled = types.peeled(current);
            if candidates.contains_key(&peeled) {
                out.insert(peeled);
            }
        },
    );
}

/// Collects every candidate `T` appearing in `ty` through an SoA-represented form (`Vec<T>`,
/// `[T]`, `&T`, `&mut T`, `*const T`, `*mut T`), excluding standalone by-value `T`.
pub(super) fn collect_soa_container_or_ptr_mentions(
    types: &TypeTable,
    ty: TypeId,
    candidates: &BTreeMap<TypeId, CandidateShape>,
    out: &mut BTreeSet<TypeId>,
) {
    let mut visited = BTreeSet::new();
    visit_reachable_types(
        [ty],
        |cur| types.get(cur),
        None,
        ChildTypeMode::Structural,
        &mut visited,
        |cur, desc| {
            if let Some(t) = is_soa_vec(types, cur, candidates)
                .or_else(|| is_soa_slice(types, cur, candidates))
                .or_else(|| is_soa_elem_ptr(types, cur, candidates))
                .or_else(|| is_soa_slice_ptr(types, cur, candidates))
            {
                out.insert(t);
                return false;
            }
            if let Some(desc) = desc {
                if let TypeKind::Adt { args, .. } = &desc.kind {
                    if desc.candidate() == RepresentationCandidate::Vec
                        || desc.candidate() == RepresentationCandidate::Box
                    {
                        if let Some(&first) = args.first() {
                            collect_any_soa_mentions(types, first, candidates, out);
                        }
                    }
                }
            }
            true
        },
    );
}

/// Resolves the `Vec<T, Global>` type targeted by a `StandardOperation` call.
pub(super) fn call_vec_ty(
    func: &Func,
    types: &TypeTable,
    op: &Op,
    operation: StandardOperation,
    args: &[ValueId],
) -> Option<TypeId> {
    match operation {
        StandardOperation::NativeVecNew
        | StandardOperation::NativeVecWithCapacity
        | StandardOperation::NativeVecFromElemZeroed
        | StandardOperation::NativeVecFromArray
        | StandardOperation::NativeVecFromRawParts => {
            let res = op.result?;
            Some(func.values.get(res)?.ty)
        }
        StandardOperation::NativeVecIntoBoxedSlice => {
            let &v0 = args.first()?;
            Some(func.values.get(v0)?.ty)
        }
        _ => {
            let &v0 = args.first()?;
            let arg_ty = func.values.get(v0)?.ty;
            value::pointee_of(types, arg_ty)
        }
    }
}

pub(super) fn place_final_ty(
    func: &Func,
    types: &TypeTable,
    root: Root,
    path: &[Proj],
) -> Option<TypeId> {
    let mut cur = func.root_ty(root)?;
    for step in path {
        match step {
            Proj::Deref => cur = value::pointee_of(types, cur)?,
            Proj::Field { ty, .. } => cur = *ty,
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                cur = match value::kind(types, types.peeled(cur)) {
                    Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => *element,
                    _ => return None,
                };
            }
            Proj::Subslice { .. } | Proj::Downcast { .. } => {}
        }
    }
    Some(cur)
}
