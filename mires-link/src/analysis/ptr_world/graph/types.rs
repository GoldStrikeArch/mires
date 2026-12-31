//! Cross-crate structural type hashing and pointer-carrier type classification helpers for
//! pointer-world graph extraction and verification.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, OpKind, Proj, Root, ValueId};
use mires_object::jir::hash::Hasher128;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    CastKind, ConstTree, DefinitionId, StaticPath, StaticStep, UnaryOp,
};
use mires_object::jir::types::{
    AdtKind, FieldDescriptor, FieldIdx, FloatWidth, IntWidth, NominalAbi, SigDescriptor,
    TypeDescriptor, TypeId, TypeKind, TypeTable, VariantIdx,
};

use crate::lower::js::value;

use super::super::PtrNode;

pub(super) fn leaf_unsized_tail_ty(table: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    for _ in 0..16 {
        let peeled = table.peeled(ty);
        match table.get(peeled).map(|d| &d.kind) {
            Some(TypeKind::Slice(_) | TypeKind::Str) => return Some(peeled),
            Some(TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            }) => {
                let last = fields.last()?;
                ty = last.ty;
            }
            Some(TypeKind::Tuple(elems)) => {
                ty = *elems.last()?;
            }
            _ => return None,
        }
    }
    None
}

#[inline]
fn finish_u128(h: &Hasher128) -> u128 {
    let d = h.finish();
    (u128::from(d.hi) << 64) | u128::from(d.lo)
}

/// Deterministic iterative structural hash of a peeled [`TypeId`] (cross-crate canonical).
pub(in crate::analysis::ptr_world) fn type_structural_hash(table: &TypeTable, ty: TypeId) -> u128 {
    let mut h = Hasher128::new();
    let mut stack: Vec<(TypeId, u8)> = vec![(ty, 0)];
    let mut seen: BTreeMap<TypeId, u32> = BTreeMap::new();
    let mut steps: u32 = 0;
    while let Some((cur, depth)) = stack.pop() {
        let p = table.peeled(cur);
        if depth >= 12 || steps >= 128 {
            h.write(&[0xfe]);
            continue;
        }
        if let Some(&id) = seen.get(&p) {
            h.write(&[0xfd]);
            h.write(&id.to_le_bytes());
            continue;
        }
        seen.insert(p, steps);
        steps += 1;
        match table.get(p).map(|d| &d.kind) {
            Some(TypeKind::Bool) => h.write(&[1]),
            Some(TypeKind::Char) => h.write(&[2]),
            Some(TypeKind::Integer { signed, width }) => {
                h.write(&[3, u8::from(*signed)]);
                h.write(&width.bits().to_le_bytes());
            }
            Some(TypeKind::Float(fw)) => h.write(&[4, *fw as u8]),
            Some(TypeKind::Str) => h.write(&[5]),
            Some(TypeKind::Never) => h.write(&[6]),
            Some(TypeKind::Tuple(elems)) => {
                h.write(&[7]);
                h.write(&(elems.len() as u32).to_le_bytes());
                for &e in elems.iter().rev() {
                    stack.push((e, depth + 1));
                }
            }
            Some(TypeKind::Array { element, length }) => {
                h.write(&[8]);
                h.write(&length.to_le_bytes());
                stack.push((*element, depth + 1));
            }
            Some(TypeKind::Slice(elem)) => {
                h.write(&[9]);
                stack.push((*elem, depth + 1));
            }
            Some(TypeKind::Reference { pointee, mutable }) => {
                h.write(&[10, u8::from(*mutable)]);
                stack.push((*pointee, depth + 1));
            }
            Some(TypeKind::RawPointer { pointee, mutable }) => {
                h.write(&[11, u8::from(*mutable)]);
                stack.push((*pointee, depth + 1));
            }
            Some(TypeKind::Adt { def, args, .. }) => {
                h.write(&[12]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
                h.write(&(args.len() as u32).to_le_bytes());
                for &a in args.iter().rev() {
                    stack.push((a, depth + 1));
                }
            }
            Some(TypeKind::Pattern(inner)) => {
                h.write(&[13]);
                stack.push((*inner, depth + 1));
            }
            Some(TypeKind::Opaque) => h.write(&[14]),
            Some(TypeKind::FnDef { def, .. }) => {
                h.write(&[15]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
            }
            Some(TypeKind::FnPtr { .. }) => h.write(&[16]),
            Some(TypeKind::Dynamic { principal, auto }) => {
                h.write(&[17]);
                if let Some(key) = principal {
                    h.write(&[1]);
                    h.write(&key.def.crate_id.to_le_bytes());
                    h.write(&key.def.local_hash.to_le_bytes());
                    h.write(&key.args_hash.to_le_bytes());
                } else {
                    h.write(&[0]);
                }
                h.write(&(auto.len() as u32).to_le_bytes());
                for d in auto {
                    h.write(&d.crate_id.to_le_bytes());
                    h.write(&d.local_hash.to_le_bytes());
                }
            }
            Some(TypeKind::Closure { def, upvars, .. })
            | Some(TypeKind::CoroutineClosure { def, upvars }) => {
                h.write(&[18]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
                h.write(&(upvars.len() as u32).to_le_bytes());
                for &u in upvars.iter().rev() {
                    stack.push((u, depth + 1));
                }
            }
            Some(TypeKind::Coroutine(_)) => h.write(&[19]),
            Some(TypeKind::Foreign(def)) => {
                h.write(&[20]);
                h.write(&def.crate_id.to_le_bytes());
                h.write(&def.local_hash.to_le_bytes());
            }
            None => h.write(&[0]),
        }
    }
    finish_u128(&h)
}

pub(super) fn sig_types_structural_hash(
    table: &TypeTable,
    inputs: &[TypeId],
    output: TypeId,
) -> u128 {
    let mut h = Hasher128::new();
    h.write(&(inputs.len() as u32).to_le_bytes());
    for &inp in inputs {
        let th = type_structural_hash(table, inp);
        h.write(&th.to_le_bytes());
    }
    let oh = type_structural_hash(table, output);
    h.write(&oh.to_le_bytes());
    finish_u128(&h)
}

pub(super) fn sig_structural_hash(table: &TypeTable, sig: &SigDescriptor) -> u128 {
    sig_types_structural_hash(table, &sig.inputs, sig.output)
}

pub(crate) fn static_name_hash(name: &str) -> u128 {
    let mut h = Hasher128::new();
    h.write(name.as_bytes());
    finish_u128(&h)
}

const MAX_W2_STATIC_BYTES: usize = 1_048_576;

pub(super) fn is_pure_w2_static_scalar_ty(table: &TypeTable, ty: TypeId) -> bool {
    let p = table.peeled(ty);
    if table.crosses_transparent_union(ty) || table.is_indirect(p) {
        return false;
    }
    matches!(
        table.get(p).map(|d| &d.kind),
        Some(
            TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer {
                    width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32 | IntWidth::W64,
                    ..
                }
                | TypeKind::Float(FloatWidth::F32 | FloatWidth::F64)
        )
    )
}

/// Returns `true` when `ty` (after transparent peeling, e.g. `NonNull<[u8]>`) is a fat raw
/// pointer to a byte slice (`*const [u8]`, `*mut [u8]`, `*const [i8]`, `*mut [i8]`).
pub(in crate::analysis::ptr_world) fn ty_is_w2_byte_slice_raw_ptr(
    table: &TypeTable,
    ty: TypeId,
) -> bool {
    let p = table.peeled(ty);
    let Some(TypeKind::RawPointer { pointee, .. }) = table.get(p).map(|d| &d.kind) else {
        return false;
    };
    let pp = table.peeled(*pointee);
    match table.get(pp).map(|d| &d.kind) {
        Some(TypeKind::Slice(el)) => is_byte_scalar_ty(table, *el),
        _ => false,
    }
}

/// Encodes a pure, relocation-free scalar/array/struct constant initializer into its exact
/// little-endian byte image and alignment (`>= 8`) for `__rt.w2_static(new Uint8Array(...), align)`.
///
/// Shared single source of truth across `extract_static_into`, `verify.rs`, and `constant.rs`.
pub(crate) fn encode_w2_static_bytes(
    table: &TypeTable,
    tree: &ConstTree,
    ty: TypeId,
) -> Option<(Vec<u8>, u64)> {
    if table.crosses_transparent_union(ty) {
        return None;
    }
    let desc = table.get(ty)?;
    if !desc.layout.is_sized() || desc.layout.is_zst() {
        return None;
    }
    let total_size = usize::try_from(desc.layout.size()?).ok()?;
    if total_size == 0 || total_size > MAX_W2_STATIC_BYTES {
        return None;
    }
    let align = desc.layout.align().unwrap_or(1).max(8);
    if !align.is_power_of_two() || align > 268_435_456 {
        return None;
    }
    let mut buf = vec![0u8; total_size];
    let mut stack: Vec<(&ConstTree, TypeId, usize, u8)> = vec![(tree, ty, 0, 0)];
    while let Some((cur_tree, mut cur_ty, off, depth)) = stack.pop() {
        if depth > 24 {
            return None;
        }
        // Peel transparent wrappers and pattern types without crossing transparent unions.
        let mut active_tree = cur_tree;
        for _ in 0..16 {
            if table.crosses_transparent_union(cur_ty) {
                return None;
            }
            let d = table.get(cur_ty)?;
            if let Some(inner) = d.js.transparent {
                if let ConstTree::Aggregate(fields) = active_tree {
                    let inner_is_agg = table.get(table.peeled(inner.ty)).is_some_and(|id| {
                        matches!(
                            id.kind,
                            TypeKind::Adt {
                                kind: AdtKind::Struct { .. } | AdtKind::Union { .. },
                                ..
                            } | TypeKind::Tuple(_)
                                | TypeKind::Array { .. }
                                | TypeKind::Closure { .. }
                                | TypeKind::CoroutineClosure { .. }
                        )
                    });
                    if !inner_is_agg {
                        if let TypeKind::Adt {
                            kind:
                                AdtKind::Struct {
                                    fields: sfields, ..
                                },
                            ..
                        } = &d.kind
                        {
                            if fields.len() == sfields.len() {
                                active_tree = fields.get(inner.field.as_usize())?;
                            }
                        }
                    }
                }
                cur_ty = inner.ty;
                continue;
            }
            if let TypeKind::Pattern(base) = d.kind {
                cur_ty = base;
                continue;
            }
            break;
        }
        let d = table.get(cur_ty)?;
        if d.layout.is_zst() {
            match active_tree {
                ConstTree::Unit => continue,
                ConstTree::Aggregate(fields) if fields.is_empty() => continue,
                ConstTree::Aggregate(_)
                | ConstTree::Scalar { .. }
                | ConstTree::Str(_)
                | ConstTree::Variant { .. }
                | ConstTree::Reference(_)
                | ConstTree::Slice(_)
                | ConstTree::Global { .. }
                | ConstTree::Dyn { .. }
                | ConstTree::Address(_)
                | ConstTree::SliceAddress { .. }
                | ConstTree::StaticField { .. }
                | ConstTree::StaticSlice { .. }
                | ConstTree::ConstSlot { .. } => return None,
            }
        }
        match active_tree {
            ConstTree::Scalar { bits, .. } => {
                if !is_pure_w2_static_scalar_ty(table, cur_ty) {
                    return None;
                }
                let sz = usize::try_from(d.layout.size()?).ok()?;
                if !matches!(sz, 1 | 2 | 4 | 8) || off.checked_add(sz)? > buf.len() {
                    return None;
                }
                buf[off..off + sz].copy_from_slice(&bits.to_le_bytes()[..sz]);
            }
            ConstTree::Aggregate(fields) => match &d.kind {
                TypeKind::Array { element, length } => {
                    let len = usize::try_from(*length).ok()?;
                    if fields.len() != len {
                        return None;
                    }
                    let elem_sz = usize::try_from(table.get(*element)?.layout.size()?).ok()?;
                    for (i, f) in fields.iter().enumerate().rev() {
                        let f_off = off.checked_add(i.checked_mul(elem_sz)?)?;
                        stack.push((f, *element, f_off, depth + 1));
                    }
                }
                TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                } => {
                    if fields.len() != sfields.len() {
                        return None;
                    }
                    for (f, sf) in fields.iter().zip(sfields).rev() {
                        let f_off = off.checked_add(usize::try_from(sf.offset).ok()?)?;
                        stack.push((f, sf.ty, f_off, depth + 1));
                    }
                }
                TypeKind::Tuple(elems) if elems.len() == 1 && fields.len() == 1 => {
                    stack.push((&fields[0], elems[0], off, depth + 1));
                }
                TypeKind::Tuple(_)
                | TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::Slice(_)
                | TypeKind::RawPointer { .. }
                | TypeKind::Reference { .. }
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. }
                | TypeKind::Dynamic { .. }
                | TypeKind::Closure { .. }
                | TypeKind::CoroutineClosure { .. }
                | TypeKind::Coroutine(_)
                | TypeKind::Foreign(_)
                | TypeKind::Pattern(_)
                | TypeKind::Opaque
                | TypeKind::Adt {
                    kind: AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
                    ..
                } => return None,
            },
            ConstTree::Unit
            | ConstTree::Str(_)
            | ConstTree::Variant { .. }
            | ConstTree::Reference(_)
            | ConstTree::Slice(_)
            | ConstTree::Global { .. }
            | ConstTree::Dyn { .. }
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::ConstSlot { .. } => return None,
        }
    }
    Some((buf, align))
}

/// Content-addressed canonical [`PtrNode::Static`] hash, little-endian byte image, and alignment
/// (`>= 8`) for an immutable scalar `ConstTree::ConstSlot` (e.g. `hashbrown`'s `EMPTY_GROUP`
/// `[255; 8]`). Uses a domain-separated hash prefix so it can never collide with named statics.
pub(crate) fn const_slot_static_hash(
    table: &TypeTable,
    pointee: TypeId,
    elements: &[ConstTree],
) -> Option<(u128, Vec<u8>, u64)> {
    if !is_pure_w2_static_scalar_ty(table, pointee) || elements.is_empty() {
        return None;
    }
    let p = table.peeled(pointee);
    let desc = table.get(p)?;
    let elem_sz = usize::try_from(desc.layout.size()?).ok()?;
    if !matches!(elem_sz, 1 | 2 | 4 | 8) {
        return None;
    }
    let total = elements.len().checked_mul(elem_sz)?;
    if total == 0 || total > MAX_W2_STATIC_BYTES {
        return None;
    }
    let align = desc.layout.align().unwrap_or(1).max(8);
    let mut buf = Vec::with_capacity(total);
    for el in elements {
        let ConstTree::Scalar { bits, .. } = el else {
            return None;
        };
        buf.extend_from_slice(&bits.to_le_bytes()[..elem_sz]);
    }
    let mut h = Hasher128::new();
    h.write(b"\0mires:w2_const_slot:");
    h.write(&(elem_sz as u64).to_le_bytes());
    h.write(&buf);
    Some((finish_u128(&h), buf, align))
}

/// Computes the exact byte offset of a [`StaticPath`] into a `World2Linear` static when the path
/// is locally verifiable without cross-partition static-type lookup (currently a single
/// `StaticStep::Index(k)` into an array of pure linear scalars). Returns `None` (fail closed) on
/// field-name or multi-step projections.
pub(crate) fn static_path_w2_byte_offset(
    table: &TypeTable,
    ptr_ty: TypeId,
    path: &StaticPath,
) -> Option<u64> {
    if !ty_is_thin_raw_ptr(table, ptr_ty) || !path.rest.is_empty() {
        return None;
    }
    let StaticStep::Index(idx) = path.first else {
        return None;
    };
    let pointee = value::pointee_of(table, ptr_ty)?;
    if !is_pure_w2_static_scalar_ty(table, pointee) {
        return None;
    }
    let elem_sz = table.get(table.peeled(pointee))?.layout.size()?;
    u64::from(idx).checked_mul(elem_sz)
}

/// Iterative check whether `ty` is a pointer/reference or an aggregate transitively containing
/// a pointer/reference/opaque carrier.
pub(in crate::analysis::ptr_world) fn ty_may_carry_ptr(
    table: &TypeTable,
    ty: TypeId,
    memo: &mut BTreeMap<TypeId, bool>,
) -> bool {
    let root = table.peeled(ty);
    if let Some(&cached) = memo.get(&root) {
        return cached;
    }
    let mut stack = vec![root];
    let mut visited = BTreeSet::new();
    let mut carries = false;
    while let Some(cur) = stack.pop() {
        let p = table.peeled(cur);
        if let Some(&cached) = memo.get(&p) {
            if cached {
                carries = true;
                break;
            }
            continue;
        }
        if !visited.insert(p) {
            continue;
        }
        match table.get(p).map(|d| &d.kind) {
            Some(
                TypeKind::RawPointer { .. }
                | TypeKind::Reference { .. }
                | TypeKind::Opaque
                | TypeKind::Dynamic { .. }
                | TypeKind::Foreign(_),
            ) => {
                carries = true;
                break;
            }
            Some(
                TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Integer { .. }
                | TypeKind::Float(_)
                | TypeKind::Str
                | TypeKind::Never
                | TypeKind::FnDef { .. }
                | TypeKind::FnPtr { .. },
            )
            | None => {}
            Some(TypeKind::Pattern(inner)) => stack.push(*inner),
            Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                stack.push(*element);
            }
            Some(TypeKind::Tuple(elems)) => {
                stack.extend(elems.iter().copied());
            }
            Some(TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. }) => {
                stack.extend(upvars.iter().copied());
            }
            Some(TypeKind::Coroutine(desc)) => {
                stack.extend(desc.upvars.iter().copied());
                for saved in &desc.saved_locals {
                    stack.push(saved.ty);
                }
            }
            Some(TypeKind::Adt { kind, .. }) => match kind {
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
                AdtKind::Opaque => {
                    carries = true;
                    break;
                }
            },
        }
    }
    memo.insert(root, carries);
    carries
}

#[inline]
pub(in crate::analysis::ptr_world) fn is_direct_ptr_or_ref(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { .. } | TypeKind::Reference { .. })
    )
}

#[inline]
pub(super) fn is_u16_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    let p = table.peeled(ty);
    let Some(pt) = value::pointee_of(table, p) else {
        return false;
    };
    let pt_p = table.peeled(pt);
    match table.get(pt_p).map(|d| &d.kind) {
        Some(TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        }) => true,
        Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) => matches!(
            table.get(table.peeled(*elem)).map(|d| &d.kind),
            Some(TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            })
        ),
        _ => false,
    }
}

/// Whether `ty` (after transparent peeling) is a thin raw pointer (`*const/mut T` where `T` is
/// sized or foreign, never a fat slice/str/dyn pointer).
pub(in crate::analysis::ptr_world) fn ty_is_thin_raw_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let p = table.peeled(ty);
    if table.is_indirect(p) {
        return false;
    }
    matches!(
        table.get(p).map(|d| &d.kind),
        Some(TypeKind::RawPointer { pointee, .. })
            if !matches!(
                table.get(table.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Slice(_) | TypeKind::Str | TypeKind::Dynamic { .. })
            ) && table.unsized_tail(table.peeled(*pointee)).is_none()
    )
}

/// Whether `ty` (after transparent peeling) is a thin reference (`&T` / `&mut T`) whose pointee
/// is a non-ZST, non-indirect linear-storable scalar (e.g. `&usize`, `&mut u8`, `&u32`).
///
/// In JS lowering, a reference to a direct scalar shares the exact same slot/address carrier as a
/// raw pointer (`borrow_view_for` -> `slot_of` returns the raw World-2 integer address untouched,
/// and `read_place`/`write_place` lower `DirectByte`/`DirectU16`/`DirectScalar` directly through
/// `_w2_*` views).
/// Whether `ty` (after peeling transparent wrappers such as `MaybeUninit`) is a fixed-size
/// non-empty byte array (`[u8; N]` or `[i8; N]`, `N > 0`), which can be loaded/stored directly
/// from/to World-2 linear memory (`_w2_u8` / `_w2_i8`) as a value copy.
pub(crate) fn w2_byte_array_shape(table: &TypeTable, ty: TypeId) -> Option<(bool, u64)> {
    let peeled = table.peeled(ty);
    match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Array { element, length }) if *length > 0 => {
            let ep = table.peeled(*element);
            match table.get(ep).map(|d| &d.kind) {
                Some(TypeKind::Integer {
                    signed,
                    width: IntWidth::W8,
                }) => Some((*signed, *length)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether `root` is a `&[u8]` / `&mut [u8]` (or transparent-wrapped byte slice) reference whose
/// every use in `func` only observes slice metadata (`PtrMetadata` / `.len()`) or converts back
/// to a raw byte/thin pointer (`RawView([Deref])` / `BorrowView([Deref])` / `Cast` to thin ptr),
/// never dereferencing `$b` or escaping across calls/returns/stores. Because `$o` and `$l` are
/// invariant across World-2 `ArrayBuffer` growth, such borrows can never observe a stale buffer.
pub(in crate::analysis::ptr_world) fn is_w2_metadata_or_addr_only_byte_slice_ref(
    func: &Func,
    interns: &Interns,
    table: &TypeTable,
    root: ValueId,
) -> bool {
    let is_byte_slice_ref_ty = |ty: TypeId| {
        let p = table.peeled(ty);
        matches!(
            table.get(p).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, .. })
                if matches!(
                    table.get(table.peeled(*pointee)).map(|d| &d.kind),
                    Some(TypeKind::Slice(elem)) if is_byte_scalar_ty(table, *elem)
                )
        )
    };
    let Some(root_ty) = func.ty(root) else {
        return false;
    };
    if !is_byte_slice_ref_ty(root_ty) {
        return false;
    }
    let mut worklist = vec![root];
    let mut visited = BTreeSet::new();
    while let Some(cur) = worklist.pop() {
        if !visited.insert(cur) {
            continue;
        }
        for block in &func.blocks {
            let mut escaped_in_term = false;
            block.term.for_each_use(|u| {
                if u == cur {
                    escaped_in_term = true;
                }
            });
            if escaped_in_term {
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
                if let OpKind::Copy(v) | OpKind::Move(v) = &op.kind {
                    if *v == cur {
                        let Some(r) = op.result else { return false };
                        worklist.push(r);
                        continue;
                    }
                }
                if let OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } = &op.kind
                {
                    if *v == cur {
                        continue;
                    }
                }
                if let OpKind::Intrinsic { name, args, .. } = &op.kind {
                    if args.as_slice() == [cur]
                        && matches!(
                            interns.str(*name),
                            Some(
                                "ptr_metadata"
                                    | "size_of_val"
                                    | "align_of_val"
                                    | "min_align_of_val"
                            )
                        )
                    {
                        continue;
                    }
                }
                if let OpKind::RawView {
                    root: Root::Value(v),
                    path,
                    ..
                }
                | OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    ..
                } = &op.kind
                {
                    if *v == cur && path.as_slice() == [Proj::Deref] {
                        let Some(r) = op.result else { return false };
                        let Some(rty) = func.ty(r) else { return false };
                        if ty_is_w2_byte_slice_raw_ptr(table, rty) || is_byte_slice_ref_ty(rty) {
                            worklist.push(r);
                            continue;
                        }
                    }
                }
                if let OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                    v,
                    to,
                    ..
                } = &op.kind
                {
                    if *v == cur {
                        let tp = table.peeled(*to);
                        if ty_is_thin_raw_ptr(table, tp) {
                            continue;
                        }
                        if ty_is_w2_byte_slice_raw_ptr(table, tp) || is_byte_slice_ref_ty(tp) {
                            let Some(r) = op.result else { return false };
                            worklist.push(r);
                            continue;
                        }
                    }
                }
                return false;
            }
        }
    }
    true
}

/// Whether `ty` is a direct Rust reference (`&T` / `&mut T`) whose JS representation is a raw
/// slot (`PointerForm::Slot`, i.e., `!table.is_indirect(*pointee)`) to a linear-storable scalar
/// or transparent-wrapped byte array (e.g. `&usize`, `&mut u8`, `&mut MaybeUninit<[u8; N]>`) so
/// `BorrowView([Deref])` over a World-2 numeric address returns the address directly without
/// constructing a World-1 `{ $b, $o }` or `__rt.array_ref` wrapper.
pub(in crate::analysis::ptr_world) fn is_w2_direct_scalar_ref(
    table: &TypeTable,
    ty: TypeId,
) -> bool {
    let p = table.peeled(ty);
    if table.is_indirect(p) {
        return false;
    }
    match table.get(p).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. }) => {
            let pt = table.peeled(*pointee);
            !table.is_zst(pt)
                && !table.is_indirect(*pointee)
                && ty_is_linear_storable_pointee(table, pt)
        }
        _ => false,
    }
}

fn struct_is_packed(table: &TypeTable, desc: &TypeDescriptor, fields: &[FieldDescriptor]) -> bool {
    let Some(struct_align) = desc.layout.align() else {
        return false;
    };
    for f in fields {
        if table.is_zst(f.ty) {
            continue;
        }
        let field_align = table
            .get(table.peeled(f.ty))
            .and_then(|d| d.layout.align())
            .unwrap_or(1);
        if field_align > struct_align || (field_align > 1 && f.offset % field_align != 0) {
            return true;
        }
    }
    false
}

fn is_w2_pod_leaf_scalar(table: &TypeTable, ty: TypeId) -> bool {
    let p = table.peeled(ty);
    if table.is_indirect(p) {
        return false;
    }
    matches!(
        table.get(p).map(|d| &d.kind),
        Some(
            TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Float(FloatWidth::F32 | FloatWidth::F64)
                | TypeKind::Integer {
                    width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32 | IntWidth::W64,
                    ..
                }
        )
    )
}

/// Whether `ty` (after transparent peeling) is a pure-data POD indirect aggregate (`Struct` with
/// `#[repr(C)]`/`#[repr(transparent)]`/`#[repr(packed)]`, `Tuple` with recorded positional field
/// offsets, or fixed-size `[T; N]` array) whose every non-ZST leaf recursively is a pointer-free
/// World-2 linear data scalar with valid in-bounds byte offsets.
pub(super) fn ty_is_w2_pod_aggregate(table: &TypeTable, ty: TypeId) -> bool {
    let root = table.peeled(ty);
    if !table.is_indirect(root) {
        return false;
    }
    let mut stack: Vec<(TypeId, u8)> = vec![(root, 0)];
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut saw_non_zst_leaf = false;
    while let Some((cur, depth)) = stack.pop() {
        if depth > 24 {
            return false;
        }
        let p = table.peeled(cur);
        let Some(desc) = table.get(p) else {
            return false;
        };
        if !desc.layout.is_sized() {
            return false;
        }
        if desc.layout.is_zst() {
            continue;
        }
        if desc.candidate().is_special_repr() {
            return false;
        }
        let Some(total_size) = desc.layout.size() else {
            return false;
        };
        if total_size == 0 {
            return false;
        }
        if !table.is_indirect(p) {
            if is_w2_pod_leaf_scalar(table, cur) {
                saw_non_zst_leaf = true;
                continue;
            }
            return false;
        }
        if !visited.insert(p) {
            continue;
        }
        match &desc.kind {
            TypeKind::Adt {
                abi,
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if !matches!(abi, NominalAbi::C | NominalAbi::Transparent)
                    && !struct_is_packed(table, desc, fields.as_slice())
                {
                    return false;
                }
                for f in fields {
                    if table.is_zst(f.ty) {
                        continue;
                    }
                    let Some(fsz) = value::size_of(table, f.ty) else {
                        return false;
                    };
                    if f.offset.checked_add(fsz).is_none_or(|end| end > total_size) {
                        return false;
                    }
                    stack.push((f.ty, depth + 1));
                }
            }
            TypeKind::Tuple(elems) => {
                let pos = desc.js.positional_fields();
                if elems.is_empty() || pos.len() != elems.len() {
                    return false;
                }
                for f in pos {
                    if table.is_zst(f.ty) {
                        continue;
                    }
                    let Some(fsz) = value::size_of(table, f.ty) else {
                        return false;
                    };
                    if f.offset.checked_add(fsz).is_none_or(|end| end > total_size) {
                        return false;
                    }
                    stack.push((f.ty, depth + 1));
                }
            }
            TypeKind::Array { element, length } => {
                if *length == 0 {
                    return false;
                }
                let Some(esz) = value::size_of(table, *element) else {
                    return false;
                };
                if esz == 0 || esz.checked_mul(*length) != Some(total_size) {
                    return false;
                }
                stack.push((*element, depth + 1));
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt {
                kind: AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::Foreign(_) => return false,
        }
    }
    saw_non_zst_leaf
}

/// Whether `ty` is a [`ty_is_w2_pod_aggregate`] containing a `#[repr(packed)]` struct (either
/// directly or nested), whose unaligned byte layout inherently demands linear World-2 storage.
pub(super) fn ty_is_packed_w2_pod(table: &TypeTable, ty: TypeId) -> bool {
    if !ty_is_w2_pod_aggregate(table, ty) {
        return false;
    }
    let mut stack: Vec<(TypeId, u8)> = vec![(table.peeled(ty), 0)];
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    while let Some((cur, depth)) = stack.pop() {
        if depth > 24 {
            return false;
        }
        let p = table.peeled(cur);
        if !table.is_indirect(p) || !visited.insert(p) {
            continue;
        }
        let Some(desc) = table.get(p) else {
            continue;
        };
        match &desc.kind {
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                if struct_is_packed(table, desc, fields.as_slice()) {
                    return true;
                }
                for f in fields {
                    if !table.is_zst(f.ty) {
                        stack.push((f.ty, depth + 1));
                    }
                }
            }
            TypeKind::Tuple(_) => {
                for f in desc.js.positional_fields() {
                    if !table.is_zst(f.ty) {
                        stack.push((f.ty, depth + 1));
                    }
                }
            }
            TypeKind::Array { element, .. } => {
                stack.push((*element, depth + 1));
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Adt {
                kind: AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::Foreign(_) => {}
        }
    }
    false
}

/// Whether a dereferencing `RawView` or direct-scalar `BorrowView` of the form
/// `[Proj::Deref, Proj::Field*]` into a linear-storable W2-POD aggregate can be lowered by adding
/// constant field byte offsets directly to the World-2 linear address.
pub(super) fn w2_deref_field_view_safe(
    table: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    is_borrow: bool,
    res_ty: Option<TypeId>,
) -> bool {
    if path.len() <= 1 || !matches!(path.first(), Some(Proj::Deref)) {
        return false;
    }
    let Some(mut cur_ty) = value::pointee_of(table, root_ty) else {
        return false;
    };
    if !ty_is_linear_storable_pointee(table, cur_ty) {
        return false;
    }
    for proj in &path[1..] {
        match proj {
            Proj::Field { field, ty } => {
                if table.field(cur_ty, None, FieldIdx(*field)).is_none() {
                    return false;
                }
                if !ty_is_linear_storable_pointee(table, *ty) {
                    return false;
                }
                cur_ty = *ty;
            }
            Proj::Deref
            | Proj::Index(_)
            | Proj::ConstantIndex { .. }
            | Proj::Subslice { .. }
            | Proj::Downcast { .. } => return false,
        }
    }
    let Some(rty) = res_ty else {
        return false;
    };
    if is_borrow {
        is_w2_direct_scalar_ref(table, rty)
    } else {
        ty_is_thin_raw_ptr(table, rty)
    }
}

/// Whether a pointee type `ty` can be loaded/stored directly in World-2 linear memory without ever
/// storing a bare JS object or unsupported compound representation.
pub(in crate::analysis::ptr_world) fn ty_is_linear_storable_pointee(
    table: &TypeTable,
    ty: TypeId,
) -> bool {
    let p = table.peeled(ty);
    if table.is_zst(p) {
        return true;
    }
    if w2_byte_array_shape(table, p).is_some() {
        return true;
    }
    if ty_is_w2_pod_aggregate(table, p) {
        return true;
    }
    if table.is_indirect(p) {
        return false;
    }
    match table.get(p).map(|d| &d.kind) {
        Some(
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Float(_)
            | TypeKind::Integer {
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32 | IntWidth::W64,
                ..
            },
        ) => true,
        Some(TypeKind::RawPointer { .. }) => ty_is_thin_raw_ptr(table, p),
        _ => false,
    }
}

/// Whether a pointee type `ty` is sound to store/view inside a byte-granular `Uint8Array`-backed
/// World-1 raw allocation (`alloc_raw_u8` / `alloc_raw_u8_zeroed`).
///
/// Permits numeric scalars (`u8..u64`, `i8..i64`, `f32`, `f64`, `char`), ZSTs, and byte
/// slices/arrays (`[u8]`, `[i8]`, `[u8; N]`, `[i8; N]`, e.g. `Global::allocate`'s `NonNull<[u8]>`
/// and static byte-table constants). Rejects `bool`, pointers/references/fn-ptrs, non-scalar
/// aggregates, non-byte arrays/slices, `i128`/`u128`, `str`, and trait objects.
pub(in crate::analysis::ptr_world) fn ty_is_numeric_raw_u8_pointee(
    table: &TypeTable,
    ty: TypeId,
) -> bool {
    let p = table.peeled(ty);
    if table.is_zst(p) {
        return true;
    }
    match table.get(p).map(|d| &d.kind) {
        Some(
            TypeKind::Char
            | TypeKind::Float(FloatWidth::F32 | FloatWidth::F64)
            | TypeKind::Integer {
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32 | IntWidth::W64,
                ..
            },
        ) => !table.is_indirect(p),
        Some(TypeKind::Slice(elem) | TypeKind::Array { element: elem, .. }) => {
            is_byte_scalar_ty(table, *elem)
        }
        _ => false,
    }
}

/// Whether a dereferencing `BorrowView`/`RawView` with `path.len() > 1` stays strictly within
/// zero-offset transparent wrapper fields (e.g. `Tag(u8).0`, `ManuallyDrop<T>.value`) and
/// byte-slice/byte-array element indexing (`[u8]` / `[MaybeUninit<Tag>]`), and yields a pointer
/// whose pointee is valid in a `Uint8Array`-backed `alloc_raw_u8` allocation.
pub(in crate::analysis::ptr_world) fn deref_view_is_numeric_raw_u8_safe(
    table: &TypeTable,
    mut cur_ty: TypeId,
    path: &[Proj],
    res_ty: Option<TypeId>,
) -> bool {
    let mut saw_deref = false;
    for proj in path {
        match proj {
            Proj::Deref => {
                let Some(pt) = value::pointee_of(table, cur_ty) else {
                    return false;
                };
                cur_ty = pt;
                saw_deref = true;
            }
            Proj::Field { field, ty } => {
                if !saw_deref {
                    cur_ty = *ty;
                    continue;
                }
                let Some(tf) = table.transparent_field(cur_ty) else {
                    return false;
                };
                if tf.field.as_usize() != *field as usize {
                    return false;
                }
                cur_ty = *ty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } | Proj::Subslice { .. } => {
                let p = table.peeled(cur_ty);
                let elem = match table.get(p).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                    _ => return false,
                };
                if saw_deref && !is_byte_scalar_ty(table, elem) {
                    return false;
                }
                if !matches!(proj, Proj::Subslice { .. }) {
                    cur_ty = elem;
                }
            }
            Proj::Downcast { .. } => return false,
        }
    }
    saw_deref
        && ty_is_numeric_raw_u8_pointee(table, cur_ty)
        && res_ty
            .and_then(|r| value::pointee_of(table, r))
            .is_some_and(|pt| ty_is_numeric_raw_u8_pointee(table, pt))
}

pub(crate) fn is_byte_scalar_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Integer {
            width: IntWidth::W8,
            ..
        })
    )
}

pub(super) fn is_wide_scalar_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(
            TypeKind::Integer {
                width: IntWidth::W16 | IntWidth::W32 | IntWidth::W64 | IntWidth::W128,
                ..
            } | TypeKind::Float(_)
                | TypeKind::Char
        )
    )
}

/// Whether `tree` contains only numeric scalar / unit constants (e.g. null `0`, dangling alignment
/// constants `< 0x8000_0000`, `NonNull::dangling()`, `Option::None`) with no World-1 backing
/// object, static, slice, or byte-array allocation.
pub(in crate::analysis::ptr_world) fn const_tree_is_pure_scalar(tree: &ConstTree) -> bool {
    if let ConstTree::Scalar { bits, .. } = tree {
        return *bits < 0x8000_0000;
    }
    let mut stack = vec![tree];
    while let Some(cur) = stack.pop() {
        match cur {
            ConstTree::Scalar { .. } | ConstTree::Unit => {}
            ConstTree::Address(addr) => {
                if *addr >= 0x8000_0000 {
                    return false;
                }
            }
            ConstTree::Aggregate(fields) | ConstTree::Variant { fields, .. } => {
                for field in fields {
                    stack.push(field);
                }
            }
            ConstTree::Str(_)
            | ConstTree::Reference(_)
            | ConstTree::Slice(_)
            | ConstTree::Global { .. }
            | ConstTree::Dyn { .. }
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::ConstSlot { .. } => return false,
        }
    }
    true
}

/// Synthetic `DefinitionId::crate_id` reserved for non-empty `TypeKind::Tuple` pointees in
/// [`super::super::PtrWorldPlan::escaped_raw_byte_structs`] (zero wire-format changes; distinct
/// from real crate IDs and from `unboxed_box::TUPLE_BOX_DEF_CRATE_ID == u64::MAX`).
pub(crate) const PTR_WORLD_TUPLE_DEF_CRATE_ID: u64 = u64::MAX - 1;

/// Canonical cross-crate synthetic [`DefinitionId`] identifying a non-empty `TypeKind::Tuple`
/// type inside [`super::super::PtrWorldPlan::escaped_raw_byte_structs`].
pub(crate) fn ptr_world_tuple_def(table: &TypeTable, ty: TypeId) -> DefinitionId {
    let h = type_structural_hash(table, ty);
    let folded = (h as u64) ^ ((h >> 64) as u64);
    DefinitionId {
        crate_id: PTR_WORLD_TUPLE_DEF_CRATE_ID,
        local_hash: if folded == 0 { 1 } else { folded },
    }
}

/// Collects all struct, union, enum, and non-empty tuple [`DefinitionId`]s embedded by value
/// inside `ty` (including `ty` itself).
pub(super) fn collect_struct_defs_in_ty(
    table: &TypeTable,
    ty: TypeId,
    out: &mut BTreeSet<DefinitionId>,
) {
    let mut stack = vec![ty];
    let mut visited = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        let p = table.peeled(cur);
        if !visited.insert(p) {
            continue;
        }
        match table.get(p).map(|d| &d.kind) {
            Some(TypeKind::Adt { def, kind, .. }) => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    out.insert(*def);
                    for f in fields {
                        stack.push(f.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    out.insert(*def);
                    for v in variants {
                        for f in &v.fields {
                            stack.push(f.ty);
                        }
                    }
                }
                AdtKind::Opaque => {}
            },
            Some(TypeKind::Tuple(elems)) => {
                if !elems.is_empty() {
                    out.insert(ptr_world_tuple_def(table, p));
                }
                stack.extend(elems.iter().copied());
            }
            Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                stack.push(*element);
            }
            Some(TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. }) => {
                stack.extend(upvars.iter().copied());
            }
            _ => {}
        }
    }
}

/// If `ty` (after transparent peeling) is a `TypeKind::Tuple` with **exact-one** pointer-carrying
/// element, returns that element's field index.
///
/// Single-pointer-field tuples (e.g. Rust's `FnOnce`/`FnMut`/`Fn` 1-arg call tuples `(&T,)`, or
/// `(*mut u8, usize)` pairs) carry their sole pointer equivalence class directly on the tuple SSA
/// value instead of merging unrelated call sites through a program-wide `PtrNode::AnonField`.
pub(in crate::analysis::ptr_world) fn single_ptr_field_tuple(
    table: &TypeTable,
    ty: TypeId,
    memo: &mut BTreeMap<TypeId, bool>,
) -> Option<u32> {
    let p = table.peeled(ty);
    let TypeKind::Tuple(elems) = &table.get(p)?.kind else {
        return None;
    };
    let mut found: Option<u32> = None;
    for (idx, &elem) in elems.iter().enumerate() {
        if ty_may_carry_ptr(table, elem, memo) {
            if found.is_some() {
                return None;
            }
            found = Some(u32::try_from(idx).ok()?);
        }
    }
    found
}

/// If `ty` (after transparent peeling) is a `TypeKind::Adt` enum with **exact-one** pointer-carrying
/// field across all variants (e.g. `Option<NonNull<u8>>` or `Result<NonNull<[u8]>, AllocError>`),
/// returns that sole `(variant_idx, field_idx)`.
///
/// Mirrors [`single_ptr_field_tuple`]: carries the sole pointer equivalence class directly on the
/// enum SSA value so unrelated monomorphic `Option`/`Result` call sites (such as `hashbrown`'s
/// `Global::allocate` vs `Vec`'s `RawVecInner`) never merge through a program-wide `AdtField`.
pub(in crate::analysis::ptr_world) fn single_ptr_field_enum(
    table: &TypeTable,
    ty: TypeId,
    memo: &mut BTreeMap<TypeId, bool>,
) -> Option<(u32, u32)> {
    let p = table.peeled(ty);
    let TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    } = &table.get(p)?.kind
    else {
        return None;
    };
    let mut found: Option<(u32, u32)> = None;
    for (vi, v) in variants.iter().enumerate() {
        for (fi, f) in v.fields.iter().enumerate() {
            if ty_may_carry_ptr(table, f.ty, memo) {
                if found.is_some() {
                    return None;
                }
                found = Some((u32::try_from(vi).ok()?, u32::try_from(fi).ok()?));
            }
        }
    }
    found
}

/// Collects every canonical `AdtField`/`AnonField` node transitively contained in `ty` that carries
/// a pointer (used when `ty` crosses an opaque/transmute/union boundary).
pub(super) fn collect_contained_ptr_field_nodes(
    table: &TypeTable,
    ty: TypeId,
    memo: &mut BTreeMap<TypeId, bool>,
    out: &mut Vec<PtrNode>,
) {
    let mut stack = vec![ty];
    let mut visited = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        let p = table.peeled(cur);
        if !visited.insert(p) {
            continue;
        }
        match table.get(p).map(|d| &d.kind) {
            Some(TypeKind::Adt { def, kind, .. }) => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    let th = type_structural_hash(table, p);
                    for (idx, f) in fields.iter().enumerate() {
                        if ty_may_carry_ptr(table, f.ty, memo) {
                            out.push(PtrNode::AdtField {
                                def: *def,
                                type_hash: th,
                                variant: None,
                                field: idx as u32,
                            });
                            stack.push(f.ty);
                        }
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    if let Some((pv, pf)) = single_ptr_field_enum(table, p, memo) {
                        if let Some(f) = variants
                            .get(VariantIdx(pv))
                            .and_then(|v| v.fields.get(FieldIdx(pf)))
                        {
                            stack.push(f.ty);
                        }
                    } else {
                        let th = type_structural_hash(table, p);
                        for (vi, v) in variants.iter().enumerate() {
                            for (fi, f) in v.fields.iter().enumerate() {
                                if ty_may_carry_ptr(table, f.ty, memo) {
                                    out.push(PtrNode::AdtField {
                                        def: *def,
                                        type_hash: th,
                                        variant: Some(vi as u32),
                                        field: fi as u32,
                                    });
                                    stack.push(f.ty);
                                }
                            }
                        }
                    }
                }
                AdtKind::Opaque => {}
            },
            Some(TypeKind::Tuple(elems)) => {
                if let Some(ptr_field) = single_ptr_field_tuple(table, p, memo) {
                    if let Some(&e) = elems.get(ptr_field as usize) {
                        stack.push(e);
                    }
                } else {
                    let th = type_structural_hash(table, p);
                    for (fi, &e) in elems.iter().enumerate() {
                        if ty_may_carry_ptr(table, e, memo) {
                            out.push(PtrNode::AnonField {
                                type_hash: th,
                                field: fi as u32,
                            });
                            stack.push(e);
                        }
                    }
                }
            }
            Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => {
                if ty_may_carry_ptr(table, *element, memo) {
                    out.push(PtrNode::AnonField {
                        type_hash: type_structural_hash(table, p),
                        field: 0,
                    });
                    stack.push(*element);
                }
            }
            Some(TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. }) => {
                let th = type_structural_hash(table, p);
                for (fi, &u) in upvars.iter().enumerate() {
                    if ty_may_carry_ptr(table, u, memo) {
                        out.push(PtrNode::AnonField {
                            type_hash: th,
                            field: fi as u32,
                        });
                        stack.push(u);
                    }
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn field_node_for_type(
    table: &TypeTable,
    base_ty: TypeId,
    variant: Option<u32>,
    field: u32,
) -> Option<PtrNode> {
    let p = table.peeled(base_ty);
    match table.get(p).map(|d| &d.kind) {
        Some(TypeKind::Adt { def, kind, .. }) => {
            let v = match kind {
                AdtKind::Enum { .. } => variant,
                AdtKind::Struct { .. } | AdtKind::Union { .. } | AdtKind::Opaque => None,
            };
            Some(PtrNode::AdtField {
                def: *def,
                type_hash: type_structural_hash(table, p),
                variant: v,
                field,
            })
        }
        Some(
            TypeKind::Tuple(_)
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine(_),
        ) => Some(PtrNode::AnonField {
            type_hash: type_structural_hash(table, p),
            field,
        }),
        Some(TypeKind::Array { .. } | TypeKind::Slice(_)) => Some(PtrNode::AnonField {
            type_hash: type_structural_hash(table, p),
            field: 0,
        }),
        _ => None,
    }
}
