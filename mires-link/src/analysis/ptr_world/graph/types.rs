//! Cross-crate structural type hashing and pointer-carrier type classification helpers for
//! pointer-world graph extraction and verification.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jir::hash::Hasher128;
use mires_object::jir::semantic::{ConstTree, DefinitionId};
use mires_object::jir::types::{
    AdtKind, FloatWidth, IntWidth, SigDescriptor, TypeId, TypeKind, TypeTable,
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
pub(super) fn type_structural_hash(table: &TypeTable, ty: TypeId) -> u128 {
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
                if let Some(d) = principal {
                    h.write(&[1]);
                    h.write(&d.crate_id.to_le_bytes());
                    h.write(&d.local_hash.to_le_bytes());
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

pub(super) fn static_name_hash(name: &str) -> u128 {
    let mut h = Hasher128::new();
    h.write(name.as_bytes());
    finish_u128(&h)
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

pub(super) fn is_byte_scalar_ty(table: &TypeTable, ty: TypeId) -> bool {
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

/// Collects all struct `DefinitionId`s embedded by value inside `ty` (including `ty` itself).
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
                    for v in variants {
                        for f in &v.fields {
                            stack.push(f.ty);
                        }
                    }
                }
                AdtKind::Opaque => {}
            },
            Some(TypeKind::Tuple(elems)) => stack.extend(elems.iter().copied()),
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

pub(in crate::analysis::ptr_world) fn field_node_for_type(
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
