//! Constant propagation and folding over JIR-R: promoted constant references, static and
//! known-variant discriminants, constant comparisons, settled asserts, and constant switches.

use std::collections::BTreeMap;

use crate::jir::repr::{Carrier, Func, OpKind, Proj, RTerm, Root, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId};
use crate::jir::types::{EnumRepr, TypeKind};
use crate::jir::TypeTable;

use super::super::cfg::{mask, mask_bits};
use super::super::witness::{ScalarBits, Witness};
use super::{built_unpinned, signed_value};

/// Whether `tree` is a self-contained value tree that can materialize directly as `OpKind::Const`
/// for a direct, non-cloned type.
fn is_direct_const_tree(tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Unit | ConstTree::Scalar { .. } => true,
        ConstTree::Variant { fields, .. } | ConstTree::Aggregate(fields) => {
            fields.iter().all(is_direct_const_tree)
        }
        _ => false,
    }
}

/// Steps a `(ConstTree, TypeId)` through `[Downcast?, Field]*` projections of a `BorrowView`.
fn project_const_tree<'a>(
    table: &TypeTable,
    mut tree: &'a ConstTree,
    mut ty: TypeId,
    proj: &[Proj],
) -> Option<(&'a ConstTree, TypeId)> {
    let mut pending_variant: Option<u32> = None;
    for step in proj {
        match *step {
            Proj::Downcast { variant } => {
                if pending_variant.is_some() {
                    return None;
                }
                pending_variant = Some(variant);
            }
            Proj::Field {
                field,
                ty: field_ty,
            } => {
                let desc = table.field(ty, pending_variant, field)?;
                if desc.ty != field_ty {
                    return None;
                }
                let next_tree = match tree {
                    ConstTree::Variant { variant, fields } => {
                        if let Some(expected) = pending_variant {
                            if *variant != expected {
                                return None;
                            }
                        }
                        fields.get(field as usize)?
                    }
                    ConstTree::Aggregate(fields) if pending_variant.is_none() => {
                        fields.get(field as usize)?
                    }
                    _ => return None,
                };
                pending_variant = None;
                tree = next_tree;
                ty = field_ty;
            }
            _ => return None,
        }
    }
    if pending_variant.is_some() {
        return None;
    }
    Some((tree, ty))
}

/// Folds `Deref` of promoted constant references (`Const(ConstTree::Reference(inner))`) and pure
/// projected `BorrowView`s thereof directly into `OpKind::Const(sub_tree)` for direct, non-cloned
/// pointees. This eliminates boxed 1-element constant arrays such as `g = [-1]` for
/// `&Some(Ordering::Less)` after `PartialEq::eq` is inlined.
pub(super) fn fold_const_ref_derefs(func: &mut Func, table: &TypeTable) -> bool {
    let mut const_refs: BTreeMap<ValueId, (ConstTree, TypeId)> = BTreeMap::new();
    for _ in 0..4 {
        let before = const_refs.len();
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(result) = op.result else {
                    continue;
                };
                if const_refs.contains_key(&result) {
                    continue;
                }
                let res_def = func.values[result];
                if res_def.carrier != Carrier::Baseline {
                    continue;
                }
                match &op.kind {
                    OpKind::Const(ConstTree::Reference(inner)) => {
                        if let Some((pointee, _, false)) = table.ptr_info(res_def.ty) {
                            const_refs.insert(result, ((**inner).clone(), pointee));
                        }
                    }
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        if let Some((tree, pointee)) = const_refs.get(src).cloned() {
                            if table
                                .ptr_info(res_def.ty)
                                .is_some_and(|(pt, _, is_raw)| !is_raw && pt == pointee)
                            {
                                const_refs.insert(result, (tree, pointee));
                            }
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        ..
                    } => {
                        let [Proj::Deref, rest @ ..] = path.as_slice() else {
                            continue;
                        };
                        let Some((base_tree, base_ty)) = const_refs.get(src).cloned() else {
                            continue;
                        };
                        if let Some((sub_tree, sub_ty)) =
                            project_const_tree(table, &base_tree, base_ty, rest)
                        {
                            if table
                                .ptr_info(res_def.ty)
                                .is_some_and(|(pt, _, is_raw)| !is_raw && pt == sub_ty)
                            {
                                const_refs.insert(result, (sub_tree.clone(), sub_ty));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if const_refs.len() == before {
            break;
        }
    }
    if const_refs.is_empty() {
        return false;
    }

    let mut changed = false;
    for block in &mut func.blocks {
        for op in &mut block.plain_ops {
            let OpKind::Deref(ptr) = op.kind else {
                continue;
            };
            let Some(res) = op.result else {
                continue;
            };
            let Some((tree, pointee)) = const_refs.get(&ptr) else {
                continue;
            };
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline
                || res_def.ty != *pointee
                || table.is_indirect(*pointee)
                || table.needs_clone(*pointee)
                || !is_direct_const_tree(tree)
            {
                continue;
            }
            op.kind = OpKind::Const(tree.clone());
            changed = true;
        }
    }
    changed
}

/// Folds `OpKind::Discriminant(base)` to `OpKind::Const(ConstTree::Scalar { .. })` when `base`'s
/// variant is statically known via `built_unpinned` (or the type has at most one inhabited
/// variant) and the discriminant's result type is an integer.
pub(super) fn fold_constant_discriminants(func: &mut Func, table: &TypeTable) -> bool {
    let built = built_unpinned(func, table);
    let mut changed = false;
    for block in &mut func.blocks {
        for op in &mut block.plain_ops {
            let OpKind::Discriminant(base) = op.kind else {
                continue;
            };
            let Some(res) = op.result else {
                continue;
            };
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline {
                continue;
            }
            let Some((_, bits)) = table.int_info(res_def.ty) else {
                continue;
            };
            let base_ty = func.values[base].ty;
            let discr = built
                .get(&base)
                .and_then(|&(ty, variant)| {
                    table
                        .variants(table.peeled(ty))
                        .get(variant as usize)
                        .map(|v| v.logical_discr)
                })
                .or_else(|| {
                    let peeled = table.peeled(base_ty);
                    if table.enum_repr(peeled).is_none() {
                        return Some(0);
                    }
                    let variants = table.variants(peeled);
                    let mut inhabited = variants.iter().filter(|variant| {
                        !variant
                            .fields
                            .iter()
                            .any(|field| uninhabited(table, field.ty))
                    });
                    let first = inhabited.next();
                    if inhabited.next().is_some() {
                        return None;
                    }
                    Some(first.map_or(0, |variant| variant.logical_discr))
                });
            let Some(discr) = discr else {
                continue;
            };
            let bytes = (bits / 8).max(1) as u8;
            op.kind = OpKind::Const(ConstTree::Scalar {
                bits: mask(discr as u128, bytes),
                bytes,
            });
            changed = true;
        }
    }
    changed
}

/// An integer comparison of two constants becomes the constant it evaluates to.
///
/// This is the JIR spelling of v1's `optimizer::fold_binary_literals`, and it is what makes rule 1
/// reach the checks `core` writes as `assert!(0 < size_of::<T>() && size_of::<T>() <= isize::MAX)`:
/// after monomorphization both sides are literals, v1 folded `0 < 4` to `true` before it took the
/// item's references, and a lane that did not would reference a `panic` the program no longer has.
/// Only comparisons fold — an arithmetic result would have to reproduce the wrapping and masking
/// the JavaScript side spells around it, and nothing needs that.
pub(super) fn fold_constant_comparisons(
    func: &mut Func,
    table: &TypeTable,
    witnesses: &mut Vec<Witness>,
) -> bool {
    let mut constants: BTreeMap<ValueId, (u128, u8)> = BTreeMap::new();
    for _ in 0..4 {
        let before = constants.len();
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(result) = op.result else {
                    continue;
                };
                if constants.contains_key(&result) {
                    continue;
                }
                match &op.kind {
                    OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                        constants.insert(result, (*bits, *bytes));
                    }
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        if let Some(c) = constants.get(src).copied() {
                            constants.insert(result, c);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v,
                        from,
                        to,
                    } => {
                        if let (
                            Some((raw, raw_bytes)),
                            Some((from_signed, from_bits)),
                            Some((_, to_bits)),
                        ) = (
                            constants.get(v).copied(),
                            table.int_info(*from),
                            table.int_info(*to),
                        ) {
                            let masked = mask(raw, raw_bytes);
                            let extended = if from_signed {
                                signed_value(masked, from_bits) as u128
                            } else {
                                mask_bits(masked, from_bits)
                            };
                            let out_bits = mask_bits(extended, to_bits);
                            let out_bytes = (to_bits / 8).max(1) as u8;
                            constants.insert(result, (out_bits, out_bytes));
                        }
                    }
                    _ => {}
                }
            }
        }
        if constants.len() == before {
            break;
        }
    }
    let mut changed = false;
    for block in &mut func.blocks {
        for op in &mut block.plain_ops {
            let OpKind::Binary {
                op: binary,
                l,
                r,
                ty,
            } = &op.kind
            else {
                continue;
            };
            let (Some(l), Some(r)) = (constants.get(l).copied(), constants.get(r).copied()) else {
                continue;
            };
            let (is_bool, ordering, l_witness, r_witness) =
                if let Some((signed, bits)) = table.int_info(*ty) {
                    let ord = match signed {
                        true => signed_value(l.0, bits).cmp(&signed_value(r.0, bits)),
                        false => mask(l.0, (bits / 8) as u8).cmp(&mask(r.0, (bits / 8) as u8)),
                    };
                    (false, ord, l, r)
                } else if matches!(
                    table.get(table.peeled(*ty)).map(|d| &d.kind),
                    Some(TypeKind::Bool)
                ) {
                    let lb = mask(l.0, l.1) != 0;
                    let rb = mask(r.0, r.1) != 0;
                    (true, lb.cmp(&rb), (u128::from(lb), 1), (u128::from(rb), 1))
                } else {
                    continue;
                };
            let (value, witness_op) = match binary {
                BinaryOp::Eq => (ordering.is_eq(), BinaryOp::Eq),
                BinaryOp::Ne => (ordering.is_ne(), BinaryOp::Ne),
                BinaryOp::Lt => (ordering.is_lt(), BinaryOp::Lt),
                BinaryOp::Le => (ordering.is_le(), BinaryOp::Le),
                BinaryOp::Gt => (ordering.is_gt(), BinaryOp::Gt),
                BinaryOp::Ge => (ordering.is_ge(), BinaryOp::Ge),
                // For `TypeKind::Bool`, `l ^ r` is `l != r`.
                BinaryOp::BitXor if is_bool => (ordering.is_ne(), BinaryOp::Ne),
                _ => continue,
            };
            witnesses.push(Witness::ConstFold {
                op: witness_op,
                ty: *ty,
                l: ScalarBits {
                    bits: l_witness.0,
                    bytes: l_witness.1,
                },
                r: ScalarBits {
                    bits: r_witness.0,
                    bytes: r_witness.1,
                },
                result: value,
            });
            op.kind = OpKind::Const(ConstTree::Scalar {
                bits: u128::from(value),
                bytes: 1,
            });
            changed = true;
        }
    }
    changed
}

struct BitAndFacts {
    constants: BTreeMap<ValueId, (u128, u8)>,
    aligned_ptrs: BTreeMap<ValueId, u64>,
}

fn collect_bitand_facts(func: &Func, table: &TypeTable) -> BitAndFacts {
    let mut constants: BTreeMap<ValueId, (u128, u8)> = BTreeMap::new();
    let mut aligned_ptrs: BTreeMap<ValueId, u64> = BTreeMap::new();
    let mut agg_fields: BTreeMap<(ValueId, u32, u32), ValueId> = BTreeMap::new();
    let pinned = super::pinned_values(func);

    for _ in 0..4 {
        let before = constants.len() + aligned_ptrs.len() + agg_fields.len();
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(result) = op.result else {
                    continue;
                };
                match &op.kind {
                    OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                        constants.entry(result).or_insert((*bits, *bytes));
                    }
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        if let Some(&c) = constants.get(src) {
                            constants.entry(result).or_insert(c);
                        }
                        if let Some(&align) = aligned_ptrs.get(src) {
                            aligned_ptrs.entry(result).or_insert(align);
                        }
                    }
                    OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }
                        if path.is_empty() =>
                    {
                        let pointee_ty = match *root {
                            Root::Cell(cell) => func.cells[cell].ty,
                            Root::Value(v) => func.values[v].ty,
                        };
                        if let Some(align) = table
                            .get(pointee_ty)
                            .and_then(|d| d.layout.align)
                            .map(|a| a.min(4096))
                            .filter(|&a| a >= 2 && a.is_power_of_two())
                        {
                            aligned_ptrs.entry(result).or_insert(align);
                        }
                    }
                    OpKind::Aggregate {
                        variant, fields, ..
                    } if !pinned[result.0 as usize] => {
                        for (idx, &fv) in fields.iter().enumerate() {
                            agg_fields
                                .entry((result, *variant, idx as u32))
                                .or_insert(fv);
                        }
                    }
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } => {
                        if let Some(&fv) = agg_fields.get(&(*base, variant.unwrap_or(0), *field)) {
                            if let Some(&c) = constants.get(&fv) {
                                constants.entry(result).or_insert(c);
                            }
                            if let Some(&align) = aligned_ptrs.get(&fv) {
                                aligned_ptrs.entry(result).or_insert(align);
                            }
                        }
                    }
                    OpKind::Cast {
                        kind:
                            CastKind::Transmute
                            | CastKind::PtrToPtr
                            | CastKind::PointerCoercion
                            | CastKind::PointerExposeProvenance
                            | CastKind::IntToInt,
                        v,
                        from,
                        to,
                    } => {
                        let same_size = table
                            .get(*from)
                            .and_then(|d| d.layout.size)
                            .zip(table.get(*to).and_then(|d| d.layout.size))
                            .is_some_and(|(a, b)| a == b);
                        if same_size {
                            if let Some(&c) = constants.get(v) {
                                constants.entry(result).or_insert(c);
                            }
                            if let Some(&align) = aligned_ptrs.get(v) {
                                aligned_ptrs.entry(result).or_insert(align);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if constants.len() + aligned_ptrs.len() + agg_fields.len() == before {
            break;
        }
    }
    BitAndFacts {
        constants,
        aligned_ptrs,
    }
}

/// Folds `BitAnd` when either:
/// - both operands are scalar constants (`c1 & c2`), or
/// - one operand is an aligned storage pointer (cast via `Transmute` / `PointerExposeProvenance`
///   from a zero-offset `BorrowView` / `RawView` whose pointee has power-of-two alignment `A >= 2`)
///   and the other is a constant mask whose bits all lie below `A` (e.g. `bits & 1` on
///   `&[core::fmt::rt::Argument; N]` inside `Arguments::as_str()`), which is statically `0`.
pub(super) fn fold_bitand_and_aligned_ptrs(func: &mut Func, table: &TypeTable) -> bool {
    let BitAndFacts {
        constants,
        aligned_ptrs,
    } = collect_bitand_facts(func, table);

    let mut changed = false;
    for block in &mut func.blocks {
        for op in &mut block.plain_ops {
            let OpKind::Binary {
                op: BinaryOp::BitAnd,
                l,
                r,
                ty,
            } = &op.kind
            else {
                continue;
            };
            let Some((_, bits_width)) = table.int_info(*ty) else {
                continue;
            };
            let width_bytes = (bits_width / 8) as u8;
            if let (Some(&(lb, lbytes)), Some(&(rb, rbytes))) = (constants.get(l), constants.get(r))
            {
                let folded = mask(lb, lbytes) & mask(rb, rbytes);
                op.kind = OpKind::Const(ConstTree::Scalar {
                    bits: mask(folded, width_bytes),
                    bytes: width_bytes,
                });
                changed = true;
                continue;
            }
            let aligned_zero = match (aligned_ptrs.get(l), constants.get(r)) {
                (Some(&align), Some(&(cb, cbytes))) => {
                    (mask(cb, cbytes) & !(u128::from(align) - 1)) == 0
                }
                _ => match (constants.get(l), aligned_ptrs.get(r)) {
                    (Some(&(cb, cbytes)), Some(&align)) => {
                        (mask(cb, cbytes) & !(u128::from(align) - 1)) == 0
                    }
                    _ => false,
                },
            };
            if aligned_zero {
                op.kind = OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    bytes: width_bytes,
                });
                changed = true;
            }
        }
    }
    changed
}

/// An `Assert` whose condition is a constant that equals `expected` can never fire: deleted.
///
/// This is the JIR spelling of the two `if (false) __rt.js_abort(..)` residues row 25 of
/// phase-3.md counted in `as_chunks`: the divisor is a literal, the comparison folded (above or
/// in MIR), and the assert is settled at compile time. An assert whose constant condition
/// *disagrees* with `expected` always fires and is kept — deleting a throw would change what the
/// function does.
pub(super) fn remove_settled_asserts(func: &mut Func) -> bool {
    let mut constants: BTreeMap<ValueId, (u128, u8)> = BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let (Some(result), OpKind::Const(ConstTree::Scalar { bits, bytes })) =
                (op.result, &op.kind)
            {
                constants.insert(result, (*bits, *bytes));
            }
        }
    }
    let mut changed = false;
    for block in &mut func.blocks {
        let before = block.plain_ops.len();
        block.plain_ops.retain(|op| match &op.kind {
            OpKind::Assert { cond, expected, .. } => match constants.get(cond) {
                Some((bits, bytes)) => (mask(*bits, *bytes) != 0) != *expected,
                None => true,
            },
            _ => true,
        });
        changed |= block.plain_ops.len() != before;
    }
    changed
}

/// A `Switch` whose scrutinee is a constant integer takes its one live edge.
///
/// The scrutinee is constant three ways: a `Const` op, a `Discriminant` of a value whose layout
/// fixes its discriminant — the `ControlFlow<Infallible, T>` every `?` produces is that case, and
/// it is why this rule cannot wait for the printer, which folds it in the emitted text long after
/// an item's references have been taken — and a `Discriminant` of an unpinned value built as one
/// known variant, which is what a threaded merge leaves behind once its parameter is propagated
/// into the single remaining predecessor's `None`.
pub(super) fn fold_constant_switches(
    func: &mut Func,
    table: &TypeTable,
    witnesses: &mut Vec<Witness>,
) -> bool {
    let built = built_unpinned(func, table);
    let mut constants: BTreeMap<ValueId, (u128, u8)> = BTreeMap::new();
    let mut discriminants: BTreeMap<ValueId, i128> = BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(result) = op.result else {
                continue;
            };
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                    constants.insert(result, (*bits, *bytes));
                }
                OpKind::Discriminant(base) => {
                    let ty = func.values[*base].ty;
                    if let Some(discr) = static_discriminant(table, ty) {
                        discriminants.insert(result, discr);
                    } else if let Some(&(ty, variant)) = built.get(base) {
                        let variants = table.variants(table.peeled(ty));
                        if let Some(variant) = variants.get(variant as usize) {
                            discriminants.insert(result, variant.logical_discr);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut changed = false;
    for block in &mut func.blocks {
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &block.term
        else {
            continue;
        };
        let width = table
            .int_info(*scrut_ty)
            .map_or(16, |(_, bits)| (bits / 8) as u8);
        let Some((bits, bytes)) = constants
            .get(scrut)
            .copied()
            .or_else(|| Some((discriminants.get(scrut).copied()? as u128, width)))
        else {
            continue;
        };
        // Both sides are the raw bits MIR carries, so both are truncated to the constant's own
        // width before they meet: that is what makes `-1i32` and `0xffff_ffff` the same case.
        let value = mask(bits, bytes);
        let taken = cases
            .iter()
            .find(|(case, _, _)| mask(*case, bytes) == value)
            .map(|(_, target, args)| (*target, args.clone()))
            .unwrap_or_else(|| (default.0, default.1.clone()));
        witnesses.push(Witness::BranchFold {
            scrut: bits,
            bytes,
            cases: cases
                .iter()
                .map(|(case, target, _)| (*case, *target))
                .collect(),
            default: default.0,
            taken: taken.0,
        });
        block.term = RTerm::Goto(taken.0, taken.1);
        changed = true;
    }
    changed
}

/// The discriminant of a value of type `ty`, when the layout fixes it at compile time.
///
/// The same rule `lower/js/rvalue.rs::discriminant` prints by: a non-enum has one variant whose
/// discriminant is zero, and an enum with at most one *inhabited* variant, or one whose layout
/// stores no tag at all, has its discriminant known here. `ControlFlow<Infallible, T>` is the case
/// that matters — `Infallible` is uninhabited, so every `?` switches on a constant.
fn static_discriminant(table: &TypeTable, ty: TypeId) -> Option<i128> {
    let peeled = table.peeled(ty);
    let Some(repr) = table.enum_repr(peeled) else {
        return Some(0);
    };
    let variants = table.variants(peeled);
    let inhabited: Vec<usize> = variants
        .iter()
        .enumerate()
        .filter(|(_, variant)| {
            !variant
                .fields
                .iter()
                .any(|field| uninhabited(table, field.ty))
        })
        .map(|(index, _)| index)
        .collect();
    let untagged = match table.get(peeled).map(|descriptor| &descriptor.kind) {
        Some(TypeKind::Adt { niche, .. }) => {
            niche.is_none()
                && variants
                    .iter()
                    .all(|variant| variant.physical_tag.is_none())
                && !matches!(repr, EnumRepr::Number { .. })
        }
        _ => false,
    };
    if inhabited.len() > 1 && !untagged {
        return None;
    }
    let index = inhabited.first().copied().unwrap_or(0);
    Some(
        variants
            .get(index)
            .map_or(0, |variant| variant.logical_discr),
    )
}

/// Whether a type is uninhabited (`!`, a 0-variant enum, or an aggregate containing one).
fn uninhabited(table: &TypeTable, ty: TypeId) -> bool {
    crate::lower::js::value::is_uninhabited(table, ty)
}
