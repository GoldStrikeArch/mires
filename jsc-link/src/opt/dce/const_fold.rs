//! Constant propagation and folding over JIR-R: promoted constant references, static and
//! known-variant discriminants, constant comparisons, settled asserts, and constant switches.

use std::collections::{BTreeMap, BTreeSet};

use rcgjs_object::index_vec::IndexVec;

use crate::jir::repr::{Carrier, Func, OpKind, Proj, RTerm, Root, ValueDef, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId};
use crate::jir::types::{EnumRepr, NominalForm, TypeKind};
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

/// Projects a constant array or slice `ConstTree` at index `idx` (or `len - idx` when `from_end`).
fn index_const_tree<'a>(
    table: &TypeTable,
    tree: &'a ConstTree,
    ty: TypeId,
    offset: u64,
    from_end: bool,
) -> Option<(&'a ConstTree, TypeId)> {
    match (table.get(ty).map(|d| &d.kind), tree) {
        (Some(TypeKind::Array { element, length }), ConstTree::Aggregate(elems)) => {
            if elems.len() as u64 != *length {
                return None;
            }
            let idx = if from_end {
                length.checked_sub(offset)?
            } else {
                offset
            };
            if idx >= *length {
                return None;
            }
            let elem_tree = elems.get(usize::try_from(idx).ok()?)?;
            Some((elem_tree, *element))
        }
        (Some(TypeKind::Slice(element)), ConstTree::Slice(elems)) => {
            let len = elems.len() as u64;
            let idx = if from_end {
                len.checked_sub(offset)?
            } else {
                offset
            };
            if idx >= len {
                return None;
            }
            let elem_tree = elems.get(usize::try_from(idx).ok()?)?;
            Some((elem_tree, *element))
        }
        _ => None,
    }
}

/// Steps a `(ConstTree, TypeId)` through `[Downcast?, Field | ConstantIndex | Index(const)]*`
/// projections of a `BorrowView`.
fn project_const_tree<'a>(
    table: &TypeTable,
    values: &IndexVec<ValueId, ValueDef>,
    scalar_consts: &BTreeMap<ValueId, (u128, u8)>,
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
                // Transparent wrappers (`struct S(Result<i32, ()>)`, `ManuallyDrop<T>`, etc.)
                // encode their `ConstTree` directly at the inner field's type rather than wrapping
                // it in `ConstTree::Aggregate([inner])`. Projecting the transparent field keeps
                // `tree` intact and advances `ty`; any sibling ZST field declines safely.
                if pending_variant.is_none() {
                    if let Some(inner) = table.transparent_field(ty) {
                        if field == inner.field && inner.ty == field_ty {
                            ty = field_ty;
                            continue;
                        }
                        return None;
                    }
                }
                let next_tree = match tree {
                    ConstTree::Variant { variant, fields } => {
                        if !matches!(
                            table.get(ty).map(|d| &d.kind),
                            Some(TypeKind::Adt {
                                form: NominalForm::Enum,
                                ..
                            })
                        ) {
                            return None;
                        }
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
            Proj::ConstantIndex {
                offset, from_end, ..
            } if pending_variant.is_none() => {
                let (next_tree, next_ty) = index_const_tree(table, tree, ty, offset, from_end)?;
                tree = next_tree;
                ty = next_ty;
            }
            Proj::Index(idx_val) if pending_variant.is_none() => {
                let (false, bits) = table.int_info(values[idx_val].ty)? else {
                    return None;
                };
                let (raw, raw_bytes) = scalar_consts.get(&idx_val).copied()?;
                let idx = u64::try_from(mask_bits(mask(raw, raw_bytes), bits)).ok()?;
                let (next_tree, next_ty) = index_const_tree(table, tree, ty, idx, false)?;
                tree = next_tree;
                ty = next_ty;
            }
            _ => return None,
        }
    }
    if pending_variant.is_some() {
        return None;
    }
    Some((tree, ty))
}

fn collect_const_val_taints_and_scalars(
    func: &Func,
) -> (BTreeMap<ValueId, (u128, u8)>, BTreeSet<ValueId>) {
    let mut scalar_consts: BTreeMap<ValueId, (u128, u8)> = BTreeMap::new();
    let mut tainted: BTreeSet<ValueId> = BTreeSet::new();
    let mut derived_from: Vec<(ValueId, ValueId)> = Vec::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::SetField { base, v, .. } => {
                    tainted.insert(*base);
                    tainted.insert(*v);
                }
                OpKind::SetDiscriminant { base, .. } => {
                    tainted.insert(*base);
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
                    tainted.insert(*v);
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    glue,
                    ..
                } if !matches!(glue, crate::jir::semantic::DropGlue::None) => {
                    tainted.insert(*v);
                }
                OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                    if let Some(res) = op.result {
                        scalar_consts.insert(res, (*bits, *bytes));
                    }
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    if let Some(res) = op.result {
                        derived_from.push((res, *src));
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(src),
                    mutable: false,
                    ..
                } => {
                    if let Some(res) = op.result {
                        derived_from.push((res, *src));
                    }
                }
                OpKind::Const(_)
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::Deref(_)
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Assert { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::SpillRead(_)
                | OpKind::Zombie(_)
                | OpKind::Drop { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. } => {}
                other => {
                    other.for_each_use(|u| {
                        tainted.insert(u);
                    });
                }
            }
        }
        match &block.term {
            crate::jir::repr::RTerm::Return(Some(v)) => {
                tainted.insert(*v);
            }
            crate::jir::repr::RTerm::Goto(_, args) => {
                for v in args {
                    tainted.insert(*v);
                }
            }
            crate::jir::repr::RTerm::Switch { cases, default, .. } => {
                for (_, _, args) in cases {
                    for v in args {
                        tainted.insert(*v);
                    }
                }
                for v in &default.1 {
                    tainted.insert(*v);
                }
            }
            crate::jir::repr::RTerm::Invoke { normal, unwind, .. } => {
                for v in &normal.1 {
                    tainted.insert(*v);
                }
                for v in &unwind.1 {
                    tainted.insert(*v);
                }
            }
            _ => {}
        }
    }
    loop {
        let before = tainted.len();
        for &(dst, src) in &derived_from {
            if tainted.contains(&dst) {
                tainted.insert(src);
            }
        }
        if tainted.len() == before {
            break;
        }
    }
    for _ in 0..4 {
        let before = scalar_consts.len();
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else {
                    continue;
                };
                if scalar_consts.contains_key(&res) {
                    continue;
                }
                if let OpKind::Copy(src) | OpKind::Move(src) = &op.kind {
                    if let Some(c) = scalar_consts.get(src).copied() {
                        scalar_consts.insert(res, c);
                    }
                }
            }
        }
        if scalar_consts.len() == before {
            break;
        }
    }
    (scalar_consts, tainted)
}

/// Folds `Deref` of promoted constant references (`Const(ConstTree::Reference(inner))`,
/// `Const(ConstTree::Slice(elems))`) and pure projected `BorrowView`s thereof (including constant
/// array/slice element indices `Proj::ConstantIndex` and `Proj::Index(const)`) directly into
/// `OpKind::Const(sub_tree)` for direct, non-cloned pointees. This eliminates boxed 1-element
/// constant arrays (`&Some(Ordering::Less)`) as well as constant-indexed lookup-table reads such
/// as `K64[0..79]` in unrolled SHA-512 compression.
pub(super) fn fold_const_ref_derefs(func: &mut Func, table: &TypeTable) -> bool {
    let (scalar_consts, tainted) = collect_const_val_taints_and_scalars(func);

    let mut const_refs: BTreeMap<ValueId, (ConstTree, TypeId)> = BTreeMap::new();
    let mut const_vals: BTreeMap<ValueId, (ConstTree, TypeId)> = BTreeMap::new();
    for _ in 0..4 {
        let before = const_refs.len() + const_vals.len();
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(result) = op.result else {
                    continue;
                };
                if const_refs.contains_key(&result) || const_vals.contains_key(&result) {
                    continue;
                }
                let res_def = func.values[result];
                if res_def.carrier != Carrier::Baseline {
                    continue;
                }
                match &op.kind {
                    OpKind::Const(ConstTree::Reference(inner)) => {
                        if let Some((pointee, false, false)) = table.ptr_info(res_def.ty) {
                            const_refs.insert(result, ((**inner).clone(), pointee));
                        }
                    }
                    OpKind::Const(ConstTree::Variant { variant, fields })
                        if table
                            .ptr_info(res_def.ty)
                            .is_some_and(|(_, is_mut, is_raw)| !is_mut && !is_raw) =>
                    {
                        if let Some((pointee, false, false)) = table.ptr_info(res_def.ty) {
                            if let Some(elem) = fields.get(*variant as usize) {
                                const_refs.insert(result, (elem.clone(), pointee));
                            }
                        }
                    }
                    OpKind::Const(ConstTree::Slice(elems)) => {
                        if let Some((pointee, false, false)) = table.ptr_info(res_def.ty) {
                            const_refs.insert(result, (ConstTree::Slice(elems.clone()), pointee));
                        }
                    }
                    OpKind::Const(tree @ (ConstTree::Aggregate(_) | ConstTree::Variant { .. }))
                        if !tainted.contains(&result) =>
                    {
                        const_vals.insert(result, (tree.clone(), res_def.ty));
                    }
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        if let Some((tree, pointee)) = const_refs.get(src).cloned() {
                            if table
                                .ptr_info(res_def.ty)
                                .is_some_and(|(pt, is_mut, is_raw)| {
                                    !is_mut && !is_raw && pt == pointee
                                })
                            {
                                const_refs.insert(result, (tree, pointee));
                            }
                        } else if !tainted.contains(&result) {
                            if let Some((tree, ty)) = const_vals.get(src).cloned() {
                                if res_def.ty == ty {
                                    const_vals.insert(result, (tree, ty));
                                }
                            }
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } => {
                        let projected = if let [Proj::Deref, rest @ ..] = path.as_slice() {
                            const_refs.get(src).and_then(|(base_tree, base_ty)| {
                                project_const_tree(
                                    table,
                                    &func.values,
                                    &scalar_consts,
                                    base_tree,
                                    *base_ty,
                                    rest,
                                )
                            })
                        } else {
                            const_vals.get(src).and_then(|(base_tree, base_ty)| {
                                project_const_tree(
                                    table,
                                    &func.values,
                                    &scalar_consts,
                                    base_tree,
                                    *base_ty,
                                    path,
                                )
                            })
                        };
                        if let Some((sub_tree, sub_ty)) = projected {
                            if table
                                .ptr_info(res_def.ty)
                                .is_some_and(|(pt, is_mut, is_raw)| {
                                    !is_mut && !is_raw && pt == sub_ty
                                })
                            {
                                const_refs.insert(result, (sub_tree.clone(), sub_ty));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if const_refs.len() + const_vals.len() == before {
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
            let discr = if table.transparent_field(base_ty).is_some() {
                Some(0)
            } else {
                built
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
                    })
            };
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

/// Result of evaluating a constant `OpKind::Binary` op.
enum FoldedBinary {
    Comparison {
        value: bool,
        witness_op: BinaryOp,
        l: ScalarBits,
        r: ScalarBits,
    },
    Arith {
        result: ScalarBits,
        l: ScalarBits,
        r: ScalarBits,
    },
}

/// Evaluates pure wrapping integer binary arithmetic on masked scalar constants, guarding division
/// by zero and signed `MIN / -1` (`MIN % -1`).
fn eval_int_arith(
    op: BinaryOp,
    signed: bool,
    bits: u32,
    l: (u128, u8),
    r: (u128, u8),
) -> Option<ScalarBits> {
    if !matches!(bits, 8 | 16 | 32 | 64 | 128) {
        return None;
    }
    let bytes = (bits / 8) as u8;
    let ml = mask_bits(l.0, bits);
    let mr = mask_bits(r.0, bits);
    let out_bits = match op {
        BinaryOp::Add | BinaryOp::AddUnchecked => mask_bits(ml.wrapping_add(mr), bits),
        BinaryOp::Sub | BinaryOp::SubUnchecked => mask_bits(ml.wrapping_sub(mr), bits),
        BinaryOp::Mul | BinaryOp::MulUnchecked => mask_bits(ml.wrapping_mul(mr), bits),
        BinaryOp::BitAnd => mask_bits(ml & mr, bits),
        BinaryOp::BitOr => mask_bits(ml | mr, bits),
        BinaryOp::BitXor => mask_bits(ml ^ mr, bits),
        BinaryOp::Shl | BinaryOp::ShlUnchecked => {
            if r.1 == 0 {
                return None;
            }
            let shift = (mask(r.0, r.1) as u32) & (bits - 1);
            mask_bits(ml.wrapping_shl(shift), bits)
        }
        BinaryOp::Shr | BinaryOp::ShrUnchecked => {
            if r.1 == 0 {
                return None;
            }
            let shift = (mask(r.0, r.1) as u32) & (bits - 1);
            if signed {
                mask_bits((signed_value(ml, bits) >> shift) as u128, bits)
            } else {
                mask_bits(ml >> shift, bits)
            }
        }
        BinaryOp::Div => {
            if signed {
                let sl = signed_value(ml, bits);
                let sr = signed_value(mr, bits);
                let min = if bits == 128 {
                    i128::MIN
                } else {
                    -(1i128 << (bits - 1))
                };
                if sr == 0 || (sl == min && sr == -1) {
                    return None;
                }
                mask_bits((sl / sr) as u128, bits)
            } else {
                if mr == 0 {
                    return None;
                }
                mask_bits(ml / mr, bits)
            }
        }
        BinaryOp::Rem => {
            if signed {
                let sl = signed_value(ml, bits);
                let sr = signed_value(mr, bits);
                let min = if bits == 128 {
                    i128::MIN
                } else {
                    -(1i128 << (bits - 1))
                };
                if sr == 0 || (sl == min && sr == -1) {
                    return None;
                }
                mask_bits((sl % sr) as u128, bits)
            } else {
                if mr == 0 {
                    return None;
                }
                mask_bits(ml % mr, bits)
            }
        }
        _ => return None,
    };
    Some(ScalarBits {
        bits: out_bits,
        bytes,
    })
}

struct BinaryEvalCx<'a> {
    values: &'a IndexVec<ValueId, ValueDef>,
    table: &'a TypeTable,
    constants: &'a BTreeMap<ValueId, (u128, u8)>,
}

impl BinaryEvalCx<'_> {
    fn eval(
        &self,
        result: ValueId,
        binary: BinaryOp,
        l: ValueId,
        r: ValueId,
        ty: TypeId,
    ) -> Option<FoldedBinary> {
        let res_def = self.values[result];
        if res_def.carrier != Carrier::Baseline {
            return None;
        }
        let l_val = self.constants.get(&l).copied()?;
        let r_val = self.constants.get(&r).copied()?;

        if let Some((signed, bits)) = self.table.int_info(ty) {
            let ord = if signed {
                signed_value(mask_bits(l_val.0, bits), bits)
                    .cmp(&signed_value(mask_bits(r_val.0, bits), bits))
            } else {
                mask_bits(l_val.0, bits).cmp(&mask_bits(r_val.0, bits))
            };
            let cmp = match binary {
                BinaryOp::Eq => Some((ord.is_eq(), BinaryOp::Eq)),
                BinaryOp::Ne => Some((ord.is_ne(), BinaryOp::Ne)),
                BinaryOp::Lt => Some((ord.is_lt(), BinaryOp::Lt)),
                BinaryOp::Le => Some((ord.is_le(), BinaryOp::Le)),
                BinaryOp::Gt => Some((ord.is_gt(), BinaryOp::Gt)),
                BinaryOp::Ge => Some((ord.is_ge(), BinaryOp::Ge)),
                _ => None,
            };
            if let Some((value, witness_op)) = cmp {
                return Some(FoldedBinary::Comparison {
                    value,
                    witness_op,
                    l: ScalarBits {
                        bits: l_val.0,
                        bytes: l_val.1,
                    },
                    r: ScalarBits {
                        bits: r_val.0,
                        bytes: r_val.1,
                    },
                });
            }
            if self.table.peeled(res_def.ty) != self.table.peeled(ty) {
                return None;
            }
            let r_ty = self.values[r].ty;
            let rhs_ok = match binary {
                BinaryOp::Shl | BinaryOp::ShlUnchecked | BinaryOp::Shr | BinaryOp::ShrUnchecked => {
                    self.table.int_info(r_ty).is_some()
                }
                _ => self.table.int_info(r_ty) == Some((signed, bits)),
            };
            if !rhs_ok {
                return None;
            }
            let folded = eval_int_arith(binary, signed, bits, l_val, r_val)?;
            return Some(FoldedBinary::Arith {
                result: folded,
                l: ScalarBits {
                    bits: l_val.0,
                    bytes: l_val.1,
                },
                r: ScalarBits {
                    bits: r_val.0,
                    bytes: r_val.1,
                },
            });
        }

        if matches!(
            self.table.get(self.table.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Bool)
        ) {
            let lb = mask(l_val.0, l_val.1) != 0;
            let rb = mask(r_val.0, r_val.1) != 0;
            let ord = lb.cmp(&rb);
            let (value, witness_op) = match binary {
                BinaryOp::Eq => (ord.is_eq(), BinaryOp::Eq),
                BinaryOp::Ne => (ord.is_ne(), BinaryOp::Ne),
                BinaryOp::Lt => (ord.is_lt(), BinaryOp::Lt),
                BinaryOp::Le => (ord.is_le(), BinaryOp::Le),
                BinaryOp::Gt => (ord.is_gt(), BinaryOp::Gt),
                BinaryOp::Ge => (ord.is_ge(), BinaryOp::Ge),
                // For `TypeKind::Bool`, `l ^ r` is `l != r`.
                BinaryOp::BitXor => (ord.is_ne(), BinaryOp::Ne),
                _ => return None,
            };
            return Some(FoldedBinary::Comparison {
                value,
                witness_op,
                l: ScalarBits {
                    bits: u128::from(lb),
                    bytes: 1,
                },
                r: ScalarBits {
                    bits: u128::from(rb),
                    bytes: 1,
                },
            });
        }
        None
    }
}

/// Folds constant integer/bool comparisons and pure wrapping integer binary arithmetic ops to
/// scalar constants, propagating derived constants to a short fixpoint so multi-step expressions
/// (such as `(1 << 4) - 1` or `size_of::<T>() * 4 < 32`) fold completely with independent witnesses.
pub(super) fn fold_constant_comparisons(
    func: &mut Func,
    table: &TypeTable,
    witnesses: &mut Vec<Witness>,
) -> bool {
    let mut constants: BTreeMap<ValueId, (u128, u8)> = BTreeMap::new();
    let mut const_type_ids: BTreeMap<ValueId, u128> = BTreeMap::new();
    for _ in 0..8 {
        let before = constants.len() + const_type_ids.len();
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
                    OpKind::Const(tree) => {
                        if let Some((_, bits)) =
                            crate::opt::type_id_fold::extract_const_type_id(tree)
                        {
                            const_type_ids.insert(result, bits);
                        }
                    }
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        if let Some(c) = constants.get(src).copied() {
                            constants.insert(result, c);
                        }
                        if let Some(&bits) = const_type_ids.get(src) {
                            const_type_ids.insert(result, bits);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v,
                        to,
                        ..
                    } => {
                        if let Some(&bits) = const_type_ids.get(v) {
                            if table.int_info(*to).is_some_and(|(_, b)| b == 128) {
                                constants.insert(result, (bits, 16));
                            }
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
                    OpKind::Binary {
                        op: binary,
                        l,
                        r,
                        ty,
                    } => {
                        let cx = BinaryEvalCx {
                            values: &func.values,
                            table,
                            constants: &constants,
                        };
                        if let Some(folded) = cx.eval(result, *binary, *l, *r, *ty) {
                            match folded {
                                FoldedBinary::Comparison { value, .. } => {
                                    constants.insert(result, (u128::from(value), 1));
                                }
                                FoldedBinary::Arith { result: sb, .. } => {
                                    constants.insert(result, (sb.bits, sb.bytes));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if constants.len() + const_type_ids.len() == before {
            break;
        }
    }
    let mut changed = false;
    let cx = BinaryEvalCx {
        values: &func.values,
        table,
        constants: &constants,
    };
    for block in &mut func.blocks {
        for op in &mut block.plain_ops {
            let Some(result) = op.result else {
                continue;
            };
            let OpKind::Binary {
                op: binary,
                l,
                r,
                ty,
            } = &op.kind
            else {
                continue;
            };
            let Some(folded) = cx.eval(result, *binary, *l, *r, *ty) else {
                continue;
            };
            match folded {
                FoldedBinary::Comparison {
                    value,
                    witness_op,
                    l,
                    r,
                } => {
                    witnesses.push(Witness::ConstFold {
                        op: witness_op,
                        ty: *ty,
                        l,
                        r,
                        result: value,
                    });
                    op.kind = OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(value),
                        bytes: 1,
                    });
                }
                FoldedBinary::Arith { result: sb, l, r } => {
                    witnesses.push(Witness::ConstArithFold {
                        op: *binary,
                        ty: *ty,
                        l,
                        r,
                        result: sb,
                    });
                    op.kind = OpKind::Const(ConstTree::Scalar {
                        bits: sb.bits,
                        bytes: sb.bytes,
                    });
                }
            }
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
    if table.transparent_field(ty).is_some() {
        return Some(0);
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
    use crate::jir::types::{IntFacts, IntRepr, JsFacts, LayoutFacts, TypeDescriptor, TypeMeta};
    use crate::jir::OriginId;

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const I8: TypeId = TypeId(2);
    const BOOL: TypeId = TypeId(3);

    fn test_table() -> TypeTable {
        let mut table = TypeTable::new();
        let mk_int = |id: TypeId, signed: bool, bits: u32| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, bits },
            layout: LayoutFacts {
                size: Some(u64::from(bits / 8)),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed,
                    bits,
                    repr: IntRepr::Number,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        };
        table.insert(mk_int(U32, false, 32));
        table.insert(mk_int(I8, true, 8));
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts {
                size: Some(1),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: BOOL,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        table
    }

    fn builder(result: TypeId) -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result,
            },
        )
    }

    #[test]
    fn folds_multi_step_integer_arithmetic_chain_with_valid_witnesses() {
        let table = test_table();
        let mut b = builder(BOOL);
        let e = FuncBuilder::ENTRY;
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            O,
        );
        let four = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
            U32,
            O,
        );
        let shl = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Shl,
                l: one,
                r: four,
                ty: U32,
            },
            U32,
            O,
        );
        let sub = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: shl,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let fifteen = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 15, bytes: 4 }),
            U32,
            O,
        );
        let eq = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: sub,
                r: fifteen,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(eq)));
        let mut func = b.finish();

        let mut witnesses = Vec::new();
        assert!(fold_constant_comparisons(&mut func, &table, &mut witnesses));
        func.verify(&table).expect("folded func verifies");
        crate::opt::witness::check_all(&witnesses, &func, &table)
            .expect("all ConstArithFold and ConstFold witnesses check");

        assert!(matches!(
            func.blocks[e].plain_ops[2].kind,
            OpKind::Const(ConstTree::Scalar { bits: 16, bytes: 4 })
        ));
        assert!(matches!(
            func.blocks[e].plain_ops[3].kind,
            OpKind::Const(ConstTree::Scalar { bits: 15, bytes: 4 })
        ));
        assert!(matches!(
            func.blocks[e].plain_ops[5].kind,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 })
        ));
    }

    #[test]
    fn skips_trapping_div_and_rem_while_folding_safe_signed_arith() {
        let table = test_table();
        let mut b = builder(I8);
        let e = FuncBuilder::ENTRY;
        let min_i8 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0x80,
                bytes: 1,
            }),
            I8,
            O,
        );
        let neg_one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0xff,
                bytes: 1,
            }),
            I8,
            O,
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
            I8,
            O,
        );
        let one_u32 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            O,
        );
        let _div_ovf = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Div,
                l: min_i8,
                r: neg_one,
                ty: I8,
            },
            I8,
            O,
        );
        let _rem_zero = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Rem,
                l: min_i8,
                r: zero,
                ty: I8,
            },
            I8,
            O,
        );
        let shr = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Shr,
                l: min_i8,
                r: one_u32,
                ty: I8,
            },
            I8,
            O,
        );
        b.terminate(e, RTerm::Return(Some(shr)));
        let mut func = b.finish();

        let mut witnesses = Vec::new();
        assert!(fold_constant_comparisons(&mut func, &table, &mut witnesses));
        func.verify(&table).expect("folded func verifies");
        crate::opt::witness::check_all(&witnesses, &func, &table).expect("witness checks");

        assert!(matches!(
            func.blocks[e].plain_ops[4].kind,
            OpKind::Binary {
                op: BinaryOp::Div,
                ..
            }
        ));
        assert!(matches!(
            func.blocks[e].plain_ops[5].kind,
            OpKind::Binary {
                op: BinaryOp::Rem,
                ..
            }
        ));
        assert!(matches!(
            func.blocks[e].plain_ops[6].kind,
            OpKind::Const(ConstTree::Scalar {
                bits: 0xc0,
                bytes: 1
            })
        ));
    }
}
