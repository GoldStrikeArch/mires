//! 64-bit `NullNiche` enum (`Option<NonZero<u64|i64>>`) scalar-pair metadata, pack/unpack
//! helpers, and per-function SSA scalarization analysis.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlockId, RTerm, Root, ValueId};
use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{CastKind, ConstTree, DropGlue};
use mires_object::jir::types::{AdtKind, EnumRepr, EnumTagLayout, TypeId, TypeKind, TypeTable};

use crate::lower::plan::{CopyOperand, Plan};

use super::super::{value, JsCx};
use super::analyze::FuncUseIndex;
use super::arrays::{PairArrayAnalysis, PairArrayStorage};
use super::carriers::{pair_names, BigIntExpr, I64PairExpr, Int32Expr};
use super::{i64_signedness, is_i64};

/// Verified layout & representation facts for a 64-bit `NullNiche` enum whose zero bit pattern
/// (`niche_value == 0`) encodes `none_variant` and whose sole non-ZST payload field in
/// `some_variant` is a 64-bit integer (`u64` / `i64` / `NonZero<u64>` / `NonZero<i64>` or
/// transparent wrapper around one).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NullNicheI64Info {
    /// Peeled enum `TypeId`.
    pub enum_ty: TypeId,
    /// Variant index of the zero-niche (`None`) variant.
    pub none_variant: u32,
    /// Variant index of the untagged (`Some`) variant.
    pub some_variant: u32,
    /// Field index of the 64-bit integer payload inside `some_variant` (`0` for `NullNiche`).
    pub some_field: u32,
    /// Type of the 64-bit integer payload field.
    pub payload_ty: TypeId,
    /// Signedness of the 64-bit payload (`true` for `i64`/`NonZeroI64`, `false` for `u64`/`NonZeroU64`).
    pub signed: bool,
}

/// Returns `Some(info)` iff `ty` is a 64-bit `NullNiche` enum whose niche bit pattern is
/// strictly `0` (`None` <=> `(0, 0)`, `Some(v)` <=> non-zero 64-bit `(v.lo, v.hi)`).
///
/// Fails closed (`None`) for any non-zero niche value, multi-niche enum, transparent union
/// wrapper, or non-64-bit payload.
pub fn null_niche_i64_info(table: &TypeTable, ty: TypeId) -> Option<NullNicheI64Info> {
    if table.is_zst(ty) || table.crosses_transparent_union(ty) {
        return None;
    }
    let peeled = table.peeled(ty);
    let EnumRepr::Specialized(mires_object::jir::types::SpecializedEnumRepr::NullNiche {
        none_variant,
        some_variant,
    }) = table.enum_repr(peeled)?
    else {
        return None;
    };
    let some_field = 0u32;
    let TypeKind::Adt {
        kind:
            AdtKind::Enum {
                variants,
                tag_layout: EnumTagLayout::Niche(niche),
                ..
            },
        ..
    } = value::kind(table, peeled)?
    else {
        return None;
    };
    let none_variant_u32 = none_variant.as_u32();
    let some_variant_u32 = some_variant.as_u32();
    if value::size_of(table, peeled) != Some(8)
        || value::niche_width(table, variants.as_slice(), niche) != Some(64)
        || niche.untagged_variant != some_variant
    {
        return None;
    }
    let tags = value::niche_variant_tags(table, variants.as_slice(), niche, 64)?;
    let &[(tag_variant, raw_bits)] = tags.as_slice() else {
        return None;
    };
    if tag_variant != none_variant_u32 || raw_bits != 0 {
        return None;
    }
    if value::niche_variant(table, variants.as_slice(), niche, 0) != none_variant_u32
        || value::niche_variant(table, variants.as_slice(), niche, 1) != some_variant_u32
        || value::niche_variant(table, variants.as_slice(), niche, u128::from(u64::MAX))
            != some_variant_u32
    {
        return None;
    }
    let none_desc = variants.get(none_variant)?;
    if none_desc.fields.iter().any(|f| !table.is_zst(f.ty)) {
        return None;
    }
    let some_desc = variants.get(some_variant)?;
    let payload_field = some_desc
        .fields
        .get(mires_object::jir::types::FieldIdx(some_field))?;
    if some_desc
        .fields
        .iter()
        .enumerate()
        .any(|(i, f)| i != some_field as usize && !table.is_zst(f.ty))
    {
        return None;
    }
    let payload_ty = payload_field.ty;
    if table.crosses_transparent_union(payload_ty) || value::size_of(table, payload_ty) != Some(8) {
        return None;
    }
    let signed = i64_signedness(table, payload_ty)?;
    Some(NullNicheI64Info {
        enum_ty: peeled,
        none_variant: none_variant_u32,
        some_variant: some_variant_u32,
        some_field,
        payload_ty,
        signed,
    })
}

/// Computes `lo | hi` (which is strictly `0` iff `(lo, hi) == (0, 0)`), simplifying constant lanes.
pub fn null_niche_or_expr(pair: I64PairExpr) -> Expr {
    if let Some(v) = pair.const_u64() {
        let or_bits = ((v as u32) | ((v >> 32) as u32)) as i32;
        return jsast::num(f64::from(or_bits));
    }
    if pair.lo.is_zero() {
        return pair.hi.into_expr();
    }
    if pair.hi.is_zero() {
        return pair.lo.into_expr();
    }
    jsast::binary(JsBinOp::BitOr, pair.lo.into_expr(), pair.hi.into_expr())
}

/// Materializes a trivial signed-`Int32` [`I64PairExpr`] representing a 64-bit `NullNiche` enum
/// into its canonical JS representation `BigInt | null`:
/// `(lo | hi) === 0 ? null : pair.into_bigint(signed)`.
pub fn pack_null_niche_i64(signed: bool, pair: I64PairExpr) -> Expr {
    if let Some(v) = pair.const_u64() {
        return if v == 0 {
            jsast::null()
        } else {
            value::wide_int_literal(signed, 64, u128::from(v))
        };
    }
    let or_expr = null_niche_or_expr(pair.clone());
    let is_none = jsast::binary(JsBinOp::StrictEq, or_expr, jsast::num(0.0));
    let packed = pair.into_bigint(signed).into_expr();
    jsast::cond(is_none, jsast::null(), packed)
}

/// Materializes a potentially non-trivial [`I64PairExpr`] (capturing non-trivial lanes into `$tN`
/// temporaries in `stmts`) into canonical `BigInt | null` without duplicating side effects.
pub fn pack_null_niche_i64_stmts(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    pair: I64PairExpr,
) -> Expr {
    if pair.const_u64().is_some() {
        return pack_null_niche_i64(signed, pair);
    }
    let pair = pair.materialize(cx, stmts);
    pack_null_niche_i64(signed, pair)
}

/// Unpacks a canonical `BigInt | null` 64-bit `NullNiche` expression into an [`I64PairExpr`]
/// (`null` -> `(0, 0)`, non-null `BigInt` -> `(asIntN(32, src), asIntN(32, src >> 32n))`) with
/// zero `BigInt` operations on the `null` fast path.
pub fn unpack_null_niche_i64_stmts(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    src: Expr,
) -> I64PairExpr {
    if matches!(src, Expr::Null) {
        return I64PairExpr::zero();
    }
    let src = BigIntExpr::from_bigint(src).materialize(cx, stmts);
    let is_null = jsast::binary(JsBinOp::StrictEq, src.clone().into_expr(), jsast::null());
    let unpacked = src.unpack_to_pair();
    I64PairExpr::new(
        Int32Expr::cond(is_null.clone(), Int32Expr::zero(), unpacked.lo),
        Int32Expr::cond(is_null, Int32Expr::zero(), unpacked.hi),
    )
}

/// Per-function scalarization plan for 64-bit `NullNiche` enums (`Option<NonZero<u64|i64>>` and
/// general zero-niche 64-bit enums) kept as normalized signed-`Int32` `(lo, hi)` pairs where
/// `(0, 0)` represents `None` and non-zero `(lo, hi)` represents `Some(payload)`.
#[derive(Clone, Debug, Default)]
pub(in super::super) struct NullNicheI64Analysis {
    /// Every SSA `ValueId` scalarized to a signed-`Int32` `(lo, hi)` pair.
    pub values: BTreeMap<ValueId, NullNicheI64Info>,
    /// Subset of `values` that has an escaping consumer reading canonical `BigInt | null`.
    pub escaping: BTreeSet<ValueId>,
    /// Backing `(lo_var, hi_var)` local names for every non-inline `ValueId` in `values`.
    /// `lo_var` is the already-declared `plan.names[v]`; `hi_var` is a fresh companion local
    /// declared via `emit::emit`'s `structure_temps` and shared across coalesced `ValueId`s.
    pub slots: BTreeMap<ValueId, (String, String)>,
    /// Deduplicated companion `hi_var` declarations to emit in the function prelude.
    pub hi_decls: Vec<String>,
}

fn const_tree_is_i64_scalar(table: &TypeTable, mut tree: &ConstTree, mut ty: TypeId) -> bool {
    for _ in 0..16 {
        let Some(desc) = table.get(ty) else {
            return false;
        };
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
                        if let Some(sub) = fields.get(inner.field.as_usize()) {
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
    is_i64(table, ty) && matches!(tree, ConstTree::Scalar { .. })
}

fn null_niche_producer_kind_ok(
    func: &Func,
    table: &TypeTable,
    op: &Op,
    info: NullNicheI64Info,
) -> bool {
    match &op.kind {
        OpKind::Cast {
            kind: CastKind::Transmute,
            from,
            ..
        } => is_i64(table, *from),
        OpKind::Cast {
            kind: CastKind::Subtype,
            ..
        }
        | OpKind::Copy(_)
        | OpKind::Move(_) => true,
        OpKind::Aggregate {
            ty,
            variant,
            active_field: None,
            fields,
        } => {
            table.peeled(*ty) == info.enum_ty
                && (*variant == info.none_variant
                    || (*variant == info.some_variant
                        && fields
                            .get(info.some_field as usize)
                            .is_some_and(|&fv| is_i64(table, func.values[fv].ty))))
        }
        OpKind::Const(ConstTree::Variant { variant, fields }) => {
            variant.as_u32() == info.none_variant
                || (variant.as_u32() == info.some_variant
                    && fields
                        .get(info.some_field as usize)
                        .is_some_and(|f| const_tree_is_i64_scalar(table, f, info.payload_ty)))
        }
        OpKind::Const(ConstTree::Scalar {
            width: mires_object::jir::types::IntWidth::W64,
            ..
        }) => true,
        _ => false,
    }
}

/// Identifies 64-bit `NullNiche` enum SSA values (`Option<NonZero<u64|i64>>` and any zero-niche
/// 64-bit enum) that can stay in normalized signed-`Int32` `(lo, hi)` pair form across
/// `Transmute`, `Aggregate`, `Const`, `Copy`/`Move`, `Phi`, `Discriminant`, and `Field` without
/// boxing to `BigInt`, materializing `(lo | hi) === 0 ? null : pack_bigint(...)` only at single
/// non-looping escaping uses.
pub(super) fn compute_null_niche_i64(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &FuncUseIndex,
    pair_arrays: &PairArrayAnalysis,
) -> NullNicheI64Analysis {
    let entry_param_names: HashSet<&str> = func
        .params()
        .iter()
        .filter_map(|p| plan.names.get(p).map(String::as_str))
        .collect();
    let declared_scalar_names: HashSet<&str> = plan
        .declared_order
        .iter()
        .filter(|&&w| {
            !pair_arrays.is_skipped_decl(w)
                && !is_i64(table, func.values[w].ty)
                && !plan.physical_slices.contains(&w)
                && !plan.physical_slots.contains(&w)
        })
        .filter_map(|w| plan.names.get(w).map(String::as_str))
        .filter(|name| !entry_param_names.contains(name))
        .collect();
    let can_store_slot = |v: ValueId| -> bool {
        if plan.physical_slices.contains(&v) || plan.physical_slots.contains(&v) {
            return false;
        }
        if plan.inline.contains(&v) {
            return true;
        }
        match plan.names.get(&v) {
            Some(name) => declared_scalar_names.contains(name.as_str()),
            None => true,
        }
    };

    let mut cands: BTreeMap<ValueId, NullNicheI64Info> = BTreeMap::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_id.0 > 0 {
            for &param in &block.params {
                if func.values[param].carrier == Carrier::Baseline
                    && can_store_slot(param)
                    && !uses.setfield_bases.contains(&param)
                {
                    if let Some(info) = null_niche_i64_info(table, func.values[param].ty) {
                        cands.insert(param, info);
                    }
                }
            }
        }
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            if func.values[res].carrier != Carrier::Baseline
                || !can_store_slot(res)
                || uses.setfield_bases.contains(&res)
            {
                continue;
            }
            let Some(info) = null_niche_i64_info(table, func.values[res].ty) else {
                continue;
            };
            if null_niche_producer_kind_ok(func, table, op, info) {
                cands.insert(res, info);
            }
        }
    }
    if cands.is_empty() {
        return NullNicheI64Analysis::default();
    }

    let mut incoming: Vec<Vec<&[ValueId]>> = vec![Vec::new(); func.blocks.len()];
    for block in &func.blocks {
        for (target, args) in block.term.edges() {
            if let Some(slot) = incoming.get_mut(target.0 as usize) {
                slot.push(args);
            }
        }
    }

    let escaping_counts =
        prune_null_niche_i64_fixpoint(func, plan, table, defs, uses, &incoming, &mut cands);
    if cands.is_empty() {
        return NullNicheI64Analysis::default();
    }

    retain_useful_null_niche_i64(func, table, defs, uses, &incoming, &mut cands);
    if cands.is_empty() {
        return NullNicheI64Analysis::default();
    }

    let (slots, hi_decls) = allocate_null_niche_i64_slots(plan, pair_arrays, &cands);
    let escaping: BTreeSet<ValueId> = escaping_counts
        .into_keys()
        .filter(|v| cands.contains_key(v))
        .collect();

    NullNicheI64Analysis {
        values: cands,
        escaping,
        slots,
        hi_decls,
    }
}

/// Greatest-fixpoint pruning for 64-bit `NullNiche` candidates: removes mismatched `BlockParam`/
/// `Copy`/`Move`/`Subtype` chains, inconsistent `CopyOperand::Temp` cycles, place-taking uses, and
/// multi-escape or cross-block escaping uses.
fn prune_null_niche_i64_fixpoint(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &FuncUseIndex,
    incoming: &[Vec<&[ValueId]>],
    cands: &mut BTreeMap<ValueId, NullNicheI64Info>,
) -> BTreeMap<ValueId, usize> {
    let mut escaping_counts: BTreeMap<ValueId, usize> = BTreeMap::new();
    loop {
        let mut removed = false;
        escaping_counts.clear();

        removed |= prune_null_niche_propagated_defs(func, incoming, cands);
        removed |= prune_null_niche_copy_temps(plan, cands);

        let snapshot: Vec<(ValueId, NullNicheI64Info)> =
            cands.iter().map(|(&v, &info)| (v, info)).collect();
        for (v, info) in snapshot {
            if !cands.contains_key(&v) {
                continue;
            }
            match check_null_niche_consumers(func, table, defs, uses, cands, v, info) {
                Some(esc_count) => {
                    if esc_count > 0 {
                        escaping_counts.insert(v, esc_count);
                    }
                }
                None => {
                    cands.remove(&v);
                    removed = true;
                }
            }
        }

        if !removed {
            break;
        }
    }
    escaping_counts
}

fn prune_null_niche_propagated_defs(
    func: &Func,
    incoming: &[Vec<&[ValueId]>],
    cands: &mut BTreeMap<ValueId, NullNicheI64Info>,
) -> bool {
    let mut removed = false;
    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_id.0 > 0 {
            let preds = &incoming[block_id.0 as usize];
            for (pos, &param) in block.params.iter().enumerate() {
                let Some(&info) = cands.get(&param) else {
                    continue;
                };
                let all_ok = !preds.is_empty()
                    && preds.iter().all(|args| {
                        args.get(pos)
                            .is_some_and(|arg| cands.get(arg) == Some(&info))
                    });
                if !all_ok {
                    cands.remove(&param);
                    removed = true;
                }
            }
        }
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            let Some(&info) = cands.get(&res) else {
                continue;
            };
            let ok = match &op.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => cands.get(src) == Some(&info),
                _ => true,
            };
            if !ok {
                cands.remove(&res);
                removed = true;
            }
        }
    }
    removed
}

fn prune_null_niche_copy_temps(
    plan: &Plan,
    cands: &mut BTreeMap<ValueId, NullNicheI64Info>,
) -> bool {
    let mut removed = false;
    for copies in plan.copies.values() {
        let mut temp_src: HashMap<u32, ValueId> = HashMap::new();
        let mut temp_dsts: HashMap<u32, Vec<ValueId>> = HashMap::new();
        for copy in copies {
            match (copy.dst, copy.src) {
                (CopyOperand::Value(d), CopyOperand::Value(s)) => {
                    if let Some(&d_info) = cands.get(&d) {
                        if cands.get(&s) != Some(&d_info) {
                            cands.remove(&d);
                            removed = true;
                        }
                    }
                }
                (CopyOperand::Temp(t), CopyOperand::Value(s)) => {
                    temp_src.insert(t, s);
                }
                (CopyOperand::Value(d), CopyOperand::Temp(t)) => {
                    temp_dsts.entry(t).or_default().push(d);
                }
                (CopyOperand::Temp(_), CopyOperand::Temp(_)) => {}
            }
        }
        for (t, s) in temp_src {
            let Some(ds) = temp_dsts.get(&t) else {
                if cands.remove(&s).is_some() {
                    removed = true;
                }
                continue;
            };
            let s_info = cands.get(&s).copied();
            let all_match = match s_info {
                Some(info) => ds.iter().all(|d| cands.get(d) == Some(&info)),
                None => ds.iter().all(|d| !cands.contains_key(d)),
            };
            if !all_match {
                if cands.remove(&s).is_some() {
                    removed = true;
                }
                for d in ds {
                    if cands.remove(d).is_some() {
                        removed = true;
                    }
                }
            }
        }
    }
    removed
}

/// Validates all op and terminator consumers of `v`, returning `Some(esc_count)` (`0` or `1`) if
/// `v` can stay pair-lowered, or `None` to disqualify `v`.
fn check_null_niche_consumers(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &FuncUseIndex,
    cands: &BTreeMap<ValueId, NullNicheI64Info>,
    v: ValueId,
    info: NullNicheI64Info,
) -> Option<usize> {
    let def_block = defs.get(v).copied().flatten().map(|(bi, _)| RBlockId(bi));
    let mut esc_count = 0usize;

    for &(bi, oi) in &uses.val_uses[v.0 as usize] {
        let op = func.blocks[bi].op(oi)?;
        let is_place_use = match &op.kind {
            OpKind::BorrowView {
                root: Root::Value(r),
                ..
            }
            | OpKind::RawView {
                root: Root::Value(r),
                ..
            } => *r == v,
            OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => *base == v,
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue,
            } => *r == v && (*glue != DropGlue::None || !path.is_empty()),
            _ => false,
        };
        if is_place_use {
            return None;
        }
        let is_pair_native = match &op.kind {
            OpKind::Discriminant(base) => *base == v && op.result.is_some(),
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                *base == v
                    && op.result.is_some_and(|r| {
                        table.is_zst(func.values[r].ty)
                            || (*variant == Some(info.some_variant) && *field == info.some_field)
                    })
            }
            OpKind::Copy(s)
            | OpKind::Move(s)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: s,
                ..
            } => *s == v && op.result.is_some_and(|r| cands.get(&r) == Some(&info)),
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                to,
                ..
            } => {
                *s == v
                    && is_i64(table, *to)
                    && op.result.is_some_and(|r| is_i64(table, func.values[r].ty))
            }
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } => *r == v && path.is_empty(),
            _ => false,
        };
        if !is_pair_native {
            // Only allow escaping op uses in the defining block so we never hoist a
            // `BigInt` materialization into an inner loop.
            if def_block != Some(bi) {
                return None;
            }
            op.kind.for_each_use(|u| {
                if u == v {
                    esc_count += 1;
                }
            });
        }
    }

    if uses.term_used[v.0 as usize] {
        for (bi, block) in func.blocks.iter_enumerated() {
            match &block.term {
                RTerm::Switch { scrut, .. } if *scrut == v => return None,
                RTerm::Return(Some(u)) | RTerm::Throw(Some(u)) if *u == v => esc_count += 1,
                _ => {}
            }
            for (target, args) in block.term.edges() {
                let target_params = &func.blocks[target].params;
                for (pos, &arg) in args.iter().enumerate() {
                    if arg != v {
                        continue;
                    }
                    let target_in_set = target != RBlockId(0)
                        && target_params
                            .get(pos)
                            .is_some_and(|p| cands.get(p) == Some(&info));
                    if !target_in_set {
                        if def_block != Some(bi) {
                            return None;
                        }
                        esc_count += 1;
                    }
                }
            }
        }
    }
    (esc_count <= 1).then_some(esc_count)
}

/// Retains only connected components (under `Copy`/`Move`/`Subtype`/`BlockParam` edges within
/// `cands`) that reach at least one direct pair-native consumer (`Discriminant`, `Field`, or
/// `Transmute` to 64-bit int). Closing bidirectionally preserves all fixpoint invariants.
fn retain_useful_null_niche_i64(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &FuncUseIndex,
    incoming: &[Vec<&[ValueId]>],
    cands: &mut BTreeMap<ValueId, NullNicheI64Info>,
) {
    let mut forward_edges: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            if !cands.contains_key(&res) {
                continue;
            }
            if let OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } = &op.kind
            {
                if cands.contains_key(src) {
                    forward_edges.entry(*src).or_default().push(res);
                }
            }
        }
        if block_id.0 > 0 {
            for (pos, &param) in block.params.iter().enumerate() {
                if !cands.contains_key(&param) {
                    continue;
                }
                for args in &incoming[block_id.0 as usize] {
                    if let Some(&arg) = args.get(pos) {
                        if cands.contains_key(&arg) {
                            forward_edges.entry(arg).or_default().push(param);
                        }
                    }
                }
            }
        }
    }

    let mut useful: BTreeSet<ValueId> = BTreeSet::new();
    let mut worklist: Vec<ValueId> = Vec::new();
    for (&v, &info) in cands.iter() {
        let has_direct_pair_consumer = uses.val_uses[v.0 as usize].iter().any(|&(bi, oi)| {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Discriminant(base) => *base == v && op.result.is_some(),
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    *base == v
                        && *variant == Some(info.some_variant)
                        && *field == info.some_field
                        && op.result.is_some()
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    to,
                    ..
                } => {
                    *s == v
                        && is_i64(table, *to)
                        && op.result.is_some_and(|r| is_i64(table, func.values[r].ty))
                }
                _ => false,
            }
        });
        if has_direct_pair_consumer && useful.insert(v) {
            worklist.push(v);
        }
    }

    while let Some(v) = worklist.pop() {
        if let Some(nexts) = forward_edges.get(&v) {
            for &dst in nexts {
                if cands.contains_key(&dst) && useful.insert(dst) {
                    worklist.push(dst);
                }
            }
        }
        if let Some((bi, oi)) = defs.get(v).copied().flatten() {
            if let Some(op) = func.blocks[RBlockId(bi)].op(oi as usize) {
                if let OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } = &op.kind
                {
                    if cands.contains_key(src) && useful.insert(*src) {
                        worklist.push(*src);
                    }
                }
            }
        } else {
            for (block_id, block) in func.blocks.iter_enumerated() {
                if block_id.0 == 0 {
                    continue;
                }
                if let Some(pos) = block.params.iter().position(|&p| p == v) {
                    for args in &incoming[block_id.0 as usize] {
                        if let Some(&arg) = args.get(pos) {
                            if cands.contains_key(&arg) && useful.insert(arg) {
                                worklist.push(arg);
                            }
                        }
                    }
                    break;
                }
            }
        }
    }
    cands.retain(|v, _| useful.contains(v));
}

/// Allocates deterministic collision-free companion `hi_var` names for non-inline 64-bit
/// `NullNiche` slots (`lo_var` reuses `plan.names[v]`).
fn allocate_null_niche_i64_slots(
    plan: &Plan,
    pair_arrays: &PairArrayAnalysis,
    cands: &BTreeMap<ValueId, NullNicheI64Info>,
) -> (BTreeMap<ValueId, (String, String)>, Vec<String>) {
    let mut used_names: BTreeSet<String> = plan.globals.clone();
    for name in plan.names.values() {
        used_names.insert(name.clone());
        let (lo, hi) = pair_names(name);
        used_names.insert(lo);
        used_names.insert(hi);
        for suffix in ["$buf", "$off", "$len", "$tag"] {
            used_names.insert(format!("{name}{suffix}"));
        }
    }
    for name in plan.cell_names.values() {
        used_names.insert(name.clone());
    }
    for name in &plan.copy_temps {
        used_names.insert(name.clone());
        let (lo, hi) = pair_names(name);
        used_names.insert(lo);
        used_names.insert(hi);
    }
    if let Some(invoke) = &plan.invoke {
        for name in invoke.declared_locals() {
            used_names.insert(name.to_owned());
        }
    }
    for info in pair_arrays.arrays.values() {
        match &info.storage {
            PairArrayStorage::ScalarSlots { slots } => {
                for (lo, hi) in slots.values() {
                    used_names.insert(lo.clone());
                    used_names.insert(hi.clone());
                }
            }
            PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                used_names.insert(lo_arr.clone());
                used_names.insert(hi_arr.clone());
            }
            PairArrayStorage::InterleavedTypedArray { arr } => {
                used_names.insert(arr.clone());
            }
        }
    }

    let mut hi_by_primary: BTreeMap<String, String> = BTreeMap::new();
    let mut slots: BTreeMap<ValueId, (String, String)> = BTreeMap::new();
    let mut hi_decls: Vec<String> = Vec::new();
    for &v in cands.keys() {
        if plan.inline.contains(&v) {
            continue;
        }
        let Some(primary) = plan.names.get(&v) else {
            continue;
        };
        let hi_var = if let Some(existing) = hi_by_primary.get(primary) {
            existing.clone()
        } else {
            let mut cand = format!("{primary}$nh");
            let mut n = 1u32;
            while !used_names.insert(cand.clone()) {
                cand = format!("{primary}$nh{n}");
                n += 1;
            }
            hi_by_primary.insert(primary.clone(), cand.clone());
            hi_decls.push(cand.clone());
            cand
        };
        slots.insert(v, (primary.clone(), hi_var));
    }
    (slots, hi_decls)
}
