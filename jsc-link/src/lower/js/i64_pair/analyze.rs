//! Per-function SSA analyses for 64-bit scalar-pair lowering: BigInt-native passthrough
//! detection, same-block `Div` + `Rem` fusion, and top-level analysis orchestration.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jir_ssa::repr::{
    Carrier, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue};
use rcgjs_object::jir::types::{TypeKind, TypeTable};

use crate::lower::plan::Plan;

use super::super::rvalue::CarriedPair;
use super::super::value;
use super::arrays::{analyze_pair_arrays, PairArrayAnalysis, PairArrayRoot};
use super::null_niche::{compute_null_niche_i64, NullNicheI64Analysis};
use super::{i64_signedness, is_i64};

/// Metadata attached to the first op of a fused same-block `(Div, Rem)` pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) struct FusedDivRemFirst {
    pub partner: ValueId,
    pub first_is_rem: bool,
    pub assign_partner_eagerly: bool,
}

/// Participation role of a `BinaryOp::{Div, Rem}` result in same-block divrem fusion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum FusedDivRemRole {
    First(FusedDivRemFirst),
    Second { assigned_eagerly: bool },
}

/// Consolidated per-function `i64`/`u64` SSA analyses built once when constructing [`super::super::JsCx`].
#[derive(Clone, Debug, Default)]
pub(in super::super) struct I64FuncAnalysis {
    pub pair_arrays: PairArrayAnalysis,
    pub null_niche_i64: NullNicheI64Analysis,
    pub bigint_native: IndexVec<ValueId, bool>,
    pub fused_divrem: BTreeMap<ValueId, FusedDivRemRole>,
    pub setfield_bases: BTreeSet<ValueId>,
}

/// Precomputed per-function SSA use/def tables shared by the `i64_pair` analyses.
pub(super) struct FuncUseIndex {
    pub(super) val_uses: Vec<Vec<(RBlockId, usize)>>,
    pub(super) term_used: Vec<bool>,
    pub(super) cell_ops: Vec<Vec<(RBlockId, usize)>>,
    pub(super) setfield_bases: BTreeSet<ValueId>,
}

impl FuncUseIndex {
    fn build(func: &Func) -> Self {
        let mut val_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.values.len()];
        let mut term_used = vec![false; func.values.len()];
        let mut cell_ops: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.cells.len()];
        let mut setfield_bases = BTreeSet::new();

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
                match &op.kind {
                    OpKind::SetField { base, .. } => {
                        setfield_bases.insert(*base);
                    }
                    OpKind::CellAlloc(c)
                    | OpKind::CellLoad(c)
                    | OpKind::CellStore { cell: c, .. }
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        ..
                    } => {
                        if let Some(list) = cell_ops.get_mut(c.0 as usize) {
                            if list.last().copied() != Some((bi, oi)) {
                                list.push((bi, oi));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Self {
            val_uses,
            term_used,
            cell_ops,
            setfield_bases,
        }
    }
}

fn ty_needs_i64_analysis(table: &TypeTable, ty: rcgjs_object::jir::types::TypeId) -> bool {
    if is_i64(table, ty) || super::null_niche_i64_info(table, ty).is_some() {
        return true;
    }
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Array { element, .. }) if is_i64(table, *element)
    )
}

/// Runs the four typed `i64`/`u64` SSA analyses in dependency order:
/// 1. Non-escaping `[u64; N]` / `[i64; N]` array scalarization,
/// 2. 64-bit `NullNiche` enum `(lo, hi)` pair scalarization (`Option<NonZero<u64|i64>>`),
/// 3. BigInt-native passthrough `ValueId` detection (respecting scalarized arrays & niche pairs),
/// 4. Same-block `Div` + `Rem` fusion.
pub(in super::super) fn analyze_i64_function(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &BTreeMap<ValueId, CarriedPair>,
    abi: Option<&crate::plan::abi_flat::AbiPlan>,
    target_abi: Option<&crate::plan::abi_flat::FlatSig>,
) -> I64FuncAnalysis {
    if carried_pairs.is_empty()
        && !func
            .values
            .iter()
            .any(|v| ty_needs_i64_analysis(table, v.ty))
        && !func
            .cells
            .iter()
            .any(|c| ty_needs_i64_analysis(table, c.ty))
    {
        return I64FuncAnalysis::default();
    }
    let uses = FuncUseIndex::build(func);
    let pair_arrays = analyze_pair_arrays(func, plan, table, defs, &uses);
    let null_niche_i64 = compute_null_niche_i64(func, plan, table, defs, &uses, &pair_arrays);
    let bigint_native = compute_bigint_native(&BigIntNativeCx {
        func,
        table,
        defs,
        carried_pairs,
        abi,
        target_abi,
        uses: &uses,
        pair_arrays: &pair_arrays,
        null_niche_i64: &null_niche_i64,
    });
    let fused_divrem = compute_fused_divrem(func, plan, table, defs, carried_pairs, &uses);
    I64FuncAnalysis {
        pair_arrays,
        null_niche_i64,
        bigint_native,
        fused_divrem,
        setfield_bases: uses.setfield_bases,
    }
}

struct BigIntNativeCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &'a BTreeMap<ValueId, CarriedPair>,
    abi: Option<&'a crate::plan::abi_flat::AbiPlan>,
    target_abi: Option<&'a crate::plan::abi_flat::FlatSig>,
    uses: &'a FuncUseIndex,
    pair_arrays: &'a PairArrayAnalysis,
    null_niche_i64: &'a NullNicheI64Analysis,
}

fn is_carried_overflow_root(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &BTreeMap<ValueId, CarriedPair>,
    mut v: ValueId,
) -> bool {
    for _ in 0..8 {
        if carried_pairs.contains_key(&v) {
            return true;
        }
        let Some((bi, oi)) = defs.get(v).copied().flatten() else {
            return false;
        };
        let Some(op) = func
            .blocks
            .get(RBlockId(bi))
            .and_then(|b| b.op(oi as usize))
        else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return false,
        }
    }
    carried_pairs.contains_key(&v)
}

/// Identifies `i64`/`u64` SSA values that remain canonical JS `BigInt` end-to-end because both
/// their producer and every consumer are BigInt-native (avoiding redundant unpack -> repack pairs).
fn compute_bigint_native(cx: &BigIntNativeCx<'_>) -> IndexVec<ValueId, bool> {
    let BigIntNativeCx {
        func,
        table,
        defs,
        carried_pairs,
        abi,
        target_abi,
        uses,
        pair_arrays,
        ..
    } = *cx;
    let n = func.values.len();
    if n == 0 {
        return IndexVec::new();
    }
    let entry_i64_pair_params: BTreeSet<usize> = target_abi
        .map(|sig| sig.i64_pair_jir_positions().into_iter().collect())
        .unwrap_or_default();
    let target_returns_i64_pair = target_abi
        .and_then(|sig| sig.result.as_ref())
        .is_some_and(|r| r.is_i64_pair());

    let call_returns_i64_pair = |op: &Op| -> bool {
        let OpKind::Call {
            callee: RCallee::Direct { item, .. },
            semantic,
            ..
        } = &op.kind
        else {
            return false;
        };
        if semantic.is_host() {
            return false;
        }
        abi.and_then(|a| a.call_signature(*item))
            .and_then(|sig| sig.result.as_ref())
            .is_some_and(|r| r.is_i64_pair())
    };

    let mut set: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n);
    let mut has_any = false;

    // 1. Seed candidate BigInt-native producers (direct and propagated).
    for (pos, &param) in func.params().iter().enumerate() {
        if !entry_i64_pair_params.contains(&pos)
            && func.values[param].carrier == Carrier::Baseline
            && is_i64(table, func.values[param].ty)
            && !uses.setfield_bases.contains(&param)
        {
            set[param] = true;
            has_any = true;
        }
    }
    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_id.0 > 0 {
            for &param in &block.params {
                if func.values[param].carrier == Carrier::Baseline
                    && is_i64(table, func.values[param].ty)
                    && !uses.setfield_bases.contains(&param)
                {
                    set[param] = true;
                    has_any = true;
                }
            }
        }
        for op in block.all_ops() {
            let Some(res) = op.result else { continue };
            if func.values[res].carrier != Carrier::Baseline
                || !is_i64(table, func.values[res].ty)
                || uses.setfield_bases.contains(&res)
            {
                continue;
            }
            let eligible_def = match &op.kind {
                OpKind::Const(_)
                | OpKind::CellLoad(_)
                | OpKind::Host { .. }
                | OpKind::SpillRead(_) => true,
                OpKind::Deref(ptr) => !pair_arrays.elem_ptrs.contains_key(ptr),
                OpKind::Call { .. } => !call_returns_i64_pair(op),
                OpKind::Field { base, .. } => {
                    !is_carried_overflow_root(func, defs, carried_pairs, *base)
                        && !cx.null_niche_i64.values.contains_key(base)
                }
                OpKind::Copy(_) | OpKind::Move(_) => true,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    from,
                    to,
                    ..
                } => {
                    matches!(table.int_info(*from), Some((_, 128)))
                        && matches!(table.int_info(*to), Some((_, 64)))
                }
                OpKind::Aggregate { ty, .. } => {
                    table.get(*ty).and_then(|d| d.js.transparent).is_some()
                }
                _ => false,
            };
            if eligible_def {
                set[res] = true;
                has_any = true;
            }
        }
    }
    if !has_any {
        return IndexVec::new();
    }

    // Precompute incoming edge arguments per block for BlockParam producer checking.
    let mut incoming: Vec<Vec<&[ValueId]>> = vec![Vec::new(); func.blocks.len()];
    for block in &func.blocks {
        for (target, args) in block.term.edges() {
            if let Some(slot) = incoming.get_mut(target.0 as usize) {
                slot.push(args);
            }
        }
    }

    // Terminator non-edge uses: Switch scrutinees always use pair lowering; Return requires
    // canonical BigInt return ABI.
    for block in &func.blocks {
        match &block.term {
            RTerm::Switch { scrut, .. } => {
                if let Some(slot) = set.get_mut(*scrut) {
                    *slot = false;
                }
            }
            RTerm::Return(Some(v)) if target_returns_i64_pair => {
                if let Some(slot) = set.get_mut(*v) {
                    *slot = false;
                }
            }
            _ => {}
        }
    }

    // 2. Greatest fixpoint: prune any value with a non-BigInt-native producer or consumer.
    loop {
        let mut removed = false;

        // 2a. Prune propagated producers whose inputs dropped out of `set`.
        for (block_id, block) in func.blocks.iter_enumerated() {
            if block_id.0 > 0 {
                let preds = &incoming[block_id.0 as usize];
                for (pos, &param) in block.params.iter().enumerate() {
                    if !set.get(param).copied().unwrap_or(false) {
                        continue;
                    }
                    let all_ok = !preds.is_empty()
                        && preds.iter().all(|args| {
                            args.get(pos)
                                .is_some_and(|&arg| set.get(arg).copied().unwrap_or(false))
                        });
                    if !all_ok {
                        set[param] = false;
                        removed = true;
                    }
                }
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if !set.get(res).copied().unwrap_or(false) {
                    continue;
                }
                let def_ok = match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        set.get(*src).copied().unwrap_or(false)
                    }
                    OpKind::Field { base, .. } if is_i64(table, func.values[*base].ty) => {
                        set.get(*base).copied().unwrap_or(false)
                    }
                    OpKind::Aggregate {
                        ty,
                        active_field,
                        fields,
                        ..
                    } => {
                        if let Some(desc) = table.get(*ty) {
                            if let Some(inner) = desc.js.transparent {
                                let is_union = matches!(
                                    desc.kind,
                                    TypeKind::Adt {
                                        kind: rcgjs_object::jir::types::AdtKind::Union { .. },
                                        ..
                                    }
                                );
                                if is_union && active_field.is_some_and(|a| a != inner.field) {
                                    true
                                } else {
                                    let idx = if is_union { 0 } else { inner.field as usize };
                                    fields
                                        .get(idx)
                                        .is_none_or(|&src| set.get(src).copied().unwrap_or(false))
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                    _ => true,
                };
                if !def_ok {
                    set[res] = false;
                    removed = true;
                }
            }
        }

        // 2b. Prune any candidate that has a non-BigInt-native consumer.
        for block in &func.blocks {
            for (target, args) in block.term.edges() {
                let target_params = &func.blocks[target].params;
                for (pos, &arg) in args.iter().enumerate() {
                    if !set.get(arg).copied().unwrap_or(false) {
                        continue;
                    }
                    if target == RBlockId(0)
                        || !target_params
                            .get(pos)
                            .is_some_and(|&p| set.get(p).copied().unwrap_or(false))
                    {
                        set[arg] = false;
                        removed = true;
                    }
                }
            }
            for op in block.all_ops() {
                op.kind.for_each_use(|u| {
                    if !set.get(u).copied().unwrap_or(false) {
                        return;
                    }
                    if !bigint_native_op_consumer_ok(cx, op, u, &set) {
                        set[u] = false;
                        removed = true;
                    }
                });
            }
        }

        if !removed {
            break;
        }
    }

    set
}

fn bigint_native_op_consumer_ok(
    cx: &BigIntNativeCx<'_>,
    op: &Op,
    u: ValueId,
    set: &IndexVec<ValueId, bool>,
) -> bool {
    let BigIntNativeCx {
        func,
        table,
        abi,
        pair_arrays,
        null_niche_i64,
        ..
    } = *cx;
    let in_set = |v: ValueId| set.get(v).copied().unwrap_or(false);
    match &op.kind {
        OpKind::Copy(_) | OpKind::Move(_) => op.result.is_some_and(in_set),
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v,
            from,
            to,
        } if *v == u
            && matches!(table.int_info(*from), Some((_, 64)))
            && matches!(table.int_info(*to), Some((_, 128))) =>
        {
            true
        }
        OpKind::Field { base, .. } if *base == u => op.result.is_some_and(in_set),
        OpKind::Aggregate { ty, .. } => {
            if let Some(res) = op.result {
                if pair_arrays.arrays.contains_key(&PairArrayRoot::Value(res))
                    || pair_arrays.virtual_inits.contains(&res)
                    || null_niche_i64.values.contains_key(&res)
                {
                    return false;
                }
                if is_i64(table, *ty) {
                    return in_set(res);
                }
            }
            true
        }
        OpKind::Repeat { .. } => !op.result.is_some_and(|res| {
            pair_arrays.arrays.contains_key(&PairArrayRoot::Value(res))
                || pair_arrays.virtual_inits.contains(&res)
        }),
        OpKind::SetField { base, v, .. } => {
            *v == u && *base != u && !is_i64(table, func.values[*base].ty)
        }
        OpKind::CellStore { v, .. } => *v == u,
        OpKind::StoreThrough { ptr, v } => {
            *v == u && *ptr != u && !pair_arrays.elem_ptrs.contains_key(ptr)
        }
        OpKind::SpillWrite { v, .. } => *v == u,
        OpKind::BorrowView {
            root: Root::Value(r),
            path,
            mutable: false,
        } if *r == u
            && !path
                .iter()
                .any(|p| matches!(p, Proj::Index(iv) if *iv == u)) =>
        {
            true
        }
        OpKind::Host { .. } | OpKind::Assert { .. } => true,
        OpKind::Drop {
            root: Root::Value(r),
            path,
            glue: DropGlue::None,
        } if *r == u && path.is_empty() => true,
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if callee.indirect_function() == Some(u) {
                return false;
            }
            if !semantic.is_host() {
                if let RCallee::Direct { item, .. } = callee {
                    if let Some(sig) = abi.and_then(|a| a.call_signature(*item)) {
                        let i64_pos = sig.i64_pair_jir_positions();
                        for (pos, arg) in args.iter().enumerate() {
                            if *arg == u && i64_pos.contains(&pos) {
                                return false;
                            }
                        }
                    }
                }
            }
            true
        }
        _ => false,
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum DivRemOperandKey {
    Const(u64),
    Value(ValueId),
}

fn canonical_divrem_operand(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    setfield_bases: &BTreeSet<ValueId>,
    mut v: ValueId,
) -> Option<DivRemOperandKey> {
    for _ in 0..8 {
        if setfield_bases.contains(&v) {
            return None;
        }
        let Some((bi, oi)) = defs.get(v).copied().flatten() else {
            return Some(DivRemOperandKey::Value(v));
        };
        let Some(op) = func.blocks.get(RBlockId(bi))?.op(oi as usize) else {
            return Some(DivRemOperandKey::Value(v));
        };
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                return Some(DivRemOperandKey::Const(*bits as u64));
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return Some(DivRemOperandKey::Value(v)),
        }
    }
    (!setfield_bases.contains(&v)).then_some(DivRemOperandKey::Value(v))
}

fn op_clobbers_divrem_fusion(op: &Op, table: &TypeTable) -> bool {
    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Unary { .. }
        | OpKind::Deref(_)
        | OpKind::CellLoad(_)
        | OpKind::Assert { .. }
        | OpKind::StoreThrough { .. }
        | OpKind::CellStore { .. }
        | OpKind::SetField { .. }
        | OpKind::SetDiscriminant { .. }
        | OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => false,
        OpKind::Binary { op: bin, ty, .. } => {
            if is_i64(table, *ty) {
                matches!(
                    bin,
                    BinaryOp::Mul
                        | BinaryOp::MulUnchecked
                        | BinaryOp::MulWithOverflow
                        | BinaryOp::Div
                        | BinaryOp::Rem
                )
            } else {
                matches!(bin, BinaryOp::Div | BinaryOp::Rem)
            }
        }
        OpKind::Cast { kind, from, to, .. } => match kind {
            CastKind::FloatToInt => is_i64(table, *to),
            CastKind::Transmute => {
                is_i64(table, *to) && value::float_bits(table, *from) == Some(64)
            }
            _ => false,
        },
        _ => true,
    }
}

/// Detects same-block `(Div, Rem)` / `(Rem, Div)` pairs on identical `i64`/`u64` SSA operands
/// separated only by non-trapping, non-scratch-clobbering ops.
fn compute_fused_divrem(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &BTreeMap<ValueId, CarriedPair>,
    uses: &FuncUseIndex,
) -> BTreeMap<ValueId, FusedDivRemRole> {
    let has_i64_divrem = func.blocks.iter().any(|block| {
        block.plain_ops.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Binary {
                    op: BinaryOp::Div | BinaryOp::Rem,
                    ty,
                    ..
                } if is_i64(table, *ty)
            )
        })
    });
    if !has_i64_divrem {
        return BTreeMap::new();
    }
    let mut name_counts: HashMap<&str, usize> = HashMap::new();
    for name in plan.names.values() {
        *name_counts.entry(name.as_str()).or_insert(0) += 1;
    }
    let param_names: HashSet<&str> = func
        .params()
        .iter()
        .filter_map(|p| plan.names.get(p).map(String::as_str))
        .collect();
    let cell_names: HashSet<&str> = plan.cell_names.values().map(String::as_str).collect();

    struct PendingDivRem {
        result: ValueId,
        is_rem: bool,
        signed: bool,
        lhs: DivRemOperandKey,
        rhs: DivRemOperandKey,
    }

    let mut out: BTreeMap<ValueId, FusedDivRemRole> = BTreeMap::new();
    for block in &func.blocks {
        let mut active: Vec<PendingDivRem> = Vec::new();
        for op in &block.plain_ops {
            if let (
                Some(res),
                OpKind::Binary {
                    op: bin @ (BinaryOp::Div | BinaryOp::Rem),
                    l,
                    r,
                    ty,
                },
            ) = (op.result, &op.kind)
            {
                if let Some(signed) = i64_signedness(table, *ty) {
                    if is_i64(table, func.values[res].ty) && !carried_pairs.contains_key(&res) {
                        let is_rem = *bin == BinaryOp::Rem;
                        if let (Some(lhs), Some(rhs)) = (
                            canonical_divrem_operand(func, defs, &uses.setfield_bases, *l),
                            canonical_divrem_operand(func, defs, &uses.setfield_bases, *r),
                        ) {
                            if let Some(pos) = active.iter().position(|c| {
                                c.signed == signed
                                    && c.is_rem != is_rem
                                    && c.lhs == lhs
                                    && c.rhs == rhs
                            }) {
                                let first = active.remove(pos);
                                let assign_partner_eagerly = !plan.inline.contains(&res)
                                    && plan.names.get(&res).is_some_and(|n| {
                                        name_counts.get(n.as_str()) == Some(&1)
                                            && !param_names.contains(n.as_str())
                                            && !cell_names.contains(n.as_str())
                                    });
                                out.insert(
                                    first.result,
                                    FusedDivRemRole::First(FusedDivRemFirst {
                                        partner: res,
                                        first_is_rem: first.is_rem,
                                        assign_partner_eagerly,
                                    }),
                                );
                                out.insert(
                                    res,
                                    FusedDivRemRole::Second {
                                        assigned_eagerly: assign_partner_eagerly,
                                    },
                                );
                                active.clear();
                                continue;
                            }
                            active.clear();
                            active.push(PendingDivRem {
                                result: res,
                                is_rem,
                                signed,
                                lhs,
                                rhs,
                            });
                            continue;
                        }
                    }
                }
            }
            if op_clobbers_divrem_fusion(op, table) {
                active.clear();
            }
        }
    }
    out
}
