//! Per-function SSA analyses for 64-bit scalar-pair lowering: BigInt-native passthrough
//! detection, same-block `Div` + `Rem` fusion, and top-level analysis orchestration.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use mires_jir_ssa::repr::{
    Carrier, CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue};
use mires_object::jir::types::{TypeId, TypeKind, TypeTable};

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

/// Same-block `bswap`/`transmute` byte-array fusion role for 64-bit and 32-bit BE conversions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in super::super) enum FusedBeBytesRole {
    Skip,
    FromBe64 {
        src_bytes: ValueId,
        from_ty: TypeId,
    },
    ToBe64 {
        src_val: ValueId,
        from_ty: TypeId,
        to_ty: TypeId,
    },
    FromBe32 {
        src_bytes: ValueId,
        from_ty: TypeId,
        signed: bool,
    },
    ToBe32 {
        src_val: ValueId,
        to_ty: TypeId,
    },
}

/// Proven inclusive two's-complement value interval `[min, max]` for a 64-bit SSA value,
/// represented in `i128` so both full `i64` and full `u64` ranges fit without overflow.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct I64Range {
    pub(super) min: i128,
    pub(super) max: i128,
}

/// Maximum exact consecutive IEEE-754 `f64` integer (`2^53 - 1`).
pub(super) const MAX_SAFE_INT53: i128 = 9_007_199_254_740_991;

impl I64Range {
    #[inline]
    pub(super) const fn exact(v: i128) -> Self {
        Self { min: v, max: v }
    }

    #[inline]
    pub(super) fn join(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// True iff every value in `[min, max]` fits in `0..=u32::MAX` (so `hi === 0`).
    #[inline]
    pub(super) const fn is_u32(self) -> bool {
        self.min >= 0 && self.max <= u32::MAX as i128
    }

    /// True iff every value in `[min, max]` fits in `i32::MIN..=i32::MAX` (`hi === lo >> 31`).
    #[inline]
    pub(super) const fn is_i32(self) -> bool {
        self.min >= i32::MIN as i128 && self.max <= i32::MAX as i128
    }
}

/// Per-SSA-value cross-signedness 64-bit cast/transmute taint.
///
/// Tracks which specific 64-bit SSA values may hold a `BigInt` whose runtime sign differs from
/// its Rust type's signedness (e.g. `(-1i64) as u64` producing `-1n` instead of `u64::MAX`), so
/// unrelated `BigIntNative` comparisons in the same function keep direct `BigInt` comparisons.
#[derive(Clone, Debug, Default)]
pub(in super::super) struct CrossSignI64Taint {
    pub values: IndexVec<ValueId, bool>,
    pub any_tainted: bool,
    /// When `any_tainted` is true, JS local/parameter names whose bound SSA values are ALL
    /// untainted `BigIntNative` values and therefore safe for direct `BigInt` comparisons.
    pub safe_bigint_names: BTreeSet<String>,
}

impl CrossSignI64Taint {
    #[inline]
    pub(super) fn is_tainted(&self, v: ValueId) -> bool {
        self.any_tainted && self.values.get(v).copied().unwrap_or(false)
    }

    #[inline]
    pub(super) fn is_safe_bigint_expr(&self, expr: &mires_jsast::jsast::Expr) -> bool {
        if !self.any_tainted {
            return true;
        }
        matches!(expr, mires_jsast::jsast::Expr::Ident(name) if self.safe_bigint_names.contains(name))
    }
}

/// Consolidated per-function `i64`/`u64` SSA analyses built once when constructing [`super::super::JsCx`].
#[derive(Clone, Debug, Default)]
pub(in super::super) struct I64FuncAnalysis {
    pub pair_arrays: PairArrayAnalysis,
    pub null_niche_i64: NullNicheI64Analysis,
    pub bigint_native: IndexVec<ValueId, bool>,
    pub fused_divrem: BTreeMap<ValueId, FusedDivRemRole>,
    pub fused_be_bytes: BTreeMap<ValueId, FusedBeBytesRole>,
    pub setfield_bases: BTreeSet<ValueId>,
    /// Per-SSA-value cross-signedness 64-bit cast/transmute taint replacing the former
    /// function-wide boolean gate on direct `BigInt` comparisons.
    pub cross_sign_i64: CrossSignI64Taint,
    /// Proven inclusive value ranges for 64-bit SSA values (used for 31-bit Smi and 53-bit
    /// safe-int `f64` fast paths).
    pub(super) value_ranges: IndexVec<ValueId, Option<I64Range>>,
}

impl I64FuncAnalysis {
    #[inline]
    pub(super) fn value_range(&self, v: ValueId) -> Option<I64Range> {
        self.value_ranges.get(v).copied().flatten()
    }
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

fn ty_needs_i64_analysis(table: &TypeTable, ty: mires_object::jir::types::TypeId) -> bool {
    if is_i64(table, ty) || super::null_niche_i64_info(table, ty).is_some() {
        return true;
    }
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Array { element, .. }) if is_i64(table, *element)
    )
}

/// Shared per-function inputs for [`analyze_i64_function`] and [`super::analyze_i64_function_with_flat`].
pub(in super::super) struct I64AnalysisInputs<'a> {
    pub(in super::super) func: &'a Func,
    pub(in super::super) plan: &'a Plan,
    pub(in super::super) table: &'a TypeTable,
    pub(in super::super) interns: &'a Interns,
    pub(in super::super) defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    pub(in super::super) carried_pairs: &'a BTreeMap<ValueId, CarriedPair>,
    pub(in super::super) abi: Option<&'a crate::plan::abi_flat::AbiPlan>,
    pub(in super::super) target_abi: Option<&'a crate::plan::abi_flat::FlatSig>,
    pub(in super::super) i128_limb_values: Option<&'a IndexVec<ValueId, bool>>,
    pub(in super::super) split_i64_fields: &'a BTreeSet<(TypeId, u32)>,
}

/// Runs the typed `i64`/`u64` SSA analyses (and same-block BE byte-swap fusion) in dependency order.
pub(in super::super) fn analyze_i64_function(inputs: &I64AnalysisInputs<'_>) -> I64FuncAnalysis {
    let I64AnalysisInputs {
        func,
        plan,
        table,
        interns,
        defs,
        carried_pairs,
        abi,
        target_abi,
        i128_limb_values,
        split_i64_fields,
    } = *inputs;
    let has_i64 = !carried_pairs.is_empty()
        || func
            .values
            .iter()
            .any(|v| ty_needs_i64_analysis(table, v.ty))
        || func
            .cells
            .iter()
            .any(|c| ty_needs_i64_analysis(table, c.ty));
    let has_bswap = func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                &op.kind,
                OpKind::Intrinsic { name, .. } if interns.str(*name) == Some("bswap")
            )
        })
    });
    if !has_i64 && !has_bswap {
        return I64FuncAnalysis::default();
    }
    let uses = FuncUseIndex::build(func);
    let mut cross_sign_i64 = if has_i64 {
        compute_cross_sign_i64_taint(func, table, interns)
    } else {
        CrossSignI64Taint::default()
    };
    let (pair_arrays, null_niche_i64, bigint_native, fused_divrem, value_ranges) = if has_i64 {
        let pair_arrays = analyze_pair_arrays(func, plan, table, interns, defs, &uses);
        let null_niche_i64 = compute_null_niche_i64(func, plan, table, defs, &uses, &pair_arrays);
        let bigint_native = compute_bigint_native(&BigIntNativeCx {
            func,
            plan,
            table,
            defs,
            carried_pairs,
            abi,
            target_abi,
            uses: &uses,
            pair_arrays: &pair_arrays,
            null_niche_i64: &null_niche_i64,
            i128_limb_values,
            split_i64_fields,
            cross_sign_i64: &cross_sign_i64,
        });
        if cross_sign_i64.any_tainted {
            populate_safe_bigint_names(plan, &bigint_native, &mut cross_sign_i64);
        }
        let fused_divrem = compute_fused_divrem(func, plan, table, defs, carried_pairs, &uses);
        let value_ranges = compute_i64_value_ranges(func, table);
        (
            pair_arrays,
            null_niche_i64,
            bigint_native,
            fused_divrem,
            value_ranges,
        )
    } else {
        (
            PairArrayAnalysis::default(),
            NullNicheI64Analysis::default(),
            IndexVec::new(),
            BTreeMap::new(),
            IndexVec::new(),
        )
    };
    let fused_be_bytes = if has_bswap {
        compute_fused_be_bytes(func, table, interns, defs, &uses, &bigint_native)
    } else {
        BTreeMap::new()
    };
    I64FuncAnalysis {
        pair_arrays,
        null_niche_i64,
        bigint_native,
        fused_divrem,
        fused_be_bytes,
        setfield_bases: uses.setfield_bases,
        cross_sign_i64,
        value_ranges,
    }
}

fn populate_safe_bigint_names(
    plan: &Plan,
    bigint_native: &IndexVec<ValueId, bool>,
    taint: &mut CrossSignI64Taint,
) {
    let mut poisoned_names: BTreeSet<&str> = BTreeSet::new();
    let mut candidate_names: BTreeSet<&str> = BTreeSet::new();
    for (&v, name) in &plan.names {
        if taint.values.get(v).copied().unwrap_or(false)
            || !bigint_native.get(v).copied().unwrap_or(false)
        {
            poisoned_names.insert(name.as_str());
        } else {
            candidate_names.insert(name.as_str());
        }
    }
    for name in candidate_names {
        if !poisoned_names.contains(name) {
            taint.safe_bigint_names.insert(name.to_owned());
        }
    }
}

struct CrossSignTaintSeeds {
    values: IndexVec<ValueId, bool>,
    cells: IndexVec<CellId, bool>,
    cell_addr_taken: IndexVec<CellId, bool>,
    any_tainted: bool,
    heap_tainted: bool,
}

fn seed_cross_sign_i64_taint(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> CrossSignTaintSeeds {
    let mut values: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
    let mut cells: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());
    let mut cell_addr_taken: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());
    let mut any_tainted = false;
    let mut heap_tainted = false;

    for (vid, v) in func.values.iter_enumerated() {
        if is_i64(table, v.ty) && table.crosses_transparent_union(v.ty) {
            values[vid] = true;
            any_tainted = true;
            heap_tainted = true;
        }
    }
    for (cid, c) in func.cells.iter_enumerated() {
        if is_i64(table, c.ty) && table.crosses_transparent_union(c.ty) {
            cells[cid] = true;
            any_tainted = true;
            heap_tainted = true;
        }
    }

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } => {
                    cell_addr_taken[*c] = true;
                }
                OpKind::Cast { kind, from, to, .. } => match kind {
                    CastKind::IntToInt | CastKind::Transmute => {
                        if is_i64(table, *to)
                            && i64_signedness(table, *from) != i64_signedness(table, *to)
                        {
                            if let Some(res) = op.result {
                                values[res] = true;
                            }
                            any_tainted = true;
                        }
                        if let Some(to_pt) = value::pointee_of(table, *to) {
                            if is_i64(table, to_pt)
                                && value::pointee_of(table, *from)
                                    .and_then(|p| i64_signedness(table, p))
                                    != i64_signedness(table, to_pt)
                            {
                                if let Some(res) = op.result {
                                    values[res] = true;
                                }
                                any_tainted = true;
                                heap_tainted = true;
                            }
                        }
                    }
                    CastKind::PtrToPtr => {
                        if let Some(to_pt) = value::pointee_of(table, *to) {
                            if is_i64(table, to_pt)
                                && value::pointee_of(table, *from)
                                    .and_then(|p| i64_signedness(table, p))
                                    != i64_signedness(table, to_pt)
                            {
                                if let Some(res) = op.result {
                                    values[res] = true;
                                }
                                any_tainted = true;
                                heap_tainted = true;
                            }
                        }
                    }
                    _ => {}
                },
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 1
                        && matches!(
                            interns.str(*name),
                            Some("transmute" | "transmute_unchecked")
                        ) =>
                {
                    if let Some(res) = op.result {
                        let from = func.values[args[0]].ty;
                        let to = func.values[res].ty;
                        if is_i64(table, to)
                            && i64_signedness(table, from) != i64_signedness(table, to)
                        {
                            values[res] = true;
                            any_tainted = true;
                        }
                        if let Some(to_pt) = value::pointee_of(table, to) {
                            if is_i64(table, to_pt)
                                && value::pointee_of(table, from)
                                    .and_then(|p| i64_signedness(table, p))
                                    != i64_signedness(table, to_pt)
                            {
                                values[res] = true;
                                any_tainted = true;
                                heap_tainted = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    CrossSignTaintSeeds {
        values,
        cells,
        cell_addr_taken,
        any_tainted,
        heap_tainted,
    }
}

/// Computes per-SSA-value cross-signedness 64-bit taint across casts, transmutes, pointer casts,
/// transparent unions, cells, heap writes, and CFG block parameters.
fn compute_cross_sign_i64_taint(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
) -> CrossSignI64Taint {
    if func.values.is_empty() {
        return CrossSignI64Taint::default();
    }

    let CrossSignTaintSeeds {
        mut values,
        mut cells,
        cell_addr_taken,
        any_tainted,
        mut heap_tainted,
    } = seed_cross_sign_i64_taint(func, table, interns);

    if !any_tainted {
        return CrossSignI64Taint::default();
    }

    // Propagate taint forward across SSA def-use, cells, heap writes, and CFG block params.
    loop {
        let mut changed = false;
        if heap_tainted {
            for cid in func.cells.indices() {
                if cell_addr_taken[cid] && !cells[cid] {
                    cells[cid] = true;
                    changed = true;
                }
            }
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    }
                    | OpKind::Field { base: src, .. }
                    | OpKind::BorrowView {
                        root: Root::Value(src),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(src),
                        ..
                    } => {
                        if values[*src] {
                            if let Some(res) = op.result {
                                if !values[res] {
                                    values[res] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        if fields.iter().any(|&f| values[f]) {
                            if let Some(res) = op.result {
                                if !values[res] {
                                    values[res] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    OpKind::Repeat { v, .. } => {
                        if values[*v] {
                            if let Some(res) = op.result {
                                if !values[res] {
                                    values[res] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    OpKind::CellStore { cell, v } => {
                        if values[*v] && !cells[*cell] {
                            cells[*cell] = true;
                            changed = true;
                        }
                    }
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => {
                        if cells[*c] {
                            if let Some(res) = op.result {
                                if !values[res] {
                                    values[res] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    OpKind::StoreThrough { v, .. } | OpKind::SetField { v, .. } => {
                        if values[*v] && !heap_tainted {
                            heap_tainted = true;
                            changed = true;
                        }
                    }
                    OpKind::Deref(ptr) => {
                        if let Some(res) = op.result {
                            if (values[*ptr]
                                || (heap_tainted && is_i64(table, func.values[res].ty)))
                                && !values[res]
                            {
                                values[res] = true;
                                changed = true;
                            }
                        }
                    }
                    OpKind::Call { .. }
                    | OpKind::Host { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                        if heap_tainted =>
                    {
                        if let Some(res) = op.result {
                            if is_i64(table, func.values[res].ty) && !values[res] {
                                values[res] = true;
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
            for (target, args) in block.term.edges() {
                let target_params = &func.blocks[target].params;
                for (pos, &arg) in args.iter().enumerate() {
                    if values[arg] {
                        if let Some(&param) = target_params.get(pos) {
                            if !values[param] {
                                values[param] = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    CrossSignI64Taint {
        values,
        any_tainted,
        safe_bigint_names: BTreeSet::new(),
    }
}

/// Computes sound inclusive value intervals `[min, max]` for 64-bit SSA values from constants,
/// widening integer casts (`u8/u16/u32/i8/i16/i32/bool -> i64/u64`), non-negative bitmasks,
/// constant right shifts, unsigned remainders, and non-overflowing arithmetic.
///
/// Fails closed (`None`) on unknown inputs, loop-carried backedges, or potential 64-bit wraparound.
fn compute_i64_value_ranges(func: &Func, table: &TypeTable) -> IndexVec<ValueId, Option<I64Range>> {
    let n = func.values.len();
    if n == 0 {
        return IndexVec::new();
    }
    let mut ranges: IndexVec<ValueId, Option<I64Range>> = IndexVec::from_elem(None, n);
    let mut incoming: Vec<Vec<&[ValueId]>> = vec![Vec::new(); func.blocks.len()];
    for block in &func.blocks {
        for (target, args) in block.term.edges() {
            if let Some(slot) = incoming.get_mut(target.0 as usize) {
                slot.push(args);
            }
        }
    }

    let type_bounds = |signed: bool| -> (i128, i128) {
        if signed {
            (i128::from(i64::MIN), i128::from(i64::MAX))
        } else {
            (0, i128::from(u64::MAX))
        }
    };

    // Single forward pass over blocks (plus one follow-up pass for non-loop merge joins in
    // non-topological block order). Because `ranges` only fills `None -> Some` when ALL
    // predecessors of a `BlockParam` already have `Some`, loop-carried phis with an unknown
    // backedge remain `None` (strictly sound without optimistic narrowing).
    for _pass in 0..2 {
        let mut changed = false;
        for (bi, block) in func.blocks.iter_enumerated() {
            if bi.0 > 0 {
                let preds = &incoming[bi.0 as usize];
                if !preds.is_empty() {
                    for (pos, &param) in block.params.iter().enumerate() {
                        if ranges[param].is_some() || !is_i64(table, func.values[param].ty) {
                            continue;
                        }
                        let mut joined: Option<I64Range> = None;
                        let mut all_known = true;
                        for args in preds {
                            let Some(r) = args.get(pos).and_then(|&a| ranges[a]) else {
                                all_known = false;
                                break;
                            };
                            joined = Some(match joined {
                                Some(cur) => cur.join(r),
                                None => r,
                            });
                        }
                        if all_known {
                            if let Some(r) = joined {
                                ranges[param] = Some(r);
                                changed = true;
                            }
                        }
                    }
                }
            }
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                if ranges[res].is_some() {
                    continue;
                }
                let res_ty = func.values[res].ty;
                let Some(res_signed) = i64_signedness(table, res_ty) else {
                    continue;
                };
                let (ty_min, ty_max) = type_bounds(res_signed);
                let computed = match &op.kind {
                    OpKind::Const(ConstTree::Scalar {
                        bits,
                        width: mires_object::jir::types::IntWidth::W64,
                    }) => {
                        let v = if res_signed {
                            i128::from(*bits as i64)
                        } else {
                            i128::from(*bits as u64)
                        };
                        Some(I64Range::exact(v))
                    }
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if i64_signedness(table, func.values[*src].ty) == Some(res_signed) => {
                        ranges[*src]
                    }
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        from,
                        ..
                    } => {
                        let from_peeled = table.peeled(*from);
                        if matches!(
                            table.get(from_peeled).map(|d| &d.kind),
                            Some(TypeKind::Bool)
                        ) {
                            Some(I64Range { min: 0, max: 1 })
                        } else if let Some((from_signed, from_bits)) = table.int_info(*from) {
                            if from_bits <= 32 {
                                if !from_signed {
                                    Some(I64Range {
                                        min: 0,
                                        max: (1i128 << from_bits) - 1,
                                    })
                                } else if res_signed {
                                    let half = 1i128 << (from_bits - 1);
                                    Some(I64Range {
                                        min: -half,
                                        max: half - 1,
                                    })
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    OpKind::Binary {
                        op: bin, l, r, ty, ..
                    } if i64_signedness(table, *ty) == Some(res_signed) => {
                        let lr = ranges[*l];
                        let rr = ranges[*r];
                        match bin {
                            BinaryOp::BitAnd => {
                                let nonneg_max = |opt: Option<I64Range>| {
                                    opt.filter(|x| x.min >= 0).map(|x| x.max)
                                };
                                match (nonneg_max(lr), nonneg_max(rr)) {
                                    (Some(a), Some(b)) => Some(I64Range {
                                        min: 0,
                                        max: a.min(b),
                                    }),
                                    (Some(m), None) | (None, Some(m)) => {
                                        Some(I64Range { min: 0, max: m })
                                    }
                                    (None, None) => None,
                                }
                            }
                            BinaryOp::Shr if !res_signed => {
                                if let Some(rr_exact) =
                                    rr.filter(|x| x.min == x.max && (0..64).contains(&x.min))
                                {
                                    let sh = rr_exact.min as u32;
                                    let hi = lr
                                        .filter(|x| x.min >= 0)
                                        .map_or(u64::MAX as i128, |x| x.max)
                                        >> sh;
                                    let lo = lr.filter(|x| x.min >= 0).map_or(0, |x| x.min >> sh);
                                    Some(I64Range { min: lo, max: hi })
                                } else {
                                    None
                                }
                            }
                            BinaryOp::Rem if !res_signed => rr
                                .filter(|x| x.min == x.max && x.min >= 1)
                                .map(|c| I64Range {
                                    min: 0,
                                    max: c.max - 1,
                                }),
                            BinaryOp::Div if !res_signed => {
                                rr.filter(|x| x.min == x.max && x.min >= 1).map(|c| {
                                    let l_min = lr.map_or(0, |x| x.min.max(0));
                                    let l_max = lr.map_or(u64::MAX as i128, |x| x.max);
                                    I64Range {
                                        min: l_min / c.max,
                                        max: l_max / c.max,
                                    }
                                })
                            }
                            BinaryOp::Add => lr.zip(rr).and_then(|(a, b)| {
                                let lo = a.min.checked_add(b.min)?;
                                let hi = a.max.checked_add(b.max)?;
                                (lo >= ty_min && hi <= ty_max)
                                    .then_some(I64Range { min: lo, max: hi })
                            }),
                            BinaryOp::Sub => lr.zip(rr).and_then(|(a, b)| {
                                let lo = a.min.checked_sub(b.max)?;
                                let hi = a.max.checked_sub(b.min)?;
                                (lo >= ty_min && hi <= ty_max)
                                    .then_some(I64Range { min: lo, max: hi })
                            }),
                            BinaryOp::Mul => lr.zip(rr).and_then(|(a, b)| {
                                let c0 = a.min.checked_mul(b.min)?;
                                let c1 = a.min.checked_mul(b.max)?;
                                let c2 = a.max.checked_mul(b.min)?;
                                let c3 = a.max.checked_mul(b.max)?;
                                let lo = c0.min(c1).min(c2).min(c3);
                                let hi = c0.max(c1).max(c2).max(c3);
                                (lo >= ty_min && hi <= ty_max)
                                    .then_some(I64Range { min: lo, max: hi })
                            }),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(r) = computed {
                    ranges[res] = Some(r);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    ranges
}

fn is_scalar_i64_const(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    mut v: ValueId,
) -> bool {
    for _ in 0..8 {
        if !is_i64(table, func.values[v].ty) {
            return false;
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
            OpKind::Const(ConstTree::Scalar {
                width: mires_object::jir::types::IntWidth::W64,
                ..
            }) => return true,
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            _ => return false,
        }
    }
    false
}

struct BigIntNativeCx<'a> {
    func: &'a Func,
    plan: &'a Plan,
    table: &'a TypeTable,
    defs: &'a IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &'a BTreeMap<ValueId, CarriedPair>,
    abi: Option<&'a crate::plan::abi_flat::AbiPlan>,
    target_abi: Option<&'a crate::plan::abi_flat::FlatSig>,
    uses: &'a FuncUseIndex,
    pair_arrays: &'a PairArrayAnalysis,
    null_niche_i64: &'a NullNicheI64Analysis,
    i128_limb_values: Option<&'a IndexVec<ValueId, bool>>,
    split_i64_fields: &'a BTreeSet<(TypeId, u32)>,
    cross_sign_i64: &'a CrossSignI64Taint,
}

fn is_split_i64_view_ptr(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    split_i64_fields: &BTreeSet<(TypeId, u32)>,
    ptr: ValueId,
) -> bool {
    if split_i64_fields.is_empty() {
        return false;
    }
    let Some((bi, oi)) = defs.get(ptr).copied().flatten() else {
        return false;
    };
    let Some(op) = func
        .blocks
        .get(RBlockId(bi))
        .and_then(|b| b.op(oi as usize))
    else {
        return false;
    };
    let (OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. }) = &op.kind
    else {
        return false;
    };
    crate::analysis::heap::view_final_struct_field(func, table, root, path)
        .is_some_and(|pair| split_i64_fields.contains(&pair))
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
#[expect(
    clippy::too_many_lines,
    reason = "single-pass BigInt-native producer/consumer fixpoint over SSA ops and terminators"
)]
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
                | OpKind::SpillRead(_)
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_) => true,
                OpKind::Deref(ptr) => {
                    !pair_arrays.elem_ptrs.contains_key(ptr)
                        && !is_split_i64_view_ptr(func, table, defs, cx.split_i64_fields, *ptr)
                }
                OpKind::Call { .. } => !call_returns_i64_pair(op),
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    !is_carried_overflow_root(func, defs, carried_pairs, *base)
                        && !cx.null_niche_i64.values.contains_key(base)
                        && !(variant.is_none()
                            && !cx.split_i64_fields.is_empty()
                            && cx
                                .split_i64_fields
                                .contains(&(table.peeled(func.values[*base].ty), *field)))
                }
                OpKind::Copy(_) | OpKind::Move(_) => true,
                OpKind::Cast {
                    kind: CastKind::Subtype,
                    ..
                } => true,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v,
                    from,
                    to,
                } => {
                    matches!(table.int_info(*from), Some((_, 128)))
                        && matches!(table.int_info(*to), Some((_, 64)))
                        && !cx
                            .i128_limb_values
                            .is_some_and(|limbs| limbs.get(*v).copied().unwrap_or(false))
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
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } => set.get(*src).copied().unwrap_or(false),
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
                                        kind: mires_object::jir::types::AdtKind::Union { .. },
                                        ..
                                    }
                                );
                                if is_union
                                    && active_field.is_some_and(|a| a != inner.field.as_u32())
                                {
                                    true
                                } else {
                                    let idx = if is_union { 0 } else { inner.field.as_usize() };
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
            kind: CastKind::Subtype,
            v,
            ..
        } if *v == u => op.result.is_some_and(in_set),
        OpKind::Binary {
            op:
                BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::Cmp,
            ty,
            l,
            r,
        } if !cx.cross_sign_i64.is_tainted(*l)
            && !cx.cross_sign_i64.is_tainted(*r)
            && i64_signedness(table, *ty).is_some()
            && !cx.plan.inline.contains(&u) =>
        {
            // Keeping both operands canonical `BigInt` lets `cmp_pair` /
            // `three_way_ordering` emit `a === b` / `a < b` directly with zero
            // `BigInt.asIntN` unpacking or repacking. Require non-inline so `expr_of` is an
            // `Expr::Ident` passing `pair_of`'s trivial-expression check.
            let other = if *l == u {
                *r
            } else if *r == u {
                *l
            } else {
                return false;
            };
            (in_set(other) && !cx.plan.inline.contains(&other))
                || is_scalar_i64_const(func, table, cx.defs, other)
        }
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v,
            from,
            to,
        } if *v == u
            && matches!(table.int_info(*from), Some((_, 64)))
            && matches!(table.int_info(*to), Some((_, 128))) =>
        {
            !op.result.is_some_and(|res| {
                cx.i128_limb_values
                    .is_some_and(|limbs| limbs.get(res).copied().unwrap_or(false))
            })
        }
        OpKind::Field { base, .. } if *base == u => op.result.is_some_and(in_set),
        OpKind::Aggregate {
            ty,
            variant,
            active_field,
            fields,
        } => {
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
            if *variant == 0 && active_field.is_none() && !cx.split_i64_fields.is_empty() {
                let peeled = table.peeled(*ty);
                if fields
                    .iter()
                    .enumerate()
                    .any(|(fi, &fv)| fv == u && cx.split_i64_fields.contains(&(peeled, fi as u32)))
                {
                    return false;
                }
            }
            true
        }
        OpKind::Repeat { .. } => !op.result.is_some_and(|res| {
            pair_arrays.arrays.contains_key(&PairArrayRoot::Value(res))
                || pair_arrays.virtual_inits.contains(&res)
        }),
        OpKind::SetField {
            base,
            variant,
            field,
            v,
        } => {
            *v == u
                && *base != u
                && !is_i64(table, func.values[*base].ty)
                && !(variant.is_none()
                    && !cx.split_i64_fields.is_empty()
                    && cx
                        .split_i64_fields
                        .contains(&(table.peeled(func.values[*base].ty), *field)))
        }
        OpKind::CellStore { v, .. } => *v == u,
        OpKind::StoreThrough { ptr, v } => {
            *v == u
                && *ptr != u
                && !pair_arrays.elem_ptrs.contains_key(ptr)
                && !is_split_i64_view_ptr(func, table, cx.defs, cx.split_i64_fields, *ptr)
        }
        OpKind::SpillWrite { v, .. } => *v == u,
        OpKind::NativeMap(_) | OpKind::NativeRc(_) | OpKind::NativeVec(_) | OpKind::SoaVec(_) => {
            true
        }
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

fn is_u8_byte_array_ty(table: &TypeTable, ty: TypeId, expected_len: u64) -> bool {
    matches!(
        value::kind(table, table.peeled(ty)),
        Some(TypeKind::Array { element, length })
            if *length == expected_len && table.int_info(*element) == Some((false, 8))
    )
}

fn transmute_src_and_tys(
    func: &Func,
    interns: &Interns,
    op: &Op,
) -> Option<(ValueId, TypeId, TypeId)> {
    let res = op.result?;
    let to_ty = func.values[res].ty;
    match &op.kind {
        OpKind::Cast {
            kind: CastKind::Transmute,
            v,
            from,
            to,
        } => Some((*v, *from, *to)),
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 1
                && matches!(
                    interns.str(*name),
                    Some("transmute" | "transmute_unchecked")
                ) =>
        {
            let v = args[0];
            Some((v, func.values[v].ty, to_ty))
        }
        _ => None,
    }
}

fn bswap_src(interns: &Interns, op: &Op) -> Option<ValueId> {
    match &op.kind {
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 1 && interns.str(*name) == Some("bswap") =>
        {
            Some(args[0])
        }
        _ => None,
    }
}

fn op_clobbers_be_bytes_fusion(op: &Op) -> bool {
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
        | OpKind::Cast { .. }
        | OpKind::Deref(_)
        | OpKind::CellLoad(_)
        | OpKind::Drop {
            glue: DropGlue::None,
            ..
        } => false,
        OpKind::Binary { op: bin, .. } => matches!(bin, BinaryOp::Div | BinaryOp::Rem),
        _ => true,
    }
}

fn only_non_noop_use_is(
    func: &Func,
    uses: &FuncUseIndex,
    v: ValueId,
    bi: RBlockId,
    target_oi: usize,
) -> bool {
    if uses.term_used.get(v.0 as usize).copied().unwrap_or(true) {
        return false;
    }
    let Some(list) = uses.val_uses.get(v.0 as usize) else {
        return false;
    };
    let mut saw_target = false;
    for &(ubi, uoi) in list {
        if (ubi, uoi) == (bi, target_oi) {
            saw_target = true;
            continue;
        }
        let is_noop_drop = func.blocks[ubi].op(uoi).is_some_and(|op| {
            matches!(
                &op.kind,
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == v && path.is_empty()
            )
        });
        if !is_noop_drop {
            return false;
        }
    }
    saw_target
}

fn compute_fused_be_bytes(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    uses: &FuncUseIndex,
    bigint_native: &IndexVec<ValueId, bool>,
) -> BTreeMap<ValueId, FusedBeBytesRole> {
    let mut out: BTreeMap<ValueId, FusedBeBytesRole> = BTreeMap::new();
    for (bi, block) in func.blocks.iter_enumerated() {
        let ops: Vec<&Op> = block.all_ops().collect();
        for (oi, &op) in ops.iter().enumerate() {
            let Some(res) = op.result else { continue };
            if out.contains_key(&res) {
                continue;
            }
            if let Some(arg) = bswap_src(interns, op) {
                let res_ty = func.values[res].ty;
                let is_64 =
                    is_i64(table, res_ty) && !bigint_native.get(res).copied().unwrap_or(false);
                let signed_32 = if !is_64 {
                    match table.int_info(res_ty) {
                        Some((signed, 32)) => Some(signed),
                        _ => None,
                    }
                } else {
                    None
                };
                if !is_64 && signed_32.is_none() {
                    continue;
                }
                let mut cur = arg;
                let mut cur_oi = oi;
                let mut skipped = Vec::new();
                for _ in 0..5 {
                    if out.contains_key(&cur)
                        || uses.setfield_bases.contains(&cur)
                        || !only_non_noop_use_is(func, uses, cur, bi, cur_oi)
                    {
                        break;
                    }
                    let Some((def_bi, def_oi)) = defs.get(cur).copied().flatten() else {
                        break;
                    };
                    let def_oi = def_oi as usize;
                    if RBlockId(def_bi) != bi || def_oi >= cur_oi {
                        break;
                    }
                    if ops[def_oi + 1..cur_oi]
                        .iter()
                        .any(|mid| op_clobbers_be_bytes_fusion(mid))
                    {
                        break;
                    }
                    let def_op = ops[def_oi];
                    match &def_op.kind {
                        OpKind::Copy(next) | OpKind::Move(next) => {
                            skipped.push(cur);
                            cur = *next;
                            cur_oi = def_oi;
                            continue;
                        }
                        _ => {}
                    }
                    let Some((src_bytes, from_ty, to_ty)) =
                        transmute_src_and_tys(func, interns, def_op)
                    else {
                        break;
                    };
                    if matches!(out.get(&src_bytes), Some(FusedBeBytesRole::Skip)) {
                        break;
                    }
                    let role = if is_64
                        && is_i64(table, to_ty)
                        && is_u8_byte_array_ty(table, from_ty, 8)
                    {
                        Some(FusedBeBytesRole::FromBe64 { src_bytes, from_ty })
                    } else if let Some(signed) = signed_32 {
                        (matches!(table.int_info(to_ty), Some((_, 32)))
                            && is_u8_byte_array_ty(table, from_ty, 4))
                        .then_some(FusedBeBytesRole::FromBe32 {
                            src_bytes,
                            from_ty,
                            signed,
                        })
                    } else {
                        None
                    };
                    if let Some(role) = role {
                        skipped.push(cur);
                        for sv in skipped {
                            out.insert(sv, FusedBeBytesRole::Skip);
                        }
                        out.insert(res, role);
                    }
                    break;
                }
                continue;
            }
            if let Some((arg, from_ty, to_ty)) = transmute_src_and_tys(func, interns, op) {
                let is_64 = is_i64(table, from_ty) && is_u8_byte_array_ty(table, to_ty, 8);
                let is_32 = !is_64
                    && matches!(table.int_info(from_ty), Some((_, 32)))
                    && is_u8_byte_array_ty(table, to_ty, 4);
                if !is_64 && !is_32 {
                    continue;
                }
                let mut cur = arg;
                let mut cur_oi = oi;
                let mut skipped = Vec::new();
                for _ in 0..5 {
                    if out.contains_key(&cur)
                        || uses.setfield_bases.contains(&cur)
                        || !only_non_noop_use_is(func, uses, cur, bi, cur_oi)
                    {
                        break;
                    }
                    let Some((def_bi, def_oi)) = defs.get(cur).copied().flatten() else {
                        break;
                    };
                    let def_oi = def_oi as usize;
                    if RBlockId(def_bi) != bi || def_oi >= cur_oi {
                        break;
                    }
                    if ops[def_oi + 1..cur_oi]
                        .iter()
                        .any(|mid| op_clobbers_be_bytes_fusion(mid))
                    {
                        break;
                    }
                    let def_op = ops[def_oi];
                    match &def_op.kind {
                        OpKind::Copy(next) | OpKind::Move(next) => {
                            skipped.push(cur);
                            cur = *next;
                            cur_oi = def_oi;
                            continue;
                        }
                        _ => {}
                    }
                    let Some(src_val) = bswap_src(interns, def_op) else {
                        break;
                    };
                    if matches!(out.get(&src_val), Some(FusedBeBytesRole::Skip)) {
                        break;
                    }
                    let src_ty = func.values[src_val].ty;
                    let role = if is_64
                        && is_i64(table, src_ty)
                        && !bigint_native.get(src_val).copied().unwrap_or(false)
                    {
                        Some(FusedBeBytesRole::ToBe64 {
                            src_val,
                            from_ty: src_ty,
                            to_ty,
                        })
                    } else if is_32 && matches!(table.int_info(src_ty), Some((_, 32))) {
                        Some(FusedBeBytesRole::ToBe32 { src_val, to_ty })
                    } else {
                        None
                    };
                    if let Some(role) = role {
                        skipped.push(cur);
                        for sv in skipped {
                            out.insert(sv, FusedBeBytesRole::Skip);
                        }
                        out.insert(res, role);
                    }
                    break;
                }
            }
        }
    }
    out
}
