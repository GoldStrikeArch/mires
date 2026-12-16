//! 64-bit integer (`i64` / `u64`) scalar-pair lowering to signed 32-bit `Int32` lanes.
//!
//! Inside lowered JIR functions, every `i64` and `u64` SSA value lives as two normalized signed
//! `Int32` JavaScript expressions `(lo, hi)` (where `lo` holds bits `0..31` signed via `| 0` and
//! `hi` holds bits `32..63` signed via `| 0`). Keeping both lanes strictly in signed `Int32` avoids
//! JavaScriptCore's `>>> 0` + `+` `DoubleRep` promotion cliff while matching Rust 64-bit two's
//! complement semantics identically across arithmetic, bitwise ops, shifts, rotates, comparisons,
//! overflow checks, bit intrinsics, casts, and `[u8; 8]` byte transmutations.
//!
//! `i128` and `u128` remain canonical `BigInt`, and explicit JS FFI / public export / memory /
//! aggregate boundaries convert seamlessly between `(lo, hi)` and canonical 64-bit `BigInt`.

mod analyze;
mod arith;
mod arrays;
mod bitwise;
mod carriers;
mod helpers;
mod null_niche;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, OpKind, Proj, RBlockId, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::types::{TypeId, TypeKind, TypeTable};

use crate::lower::plan::Plan;
use crate::plan::flat_i64_array::FlatI64ArrayPlan;

use analyze::analyze_i64_function;
pub(super) use analyze::{FusedBeBytesRole, FusedDivRemRole, I64FuncAnalysis};
pub use arith::{
    add_pair, cmp_pair, div_rem_both_pair, div_rem_pair, min_max_pair, mul_pair, mul_pair_values,
    neg_pair, saturating_pair, sub_pair, three_way_ordering, with_overflow_pair,
};
pub(super) use arrays::{
    emit_assign_interleaved_pair, emit_assign_typed_array_pair, emit_pack_elems_to_interleaved,
    emit_pack_repeat_to_interleaved, emit_pack_typed_arrays_to_interleaved,
    emit_parallel_scalar_assigns, emit_unpack_bigint_array_to_interleaved,
    emit_unpack_bigint_array_to_slots, emit_unpack_bigint_array_to_typed_arrays,
    emit_unpack_interleaved_to_slots, emit_unpack_interleaved_to_typed_arrays, DynElemPtrInit,
    FlatRefBacking, PairArrayAnalysis, PairArrayElemIndex, PairArrayElemPtr, PairArrayRoot,
    PairArrayStorage, ResolvedPairArrayInfo,
};
pub use bitwise::{
    bit_count_intrinsic, bit_not_pair, bit_permute_pair, bitwise_pair, rotate_pair, shl_pair,
    shr_pair,
};
pub use carriers::{
    bits_pair_to_f64, bytes_expr_to_i64_pair_be, bytes_expr_to_i64_pair_with, cast_to_i64_pair,
    const_i32, emit_assign_pair, f64_to_bits_pair, float_to_i64_pair, i64_pair_to_bytes_expr,
    i64_pair_to_bytes_expr_be, i64_pair_to_float, is_trivial, literal_pair, materialize,
    materialize_pair, pack_8_bytes_with, pack_bigint, pair_names, unpack_bigint_exprs,
};
pub use helpers::{
    needed_helper_items, HELPER_BITS_TO_F64, HELPER_DIV, HELPER_DIVREM, HELPER_F2I,
    HELPER_F64_TO_BITS, HELPER_HI, HELPER_I64_F32, HELPER_MUL, HELPER_MUL_OVF, HELPER_NAMES,
    HELPER_OVF, HELPER_RH, HELPER_RL, HELPER_SDIV, HELPER_SDIVREM, HELPER_SREM, HELPER_U64_F32,
    HELPER_UDIV, HELPER_UDIVREM, HELPER_UREM,
};
pub use null_niche::{
    null_niche_i64_info, null_niche_or_expr, pack_null_niche_i64, pack_null_niche_i64_stmts,
    unpack_null_niche_i64_stmts, NullNicheI64Info,
};

pub use carriers::{BigIntExpr, I64PairExpr, Int32Expr};

#[cfg_attr(
    not(test),
    expect(
        unused_imports,
        reason = "byte-pack helpers re-exported for unit tests and module API"
    )
)]
pub use carriers::{bytes_expr_to_i64_pair, pack_8_bytes};
#[cfg_attr(
    not(test),
    expect(
        unused_imports,
        reason = "standalone helper preamble re-exported for unit-test harnesses"
    )
)]
pub use helpers::helper_preamble_js;

#[expect(
    unused_imports,
    reason = "preserved i64_pair internal analysis types re-exported at module root"
)]
pub(super) use analyze::FusedDivRemFirst;
#[expect(
    unused_imports,
    reason = "preserved i64_pair API re-exports for lowering extensions and helper metadata"
)]
pub use arith::three_way_sign_expr;
#[expect(
    unused_imports,
    reason = "preserved i64_pair API re-exports for lowering extensions and helper metadata"
)]
pub use carriers::{emit_assign_pair_typed, emit_unpack_bigint};
#[expect(
    unused_imports,
    reason = "preserved i64_pair API re-exports for lowering extensions and helper metadata"
)]
pub use helpers::{HELPER_F64_VIEW, HELPER_I32_VIEW};
#[expect(
    unused_imports,
    reason = "preserved i64_pair internal analysis types re-exported at module root"
)]
pub(super) use null_niche::NullNicheI64Analysis;

/// Returns `Some(signed)` if `ty` peels to a 64-bit integer (`i64` or `u64`), `None` otherwise
/// (including `i128` / `u128`, smaller integers, enums, structs, etc.).
pub fn i64_signedness(table: &TypeTable, ty: TypeId) -> Option<bool> {
    if let Some((signed, 64)) = table.int_info(ty) {
        return Some(signed);
    }
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Integer {
            signed,
            width: mires_object::jir::types::IntWidth::W64,
        }) => Some(*signed),
        _ => None,
    }
}

/// Whether `ty` is lowered as a signed-`Int32` `(lo, hi)` pair inside JIR functions.
pub fn is_i64(table: &TypeTable, ty: TypeId) -> bool {
    i64_signedness(table, ty).is_some()
}

/// Fast O(|values| + |cells|) pre-check: returns `false` when `func` cannot possibly reference any
/// type committed in `flat_plan` (avoiding `build_func_use_index` and a second `analyze_pair_arrays`
/// pass on unrelated functions).
fn func_mentions_flat_i64(func: &Func, table: &TypeTable, flat_plan: &FlatI64ArrayPlan) -> bool {
    let mut has_i64_elem_ref = false;
    for ty in func
        .values
        .iter()
        .map(|v| v.ty)
        .chain(func.cells.iter().map(|c| c.ty))
    {
        if flat_plan.contains(table, ty) {
            return true;
        }
        if let Some(pt) = super::value::pointee_of(table, ty) {
            if flat_plan.contains(table, pt) {
                return true;
            }
            if is_i64(table, pt) {
                has_i64_elem_ref = true;
            }
        }
    }
    if !has_i64_elem_ref {
        return false;
    }
    // A function without direct `[u64|i64; N]` or `&[u64|i64; N]` locals can still index a
    // `FlatI64Array` embedded inside a struct via a multi-step `BorrowView`.
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                &op.kind,
                OpKind::BorrowView { path, .. }
                    if path
                        .iter()
                        .any(|p| matches!(p, Proj::Index(_) | Proj::ConstantIndex { .. }))
            )
        })
    })
}

/// Runs [`analyze_i64_function`] with whole-program [`FlatI64ArrayPlan`] support enabled for
/// interleaved `Int32Array(2 * N)` element accesses, whole-array transfers, and `PtrMetadata`.
#[expect(
    clippy::too_many_arguments,
    reason = "top-level per-function i64 analysis receives all lowering inputs explicitly without ambient state"
)]
pub(super) fn analyze_i64_function_with_flat(
    func: &Func,
    plan: &Plan,
    table: &TypeTable,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(u32, u32)>>,
    carried_pairs: &BTreeMap<ValueId, super::rvalue::CarriedPair>,
    abi: Option<&crate::plan::abi_flat::AbiPlan>,
    target_abi: Option<&crate::plan::abi_flat::FlatSig>,
    flat_i64_array: Option<&FlatI64ArrayPlan>,
    i128_limb_values: Option<&IndexVec<ValueId, bool>>,
    split_i64_fields: &BTreeSet<(TypeId, u32)>,
) -> I64FuncAnalysis {
    let mut analysis = analyze_i64_function(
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
    );
    let Some(flat_plan) = flat_i64_array.filter(|fp| !fp.is_empty()) else {
        return analysis;
    };
    if !func_mentions_flat_i64(func, table, flat_plan) {
        return analysis;
    }
    let uses = build_func_use_index(func);
    let prev_local_arrays = analysis.pair_arrays.arrays.len();
    analysis.pair_arrays = arrays::analyze_pair_arrays_with_flat(
        func,
        plan,
        table,
        interns,
        defs,
        &uses,
        Some(flat_plan),
    );
    if analysis.pair_arrays.arrays.len() != prev_local_arrays {
        analysis.null_niche_i64 = null_niche::compute_null_niche_i64(
            func,
            plan,
            table,
            defs,
            &uses,
            &analysis.pair_arrays,
        );
    }
    analysis.setfield_bases = uses.setfield_bases;
    if !analysis.bigint_native.is_empty() {
        prune_bigint_native_for_flat_arrays(
            func,
            table,
            interns,
            flat_plan,
            &analysis.pair_arrays,
            &mut analysis.bigint_native,
        );
    }
    analysis
}

fn build_func_use_index(func: &Func) -> analyze::FuncUseIndex {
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
    analyze::FuncUseIndex {
        val_uses,
        term_used,
        cell_ops,
        setfield_bases,
    }
}

/// Monotonically prunes `bigint_native` values that now flow out of or into `FlatRef` element
/// pointers, newly-adopted `pair_arrays`, or committed `FlatI64Array` `Aggregate`/`Repeat` ops.
fn prune_bigint_native_for_flat_arrays(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    flat_plan: &FlatI64ArrayPlan,
    pair_arrays: &PairArrayAnalysis,
    set: &mut IndexVec<ValueId, bool>,
) {
    let mut changed = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Deref(ptr) if pair_arrays.elem_ptrs.contains_key(ptr) => {
                    if let Some(res) = op.result {
                        if set.get(res).copied().unwrap_or(false) {
                            set[res] = false;
                            changed = true;
                        }
                    }
                }
                OpKind::StoreThrough { ptr, v } if pair_arrays.elem_ptrs.contains_key(ptr) => {
                    if set.get(*v).copied().unwrap_or(false) {
                        set[*v] = false;
                        changed = true;
                    }
                }
                OpKind::Intrinsic { name, args, .. } => match interns.str(*name) {
                    Some("read_via_copy")
                        if args.len() == 1 && pair_arrays.elem_ptrs.contains_key(&args[0]) =>
                    {
                        if let Some(res) = op.result {
                            if set.get(res).copied().unwrap_or(false) {
                                set[res] = false;
                                changed = true;
                            }
                        }
                    }
                    Some("write_via_move")
                        if args.len() == 2
                            && pair_arrays.elem_ptrs.contains_key(&args[0])
                            && set.get(args[1]).copied().unwrap_or(false) =>
                    {
                        set[args[1]] = false;
                        changed = true;
                    }
                    _ => {}
                },
                OpKind::Aggregate { ty, fields, .. }
                    if flat_plan.contains(table, *ty)
                        || op.result.is_some_and(|res| {
                            pair_arrays.arrays.contains_key(&PairArrayRoot::Value(res))
                                || pair_arrays.virtual_inits.contains(&res)
                        }) =>
                {
                    for &fv in fields {
                        if set.get(fv).copied().unwrap_or(false) {
                            set[fv] = false;
                            changed = true;
                        }
                    }
                }
                OpKind::Repeat { v, .. }
                    if op.result.is_some_and(|res| {
                        flat_plan.contains(table, func.values[res].ty)
                            || pair_arrays.arrays.contains_key(&PairArrayRoot::Value(res))
                            || pair_arrays.virtual_inits.contains(&res)
                    }) && set.get(*v).copied().unwrap_or(false) =>
                {
                    set[*v] = false;
                    changed = true;
                }
                _ => {}
            }
        }
    }
    if !changed {
        return;
    }

    let mut incoming: Vec<Vec<&[ValueId]>> = vec![Vec::new(); func.blocks.len()];
    for block in &func.blocks {
        for (target, args) in block.term.edges() {
            if let Some(slot) = incoming.get_mut(target.0 as usize) {
                slot.push(args);
            }
        }
    }

    loop {
        let mut removed = false;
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
                match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        if let Some(res) = op.result {
                            let s_on = set.get(*src).copied().unwrap_or(false);
                            let r_on = set.get(res).copied().unwrap_or(false);
                            if s_on != r_on {
                                if s_on {
                                    set[*src] = false;
                                }
                                if r_on {
                                    set[res] = false;
                                }
                                removed = true;
                            }
                        }
                    }
                    OpKind::Field { base, .. } if is_i64(table, func.values[*base].ty) => {
                        if let Some(res) = op.result {
                            let b_on = set.get(*base).copied().unwrap_or(false);
                            let r_on = set.get(res).copied().unwrap_or(false);
                            if b_on != r_on {
                                if b_on {
                                    set[*base] = false;
                                }
                                if r_on {
                                    set[res] = false;
                                }
                                removed = true;
                            }
                        }
                    }
                    OpKind::Aggregate { ty, fields, .. } if is_i64(table, *ty) => {
                        if let Some(res) = op.result {
                            let r_on = set.get(res).copied().unwrap_or(false);
                            for &fv in fields {
                                if is_i64(table, func.values[fv].ty) {
                                    let f_on = set.get(fv).copied().unwrap_or(false);
                                    if f_on != r_on {
                                        if f_on {
                                            set[fv] = false;
                                        }
                                        if r_on {
                                            set[res] = false;
                                        }
                                        removed = true;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !removed {
            break;
        }
    }
}
