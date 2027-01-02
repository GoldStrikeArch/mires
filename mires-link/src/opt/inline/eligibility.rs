//! Callee/site eligibility predicates, `#[track_caller]` forwarding, and host-boundary guards.

use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;

use crate::item::JsName;
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId, SourceFactId};
use crate::jir::repr::{
    CarrierPolicy, Func, Op, OpKind, PreAbi, RAssertMessage, RBlock, RBlockId, RCallee, RTerm,
    ThrowingOpMut, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, GlobalReference, HostPayload, TypeId,
};
use crate::jir::types::{AdtKind, FieldIdx, IntWidth, TypeKind, TypeTable, VariantIdx};
use crate::lower::js::host::ItemIndex;

use super::super::cfg::{collapse_forwarders, Cfg};
use super::super::copy_elide::FreshOwnedTypeCache;
use super::super::dce::{DceRunOutcome, DceScope};
use super::super::{candidates, partial_escape};
use super::remap::{InternsView, MetaRef, WorkMeta};
use super::{InlineDecline, Site};

/// Counts direct non-host call sites per callee link name inside `func`.
pub(super) fn count_direct_sites<'a>(
    func: &Func,
    interns: &'a Interns,
) -> BTreeMap<&'a str, usize> {
    let mut counts: BTreeMap<&'a str, usize> = BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                semantic,
                ..
            } = &op.kind
            {
                if !semantic.is_host() {
                    if let Some(name) = interns.str(*link_name) {
                        *counts.entry(name).or_default() += 1;
                    }
                }
            }
        }
    }
    counts
}

/// Whether `callee_func` directly invokes or drops any item retargeted by its caller.
pub(super) fn callee_retargets_collide(
    callee_func: &Func,
    caller_retargets: &crate::lower::CallRetargets,
) -> bool {
    callee_func.blocks.iter().any(|b| {
        b.all_ops().any(|op| match &op.kind {
            OpKind::Call {
                callee: RCallee::Direct { item, .. },
                semantic,
                ..
            } if !semantic.is_host() => caller_retargets.contains_key(item),
            OpKind::Drop {
                glue: DropGlue::Direct(target),
                ..
            } => caller_retargets.contains_key(&target.item),
            _ => false,
        })
    })
}

pub(super) fn has_param_carrier_mismatch(
    func: &Func,
    callee_func: &Func,
    args: &[ValueId],
) -> bool {
    use crate::jir::repr::Carrier;

    let callee_params = callee_func.params();
    if args.len() > callee_params.len() {
        return true;
    }
    for (&arg, &param) in args.iter().zip(callee_params.iter()) {
        if func.values[arg].carrier != callee_func.values[param].carrier {
            return true;
        }
    }
    for &extra_param in &callee_params[args.len()..] {
        if callee_func.values[extra_param].carrier != Carrier::Baseline {
            return true;
        }
    }
    false
}

/// Whether the callee body or call-site arguments/result cross an incompatible carrier boundary.
///
/// Splicing is allowed across matching committed representation carriers (`Baseline`, `HostString`,
/// `NativeBox`, `NativeMap`) while strictly refusing mismatched carrier edges.
pub(super) fn has_non_baseline_carrier(
    func: &Func,
    callee_func: &Func,
    args: &[ValueId],
    result: Option<ValueId>,
) -> bool {
    use crate::jir::repr::Carrier;

    let callee_params = callee_func.params();
    if args.len() > callee_params.len() {
        return true;
    }
    for (&arg, &param) in args.iter().zip(callee_params.iter()) {
        if func.values[arg].carrier != callee_func.values[param].carrier {
            return true;
        }
    }
    // Any implicit trailing parameter (e.g. `#[track_caller]` location) must remain baseline.
    for &extra_param in &callee_params[args.len()..] {
        if callee_func.values[extra_param].carrier != Carrier::Baseline {
            return true;
        }
    }
    if let Some(res) = result {
        let expected = func.values[res].carrier;
        for block in &callee_func.blocks {
            if let RTerm::Return(Some(ret_v)) = block.term {
                if callee_func.values[ret_v].carrier != expected {
                    return true;
                }
            }
        }
    }
    false
}

/// Whether a callee is the narrow iterator step whose inlining exposes scalar pointer state.
///
/// This recognizes `nth`-shaped methods structurally: `&mut` to a small struct with two live
/// fields, one integer step, and a two-variant single-payload result. It deliberately excludes
/// general iterator adapters and arbitrary ADTs; those belong to the physical ABI rather than the
/// compression-budget exception above.
pub(super) fn bounded_iterator_step(func: &Func, table: &TypeTable) -> bool {
    let self_param = match func.params() {
        [self_param] | [self_param, _] => *self_param,
        _ => return false,
    };
    let self_ty = func.values[self_param].ty;
    let Some(TypeKind::Reference {
        pointee,
        mutable: true,
    }) = table
        .get(table.peeled(self_ty))
        .map(|descriptor| &descriptor.kind)
    else {
        return false;
    };
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = table
        .get(table.peeled(*pointee))
        .map(|descriptor| &descriptor.kind)
    else {
        return false;
    };
    if fields
        .iter()
        .filter(|field| !table.is_zst(field.ty))
        .count()
        != 2
    {
        return false;
    }
    let Some(TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    }) = table
        .get(table.peeled(func.sig.result))
        .map(|descriptor| &descriptor.kind)
    else {
        return false;
    };
    variants.len() == 2
        && variants.iter().all(|variant| {
            variant
                .fields
                .iter()
                .filter(|field| !table.is_zst(field.ty))
                .count()
                <= 1
        })
}

pub(super) const SENTINEL_ASSERT_ORIGIN: OriginId = OriginId(u32::MAX - 1);

/// Optional overflow checks are dropped at JIR encode time when `-Coverflow-checks=off`, so every
/// `OpKind::Assert` remaining in JIR is active and resolves its panic lang item from `summary.deps`.
pub(super) fn is_optional_assert(_kind: &OpKind) -> bool {
    false
}

/// Merges the panic lang-item dependency required by a callee `Assert` into the caller's
/// `ItemSummary::deps` when both sides have summaries and the lang item resolves unambiguously.
pub(super) fn try_import_assert_panic_dep(
    imported: &mut WorkMeta<'_>,
    provider: MetaRef<'_>,
    msg: &RAssertMessage,
) -> bool {
    let lang_fn = crate::lower::js::emit::panic_function(msg);
    let (Some(provider_summary), Some(caller_summary)) =
        (provider.summary, imported.summary.as_mut())
    else {
        return false;
    };
    let mut provider_matches = provider_summary
        .deps
        .iter()
        .filter(|dep| crate::lower::js::emit::names_lang_fn(dep.as_str(), lang_fn));
    let (Some(provider_dep), None) = (provider_matches.next(), provider_matches.next()) else {
        return false;
    };
    let mut caller_matches = caller_summary
        .deps
        .iter()
        .filter(|dep| crate::lower::js::emit::names_lang_fn(dep.as_str(), lang_fn));
    match (caller_matches.next(), caller_matches.next()) {
        (Some(existing), None) => existing == provider_dep,
        (None, None) => {
            let dep = provider_dep.clone();
            let deps = &mut caller_summary.to_mut().deps;
            if !deps.contains(&dep) {
                deps.push(dep);
                deps.sort();
            }
            true
        }
        _ => false,
    }
}

pub(super) struct CleanResult {
    pub(super) verified: VerifiedFunc<PreAbi>,
    pub(super) dce: DceRunOutcome,
}

pub(super) fn callee_has_copy(callee: &Func) -> bool {
    callee.blocks.iter().any(|b| {
        b.plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::Copy(_)))
    })
}

pub(super) fn callee_may_unlock_payload_merge(callee: &Func) -> bool {
    callee.blocks.iter().any(|b| {
        matches!(b.term, RTerm::Switch { .. })
            || b.plain_ops.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::Aggregate {
                        active_field: None,
                        ..
                    } | OpKind::Field {
                        variant: Some(_),
                        ..
                    }
                )
            })
    })
}

/// Forwards single-store, unborrowed, read-only `Aggregate` cells (`CellStore { cell, v: agg }`
/// -> `CellLoad(cell)`) to `agg` so [`fold_pure_aggregate_fields`] can fold constant struct/enum
/// fields (e.g. `FlattenCompat { frontiter: None, backiter: None }` stored in a local `Cell`
/// after inlining an iterator constructor) before caller-size measurement.
///
/// Strictly fails closed if `cell` has any `BorrowView`/`RawView`/non-noop `Drop`, more than one
/// `CellStore`, any non-dominated `CellLoad`, if `agg` is not a pure non-Union `Aggregate` used
/// solely by that `CellStore`, if any `CellLoad` escapes beyond `Field`/`Discriminant`/noop
/// `Drop`, or if a `needs_clone` field could be projected more than once (or inside a loop) for
/// anything other than read-only `Discriminant`/noop `Drop`.
fn collect_pure_aggregate_values(func: &Func, table: &TypeTable) -> BTreeSet<ValueId> {
    use crate::jir::repr::Carrier;

    let mut pure_aggs = BTreeSet::new();
    for block in &func.blocks {
        for op in &block.plain_ops {
            let Some(res) = op.result else {
                continue;
            };
            if let OpKind::Aggregate {
                ty,
                active_field: None,
                ..
            } = &op.kind
            {
                if func.values[res].carrier == Carrier::Baseline
                    && !matches!(
                        table.get(table.peeled(*ty)).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        }) | None
                    )
                {
                    pure_aggs.insert(res);
                }
            }
        }
    }
    pure_aggs
}

fn forward_pure_aggregate_cells(func: &mut Func, table: &TypeTable) -> bool {
    use crate::jir::repr::{Carrier, CellId, Root};

    if func.cells.is_empty() || func.blocks.is_empty() {
        return false;
    }

    let pure_aggs = collect_pure_aggregate_values(func, table);
    if pure_aggs.is_empty() {
        return false;
    }

    let n_cells = func.cells.len();
    let mut disqualified: Vec<bool> = vec![false; n_cells];
    let mut stores: Vec<Option<(RBlockId, usize, ValueId)>> = vec![None; n_cells];
    let mut loads: Vec<Vec<(RBlockId, usize, ValueId)>> = vec![Vec::new(); n_cells];
    let mut agg_store_cell: BTreeMap<ValueId, CellId> = BTreeMap::new();
    let mut agg_bad: BTreeSet<ValueId> = BTreeSet::new();
    let mut load_to_cell: BTreeMap<ValueId, (CellId, RBlockId)> = BTreeMap::new();

    for (bid, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::CellStore { cell, v } => {
                    let ci = cell.0 as usize;
                    if ci < n_cells {
                        if stores[ci].is_some() || !pure_aggs.contains(v) {
                            disqualified[ci] = true;
                        } else {
                            stores[ci] = Some((bid, oi, *v));
                            if agg_store_cell.insert(*v, *cell).is_some() {
                                agg_bad.insert(*v);
                            }
                        }
                    }
                }
                OpKind::CellLoad(cell) => {
                    let ci = cell.0 as usize;
                    if ci < n_cells {
                        if let Some(res) = op.result {
                            loads[ci].push((bid, oi, res));
                            load_to_cell.insert(res, (*cell, bid));
                        } else {
                            disqualified[ci] = true;
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    if let Some(slot) = disqualified.get_mut(cell.0 as usize) {
                        *slot = true;
                    }
                }
                OpKind::Drop {
                    root: Root::Cell(cell),
                    glue,
                    ..
                } if *glue != DropGlue::None => {
                    if let Some(slot) = disqualified.get_mut(cell.0 as usize) {
                        *slot = true;
                    }
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    glue: DropGlue::None,
                } if path.is_empty() && pure_aggs.contains(v) => {}
                _ => {
                    op.kind.for_each_use(|u| {
                        if pure_aggs.contains(&u) {
                            agg_bad.insert(u);
                        }
                    });
                }
            }
        }
        block.term.for_each_use(|u| {
            if pure_aggs.contains(&u) {
                agg_bad.insert(u);
            }
        });
    }

    if load_to_cell.is_empty() {
        return false;
    }

    let mut field_res_to_cell: BTreeMap<ValueId, (CellId, u32, RBlockId)> = BTreeMap::new();
    for (bid, block) in func.blocks.iter_enumerated() {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Field { base, field, .. } if load_to_cell.contains_key(base) => {
                    let (cell, _) = load_to_cell[base];
                    if let Some(res) = op.result {
                        field_res_to_cell.insert(res, (cell, *field, bid));
                    } else {
                        disqualified[cell.0 as usize] = true;
                    }
                }
                OpKind::Discriminant(base) if load_to_cell.contains_key(base) => {}
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    glue: DropGlue::None,
                } if path.is_empty() && load_to_cell.contains_key(v) => {}
                _ => {
                    op.kind.for_each_use(|u| {
                        if let Some(&(cell, _)) = load_to_cell.get(&u) {
                            disqualified[cell.0 as usize] = true;
                        }
                    });
                }
            }
        }
        block.term.for_each_use(|u| {
            if let Some(&(cell, _)) = load_to_cell.get(&u) {
                disqualified[cell.0 as usize] = true;
            }
        });
    }

    let mut field_non_discr_use: BTreeSet<ValueId> = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Discriminant(_) => {}
                OpKind::Drop {
                    root: Root::Value(_),
                    path,
                    glue: DropGlue::None,
                } if path.is_empty() => {}
                _ => {
                    op.kind.for_each_use(|u| {
                        if field_res_to_cell.contains_key(&u) {
                            field_non_discr_use.insert(u);
                        }
                    });
                }
            }
        }
        block.term.for_each_use(|u| {
            if field_res_to_cell.contains_key(&u) {
                field_non_discr_use.insert(u);
            }
        });
    }

    let cfg = Cfg::of(func);
    let looping = IndexVec::from(cfg.looping_blocks());
    let mut seen_clone_fields: BTreeMap<CellId, BTreeSet<u32>> = BTreeMap::new();
    for (&fres, &(cell, field, fbid)) in &field_res_to_cell {
        if disqualified[cell.0 as usize] {
            continue;
        }
        let fty = func.values[fres].ty;
        if table.needs_clone(fty)
            && field_non_discr_use.contains(&fres)
            && (looping.get(fbid).copied().unwrap_or(false)
                || !seen_clone_fields.entry(cell).or_default().insert(field))
        {
            disqualified[cell.0 as usize] = true;
        }
    }

    let mut subst: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut dead_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut dead_cells: BTreeSet<CellId> = BTreeSet::new();
    for ci in 0..n_cells {
        if disqualified[ci] || loads[ci].is_empty() {
            continue;
        }
        let Some((sb, si, src)) = stores[ci] else {
            continue;
        };
        if agg_bad.contains(&src) || !cfg.doms.is_reachable(sb) {
            continue;
        }
        let cell_id = CellId(ci as u32);
        let cell_ty = func.cells[cell_id].ty;
        let src_def = func.values[src];
        if src_def.ty != cell_ty || src_def.carrier != Carrier::Baseline {
            continue;
        }
        let all_dom = loads[ci].iter().all(|&(lb, li, lres)| {
            let ldef = func.values[lres];
            let dom_ok = if lb == sb {
                si < li
            } else {
                cfg.doms.is_reachable(lb) && cfg.doms.dominates(sb, lb)
            };
            dom_ok && ldef.ty == cell_ty && ldef.carrier == Carrier::Baseline
        });
        if !all_dom {
            continue;
        }
        dead_cells.insert(cell_id);
        for &(_, _, lres) in &loads[ci] {
            subst.insert(lres, src);
            dead_vals.insert(lres);
        }
    }

    if subst.is_empty() {
        return false;
    }

    for block in &mut func.blocks {
        block.plain_ops.retain(|op| {
            if let Some(res) = op.result {
                if dead_vals.contains(&res) {
                    return false;
                }
            }
            !matches!(
                &op.kind,
                OpKind::CellAlloc(c)
                    | OpKind::CellStore { cell: c, .. }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        glue: DropGlue::None,
                        ..
                    } if dead_cells.contains(c)
            )
        });
        block.visit_values_mut(|v| {
            if let Some(&mapped) = subst.get(v) {
                *v = mapped;
            }
        });
    }
    crate::lower::ssa::compact_values(func, &dead_vals);
    true
}

/// Folds `Field { base, variant, field }` over transient non-escaping `Aggregate` constructors
/// (such as rustc's tuple-packing at inlined `FnMut::call_mut` boundaries) into `Move(src)`.
///
/// Soundness: only folds when the aggregate is not a union (`active_field.is_none()` and not
/// `AdtKind::Union`), has `Carrier::Baseline`, has no mutating/aliasing/escaping use (every use
/// of the aggregate value is a matching `OpKind::Field` or a no-op `OpKind::Drop { glue: None }`),
/// each `needs_clone` field is projected at most once, and the field result's exact `(ty, carrier)`
/// matches the aggregate operand's `(ty, carrier)`.
#[cfg(test)]
pub(super) fn fold_pure_aggregate_fields(func: &mut Func, table: &TypeTable) -> bool {
    let mut scratch = crate::opt::dce::AggFoldScratch::default();
    fold_pure_aggregate_fields_inner(func, table, &mut scratch, true).0
}

/// Dense scratch-backed implementation of [`fold_pure_aggregate_fields`].
///
/// Returns `(changed, any_empty_param_goto)`: when `compact` is `false`, dead `ValueDef`s are left
/// uncompacted for the immediately following `dce` run (whose `compact_values_with_scratch`
/// preserves identical relative value numbering), and `any_empty_param_goto` tells
/// [`clean_candidate_scoped`] whether a subsequent `collapse_forwarders` iteration can make
/// progress.
fn fold_pure_aggregate_fields_inner(
    func: &mut Func,
    table: &TypeTable,
    scratch: &mut crate::opt::dce::AggFoldScratch,
    compact: bool,
) -> (bool, bool) {
    use crate::jir::repr::{Carrier, Root};

    scratch.cand_aggs.clear();
    let mut has_field = false;
    for (bid, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            match &op.kind {
                OpKind::Aggregate {
                    ty,
                    active_field: None,
                    ..
                } => {
                    if let Some(res) = op.result {
                        scratch.cand_aggs.push((res, bid, oi, *ty));
                    }
                }
                OpKind::Field { .. } => has_field = true,
                _ => {}
            }
        }
    }
    if scratch.cand_aggs.is_empty() || !has_field {
        return (false, false);
    }

    const AGG_BAD: u8 = 1 << 0;
    const AGG_HAS_DISCR: u8 = 1 << 1;

    let n_values = func.values.len();
    scratch.agg_slot.clear();
    scratch.agg_slot.resize(n_values, u32::MAX);
    scratch.agg_locs.clear();
    scratch.agg_flags.clear();
    scratch.seen_mask.clear();
    scratch.field_matches.clear();

    for &(res, bid, oi, ty) in &scratch.cand_aggs {
        if func.values[res].carrier != Carrier::Baseline {
            continue;
        }
        if matches!(
            table.get(table.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            }) | None
        ) {
            continue;
        }
        let Ok(slot) = u32::try_from(scratch.agg_locs.len()) else {
            continue;
        };
        if slot == u32::MAX {
            continue;
        }
        scratch.agg_slot[res] = slot;
        scratch.agg_locs.push((res, bid, oi));
        scratch.agg_flags.push(0);
        scratch.seen_mask.push(0);
    }
    if scratch.agg_locs.is_empty() {
        return (false, false);
    }

    let agg_slot = &scratch.agg_slot;
    let agg_locs = &scratch.agg_locs;
    let agg_flags = &mut scratch.agg_flags;
    let seen_mask = &mut scratch.seen_mask;
    let field_matches = &mut scratch.field_matches;
    let mut seen_overflow: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Field {
                    base,
                    variant,
                    field,
                } if agg_slot[*base] != u32::MAX => {
                    let slot = agg_slot[*base];
                    if (agg_flags[slot as usize] & AGG_BAD) != 0 {
                        continue;
                    }
                    let (_, ab, aoi) = agg_locs[slot as usize];
                    let OpKind::Aggregate {
                        variant: agg_var,
                        fields,
                        ..
                    } = &func.blocks[ab].plain_ops[aoi].kind
                    else {
                        agg_flags[slot as usize] |= AGG_BAD;
                        continue;
                    };
                    let mut matched_pair: Option<(ValueId, ValueId)> = None;
                    let ok = op.result.is_some_and(|res| {
                        *agg_var == variant.unwrap_or(0)
                            && fields.get(*field as usize).is_some_and(|&src| {
                                let src_def = func.values[src];
                                let res_def = func.values[res];
                                let ok = src_def.ty == res_def.ty
                                    && src_def.carrier == res_def.carrier
                                    && (!table.needs_clone(src_def.ty)
                                        || if *field < 64 {
                                            let bit = 1u64 << *field;
                                            let mask = &mut seen_mask[slot as usize];
                                            let fresh = (*mask & bit) == 0;
                                            *mask |= bit;
                                            fresh
                                        } else {
                                            seen_overflow.entry(slot).or_default().insert(*field)
                                        });
                                if ok {
                                    matched_pair = Some((res, src));
                                }
                                ok
                            })
                    });
                    if ok {
                        if let Some((res, src)) = matched_pair {
                            field_matches.push((res, src, slot));
                        }
                    } else {
                        agg_flags[slot as usize] |= AGG_BAD;
                    }
                }
                OpKind::Discriminant(base) if agg_slot[*base] != u32::MAX => {
                    agg_flags[agg_slot[*base] as usize] |= AGG_HAS_DISCR;
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    glue: DropGlue::None,
                } if path.is_empty() && agg_slot[*v] != u32::MAX => {}
                _ => {
                    op.kind.for_each_use(|u| {
                        let slot = agg_slot[u];
                        if slot != u32::MAX {
                            agg_flags[slot as usize] |= AGG_BAD;
                        }
                    });
                }
            }
        }
        block.term.for_each_use(|u| {
            let slot = agg_slot[u];
            if slot != u32::MAX {
                agg_flags[slot as usize] |= AGG_BAD;
            }
        });
    }

    let any_fold = field_matches
        .iter()
        .any(|&(_, _, slot)| (agg_flags[slot as usize] & AGG_BAD) == 0);
    if !any_fold {
        return (false, false);
    }

    scratch.subst.clear();
    scratch.subst.resize(n_values, u32::MAX);
    scratch.dead_vals.clear();
    scratch.dead_vals.resize(n_values, 0);
    for &(res, src, slot) in &scratch.field_matches {
        let flags = scratch.agg_flags[slot as usize];
        if (flags & AGG_BAD) == 0 {
            let base = scratch.agg_locs[slot as usize].0;
            scratch.subst[res] = src.0;
            scratch.dead_vals[res] = 1;
            if (flags & AGG_HAS_DISCR) == 0 {
                scratch.dead_vals[base] = 1;
            }
        }
    }

    let subst = &scratch.subst;
    let dead_vals = &scratch.dead_vals;
    let mut any_empty_param_goto = false;
    for (bid, block) in func.blocks.iter_enumerated_mut() {
        block.plain_ops.retain(|op| {
            if let Some(res) = op.result {
                if dead_vals[res] != 0 {
                    return false;
                }
            }
            !matches!(
                &op.kind,
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    glue: DropGlue::None,
                } if path.is_empty() && dead_vals[*v] != 0
            )
        });
        block.visit_values_mut(|v| {
            let mut cur = *v;
            for _ in 0..16 {
                let next = subst[cur];
                if next == u32::MAX || next == cur.0 {
                    break;
                }
                cur = ValueId(next);
            }
            if cur != *v {
                *v = cur;
            }
        });
        if bid.0 != 0
            && block.plain_ops.is_empty()
            && !block.params.is_empty()
            && matches!(block.term, RTerm::Goto(_))
        {
            any_empty_param_goto = true;
        }
    }
    if compact {
        crate::opt::dce::cleanup::compact_values(func);
    }
    (true, any_empty_param_goto)
}

pub(super) fn clean_candidate_scoped(
    mut candidate: Func,
    interns: &Interns,
    carriers: CarrierPolicy,
    sentinel_assert_origin: Option<OriginId>,
    scope: DceScope,
    fresh_cache: &mut FreshOwnedTypeCache,
    dce_workspace: &mut crate::opt::dce::DceWorkspace,
) -> Result<CleanResult, InlineDecline> {
    let table = &interns.types;
    let mut need_collapse = true;
    for _ in 0..4 {
        if need_collapse {
            crate::profile::time("clean.collapse", || collapse_forwarders(&mut candidate));
        }
        let cell_fwd = crate::profile::time("clean.fold_agg", || {
            forward_pure_aggregate_cells(&mut candidate, table)
        });
        let (field_fwd, any_empty_param_goto) = crate::profile::time("clean.fold_agg", || {
            fold_pure_aggregate_fields_inner(
                &mut candidate,
                table,
                dce_workspace.agg_fold_scratch(),
                false,
            )
        });
        if !cell_fwd && !field_fwd {
            break;
        }
        need_collapse = cell_fwd || any_empty_param_goto;
    }
    if !candidate.cells.is_empty() {
        let promoted = crate::profile::time("clean.promote_cell", || {
            partial_escape::promote_cell_borrows(&mut candidate, table)
        });
        let unboxed_pre = crate::profile::time("clean.unbox", || {
            partial_escape::unbox_cells(&mut candidate, table)
        });
        if promoted || unboxed_pre {
            let mut need_collapse = true;
            for _ in 0..4 {
                if need_collapse {
                    crate::profile::time("clean.collapse", || collapse_forwarders(&mut candidate));
                }
                let cell_fwd = crate::profile::time("clean.fold_agg", || {
                    forward_pure_aggregate_cells(&mut candidate, table)
                });
                let (field_fwd, any_empty_param_goto) =
                    crate::profile::time("clean.fold_agg", || {
                        fold_pure_aggregate_fields_inner(
                            &mut candidate,
                            table,
                            dce_workspace.agg_fold_scratch(),
                            false,
                        )
                    });
                if !cell_fwd && !field_fwd {
                    break;
                }
                need_collapse = cell_fwd || any_empty_param_goto;
            }
        }
    }
    let dce_opts = crate::opt::dce::Options::with_policy(true, true, None);
    let mut dce = crate::profile::time("clean.dce", || {
        crate::opt::dce::run_scoped_with_workspace(
            &mut candidate,
            table,
            &dce_opts,
            scope,
            fresh_cache,
            &mut Vec::new(),
            dce_workspace,
        )
    });
    if sentinel_assert_origin.is_some_and(|sentinel| {
        candidate.blocks.iter().any(|block| {
            block
                .all_ops()
                .any(|op| matches!(op.kind, OpKind::Assert { .. }) && op.origin == sentinel)
        })
    }) {
        return Err(InlineDecline::TrackCallerUnavailable);
    }
    let unboxed_post = !candidate.cells.is_empty()
        && crate::profile::time("clean.unbox", || {
            partial_escape::unbox_cells(&mut candidate, table)
        });
    if dce.changed || unboxed_post {
        if unboxed_post {
            let dce_unbox = crate::profile::time("clean.dce", || {
                crate::opt::dce::run_scoped_with_workspace(
                    &mut candidate,
                    table,
                    &dce_opts,
                    scope,
                    fresh_cache,
                    &mut Vec::new(),
                    dce_workspace,
                )
            });
            dce.changed |= dce_unbox.changed;
        }
        let mut folded = false;
        let mut need_collapse = true;
        for _ in 0..4 {
            if need_collapse {
                crate::profile::time("clean.collapse", || collapse_forwarders(&mut candidate));
            }
            let cell_fwd = crate::profile::time("clean.fold_agg", || {
                forward_pure_aggregate_cells(&mut candidate, table)
            });
            let (field_fwd, any_empty_param_goto) = crate::profile::time("clean.fold_agg", || {
                fold_pure_aggregate_fields_inner(
                    &mut candidate,
                    table,
                    dce_workspace.agg_fold_scratch(),
                    false,
                )
            });
            if !cell_fwd && !field_fwd {
                break;
            }
            folded = true;
            need_collapse = cell_fwd || any_empty_param_goto;
        }
        if folded {
            let dce_fold = crate::profile::time("clean.dce", || {
                crate::opt::dce::run_scoped_with_workspace(
                    &mut candidate,
                    table,
                    &dce_opts,
                    scope,
                    fresh_cache,
                    &mut Vec::new(),
                    dce_workspace,
                )
            });
            dce.changed |= dce_fold.changed;
        }
    }
    let verified = crate::profile::time("clean.verify", || {
        candidate
            .into_verified_carriers_with_interns::<PreAbi>(interns, carriers)
            .map_err(|_| InlineDecline::CleanupInvalid)
    })?;
    Ok(CleanResult { verified, dce })
}

#[cfg(test)]
pub(super) fn clean_candidate(
    candidate: Func,
    interns: &Interns,
    carriers: CarrierPolicy,
    sentinel_assert_origin: Option<OriginId>,
) -> Result<VerifiedFunc<PreAbi>, InlineDecline> {
    let mut fresh_cache = FreshOwnedTypeCache::default();
    let mut dce_workspace = crate::opt::dce::DceWorkspace::default();
    clean_candidate_scoped(
        candidate,
        interns,
        carriers,
        sentinel_assert_origin,
        DceScope::default(),
        &mut fresh_cache,
        &mut dce_workspace,
    )
    .map(|res| res.verified)
}

/// Whether a `StandardOperation` is lowered inline at the call site without emitting a JS call.
pub(super) fn is_inline_lowered_std_op(op: crate::jir::semantic::StandardOperation) -> bool {
    use crate::jir::semantic::StandardOperation as Std;
    op.is_native_vec()
        || op.is_native_string()
        || op.is_fast_str_op()
        || op.is_str()
        || matches!(
            op,
            Std::StringAsStr
                | Std::VecAsSlice
                | Std::VecAsMutSlice
                | Std::VecLen
                | Std::VecIsEmpty
                | Std::VecClear
                | Std::VecTruncate
                | Std::VecRemove
                | Std::VecSwapRemove
                | Std::VecInsert
                | Std::VecSplitOff
                | Std::VecAppend
                | Std::VecExtendFromSlice
                | Std::VecClone
                | Std::SliceToVec
                | Std::StrFromUtf16
                | Std::StrFromUtf16Lossy
                | Std::StrEncodeUtf16
                | Std::EncodeUtf16Next
                | Std::EncodeUtf16SizeHint
                | Std::EncodeUtf16Count
                | Std::VecFromEncodeUtf16
                | Std::VecExtendEncodeUtf16
                | Std::StrReplace
                | Std::StrReplacen
                | Std::StrChars
                | Std::CharsNext
                | Std::CharsNextBack
                | Std::CharsCount
                | Std::CharsAsStr
                | Std::CharsSizeHint
                | Std::NativeRcDeref
                | Std::NativeRcClone
                | Std::NativeRcStrongCount
                | Std::NativeRcWeakCount
                | Std::NativeRcIsUnique
                | Std::NativeRcAsPtr
                | Std::NativeRcDowncastUnchecked
                | Std::NativeRcGetMutUnchecked
                | Std::NativeRcIncStrong
                | Std::NativeRcIntoRaw
                | Std::NativeRcFromRaw
                | Std::NativeWeakStrongCount
                | Std::NativeWeakWeakCount
                | Std::NativeWeakPtrEq
                | Std::NativeWeakAsPtr
                | Std::NativeWeakClone
                | Std::NativeWeakIntoRaw
                | Std::NativeWeakFromRaw
                | Std::RcDeref
                | Std::RcClone
                | Std::RcPtrEq
                | Std::RcSameAlloc
                | Std::RcStrongCount
                | Std::TypeIdEq
                | Std::TypeIdPartialEq
                | Std::TypeIdPartialNe
                | Std::RefCellRefDeref
                | Std::RefCellRefMutDeref
                | Std::RefCellRefMutDerefMut
        )
}

/// Whether a `StandardOperation` is both lowered inline at the call site and provably non-throwing.
pub(super) fn is_pure_inline_lowered_std_op(op: crate::jir::semantic::StandardOperation) -> bool {
    use crate::jir::semantic::StandardOperation as Std;
    op.is_fast_str_op()
        || matches!(
            op,
            Std::StringAsStr
                | Std::NativeStrAsStr
                | Std::NativeStrNew
                | Std::NativeStrFromStr
                | Std::NativeStrLen
                | Std::NativeStrCapacity
                | Std::NativeStrClear
                | Std::NativeStrPop
                | Std::NativeVecNew
                | Std::NativeVecCapacity
                | Std::NativeVecAsPtr
                | Std::NativeVecAsMutPtr
                | Std::NativeVecAsSlice
                | Std::NativeVecAsMutSlice
                | Std::VecAsSlice
                | Std::VecAsMutSlice
                | Std::VecLen
                | Std::VecIsEmpty
                | Std::StrLen
                | Std::StrIsCharBoundary
                | Std::StrEq
                | Std::StrCmp
                | Std::StrPartialCmp
                | Std::StrIsAscii
                | Std::SliceIsAscii
                | Std::NativeRcDeref
                | Std::NativeRcStrongCount
                | Std::NativeRcWeakCount
                | Std::NativeRcIsUnique
                | Std::NativeRcAsPtr
                | Std::NativeRcDowncastUnchecked
                | Std::NativeWeakStrongCount
                | Std::NativeWeakWeakCount
                | Std::NativeWeakPtrEq
                | Std::NativeWeakAsPtr
                | Std::RcDeref
                | Std::RcPtrEq
                | Std::RcSameAlloc
                | Std::RcStrongCount
                | Std::TypeIdEq
                | Std::TypeIdPartialEq
                | Std::TypeIdPartialNe
                | Std::RefCellRefDeref
                | Std::RefCellRefMutDeref
        )
}

fn is_non_leaf_call(op: &Op) -> bool {
    match &op.kind {
        OpKind::Call {
            semantic: CallSemantic::Standard(std_op),
            ..
        } => !is_inline_lowered_std_op(*std_op),
        OpKind::Call { .. } => true,
        OpKind::NativeRc(rc) => rc.may_unwind(),
        OpKind::NativeVec(nv) => {
            !is_inline_lowered_std_op(nv.action.std_op()) || nv.effects().calls_unknown()
        }
        OpKind::SoaVec(soa) => match soa.action.std_op() {
            Some(std_op) => !is_inline_lowered_std_op(std_op) || soa.effects().calls_unknown(),
            None => false,
        },
        _ => false,
    }
}

/// Total JIR op count across all basic blocks of `callee`.
#[inline]
pub(super) fn callee_total_ops(callee: &Func) -> usize {
    callee.blocks.iter().map(RBlock::op_count).sum()
}

/// Whether `callee` contains at least one natural or irreducible CFG cycle.
pub(super) fn callee_has_loop(callee: &Func) -> bool {
    callee.blocks.len() > 1 && !cfg_is_acyclic(&Cfg::of(callee))
}

/// Whether `callee` is a tiny acyclic helper/accessor or single-use wrapper (`<= 25` ops,
/// `<= 3` blocks) allowed into recursive callers without risking TurboFan frame bloat.
pub(super) fn callee_is_tiny_for_recursive_caller(callee: &Func) -> bool {
    !callee.blocks.is_empty()
        && callee.blocks.len() <= super::SPEED_RECURSIVE_TINY_BLOCKS
        && !callee_always_diverges(callee)
        && callee_total_ops(callee) <= super::SPEED_RECURSIVE_TINY_OPS
        && !callee_has_loop(callee)
}

/// Whether `callee` is a tiny single-caller helper (including a compact 1-loop element-drop
/// wrapper, `<= 25` ops, `<= 8` blocks) whose inlining into its sole caller turns mutual
/// recursion into direct self-recursion with zero duplication.
pub(super) fn callee_is_tiny_sole_mutual_helper(callee: &Func) -> bool {
    !callee.blocks.is_empty()
        && callee.blocks.len() <= 8
        && !callee_always_diverges(callee)
        && callee_total_ops(callee) <= super::SPEED_RECURSIVE_TINY_OPS
}

/// Whether `callee` is a post-representation `Vec<T, Global>` drop glue whose element type `T`
/// genuinely needs drop (excluding `Copy` elements such as `u16` or SoA structs) and whose body
/// no longer references raw allocator / `StdContainerDrop` / `TypedDealloc` / layout-size hooks.
pub(super) fn is_post_repr_dropping_elem_vec_drop_glue(
    callee_func: &Func,
    callee_interns: InternsView<'_>,
    vec_ty: TypeId,
) -> bool {
    let types = callee_interns.base_types();
    let Some(vec_desc) = types.get(vec_ty) else {
        return false;
    };
    if vec_desc.candidate() != mires_object::jir::types::RepresentationCandidate::Vec
        || vec_desc.allocator() != mires_object::jir::types::AllocatorIdentity::Global
    {
        return false;
    }
    let TypeKind::Adt { args, .. } = &vec_desc.kind else {
        return false;
    };
    let Some(&elem_ty) = args.first() else {
        return false;
    };
    if !types.get(elem_ty).is_some_and(|ed| ed.layout.needs_drop()) {
        return false;
    }
    !callee_func.blocks.iter().any(|b| {
        b.all_ops().any(|op| match &op.kind {
            OpKind::Call {
                callee, semantic, ..
            } => {
                is_direct_alloc_call(callee, callee_interns)
                    || matches!(
                        semantic,
                        CallSemantic::Standard(
                            crate::jir::semantic::StandardOperation::TypedAlloc
                                | crate::jir::semantic::StandardOperation::TypedRealloc
                                | crate::jir::semantic::StandardOperation::TypedDealloc
                                | crate::jir::semantic::StandardOperation::TypedDeallocRaw
                                | crate::jir::semantic::StandardOperation::VecDrop
                                | crate::jir::semantic::StandardOperation::BoxDrop
                        )
                    )
            }
            OpKind::Intrinsic { name, .. } => matches!(
                callee_interns.str(*name),
                Some("size_of_val" | "align_of_val" | "min_align_of_val")
            ),
            _ => false,
        })
    })
}

/// Whether `callee` is a compact acyclic leaf (`<= 25` ops, `<= 6` blocks, no hot calls, no
/// invokes) suitable for shared-site inlining under `ReleaseSpeed`.
pub(super) fn is_compact_acyclic_leaf(callee: &Func) -> bool {
    !callee.blocks.is_empty()
        && callee.blocks.len() <= 6
        && !callee.has_invoke()
        && !callee_always_diverges(callee)
        && callee_total_ops(callee) <= super::SPEED_RECURSIVE_TINY_OPS
        && !callee_has_loop(callee)
        && callee_is_inline_leaf(callee)
}

/// Whether `callee` is an acyclic, non-diverging function possessing at least one call-free fast
/// path from `ENTRY` to `RTerm::Return(_)` (all non-inline-std calls live on off-fast-path slow
/// branches, e.g. cached `OnceCell` lookup or dirty-flag check).
pub(super) fn callee_has_call_free_fast_path(callee: &Func) -> bool {
    if callee.blocks.is_empty() || callee_always_diverges(callee) || callee_has_loop(callee) {
        return false;
    }
    let mut visited = vec![false; callee.blocks.len()];
    let mut stack = vec![RBlockId(0)];
    visited[0] = true;
    while let Some(cur) = stack.pop() {
        let block = &callee.blocks[cur];
        if let RTerm::Invoke { unwind, .. } = &block.term {
            if !is_noop_rethrow_block(callee, unwind.block) {
                continue;
            }
        }
        if block.all_ops().any(is_non_leaf_call) {
            continue;
        }
        if matches!(block.term, RTerm::Return(_)) {
            return true;
        }
        for succ in block.term.successors() {
            let idx = succ.0 as usize;
            if idx < visited.len() && !visited[idx] {
                visited[idx] = true;
                stack.push(succ);
            }
        }
    }
    false
}

/// Whether `callee` has a fast early-exit path from a branching `ENTRY` block to `RTerm::Return(_)`
/// visiting at most `4` non-looping blocks with zero non-leaf calls and no non-noop `Invoke`s
/// (e.g., an entry `if x.is_none() { return true; }` guard bypassing an inner multi-loop scan).
pub(super) fn callee_has_entry_early_exit(callee: &Func) -> bool {
    if callee.blocks.len() < 2 || callee_always_diverges(callee) {
        return false;
    }
    let entry_succs: BTreeSet<RBlockId> = callee.blocks[RBlockId(0)]
        .term
        .successors()
        .into_iter()
        .collect();
    if entry_succs.len() < 2 {
        return false;
    }
    let looping = Cfg::of(callee).looping_blocks();
    if looping[0] {
        return false;
    }
    let mut visited = vec![false; callee.blocks.len()];
    let mut work: Vec<(RBlockId, u8)> = vec![(RBlockId(0), 1)];
    visited[0] = true;
    while let Some((cur, depth)) = work.pop() {
        let block = &callee.blocks[cur];
        if let RTerm::Invoke { unwind, .. } = &block.term {
            if !is_noop_rethrow_block(callee, unwind.block) {
                continue;
            }
        }
        if block.all_ops().any(is_non_leaf_call) {
            continue;
        }
        if matches!(block.term, RTerm::Return(_)) {
            return true;
        }
        if depth >= 4 {
            continue;
        }
        for succ in block.term.successors() {
            let idx = succ.0 as usize;
            if idx < visited.len() && !visited[idx] && !looping[idx] {
                visited[idx] = true;
                work.push((succ, depth + 1));
            }
        }
    }
    false
}

/// Whether `callee` is an acyclic, non-diverging helper containing a branch that has a compact
/// fast-exit path (`<= 8` blocks, no non-noop `Invoke`) from `ENTRY` to `RTerm::Return(_)`
/// containing either zero non-leaf calls (cache hit) or a single direct call (fast-path closure
/// invocation, e.g. `State::Detached => base(payload, ctx)`).
pub(super) fn callee_has_fast_exit_closure_path(callee: &Func) -> bool {
    if callee.blocks.len() < 2 || callee_always_diverges(callee) || callee_has_loop(callee) {
        return false;
    }
    let has_branch = callee.blocks.iter().any(|block| {
        let succs: BTreeSet<RBlockId> = block.term.successors().into_iter().collect();
        succs.len() >= 2
    });
    if !has_branch {
        return false;
    }
    // Track minimum non-leaf calls seen reaching each block (`u8::MAX` = unvisited).
    let mut best_calls = vec![u8::MAX; callee.blocks.len()];
    let mut work: Vec<(RBlockId, u8, u8)> = vec![(RBlockId(0), 1, 0)];
    while let Some((cur, depth, calls_before)) = work.pop() {
        let block = &callee.blocks[cur];
        if let RTerm::Invoke { unwind, .. } = &block.term {
            if !is_noop_rethrow_block(callee, unwind.block) {
                continue;
            }
        }
        let block_calls = block
            .all_ops()
            .filter(|op| is_non_leaf_call(op))
            .count()
            .min(2) as u8;
        let total_calls = calls_before.saturating_add(block_calls);
        if total_calls > 1 {
            continue;
        }
        let idx = cur.0 as usize;
        if total_calls >= best_calls[idx] {
            continue;
        }
        best_calls[idx] = total_calls;
        if matches!(block.term, RTerm::Return(_)) {
            return true;
        }
        if depth >= 8 {
            continue;
        }
        for succ in block.term.successors() {
            let s_idx = succ.0 as usize;
            if s_idx < best_calls.len() && total_calls < best_calls[s_idx] {
                work.push((succ, depth + 1, total_calls));
            }
        }
    }
    false
}

/// Whether `callee` takes either:
/// - a mutable reference (`&mut Struct` / `&mut Tuple`) to a non-ZST, non-union aggregate
///   parameter (such as `Iterator::next(&mut self)` or `Iterator::try_fold(&mut self, ...)`), OR
/// - a by-value indirect `Struct` / `Tuple` parameter (non-ZST, non-union, non-special-repr,
///   non-boundary) on a closure-taking or `#[inline]` helper (such as
///   `FlattenCompat::iter_try_fold(mut self, acc, fold)` or `Iterator::fold(self, init, f)`),
///
/// where inlining exposes partial escape analysis (PEA) scalarization of the iterator state.
pub(super) fn callee_has_mut_struct_param(callee: &Func, table: &TypeTable) -> bool {
    let allow_by_value_struct =
        callee.sig.abi.inline.wants_inline() || callee_takes_closure_param(callee, table);
    callee.sig.arguments.iter().any(|&arg_ty| {
        let peeled_arg = table.peeled(arg_ty);
        let Some(arg_desc) = table.get(peeled_arg) else {
            return false;
        };
        match &arg_desc.kind {
            TypeKind::Reference {
                pointee,
                mutable: true,
            } => {
                let peeled_pt = table.peeled(*pointee);
                if table.is_zst(peeled_pt) || table.crosses_transparent_union(peeled_pt) {
                    return false;
                }
                matches!(
                    table.get(peeled_pt).map(|d| &d.kind),
                    Some(
                        TypeKind::Adt {
                            kind: AdtKind::Struct { .. },
                            ..
                        } | TypeKind::Tuple(_)
                    )
                )
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            }
            | TypeKind::Tuple(_)
                if allow_by_value_struct =>
            {
                arg_desc.layout.is_sized()
                    && !arg_desc.layout.is_zst()
                    && arg_desc.js.is_indirect
                    && !table.crosses_transparent_union(peeled_arg)
                    && !arg_desc.candidate().is_special_repr()
                    && arg_desc.boundary_kind() == mires_object::jir::types::BoundaryKind::None
            }
            _ => false,
        }
    })
}

/// Whether `callee` returns a non-ZST, PEA-eligible aggregate (an indirect struct/tuple with
/// `1..=8` live fields, or a 2-variant enum whose live payload is an indirect struct/tuple — e.g.
/// iterator adapters such as `FlatMap`, `FilterMap`, `Map`, `Chain`, `Zip`, or `Option<Iter>`).
pub(super) fn callee_returns_pea_aggregate(callee: &Func, table: &TypeTable) -> bool {
    use mires_object::jir::types::BoundaryKind;

    let peeled = table.peeled(callee.sig.result);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || table.crosses_transparent_union(peeled)
        || desc.candidate().is_special_repr()
    {
        return false;
    }
    let boundary_ok = matches!(
        desc.boundary_kind(),
        BoundaryKind::None | BoundaryKind::Option
    );
    if !boundary_ok {
        return false;
    }
    match &desc.kind {
        TypeKind::Tuple(elems) if desc.js.is_indirect => {
            let live = elems.iter().filter(|&&t| !table.is_zst(t)).count();
            (1..=super::SPEED_REPR_SOLE_MAX_STRUCT_FIELDS).contains(&live)
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } if desc.js.is_indirect => {
            let live = fields.iter().filter(|f| !table.is_zst(f.ty)).count();
            (1..=super::SPEED_REPR_SOLE_MAX_STRUCT_FIELDS).contains(&live)
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if variants.len() <= 2 => variants.iter().any(|v| {
            let live_tys: Vec<TypeId> = v
                .fields
                .iter()
                .map(|f| f.ty)
                .filter(|&ty| !table.is_zst(ty))
                .collect();
            if !(1..=super::SPEED_REPR_SOLE_MAX_STRUCT_FIELDS).contains(&live_tys.len()) {
                return false;
            }
            desc.js.is_indirect
                || live_tys.iter().any(|&fty| {
                    let pf = table.peeled(fty);
                    table.get(pf).is_some_and(|fd| {
                        fd.js.is_indirect
                            && !fd.candidate().is_special_repr()
                            && matches!(
                                fd.kind,
                                TypeKind::Adt {
                                    kind: AdtKind::Struct { .. },
                                    ..
                                } | TypeKind::Tuple(_)
                            )
                    })
                })
        }),
        _ => false,
    }
}

/// Whether the return value of `site` flows (directly, through SSA forwarding/projections/
/// aggregates/block arguments, or through a local `Cell`) into at least one looping block of
/// `caller`, meaning inlining this constructor exposes its fields to loop-level PEA/DCE/GVN.
pub(super) fn site_result_consumed_in_loop(
    caller: &Func,
    site: &Site,
    looping: &IndexVec<RBlockId, bool>,
) -> bool {
    if !looping.iter().any(|&l| l) {
        return false;
    }
    let Some(res) = caller
        .blocks
        .get(site.block)
        .and_then(|b| b.op(site.op))
        .and_then(|op| op.result)
    else {
        return false;
    };
    let mut tracked_vals: BTreeSet<ValueId> = BTreeSet::from([res]);
    let mut tracked_cells: BTreeSet<crate::jir::repr::CellId> = BTreeSet::new();
    let mut ptr_to_cell: BTreeMap<ValueId, crate::jir::repr::CellId> = BTreeMap::new();
    for block in &caller.blocks {
        for op in block.all_ops() {
            if let Some(out) = op.result {
                if let OpKind::BorrowView {
                    root: crate::jir::repr::Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: crate::jir::repr::Root::Cell(c),
                    ..
                } = op.kind
                {
                    ptr_to_cell.insert(out, c);
                }
            }
        }
    }
    let mut changed = true;
    let mut rounds = 0usize;
    while changed && rounds < 16 {
        changed = false;
        rounds += 1;
        for (bid, block) in caller.blocks.iter_enumerated() {
            let in_loop = looping.get(bid).copied().unwrap_or(false);
            for op in block.all_ops() {
                let mut uses_tracked_val = false;
                op.kind.for_each_use(|v| {
                    if tracked_vals.contains(&v) {
                        uses_tracked_val = true;
                    }
                });
                let uses_tracked_cell = match &op.kind {
                    OpKind::CellLoad(c)
                    | OpKind::CellStore { cell: c, .. }
                    | OpKind::BorrowView {
                        root: crate::jir::repr::Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: crate::jir::repr::Root::Cell(c),
                        ..
                    } => tracked_cells.contains(c),
                    _ => false,
                };
                if in_loop && (uses_tracked_val || uses_tracked_cell) {
                    return true;
                }
                if uses_tracked_val {
                    if let OpKind::CellStore { cell, .. } = op.kind {
                        if tracked_cells.len() < 16 && tracked_cells.insert(cell) {
                            changed = true;
                        }
                    } else if let OpKind::StoreThrough { ptr, v } = op.kind {
                        if tracked_vals.contains(&v) {
                            if let Some(&cell) = ptr_to_cell.get(&ptr) {
                                if tracked_cells.len() < 16 && tracked_cells.insert(cell) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    if let Some(out) = op.result {
                        let propagates = matches!(
                            op.kind,
                            OpKind::Copy(_)
                                | OpKind::Move(_)
                                | OpKind::Field { .. }
                                | OpKind::Deref(_)
                                | OpKind::Aggregate { .. }
                                | OpKind::Cast { .. }
                                | OpKind::BorrowView { .. }
                                | OpKind::RawView { .. }
                                | OpKind::SetField { .. }
                        );
                        if propagates && tracked_vals.len() < 96 && tracked_vals.insert(out) {
                            changed = true;
                        }
                    }
                }
                if uses_tracked_cell {
                    if let Some(out) = op.result {
                        let propagates = matches!(
                            op.kind,
                            OpKind::CellLoad(_)
                                | OpKind::BorrowView { .. }
                                | OpKind::RawView { .. }
                        );
                        if propagates && tracked_vals.len() < 96 && tracked_vals.insert(out) {
                            changed = true;
                        }
                    }
                }
            }
            if in_loop {
                let mut term_uses_tracked = false;
                block.term.for_each_use(|v| {
                    if tracked_vals.contains(&v) {
                        term_uses_tracked = true;
                    }
                });
                if term_uses_tracked {
                    return true;
                }
            }
            for (target, args) in block.term.edges() {
                let target_in_loop = looping.get(target).copied().unwrap_or(false);
                let target_params = &caller.blocks[target].params;
                for (pos, &arg) in args.iter().enumerate() {
                    if tracked_vals.contains(&arg) {
                        if in_loop || target_in_loop {
                            return true;
                        }
                        if let Some(&param) = target_params.get(pos) {
                            if tracked_vals.len() < 96 && tracked_vals.insert(param) {
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

/// Whether `site` passes a compile-time constant non-negative integer argument `<= max_val`
/// (resolving through up to 4 `Copy`/`Move` hops), exposing zero-trip elimination and tiny-bound
/// loop specialization (e.g. `equal_same_length(a, b, 0/1/2)`).
pub(super) fn site_has_small_const_int_arg(
    caller: &Func,
    table: &TypeTable,
    site: &Site,
    max_val: u128,
) -> bool {
    let Some(op) = caller.blocks.get(site.block).and_then(|b| b.op(site.op)) else {
        return false;
    };
    let OpKind::Call { args, .. } = &op.kind else {
        return false;
    };
    if args.is_empty() {
        return false;
    }
    let mut def_of: BTreeMap<ValueId, &OpKind> = BTreeMap::new();
    for block in &caller.blocks {
        for bop in &block.plain_ops {
            if let Some(res) = bop.result {
                def_of.insert(res, &bop.kind);
            }
        }
    }
    args.iter().any(|&arg| {
        let mut cur = arg;
        for _ in 0..4 {
            match def_of.get(&cur).copied() {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => cur = *src,
                Some(OpKind::Const(ConstTree::Scalar { bits, width })) => {
                    let Some(ty) = caller.ty(cur) else {
                        return false;
                    };
                    let Some(TypeKind::Integer { signed, .. }) =
                        table.get(table.peeled(ty)).map(|d| &d.kind)
                    else {
                        return false;
                    };
                    let bit_width = u32::from(width.bytes()) * 8;
                    let mask = if bit_width >= 128 {
                        u128::MAX
                    } else {
                        (1u128 << bit_width) - 1
                    };
                    let masked = *bits & mask;
                    if *signed && bit_width > 0 && (masked >> (bit_width - 1)) != 0 {
                        return false;
                    }
                    return masked <= max_val;
                }
                _ => return false,
            }
        }
        false
    })
}

/// Whether `site` passes at least one constant or compile-time-foldable argument
/// (`Const` or `Aggregate`, resolving through up to 4 `Copy`/`Move`/`Cast`/`Discriminant` hops)
/// capable of folding branches or `Switch` arms inside a compact acyclic call-free-fast-path
/// callee (e.g. `atomic_load(ptr, Ordering::Relaxed)` or `slice::chunks_exact(slice, 4)`).
pub(super) fn site_has_const_or_foldable_arg(caller: &Func, site: &Site) -> bool {
    let Some(op) = caller.blocks.get(site.block).and_then(|b| b.op(site.op)) else {
        return false;
    };
    let OpKind::Call { args, .. } = &op.kind else {
        return false;
    };
    if args.is_empty() {
        return false;
    }
    let mut def_of: Vec<Option<&OpKind>> = vec![None; caller.values.len()];
    for block in &caller.blocks {
        for bop in &block.plain_ops {
            if let Some(res) = bop.result {
                if let Some(slot) = def_of.get_mut(res.0 as usize) {
                    *slot = Some(&bop.kind);
                }
            }
        }
    }
    args.iter().any(|&arg| {
        let mut cur = arg;
        for _ in 0..4 {
            match def_of.get(cur.0 as usize).copied().flatten() {
                Some(
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast { v: src, .. }
                    | OpKind::Discriminant(src),
                ) => cur = *src,
                Some(OpKind::Const(_) | OpKind::Aggregate { .. }) => return true,
                _ => return false,
            }
        }
        false
    })
}

fn is_closure_ty(mut ty: TypeId, table: &TypeTable) -> bool {
    for _ in 0..3 {
        let Some(desc) = table.get(table.peeled(ty)) else {
            break;
        };
        match &desc.kind {
            TypeKind::Closure { .. } => return true,
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                ty = *pointee;
            }
            _ => break,
        }
    }
    false
}

/// Whether `callee`'s first entry parameter is a Rust closure (by value, reference, or raw pointer).
pub(super) fn callee_is_closure(callee: &Func, table: &TypeTable) -> bool {
    let Some(&p0) = callee.blocks.first().and_then(|b| b.params.first()) else {
        return false;
    };
    is_closure_ty(callee.values[p0].ty, table)
}

/// Whether `callee` accepts a Rust closure (by value, reference, or raw pointer) in any non-`self`
/// entry parameter (`params[1..]`), e.g. `OnceCell::get_or_init(&self, f: F)`,
/// `Option::unwrap_or_else(self, f: F)`, or `Vec::retain(&mut self, f: F)`.
pub(super) fn callee_takes_closure_param(callee: &Func, table: &TypeTable) -> bool {
    callee.blocks.first().is_some_and(|b| {
        b.params
            .iter()
            .skip(1)
            .any(|&p| is_closure_ty(callee.values[p].ty, table))
    })
}

fn is_small_flat_fields_struct(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    if !desc.layout.is_sized() || desc.layout.is_zst() || desc.layout.needs_drop() {
        return false;
    }
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &desc.kind
    else {
        return false;
    };
    let mut live = 0usize;
    for field in fields {
        if table.is_zst(field.ty) {
            continue;
        }
        live += 1;
        if live > super::SPEED_REPR_SOLE_MAX_STRUCT_FIELDS {
            return false;
        }
        let field_ok = super::is_scalar_leaf_ty(table, field.ty)
            || table
                .get(table.peeled(field.ty))
                .is_some_and(|fd| match fd.kind {
                    TypeKind::Array { element, length } => {
                        (2..=4).contains(&length) && super::is_scalar_leaf_ty(table, element)
                    }
                    _ => false,
                });
        if !field_ok {
            return false;
        }
    }
    live >= 1
}

/// Whether `callee` is a small, acyclic, call-free leaf taking a `&mut SmallFlatStruct` parameter
/// (`1..=8` direct scalar or `[scalar; 2..=4]` fields, `!needs_drop`). Inlining such mutators
/// eliminates escaping `&mut parent.field` borrows and unlocks whole-program `FlatFieldsPlan`.
pub(super) fn is_small_flat_struct_mutator(callee: &Func, table: &TypeTable) -> bool {
    if callee.blocks.is_empty()
        || callee.blocks.len() > super::SPEED_FLAT_MUTATOR_MAX_BLOCKS
        || callee.has_invoke()
        || callee_always_diverges(callee)
        || callee_total_ops(callee) > super::SPEED_FLAT_MUTATOR_MAX_OPS
        || callee_has_loop(callee)
    {
        return false;
    }
    let has_mut_flat_struct_param = callee.sig.arguments.iter().any(|&arg_ty| {
        matches!(
            table.get(table.peeled(arg_ty)).map(|d| &d.kind),
            Some(TypeKind::Reference {
                pointee,
                mutable: true,
            }) if is_small_flat_fields_struct(table, *pointee)
        )
    });
    if !has_mut_flat_struct_param {
        return false;
    }
    callee.blocks.iter().all(|b| {
        matches!(b.term, RTerm::Unreachable)
            || b.all_ops().all(|op| {
                !is_non_leaf_call(op)
                    && !matches!(op.kind, OpKind::Host { .. })
                    && !matches!(
                        op.kind,
                        OpKind::Drop { glue, .. } if glue != DropGlue::None
                    )
            })
    })
}

/// Whether `callee_func` takes at least one reference or raw-pointer parameter to a non-ZST
/// pointee (whose inlining can elide per-call `{ $b, $o }` slot allocation / indirection).
pub(super) fn callee_has_ref_or_slot_param(callee_func: &Func, table: &TypeTable) -> bool {
    callee_func.sig.arguments.iter().any(|&arg_ty| {
        matches!(
            table.get(table.peeled(arg_ty)).map(|d| &d.kind),
            Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. })
                if !table.is_zst(*pointee)
        )
    })
}

/// Whether `callee_func` is a leaf body: no non-noop `Invoke` terminators, and any non-inline-std
/// calls sit strictly inside cold diverging paths (multi-block panic/abort paths) or a single
/// non-looping off-fast-path cold slow branch (e.g. `if count == 0 { drop_slow() }` where a
/// call-free fast path reaches `Return`).
pub(super) fn callee_is_inline_leaf(callee_func: &Func) -> bool {
    let mut any_non_unreach_call = false;
    for b in &callee_func.blocks {
        if let RTerm::Invoke { unwind, .. } = &b.term {
            if !is_noop_rethrow_block(callee_func, unwind.block) {
                return false;
            }
        }
        if !matches!(b.term, RTerm::Unreachable) && b.all_ops().any(is_non_leaf_call) {
            any_non_unreach_call = true;
        }
    }
    if !any_non_unreach_call {
        return true;
    }
    if callee_func.blocks.len() <= 1 {
        return false;
    }

    let cfg = Cfg::of(callee_func);
    let looping = IndexVec::from(cfg.looping_blocks());
    let cold_div = cold_diverging_blocks(callee_func, &looping);
    if cold_div[RBlockId(0)] {
        return false;
    }

    let mut call_blocks: Vec<RBlockId> = Vec::new();
    let mut total_non_div_calls = 0usize;
    for &bid in &cfg.doms.rpo {
        if cold_div[bid] {
            continue;
        }
        let calls = callee_func.blocks[bid]
            .all_ops()
            .filter(|op| is_non_leaf_call(op))
            .count();
        if calls > 0 {
            if bid == RBlockId(0) || looping[bid] {
                return false;
            }
            total_non_div_calls += calls;
            if total_non_div_calls > 2 {
                return false;
            }
            call_blocks.push(bid);
        }
    }
    if call_blocks.is_empty() {
        return true;
    }

    // Require a single off-fast-path slow branch (one call block dominates all others) so
    // multi-arm dispatch switches do not masquerade as leaves.
    let single_slow_branch = call_blocks
        .iter()
        .any(|&root| call_blocks.iter().all(|&b| cfg.doms.dominates(root, b)));
    if !single_slow_branch {
        return false;
    }

    // Confirm a call-free fast path reaches an `RTerm::Return(_)` from entry without entering any
    // non-diverging call block.
    let mut visited = vec![false; callee_func.blocks.len()];
    let mut stack = vec![RBlockId(0)];
    visited[0] = true;
    while let Some(cur) = stack.pop() {
        if matches!(callee_func.blocks[cur].term, RTerm::Return(_)) {
            return true;
        }
        for succ in callee_func.blocks[cur].term.successors() {
            let idx = succ.0 as usize;
            if idx < visited.len() && !visited[idx] && !call_blocks.contains(&succ) {
                visited[idx] = true;
                stack.push(succ);
            }
        }
    }
    false
}

/// Whether `callee_func`'s return type would flatten across primary + `$r1..` spill registers
/// (`&[T]`, `i64`/`u64`, 2–4 field struct/tuple, or 2-variant payload enum), making loop-nested
/// calls pay module-global spill writes/reads unless inlined.
pub(super) fn callee_has_flat_multi_return(callee_func: &Func, table: &TypeTable) -> bool {
    let peeled = table.peeled(callee_func.sig.result);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    if !desc.layout.is_sized() || desc.layout.is_zst() {
        return false;
    }
    match &desc.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => table
            .get(table.peeled(*pointee))
            .is_some_and(|pd| matches!(pd.kind, TypeKind::Slice(_))),
        TypeKind::Integer {
            width: IntWidth::W64,
            ..
        } => true,
        TypeKind::Tuple(elems) => {
            let non_zst = elems.iter().filter(|&&t| !table.is_zst(t)).count();
            (2..=4).contains(&non_zst)
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            let non_zst = fields.iter().filter(|f| !table.is_zst(f.ty)).count();
            (2..=4).contains(&non_zst)
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            variants.len() == 2
                && variants
                    .iter()
                    .any(|v| v.fields.iter().any(|f| !table.is_zst(f.ty)))
        }
        _ => false,
    }
}

/// Whether `callee_func` is a small acyclic non-diverging wrapper with at most one non-cold call
/// outside inline-lowered std ops (e.g. `Vec::as_slice` / `Option` accessor wrappers).
pub(super) fn callee_is_single_call_wrapper(callee_func: &Func) -> bool {
    let n = callee_func.blocks.len();
    if n == 0 || n > 6 {
        return false;
    }
    let mut has_return = false;
    let mut non_leaf_calls = 0usize;
    for b in &callee_func.blocks {
        if matches!(b.term, RTerm::Return(_)) {
            has_return = true;
        }
        if let RTerm::Invoke { unwind, .. } = &b.term {
            if !is_noop_rethrow_block(callee_func, unwind.block) {
                return false;
            }
        }
        if matches!(b.term, RTerm::Unreachable) {
            continue;
        }
        for op in b.all_ops() {
            if let OpKind::Call { semantic, .. } = &op.kind {
                let inline_std = matches!(
                    semantic,
                    CallSemantic::Standard(std_op) if is_inline_lowered_std_op(*std_op)
                );
                if !inline_std {
                    non_leaf_calls += 1;
                    if non_leaf_calls > 1 {
                        return false;
                    }
                }
            }
        }
    }
    if !has_return {
        return false;
    }
    // Check CFG acyclicity on <= 6 blocks with a stack-allocated 3-color iterative DFS.
    let mut color = [0u8; 6];
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(n * 2);
    stack.push((0, false));
    while let Some((u, exit)) = stack.pop() {
        if exit {
            color[u] = 2;
            continue;
        }
        if color[u] == 2 {
            continue;
        }
        if color[u] == 1 {
            return false;
        }
        color[u] = 1;
        stack.push((u, true));
        let mut has_cycle = false;
        callee_func.blocks[RBlockId(u as u32)]
            .term
            .for_each_target(|t| {
                let v = t.block.0 as usize;
                if v < n {
                    if color[v] == 1 {
                        has_cycle = true;
                    } else if color[v] == 0 {
                        stack.push((v, false));
                    }
                }
            });
        if has_cycle {
            return false;
        }
    }
    true
}

/// Whether `func` is a trivial single-block pure scalar/field wrapper (`<= 4` pure ops, no calls,
/// no invokes, no aggregates, no asserts) whose inlining reduces to inline JS operators or field reads.
pub(super) fn trivial_pure_leaf(func: &Func) -> bool {
    if func.blocks.len() != 1 || func.has_invoke() {
        return false;
    }
    let block = &func.blocks[RBlockId(0)];
    if block.plain_ops.len() > 4 || !matches!(block.term, RTerm::Return(_)) {
        return false;
    }
    block.plain_ops.iter().all(|op| {
        matches!(
            op.kind,
            OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Const(ConstTree::Unit | ConstTree::Scalar { .. })
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Deref(_)
                | OpKind::Field { .. }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
        )
    })
}

/// Straight-line pure call-free leaf (acyclic `Goto` chain of <= 4 blocks, <= 16 total ops) that
/// constructs at least one known enum variant (e.g. `Iterator::size_hint` returning
/// `(len, Some(len))`). Under `ReleaseSize`, probing such leaves lets callers fold known
/// discriminants and prune dead error/panic branches while still requiring strict `net <= 0`
/// size reduction in `CostModel`.
pub(super) fn pure_known_variant_leaf(func: &Func, interns: InternsView<'_>) -> bool {
    if func.blocks.is_empty() || func.blocks.len() > 4 || func.has_invoke() {
        return false;
    }
    let table = interns.base_types();
    let mut visited = [false; 4];
    let mut cur = RBlockId(0);
    let mut total_ops = 0usize;
    let mut has_known_variant = false;
    loop {
        let idx = cur.0 as usize;
        if idx >= func.blocks.len() || visited[idx] {
            return false;
        }
        visited[idx] = true;
        let block = &func.blocks[cur];
        total_ops += block.plain_ops.len();
        if total_ops > 16 {
            return false;
        }
        for op in &block.plain_ops {
            match &op.kind {
                OpKind::Aggregate { ty, .. } => {
                    if matches!(
                        table.get(table.peeled(*ty)).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Enum { .. },
                            ..
                        })
                    ) {
                        has_known_variant = true;
                    }
                }
                OpKind::Intrinsic { name, .. }
                    if matches!(
                        interns.str(*name).unwrap_or(""),
                        "unchecked_sub"
                            | "unchecked_add"
                            | "unchecked_mul"
                            | "wrapping_sub"
                            | "wrapping_add"
                            | "wrapping_mul"
                            | "saturating_sub"
                            | "saturating_add"
                            | "ptr_metadata"
                            | "assume"
                            | "ub_checks"
                            | "likely"
                            | "unlikely"
                            | "select_unpredictable"
                    ) => {}
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Const(ConstTree::Unit | ConstTree::Scalar { .. })
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Discriminant(_)
                | OpKind::BorrowView { mutable: false, .. }
                | OpKind::RawView { mutable: false, .. }
                | OpKind::Deref(_)
                | OpKind::Field { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                _ => return false,
            }
        }
        match &block.term {
            RTerm::Return(Some(_)) => return has_known_variant,
            RTerm::Goto(target) => cur = target.block,
            _ => return false,
        }
    }
}

/// Returns the number of fields if `ty` is `&Location` (`file: &str | NonNull<str>, line: u32, col: u32, ZST...`).
pub(super) fn location_param_fields(table: &TypeTable, ty: TypeId) -> Option<usize> {
    let TypeKind::Reference { pointee, .. } = table.get(table.peeled(ty))?.kind else {
        return None;
    };
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &table.get(table.peeled(pointee))?.kind
    else {
        return None;
    };
    if fields.len() < 3 {
        return None;
    }
    let file_pointee = table.pointee(fields[FieldIdx(0)].ty)?;
    if !matches!(table.get(table.peeled(file_pointee))?.kind, TypeKind::Str) {
        return None;
    }
    for field in &fields.as_slice()[1..3] {
        if table.int_info(field.ty) != Some((false, 32)) {
            return None;
        }
    }
    for field in &fields.as_slice()[3..] {
        if !table.is_zst(field.ty) {
            return None;
        }
    }
    Some(fields.len())
}

pub(super) fn bind_caller_location_param(
    callee: &mut Func,
    site_fact: SourceFactId,
    interns: &Interns,
    origin: OriginId,
) -> Result<(), InlineDecline> {
    let Some(&last_param) = callee.params().last() else {
        return Err(InlineDecline::TrackCallerUnavailable);
    };
    let last_def = callee.values[last_param];
    let Some(field_count) = location_param_fields(&interns.types, last_def.ty) else {
        return Err(InlineDecline::TrackCallerUnavailable);
    };
    let Some(fact) = interns.source_fact(site_fact) else {
        return Err(InlineDecline::TrackCallerUnavailable);
    };
    let mut fields = Vec::with_capacity(field_count);
    fields.push(ConstTree::Str(fact.file));
    fields.push(ConstTree::Scalar {
        bits: u128::from(fact.line),
        width: IntWidth::W32,
    });
    fields.push(ConstTree::Scalar {
        bits: u128::from(fact.col + 1),
        width: IntWidth::W32,
    });
    fields.resize_with(field_count, || ConstTree::Unit);
    let tree = ConstTree::Reference(Box::new(ConstTree::Aggregate(fields)));
    let const_val = callee.push_value(last_def.ty, last_def.carrier, last_def.origin);
    for block in &mut callee.blocks {
        block.visit_values_mut(|v| {
            if *v == last_param {
                *v = const_val;
            }
        });
    }
    if let Some(entry) = callee.blocks.first_mut() {
        entry.plain_ops.insert(
            0,
            Op {
                result: Some(const_val),
                origin,
                kind: OpKind::Const(tree),
            },
        );
    }
    Ok(())
}

/// Which eligibility criterion admitted an inline site: the in-loop virtualizable shape may pay
/// for growth (which partial escape analysis recoups), while size-based criteria may not.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Criterion {
    SmallCallee,
    SoleCaller,
    LoopVirtualizable,
    InlineHint,
}

pub(super) fn is_noop_rethrow_block(callee: &Func, mut blk_id: RBlockId) -> bool {
    for _ in 0..4 {
        let Some(ub) = callee.blocks.get(blk_id) else {
            return false;
        };
        let ops_noop = ub.all_ops().all(|op| {
            matches!(
                op.kind,
                OpKind::Drop {
                    glue: crate::jir::semantic::DropGlue::None,
                    ..
                } | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::CellLoad(_)
                    | OpKind::Const(_)
                    | OpKind::Field { .. }
                    | OpKind::Cast { .. }
            )
        });
        if !ops_noop {
            return false;
        }
        match &ub.term {
            RTerm::Throw(None) => return true,
            RTerm::Goto(target) if target.block != blk_id => blk_id = target.block,
            _ => return false,
        }
    }
    false
}

/// True when every `Invoke`/`Throw` inside `callee` unwinds only through a no-op cleanup pad
/// (`DropGlue::None` + `Throw(None)`), so splicing can safely redirect unwind edges to the caller
/// (at an `Invoke` site) or strip them to `Goto(normal)` (at a non-`Invoke` site).
pub(super) fn callee_has_only_noop_invokes(callee: &Func) -> bool {
    callee
        .blocks
        .iter_enumerated()
        .all(|(block_id, b)| match &b.term {
            RTerm::Throw(Some(_)) => false,
            RTerm::Throw(None) => {
                block_id != RBlockId(0) && is_noop_rethrow_block(callee, block_id)
            }
            RTerm::Invoke { unwind, .. } => is_noop_rethrow_block(callee, unwind.block),
            _ => true,
        })
}

/// Whether `op` is a pure, non-throwing host marker intrinsic (with empty `helpers`) that lowers
/// inline and should not count against [`callee_invoke_safe`]'s single-call budget.
fn is_pure_nonthrowing_host_call(op: &Op, interns: InternsView<'_>) -> bool {
    let OpKind::Call {
        semantic:
            CallSemantic::Host(HostPayload::Marker {
                section, helpers, ..
            }),
        ..
    } = &op.kind
    else {
        return false;
    };
    if !helpers.is_empty() {
        return false;
    }
    interns
        .str(*section)
        .and_then(HostIntrinsic::from_section)
        .is_some_and(|intrinsic| {
            matches!(
                intrinsic,
                HostIntrinsic::Undefined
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
                    | HostIntrinsic::IsInteger
                    | HostIntrinsic::Erase
                    | HostIntrinsic::ObjLit
                    | HostIntrinsic::ArrLit
                    | HostIntrinsic::SlotGet
                    | HostIntrinsic::SlotSet
                    | HostIntrinsic::RawToJs
                    | HostIntrinsic::RawFromJs
                    | HostIntrinsic::OpaqueToJs
                    | HostIntrinsic::OpaqueFromJs
                    | HostIntrinsic::Init
            )
        })
}

/// Whether `callee` can be safely spliced at an `RTerm::Invoke` call site: no `Assert`, `Zombie`,
/// value-throwing `Throw(Some(_))`, or non-trivial `Drop`/`Host` outside cold diverging blocks;
/// at most one non-cold `Call` (so splicing 1 `Invoke` yields at most 1 non-cold `Invoke`, e.g.
/// `Option::get_or_insert_with` / `Option::map` / `Option::and_then`), and any inner `Invoke`
/// unwinds only through a no-op cleanup pad (`DropGlue::None` + `Throw(None)`) that can redirect
/// straight to the caller's unwind edge.
pub(super) fn callee_invoke_safe<'a>(callee: &Func, interns: impl Into<InternsView<'a>>) -> bool {
    let interns = interns.into();
    if !callee_has_only_noop_invokes(callee) {
        return false;
    }
    let mut non_cold_calls = 0usize;
    for b in &callee.blocks {
        let cold_diverging = matches!(b.term, RTerm::Unreachable);
        for op in b.all_ops() {
            let ok = match &op.kind {
                OpKind::Assert { .. } => false,
                // A checked native map op cannot itself carry an Invoke edge. Keep its
                // enclosing call so a capacity panic still reaches the caller's cleanup.
                OpKind::NativeMap(map) => !map.may_panic(),
                // NativeRc ops cannot carry an Invoke edge; fail closed if unwinding or aborting.
                OpKind::NativeRc(rc) => !rc.may_panic_or_abort(),
                OpKind::NativeVec(nv) => {
                    if !nv.may_unwind() || cold_diverging {
                        true
                    } else {
                        non_cold_calls += 1;
                        non_cold_calls <= 1
                    }
                }
                OpKind::SoaVec(soa) => {
                    if !soa.may_unwind() || cold_diverging {
                        true
                    } else {
                        non_cold_calls += 1;
                        non_cold_calls <= 1
                    }
                }
                OpKind::Drop {
                    glue: crate::jir::semantic::DropGlue::None,
                    ..
                } => true,
                OpKind::Drop { .. } | OpKind::Host { .. } => cold_diverging,
                OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } if is_pure_inline_lowered_std_op(*std_op) => true,
                OpKind::Call { .. } if is_pure_nonthrowing_host_call(op, interns) => true,
                OpKind::Call { .. } => {
                    if cold_diverging {
                        true
                    } else {
                        non_cold_calls += 1;
                        non_cold_calls <= 1
                    }
                }
                OpKind::Intrinsic { name, .. } => {
                    cold_diverging
                        || matches!(
                            interns.str(*name).unwrap_or(""),
                            "compare_bytes"
                                | "three_way_compare"
                                | "copy_nonoverlapping"
                                | "copy"
                                | "write_bytes"
                                | "raw_eq"
                                | "ptr_metadata"
                                | "offset"
                                | "arith_offset"
                                | "slice_get_unchecked"
                                | "read_via_copy"
                                | "transmute"
                                | "transmute_unchecked"
                                | "cttz"
                                | "cttz_nonzero"
                                | "ctlz"
                                | "ctlz_nonzero"
                                | "ctpop"
                                | "bswap"
                                | "bitreverse"
                                | "rotate_left"
                                | "rotate_right"
                                | "likely"
                                | "unlikely"
                                | "select_unpredictable"
                                | "wrapping_add"
                                | "wrapping_sub"
                                | "wrapping_mul"
                                | "saturating_add"
                                | "saturating_sub"
                                | "integer_min"
                                | "integer_max"
                                | "add_with_overflow"
                                | "sub_with_overflow"
                                | "mul_with_overflow"
                                | "unchecked_add"
                                | "unchecked_sub"
                                | "unchecked_mul"
                                | "black_box"
                                | "size_of_val"
                                | "align_of_val"
                        )
                }
                _ => true,
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

pub(super) fn directly_calls_self<'a>(
    func: &Func,
    interns: impl Into<InternsView<'a>>,
    self_name: &JsName,
) -> bool {
    let interns = interns.into();
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } if interns.str(*link_name) == Some(self_name.as_str())
            )
        })
    })
}

/// Whether `callee`'s implicit trailing `Location` parameter has zero uses in its body.
pub(super) fn unused_caller_location(callee: &Func) -> bool {
    let Some(&last_param) = callee.params().last() else {
        return false;
    };
    !callee.blocks.iter().any(|block| {
        let mut used = false;
        for op in block.all_ops() {
            op.kind.for_each_use(|v| {
                if v == last_param {
                    used = true;
                }
            });
            if used {
                return true;
            }
        }
        block.term.for_each_use(|v| {
            if v == last_param {
                used = true;
            }
        });
        used
    })
}

/// Strips the dead trailing `Location` parameter from an imported `#[track_caller]` callee before splicing.
pub(super) fn strip_unused_last_param(callee: &mut Func) {
    let Some(removed) = callee.params_mut().pop() else {
        return;
    };
    callee.sig.abi.parameters = callee.sig.abi.parameters.saturating_sub(1);
    callee.sig.abi.caller_location = false;
    let mut values = std::mem::take(&mut callee.values).into_vec();
    values.remove(removed.0 as usize);
    callee.values = values.into();
    let remap_val = |v: ValueId| {
        if v.0 > removed.0 {
            ValueId(v.0 - 1)
        } else {
            v
        }
    };
    for block in &mut callee.blocks {
        for p in &mut block.params {
            *p = remap_val(*p);
        }
        for mut op in block.all_ops_mut() {
            if let Some(res) = op.result_mut() {
                *res = remap_val(*res);
            }
            op.visit_values_mut(|v| *v = remap_val(*v));
        }
        block.term.visit_values_mut(|v| *v = remap_val(*v));
    }
}

/// Whether `(op, first_arg_ty)` is a `u16` slice/`Vec<u16>` standard operation kept intact through
/// post-repr inlining so Stage B1 `Utf16StrPlan` can inspect and directly lower it.
pub(super) fn is_u16_utf16_str_op_site(
    interns: &Interns,
    op: crate::jir::semantic::StandardOperation,
    first_arg_ty: Option<TypeId>,
) -> bool {
    use crate::jir::semantic::StandardOperation as Std;
    use mires_object::jir::types::{IntWidth, TypeKind};
    let table = &interns.types;
    let is_u16 = |ty: TypeId| {
        matches!(
            table.get(table.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Integer {
                signed: false,
                width: IntWidth::W16
            })
        )
    };
    let is_u16_slice_ref = |ty: TypeId| {
        table.pointee(ty).is_some_and(|p| {
            matches!(
                table.get(table.peeled(p)).map(|d| &d.kind),
                Some(TypeKind::Slice(elem)) if is_u16(*elem)
            )
        })
    };
    let is_u16_vec_ref = |ty: TypeId| {
        table
            .pointee(ty)
            .and_then(|v| crate::analysis::heap::global_vec_elem_ty(table, v))
            .is_some_and(is_u16)
    };
    match op {
        Std::SliceStartsWithU16 | Std::SliceEndsWithU16 | Std::SliceEqU16 | Std::SliceCmpU16 => {
            true
        }
        Std::SliceReverse | Std::SliceToVec => first_arg_ty.is_some_and(is_u16_slice_ref),
        Std::VecTruncate
        | Std::VecClear
        | Std::VecExtendFromSlice
        | Std::VecExtendFromVec
        | Std::VecClone => first_arg_ty.is_some_and(is_u16_vec_ref),
        _ => false,
    }
}

/// Whether `recv_ty` (`&mut Vec<T, Global>`) has a `Copy` primitive element whose `Vec::resize`
/// is intercepted directly by `call/native_vec.rs` (`grow-once + .fill()`).
pub(super) fn is_ta_vec_resize_receiver(interns: &Interns, recv_ty: TypeId) -> bool {
    let table = &interns.types;
    let Some(vec_ty) = table.pointee(recv_ty) else {
        return false;
    };
    let Some(elem_ty) = crate::analysis::heap::global_vec_elem_ty(table, vec_ty) else {
        return false;
    };
    if crate::analysis::heap::native_vec_ta_kind(table, interns, elem_ty).is_some() {
        return true;
    }
    let Some(desc) = table.get(elem_ty) else {
        return false;
    };
    if desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.js.is_indirect
        || desc.js.needs_clone
    {
        return false;
    }
    let peeled = table.peeled(elem_ty);
    let Some(pdesc) = table.get(peeled) else {
        return false;
    };
    table.is_primitive_enum(peeled)
        || matches!(
            table.enum_repr(peeled),
            Some(mires_object::jir::types::EnumRepr::Specialized(
                mires_object::jir::types::SpecializedEnumRepr::ZeroNicheU32 { .. }
                    | mires_object::jir::types::SpecializedEnumRepr::TaggedInt(_)
            ))
        )
        || matches!(
            pdesc.kind,
            TypeKind::Bool | TypeKind::Char | TypeKind::Float(_) | TypeKind::Integer { .. }
        )
}

/// Whether `elem_ty` is an element type whose `Vec::clone` / `Vec::extend_from_slice` /
/// `[T]::to_vec` is natively intercepted by `lower/js/call/native_vec.rs::classify_fast_vec_clone_elem`
/// (trivial-copy primitive, direct `Rc`/`Arc`, transparent single-non-ZST-field struct newtypes
/// wrapping those, or `NullNiche` `Option<Rc/Arc>` / `Option<TransparentWrapper(Rc/Arc)>`).
///
/// If a transparent wrapper lacks a verified `PureTransparentClone` proof in Phase C,
/// `lower_native_vec_method_call` falls back cleanly to calling the Rust body.
fn is_fast_clone_native_vec_elem(
    table: &crate::jir::types::TypeTable,
    interns: &Interns,
    elem_ty: TypeId,
) -> bool {
    use mires_object::jir::types::{
        AdtKind, BoundaryKind, EnumRepr, RepresentationCandidate, SpecializedEnumRepr,
    };
    let peel_transparent_struct = |mut ty: TypeId| -> TypeId {
        for _ in 0..4 {
            let Some(desc) = table.get(ty) else {
                break;
            };
            if desc.js.is_indirect
                || desc.js.crosses_transparent_union
                || desc.layout.is_zst()
                || matches!(
                    desc.candidate(),
                    RepresentationCandidate::Rc | RepresentationCandidate::Arc
                )
            {
                break;
            }
            if !matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Struct { .. },
                    ..
                }
            ) {
                break;
            }
            let Some(tr) = desc.js.transparent else {
                break;
            };
            if tr.ty == ty {
                break;
            }
            ty = tr.ty;
        }
        ty
    };
    if crate::analysis::heap::is_trivial_copy_primitive_vec_elem(table, interns, elem_ty) {
        return true;
    }
    let peeled_elem = peel_transparent_struct(elem_ty);
    if table.is_indirect(elem_ty) {
        return false;
    }
    let is_direct_rc_or_arc = |ty: TypeId| {
        !table.is_indirect(ty)
            && table.get(ty).is_some_and(|d| {
                matches!(
                    d.candidate(),
                    RepresentationCandidate::Rc | RepresentationCandidate::Arc
                )
            })
    };
    if is_direct_rc_or_arc(peeled_elem) {
        return true;
    }
    let Some(desc) = table.get(elem_ty) else {
        return false;
    };
    if desc.boundary_kind() != BoundaryKind::Option {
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
    } = &desc.kind
    else {
        return false;
    };
    let (Some(none_v), Some(some_v)) = (variants.get(none_variant), variants.get(some_variant))
    else {
        return false;
    };
    if !none_v.fields.is_empty() || some_v.fields.len() != 1 {
        return false;
    }
    some_v
        .fields
        .iter()
        .next()
        .is_some_and(|f| is_direct_rc_or_arc(peel_transparent_struct(f.ty)))
}

/// Whether `(op, arg_tys, ret_ty)` matches one of the 9 `Vec<T, Global>` / `[T]::to_vec` methods
/// directly intercepted by `lower/js/call/native_vec.rs::lower_native_vec_method_call`.
///
/// Keeping these sites intact across Phase O prevents splicing `alloc::vec::Vec` fallback bodies
/// (`as_mut_ptr` / `set_len` / `ptr::copy`) that would disqualify `packed_arr_vec_types` and
/// `smi_arr_vec_types` during post-O `HeapPlan` refresh, while declining to protect sites that
/// actually fall back to Rust (custom allocators, non-std-container `needs_drop` `VecInsert`, or
/// non-fast-clone `VecClone` / `SliceToVec` / `VecExtendFromSlice`).
pub(super) fn is_intercepted_native_vec_method_site(
    interns: &Interns,
    op: crate::jir::semantic::StandardOperation,
    arg_tys: &[TypeId],
    ret_ty: Option<TypeId>,
) -> bool {
    use crate::jir::semantic::StandardOperation as Std;
    let table = &interns.types;
    let global_vec_elem = |arg_ty: TypeId| {
        table
            .pointee(arg_ty)
            .and_then(|v| crate::analysis::heap::global_vec_elem_ty(table, v))
    };
    let slice_elem_of = |arg_ty: TypeId| {
        let pt = table.peeled(table.pointee(arg_ty)?);
        match table.get(pt).map(|d| &d.kind) {
            Some(TypeKind::Slice(elem)) => Some(*elem),
            _ => None,
        }
    };
    match op {
        Std::VecClear => arg_tys.len() == 1 && global_vec_elem(arg_tys[0]).is_some(),
        Std::VecTruncate => arg_tys.len() == 2 && global_vec_elem(arg_tys[0]).is_some(),
        Std::VecInsert => {
            arg_tys.len() == 3
                && global_vec_elem(arg_tys[0]).is_some_and(|elem_ty| {
                    !crate::analysis::heap::ty_effectively_needs_drop(table, elem_ty, true, true)
                        || crate::analysis::heap::ty_drop_is_std_container_only(
                            table, elem_ty, true,
                        )
                })
        }
        Std::VecRemove | Std::VecSwapRemove | Std::VecSplitOff => {
            arg_tys.len() == 2 && global_vec_elem(arg_tys[0]).is_some()
        }
        Std::VecAppend => {
            arg_tys.len() == 2
                && global_vec_elem(arg_tys[0]).is_some()
                && global_vec_elem(arg_tys[1]).is_some()
        }
        Std::VecExtendFromSlice => {
            if arg_tys.len() != 2 {
                return false;
            }
            let Some(elem_ty) = global_vec_elem(arg_tys[0]) else {
                return false;
            };
            is_fast_clone_native_vec_elem(table, interns, elem_ty)
                && slice_elem_of(arg_tys[1])
                    .is_some_and(|s_elem| table.peeled(s_elem) == table.peeled(elem_ty))
        }
        Std::VecClone => {
            arg_tys.len() == 1
                && global_vec_elem(arg_tys[0])
                    .is_some_and(|elem_ty| is_fast_clone_native_vec_elem(table, interns, elem_ty))
        }
        Std::SliceToVec => {
            if arg_tys.len() != 1 {
                return false;
            }
            let Some(s_elem) = slice_elem_of(arg_tys[0]) else {
                return false;
            };
            if !is_fast_clone_native_vec_elem(table, interns, s_elem) {
                return false;
            }
            ret_ty.is_none_or(|rty| {
                crate::analysis::heap::global_vec_elem_ty(table, rty)
                    .is_some_and(|elem_ty| table.peeled(elem_ty) == table.peeled(s_elem))
            })
        }
        Std::VecFromElem => {
            arg_tys.len() == 2
                && ret_ty.is_some_and(|rty| {
                    crate::analysis::heap::global_vec_elem_ty(table, rty).is_some()
                })
        }
        Std::VecResize => arg_tys.len() == 3 && global_vec_elem(arg_tys[0]).is_some(),
        _ => false,
    }
}

/// Call-site wrapper over [`is_intercepted_native_vec_method_site`] resolving argument and optional
/// result types from `func`.
pub(super) fn is_intercepted_native_vec_method_call(
    interns: &Interns,
    op: crate::jir::semantic::StandardOperation,
    func: &Func,
    args: &[ValueId],
    result: Option<ValueId>,
) -> bool {
    if args.len() > 3 {
        return false;
    }
    let mut arg_tys = [TypeId(0); 3];
    for (dst, &arg) in arg_tys.iter_mut().zip(args) {
        let Some(ty) = func.ty(arg) else {
            return false;
        };
        *dst = ty;
    }
    let ret_ty = result.and_then(|r| func.ty(r));
    is_intercepted_native_vec_method_site(interns, op, &arg_tys[..args.len()], ret_ty)
}

pub(super) fn has_16_hex_hash_or_clone(s: &str) -> bool {
    if s.len() < 16 || !s.as_bytes()[..16].iter().all(u8::is_ascii_hexdigit) {
        return false;
    }
    let tail = &s[16..];
    tail.is_empty()
        || tail == "$fstr"
        || tail
            .strip_prefix("$n")
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

pub(super) fn is_impl_method_tail(rest: &str, suffix: &str) -> bool {
    if let Some(hash) = rest.strip_prefix(suffix) {
        return has_16_hex_hash_or_clone(hash);
    }
    let Some((digits, hash)) = rest.split_once(suffix) else {
        return false;
    };
    let Some(digits) = digits.strip_suffix('_') else {
        return false;
    };
    !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && has_16_hex_hash_or_clone(hash)
}

/// Returns `true` when `callee_func` performs a distinct-size multi-byte `PtrToPtr` cast between
/// non-array pointees and its interns reference `core/src/slice/mod.rs` (e.g. a helper into which
/// `rustc` MIR-inlined `core::slice::align_to`). Under `OriginPolicy::None`, inlining such a
/// callee into a caller would lose the callee's S5 origin mapping needed by `cast_aggregate.rs`.
pub(super) fn has_origin_sensitive_slice_align_cast(
    callee_func: &Func,
    callee_interns: InternsView<'_>,
) -> bool {
    let base_types = callee_interns.base_types();
    let has_cast = callee_func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            let OpKind::Cast {
                kind: CastKind::PtrToPtr,
                from,
                to,
                ..
            } = op.kind
            else {
                return false;
            };
            let (Some(from_pt), Some(to_pt)) = (base_types.pointee(from), base_types.pointee(to))
            else {
                return false;
            };
            let (Some(from_desc), Some(to_desc)) = (base_types.get(from_pt), base_types.get(to_pt))
            else {
                return false;
            };
            let (Some(from_sz), Some(to_sz)) = (from_desc.layout.size(), to_desc.layout.size())
            else {
                return false;
            };
            from_sz > 1
                && to_sz > 1
                && from_sz != to_sz
                && !matches!(from_desc.kind, TypeKind::Array { .. })
                && !matches!(to_desc.kind, TypeKind::Array { .. })
        })
    });
    if !has_cast {
        return false;
    }
    let base_interns = callee_interns.base_interns();
    base_interns.source_facts.iter().any(|fact| {
        base_interns
            .str(fact.file)
            .is_some_and(|file| file.ends_with("core/src/slice/mod.rs"))
    })
}

/// Whether `standard` identifies a `core` slice/pointer operation directly lowered by
/// `lower/js/call/slice_ops.rs` (`SliceReverse`, `SliceRevSwap`, `SliceSwap`,
/// `PtrSwapNonOverlapping`, or non-`u8` primitive `SliceCmp`/`SliceCmpU16`) that must stay intact
/// as a call boundary.
pub(super) fn is_protected_core_slice_standard_op(
    callee_func: &Func,
    table: &TypeTable,
    standard: Option<crate::jir::semantic::StandardOperation>,
) -> bool {
    use crate::jir::semantic::StandardOperation as Std;
    if callee_func.sig.abi.caller_location {
        return false;
    }
    match standard {
        Some(
            Std::SliceReverse | Std::SliceRevSwap | Std::SliceSwap | Std::PtrSwapNonOverlapping,
        ) => true,
        Some(Std::SliceCmp | Std::SliceCmpU16) => {
            is_protected_primitive_slice_cmp(callee_func, table)
        }
        _ => false,
    }
}

pub(super) fn is_core_encode_utf8_const_link_name(name: &str) -> bool {
    for prefix in [
        "core$char$methods$encode_utf8_raw$h",
        "core$char$encode_utf8_raw$h",
        "core$char$methods$encode_utf8$h",
    ] {
        if name
            .strip_prefix(prefix)
            .is_some_and(has_16_hex_hash_or_clone)
        {
            return true;
        }
    }
    name.strip_prefix("core$char$methods$impl_")
        .is_some_and(|rest| is_impl_method_tail(rest, "encode_utf8$h"))
}

/// Whether `callee_func` is a non-`u8` primitive `slice::cmp` / `SliceOrd::compare` whose direct
/// lowering in `slice_ops.rs` beats inlining `core`'s generic `chaining_impl` closure wrapper.
pub(super) fn is_protected_primitive_slice_cmp(callee_func: &Func, table: &TypeTable) -> bool {
    let [a_ty, b_ty] = callee_func.sig.arguments.as_slice() else {
        return false;
    };
    let slice_elem = |ty: TypeId| -> Option<TypeId> {
        let TypeKind::Reference {
            pointee,
            mutable: false,
        } = &table.get(table.peeled(ty))?.kind
        else {
            return None;
        };
        match &table.get(table.peeled(*pointee))?.kind {
            TypeKind::Slice(elem) => Some(*elem),
            _ => None,
        }
    };
    let (Some(elem_a), Some(elem_b)) = (slice_elem(*a_ty), slice_elem(*b_ty)) else {
        return false;
    };
    // Never peel `elem_a`: a transparent newtype over a primitive integer may define custom `Ord`.
    if elem_a != elem_b {
        return false;
    }
    let Some(desc) = table.get(elem_a) else {
        return false;
    };
    desc.layout.is_sized()
        && !desc.layout.is_zst()
        && !desc.js.is_indirect
        && matches!(
            desc.kind,
            TypeKind::Char
                | TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                }
                | TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W16 | IntWidth::W32,
                }
        )
        && (!matches!(desc.kind, TypeKind::Integer { .. })
            || desc
                .js
                .int()
                .is_some_and(|i| i.repr() == crate::jir::types::IntRepr::Number))
}

pub(super) fn find_value_def(func: &Func, hint_block: RBlockId, target: ValueId) -> Option<&Op> {
    if let Some(block) = func.blocks.get(hint_block) {
        if let Some(op) = block.all_ops().find(|op| op.result == Some(target)) {
            return Some(op);
        }
    }
    func.blocks
        .iter()
        .flat_map(RBlock::all_ops)
        .find(|op| op.result == Some(target))
}

pub(super) fn is_const_char_arg(func: &Func, hint_block: RBlockId, mut v: ValueId) -> bool {
    for _ in 0..8 {
        let Some(op) = find_value_def(func, hint_block, v) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind:
                    crate::jir::semantic::CastKind::Subtype | crate::jir::semantic::CastKind::IntToInt,
                v: src,
                ..
            } => v = *src,
            OpKind::BorrowView {
                root: crate::jir::repr::Root::Value(src),
                path,
                ..
            } if path.is_empty() => v = *src,
            OpKind::Const(ConstTree::Scalar {
                bits,
                width: IntWidth::W32,
            }) => {
                return u32::try_from(*bits).ok().and_then(char::from_u32).is_some();
            }
            _ => return false,
        }
    }
    false
}

pub(super) fn is_str_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. })
            if matches!(
                table.get(table.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Str)
            )
    )
}

fn single_non_zst_field(
    table: &TypeTable,
    ty: TypeId,
    variant: Option<u32>,
) -> Option<(u32, TypeId)> {
    if variant.is_none() {
        if let Some(tf) = table.transparent_field(ty) {
            return Some((tf.field.as_u32(), tf.ty));
        }
    }
    let peeled = table.peeled(ty);
    match &table.get(peeled)?.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } if variant.is_none() => {
            let mut live = fields
                .iter()
                .enumerate()
                .filter(|(_, f)| !table.is_zst(f.ty));
            match (live.next(), live.next()) {
                (Some((idx, f)), None) => Some((idx as u32, f.ty)),
                _ => None,
            }
        }
        TypeKind::Tuple(elems) if variant.is_none() => {
            let mut live = elems.iter().enumerate().filter(|(_, &e)| !table.is_zst(e));
            match (live.next(), live.next()) {
                (Some((idx, &e)), None) => Some((idx as u32, e)),
                _ => None,
            }
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } => {
            let vi = VariantIdx(variant?);
            let v = variants.get(vi)?;
            let mut live = v
                .fields
                .iter()
                .enumerate()
                .filter(|(_, f)| !table.is_zst(f.ty));
            match (live.next(), live.next()) {
                (Some((idx, f)), None) => Some((idx as u32, f.ty)),
                _ => None,
            }
        }
        _ => None,
    }
}

pub(super) fn is_byte_slice_or_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    let mut cur = table.peeled(ty);
    for _ in 0..4 {
        let Some(desc) = table.get(cur) else {
            return false;
        };
        match &desc.kind {
            TypeKind::Reference {
                pointee,
                mutable: false,
            }
            | TypeKind::RawPointer { pointee, .. } => {
                let pt = table.peeled(*pointee);
                return table.byte_element(pt)
                    || matches!(table.get(pt).map(|d| &d.kind), Some(TypeKind::Str))
                    || matches!(
                        table.get(pt).map(|d| &d.kind),
                        Some(TypeKind::Slice(elem)) if table.byte_element(*elem)
                    );
            }
            _ => {
                let Some((_, field_ty)) = single_non_zst_field(table, cur, None) else {
                    return false;
                };
                let next = table.peeled(field_ty);
                if next == cur {
                    return false;
                }
                cur = next;
            }
        }
    }
    false
}

#[cfg(test)]
pub(super) fn traces_to_str_ptr(
    func: &Func,
    table: &TypeTable,
    hint_block: RBlockId,
    v: ValueId,
) -> bool {
    traces_to_str_ptr_with_interns(func, table, None, hint_block, v)
}

pub(super) fn traces_to_str_ptr_with_interns(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    hint_block: RBlockId,
    mut v: ValueId,
) -> bool {
    for _ in 0..16 {
        if is_str_ptr_ty(table, func.values[v].ty) {
            return true;
        }
        let Some(op) = find_value_def(func, hint_block, v) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind:
                    CastKind::Transmute
                    | CastKind::PointerCoercion
                    | CastKind::PtrToPtr
                    | CastKind::Subtype,
                v: src,
                ..
            } => v = *src,
            OpKind::BorrowView {
                root: crate::jir::repr::Root::Value(src),
                ..
            }
            | OpKind::RawView {
                root: crate::jir::repr::Root::Value(src),
                ..
            } => v = *src,
            OpKind::SliceView { ptr, .. } => v = *ptr,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: src,
                ..
            } => v = *src,
            OpKind::Aggregate {
                ty,
                active_field: None,
                fields,
                ..
            } => {
                if let Some(tf) = table.transparent_field(*ty) {
                    let Some(&src) = fields.get(tf.field.as_usize()) else {
                        return false;
                    };
                    v = src;
                } else {
                    let mut live = fields
                        .iter()
                        .copied()
                        .filter(|&f| !table.is_zst(func.values[f].ty));
                    match (live.next(), live.next()) {
                        (Some(src), None) => v = src,
                        _ => return false,
                    }
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let base_ty = func.values[*base].ty;
                if single_non_zst_field(table, base_ty, *variant)
                    .is_some_and(|(idx, _)| idx == *field)
                {
                    v = *base;
                } else if let Some(Op {
                    kind:
                        OpKind::Aggregate {
                            variant: agg_variant,
                            active_field: None,
                            fields,
                            ..
                        },
                    ..
                }) = find_value_def(func, hint_block, *base)
                {
                    if variant.unwrap_or(0) != *agg_variant {
                        return false;
                    }
                    let Some(&src) = fields.get(*field as usize) else {
                        return false;
                    };
                    v = src;
                } else {
                    return false;
                }
            }
            OpKind::Intrinsic { name, args, .. } => {
                let Some(iname) = interns.and_then(|i| i.str(*name)) else {
                    return false;
                };
                if matches!(
                    iname,
                    "transmute"
                        | "transmute_unchecked"
                        | "offset"
                        | "arith_offset"
                        | "slice_get_unchecked"
                ) {
                    let Some(&src) = args.first() else {
                        return false;
                    };
                    v = src;
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
    is_str_ptr_ty(table, func.values[v].ty)
}

fn value_or_aggregate_has_str_derived_byte(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    hint_block: RBlockId,
    start: ValueId,
    depth: u8,
) -> bool {
    if is_byte_slice_or_ptr_ty(table, func.values[start].ty)
        && traces_to_str_ptr_with_interns(func, table, Some(interns), hint_block, start)
    {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let mut cur = start;
    for _ in 0..4 {
        let Some(op) = find_value_def(func, hint_block, cur) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
            OpKind::Aggregate {
                active_field: None,
                fields,
                ..
            } => {
                return fields.iter().any(|&field_val| {
                    value_or_aggregate_has_str_derived_byte(
                        func,
                        table,
                        interns,
                        hint_block,
                        field_val,
                        depth - 1,
                    )
                });
            }
            _ => return false,
        }
    }
    false
}

pub(super) fn site_has_str_derived_byte_arg(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    site: &Site,
) -> bool {
    let Some(op) = func
        .blocks
        .get(site.block)
        .and_then(|block| block.op(site.op))
    else {
        return false;
    };
    let OpKind::Call { args, .. } = &op.kind else {
        return false;
    };
    args.iter().any(|&arg| {
        value_or_aggregate_has_str_derived_byte(func, table, interns, site.block, arg, 2)
    })
}

fn cfg_is_acyclic(cfg: &Cfg) -> bool {
    #[derive(Clone, Copy, Eq, PartialEq)]
    enum Color {
        Unvisited,
        Visiting,
        Done,
    }
    let n = cfg.doms.succs.len();
    let mut color = vec![Color::Unvisited; n];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for start in 0..n {
        if color[start] != Color::Unvisited {
            continue;
        }
        color[start] = Color::Visiting;
        stack.push((start, 0));
        while let Some((u, next_idx)) = stack.last_mut() {
            let succs = &cfg.doms.succs[RBlockId(*u as u32)];
            if *next_idx < succs.len() {
                let v = succs[*next_idx].0 as usize;
                *next_idx += 1;
                if v >= n {
                    continue;
                }
                match color[v] {
                    Color::Visiting => return false,
                    Color::Unvisited => {
                        color[v] = Color::Visiting;
                        stack.push((v, 0));
                    }
                    Color::Done => {}
                }
            } else {
                color[*u] = Color::Done;
                stack.pop();
            }
        }
    }
    true
}

fn view_is_u8(interns: InternsView<'_>, ty: TypeId) -> bool {
    match interns {
        InternsView::Full(full) => crate::lower::js::value::is_u8(&full.types, ty),
        InternsView::Delta { .. } => {
            let peeled = interns.ty(ty).map_or(ty, |d| d.js.peeled);
            matches!(
                interns.ty(peeled).map(|d| &d.kind),
                Some(TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                })
            )
        }
    }
}

fn view_is_zst(interns: InternsView<'_>, ty: TypeId) -> bool {
    interns.ty(ty).is_some_and(|d| d.layout.is_zst())
}

fn src_traces_to_entry_param(
    callee: &Func,
    interns: InternsView<'_>,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    param_incoming: &BTreeMap<ValueId, Vec<ValueId>>,
    src: ValueId,
) -> bool {
    let entry_params = callee.params();
    let mut work: Vec<ValueId> = vec![src];
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    let mut reached_param = false;
    let mut steps = 0usize;
    while let Some(cur) = work.pop() {
        if steps >= 32 {
            return false;
        }
        steps += 1;
        if entry_params.contains(&cur) {
            reached_param = true;
            continue;
        }
        if !visited.insert(cur) {
            continue;
        }
        if let Some((bi, oi)) = defs.get(cur).copied().flatten() {
            let Some(op) = callee.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(s)
                | OpKind::Move(s)
                | OpKind::Cast {
                    kind:
                        CastKind::Transmute
                        | CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Subtype,
                    v: s,
                    ..
                }
                | OpKind::BorrowView {
                    root: crate::jir::repr::Root::Value(s),
                    ..
                }
                | OpKind::RawView {
                    root: crate::jir::repr::Root::Value(s),
                    ..
                }
                | OpKind::SliceView { ptr: s, .. }
                | OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: s,
                    ..
                } => work.push(*s),
                OpKind::Field {
                    base,
                    variant,
                    field,
                } => {
                    if let Some((agg_bi, agg_oi)) = defs.get(*base).copied().flatten() {
                        if let Some(Op {
                            kind:
                                OpKind::Aggregate {
                                    variant: agg_v,
                                    active_field: None,
                                    fields,
                                    ..
                                },
                            ..
                        }) = callee.blocks[agg_bi].op(agg_oi)
                        {
                            if variant.unwrap_or(0) != *agg_v {
                                return false;
                            }
                            let Some(&fval) = fields.get(*field as usize) else {
                                return false;
                            };
                            work.push(fval);
                            continue;
                        }
                    }
                    work.push(*base);
                }
                OpKind::Aggregate {
                    ty,
                    active_field: None,
                    fields,
                    ..
                } => {
                    if let Some(tf) = interns.ty(*ty).and_then(|d| d.js.transparent) {
                        let Some(&fval) = fields.get(tf.field.as_usize()) else {
                            return false;
                        };
                        work.push(fval);
                    } else {
                        let mut live = fields
                            .iter()
                            .copied()
                            .filter(|&f| !view_is_zst(interns, callee.values[f].ty));
                        match (live.next(), live.next()) {
                            (Some(fval), None) => work.push(fval),
                            _ => return false,
                        }
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    let Some(iname) = interns.str(*name) else {
                        return false;
                    };
                    if matches!(
                        iname,
                        "offset"
                            | "arith_offset"
                            | "transmute"
                            | "transmute_unchecked"
                            | "slice_get_unchecked"
                    ) {
                        let Some(&s) = args.first() else {
                            return false;
                        };
                        work.push(s);
                    } else {
                        return false;
                    }
                }
                OpKind::SoaVec(soa) => match soa.action {
                    mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { slice, .. } => {
                        work.push(slice);
                    }
                    _ => return false,
                },
                _ => return false,
            }
        } else if let Some(incoming) = param_incoming.get(&cur) {
            if incoming.is_empty() {
                return false;
            }
            work.extend(incoming.iter().copied());
        } else {
            return false;
        }
    }
    reached_param
}

/// Whether `callee` has an acyclic CFG and contains a `u8` `copy_nonoverlapping` / `copy`
/// intrinsic whose source pointer traces back to a callee entry parameter.
pub(super) fn callee_copies_bytes_from_arg<'a>(
    callee: &Func,
    interns: impl Into<InternsView<'a>>,
) -> bool {
    let interns = interns.into();
    let mut copy_srcs: Vec<ValueId> = Vec::new();
    for block in &callee.blocks {
        for op in block.all_ops() {
            if let OpKind::Intrinsic {
                name, types, args, ..
            } = &op.kind
            {
                if matches!(interns.str(*name), Some("copy_nonoverlapping" | "copy"))
                    && types.first().is_some_and(|t| view_is_u8(interns, *t))
                {
                    if let Some(&src) = args.first() {
                        copy_srcs.push(src);
                    }
                }
            }
        }
    }
    if copy_srcs.is_empty() || !cfg_is_acyclic(&Cfg::of(callee)) {
        return false;
    }

    let mut defs: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, callee.values.len());
    for (bi, block) in callee.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                defs[res] = Some((bi, oi));
            }
        }
    }
    let mut param_incoming: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    for block in &callee.blocks {
        for (target, args) in block.term.edges() {
            if target == RBlockId(0) {
                continue;
            }
            let target_params = &callee.blocks[target].params;
            for (pos, &arg) in args.iter().enumerate() {
                if let Some(&param) = target_params.get(pos) {
                    param_incoming.entry(param).or_default().push(arg);
                }
            }
        }
    }

    copy_srcs
        .into_iter()
        .any(|src| src_traces_to_entry_param(callee, interns, &defs, &param_incoming, src))
}

/// Rewrites implicit `#[track_caller]` forwarding ops in `callee` to the call-site
/// `SourceFactId`.
pub(super) fn rewrite_forwarded_track_caller(
    callee: &mut Func,
    site_fact: SourceFactId,
    items: &ItemIndex,
    interns: &Interns,
) {
    for block in &mut callee.blocks {
        for mut op in block.all_ops_mut() {
            let Some(throwing) = op.as_throwing_mut() else {
                continue;
            };
            match throwing {
                ThrowingOpMut::Call {
                    track_caller: tc @ CallerLocation::Forward,
                    ..
                } => {
                    *tc = CallerLocation::Site(site_fact);
                }
                ThrowingOpMut::Call {
                    callee: RCallee::Direct { item, .. },
                    track_caller: tc @ CallerLocation::None,
                    ..
                } => {
                    if items.get(item).is_some_and(|entry| entry.caller_location) {
                        *tc = CallerLocation::Site(site_fact);
                    }
                }
                ThrowingOpMut::Intrinsic {
                    name,
                    track_caller: tc @ (CallerLocation::None | CallerLocation::Forward),
                    ..
                } if interns.str(*name) == Some("caller_location") => {
                    *tc = CallerLocation::Site(site_fact);
                }
                ThrowingOpMut::Assert {
                    track_caller: tc @ (CallerLocation::None | CallerLocation::Forward),
                    ..
                } => {
                    *tc = CallerLocation::Site(site_fact);
                }
                _ => {}
            }
        }
    }
}

pub(super) fn const_item_refs(tree: &ConstTree, interns: &Interns, target: &str) -> usize {
    match tree {
        ConstTree::Aggregate(fields)
        | ConstTree::Variant { fields, .. }
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => fields
            .iter()
            .map(|field| const_item_refs(field, interns, target))
            .sum(),
        ConstTree::Reference(inner) => const_item_refs(inner, interns, target),
        ConstTree::Dyn { data, vtable, .. } => {
            const_item_refs(data, interns, target)
                + usize::from(interns.str(*vtable) == Some(target))
        }
        ConstTree::Global {
            target: GlobalReference::Function(item),
            ..
        } => usize::from(interns.str(item.link_name) == Some(target)),
        ConstTree::Global {
            target: GlobalReference::Static(stat),
            ..
        }
        | ConstTree::StaticField { target: stat, .. }
        | ConstTree::StaticSlice { target: stat, .. } => {
            usize::from(interns.str(stat.link_name) == Some(target))
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. }
        | ConstTree::Global {
            target: GlobalReference::Type(_),
            ..
        } => 0,
    }
}

pub(super) fn count_item_refs(func: &Func, interns: &Interns, target: &str) -> usize {
    func.blocks
        .iter()
        .flat_map(|block| block.all_ops())
        .map(|op| match &op.kind {
            OpKind::Const(tree) => const_item_refs(tree, interns, target),
            OpKind::VtableEq { vtable, .. } => usize::from(interns.str(*vtable) == Some(target)),
            OpKind::Drop {
                glue: DropGlue::Direct(d),
                ..
            } => usize::from(interns.str(d.link_name) == Some(target)),
            OpKind::Intrinsic {
                fallback: Some(d), ..
            } => usize::from(interns.str(d.link_name) == Some(target)),
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                ..
            } => usize::from(interns.str(*link_name) == Some(target)),
            _ => 0,
        })
        .sum()
}

pub(super) fn is_host_boundary_op<'a>(
    kind: &OpKind,
    interns: impl Into<InternsView<'a>>,
    speed: bool,
) -> bool {
    let interns = interns.into();
    match kind {
        OpKind::Host { payload, .. }
        | OpKind::Call {
            semantic: CallSemantic::Host(payload),
            ..
        } => !independent_host(payload, interns, speed),
        _ => false,
    }
}

pub(super) fn callee_has_host_boundary<'a>(
    callee: &Func,
    interns: impl Into<InternsView<'a>>,
    speed: bool,
) -> bool {
    let interns = interns.into();
    callee
        .blocks
        .iter()
        .flat_map(|block| block.all_ops())
        .any(|op| is_host_boundary_op(&op.kind, interns, speed))
}

/// Whether `func` unconditionally diverges (has zero `RTerm::Return` blocks).
pub(super) fn callee_always_diverges(func: &Func) -> bool {
    !func
        .blocks
        .iter()
        .any(|block| matches!(block.term, RTerm::Return(_)))
}

/// Whether `op` invokes a `core::fmt` / `alloc::fmt` formatting helper (`format!(...)`,
/// `format_args!(...)`, `write!(s, ...)`).
fn is_fmt_formatting_op(op: &Op) -> bool {
    use mires_object::jir::semantic::StandardOperation as SO;
    matches!(
        op.kind,
        OpKind::Call {
            semantic: CallSemantic::Standard(
                SO::FormatArgsToString
                    | SO::FormatArgsNew
                    | SO::FormatArgumentNewDisplay
                    | SO::FormatArgumentNewLowerHex
                    | SO::FormatArgumentNewUpperHex
                    | SO::StringFmtWriteFmt
            ),
            ..
        }
    )
}

/// Resolves the enum variant index returned by `val` when constructed directly as an aggregate
/// or constant variant of `func.sig.result` (tracing through copies, moves, subtype casts,
/// single-store local cells, and unanimous block-parameter merges).
fn return_variant_of_val(func: &Func, start: ValueId, def_ops: &[Option<&Op>]) -> Option<u32> {
    let mut cur = start;
    for _ in 0..8 {
        let op = def_ops.get(cur.0 as usize).copied().flatten()?;
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } if *src != cur => cur = *src,
            OpKind::Aggregate {
                ty,
                variant,
                active_field: None,
                ..
            } if *ty == func.sig.result => return Some(*variant),
            OpKind::Const(ConstTree::Variant { variant, .. }) => return Some(variant.0),
            OpKind::CellLoad(cell) => {
                let mut single_val: Option<ValueId> = None;
                let mut stores = 0usize;
                let mut bad = false;
                for blk in &func.blocks {
                    for cop in blk.all_ops() {
                        match &cop.kind {
                            OpKind::CellStore { cell: c, v } if *c == *cell => {
                                stores += 1;
                                single_val = Some(*v);
                            }
                            OpKind::BorrowView {
                                root: crate::jir::repr::Root::Cell(c),
                                mutable: true,
                                ..
                            }
                            | OpKind::RawView {
                                root: crate::jir::repr::Root::Cell(c),
                                ..
                            } if *c == *cell => {
                                bad = true;
                            }
                            _ => {}
                        }
                    }
                }
                if bad || stores != 1 {
                    return None;
                }
                let next = single_val?;
                if next == cur {
                    return None;
                }
                cur = next;
            }
            _ => return None,
        }
    }
    None
}

/// Identifies cold error-formatting blocks in `Result`-like (`variant 0` = `Ok`, `variant 1` =
/// `Err`) functions: non-entry, acyclic, loop-free blocks from which every execution path
/// terminates exclusively in `Return(Err(_))` / `Throw` / `Unreachable` (never reaching any
/// `Ok` return, unknown return, or loop) AND that sit on a connected error-only path executing a
/// `core::fmt` / `alloc::fmt` formatting operation, while `ENTRY` has a formatting-free fast path
/// to an `Ok` return.
fn cold_error_formatting_blocks(
    func: &Func,
    looping: &mires_object::index_vec::IndexVec<RBlockId, bool>,
) -> Vec<bool> {
    let n = func.blocks.len();
    if n < 3 {
        return vec![false; n];
    }
    let mut has_fmt = vec![false; n];
    let mut any_fmt = false;
    for (bid, block) in func.blocks.iter_enumerated() {
        if block.all_ops().any(is_fmt_formatting_op) {
            has_fmt[bid.0 as usize] = true;
            any_fmt = true;
        }
    }
    if !any_fmt {
        return vec![false; n];
    }

    let mut def_ops: Vec<Option<&Op>> = vec![None; func.values.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(res) = op.result {
                if let Some(slot) = def_ops.get_mut(res.0 as usize) {
                    *slot = Some(op);
                }
            }
        }
    }

    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut ok_returns = vec![false; n];
    let mut any_ok = false;
    let mut any_err = false;
    let mut reaches_non_err = vec![false; n];
    let mut work: Vec<usize> = Vec::new();

    for (bid, block) in func.blocks.iter_enumerated() {
        let i = bid.0 as usize;
        if looping.get(bid).copied().unwrap_or(false) {
            reaches_non_err[i] = true;
            work.push(i);
        }
        if let RTerm::Return(ret_val) = &block.term {
            match ret_val.and_then(|v| return_variant_of_val(func, v, &def_ops)) {
                Some(0) => {
                    ok_returns[i] = true;
                    any_ok = true;
                    if !reaches_non_err[i] {
                        reaches_non_err[i] = true;
                        work.push(i);
                    }
                }
                Some(1) => {
                    any_err = true;
                }
                _ => {
                    if !reaches_non_err[i] {
                        reaches_non_err[i] = true;
                        work.push(i);
                    }
                }
            }
        }
        for succ in block.term.successors() {
            let s = succ.0 as usize;
            if s < n {
                preds[s].push(i);
                succs[i].push(s);
            }
        }
    }

    if !any_ok || !any_err {
        return vec![false; n];
    }

    // Confirm a formatting-free fast path reaches an `Ok` return from `ENTRY`.
    let mut fast_ok_reachable = false;
    if !has_fmt[0] {
        let mut seen = vec![false; n];
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(cur) = stack.pop() {
            if ok_returns[cur] {
                fast_ok_reachable = true;
                break;
            }
            for &s in &succs[cur] {
                if !seen[s] && !has_fmt[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
    }
    if !fast_ok_reachable {
        return vec![false; n];
    }

    while let Some(cur) = work.pop() {
        for &p in &preds[cur] {
            if !reaches_non_err[p] {
                reaches_non_err[p] = true;
                work.push(p);
            }
        }
    }

    // Never mark `ENTRY` as a cold error-formatting block.
    if !reaches_non_err[0] {
        return vec![false; n];
    }

    let mut reaches_fmt = vec![false; n];
    let mut reached_from_fmt = vec![false; n];
    let mut bwd_work = Vec::new();
    let mut fwd_work = Vec::new();
    for i in 1..n {
        if !reaches_non_err[i] && has_fmt[i] {
            reaches_fmt[i] = true;
            reached_from_fmt[i] = true;
            bwd_work.push(i);
            fwd_work.push(i);
        }
    }
    while let Some(cur) = bwd_work.pop() {
        for &p in &preds[cur] {
            if p != 0 && !reaches_non_err[p] && !reaches_fmt[p] {
                reaches_fmt[p] = true;
                bwd_work.push(p);
            }
        }
    }
    while let Some(cur) = fwd_work.pop() {
        for &s in &succs[cur] {
            if s != 0 && !reaches_non_err[s] && !reached_from_fmt[s] {
                reached_from_fmt[s] = true;
                fwd_work.push(s);
            }
        }
    }

    (0..n)
        .map(|i| i != 0 && !reaches_non_err[i] && (reaches_fmt[i] || reached_from_fmt[i]))
        .collect()
}

/// Marks blocks in `func` that are cold: either diverging (from which neither any `RTerm::Return`
/// nor any loop block in `looping` is reachable — guaranteed to terminate in `Unreachable` or
/// `Throw`), or cold `Result::Err(format!(...))` error-formatting blocks (guaranteed to terminate
/// exclusively in `Return(Err(_))` / `Throw` / `Unreachable` along a formatting path).
pub(super) fn cold_diverging_blocks(
    func: &Func,
    looping: &mires_object::index_vec::IndexVec<RBlockId, bool>,
) -> mires_object::index_vec::IndexVec<RBlockId, bool> {
    let n = func.blocks.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut reaches_live = vec![false; n];
    let mut work: Vec<usize> = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        let i = block_id.0 as usize;
        if matches!(block.term, RTerm::Return(_)) || looping.get(block_id).copied().unwrap_or(false)
        {
            reaches_live[i] = true;
            work.push(i);
        }
        for succ in block.term.successors() {
            let s = succ.0 as usize;
            if s < n {
                preds[s].push(i);
            }
        }
    }
    while let Some(cur) = work.pop() {
        for &pred in &preds[cur] {
            if !reaches_live[pred] {
                reaches_live[pred] = true;
                work.push(pred);
            }
        }
    }
    let cold_err_fmt = cold_error_formatting_blocks(func, looping);
    mires_object::index_vec::IndexVec::from(
        reaches_live
            .into_iter()
            .zip(cold_err_fmt)
            .map(|(live, err_fmt)| !live || err_fmt)
            .collect::<Vec<_>>(),
    )
}

/// Estimates the hot-path byte footprint of `callee` by discounting verified cold blocks
/// (`cold_diverging_blocks`, i.e., diverging panic blocks and cold `Result::Err(format!(...))`
/// error-formatting blocks that post-opt outlining extracts into `$ol_cold_*` helpers).
///
/// Bounded to callees `<= 2_048 B` and clamped to at least `callee_bytes / 3` so large functions
/// with a tiny fast path cannot bypass caller size budgets.
pub(super) fn callee_cold_block_hot_bytes(callee: &Func, callee_bytes: u64) -> u64 {
    const MAX_DISCOUNT_CALLEE_BYTES: u64 = 2_048;
    const COLD_STUB_OVERHEAD_BYTES: u64 = 48;

    if callee.blocks.len() < 3 || callee_bytes == 0 || callee_bytes > MAX_DISCOUNT_CALLEE_BYTES {
        return callee_bytes;
    }
    let cfg = Cfg::of(callee);
    let looping = IndexVec::from(cfg.looping_blocks());
    let cold = cold_diverging_blocks(callee, &looping);
    if cold[RBlockId(0)] {
        return callee_bytes;
    }
    let mut hot_weight = 0u64;
    let mut cold_weight = 0u64;
    for (bid, block) in callee.blocks.iter_enumerated() {
        let w = (block.op_count() as u64).saturating_add(1);
        if cold[bid] {
            cold_weight = cold_weight.saturating_add(w);
        } else {
            hot_weight = hot_weight.saturating_add(w);
        }
    }
    if cold_weight == 0 || hot_weight == 0 {
        return callee_bytes;
    }
    let total = hot_weight.saturating_add(cold_weight);
    let discounted = callee_bytes
        .saturating_mul(hot_weight)
        .checked_div(total)
        .unwrap_or(callee_bytes)
        .saturating_add(COLD_STUB_OVERHEAD_BYTES);
    discounted.max(callee_bytes / 3).min(callee_bytes)
}

/// Whether `callee` invokes the raw allocator directly (`__rust_alloc`/`__rust_realloc`/
/// `__rust_dealloc`, `__rt.{alloc,alloc_zeroed,realloc,dealloc}`, or
/// `alloc::alloc::{alloc,alloc_zeroed,realloc,dealloc,Global::*}`).
///
/// `__rust_dealloc` / `dealloc` must stay guarded alongside alloc/realloc: `analysis/heap`
/// (`is_raw_alloc_shim_name` + two-color `is_rc_or_sync_item` BFS + `isolation.rs` dealloc
/// provenance audit) scans caller bodies for `__rust_dealloc`, so splicing an `alloc::rc` /
/// `alloc::sync` dealloc into a non-RC caller would downgrade `TypedHeapMode::Unregistered`.
pub(super) fn is_direct_alloc_call<'a>(
    callee: &RCallee,
    interns: impl Into<InternsView<'a>>,
) -> bool {
    let interns = interns.into();
    match callee {
        RCallee::Runtime { member, .. } => matches!(
            interns.str(*member).unwrap_or(""),
            "alloc" | "alloc_zeroed" | "realloc" | "dealloc"
        ),
        RCallee::Foreign { symbol, .. } => {
            let sym = interns.str(*symbol).unwrap_or("");
            (sym.contains("__rust_alloc") && !sym.contains("__rust_alloc_error_handler"))
                || sym.contains("__rust_realloc")
                || sym.contains("__rust_dealloc")
        }
        RCallee::Direct { link_name, .. } => {
            let name = interns.str(*link_name).unwrap_or("");
            (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
                || name.contains("__rust_realloc")
                || name.contains("__rust_dealloc")
                || name.starts_with("alloc$alloc$alloc$")
                || name.starts_with("alloc$alloc$alloc_zeroed$")
                || name.starts_with("alloc$alloc$realloc$")
                || name.starts_with("alloc$alloc$dealloc$")
                || (name.starts_with("alloc$alloc$")
                    && (name.contains("alloc_impl")
                        || name.contains("grow_impl")
                        || name.contains("_allocate$")
                        || name.contains("_grow$")))
        }
        _ => false,
    }
}

/// These dynamic markers have no item-owned template, helper bindings, or scheduling state.
///
/// `allow_extended` is `true` in post-representation optimization (`ReleaseSpeed` and
/// `ReleaseSize`), keeping pre-representation analysis (`allow_extended = false`) conservative
/// so `HostBox` / `rc_cell` sees raw box-marker boundaries before planning.
pub(super) fn independent_host<'a>(
    payload: &HostPayload,
    interns: impl Into<InternsView<'a>>,
    allow_extended: bool,
) -> bool {
    let interns = interns.into();
    match payload {
        HostPayload::Marker {
            section, helpers, ..
        } if helpers.is_empty() => {
            let Some(marker) = interns
                .str(*section)
                .and_then(|section| section.strip_prefix("mires.host."))
            else {
                return false;
            };
            mires_jsast::host::HostOperation::from_marker(marker).is_some()
                || matches!(
                    marker,
                    "objlit"
                        | "arrlit"
                        | "slotget"
                        | "slotset"
                        | "propget"
                        | "propset"
                        | "rawtojs"
                        | "rawfromjs"
                        | "opaquetojs"
                        | "opaquefromjs"
                        | "init"
                )
                || (allow_extended
                    && matches!(
                        marker,
                        "read"
                            | "add"
                            | "iserror"
                            | "throw"
                            | "badread"
                            | "base64url"
                            | "base64urlnative"
                            | "base64urlsupported"
                            | "boxval"
                            | "boxref"
                            | "boxmut"
                            | "vecarr"
                    ))
        }
        HostPayload::Block(_) | HostPayload::Map { .. } if allow_extended => true,
        HostPayload::Extern(bytes_id) if allow_extended => interns
            .bytes(*bytes_id)
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .and_then(|text| crate::descriptor::Descriptor::decode(text).ok())
            .is_some_and(|desc| desc.root() != crate::descriptor::Root::Module),
        _ => false,
    }
}

/// Whether a value of `ty` is something the escape analysis could scalarize at some variant —
/// the briefs' "virtualizable" (an `Option` return counts through its `Some`), or a reference
/// `&T`/`&mut T` to a scalar or virtualizable target.
pub(super) fn virtualizable(
    table: &crate::jir::TypeTable,
    ty: crate::jir::semantic::TypeId,
) -> bool {
    let mut cur = table.peeled(ty);
    let mut is_ref = false;
    for _ in 0..8 {
        if let Some(TypeKind::Reference { pointee, .. }) =
            table.get(cur).map(|descriptor| &descriptor.kind)
        {
            is_ref = true;
            cur = table.peeled(*pointee);
        } else {
            break;
        }
    }
    if candidates::variant_shape(table, cur, 0).is_some()
        || candidates::variant_shape(table, cur, 1).is_some()
    {
        return true;
    }
    if is_ref {
        if let Some(descriptor) = table.get(cur) {
            return descriptor.layout.is_sized()
                && !descriptor.layout.is_zst()
                && matches!(
                    descriptor.kind,
                    TypeKind::Integer { .. }
                        | TypeKind::Bool
                        | TypeKind::Float { .. }
                        | TypeKind::Char
                        | TypeKind::RawPointer { .. }
                );
        }
    }
    false
}

#[cfg(test)]
mod cold_leaf_tests {
    use super::*;
    use crate::jir::repr::{BlockTarget, FuncBuilder, SwitchCase};
    use crate::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId, Signature};
    use crate::jir::StrId;

    const U32: TypeId = TypeId(1);
    const O: OriginId = OriginId(0);

    fn mk_builder(hash: u64) -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: vec![U32],
                result: U32,
            },
        )
    }

    fn ordinary_call(arg: ValueId, hash: u64) -> OpKind {
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                link_name: StrId(1),
            },
            args: vec![arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        }
    }

    #[test]
    fn callee_is_inline_leaf_accepts_cold_slow_paths_and_rejects_hot_calls() {
        // 1. Cold slow-path returning branch (`if count == 0 { drop_slow() }` -> fast path has 0 calls).
        let cold_slow = {
            let mut b = mk_builder(1);
            let p = b.param(U32, O);
            let bb_slow = b.block();
            let bb_ret = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: p,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, bb_slow)],
                    default: BlockTarget::bare(bb_ret),
                },
            );
            b.effect(bb_slow, ordinary_call(p, 90), O);
            b.terminate(bb_slow, RTerm::Goto(BlockTarget::bare(bb_ret)));
            b.terminate(bb_ret, RTerm::Return(Some(p)));
            b.finish()
        };
        assert!(
            callee_is_inline_leaf(&cold_slow),
            "single off-fast-path cold slow call must qualify as inline leaf"
        );

        // 2. Multi-block cold diverging panic path (`bb_panic_prep -> bb_panic_call(Unreachable)`).
        let multi_block_panic = {
            let mut b = mk_builder(2);
            let p = b.param(U32, O);
            let bb_p1 = b.block();
            let bb_p2 = b.block();
            let bb_ret = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: p,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, bb_p1)],
                    default: BlockTarget::bare(bb_ret),
                },
            );
            b.effect(bb_p1, ordinary_call(p, 91), O);
            b.terminate(bb_p1, RTerm::Goto(BlockTarget::bare(bb_p2)));
            b.effect(bb_p2, ordinary_call(p, 92), O);
            b.terminate(bb_p2, RTerm::Unreachable);
            b.terminate(bb_ret, RTerm::Return(Some(p)));
            b.finish()
        };
        assert!(
            callee_is_inline_leaf(&multi_block_panic),
            "multi-block cold diverging panic path must qualify as inline leaf"
        );

        // 3. Unconditional call in entry block must NOT qualify.
        let uncond = {
            let mut b = mk_builder(3);
            let p = b.param(U32, O);
            let r = b.op(FuncBuilder::ENTRY, ordinary_call(p, 93), U32, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };
        assert!(!callee_is_inline_leaf(&uncond));

        // 4. Loop containing a call must NOT qualify even with an early-return fast path.
        let loop_call = {
            let mut b = mk_builder(4);
            let p = b.param(U32, O);
            let bb_hdr = b.block();
            let bb_body = b.block();
            let bb_ret = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: p,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, bb_ret)],
                    default: BlockTarget::bare(bb_hdr),
                },
            );
            b.terminate(
                bb_hdr,
                RTerm::Switch {
                    scrut: p,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(1, bb_ret)],
                    default: BlockTarget::bare(bb_body),
                },
            );
            b.effect(bb_body, ordinary_call(p, 94), O);
            b.terminate(bb_body, RTerm::Goto(BlockTarget::bare(bb_hdr)));
            b.terminate(bb_ret, RTerm::Return(Some(p)));
            b.finish()
        };
        assert!(
            !callee_is_inline_leaf(&loop_call),
            "loop-nested call must never qualify as inline leaf"
        );

        // 5. Multi-arm dispatch switch with sibling call blocks must NOT qualify.
        let dispatch = {
            let mut b = mk_builder(5);
            let p = b.param(U32, O);
            let bb_a = b.block();
            let bb_b = b.block();
            let bb_ret = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: p,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(1, bb_a), SwitchCase::bare(2, bb_b)],
                    default: BlockTarget::bare(bb_ret),
                },
            );
            b.effect(bb_a, ordinary_call(p, 95), O);
            b.terminate(bb_a, RTerm::Goto(BlockTarget::bare(bb_ret)));
            b.effect(bb_b, ordinary_call(p, 96), O);
            b.terminate(bb_b, RTerm::Goto(BlockTarget::bare(bb_ret)));
            b.terminate(bb_ret, RTerm::Return(Some(p)));
            b.finish()
        };
        assert!(
            !callee_is_inline_leaf(&dispatch),
            "multi-arm dispatch with sibling call branches must NOT qualify as inline leaf"
        );

        // 6. Multi-block always-diverging panic helper must NOT qualify as an inline leaf.
        let always_panic = {
            let mut b = mk_builder(6);
            let p = b.param(U32, O);
            let bb_p2 = b.block();
            b.effect(FuncBuilder::ENTRY, ordinary_call(p, 97), O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(bb_p2)));
            b.effect(bb_p2, ordinary_call(p, 98), O);
            b.terminate(bb_p2, RTerm::Unreachable);
            b.finish()
        };
        assert!(
            !callee_is_inline_leaf(&always_panic),
            "always-diverging multi-block panic helper must NOT qualify as inline leaf"
        );

        // 7. Inline-lowered `StandardOperation::NativeRcDeref` inside a loop keeps the callee an
        //    inline leaf (`lower_bound` / `filter::fold` / `equal_same_length`), while
        //    `NativeRcDrop` fails closed (may invoke arbitrary user drop glue).
        let rc_deref_loop = {
            let mut b = mk_builder(7);
            let p = b.param(U32, O);
            let bb_hdr = b.block();
            let bb_body = b.block();
            let bb_ret = b.block();
            b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(bb_hdr)));
            b.terminate(
                bb_hdr,
                RTerm::Switch {
                    scrut: p,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(1, bb_ret)],
                    default: BlockTarget::bare(bb_body),
                },
            );
            b.effect(
                bb_body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 99,
                            },
                            instantiation: 0,
                        },
                        link_name: StrId(0),
                    },
                    args: vec![p],
                    semantic: CallSemantic::Standard(
                        crate::jir::semantic::StandardOperation::NativeRcDeref,
                    ),
                    track_caller: crate::jir::origin::CallerLocation::None,
                },
                O,
            );
            b.terminate(bb_body, RTerm::Goto(BlockTarget::bare(bb_hdr)));
            b.terminate(bb_ret, RTerm::Return(Some(p)));
            b.finish()
        };
        assert!(
            callee_is_inline_leaf(&rc_deref_loop),
            "loop calling inline-lowered NativeRcDeref must qualify as inline leaf"
        );
        let rc_drop_loop = {
            let mut b = mk_builder(8);
            let p = b.param(U32, O);
            let bb_hdr = b.block();
            let bb_body = b.block();
            let bb_ret = b.block();
            b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(bb_hdr)));
            b.terminate(
                bb_hdr,
                RTerm::Switch {
                    scrut: p,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(1, bb_ret)],
                    default: BlockTarget::bare(bb_body),
                },
            );
            b.effect(
                bb_body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 100,
                            },
                            instantiation: 0,
                        },
                        link_name: StrId(0),
                    },
                    args: vec![p],
                    semantic: CallSemantic::Standard(
                        crate::jir::semantic::StandardOperation::NativeRcDrop,
                    ),
                    track_caller: crate::jir::origin::CallerLocation::None,
                },
                O,
            );
            b.terminate(bb_body, RTerm::Goto(BlockTarget::bare(bb_hdr)));
            b.terminate(bb_ret, RTerm::Return(Some(p)));
            b.finish()
        };
        assert!(
            !callee_is_inline_leaf(&rc_drop_loop),
            "loop calling NativeRcDrop must fail closed as non-leaf"
        );
    }

    #[test]
    fn site_result_consumed_in_loop_tracks_deref_and_small_const_int_arg_checks_bounds() {
        use crate::jir::origin::CallerLocation;
        use crate::jir::repr::{BlockTarget, Proj, Root, SwitchCase};
        use crate::jir::types::{IntFacts, JsFacts, JsShape, LayoutFacts, TypeDescriptor};

        let mut table = TypeTable::new();
        let u32_ty = U32;
        let i32_ty = TypeId(2);
        let ref_u32_ty = TypeId(3);
        table.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(u32_ty)
            },
        });
        table.insert(TypeDescriptor {
            id: i32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(i32_ty)
            },
        });
        table.insert(TypeDescriptor {
            id: ref_u32_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(ref_u32_ty),
        });

        // 1. Positive: `res = overlaps()` -> `CellStore(c0, res)` -> `BorrowView(Cell(c0))`
        //    -> `Deref(bv)` -> consumed inside loop header!
        let mut b = mk_builder(201);
        let p = b.param(u32_ty, O);
        let c0 = b.cell(u32_ty, false, O);
        let res = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 202,
                        },
                        instantiation: 0,
                    },
                    link_name: StrId(0),
                },
                args: vec![p],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            u32_ty,
            O,
        );
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(c0), O);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell: c0, v: res },
            O,
        );
        let bv = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(c0),
                path: vec![Proj::Field {
                    field: 0,
                    ty: u32_ty,
                }],
                mutable: false,
            },
            ref_u32_ty,
            O,
        );
        let derefed = b.op(FuncBuilder::ENTRY, OpKind::Deref(bv), u32_ty, O);
        let hdr = b.block();
        let body = b.block();
        let ret = b.block();
        b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(hdr)));
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: derefed,
                scrut_ty: u32_ty,
                cases: vec![SwitchCase::bare(0, ret)],
                default: BlockTarget::bare(body),
            },
        );
        b.terminate(body, RTerm::Goto(BlockTarget::bare(hdr)));
        b.terminate(ret, RTerm::Return(Some(p)));
        let caller = b.finish();
        let looping = IndexVec::from(Cfg::of(&caller).looping_blocks());
        let site = Site {
            block: FuncBuilder::ENTRY,
            op: 0,
            callee: JsName::new("overlaps".to_owned()),
            has_track_caller: false,
            host_boundary: false,
        };
        assert!(
            site_result_consumed_in_loop(&caller, &site, &looping),
            "site_result_consumed_in_loop must propagate through CellStore -> BorrowView -> Deref into loop"
        );

        // 2. `site_has_small_const_int_arg`: positive for u32 0/2/4, fail-closed for 5,
        //    negative i32, and dynamic param.
        let check_const_arg = |bits: Option<u128>, ty: TypeId| -> bool {
            let mut b = mk_builder(203);
            let dyn_p = b.param(ty, O);
            let arg = if let Some(raw) = bits {
                let c = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: raw,
                        width: IntWidth::W32,
                    }),
                    ty,
                    O,
                );
                b.op(FuncBuilder::ENTRY, OpKind::Copy(c), ty, O)
            } else {
                dyn_p
            };
            let call_idx = if bits.is_some() { 2 } else { 0 };
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 204,
                            },
                            instantiation: 0,
                        },
                        link_name: StrId(0),
                    },
                    args: vec![arg],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                ty,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            let f = b.finish();
            let s = Site {
                block: FuncBuilder::ENTRY,
                op: call_idx,
                callee: JsName::new("equal_same_length".to_owned()),
                has_track_caller: false,
                host_boundary: false,
            };
            site_has_small_const_int_arg(&f, &table, &s, 4)
        };
        assert!(check_const_arg(Some(0), u32_ty));
        assert!(check_const_arg(Some(2), u32_ty));
        assert!(check_const_arg(Some(4), u32_ty));
        assert!(!check_const_arg(Some(5), u32_ty));
        assert!(!check_const_arg(Some((-1i32 as u32) as u128), i32_ty));
        assert!(!check_const_arg(None, u32_ty));

        // 3. `site_has_const_or_foldable_arg`: accepts `Const` and unit-enum `Aggregate` through
        //    `Copy`/`Cast`, fails closed on dynamic params.
        let check_foldable = |kind: Option<OpKind>| -> bool {
            let mut b = mk_builder(205);
            let dyn_p = b.param(u32_ty, O);
            let (arg, call_idx) = if let Some(k) = kind {
                let v0 = b.op(FuncBuilder::ENTRY, k, u32_ty, O);
                let v1 = b.op(FuncBuilder::ENTRY, OpKind::Copy(v0), u32_ty, O);
                (v1, 2)
            } else {
                (dyn_p, 0)
            };
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 206,
                            },
                            instantiation: 0,
                        },
                        link_name: StrId(0),
                    },
                    args: vec![arg],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                u32_ty,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            let f = b.finish();
            let s = Site {
                block: FuncBuilder::ENTRY,
                op: call_idx,
                callee: JsName::new("atomic_load".to_owned()),
                has_track_caller: false,
                host_boundary: false,
            };
            site_has_const_or_foldable_arg(&f, &s)
        };
        assert!(check_foldable(Some(OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: IntWidth::W32,
        }))));
        assert!(check_foldable(Some(OpKind::Aggregate {
            ty: u32_ty,
            variant: 0,
            fields: Vec::new(),
            active_field: None,
        })));
        assert!(!check_foldable(None));
    }

    #[test]
    fn wave9a_cold_error_formatting_blocks_and_hot_bytes_discount_fail_closed() {
        use crate::jir::origin::CallerLocation;
        use crate::jir::repr::{BlockTarget, SwitchCase};
        use crate::jir::semantic::StandardOperation;

        let mk_fmt_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: h,
            },
            instantiation: 0,
        };
        let build_result_fn =
            |hash: u64, fmt_on_err: bool, fmt_on_ok: bool, loop_on_err: bool| -> Func {
                let mut b = mk_builder(hash);
                let p = b.param(U32, O);
                let bb_ok = b.block();
                let bb_err0 = b.block();
                let bb_err1 = b.block();
                let bb_err2 = b.block();

                b.terminate(
                    FuncBuilder::ENTRY,
                    RTerm::Switch {
                        scrut: p,
                        scrut_ty: U32,
                        cases: vec![SwitchCase::bare(0, bb_ok)],
                        default: BlockTarget::bare(bb_err0),
                    },
                );

                // Fast Ok branch
                if fmt_on_ok {
                    b.effect(
                        bb_ok,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: mk_fmt_item(1),
                                link_name: StrId(0),
                            },
                            args: vec![p],
                            semantic: CallSemantic::Standard(StandardOperation::FormatArgsToString),
                            track_caller: CallerLocation::None,
                        },
                        O,
                    );
                }
                let ok_v = b.op(
                    bb_ok,
                    OpKind::Aggregate {
                        ty: U32,
                        variant: 0,
                        active_field: None,
                        fields: vec![p],
                    },
                    U32,
                    O,
                );
                b.terminate(bb_ok, RTerm::Return(Some(ok_v)));

                // Cold Err(format!(...)) branch across 3 blocks with bulky cold ops
                let mut cur = p;
                for _ in 0..4 {
                    cur = b.op(bb_err0, OpKind::Copy(cur), U32, O);
                }
                if fmt_on_err {
                    cur = b.op(
                        bb_err0,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: mk_fmt_item(2),
                                link_name: StrId(0),
                            },
                            args: vec![cur],
                            semantic: CallSemantic::Standard(
                                StandardOperation::FormatArgumentNewDisplay,
                            ),
                            track_caller: CallerLocation::None,
                        },
                        U32,
                        O,
                    );
                }
                b.terminate(bb_err0, RTerm::Goto(BlockTarget::bare(bb_err1)));

                for _ in 0..4 {
                    cur = b.op(bb_err1, OpKind::Copy(cur), U32, O);
                }
                if fmt_on_err {
                    cur = b.op(
                        bb_err1,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: mk_fmt_item(3),
                                link_name: StrId(0),
                            },
                            args: vec![cur],
                            semantic: CallSemantic::Standard(StandardOperation::FormatArgsToString),
                            track_caller: CallerLocation::None,
                        },
                        U32,
                        O,
                    );
                }
                if loop_on_err {
                    b.terminate(
                        bb_err1,
                        RTerm::Switch {
                            scrut: p,
                            scrut_ty: U32,
                            cases: vec![SwitchCase::bare(1, bb_err0)],
                            default: BlockTarget::bare(bb_err2),
                        },
                    );
                } else {
                    b.terminate(bb_err1, RTerm::Goto(BlockTarget::bare(bb_err2)));
                }

                let err_v = b.op(
                    bb_err2,
                    OpKind::Aggregate {
                        ty: U32,
                        variant: 1,
                        active_field: None,
                        fields: vec![cur],
                    },
                    U32,
                    O,
                );
                b.terminate(bb_err2, RTerm::Return(Some(err_v)));
                b.finish()
            };

        // Positive: fast Ok + cold Err(format!(...))
        let f_cold_err = build_result_fn(301, true, false, false);
        let looping = IndexVec::from(Cfg::of(&f_cold_err).looping_blocks());
        let cold = cold_diverging_blocks(&f_cold_err, &looping);
        assert!(!cold[RBlockId(0)], "ENTRY must never be cold");
        assert!(!cold[RBlockId(1)], "Ok fast path must never be cold");
        assert!(cold[RBlockId(2)], "Err format prelude block must be cold");
        assert!(cold[RBlockId(3)], "Err format body block must be cold");
        assert!(cold[RBlockId(4)], "Err return block must be cold");
        assert!(
            callee_is_inline_leaf(&f_cold_err),
            "calls confined to cold Err(format!) blocks must still qualify as inline leaf"
        );
        let hot_bytes = callee_cold_block_hot_bytes(&f_cold_err, 900);
        assert!(
            (300..450).contains(&hot_bytes),
            "expected discounted hot bytes in 300..450 for 900 B callee, got {hot_bytes}"
        );
        // Oversized callee (> 2_048 B) fails closed with zero discount.
        assert_eq!(callee_cold_block_hot_bytes(&f_cold_err, 2_049), 2_049);

        // Negative 1: formatting on Ok path fails closed.
        let f_fmt_ok = build_result_fn(302, true, true, false);
        let cold_ok = cold_diverging_blocks(
            &f_fmt_ok,
            &IndexVec::from(Cfg::of(&f_fmt_ok).looping_blocks()),
        );
        assert!(
            cold_ok.iter().all(|&c| !c),
            "formatting on Ok path must fail closed (no cold blocks)"
        );

        // Negative 2: non-formatting fast Err path fails closed.
        let f_plain_err = build_result_fn(303, false, false, false);
        let cold_plain = cold_diverging_blocks(
            &f_plain_err,
            &IndexVec::from(Cfg::of(&f_plain_err).looping_blocks()),
        );
        assert!(
            cold_plain.iter().all(|&c| !c),
            "non-formatting Err path must fail closed"
        );

        // Negative 3: looping Err path fails closed.
        let f_loop_err = build_result_fn(304, true, false, true);
        let cold_loop = cold_diverging_blocks(
            &f_loop_err,
            &IndexVec::from(Cfg::of(&f_loop_err).looping_blocks()),
        );
        assert!(
            cold_loop.iter().all(|&c| !c),
            "looping Err path must fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests multi-layer transparent Rc/Arc/Option peeling and fail-closed indirect, union, and depth-limit rejections"
    )]
    fn fast_clone_native_vec_elem_peels_transparent_rc_and_fails_closed() {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::{DefinitionId, StandardOperation};
        use mires_object::jir::types::{
            AdtKind, EnumBoundaryKind, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey,
            HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
            PinnedBoundary, SpecializedEnumRepr, StructCandidate, StructMeta, TransparentField,
            TypeDescriptor, VariantDescriptor, VariantIdx,
        };
        use std::num::NonZeroU64;

        let mut interns = Interns::new();
        let s_rc = interns.intern_str("Rc");
        let s_node = interns.intern_str("Node");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_vec = interns.intern_str("Vec");
        let s_union = interns.intern_str("UnionNode");
        let s_plain = interns.intern_str("PlainNode");

        let u32_ty = TypeId(1);
        let raw_ptr_ty = TypeId(2);
        let rc_ty = TypeId(3);
        let node_ty = TypeId(4);
        let opt_node_ty = TypeId(5);
        let union_node_ty = TypeId(6);
        let plain_node_ty = TypeId(7);
        let slice_node_ty = TypeId(8);
        let ref_slice_node_ty = TypeId(9);
        let vec_node_ty = TypeId(10);

        let mk_d = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool| {
            let mut js = JsFacts::plain(id);
            js.is_indirect = is_indirect;
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::MIN),
                js,
            }
        };

        let mut u32_d = mk_d(
            u32_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        );
        u32_d.js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.types.insert(u32_d);
        interns.types.insert(mk_d(
            raw_ptr_ty,
            TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: false,
            },
            4,
            false,
        ));
        let mut rc_d = mk_d(
            rc_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: vec![u32_ty],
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
            4,
            false,
        );
        rc_d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: raw_ptr_ty,
        });
        rc_d.js.peeled = raw_ptr_ty;
        interns.types.insert(rc_d);

        let mut node_d = mk_d(
            node_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: rc_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            false,
        );
        node_d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: rc_ty,
        });
        node_d.js.peeled = raw_ptr_ty;
        interns.types.insert(node_d);

        let mut opt_d = mk_d(
            opt_node_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                args: vec![node_ty],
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
                                key: FieldKey::Index(0),
                                ty: node_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..mires_object::jir::types::EnumMeta::default()
                    },
                },
            },
            4,
            false,
        );
        opt_d.js.peeled = opt_node_ty;
        interns.types.insert(opt_d);
        interns.types.set_specialized_enum_repr(
            opt_node_ty,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );

        let mut union_d = mk_d(
            union_node_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 4,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_union,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: rc_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            false,
        );
        union_d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: rc_ty,
        });
        union_d.js.crosses_transparent_union = true;
        interns.types.insert(union_d);

        // Non-transparent indirect struct MUST fail closed.
        interns.types.insert(mk_d(
            plain_node_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 5,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_plain,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: rc_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        ));

        interns
            .types
            .insert(mk_d(slice_node_ty, TypeKind::Slice(node_ty), 0, false));
        interns.types.insert(mk_d(
            ref_slice_node_ty,
            TypeKind::Reference {
                pointee: slice_node_ty,
                mutable: false,
            },
            8,
            false,
        ));
        interns.types.insert(mk_d(
            vec_node_ty,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 6,
                },
                args: vec![node_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            12,
            true,
        ));

        assert!(
            is_fast_clone_native_vec_elem(&interns.types, &interns, node_ty),
            "transparent struct wrapping Rc must qualify as fast-clone vec elem"
        );
        assert!(
            is_fast_clone_native_vec_elem(&interns.types, &interns, opt_node_ty),
            "NullNiche Option<Node(Rc)> must qualify as fast-clone vec elem"
        );
        assert!(
            is_intercepted_native_vec_method_site(
                &interns,
                StandardOperation::SliceToVec,
                &[ref_slice_node_ty],
                Some(vec_node_ty),
            ),
            "<[Node]>::to_vec must be protected from post-repr Phase O inlining"
        );
        assert!(
            !is_fast_clone_native_vec_elem(&interns.types, &interns, union_node_ty),
            "transparent union wrapper must fail closed"
        );
        assert!(
            !is_fast_clone_native_vec_elem(&interns.types, &interns, plain_node_ty),
            "indirect non-transparent struct must fail closed"
        );
    }
}
