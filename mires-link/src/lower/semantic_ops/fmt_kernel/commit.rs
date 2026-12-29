//! SSA rewriting, dead-spine sweeping, and `Carrier::FmtKernel` commit pass.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    CallLikeThrowingOpKind, Carrier, CellId, Func, OpKind, RBlockId, RCallee, Root, ThrowingOpMut,
    ValueId,
};
use crate::jir::semantic::{BodySemantic, CallSemantic, DropGlue, StandardOperation};

use super::analyze::{analyze_universal, resolve_single_incoming_param, use_counts};
use super::dyn_write::{
    analyze_dyn_write_fmt_literals, analyze_fmt_write_cha, apply_dyn_write_fmt_literals,
};
use super::{write_ok_expr, SiteKind};

fn is_pure_spine_op(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Aggregate { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::Cast { .. }
            | OpKind::Field { .. }
    )
}

/// Collects every pure-op value (and any proven single-use `Deref(BorrowView(Value(args), []))`
/// listed in `dead_derefs` or single-predecessor block params in `dead_block_params`) transitively
/// feeding `roots` so disconnected `Arguments` array, `Placeholder`, `RawView`, `Transmute`, and
/// `Deref(BorrowView)` ops can be swept cleanly after site rewriting.
fn collect_pure_spine_candidates(
    func: &Func,
    roots: &[ValueId],
    dead_derefs: &BTreeSet<ValueId>,
    dead_block_params: &BTreeMap<ValueId, RBlockId>,
) -> BTreeSet<ValueId> {
    let mut defs: BTreeMap<ValueId, (RBlockId, usize)> = BTreeMap::new();
    for (b, block) in func.blocks.iter_enumerated() {
        for (i, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                defs.insert(res, (b, i));
            }
        }
    }
    let mut candidates = BTreeSet::new();
    let mut seen_params = BTreeSet::new();
    let mut work: Vec<ValueId> = roots.to_vec();
    while let Some(v) = work.pop() {
        if dead_block_params.contains_key(&v) {
            if seen_params.insert(v) {
                if let Some((_, arg)) = resolve_single_incoming_param(func, v) {
                    work.push(arg);
                }
            }
            continue;
        }
        let Some(&(b, i)) = defs.get(&v) else {
            continue;
        };
        let Some(op) = func.blocks[b].op(i) else {
            continue;
        };
        let sweepable = is_pure_spine_op(&op.kind)
            || (dead_derefs.contains(&v) && matches!(op.kind, OpKind::Deref(_)));
        if !sweepable || !candidates.insert(v) {
            continue;
        }
        op.kind.for_each_use(|u| work.push(u));
    }
    candidates
}

/// Deletes unused pure `plain_ops` (plus proven `dead_derefs`, `dead_cells` stores/noop drops,
/// and 0-use `dead_block_params`) whose results are in `candidates` until fixpoint, then compacts
/// the deleted values out of `func.values` so `verify_carriers` sees no orphaned `ValueDef`s.
fn sweep_dead_spine_ops(
    func: &mut Func,
    candidates: &BTreeSet<ValueId>,
    dead_derefs: &BTreeSet<ValueId>,
    dead_calls: &BTreeSet<ValueId>,
    dead_block_params: &BTreeMap<ValueId, RBlockId>,
    dead_cells: &BTreeSet<CellId>,
) {
    if candidates.is_empty()
        && dead_calls.is_empty()
        && dead_block_params.is_empty()
        && dead_cells.is_empty()
    {
        return;
    }
    let mut dead = BTreeSet::new();
    loop {
        let uses = use_counts(func);
        let live_cells: BTreeSet<CellId> = if dead_cells.is_empty() {
            BTreeSet::new()
        } else {
            let mut live = BTreeSet::new();
            for block in &func.blocks {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::CellLoad(c)
                        | OpKind::BorrowView {
                            root: Root::Cell(c),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            ..
                        } if dead_cells.contains(c) => {
                            live.insert(*c);
                        }
                        OpKind::Drop {
                            root: Root::Cell(c),
                            glue,
                            ..
                        } if dead_cells.contains(c) && !matches!(glue, DropGlue::None) => {
                            live.insert(*c);
                        }
                        _ => {}
                    }
                }
            }
            live
        };
        let mut removed_any = false;
        for block in &mut func.blocks {
            block.plain_ops.retain(|op| {
                if let Some(res) = op.result {
                    let sweepable = (candidates.contains(&res)
                        && (is_pure_spine_op(&op.kind)
                            || (dead_derefs.contains(&res)
                                && matches!(op.kind, OpKind::Deref(_)))))
                        || (dead_calls.contains(&res) && matches!(op.kind, OpKind::Call { .. }));
                    if uses.get(&res).copied().unwrap_or(0) == 0 && sweepable {
                        dead.insert(res);
                        removed_any = true;
                        return false;
                    }
                } else if !dead_cells.is_empty() {
                    let dead_cell_op = match &op.kind {
                        OpKind::CellStore { cell, .. } => {
                            dead_cells.contains(cell) && !live_cells.contains(cell)
                        }
                        OpKind::Drop {
                            root: Root::Cell(cell),
                            glue: DropGlue::None,
                            ..
                        } => dead_cells.contains(cell) && !live_cells.contains(cell),
                        _ => false,
                    };
                    if dead_cell_op {
                        removed_any = true;
                        return false;
                    }
                }
                true
            });
        }
        for (&param_val, &blk_id) in dead_block_params {
            if uses.get(&param_val).copied().unwrap_or(0) != 0 {
                continue;
            }
            let Some(pos) = func.blocks[blk_id]
                .params
                .iter()
                .position(|&p| p == param_val)
            else {
                continue;
            };
            func.blocks[blk_id].params.remove(pos);
            for block in &mut func.blocks {
                block.term.edges_mut(|target, args| {
                    if *target == blk_id && pos < args.len() {
                        args.remove(pos);
                    }
                });
            }
            dead.insert(param_val);
            removed_any = true;
        }
        if !removed_any {
            break;
        }
    }
    if !dead.is_empty() {
        crate::lower::ssa::compact_values(func, &dead);
    }
}

/// After rewriting the constructors, sweep the old argument and placeholder
/// operations so no erased raw references to native strings survive.
pub(crate) fn commit_universal_native_string_sites<S: mires_jir_ssa::repr::FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<crate::jir::repr::VerifiedFunc<S>, Decline>>,
    live: &BTreeSet<JsName>,
    skip: &BTreeSet<JsName>,
    items: &crate::lower::js::host::ItemIndex,
) -> BTreeSet<JsName> {
    commit_universal_native_string_sites_impl(table, funcs, live, skip, items, None)
}

/// Partition-local variant of [`commit_universal_native_string_sites`] that consults
/// `interns_override` (e.g. post-inline `part_interns` not yet written back to `table`) before
/// falling back to `table[name].jir.interns()`.
pub(crate) fn commit_universal_native_string_sites_with_interns<
    S: mires_jir_ssa::repr::FuncStage,
>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<crate::jir::repr::VerifiedFunc<S>, Decline>>,
    live: &BTreeSet<JsName>,
    skip: &BTreeSet<JsName>,
    items: &crate::lower::js::host::ItemIndex,
    interns_override: &BTreeMap<JsName, Arc<Interns>>,
) -> BTreeSet<JsName> {
    commit_universal_native_string_sites_impl(
        table,
        funcs,
        live,
        skip,
        items,
        Some(interns_override),
    )
}

fn commit_universal_native_string_sites_impl<S: mires_jir_ssa::repr::FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<crate::jir::repr::VerifiedFunc<S>, Decline>>,
    live: &BTreeSet<JsName>,
    skip: &BTreeSet<JsName>,
    items: &crate::lower::js::host::ItemIndex,
    interns_override: Option<&BTreeMap<JsName, Arc<Interns>>>,
) -> BTreeSet<JsName> {
    let fmt_write_cha = analyze_fmt_write_cha(table, funcs, items);
    let mut touched = BTreeSet::new();
    for (name, entry) in funcs.iter_mut() {
        if !live.contains(name) || skip.contains(name) {
            continue;
        }
        let Ok(func) = entry else {
            continue;
        };
        let Some(link_item) = table.get(name) else {
            continue;
        };
        if !matches!(
            link_item.jir.semantic(),
            Some(BodySemantic::Ordinary | BodySemantic::JsExport | BodySemantic::JsExportUnchecked)
        ) {
            continue;
        }
        let Some(interns) = interns_override
            .and_then(|overrides| overrides.get(name).map(Arc::as_ref))
            .or_else(|| link_item.jir.interns())
        else {
            continue;
        };
        let sites = analyze_universal(func, interns, table, items);
        let dyn_sites = fmt_write_cha
            .as_ref()
            .map(|cha| analyze_dyn_write_fmt_literals(func, interns, table, items, cha))
            .unwrap_or_default();
        if sites.is_empty() && dyn_sites.is_empty() {
            continue;
        }
        let rewrite_res = func.clone().try_commit_carriers_with_interns(
            interns,
            mires_jir_ssa::repr::CarrierCommit::allowing(Carrier::FmtKernel),
            |fm| {
                let candidate = fm.raw_mut();
                let mut applied_any = false;
                let mut prune_roots = Vec::new();
                let mut dead_derefs = BTreeSet::new();
                let mut dead_calls = BTreeSet::new();
                let mut dead_block_params = BTreeMap::new();
                let mut dead_cells = BTreeSet::new();
                for site in &sites {
                    if candidate.values[site.args_value].carrier != Carrier::Baseline {
                        continue;
                    }
                    // Pre-check that `write_fmt`'s return type is the canonical
                    // `Result<(), fmt::Error>` so `intercept` can never decline later in Phase C.
                    if let SiteKind::WriteFmt {
                        result: Some(res), ..
                    } = site.kind
                    {
                        let res_ty = candidate.values[res].ty;
                        if write_ok_expr(&interns.types, interns, res_ty).is_err() {
                            continue;
                        }
                    }
                    // Capture pre-rewrite operands of the `Arguments` / `Argument` constructors so
                    // any disconnected array / `Placeholder` / `RawView` / `Transmute` ops are
                    // swept cleanly.
                    if let Some(op) = candidate.blocks[site.new_call.0].op(site.new_call.1) {
                        op.kind.for_each_use(|v| prune_roots.push(v));
                    }
                    for &pos in &site.display_calls {
                        if let Some(op) = candidate.blocks[pos.0].op(pos.1) {
                            op.kind.for_each_use(|v| prune_roots.push(v));
                        }
                    }
                    for &(rename, _) in &site.renames {
                        prune_roots.push(rename);
                    }
                    if !site.dead_cells.is_empty() {
                        dead_cells.extend(site.dead_cells.iter().copied());
                        for block in &candidate.blocks {
                            for op in &block.plain_ops {
                                if let OpKind::CellStore { cell, v } = op.kind {
                                    if site.dead_cells.contains(&cell) {
                                        prune_roots.push(v);
                                    }
                                }
                            }
                        }
                    }

                    // Rewrite each argument constructor (`Argument::new_*` call or MIR-inlined
                    // `Argument` aggregate) into a direct `RCallee::Nop` `FormatArgumentNew*`
                    // taking `&T` directly.
                    for (pos, arg) in site.display_calls.iter().zip(&site.args) {
                        if let Some(mut op) = candidate.blocks[pos.0].op_mut(pos.1) {
                            op.set_call_like_kind(CallLikeThrowingOpKind::Call {
                                callee: RCallee::Nop,
                                args: vec![arg.reference],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Standard(arg.format.standard_op()),
                            });
                        }
                        candidate.values[arg.value].carrier = Carrier::FmtKernel;
                    }

                    // Rewrite the `Arguments` constructor (`Arguments::new` call or MIR-inlined
                    // `Arguments` aggregate) into a flattened `RCallee::Nop` `FormatArgsNew` taking
                    // `[template_const, arg0, arg1, ...]` directly, bypassing the dead
                    // `[Argument; N]` array.
                    let mut flat_args = Vec::with_capacity(1 + site.args.len());
                    flat_args.push(site.template_value);
                    flat_args.extend(site.args.iter().map(|arg| arg.value));
                    if let Some(mut op) = candidate.blocks[site.new_call.0].op_mut(site.new_call.1)
                    {
                        op.set_call_like_kind(CallLikeThrowingOpKind::Call {
                            callee: RCallee::Nop,
                            args: flat_args,
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::FormatArgsNew),
                        });
                    }
                    candidate.values[site.args_value].carrier = Carrier::FmtKernel;

                    // Tag the consumer with its standard op so `prune_invoke` and `intercept`
                    // recognize it directly without requiring `ItemIndex`. When `dead_derefs` were
                    // peeled between `args_value` and the consumer (inlined `format` ->
                    // `format_inner`), wire the consumer directly to `site.args_value` so the
                    // intermediate `Copy`/`Deref`/`BorrowView` chain becomes 0-use and is swept
                    // cleanly.
                    if let Some(mut op) = candidate.blocks[site.consumer.0].op_mut(site.consumer.1)
                    {
                        if let Some(ThrowingOpMut::Call {
                            args: call_args,
                            semantic,
                            ..
                        }) = op.as_throwing_mut()
                        {
                            if !site.dead_derefs.is_empty() {
                                let arg_pos = match site.kind {
                                    SiteKind::ToString => 0,
                                    SiteKind::WriteFmt { .. } => 1,
                                };
                                if let Some(slot) = call_args.get_mut(arg_pos) {
                                    prune_roots.push(*slot);
                                    *slot = site.args_value;
                                }
                                dead_derefs.extend(site.dead_derefs.iter().copied());
                                for &(blk_id, param_val) in &site.dead_block_params {
                                    dead_block_params.insert(param_val, blk_id);
                                }
                            }
                            *semantic = CallSemantic::Standard(match site.kind {
                                SiteKind::ToString => StandardOperation::FormatArgsToString,
                                SiteKind::WriteFmt { .. } => StandardOperation::StringFmtWriteFmt,
                            });
                        }
                    }

                    for &(rename, renamed) in &site.renames {
                        candidate.values[rename].carrier = candidate.values[renamed].carrier;
                    }
                    applied_any = true;
                }
                applied_any |= fmt_write_cha.as_ref().is_some_and(|cha| {
                    apply_dyn_write_fmt_literals(
                        candidate,
                        func,
                        &dyn_sites,
                        cha,
                        &mut prune_roots,
                        &mut dead_calls,
                    )
                });
                if !applied_any {
                    return false;
                }
                let prune_candidates = collect_pure_spine_candidates(
                    func,
                    &prune_roots,
                    &dead_derefs,
                    &dead_block_params,
                );
                sweep_dead_spine_ops(
                    candidate,
                    &prune_candidates,
                    &dead_derefs,
                    &dead_calls,
                    &dead_block_params,
                    &dead_cells,
                );
                true
            },
        );
        if let Ok((verified, true, _)) = rewrite_res {
            *func = verified;
            touched.insert(name.clone());
        }
    }
    touched
}
