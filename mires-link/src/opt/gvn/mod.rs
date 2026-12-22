//! Dominator-tree Global Value Numbering (GVN), pure-load CSE, and dominated-guard propagation
//! over JIR-R SSA.
//!
//! Performs a single iterative pre-order walk over the dominator tree with scoped undo-log tables:
//!
//! 1. **Pure SSA Expression GVN**: deduplicates purely functional, non-trapping ops (`Binary`,
//!    `Unary`, numeric/subtype `Cast`, direct non-cloned `Copy`, and `PtrMetadata` of `SliceView`),
//!    canonicalizing commutative symmetric ops (`Add`, `Mul`, `BitAnd`, `BitOr`, `BitXor`, `Eq`,
//!    `Ne`) and normalizing scalar constant operands without un-inlining `Const` literals.
//! 2. **Pure Memory/Field Load CSE**: deduplicates `Deref` (resolving `BorrowView` chains into
//!    canonical place paths without sharing view values themselves), `Field`, `Discriminant`,
//!    `CellLoad`, and read-only standard container accessors (`Vec::len`, `Vec::as_slice`,
//!    `String::len`, etc.). Conservatively clears the load table on multi-predecessor blocks
//!    (merges / loop headers), `Invoke` unwind edges, and any operation that may mutate memory
//!    (consulting [`crate::lower::semantic_ops`] and optional interprocedural
//!    [`EffectsSummaries`]).
//! 3. **Dominated-Guard Propagation**: tracks exact values established by single-predecessor
//!    `RTerm::Switch` edges and `plain_ops` `OpKind::Assert` guards (plus boolean `UnaryOp::Not`
//!    and integer complementary comparisons) to fold dominated redundant `RTerm::Switch`
//!    terminators into `RTerm::Goto` with [`ClosedWitness::BranchFold`] evidence.
//!
//! Replaced ops are left for `opt::dce` to sweep and compact, preserving value numbering until
//! cleanup. No moved or in-place-mutated value is ever recorded or substituted, guaranteeing
//! `Func::verify` preservation.

mod guards;
mod key;
mod memory;
mod rewrite;
mod scoped;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use mires_object::index_vec::IndexVec;

use crate::analysis::effects::{is_js_string_ty, Summaries as EffectsSummaries};
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, FuncMut, OpKind, RBlockId, RTerm, ValueId};
use crate::jir::semantic::{BinaryOp, CallSemantic, CastKind, HostPayload, UnaryOp};
use crate::jir::TypeTable;

use super::cfg::Cfg;
use super::dynamic_witness;
use super::witness::{ClosedWitness, IntBytes};

use self::key::{PureBinOp, PureCastKind};
use self::rewrite::{GvnScopeMark, GvnState};
use self::scoped::{ScopedDenseMap, ScopedMap};

pub(super) use key::{
    is_cse_result_ty, is_pure_str_to_bytes_cast, peeled_desc, OperandKey, PlaceRoot, ProjKey,
    StdReadOp,
};
pub(super) use memory::{
    is_safe_ref_place, may_mutate_memory, normalize_place_path, places_provably_disjoint,
    scan_defs_and_flags, DefsTable, FLAG_EXCLUDED, FLAG_MUTATED, FLAG_WRITTEN,
};

/// Fast O(Ops), zero-allocation pre-check: returns `false` when `func` cannot possibly trigger
/// any GVN expression deduplication, pure-load CSE, direct identity substitution, or dominated
/// switch fold.
fn has_gvn_work(func: &Func, table: &TypeTable) -> bool {
    let entry_params = func.params();
    let mut bin_ops = 0u8;
    let mut un_ops = 0u8;
    let mut vtable_eq_ops = 0u8;
    let mut cast_ops = 0u8;
    let mut place_loads = 0u8;
    let mut discr_ops = 0u8;
    let mut std_reads = 0u8;
    let mut js_str_ops = 0u8;
    let mut host_preds = 0u8;
    let mut has_slice_view = false;
    let mut has_ptr_metadata = false;
    let mut has_eq_ne = false;
    let mut switches = 0u8;
    let mut asserts = 0u8;

    for (block_idx, block) in func.blocks.iter().enumerate() {
        if block_idx > 0 && block.params.len() >= 2 {
            return true;
        }
        if matches!(block.term, RTerm::Switch { .. }) {
            switches = switches.saturating_add(1);
            if switches >= 2 || asserts >= 1 || has_eq_ne || host_preds >= 1 {
                return true;
            }
        }
        for op in &block.plain_ops {
            match &op.kind {
                OpKind::Assert { .. } => {
                    asserts = 1;
                    if switches >= 1 || has_eq_ne || host_preds >= 1 {
                        return true;
                    }
                }
                OpKind::SliceView { .. } => {
                    has_slice_view = true;
                    if has_ptr_metadata {
                        return true;
                    }
                }
                OpKind::Intrinsic { args, .. } if args.len() == 2 && op.result.is_some() => {
                    has_slice_view = true;
                    if has_ptr_metadata {
                        return true;
                    }
                }
                OpKind::Copy(src) if op.result.is_some() && !entry_params.contains(src) => {
                    return true;
                }
                OpKind::Binary { op: bin, .. }
                    if op.result.is_some() && PureBinOp::from_binary(*bin).is_some() =>
                {
                    if matches!(bin, BinaryOp::Eq | BinaryOp::Ne) {
                        has_eq_ne = true;
                        if switches >= 1 || asserts >= 1 {
                            return true;
                        }
                    }
                    bin_ops += 1;
                    if bin_ops >= 2 {
                        return true;
                    }
                }
                OpKind::Unary { op: un, .. } if op.result.is_some() => {
                    if *un == UnaryOp::PtrMetadata {
                        has_ptr_metadata = true;
                        if has_slice_view {
                            return true;
                        }
                    }
                    un_ops += 1;
                    if un_ops >= 2 {
                        return true;
                    }
                }
                OpKind::VtableEq { .. } if op.result.is_some() => {
                    vtable_eq_ops = vtable_eq_ops.saturating_add(1);
                    if vtable_eq_ops >= 2 || switches >= 1 || asserts >= 1 {
                        return true;
                    }
                }
                OpKind::Cast { kind, from, to, .. }
                    if op.result.is_some()
                        && PureCastKind::from_cast_typed(table, *kind, *from, *to).is_some() =>
                {
                    if matches!(kind, CastKind::IntToInt | CastKind::Subtype) && from == to {
                        return true;
                    }
                    cast_ops += 1;
                    if cast_ops >= 2 {
                        return true;
                    }
                }
                OpKind::Deref(_) | OpKind::Field { .. } | OpKind::CellLoad(_)
                    if op.result.is_some() =>
                {
                    place_loads += 1;
                    if place_loads >= 2 {
                        return true;
                    }
                }
                OpKind::StoreThrough { .. } => {
                    place_loads += 1;
                    if place_loads >= 2 {
                        return true;
                    }
                }
                OpKind::Discriminant(_) if op.result.is_some() => {
                    discr_ops += 1;
                    if discr_ops >= 2 {
                        return true;
                    }
                }
                OpKind::NativeMap(m)
                    if op.result.is_some()
                        && matches!(
                            m.action,
                            mires_jir_ssa::repr::NativeMapAction::Len { .. }
                                | mires_jir_ssa::repr::NativeMapAction::IsEmpty { .. }
                                | mires_jir_ssa::repr::NativeMapAction::Has { .. }
                                | mires_jir_ssa::repr::NativeMapAction::Probe { .. }
                                | mires_jir_ssa::repr::NativeMapAction::SlotIsHit { .. }
                                | mires_jir_ssa::repr::NativeMapAction::SlotReadVal { .. }
                                | mires_jir_ssa::repr::NativeMapAction::Tier1Field { .. }
                        ) =>
                {
                    std_reads += 1;
                    if std_reads >= 2 {
                        return true;
                    }
                }
                OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    args,
                    ..
                } if op.result.is_some()
                    && args.len() == 1
                    && StdReadOp::from_standard(*std_op).is_some() =>
                {
                    std_reads += 1;
                    if std_reads >= 2 {
                        return true;
                    }
                }
                OpKind::Call {
                    semantic: CallSemantic::Host(HostPayload::Extern(_)),
                    args,
                    ..
                } if op.result.is_some()
                    && matches!(args.len(), 1 | 2)
                    && is_js_string_ty(table, func.values[args[0]].ty) =>
                {
                    js_str_ops += 1;
                    if js_str_ops >= 2 {
                        return true;
                    }
                }
                OpKind::Call {
                    semantic: CallSemantic::Host(HostPayload::Marker { .. }),
                    args,
                    ..
                } if op.result.is_some() && args.len() == 1 => {
                    host_preds = host_preds.saturating_add(1);
                    if host_preds >= 2 || switches >= 1 || asserts >= 1 {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Runs GVN, pure-load CSE, and dominated-guard propagation without interned names or witness
/// output. Production callers use [`run_with_interns_and_effects`].
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "default-interns GVN wrapper used by unit tests")
)]
pub fn run(func: &mut Func, table: &TypeTable, effects: Option<&EffectsSummaries>) -> bool {
    run_with_interns_and_effects(func, table, None, effects, &mut Vec::new())
}

/// Runs GVN, pure-load CSE, and dominated-guard propagation over `func` in place, consulting
/// `interns` and interprocedural `effects` for read-only calls/intrinsics and recording
/// [`ClosedWitness::BranchFold`] for any folded dominated `Switch`.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "default-shadow GVN wrapper used by unit tests and direct callers"
    )
)]
pub fn run_with_interns_and_effects(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    witnesses: &mut Vec<ClosedWitness>,
) -> bool {
    run_with_dynamic_witness(
        func,
        table,
        interns,
        effects,
        witnesses,
        dynamic_witness::enabled(),
    )
}

/// Runs GVN with explicit control over dynamic shadow witness emission (`MIRES_DYNAMIC_WITNESS=1`).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "raw &mut Func GVN wrapper used by unit tests, dynamic_witness, and ssa_fuzz"
    )
)]
pub(crate) fn run_with_dynamic_witness(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    witnesses: &mut Vec<ClosedWitness>,
    emit_dynamic_witness: bool,
) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| {
        run_tracked_with_dynamic_witness(
            fm,
            table,
            interns,
            effects,
            witnesses,
            emit_dynamic_witness,
        )
    });
    changed
}

/// Dirty-tracking [`FuncMut`] entry point for GVN with explicit dynamic shadow witness control.
pub(crate) fn run_tracked_with_dynamic_witness(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    effects: Option<&EffectsSummaries>,
    witnesses: &mut Vec<ClosedWitness>,
    emit_dynamic_witness: bool,
) -> bool {
    if func.blocks.is_empty() || !has_gvn_work(func, table) {
        return false;
    }

    let shadow_protected = if emit_dynamic_witness {
        dynamic_witness::collect_shadow_protected(func, interns)
    } else {
        dynamic_witness::ShadowProtected::default()
    };
    let bool_ty = emit_dynamic_witness
        .then(|| dynamic_witness::find_bool_ty(table))
        .flatten();

    let multi_block = func.blocks.len() > 1;
    let (defs, val_flags) = scan_defs_and_flags(func);
    let n_values = func.values.len();

    let mut state = GvnState {
        table,
        interns,
        effects,
        defs,
        val_flags,
        exprs: ScopedMap::new(multi_block),
        loads: ScopedMap::new(multi_block),
        deref_alias: ScopedMap::new(multi_block),
        known_val: ScopedDenseMap::new(n_values, multi_block),
        known_host_obj: ScopedDenseMap::new(n_values, multi_block),
        subst: ScopedDenseMap::new(n_values, multi_block),
        dead_stores: BTreeMap::new(),
        emit_dynamic_witness,
        bool_ty,
        shadow_blocks: shadow_protected.blocks,
        shadow_vals: shadow_protected.values,
        shadow_checks: Vec::new(),
        changed: false,
    };

    if !multi_block {
        state.process_block(func, RBlockId(0), witnesses);
    } else {
        walk_dominator_tree(&mut state, func, witnesses);
    }

    state.sweep_dead_stores(func);
    if !state.shadow_checks.is_empty()
        && dynamic_witness::materialize_gvn_checks(
            func.raw_mut(),
            table,
            interns,
            state.shadow_checks,
        )
    {
        state.changed = true;
    }
    state.changed
}

fn walk_dominator_tree(
    state: &mut GvnState<'_>,
    func: &mut FuncMut<'_>,
    witnesses: &mut Vec<ClosedWitness>,
) {
    let cfg = Cfg::of(func);
    let mut dom_children: IndexVec<RBlockId, Vec<RBlockId>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());
    for &bb in &cfg.doms.rpo {
        if let Some(idom) = cfg.doms.idom[bb] {
            dom_children[idom].push(bb);
        }
    }

    enum Frame {
        Enter {
            bb: RBlockId,
            edge_fact: Option<(ValueId, u128, IntBytes)>,
            clear_loads: bool,
        },
        Exit(GvnScopeMark),
    }

    let mut stack = Vec::with_capacity(cfg.doms.rpo.len().min(64) * 2);
    stack.push(Frame::Enter {
        bb: RBlockId(0),
        edge_fact: None,
        clear_loads: true,
    });

    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Exit(mark) => state.rollback(mark),
            Frame::Enter {
                bb,
                edge_fact,
                clear_loads,
            } => {
                stack.push(Frame::Exit(state.mark()));

                if clear_loads {
                    state.clear_loads();
                }
                if let Some((scrut_key, bits, bytes)) = edge_fact {
                    state.record_known_value(func, scrut_key, bits, bytes);
                }
                state.unify_lockstep_iv_params(func, &cfg, bb);

                state.process_block(func, bb, witnesses);

                for &child in dom_children[bb].iter().rev() {
                    let is_single_pred = {
                        let mut preds = cfg.reachable_preds(child);
                        matches!(
                            (preds.next(), preds.next()),
                            (Some(pred), None) if pred == bb
                        )
                    };
                    let is_invoke_unwind = matches!(
                        &func.blocks[bb].term,
                        RTerm::Invoke { normal, .. } if normal.block != child
                    );
                    let child_edge_fact = if is_single_pred {
                        state.switch_edge_fact(func, bb, child)
                    } else {
                        None
                    };
                    stack.push(Frame::Enter {
                        bb: child,
                        edge_fact: child_edge_fact,
                        clear_loads: !is_single_pred || is_invoke_unwind,
                    });
                }
            }
        }
    }
}
