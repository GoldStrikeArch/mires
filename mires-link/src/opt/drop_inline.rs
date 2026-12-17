//! Post-representation `drop_glue` inlining and forwarding-wrapper collapse.
//!
//! Runs after `prune_drops` and before `o_group` (`inline` + `partial_escape` + `dce`) so live
//! `OpKind::Drop { glue: DropGlue::Direct(..) }` sites stop acting as opaque escape/call barriers:
//!
//! 1. **Tier A (all optimized profiles, cross-crate):** Collapses pure forwarding/field-drop
//!    `drop_glue` wrappers (`drop_A(p) { drop_B(p); }` or `drop_A(p) { drop_B(&mut p.f0); ... }`)
//!    directly into caller `OpKind::Drop` ops, eliminating wrapper calls and `{$b, $o}` field-view
//!    allocations.
//! 2. **Tier B (`ReleaseSpeed`, same- or compatible-universe):** Splices small, non-recursive,
//!    non-unwinding `drop_glue` bodies (`<= 6` blocks, `<= 28` ops) whose pointer parameter `p0` is
//!    used strictly through `[Proj::Deref, ...]` views/drops (or read-only `Deref(p0)` on empty
//!    paths) without introducing any `RawView`. This exposes RAII guard destructors
//!    (`RwLockReadGuard`, `RwLockWriteGuard`, `RefMut`, `Ref`, etc.) directly to `opt::inline` and
//!    `opt::partial_escape`.
//!
//! Every rewritten caller is transactionally verified under its observed carriers via
//! [`super::tx::try_rewrite_func`]; any failure rolls back that caller cleanly.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::analysis::type_escape::InternsKey;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    BlockTarget, CellId, Func, Op, OpKind, Proj, RBlock, RBlockId, RCallee, RTerm, Root,
    ThrowingOpMut, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    ConstTree, DirectItemRef, DropGlue, GlobalReference, ItemId, StaticStep, TypeId,
};
use crate::jir::types::{AdtKind, TypeKind, TypeTable};

use super::tx::{try_rewrite_func, TxOutcome};

const MAX_WRAPPER_DROPS: usize = 4;
const MAX_WRAPPER_ROUNDS: usize = 4;
const MAX_SPLICE_BLOCKS: usize = 6;
const MAX_SPLICE_OPS: usize = 28;
const MAX_CALLER_BLOCKS: usize = 400;
const MAX_CALLER_OPS: usize = 3_000;
const MAX_SPLICES_PER_CALLER: usize = 16;

/// One inner field-drop emitted by a pure forwarding `drop_glue` wrapper.
#[derive(Clone, Debug)]
struct WrapperDropStep {
    /// Field indices after the leading `Proj::Deref` on `p0`.
    fields: Vec<u32>,
    glue: WrapperDropGlue,
}

#[derive(Clone, Debug)]
enum WrapperDropGlue {
    None,
    Direct { item: ItemId, link_name: String },
}

/// Summary of an eligible `drop_glue` callee.
#[derive(Clone, Debug)]
enum DropCalleeKind {
    /// Pure 1-block wrapper forwarding to 0..=4 inner `OpKind::Drop` ops.
    Wrapper(Vec<WrapperDropStep>),
    /// Small multi-block `drop_glue` body eligible for Tier-B splicing under `ReleaseSpeed`.
    SmallBody {
        uses_deref_p0: bool,
        pointee_ty: TypeId,
    },
}

/// Runs `drop_inline` on a whole-program `&mut BTreeMap<JsName, LinkItem>` (monolithic driver).
///
/// Returns the set of caller names modified.
pub fn run<S>(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    live: &BTreeSet<JsName>,
    speed: bool,
) -> BTreeSet<JsName> {
    let mut part_interns: BTreeMap<JsName, Arc<Interns>> = BTreeMap::new();
    let modified = run_with_interns(table, &mut part_interns, funcs, Some(live), speed);
    if !part_interns.is_empty() {
        let mut by_universe: BTreeMap<InternsKey, Arc<Interns>> = BTreeMap::new();
        for (name, updated) in &part_interns {
            if let Some(uk) = table
                .get(name)
                .and_then(|i| i.jir.interns())
                .map(InternsKey::of)
            {
                by_universe.insert(uk, Arc::clone(updated));
            }
        }
        for item in table.values_mut() {
            let Some(uk) = item.jir.interns().map(InternsKey::of) else {
                continue;
            };
            if let Some(updated) = by_universe.get(&uk) {
                item.jir.use_shared_interns(Arc::clone(updated));
            }
        }
    }
    modified
}

/// Runs `drop_inline` with caller `Interns` overrides stored in `part_interns` (ThinLTO Stage 2).
///
/// Returns the set of caller names modified.
pub(crate) fn run_with_interns<S>(
    table: &BTreeMap<JsName, LinkItem>,
    part_interns: &mut BTreeMap<JsName, Arc<Interns>>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    target_callers: Option<&BTreeSet<JsName>>,
    speed: bool,
) -> BTreeSet<JsName> {
    let mut all_modified = BTreeSet::new();
    for round in 0..MAX_WRAPPER_ROUNDS {
        let allow_tier_b = speed && round < 2;
        let round_modified =
            run_one_round(table, part_interns, funcs, target_callers, allow_tier_b);
        if round_modified.is_empty() {
            break;
        }
        all_modified.extend(round_modified);
    }
    all_modified
}

fn lookup_interns<'a>(
    name: &JsName,
    table: &'a BTreeMap<JsName, LinkItem>,
    part_interns: &'a BTreeMap<JsName, Arc<Interns>>,
) -> Option<&'a Interns> {
    part_interns
        .get(name)
        .map(Arc::as_ref)
        .or_else(|| table.get(name).and_then(|i| i.jir.interns()))
}

fn run_one_round<S>(
    table: &BTreeMap<JsName, LinkItem>,
    part_interns: &mut BTreeMap<JsName, Arc<Interns>>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    target_callers: Option<&BTreeSet<JsName>>,
    allow_tier_b: bool,
) -> BTreeSet<JsName> {
    // 1. Classify all candidate `drop_glue` callees present in `funcs`.
    let mut candidates: BTreeMap<JsName, DropCalleeKind> = BTreeMap::new();
    for (name, res) in funcs.iter() {
        let Ok(vfunc) = res else {
            continue;
        };
        let Some(interns) = lookup_interns(name, table, part_interns) else {
            continue;
        };
        if let Some(kind) = classify_drop_callee(name, vfunc.as_func(), interns, allow_tier_b) {
            candidates.insert(name.clone(), kind);
        }
    }
    if candidates.is_empty() {
        return BTreeSet::new();
    }

    // 2. Determine callers to scan in deterministic order.
    let caller_names: Vec<JsName> = match target_callers {
        Some(targets) => targets
            .iter()
            .filter(|n| funcs.get(*n).is_some_and(Result::is_ok))
            .cloned()
            .collect(),
        None => funcs
            .iter()
            .filter(|(_, r)| r.is_ok())
            .map(|(n, _)| n.clone())
            .collect(),
    };

    let mut modified = BTreeSet::new();
    let mut pending_interns: BTreeMap<InternsKey, Interns> = BTreeMap::new();
    let mut updated_callers_by_universe: BTreeMap<InternsKey, Vec<JsName>> = BTreeMap::new();

    for caller_name in caller_names {
        let Some(Ok(caller_vfunc)) = funcs.get(&caller_name) else {
            continue;
        };
        let caller_func = caller_vfunc.as_func();
        let Some(base_interns) = lookup_interns(&caller_name, table, part_interns) else {
            continue;
        };
        let caller_uk = InternsKey::of(base_interns);
        let caller_interns_ref = pending_interns.get(&caller_uk).unwrap_or(base_interns);

        if !caller_references_any_candidate(caller_func, caller_interns_ref, &candidates) {
            continue;
        }

        // Snapshot working interns; `drop_inline` only appends strings (never mutates `types`),
        // so `caller_interns_ref.types` stays valid for `try_rewrite_func` verification.
        let mut working_interns = caller_interns_ref.clone();
        let mut interns_dirty = false;

        let outcome = try_rewrite_func::<_, S>(
            caller_vfunc,
            &caller_interns_ref.types,
            |rewritten| {
                rewrite_caller(
                    &caller_name,
                    rewritten,
                    &mut working_interns,
                    &mut interns_dirty,
                    table,
                    part_interns,
                    funcs,
                    &candidates,
                )
            },
            |_, _| true,
        );

        if let TxOutcome::Committed {
            func: rewritten, ..
        } = outcome
        {
            if interns_dirty {
                pending_interns.insert(caller_uk, working_interns);
                updated_callers_by_universe
                    .entry(caller_uk)
                    .or_default()
                    .push(caller_name.clone());
            }
            funcs.insert(caller_name.clone(), Ok(rewritten));
            modified.insert(caller_name);
        }
    }

    // 3. Propagate any modified shared `Interns` universes to all items in `part_interns` that
    //    shared that universe so sibling items stay synchronized.
    if !updated_callers_by_universe.is_empty() {
        let shared: BTreeMap<InternsKey, Arc<Interns>> = updated_callers_by_universe
            .keys()
            .filter_map(|uk| Some((*uk, Arc::new(pending_interns.remove(uk)?))))
            .collect();
        let mut to_update: Vec<(JsName, Arc<Interns>)> = Vec::new();
        for name in funcs.keys() {
            if let Some(uk) = lookup_interns(name, table, part_interns).map(InternsKey::of) {
                if let Some(arc) = shared.get(&uk) {
                    to_update.push((name.clone(), Arc::clone(arc)));
                }
            }
        }
        for (name, arc) in to_update {
            part_interns.insert(name, arc);
        }
    }

    modified
}

fn caller_references_any_candidate(
    func: &Func,
    interns: &Interns,
    candidates: &BTreeMap<JsName, DropCalleeKind>,
) -> bool {
    func.blocks.iter().any(|b| {
        b.all_ops().any(|op| {
            let OpKind::Drop {
                glue: DropGlue::Direct(target),
                ..
            } = &op.kind
            else {
                return false;
            };
            interns
                .str(target.link_name)
                .is_some_and(|s| candidates.contains_key(s))
        })
    })
}

fn collect_p0_aliases(func: &Func, p0: ValueId) -> BTreeSet<ValueId> {
    let mut aliases = BTreeSet::new();
    aliases.insert(p0);
    loop {
        let mut grew = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                if let (Some(res), OpKind::Copy(src) | OpKind::Move(src)) = (op.result, &op.kind) {
                    if aliases.contains(src) && aliases.insert(res) {
                        grew = true;
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }
    aliases
}

fn classify_drop_callee(
    name: &JsName,
    func: &Func,
    interns: &Interns,
    allow_tier_b: bool,
) -> Option<DropCalleeKind> {
    if func.blocks.is_empty() || func.sig.arguments.len() != 1 {
        return None;
    }
    let entry_params = &func.blocks[RBlockId(0)].params;
    if entry_params.len() != 1 {
        return None;
    }
    let p0 = entry_params[0];
    let p0_ty = func.values[p0].ty;
    let pointee_ty = match &interns.types.get(interns.types.peeled(p0_ty))?.kind {
        TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. } => *pointee,
        _ => return None,
    };

    let aliases = collect_p0_aliases(func, p0);

    // Check Tier A: single-block pure forwarding/field-drop wrapper.
    if func.blocks.len() == 1
        && func.cells.is_empty()
        && matches!(func.blocks[RBlockId(0)].term, RTerm::Return(_))
    {
        if let Some(steps) = try_classify_wrapper(name, func, interns, &aliases) {
            return Some(DropCalleeKind::Wrapper(steps));
        }
    }

    if !allow_tier_b {
        return None;
    }
    if func.blocks.len() > MAX_SPLICE_BLOCKS {
        return None;
    }
    let total_ops: usize = func.blocks.iter().map(|b| b.op_count()).sum();
    if total_ops > MAX_SPLICE_OPS {
        return None;
    }

    let mut uses_deref_p0 = false;
    let mut has_mut_borrow_of_p0 = false;

    for block in &func.blocks {
        // Reject Invoke, Throw, and any terminator referencing p0_aliases.
        match &block.term {
            RTerm::Invoke { .. } | RTerm::Throw(_) => return None,
            RTerm::Return(_) | RTerm::Unreachable | RTerm::Goto(_) | RTerm::Switch { .. } => {}
        }
        let mut term_uses_alias = false;
        block.term.for_each_use(|v| {
            if aliases.contains(&v) {
                term_uses_alias = true;
            }
        });
        if term_uses_alias {
            return None;
        }

        for op in &block.plain_ops {
            // Reject ops that cannot be safely remapped across universes without full metadata
            // import (host blocks, raw byte blobs, indirect fn sigs, tracked caller locations).
            match &op.kind {
                OpKind::Host { .. } => return None,
                OpKind::Call {
                    callee,
                    track_caller,
                    semantic,
                    ..
                } => {
                    if semantic.is_host()
                        || !matches!(
                            track_caller,
                            CallerLocation::None | CallerLocation::NotTracked
                        )
                    {
                        return None;
                    }
                    match callee {
                        RCallee::Direct { link_name, .. } => {
                            if interns.str(*link_name) == Some(name.as_str()) {
                                return None;
                            }
                        }
                        RCallee::Nop | RCallee::Runtime { .. } => {}
                        RCallee::Indirect { .. }
                        | RCallee::Virtual { .. }
                        | RCallee::Foreign { .. } => return None,
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } if interns.str(target.link_name) == Some(name.as_str()) => {
                    return None;
                }
                _ => {}
            }

            // Validate every use of any alias of `p0`.
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if aliases.contains(src) => {}
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable,
                } if aliases.contains(v) => {
                    if !matches!(path.first(), Some(Proj::Deref)) {
                        return None;
                    }
                    if path_uses_any(path, &aliases) {
                        return None;
                    }
                    if *mutable {
                        has_mut_borrow_of_p0 = true;
                    }
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    ..
                } if aliases.contains(v) => {
                    if !matches!(path.first(), Some(Proj::Deref)) {
                        return None;
                    }
                    if path_uses_any(path, &aliases) {
                        return None;
                    }
                }
                OpKind::Deref(v) if aliases.contains(v) => {
                    uses_deref_p0 = true;
                }
                other => {
                    let mut bad = false;
                    other.for_each_use(|v| {
                        if aliases.contains(&v) {
                            bad = true;
                        }
                    });
                    if bad {
                        return None;
                    }
                }
            }
        }
    }

    // If `Deref(p0)` is combined with a mutable borrow of `p0`, a read after a write would not
    // observe the write if lowered as direct value substitution; fail closed.
    if uses_deref_p0 && has_mut_borrow_of_p0 {
        return None;
    }

    Some(DropCalleeKind::SmallBody {
        uses_deref_p0,
        pointee_ty,
    })
}

fn path_uses_any(path: &[Proj], aliases: &BTreeSet<ValueId>) -> bool {
    path.iter().any(|p| match p {
        Proj::Index(v) => aliases.contains(v),
        Proj::Deref
        | Proj::Field { .. }
        | Proj::Downcast { .. }
        | Proj::ConstantIndex { .. }
        | Proj::Subslice { .. } => false,
    })
}

fn try_classify_wrapper(
    self_name: &JsName,
    func: &Func,
    interns: &Interns,
    aliases: &BTreeSet<ValueId>,
) -> Option<Vec<WrapperDropStep>> {
    let block = &func.blocks[RBlockId(0)];
    let mut steps = Vec::new();
    for op in &block.plain_ops {
        match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) if aliases.contains(src) => {}
            OpKind::Drop {
                root: Root::Value(v),
                path,
                glue,
            } if aliases.contains(v) => {
                if !matches!(path.first(), Some(Proj::Deref)) {
                    return None;
                }
                let mut fields = Vec::with_capacity(path.len().saturating_sub(1));
                for proj in &path[1..] {
                    match proj {
                        Proj::Field { field, .. } => fields.push(*field),
                        _ => return None,
                    }
                }
                let mapped_glue = match glue {
                    DropGlue::None => WrapperDropGlue::None,
                    DropGlue::Direct(target) => {
                        let s = interns.str(target.link_name)?;
                        if s == self_name.as_str() {
                            return None;
                        }
                        WrapperDropGlue::Direct {
                            item: target.item,
                            link_name: s.to_owned(),
                        }
                    }
                    DropGlue::Dynamic => return None,
                };
                steps.push(WrapperDropStep {
                    fields,
                    glue: mapped_glue,
                });
                if steps.len() > MAX_WRAPPER_DROPS {
                    return None;
                }
            }
            _ => return None,
        }
    }
    Some(steps)
}

#[expect(
    clippy::too_many_arguments,
    reason = "passes caller state, shared interns, and candidate maps directly without wrapper noise"
)]
fn rewrite_caller<S>(
    caller_name: &JsName,
    caller: &mut Func,
    caller_interns: &mut Interns,
    interns_dirty: &mut bool,
    table: &BTreeMap<JsName, LinkItem>,
    part_interns: &BTreeMap<JsName, Arc<Interns>>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    candidates: &BTreeMap<JsName, DropCalleeKind>,
) -> Option<u32> {
    let mut changed = 0u32;

    // Pass 1: Collapse Tier-A pure forwarding wrappers in place (no CFG changes).
    let block_count = caller.blocks.len();
    for bi in 0..block_count {
        let block_id = RBlockId(bi as u32);
        // Handle single-step wrapper on `RTerm::Invoke { op: Drop }`.
        if let RTerm::Invoke { op, .. } = &caller.blocks[block_id].term {
            if let OpKind::Drop {
                root,
                path,
                glue: DropGlue::Direct(target),
            } = &op.as_op().kind
            {
                if let Some(DropCalleeKind::Wrapper(steps)) = caller_interns
                    .str(target.link_name)
                    .and_then(|s| candidates.get(s))
                {
                    if steps.len() == 1 {
                        if let Some(place_ty) =
                            resolve_place_ty(caller, &caller_interns.types, *root, path)
                        {
                            if let Some((extra_path, new_glue)) = instantiate_wrapper_step(
                                &steps[0],
                                place_ty,
                                caller_interns,
                                interns_dirty,
                            ) {
                                if let RTerm::Invoke { op, .. } = &mut caller.blocks[block_id].term
                                {
                                    if let ThrowingOpMut::Drop {
                                        path: p_mut,
                                        glue: g_mut,
                                        ..
                                    } = op.as_throwing_mut()
                                    {
                                        p_mut.extend(extra_path);
                                        *g_mut = new_glue;
                                        changed += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Handle plain-op wrappers (0..=4 steps).
        let mut new_ops: Option<Vec<Op>> = None;
        let orig_len = caller.blocks[block_id].plain_ops.len();
        for oi in 0..orig_len {
            let expanded = {
                let op = &caller.blocks[block_id].plain_ops[oi];
                if let OpKind::Drop {
                    root,
                    path,
                    glue: DropGlue::Direct(target),
                } = &op.kind
                {
                    let step_match = caller_interns
                        .str(target.link_name)
                        .and_then(|s| candidates.get(s))
                        .and_then(|kind| match kind {
                            DropCalleeKind::Wrapper(steps) => Some(steps),
                            DropCalleeKind::SmallBody { .. } => None,
                        });
                    if let Some(steps) = step_match {
                        resolve_place_ty(caller, &caller_interns.types, *root, path).and_then(
                            |place_ty| {
                                let mut out = Vec::with_capacity(steps.len());
                                for step in steps {
                                    let (extra_path, new_glue) = instantiate_wrapper_step(
                                        step,
                                        place_ty,
                                        caller_interns,
                                        interns_dirty,
                                    )?;
                                    let mut full_path = path.clone();
                                    full_path.extend(extra_path);
                                    out.push(Op {
                                        result: None,
                                        kind: OpKind::Drop {
                                            root: *root,
                                            path: full_path,
                                            glue: new_glue,
                                        },
                                        origin: op.origin,
                                    });
                                }
                                Some(out)
                            },
                        )
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some(ops_out) = expanded {
                if new_ops.is_none() {
                    let mut prefix = Vec::with_capacity(orig_len + ops_out.len());
                    prefix.extend_from_slice(&caller.blocks[block_id].plain_ops[..oi]);
                    new_ops = Some(prefix);
                }
                if let Some(vec) = &mut new_ops {
                    vec.extend(ops_out);
                }
                changed += 1;
            } else if let Some(vec) = &mut new_ops {
                vec.push(caller.blocks[block_id].plain_ops[oi].clone());
            }
        }
        if let Some(ops) = new_ops {
            caller.blocks[block_id].plain_ops = ops;
        }
    }

    // Pass 2: Splice Tier-B small drop_glue bodies (back-to-front per block so op indices stay
    // valid as blocks split).
    let caller_ops: usize = caller.blocks.iter().map(|b| b.op_count()).sum();
    if caller.blocks.len() <= MAX_CALLER_BLOCKS && caller_ops <= MAX_CALLER_OPS {
        let mut splices_done = 0usize;
        let orig_blocks = caller.blocks.len();
        'blocks: for bi in 0..orig_blocks {
            let block_id = RBlockId(bi as u32);
            let orig_ops = caller.blocks[block_id].plain_ops.len();
            for oi in (0..orig_ops).rev() {
                if splices_done >= MAX_SPLICES_PER_CALLER {
                    break 'blocks;
                }
                let splice_info = {
                    let op = &caller.blocks[block_id].plain_ops[oi];
                    let OpKind::Drop {
                        root,
                        path,
                        glue: DropGlue::Direct(target),
                    } = &op.kind
                    else {
                        continue;
                    };
                    let Some(target_name) = caller_interns.str(target.link_name) else {
                        continue;
                    };
                    if target_name == caller_name.as_str() {
                        continue;
                    }
                    let Some(DropCalleeKind::SmallBody {
                        uses_deref_p0,
                        pointee_ty,
                    }) = candidates.get(target_name)
                    else {
                        continue;
                    };
                    if *uses_deref_p0 && !path.iter().all(|p| matches!(p, Proj::Field { .. })) {
                        continue;
                    }
                    let Some(place_ty) =
                        resolve_place_ty(caller, &caller_interns.types, *root, path)
                    else {
                        continue;
                    };
                    if place_ty != *pointee_ty {
                        continue;
                    }
                    Some((
                        JsName::new(target_name.to_owned()),
                        *root,
                        path.clone(),
                        op.origin,
                    ))
                };
                let Some((callee_name, drop_root, drop_path, drop_origin)) = splice_info else {
                    continue;
                };
                let Some(Ok(callee_vfunc)) = funcs.get(&callee_name) else {
                    continue;
                };
                let Some(callee_interns) = lookup_interns(&callee_name, table, part_interns) else {
                    continue;
                };
                let callee_func = callee_vfunc.as_func();
                if !callee_types_present_in(callee_func, &caller_interns.types) {
                    continue;
                }
                let Some(remapped_callee) = prepare_drop_callee(
                    callee_func,
                    callee_interns,
                    caller_interns,
                    interns_dirty,
                    drop_origin,
                ) else {
                    continue;
                };
                splice_drop_body(caller, block_id, oi, drop_root, &drop_path, remapped_callee);
                splices_done += 1;
                changed += 1;
            }
        }
    }

    (changed > 0).then_some(changed)
}

fn instantiate_wrapper_step(
    step: &WrapperDropStep,
    mut cur_ty: TypeId,
    caller_interns: &mut Interns,
    interns_dirty: &mut bool,
) -> Option<(Vec<Proj>, DropGlue)> {
    let mut extra_path = Vec::with_capacity(step.fields.len());
    for &field_idx in &step.fields {
        let field_ty = step_struct_field_ty(&caller_interns.types, cur_ty, field_idx)?;
        extra_path.push(Proj::Field {
            field: field_idx,
            ty: field_ty,
        });
        cur_ty = field_ty;
    }
    let glue = match &step.glue {
        WrapperDropGlue::None => DropGlue::None,
        WrapperDropGlue::Direct { item, link_name } => {
            let str_id = intern_str_if_missing(caller_interns, link_name, interns_dirty);
            DropGlue::Direct(DirectItemRef {
                item: *item,
                link_name: str_id,
            })
        }
    };
    Some((extra_path, glue))
}

fn intern_str_if_missing(interns: &mut Interns, text: &str, dirty: &mut bool) -> StrId {
    if let Some(existing) = interns.str_id(text) {
        return existing;
    }
    *dirty = true;
    interns.intern_str(text)
}

fn step_struct_field_ty(table: &TypeTable, ty: TypeId, field: u32) -> Option<TypeId> {
    let desc = table.get(ty)?;
    match &desc.kind {
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
            ..
        } => fields.get(field as usize).map(|f| f.ty),
        TypeKind::Tuple(elems) => elems.get(field as usize).copied(),
        TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
            upvars.get(field as usize).copied()
        }
        _ => None,
    }
}

fn resolve_place_ty(func: &Func, table: &TypeTable, root: Root, path: &[Proj]) -> Option<TypeId> {
    let mut ty = match root {
        Root::Value(v) => func.values.get(v)?.ty,
        Root::Cell(c) => func.cells.get(c)?.ty,
    };
    let mut active_variant: Option<u32> = None;
    for proj in path {
        match proj {
            Proj::Deref => {
                active_variant = None;
                ty = match &table.get(table.peeled(ty))?.kind {
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                        *pointee
                    }
                    _ => return None,
                };
            }
            Proj::Downcast { variant } => {
                active_variant = Some(*variant);
            }
            Proj::Field { field, ty: fty } => {
                // Confirm `fty` matches the field descriptor when available.
                let expected = if let Some(var) = active_variant.take() {
                    match &table.get(ty)?.kind {
                        TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        } => variants.get(var as usize)?.fields.get(*field as usize)?.ty,
                        _ => return None,
                    }
                } else {
                    step_struct_field_ty(table, ty, *field)?
                };
                if expected != *fty {
                    return None;
                }
                ty = *fty;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                active_variant = None;
                ty = match &table.get(table.peeled(ty))?.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => *element,
                    _ => return None,
                };
            }
            Proj::Subslice { .. } => {
                return None;
            }
        }
    }
    if active_variant.is_some() {
        return None;
    }
    Some(ty)
}

fn callee_types_present_in(callee: &Func, table: &TypeTable) -> bool {
    for v in &callee.values {
        if table.get(v.ty).is_none() {
            return false;
        }
    }
    for c in &callee.cells {
        if table.get(c.ty).is_none() {
            return false;
        }
    }
    for block in &callee.blocks {
        if let RTerm::Switch { scrut_ty, .. } = &block.term {
            if table.get(*scrut_ty).is_none() {
                return false;
            }
        }
        for op in &block.plain_ops {
            match &op.kind {
                OpKind::Aggregate { ty, .. }
                | OpKind::Binary { ty, .. }
                | OpKind::Unary { ty, .. } => {
                    if table.get(*ty).is_none() {
                        return false;
                    }
                }
                OpKind::Cast { from, to, .. } => {
                    if table.get(*from).is_none() || table.get(*to).is_none() {
                        return false;
                    }
                }
                OpKind::Intrinsic { types, .. } => {
                    if types.iter().any(|t| table.get(*t).is_none()) {
                        return false;
                    }
                }
                OpKind::BorrowView { path, .. }
                | OpKind::RawView { path, .. }
                | OpKind::Drop { path, .. } => {
                    for p in path {
                        if let Proj::Field { ty, .. } = p {
                            if table.get(*ty).is_none() {
                                return false;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    true
}

fn remap_str(
    id: StrId,
    callee_interns: &Interns,
    caller_interns: &mut Interns,
    dirty: &mut bool,
) -> Option<StrId> {
    let text = callee_interns.str(id)?;
    Some(intern_str_if_missing(caller_interns, text, dirty))
}

fn remap_static_steps(
    steps: &mut [StaticStep],
    callee_interns: &Interns,
    caller_interns: &mut Interns,
    dirty: &mut bool,
) -> Option<()> {
    for step in steps {
        if let StaticStep::Field(name) = step {
            *name = remap_str(*name, callee_interns, caller_interns, dirty)?;
        }
    }
    Some(())
}

fn remap_const_tree(
    tree: &mut ConstTree,
    callee_interns: &Interns,
    caller_interns: &mut Interns,
    dirty: &mut bool,
) -> Option<()> {
    match tree {
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => Some(()),
        ConstTree::Str(id) => {
            *id = remap_str(*id, callee_interns, caller_interns, dirty)?;
            Some(())
        }
        ConstTree::Global { target, .. } => {
            match target {
                GlobalReference::Function(f) => {
                    f.link_name = remap_str(f.link_name, callee_interns, caller_interns, dirty)?;
                }
                GlobalReference::Static(s) => {
                    s.link_name = remap_str(s.link_name, callee_interns, caller_interns, dirty)?;
                }
                GlobalReference::Type(_) => {}
            }
            Some(())
        }
        ConstTree::Dyn { data, vtable, .. } => {
            remap_const_tree(data, callee_interns, caller_interns, dirty)?;
            *vtable = remap_str(*vtable, callee_interns, caller_interns, dirty)?;
            Some(())
        }
        ConstTree::StaticField { target, path } => {
            target.link_name = remap_str(target.link_name, callee_interns, caller_interns, dirty)?;
            remap_static_steps(
                std::slice::from_mut(&mut path.first),
                callee_interns,
                caller_interns,
                dirty,
            )?;
            remap_static_steps(&mut path.rest, callee_interns, caller_interns, dirty)
        }
        ConstTree::StaticSlice { target, path, .. } => {
            target.link_name = remap_str(target.link_name, callee_interns, caller_interns, dirty)?;
            remap_static_steps(path, callee_interns, caller_interns, dirty)
        }
        ConstTree::ConstSlot { elements, .. } => {
            for elem in elements {
                remap_const_tree(elem, callee_interns, caller_interns, dirty)?;
            }
            Some(())
        }
        ConstTree::Reference(inner) => {
            remap_const_tree(inner, callee_interns, caller_interns, dirty)
        }
        ConstTree::Slice(items) | ConstTree::Aggregate(items) => {
            for item in items {
                remap_const_tree(item, callee_interns, caller_interns, dirty)?;
            }
            Some(())
        }
        ConstTree::Variant { fields, .. } => {
            for field in fields {
                remap_const_tree(field, callee_interns, caller_interns, dirty)?;
            }
            Some(())
        }
    }
}

fn prepare_drop_callee(
    callee: &Func,
    callee_interns: &Interns,
    caller_interns: &mut Interns,
    dirty: &mut bool,
    drop_origin: OriginId,
) -> Option<Func> {
    let mut cloned = callee.clone();
    let same_universe = InternsKey::of(callee_interns) == InternsKey::of(caller_interns);
    for v in &mut cloned.values {
        v.origin = drop_origin;
    }
    for c in &mut cloned.cells {
        c.origin = drop_origin;
    }
    for block in &mut cloned.blocks {
        for op in &mut block.plain_ops {
            op.origin = drop_origin;
            if same_universe {
                continue;
            }
            match &mut op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => {
                    *link_name = remap_str(*link_name, callee_interns, caller_interns, dirty)?;
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    target.link_name =
                        remap_str(target.link_name, callee_interns, caller_interns, dirty)?;
                }
                OpKind::Intrinsic { name, .. } => {
                    *name = remap_str(*name, callee_interns, caller_interns, dirty)?;
                }
                OpKind::Const(tree) => {
                    remap_const_tree(tree, callee_interns, caller_interns, dirty)?;
                }
                _ => {}
            }
        }
    }
    Some(cloned)
}

/// Splices a verified small `drop_glue` body over `caller.blocks[block_id].plain_ops[at]`,
/// rewriting every use of `p0` directly onto `(drop_root, drop_path)` with zero `RawView`s.
fn splice_drop_body(
    caller: &mut Func,
    block_id: RBlockId,
    at: usize,
    drop_root: Root,
    drop_path: &[Proj],
    callee: Func,
) {
    let p0 = callee.blocks[RBlockId(0)].params[0];
    let aliases = collect_p0_aliases(&callee, p0);

    let cell_offset = caller.cells.len() as u32;
    let block_offset = caller.blocks.len() as u32;
    let continuation = RBlockId(block_offset + callee.blocks.len() as u32);

    caller.cells.reserve(callee.cells.len());
    for cell in &callee.cells {
        caller.cells.push(*cell);
    }

    let map_cell = |c: CellId| CellId(c.0 + cell_offset);
    let map_block = |b: RBlockId| RBlockId(b.0 + block_offset);
    let remap_cells = cell_offset != 0 && !callee.cells.is_empty();

    // Build a dense `ValueId` map allocating caller `ValueId`s only for kept block parameters and
    // kept op results (never leaving dead `p0`/alias/substituted-`Deref` slots in `caller.values`).
    let mut val_map: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for (callee_bi, block) in callee.blocks.iter().enumerate() {
        if callee_bi > 0 {
            for &param in &block.params {
                let def = callee.values[param];
                let fresh = caller.values.push(def);
                val_map.insert(param, fresh);
            }
        }
        for op in &block.plain_ops {
            let Some(res) = op.result else {
                continue;
            };
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if aliases.contains(src) => {}
                OpKind::Deref(v) if aliases.contains(v) => {
                    if drop_path.is_empty() {
                        if let Root::Value(rv) = drop_root {
                            val_map.insert(res, rv);
                            continue;
                        }
                    }
                    let def = callee.values[res];
                    let fresh = caller.values.push(def);
                    val_map.insert(res, fresh);
                }
                _ => {
                    let def = callee.values[res];
                    let fresh = caller.values.push(def);
                    val_map.insert(res, fresh);
                }
            }
        }
    }
    let subst_val = |v: ValueId| -> ValueId {
        *val_map
            .get(&v)
            .expect("invariant: every non-alias callee value is mapped")
    };

    caller.blocks.reserve(callee.blocks.len() + 1);
    for (callee_bi, mut source) in callee.blocks.into_iter().enumerate() {
        if callee_bi == 0 {
            source.params.clear();
        } else {
            for p in &mut source.params {
                *p = subst_val(*p);
            }
        }
        let mut rewritten_ops = Vec::with_capacity(source.plain_ops.len());
        for mut op in source.plain_ops {
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if aliases.contains(src) => {
                    continue;
                }
                OpKind::Deref(v) if aliases.contains(v) => {
                    if drop_path.is_empty() {
                        if matches!(drop_root, Root::Value(_)) {
                            continue;
                        }
                        let Root::Cell(rc) = drop_root else {
                            unreachable!("Value root handled above");
                        };
                        op.kind = OpKind::CellLoad(rc);
                        if let Some(res) = &mut op.result {
                            *res = subst_val(*res);
                        }
                        rewritten_ops.push(op);
                        continue;
                    }
                    let Some(orig_res) = op.result else {
                        continue;
                    };
                    let final_res = subst_val(orig_res);
                    let mut cur = match drop_root {
                        Root::Value(rv) => rv,
                        Root::Cell(rc) => {
                            let cell_def = caller.cells[rc];
                            let loaded = caller.values.push(crate::jir::repr::ValueDef {
                                ty: cell_def.ty,
                                carrier: crate::jir::repr::Carrier::Baseline,
                                origin: op.origin,
                            });
                            rewritten_ops.push(Op {
                                result: Some(loaded),
                                kind: OpKind::CellLoad(rc),
                                origin: op.origin,
                            });
                            loaded
                        }
                    };
                    for (idx, step) in drop_path.iter().enumerate() {
                        let Proj::Field { field, ty } = *step else {
                            unreachable!("invariant: caller checked Proj::Field-only drop_path");
                        };
                        let is_last = idx + 1 == drop_path.len();
                        let dst = if is_last {
                            final_res
                        } else {
                            caller.values.push(crate::jir::repr::ValueDef {
                                ty,
                                carrier: crate::jir::repr::Carrier::Baseline,
                                origin: op.origin,
                            })
                        };
                        rewritten_ops.push(Op {
                            result: Some(dst),
                            kind: OpKind::Field {
                                base: cur,
                                variant: None,
                                field,
                            },
                            origin: op.origin,
                        });
                        cur = dst;
                    }
                    continue;
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable,
                } if aliases.contains(v) => {
                    let mut full_path = Vec::with_capacity(drop_path.len() + path.len() - 1);
                    full_path.extend_from_slice(drop_path);
                    for step in &path[1..] {
                        let mut s = *step;
                        if let Proj::Index(idx) = &mut s {
                            *idx = subst_val(*idx);
                        }
                        full_path.push(s);
                    }
                    op.kind = OpKind::BorrowView {
                        root: drop_root,
                        path: full_path,
                        mutable: *mutable,
                    };
                    if let Some(res) = &mut op.result {
                        *res = subst_val(*res);
                    }
                    rewritten_ops.push(op);
                    continue;
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    glue,
                } if aliases.contains(v) => {
                    let mut full_path = Vec::with_capacity(drop_path.len() + path.len() - 1);
                    full_path.extend_from_slice(drop_path);
                    for step in &path[1..] {
                        let mut s = *step;
                        if let Proj::Index(idx) = &mut s {
                            *idx = subst_val(*idx);
                        }
                        full_path.push(s);
                    }
                    op.kind = OpKind::Drop {
                        root: drop_root,
                        path: full_path,
                        glue: *glue,
                    };
                    rewritten_ops.push(op);
                    continue;
                }
                _ => {}
            }
            if let Some(res) = &mut op.result {
                *res = subst_val(*res);
            }
            op.kind.visit_values_mut(|v| *v = subst_val(*v));
            if remap_cells {
                op.kind.visit_cells_mut(|c| *c = map_cell(*c));
            }
            rewritten_ops.push(op);
        }
        source.plain_ops = rewritten_ops;
        source.term = match source.term {
            RTerm::Return(_) => RTerm::Goto(BlockTarget::bare(continuation)),
            mut other => {
                other.visit_values_mut(|v| *v = subst_val(*v));
                other.targets_mut(|b| *b = map_block(*b));
                other
            }
        };
        caller.blocks.push(source);
    }

    let rest = caller.blocks[block_id].plain_ops.split_off(at + 1);
    let _drop_op = caller.blocks[block_id]
        .plain_ops
        .pop()
        .expect("invariant: drop op exists at `at`");
    let old_term = std::mem::replace(
        &mut caller.blocks[block_id].term,
        RTerm::Goto(BlockTarget::bare(map_block(RBlockId(0)))),
    );
    caller.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: rest,
        term: old_term,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;

    use mires_object::jir::semantic::{AbiSignature, BinaryOp, InlineHint, Signature};
    use mires_object::jir::types::{
        AdtMeta, DropKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
        PointerForm, TypeDescriptor,
    };

    use crate::item::{ItemKind, ItemMap, Linkage};
    use crate::jir::repr::{FuncBuilder, PreAbi};
    use crate::jir::semantic::DefinitionId;
    use crate::jir::types::TypeTable;

    const U32: TypeId = TypeId(1);
    const UNIT: TypeId = TypeId(2);
    const GUARD: TypeId = TypeId(3);
    const OUTER: TypeId = TypeId(4);
    const PTR_GUARD: TypeId = TypeId(5);
    const PTR_OUTER: TypeId = TypeId(6);
    const REF_U32: TypeId = TypeId(7);
    const PTR_U32: TypeId = TypeId(8);
    const O: OriginId = OriginId(0);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn test_interns() -> Interns {
        let mut interns = Interns::default();
        let s_f0 = interns.intern_str("lock");
        let s_guard = interns.intern_str("Guard");
        let s_inner = interns.intern_str("inner");
        let s_outer = interns.intern_str("Outer");
        let align4 = NonZeroU64::new(4).unwrap();
        let align1 = NonZeroU64::new(1).unwrap();

        let t = &mut interns.types;
        let mut u32_js = base_js(U32);
        u32_js.int = Some(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        t.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: u32_js,
        });
        t.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, align1),
            js: base_js(UNIT),
        });
        let mut ref_u32_js = base_js(REF_U32);
        ref_u32_js.pointer_form = Some(PointerForm::Slot);
        t.insert(TypeDescriptor {
            id: REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_u32_js,
        });
        let mut ptr_u32_js = base_js(PTR_U32);
        ptr_u32_js.pointer_form = Some(PointerForm::Slot);
        t.insert(TypeDescriptor {
            id: PTR_U32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ptr_u32_js,
        });

        let guard_fields = vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: REF_U32,
            offset: 0,
        }];
        let mut guard_js = base_js(GUARD);
        guard_js.is_indirect = true;
        guard_js.needs_clone = true;
        guard_js.fields = guard_fields.clone();
        t.insert(TypeDescriptor {
            id: GUARD,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_guard,
                    fields: guard_fields,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
            js: guard_js,
        });

        let outer_fields = vec![FieldDescriptor {
            key: FieldKey::Name(s_inner),
            ty: GUARD,
            offset: 0,
        }];
        let mut outer_js = base_js(OUTER);
        outer_js.is_indirect = true;
        outer_js.needs_clone = true;
        outer_js.fields = outer_fields.clone();
        t.insert(TypeDescriptor {
            id: OUTER,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_outer,
                    fields: outer_fields,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Structural),
            js: outer_js,
        });

        let mut ptr_guard_js = base_js(PTR_GUARD);
        ptr_guard_js.pointer_form = Some(PointerForm::Slot);
        t.insert(TypeDescriptor {
            id: PTR_GUARD,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: GUARD,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ptr_guard_js,
        });

        let mut ptr_outer_js = base_js(PTR_OUTER);
        ptr_outer_js.pointer_form = Some(PointerForm::Slot);
        t.insert(TypeDescriptor {
            id: PTR_OUTER,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: OUTER,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ptr_outer_js,
        });

        interns
    }

    fn make_item_id(h: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        }
    }

    fn make_sig(args: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: args,
            result,
        }
    }

    fn make_link_item(name: &str, interns: Arc<Interns>) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: String::new(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::from_summary_with_interns(
                crate::jir::summary::ItemSummary::synthetic_available(JsName::from(name), None)
                    .with_kind(ItemKind::Fn),
                interns,
            ),
        }
    }

    #[test]
    fn collapses_wrapper_and_splices_raii_guard_drop_enabling_pea() {
        let mut interns = test_interns();
        let s_drop_guard = interns.intern_str("core$ptr$drop_glue$guard");
        let s_drop_outer = interns.intern_str("core$ptr$drop_glue$outer");
        let shared = Arc::new(interns);
        let ty_table: &TypeTable = &shared.types;

        // `drop_outer(p: *mut Outer) { Drop((*p).inner, drop_guard) }`
        let drop_outer = {
            let mut b = FuncBuilder::new(make_item_id(100), make_sig(vec![PTR_OUTER], UNIT));
            let p = b.param(PTR_OUTER, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(p),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: GUARD,
                        },
                    ],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(101),
                        link_name: s_drop_guard,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        // `drop_guard(p: *mut Guard) { *((*p).lock) = *((*p).lock) - 1; }`
        let drop_guard = {
            let mut b = FuncBuilder::new(make_item_id(101), make_sig(vec![PTR_GUARD], UNIT));
            let p = b.param(PTR_GUARD, O);
            let g = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), GUARD, O);
            let lock_ref = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: g,
                    variant: None,
                    field: 0,
                },
                REF_U32,
                O,
            );
            let cur = b.op(FuncBuilder::ENTRY, OpKind::Deref(lock_ref), U32, O);
            let one = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
                U32,
                O,
            );
            let next = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: cur,
                    r: one,
                    ty: U32,
                },
                U32,
                O,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::StoreThrough {
                    ptr: lock_ref,
                    v: next,
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        // `caller(lock: &mut u32) -> u32 { let g = Guard { lock }; let o = Outer { inner: g }; let v = *o.inner.lock; drop(o); v }`
        let caller = {
            let mut b = FuncBuilder::new(make_item_id(102), make_sig(vec![REF_U32], U32));
            let lock = b.param(REF_U32, O);
            let g = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: GUARD,
                    variant: 0,
                    active_field: None,
                    fields: vec![lock],
                },
                GUARD,
                O,
            );
            let o = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: OUTER,
                    variant: 0,
                    active_field: None,
                    fields: vec![g],
                },
                OUTER,
                O,
            );
            let o_in = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: o,
                    variant: None,
                    field: 0,
                },
                GUARD,
                O,
            );
            let o_lock = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: o_in,
                    variant: None,
                    field: 0,
                },
                REF_U32,
                O,
            );
            let val = b.op(FuncBuilder::ENTRY, OpKind::Deref(o_lock), U32, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(o),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(100),
                        link_name: s_drop_outer,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(val)));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };

        let n_outer = JsName::new("core$ptr$drop_glue$outer".to_owned());
        let n_guard = JsName::new("core$ptr$drop_glue$guard".to_owned());
        let n_caller = JsName::new("caller".to_owned());

        let mut table = BTreeMap::new();
        table.insert(
            n_outer.clone(),
            make_link_item(n_outer.as_str(), Arc::clone(&shared)),
        );
        table.insert(
            n_guard.clone(),
            make_link_item(n_guard.as_str(), Arc::clone(&shared)),
        );
        table.insert(
            n_caller.clone(),
            make_link_item(n_caller.as_str(), Arc::clone(&shared)),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(n_outer.clone(), Ok(drop_outer));
        funcs.insert(n_guard.clone(), Ok(drop_guard));
        funcs.insert(n_caller.clone(), Ok(caller));

        let live: BTreeSet<JsName> = [n_outer, n_guard, n_caller.clone()].into_iter().collect();

        // 1. In size mode (`speed = false`): collapses `drop_outer` wrapper -> `Drop(o.inner, drop_guard)`.
        let mut table_size = table.clone();
        let mut funcs_size = funcs.clone();
        let mod_size = run(&mut table_size, &mut funcs_size, &live, false);
        assert!(mod_size.contains(&n_caller));
        let f_size = funcs_size
            .get(&n_caller)
            .unwrap()
            .as_ref()
            .unwrap()
            .as_func();
        assert!(f_size.blocks[RBlockId(0)].plain_ops.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Drop { path, glue: DropGlue::Direct(t), .. }
                    if path.len() == 1 && t.link_name == s_drop_guard
            )
        }));

        // 2. Direct Guard drop in speed mode (`speed = true`): splices `drop_guard` AND enables PEA
        //    to scalarize `Guard` completely!
        let caller_direct = {
            let mut b = FuncBuilder::new(make_item_id(103), make_sig(vec![REF_U32], U32));
            let lock = b.param(REF_U32, O);
            let g = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: GUARD,
                    variant: 0,
                    active_field: None,
                    fields: vec![lock],
                },
                GUARD,
                O,
            );
            let g_lock = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: g,
                    variant: None,
                    field: 0,
                },
                REF_U32,
                O,
            );
            let val = b.op(FuncBuilder::ENTRY, OpKind::Deref(g_lock), U32, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(g),
                    path: Vec::new(),
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(101),
                        link_name: s_drop_guard,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(val)));
            b.finish().into_verified::<PreAbi>(ty_table).unwrap()
        };
        let n_direct = JsName::new("caller_direct".to_owned());
        table.insert(
            n_direct.clone(),
            make_link_item(n_direct.as_str(), Arc::clone(&shared)),
        );
        funcs.insert(n_direct.clone(), Ok(caller_direct));
        let mut live2 = live;
        live2.insert(n_direct.clone());

        let mod_speed = run(&mut table, &mut funcs, &live2, true);
        assert!(mod_speed.contains(&n_direct));
        let mut f_direct = funcs
            .get(&n_direct)
            .unwrap()
            .as_ref()
            .unwrap()
            .as_func()
            .clone();
        assert!(
            !f_direct.blocks.iter().any(|blk| blk
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Drop { .. }))),
            "spliced RAII guard drop should remove OpKind::Drop"
        );
        // Run PEA right after: `Guard` aggregate must disappear completely!
        let pea_stats = crate::opt::partial_escape::run(&mut f_direct, ty_table);
        f_direct
            .verify(ty_table)
            .expect("post-drop-inline+PEA verifies");
        assert_eq!(
            pea_stats.scalarized, 1,
            "Guard should be scalarized away after drop_inline"
        );
        assert!(
            !f_direct.blocks.iter().any(|blk| blk
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Aggregate { .. }))),
            "Guard Aggregate allocation must vanish completely"
        );
    }

    #[test]
    fn refuses_self_recursive_or_escaping_p0_drop_glue() {
        let mut interns = test_interns();
        let s_rec = interns.intern_str("core$ptr$drop_glue$rec");
        let shared = Arc::new(interns);
        let ty_table: &TypeTable = &shared.types;

        // Self-recursive drop must NOT be classified as eligible.
        let rec_drop = {
            let mut b = FuncBuilder::new(make_item_id(200), make_sig(vec![PTR_GUARD], UNIT));
            let p = b.param(PTR_GUARD, O);
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(p),
                    path: vec![Proj::Deref],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: make_item_id(200),
                        link_name: s_rec,
                    }),
                },
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert!(
            classify_drop_callee(&JsName::new(s_rec.0.to_string()), &rec_drop, &shared, true)
                .is_some()
        );
        assert!(
            classify_drop_callee(
                &JsName::new("core$ptr$drop_glue$rec".to_owned()),
                &rec_drop,
                &shared,
                true
            )
            .is_none(),
            "self-recursive drop_glue must be rejected"
        );

        // `p0` escaping into `RawView` must be rejected.
        let raw_drop = {
            let mut b = FuncBuilder::new(make_item_id(201), make_sig(vec![PTR_GUARD], UNIT));
            let p = b.param(PTR_GUARD, O);
            let _rv = b.op(
                FuncBuilder::ENTRY,
                OpKind::RawView {
                    root: Root::Value(p),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: REF_U32,
                        },
                    ],
                    mutable: true,
                },
                PTR_U32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        let _ = ty_table;
        assert!(
            classify_drop_callee(
                &JsName::new("core$ptr$drop_glue$raw".to_owned()),
                &raw_drop,
                &shared,
                true
            )
            .is_none(),
            "drop_glue exposing RawView on p0 must be rejected"
        );
    }
}
