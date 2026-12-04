//! CFG and merge-shape optimizations over JIR-R: discriminant jump-threading, payload merge
//! splitting, and unreachable-block pruning.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::repr::{Carrier, Func, Op, OpKind, RBlock, RBlockId, RTerm, ValueId};
use crate::jir::TypeTable;

use super::super::cfg::mask;
use super::super::witness::Witness;
use super::{built_unpinned, pinned_values, CfgCache};

/// Discriminant jump-threading: a block that immediately switches on the discriminant of its own
/// parameter has each incoming edge with a statically known variant retargeted to its arm.
///
/// This is the variant-per-path mechanism: an enum built as `Some(..)` on one edge and `None` on
/// another, merged into a parameter and matched at once, never actually merges — each creation
/// site jumps straight to its arm, and the escape analysis then scalarizes each site's aggregate,
/// which the merged parameter's unknown variant forbade.
///
/// Nothing is duplicated: the rule only retargets edges, and a merge block some edges still need
/// stays for them (a fully threaded one becomes unreachable and the next rule deletes it). The
/// conditions, each load-bearing:
///
/// * the merge block's ops are exactly one `Discriminant` of one of its own parameters, and the
///   terminator switches on its result — anything else in the block would run on the threaded edges
///   too, and is refused rather than duplicated;
/// * the incoming argument is defined by an enum `Aggregate` whose value never escapes: a use
///   outside `Discriminant`/`Field`/`Copy`/edge arguments (a borrow, a store, a call, a drop, a
///   non-baseline carrier) pins the value, because storage that escapes can have its variant
///   changed behind the ssa name;
/// * every use of a merge-defined value outside the merge is first rewritten to flow through an arm
///   parameter ([`localize_merge_values`]), so a retargeted edge leaves no use behind that the
///   merge no longer dominates — a merge whose values cannot be localized (the discriminant itself
///   used below, or a use outside a single-predecessor arm) is refused whole.
///
/// One merge is processed per iteration, because localizing rewrites the arms other candidates
/// may share; the scan restarts until nothing threads.
pub(super) fn thread_variant_switches(
    func: &mut Func,
    table: &TypeTable,
    witnesses: &mut Vec<Witness>,
    cfg: &mut CfgCache,
) -> bool {
    let mut changed = false;
    for _ in 0..8 {
        if !thread_one_merge(func, table, witnesses, cfg) {
            break;
        }
        changed = true;
    }
    changed
}

/// One threading step: finds the first merge block with a threadable edge, localizes its values,
/// and retargets every threadable edge. Reports whether it did anything.
pub(super) fn thread_one_merge(
    func: &mut Func,
    table: &TypeTable,
    witnesses: &mut Vec<Witness>,
    cfg: &mut CfgCache,
) -> bool {
    let built = built_unpinned(func, table);
    if built.is_empty() {
        return false;
    }

    for merge_index in 1..func.blocks.len() {
        let merge_id = RBlockId(merge_index as u32);
        let Some((position, width)) = merge_candidate(func, table, merge_id) else {
            continue;
        };
        // The threadable edges: (predecessor block, edge index, known logical discriminant).
        let mut threadable: Vec<(RBlockId, usize, i128)> = Vec::new();
        for pred in &func.blocks {
            // Invoke's normal successor is private and dominates its result uses. Threading
            // either edge requires preserving that boundary as a separate rewrite.
            if matches!(pred.term, RTerm::Invoke { .. }) {
                continue;
            }
            for (edge, (target, args)) in pred.term.edges().into_iter().enumerate() {
                if target != merge_id {
                    continue;
                }
                let Some(arg) = args.get(position) else {
                    continue;
                };
                let Some(&(ty, variant)) = built.get(arg) else {
                    continue;
                };
                if table.transparent_field(ty).is_some() {
                    threadable.push((pred.id, edge, 0));
                    continue;
                }
                let variants = table.variants(table.peeled(ty));
                let Some(discr) = variants.get(variant as usize).map(|v| v.logical_discr) else {
                    continue;
                };
                threadable.push((pred.id, edge, discr));
            }
        }
        if threadable.is_empty() {
            continue;
        }
        if !localize_merge_values(func, merge_id, cfg) {
            continue;
        }

        // Everything below reads the merge as `localize_merge_values` left it.
        let mut retargets: Vec<(RBlockId, usize, RBlockId, Vec<ValueId>)> = Vec::new();
        for (pred, edge, discr) in threadable {
            let args: Vec<ValueId> = func.blocks[pred].term.edges()[edge].1.to_vec();
            let merge = &func.blocks[merge_id];
            let RTerm::Switch { cases, default, .. } = &merge.term else {
                break;
            };
            let value = mask(discr as u128, width);
            let (taken, taken_args) = cases
                .iter()
                .find(|(case, _, _)| mask(*case, width) == value)
                .map(|(_, t, a)| (*t, a))
                .unwrap_or((default.0, &default.1));
            if taken == merge_id {
                continue;
            }
            let merge_discr = merge.plain_ops.first().and_then(|op| op.result);
            let mapped: Option<Vec<ValueId>> = taken_args
                .iter()
                .map(|v| match merge.params.iter().position(|param| param == v) {
                    Some(at) => args.get(at).copied(),
                    // A value defined above the merge dominates every predecessor of the merge
                    // too, so the retargeted edge can pass it as it is; only the merge's own
                    // discriminant has no source on the new edge.
                    None => (Some(*v) != merge_discr).then_some(*v),
                })
                .collect();
            let Some(mapped) = mapped else {
                continue;
            };
            witnesses.push(Witness::BranchFold {
                scrut: discr as u128,
                bytes: width,
                cases: cases.iter().map(|(case, t, _)| (*case, *t)).collect(),
                default: default.0,
                taken,
            });
            retargets.push((pred, edge, taken, mapped));
        }
        if retargets.is_empty() {
            continue;
        }
        for (pred, edge, target, args) in retargets {
            let mut args = Some(args);
            let mut idx = 0usize;
            func.blocks[pred].term.edges_mut(|t, a| {
                if idx == edge {
                    *t = target;
                    if let Some(new_args) = args.take() {
                        *a = new_args;
                    }
                }
                idx += 1;
            });
        }
        cfg.invalidate();
        return true;
    }
    false
}

/// Whether `block` is a merge-then-switch candidate: exactly one op, a `Discriminant` of one of
/// the block's own parameters, switched on. Returns the parameter position and the switch's
/// mask width.
fn merge_candidate(func: &Func, table: &TypeTable, block: RBlockId) -> Option<(usize, u8)> {
    let merge = &func.blocks[block];
    let [op] = merge.plain_ops.as_slice() else {
        return None;
    };
    let (Some(discr), OpKind::Discriminant(base)) = (op.result, &op.kind) else {
        return None;
    };
    let position = merge.params.iter().position(|param| param == base)?;
    let RTerm::Switch {
        scrut, scrut_ty, ..
    } = &merge.term
    else {
        return None;
    };
    if scrut != &discr {
        return None;
    }
    let width = table
        .int_info(*scrut_ty)
        .map_or(16, |(_, bits)| (bits / 8) as u8);
    Some((position, width))
}

/// Rewrites every use of a merge-defined value outside the merge to flow through an arm
/// parameter, so an edge retargeted past the merge leaves no use the merge no longer dominates.
///
/// A use is coverable when its block sits under a switch arm whose only predecessor is the merge:
/// the arm gains a parameter, every edge from the merge into it passes the value, and the uses it
/// dominates read the parameter. A use of the discriminant itself, or one no arm covers, refuses
/// the merge (the caller skips it). Reports whether the merge is threadable afterwards.
fn localize_merge_values(func: &mut Func, merge_id: RBlockId, cfg: &mut CfgCache) -> bool {
    let discr = func.blocks[merge_id]
        .plain_ops
        .first()
        .and_then(|op| op.result)
        .expect("a merge candidate has the discriminant op");
    let defined: BTreeSet<ValueId> = func.blocks[merge_id]
        .params
        .iter()
        .copied()
        .chain(std::iter::once(discr))
        .collect();

    // Every outside use, by using block.
    let mut use_blocks: BTreeMap<u32, BTreeSet<ValueId>> = BTreeMap::new();
    for block in &func.blocks {
        if block.id == merge_id {
            continue;
        }
        let mut used: BTreeSet<ValueId> = BTreeSet::new();
        block.for_each_use(|v| {
            if defined.contains(&v) {
                used.insert(v);
            }
        });
        if !used.is_empty() {
            use_blocks.insert(block.id.0, used);
        }
    }
    if use_blocks.is_empty() {
        return true;
    }
    if use_blocks.values().any(|used| used.contains(&discr)) {
        // Threading an edge cannot supply the discriminant the arm reads.
        return false;
    }

    // Reuse the cached dominators and predecessor/successor adjacency lists to hold arms to
    // "only the merge" and locate each use block's nearest covering arm.
    let doms = cfg.doms(func);
    let arm_targets: BTreeSet<u32> = doms.succs[merge_id.0 as usize]
        .iter()
        .copied()
        .filter(|&target| {
            target != merge_id && doms.preds[target.0 as usize].as_slice() == [merge_id]
        })
        .map(|target| target.0)
        .collect();

    let mut covering: BTreeMap<u32, u32> = BTreeMap::new();
    for &use_block in use_blocks.keys() {
        let mut at = use_block;
        let arm = loop {
            if arm_targets.contains(&at) {
                break Some(at);
            }
            match doms.idom.get(at as usize).copied().flatten() {
                Some(up) if up.0 != at => at = up.0,
                _ => break None,
            }
        };
        let Some(arm) = arm else {
            return false;
        };
        covering.insert(use_block, arm);
    }

    // One fresh parameter per (arm, value) pair, in deterministic order.
    let mut needed: BTreeMap<(u32, ValueId), ValueId> = BTreeMap::new();
    for (use_block, used) in &use_blocks {
        let arm = covering[use_block];
        for &v in used {
            needed.entry((arm, v)).or_insert_with(|| {
                let def = func.values[v];
                func.push_value(def.ty, def.carrier, def.origin)
            });
        }
    }
    for (&(arm, v), &fresh) in &needed {
        func.blocks[RBlockId(arm)].params.push(fresh);
        func.blocks[merge_id].term.edges_mut(|target, args| {
            if target.0 == arm {
                args.push(v);
            }
        });
    }
    for (use_block, used) in &use_blocks {
        let arm = covering[use_block];
        let map: BTreeMap<ValueId, ValueId> =
            used.iter().map(|&v| (v, needed[&(arm, v)])).collect();
        let rewrite = |v: ValueId| map.get(&v).copied().unwrap_or(v);
        func.blocks[RBlockId(*use_block)].visit_values_mut(|v| *v = rewrite(*v));
    }
    true
}

/// Payload merge splitting: an enum merge parameter used only as one variant's fields is
/// replaced by a parameter per field, each incoming edge passing the field values instead of
/// the whole object.
///
/// This is the residue the discriminant jump-threading leaves when one source of an `Option` is
/// opaque — a call kept by rustc's inline policy, `Skip::next`'s first-iteration `nth` in the
/// Murmur kernel: the threaded creation edges and the call's own `Some` arm merge into a
/// parameter, the merged parameter is not a node the escape analysis can virtualize (the call
/// result is real), and the virtual `Some` built in the loop would be materialized on its edge.
/// Splitting the parameter into its payload dissolves the merge instead: no object crosses it,
/// and the creation site dies with its last use.
///
/// The variant is proven per edge, or the parameter is refused whole:
///
/// * an argument built by an unpinned enum `Aggregate` of the projected variant passes its field
///   values straight from the creation site;
/// * an edge that is a `Switch` case over the argument's own `Discriminant`, naming the projected
///   variant, reads the fields in a new block on that edge alone — after the switch has proven them
///   readable, before anything else runs.
///
/// The rule fires only where at least one edge is a creation site (the shape whose edge
/// materialization it exists to remove), and only on a parameter every use of which is a
/// `Field` naming the same downcast variant.
pub(super) fn split_payload_merges(func: &mut Func, table: &TypeTable, cfg: &mut CfgCache) -> bool {
    let mut changed = false;
    for _ in 0..8 {
        if !split_one_payload_merge(func, table, cfg) {
            break;
        }
        changed = true;
    }
    changed
}

type PayloadProj = (usize, usize, u32, ValueId, crate::jir::origin::OriginId);

struct PayloadMergeIndex {
    pinned: Vec<bool>,
    agg_fields: BTreeMap<ValueId, (u32, Vec<ValueId>)>,
    discr_base: BTreeMap<ValueId, ValueId>,
    is_merge_param: Vec<bool>,
    invalid: Vec<bool>,
    param_variant: Vec<Option<u32>>,
    param_projs: BTreeMap<ValueId, Vec<PayloadProj>>,
    incoming: Vec<Vec<(usize, usize)>>,
}

enum PayloadEdgePlan {
    Direct(Vec<ValueId>),
    Split { arg: ValueId },
}

struct PayloadSplitPlan {
    merge_index: usize,
    position: usize,
    variant: u32,
    projections: Vec<PayloadProj>,
    edges: Vec<(usize, usize, PayloadEdgePlan)>,
}

fn index_payload_merges(func: &Func, table: &TypeTable) -> Option<PayloadMergeIndex> {
    // The unpinned enum aggregates, with their field values: the direct-pass edges.
    let pinned = pinned_values(func);
    let built = built_unpinned(func, table);
    let mut agg_fields: BTreeMap<ValueId, (u32, Vec<ValueId>)> = BTreeMap::new();
    // Every `Discriminant`, by its result: the switch-proven edges.
    let mut discr_base: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            let Some(result) = op.result else {
                continue;
            };
            match &op.kind {
                OpKind::Aggregate {
                    variant,
                    active_field: None,
                    fields,
                    ..
                } if built.contains_key(&result) => {
                    agg_fields.insert(result, (*variant, fields.clone()));
                }
                OpKind::Discriminant(base) => {
                    discr_base.insert(result, *base);
                }
                _ => {}
            }
        }
    }

    if agg_fields.is_empty() {
        return None;
    }

    // Pre-index all merge-block parameters, their uses, and incoming block edges in one linear
    // pass over `func.blocks` instead of scanning every op in the function per parameter.
    let n_values = func.values.len();
    let mut is_merge_param = vec![false; n_values];
    for block in func.blocks.iter().skip(1) {
        for &param in &block.params {
            if func.values[param].carrier == Carrier::Baseline {
                is_merge_param[param.0 as usize] = true;
            }
        }
    }
    let mut invalid = vec![false; n_values];
    let mut param_variant: Vec<Option<u32>> = vec![None; n_values];
    let mut param_projs: BTreeMap<ValueId, Vec<PayloadProj>> = BTreeMap::new();
    let mut incoming: Vec<Vec<(usize, usize)>> = vec![Vec::new(); func.blocks.len()];
    for (block_index, block) in func.blocks.iter().enumerate() {
        for (op_index, op) in block.all_ops().enumerate() {
            if let OpKind::Field {
                base,
                variant: Some(k),
                field,
            } = &op.kind
            {
                let idx = base.0 as usize;
                if is_merge_param[idx] {
                    if !invalid[idx] {
                        if *param_variant[idx].get_or_insert(*k) != *k {
                            invalid[idx] = true;
                        } else if let Some(result) = op.result {
                            if func.values[result].carrier != Carrier::Baseline {
                                invalid[idx] = true;
                            } else {
                                param_projs.entry(*base).or_default().push((
                                    block_index,
                                    op_index,
                                    *field,
                                    result,
                                    op.origin,
                                ));
                            }
                        } else {
                            invalid[idx] = true;
                        }
                    }
                    continue;
                }
            }
            op.kind.for_each_use(|used| {
                let idx = used.0 as usize;
                if is_merge_param[idx] {
                    invalid[idx] = true;
                }
            });
        }
        for (edge, (target, args)) in block.term.edges().into_iter().enumerate() {
            incoming[target.0 as usize].push((block_index, edge));
            for &arg in args {
                let idx = arg.0 as usize;
                if is_merge_param[idx] {
                    invalid[idx] = true;
                }
            }
        }
        match &block.term {
            RTerm::Switch { scrut, .. } if is_merge_param[scrut.0 as usize] => {
                invalid[scrut.0 as usize] = true;
            }
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) if is_merge_param[v.0 as usize] => {
                invalid[v.0 as usize] = true;
            }
            _ => {}
        }
    }

    Some(PayloadMergeIndex {
        pinned,
        agg_fields,
        discr_base,
        is_merge_param,
        invalid,
        param_variant,
        param_projs,
        incoming,
    })
}

/// Validates and builds the per-edge rewrite plan for one candidate merge parameter.
fn plan_payload_merge_edges(
    func: &Func,
    table: &TypeTable,
    index: &PayloadMergeIndex,
    merge_incoming: &[(usize, usize)],
    position: usize,
    variant: u32,
    projections: &[PayloadProj],
) -> Option<Vec<(usize, usize, PayloadEdgePlan)>> {
    if projections.is_empty() {
        return None;
    }
    let mut plans: Vec<(usize, usize, PayloadEdgePlan)> = Vec::new();
    let mut direct = false;
    for &(pred_index, edge) in merge_incoming {
        let pred = &func.blocks[RBlockId(pred_index as u32)];
        let (_, args) = pred.term.edges()[edge];
        let &arg = args.get(position)?;
        if let Some((built_variant, fields)) = index.agg_fields.get(&arg) {
            if *built_variant != variant {
                return None;
            }
            let values = projections
                .iter()
                .map(|&(_, _, field, _, _)| fields.get(field as usize).copied())
                .collect::<Option<Vec<ValueId>>>()?;
            plans.push((pred_index, edge, PayloadEdgePlan::Direct(values)));
            direct = true;
            continue;
        }
        // A switch proves only the discriminant. It does not prove that storage
        // reachable through the opaque value stayed unchanged before this edge.
        if index.pinned[arg.0 as usize] {
            return None;
        }
        // A `Switch` case over the argument's own discriminant proves the variant on
        // that edge; the default edge names no variant and refuses.
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            ..
        } = &pred.term
        else {
            return None;
        };
        if index.discr_base.get(scrut) != Some(&arg) || edge >= cases.len() {
            return None;
        }
        let arg_ty = func.values[arg].ty;
        if table.transparent_field(arg_ty).is_some() {
            return None;
        }
        let variants = table.variants(table.peeled(arg_ty));
        let discr = variants.get(variant as usize)?.logical_discr;
        let width = table
            .int_info(*scrut_ty)
            .map_or(16, |(_, bits)| (bits / 8) as u8);
        if mask(cases[edge].0, width) != mask(discr as u128, width) {
            return None;
        }
        plans.push((pred_index, edge, PayloadEdgePlan::Split { arg }));
    }
    direct.then_some(plans)
}

fn find_splittable_payload_merge(
    func: &Func,
    table: &TypeTable,
    index: &PayloadMergeIndex,
) -> Option<PayloadSplitPlan> {
    for (merge_index, merge_incoming) in index.incoming.iter().enumerate().skip(1) {
        let merge_id = RBlockId(merge_index as u32);
        for position in 0..func.blocks[merge_id].params.len() {
            let param = func.blocks[merge_id].params[position];
            let p_idx = param.0 as usize;
            if !index.is_merge_param[p_idx] || index.invalid[p_idx] {
                continue;
            }
            // Every use must be a `Field` of one same downcast variant; anything else — another
            // op, an edge argument, a scrutinee, a return — keeps the object whole.
            let Some(variant) = index.param_variant[p_idx] else {
                continue;
            };
            let Some(projections) = index.param_projs.get(&param) else {
                continue;
            };
            // Every projection's result becomes a parameter of its own — two reads of one field
            // simply bind the same passed value twice, which spares the rewrite any use
            // tracking (and a `Move` it must not duplicate).
            let Some(edges) = plan_payload_merge_edges(
                func,
                table,
                index,
                merge_incoming,
                position,
                variant,
                projections,
            ) else {
                continue;
            };
            return Some(PayloadSplitPlan {
                merge_index,
                position,
                variant,
                projections: projections.clone(),
                edges,
            });
        }
    }
    None
}

fn apply_payload_merge_split(func: &mut Func, plan: PayloadSplitPlan, cfg: &mut CfgCache) {
    let PayloadSplitPlan {
        merge_index,
        position,
        variant,
        projections,
        edges,
    } = plan;
    let merge_id = RBlockId(merge_index as u32);

    // Params first: every projection result becomes a parameter, in projection order, and the
    // projection ops are deleted (descending op order keeps the indices valid within a block).
    let new_params: Vec<ValueId> = projections
        .iter()
        .map(|&(_, _, _, result, _)| result)
        .collect();
    func.blocks[merge_id]
        .params
        .splice(position..=position, new_params);
    let mut by_block: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &(block_index, op_index, _, _, _) in &projections {
        by_block.entry(block_index).or_default().push(op_index);
    }
    for (block_index, mut ops) in by_block {
        ops.sort_unstable_by(|a, b| b.cmp(a));
        for op_index in ops {
            func.blocks[RBlockId(block_index as u32)]
                .plain_ops
                .remove(op_index);
        }
    }

    // Rewrite each incoming edge according to its plan.
    let origin = projections[0].4;
    for (pred_index, edge, edge_plan) in edges {
        let pred_id = RBlockId(pred_index as u32);
        match edge_plan {
            PayloadEdgePlan::Direct(values) => {
                let mut values = Some(values);
                let mut idx = 0usize;
                func.blocks[pred_id].term.edges_mut(|_, args| {
                    if idx == edge {
                        if let Some(vals) = values.take() {
                            args.splice(position..=position, vals);
                        }
                    }
                    idx += 1;
                });
            }
            PayloadEdgePlan::Split { arg } => {
                // A new block on the edge alone: the field reads the switch proved,
                // then the jump the edge was making, with the fields in the object's
                // place. One read per distinct field; a repeated projection binds the
                // same read twice.
                let mut args: Vec<ValueId> = func.blocks[pred_id].term.edges()[edge].1.to_vec();
                let mut values = Vec::with_capacity(projections.len());
                let mut ops = Vec::with_capacity(projections.len());
                for &(_, _, field, result, _) in &projections {
                    let value = func.push_value(func.values[result].ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(value),
                        origin,
                        kind: OpKind::Field {
                            base: arg,
                            variant: Some(variant),
                            field,
                        },
                    });
                    values.push(value);
                }
                args.splice(position..=position, values);
                let split_id = func.blocks.next_idx();
                func.blocks.push(RBlock {
                    id: split_id,
                    params: Vec::new(),
                    plain_ops: ops,
                    term: RTerm::Goto(merge_id, args),
                });
                let mut idx = 0usize;
                func.blocks[pred_id].term.edges_mut(|target, edge_args| {
                    if idx == edge {
                        edge_args.clear();
                        *target = split_id;
                    }
                    idx += 1;
                });
                cfg.invalidate();
            }
        }
    }
}

/// One splitting step: finds the first splittable merge parameter and rewrites it. Reports
/// whether it did anything.
fn split_one_payload_merge(func: &mut Func, table: &TypeTable, cfg: &mut CfgCache) -> bool {
    let Some(index) = index_payload_merges(func, table) else {
        return false;
    };
    let Some(plan) = find_splittable_payload_merge(func, table, &index) else {
        return false;
    };
    apply_payload_merge_split(func, plan, cfg);
    true
}

/// Deletes the blocks the entry does not reach and renumbers the rest densely.
///
/// Dense, index-equal block ids are a verifier rule, so the renumber is not optional. Values
/// defined only in a deleted block keep their slot in `Func::values`: an SSA value with no
/// definition site is only an error where it is used, and nothing uses these.
pub(super) fn remove_unreachable_blocks(func: &mut Func, cfg: &CfgCache) -> bool {
    let n_blocks = func.blocks.len();
    if n_blocks == 0 {
        return false;
    }
    let seen = if let Some(cached) = cfg.get_cached() {
        if cached.doms.rpo.len() == n_blocks {
            return false;
        }
        (0..n_blocks)
            .map(|i| cached.doms.is_reachable(RBlockId(i as u32)))
            .collect::<Vec<bool>>()
    } else {
        let mut seen = vec![false; n_blocks];
        seen[0] = true;
        let mut stack = vec![RBlockId(0)];
        while let Some(block) = stack.pop() {
            func.blocks[block].term.for_each_succ(|successor| {
                let index = successor.0 as usize;
                if index < n_blocks && !seen[index] {
                    seen[index] = true;
                    stack.push(successor);
                }
            });
        }
        if seen.iter().all(|reached| *reached) {
            return false;
        }
        seen
    };
    let mut remap: Vec<Option<RBlockId>> = vec![None; n_blocks];
    let mut next = 0u32;
    for (index, reached) in seen.iter().enumerate() {
        if *reached {
            remap[index] = Some(RBlockId(next));
            next += 1;
        }
    }
    let mut kept = Vec::with_capacity(next as usize);
    for (index, mut block) in std::mem::take(&mut func.blocks).into_iter().enumerate() {
        if !seen[index] {
            continue;
        }
        block.id = remap[index].expect("a kept block has a new id");
        block.term.targets_mut(|target| {
            // A successor of a reachable block is reachable, so the remap always has it.
            *target = remap[target.0 as usize].expect("a successor of a reachable block is kept");
        });
        kept.push(block);
    }
    func.blocks = kept.into();
    true
}
