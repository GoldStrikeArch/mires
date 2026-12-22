//! Phase 4B: Linker-driven Direct-DOM optional runtime plugin slicing and dead-factory sweeping.

use std::collections::{BTreeMap, BTreeSet};

use mires_jsast::artifact::ReactPluginUsage;
use mires_marker_abi::host::HostIntrinsic;
use mires_object::jir::semantic::{CallSemantic, DropGlue, HostPayload, TypeId};

use crate::item::{JsName, LinkItem};
use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::OriginId;
use crate::jir::repr::{Carrier, Func, InvokeOp, Op, OpKind, RCallee, RTerm, ValueId};
use crate::opt::memo_slots::call_host_intrinsic;
use crate::opt::tx::{try_rewrite_func_with_interns, Evidence, TxOutcome};

use super::super::common::{build_defs_and_uses, host_marker_op, DefsAndUses};
use super::super::eq_synth::ensure_synth_interns;
use super::ir_util::{for_each_const_global_ref, peel_value, sweep_dead_value_ops};
use super::templates::{collect_tpl_spec_strings, CanonicalTemplateSpec, TplSliceBuilder};
use super::{
    all_runtime_plugins, FuncTable, IslandFactFlags, IslandMode, IslandPlan, IslandPluginSite,
    PLUGIN_ARRAY_LEN, PLUGIN_SLOT_BOOL_ATTR, PLUGIN_SLOT_CHILD, PLUGIN_SLOT_CTX,
    PLUGIN_SLOT_EXTRA_HOOKS, PLUGIN_SLOT_PORTAL, PLUGIN_SLOT_STYLE, PLUGIN_SLOT_SVG,
    PLUGIN_SLOT_TPL_PLUGIN, PLUGIN_SLOT_TPL_SPECS,
};

pub(super) fn compute_island_plugin_needs(
    funcs: &FuncTable,
    plan: &IslandPlan,
) -> Option<ReactPluginUsage> {
    let mut needs = ReactPluginUsage::default();
    let mut seen = BTreeSet::new();
    let mut work = Vec::new();
    let mut has_active_island = false;

    for site in &plan.root_sites {
        if !plan.active_live.contains(&site.caller) {
            continue;
        }
        let Some(&mode) = plan.root_modes.get(&site.body_name) else {
            continue;
        };
        if !matches!(mode, IslandMode::PureDom | IslandMode::HybridDom) {
            continue;
        }
        has_active_island = true;
        if mode == IslandMode::HybridDom {
            needs.portal = true;
        }
        if plan.island_facts.get(&site.body_name).is_none_or(|f| {
            f.has(IslandFactFlags::READS_CONTEXT | IslandFactFlags::PROVIDES_CONTEXT)
        }) {
            needs.ctx = true;
        }
        for seed in [&site.body_name, &site.cb_fn_name] {
            if !plan.runtime.runtime_fns.contains(seed) && seen.insert(seed.clone()) {
                work.push(seed.clone());
            }
        }
    }

    if !has_active_island {
        return None;
    }

    let mut reached_dom_child = false;
    while let Some(cur) = work.pop() {
        if matches!(funcs.get(&cur), Some(Err(_))) {
            return Some(all_runtime_plugins());
        }
        if let Some(f) = plan.island_facts.get(&cur) {
            if f.has(IslandFactFlags::READS_CONTEXT | IslandFactFlags::PROVIDES_CONTEXT) {
                needs.ctx = true;
            }
        }
        let Some(scan) = plan.local_scans.get(&cur) else {
            continue;
        };
        needs.merge_from(scan.local_plugins);
        for c in scan
            .direct_callees
            .iter()
            .chain(scan.box_or_memo_closures.iter())
            .chain(scan.indirect_callees.iter())
        {
            if !plan.runtime.runtime_fns.contains(c) && seen.insert(c.clone()) {
                work.push(c.clone());
            }
        }
        for &site_idx in &scan.internal_comp_sites {
            if plan.dom_child_indices.contains(&site_idx) {
                reached_dom_child = true;
                let comp_body = &plan.reg_sites[site_idx].comp_body;
                if !plan.runtime.runtime_fns.contains(comp_body) && seen.insert(comp_body.clone()) {
                    work.push(comp_body.clone());
                }
            }
        }
    }

    if reached_dom_child || !plan.dom_child_indices.is_empty() {
        needs.child = true;
    }

    Some(needs)
}

fn intern_tpl_spec_strings(
    next_interns: &mut Interns,
    tpl_specs: &[CanonicalTemplateSpec],
) -> BTreeMap<String, StrId> {
    let mut str_ids: BTreeMap<String, StrId> = BTreeMap::new();
    if tpl_specs.is_empty() {
        return str_ids;
    }
    let mut all_strs = BTreeSet::new();
    for spec in tpl_specs {
        all_strs.insert(spec.root_tag.clone());
        all_strs.insert(spec.html_str.clone());
        if let Some(attrs) = &spec.slot_attrs {
            for a in attrs.iter().flatten() {
                all_strs.insert(a.clone());
            }
        }
        collect_tpl_spec_strings(&spec.root_tree, &mut all_strs);
    }
    for s in all_strs {
        let sid = next_interns.intern_str(&s);
        str_ids.insert(s, sid);
    }
    str_ids
}

struct PluginRewritePlan {
    origin: OriginId,
    slots_to_rewrite: Vec<(usize, ValueId, TypeId, Carrier)>,
    slot10_info: Option<(ValueId, TypeId, Carrier)>,
}

fn plan_plugin_slot_rewrites(
    candidate: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    plugin_site: &IslandPluginSite,
    desired_pruned: &[usize],
    has_tpl_specs: bool,
) -> Option<PluginRewritePlan> {
    let arr_op = candidate.blocks[plugin_site.block].op(plugin_site.op_idx)?;
    if call_host_intrinsic(arr_op, interns) != Some(HostIntrinsic::ArrLit) {
        return None;
    }
    let OpKind::Call { args, .. } = &arr_op.kind else {
        return None;
    };
    if args.len() != PLUGIN_ARRAY_LEN {
        return None;
    }
    let mut slots_to_rewrite = Vec::new();
    for &slot in desired_pruned {
        let arg = args[slot];
        let already_null = du.defs[peel_value(candidate, interns, &du.defs, arg)]
            .and_then(|(bi, oi)| candidate.blocks[bi].op(oi))
            .is_some_and(|op| call_host_intrinsic(op, interns) == Some(HostIntrinsic::Null));
        if !already_null {
            slots_to_rewrite.push((
                slot,
                arg,
                candidate.values[arg].ty,
                candidate.values[arg].carrier,
            ));
        }
    }
    let slot10_info = has_tpl_specs.then(|| {
        let a10 = args[PLUGIN_SLOT_TPL_SPECS];
        (a10, candidate.values[a10].ty, candidate.values[a10].carrier)
    });
    if slots_to_rewrite.is_empty() && slot10_info.is_none() {
        return None;
    }
    Some(PluginRewritePlan {
        origin: arr_op.origin,
        slots_to_rewrite,
        slot10_info,
    })
}

fn splice_and_rewrite_plugin_arr(
    candidate: &mut Func,
    plugin_site: &IslandPluginSite,
    inserted_ops: Vec<Op>,
    null_by_ty: &BTreeMap<(TypeId, Carrier), ValueId>,
    slots_to_rewrite: &[(usize, ValueId, TypeId, Carrier)],
    new_slot10: Option<(ValueId, ValueId)>,
) -> Option<Vec<ValueId>> {
    let inserted_len = inserted_ops.len();
    let insert_at = if plugin_site.is_invoke {
        candidate.blocks[plugin_site.block].plain_ops.len()
    } else {
        plugin_site.op_idx
    };
    candidate.blocks[plugin_site.block]
        .plain_ops
        .splice(insert_at..insert_at, inserted_ops);

    let mut old_args = Vec::with_capacity(slots_to_rewrite.len() + 1);
    let rewrite_args = |args: &mut Vec<ValueId>, old_args: &mut Vec<ValueId>| {
        for &(slot, old_arg, ty, carrier) in slots_to_rewrite {
            args[slot] = null_by_ty[&(ty, carrier)];
            old_args.push(old_arg);
        }
        if let Some((old_a10, specs_v)) = new_slot10 {
            args[PLUGIN_SLOT_TPL_SPECS] = specs_v;
            old_args.push(old_a10);
        }
    };

    if plugin_site.is_invoke {
        let old_term = std::mem::replace(
            &mut candidate.blocks[plugin_site.block].term,
            RTerm::Unreachable,
        );
        let RTerm::Invoke {
            op: inv,
            normal,
            unwind,
        } = old_term
        else {
            candidate.blocks[plugin_site.block].term = old_term;
            return None;
        };
        let mut op = inv.into_op();
        let OpKind::Call { args, .. } = &mut op.kind else {
            return None;
        };
        rewrite_args(args, &mut old_args);
        candidate.blocks[plugin_site.block].term = RTerm::Invoke {
            op: Box::new(
                InvokeOp::try_from_op(op).expect("invariant: rewritten plugins ArrLit is throwing"),
            ),
            normal,
            unwind,
        };
    } else {
        let arr_op =
            &mut candidate.blocks[plugin_site.block].plain_ops[plugin_site.op_idx + inserted_len];
        let OpKind::Call { args, .. } = &mut arr_op.kind else {
            return None;
        };
        rewrite_args(args, &mut old_args);
    }

    Some(old_args)
}

fn collect_remaining_func_callees(func: &Func, interns: &Interns) -> BTreeSet<JsName> {
    let mut remaining: BTreeSet<JsName> = BTreeSet::new();
    for blk in &func.blocks {
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => {
                    if let Some(cname) = interns.str(*link_name) {
                        remaining.insert(JsName::new(cname.to_owned()));
                    }
                }
                OpKind::Const(tree) => {
                    for_each_const_global_ref(tree, interns, |target| {
                        remaining.insert(JsName::new(target.to_owned()));
                    });
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    if let Some(cname) = interns.str(target.link_name) {
                        remaining.insert(JsName::new(cname.to_owned()));
                    }
                }
                _ => {}
            }
        }
    }
    remaining
}

fn is_removable_plugin_def(
    def_op: &Op,
    interns: &Interns,
    removed_callees: &mut BTreeSet<JsName>,
) -> bool {
    let (removable, direct_callee) = match &def_op.kind {
        OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Cast { .. }
        | OpKind::Aggregate { .. }
        | OpKind::Field { .. } => (true, None),
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            semantic: CallSemantic::Ordinary,
            ..
        } if args.is_empty() => (
            true,
            interns.str(*link_name).map(|s| JsName::new(s.to_owned())),
        ),
        OpKind::Call {
            args,
            semantic: CallSemantic::Host(HostPayload::Block(_)),
            ..
        } if args.is_empty() => (true, None),
        OpKind::Call { args, .. }
            if matches!(
                call_host_intrinsic(def_op, interns),
                Some(HostIntrinsic::Erase | HostIntrinsic::Read)
            ) && args.len() == 1 =>
        {
            (true, None)
        }
        OpKind::Call { args, .. }
            if call_host_intrinsic(def_op, interns) == Some(HostIntrinsic::Null)
                && args.is_empty() =>
        {
            (true, None)
        }
        _ => (false, None),
    };
    if removable {
        if let Some(callee_name) = direct_callee {
            removed_callees.insert(callee_name);
        }
    }
    removable
}

pub(super) fn slice_dom_island_plugins(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut FuncTable,
    plugin_site: &IslandPluginSite,
    needs: ReactPluginUsage,
    tpl_specs: &[CanonicalTemplateSpec],
) -> bool {
    let desired_pruned: Vec<usize> = [
        (PLUGIN_SLOT_CTX, !needs.ctx),
        (PLUGIN_SLOT_PORTAL, !needs.portal),
        (PLUGIN_SLOT_EXTRA_HOOKS, !needs.extra_hooks),
        (PLUGIN_SLOT_CHILD, !needs.child),
        (PLUGIN_SLOT_SVG, !needs.svg),
        (PLUGIN_SLOT_STYLE, !needs.style),
        (PLUGIN_SLOT_BOOL_ATTR, !needs.bool_attr),
        (PLUGIN_SLOT_TPL_PLUGIN, !needs.templates),
    ]
    .into_iter()
    .filter_map(|(slot, prune)| prune.then_some(slot))
    .collect();

    if desired_pruned.is_empty() && tpl_specs.is_empty() {
        return false;
    }

    let Some(orig_interns) = table
        .get(&plugin_site.fn_name)
        .and_then(|it| it.jir.interns())
    else {
        return false;
    };
    let mut next_interns = orig_interns.clone();
    let ids = ensure_synth_interns(&mut next_interns);
    let s_null = next_interns.intern_str(HostIntrinsic::Null.section_name());
    let str_ids = intern_tpl_spec_strings(&mut next_interns, tpl_specs);

    let Some(Ok(func_mut)) = funcs.get_mut(&plugin_site.fn_name) else {
        return false;
    };

    let mut removed_callees: BTreeSet<JsName> = BTreeSet::new();
    let outcome = try_rewrite_func_with_interns(func_mut, &next_interns, |candidate| {
        let du = build_defs_and_uses(candidate);
        let plan = plan_plugin_slot_rewrites(
            candidate,
            &next_interns,
            &du,
            plugin_site,
            &desired_pruned,
            !tpl_specs.is_empty(),
        )?;

        // Allocate one `HostIntrinsic::Null` value per unique `(ty, carrier)` among pruned
        // slots and insert them directly before the `ArrLit`.
        let mut null_by_ty: BTreeMap<(TypeId, Carrier), ValueId> = BTreeMap::new();
        let mut inserted_ops = Vec::new();
        for &(_, _, ty, carrier) in &plan.slots_to_rewrite {
            null_by_ty.entry((ty, carrier)).or_insert_with(|| {
                let nv = candidate.push_value(ty, carrier, plan.origin);
                let salt = 210 + inserted_ops.len() as u64;
                inserted_ops.push(host_marker_op(
                    Some(nv),
                    plan.origin,
                    s_null,
                    ids.base.s_memo_synth,
                    Vec::new(),
                    salt,
                ));
                nv
            });
        }

        let new_slot10 = plan.slot10_info.map(|(old_a10, ty10, carrier10)| {
            let mut sb =
                TplSliceBuilder::new(candidate, &ids, &str_ids, plan.origin, &mut inserted_ops);
            let specs_v = sb.emit_tpl_specs_array(s_null, tpl_specs, ty10, carrier10);
            (old_a10, specs_v)
        });

        let old_args = splice_and_rewrite_plugin_arr(
            candidate,
            plugin_site,
            inserted_ops,
            &null_by_ty,
            &plan.slots_to_rewrite,
            new_slot10,
        )?;

        sweep_dead_value_ops(candidate, old_args, |_, def_op| {
            is_removable_plugin_def(def_op, &next_interns, &mut removed_callees)
        });

        crate::opt::dce::cleanup::compact_values(candidate);
        Some((
            (),
            Evidence::StructuralOnly(
                "React island plugin factory specialization; structural SSA transformation",
            ),
        ))
    });

    let TxOutcome::Committed { func: updated, .. } = outcome else {
        return false;
    };

    let remaining_callees = collect_remaining_func_callees(&updated, &next_interns);
    if let Some(item) = table.get_mut(&plugin_site.fn_name) {
        item.jir.use_interns(next_interns);
        for dead in &removed_callees {
            if !remaining_callees.contains(dead) {
                item.refs.remove(dead);
                if let Some(summary) = item.jir.summary_mut() {
                    summary.deps.retain(|d| d != dead);
                }
            }
        }
    }
    *func_mut = updated;
    true
}
