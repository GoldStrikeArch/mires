//! Per-partition cross-partition import selection, external exposure analysis, and slice assembly.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jir::hash::Hash128;
use mires_object::jir::types::TypeId;
use mires_object::object::ItemKind;

use crate::analysis::heap::partition_facts::PartitionHeapFacts;
use crate::item::{JsName, LinkItem};
use crate::jir::summary::{ItemSummary, ThinFlags};
use crate::link::partition::PartitionId;
use crate::lower::js::ptr::ErasedCastFacts;
use crate::opt::devirtualize::MAX_PIC_TARGETS;
use crate::opts::{Opts, Profile};
use crate::plan::enum_repr::partition_facts::PartitionReprFacts;
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::pod_flat::PodFlatPlan;

use super::buckets::FastStrMap;
use super::keys::compute_slice_full_key;
use super::summary::{
    is_externally_pinned, item_has_virtual_call, valid_thin, CalleeRefInfo, GlobalDecisions,
    NO_SOLE_CALLER,
};
use super::{ImportThresholds, ThinLtoPartitionSlice, BASE_IMPORT_HOPS, MAX_IMPORT_HOPS};

// -------------------------------------------------------------------------------------------
// Per-partition slice, cross-partition inline import selection, and narrow cache keying
// -------------------------------------------------------------------------------------------

pub(super) struct SliceBuildCtx<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) entries: &'a [(&'a JsName, &'a LinkItem)],
    pub(super) reach_index: &'a FastStrMap<'a, u32>,
    pub(super) opts: &'a Opts,
    pub(super) opts_digest: Hash128,
    pub(super) bigint_prefix: Option<&'a str>,
    pub(super) spill_prefix: &'a str,
    pub(super) sentinel_err: &'a JsName,
    pub(super) extra_roots: &'a BTreeSet<&'a str>,
    pub(super) core_and_alloc_ids: &'a BTreeSet<u64>,
    pub(super) item_part: &'a [u32],
    pub(super) callee_refs: &'a [CalleeRefInfo],
    pub(super) self_recursive: &'a [bool],
    pub(super) sole_caller_of: &'a [u32],
    pub(super) has_missing_table_item: bool,
    pub(super) globals: &'a GlobalDecisions,
    pub(super) drop_glue_from_summary: &'a BTreeMap<TypeId, JsName>,
    pub(super) enum_repr: &'a EnumReprPlan,
    pub(super) pod_flat: &'a PodFlatPlan,
    pub(super) erased_cast_facts: Option<&'a ErasedCastFacts>,
    pub(super) part_facts: Option<&'a [PartitionReprFacts]>,
    pub(super) part_heap_facts: Option<&'a [PartitionHeapFacts]>,
    pub(super) cha_digest: Hash128,
    pub(super) cha_repr_digest: Hash128,
    pub(super) cha_heap_digest: Hash128,
    pub(super) cha_erased_cast_digest: Hash128,
    pub(super) program_b1_key: Option<Hash128>,
    pub(super) all_custom_panic_hook_names: &'a BTreeSet<JsName>,
    pub(super) hook_install_reachable: bool,
    pub(super) load_origins: bool,
}

#[derive(Clone, Copy, Default)]
pub(super) struct ImportFlags(u8);

impl ImportFlags {
    pub(super) const IN_LOOP: u8 = 1 << 0;
    pub(super) const HOT_CHAIN: u8 = 1 << 1;
    pub(super) const INLINE_ALWAYS: u8 = 1 << 2;
    pub(super) const INLINE_HINT: u8 = 1 << 3;
    pub(super) const IS_PURE_LEAF: u8 = 1 << 4;
    pub(super) const DEEP_HOP: u8 = 1 << 5;

    pub(super) const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }

    pub(super) fn set(&mut self, bit: u8) {
        self.0 |= bit;
    }

    pub(super) fn clear(&mut self, bit: u8) {
        self.0 &= !bit;
    }

    pub(super) fn merge_from(&mut self, other: Self) {
        let deep = self.has(Self::DEEP_HOP) && other.has(Self::DEEP_HOP);
        self.0 |= other.0 & !Self::DEEP_HOP;
        if !deep {
            self.clear(Self::DEEP_HOP);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ImportCandidateIdx {
    pub(super) callee_idx: u32,
    pub(super) flags: ImportFlags,
    pub(super) est_bytes: u64,
    /// `owner_idx + 1` when reached via a globally unique sole-caller chain from a single item in
    /// `part_items`; `NO_SOLE_CALLER` (`0`) otherwise.
    pub(super) sole_root: u32,
    /// Imported parent that discovered this candidate (`None` for hop-0 / local bridges), used to
    /// propagate `HOT_CHAIN` back up multi-hop iterator/closure chains.
    pub(super) parent_import: Option<u32>,
}

#[derive(Clone, Copy)]
pub(super) struct ImportEdgeQuery {
    pub(super) callee_idx: u32,
    pub(super) in_loop: bool,
    pub(super) has_const_arg: bool,
    pub(super) sole_root: u32,
    pub(super) deep_hop: bool,
    pub(super) parent_import: Option<u32>,
}

#[derive(Clone, Copy)]
struct FrontierNode {
    caller_idx: u32,
    in_loop: bool,
    sole_root: u32,
}

pub(super) struct SliceKeyParts<'a> {
    pub(super) part_idx: u32,
    pub(super) pid: &'a PartitionId,
    pub(super) part_items: &'a [u32],
    pub(super) import_indices: &'a [u32],
    pub(super) imported_sole_callers: &'a [(u32, u32)],
    pub(super) ext_reach: &'a [u32],
    pub(super) ext_non_reach: &'a [&'a JsName],
    pub(super) has_relevant_cha: bool,
    pub(super) local_only_indices: &'a [u32],
}

pub(super) fn is_offered_item(item: &LinkItem, _opts: &Opts) -> bool {
    item.jir.summary().is_some_and(|s| s.has_body())
}

pub(super) struct PartitionPreSlice<'a> {
    pub(super) ext_reach: Vec<u32>,
    pub(super) ext_non_reach: Vec<&'a JsName>,
    pub(super) import_indices: Vec<u32>,
    pub(super) imported_sole_callers: Vec<(u32, u32)>,
    pub(super) has_virtual_calls: bool,
}

#[expect(
    clippy::too_many_lines,
    reason = "BFS slice collector combining external imports, local in-loop bridges, and in-loop upgrade re-expansion"
)]
pub(super) fn collect_partition_pre_slice<'a>(
    ctx: &SliceBuildCtx<'a>,
    part_idx: u32,
    part_items: &[u32],
) -> PartitionPreSlice<'a> {
    let thresholds = ImportThresholds::for_profile(ctx.opts.profile());
    let mut ext_reach: Vec<u32> = Vec::new();
    let mut ext_non_reach: Vec<&'a JsName> = Vec::new();
    let mut hop0_candidates: Vec<ImportCandidateIdx> = Vec::new();
    let mut local_in_loop_expanded: BTreeSet<u32> = BTreeSet::new();
    let mut local_hop0_seeds: Vec<(u32, Option<u32>)> = Vec::new();

    for &idx_u32 in part_items {
        let idx = idx_u32 as usize;
        let (_name, item) = ctx.entries[idx];

        for dep in &item.refs {
            if let Some(&dep_idx) = ctx.reach_index.get(dep.as_str()) {
                if ctx.item_part[dep_idx as usize] != part_idx {
                    ext_reach.push(dep_idx);
                    if item.kind == ItemKind::Fn {
                        consider_drop_glue_ref_import(
                            ctx,
                            thresholds,
                            dep_idx,
                            false,
                            false,
                            None,
                            &mut hop0_candidates,
                        );
                    }
                }
            } else if ctx.table.contains_key(dep) {
                ext_non_reach.push(dep);
            }
        }

        let Some(thin) = valid_thin(item) else {
            continue;
        };

        if let Some(vtable) = thin.as_vtable() {
            for method in vtable.methods.iter().flatten() {
                if let Some(&m_idx) = ctx.reach_index.get(method.as_str()) {
                    if ctx.item_part[m_idx as usize] != part_idx {
                        ext_reach.push(m_idx);
                    }
                } else if ctx.table.contains_key(method) {
                    ext_non_reach.push(method);
                }
            }
        }

        for edge in thin.call_edges() {
            if let Some(&callee_idx) = ctx.reach_index.get(edge.callee.as_str()) {
                if ctx.item_part[callee_idx as usize] != part_idx {
                    ext_reach.push(callee_idx);
                    let sole_root = if ctx.sole_caller_of[callee_idx as usize] == idx_u32 + 1 {
                        idx_u32 + 1
                    } else {
                        NO_SOLE_CALLER
                    };
                    consider_import_edge(
                        ctx,
                        thresholds,
                        ImportEdgeQuery {
                            callee_idx,
                            in_loop: edge.in_loop,
                            has_const_arg: edge.const_arg_mask != 0,
                            sole_root,
                            deep_hop: false,
                            parent_import: None,
                        },
                        &mut hop0_candidates,
                    );
                } else if edge.in_loop
                    && is_local_in_loop_bridge(ctx, thresholds, callee_idx)
                    && local_in_loop_expanded.insert(callee_idx)
                {
                    local_hop0_seeds.push((callee_idx, None));
                }
            } else if ctx.table.contains_key(&edge.callee) {
                ext_non_reach.push(&edge.callee);
            }
        }
    }

    ext_reach.sort_unstable();
    ext_reach.dedup();
    if !ext_non_reach.is_empty() {
        ext_non_reach.sort_unstable();
        ext_non_reach.dedup();
    }

    // Explore up to a generous multiple of `max_imports_per_partition` across all hops before
    // applying the final global priority cap, so cold top-level hop-0/1 imports never starve
    // deeper in-loop / closure / `#[inline]` adapter chains.
    let explore_cap = thresholds.max_imports_per_partition.saturating_mul(4);
    let mut discovered: BTreeMap<u32, ImportCandidateIdx> = BTreeMap::new();
    let mut unused_upgrades: Vec<FrontierNode> = Vec::new();
    if !local_hop0_seeds.is_empty() {
        local_hop0_seeds.sort_unstable_by_key(|&(idx, _)| idx);
        expand_local_in_loop_bridges(
            ctx,
            thresholds,
            part_idx,
            false,
            local_hop0_seeds,
            &mut local_in_loop_expanded,
            &mut discovered,
            &mut hop0_candidates,
            &mut unused_upgrades,
        );
    }

    let hop0_accepted = cap_hop_candidates(hop0_candidates, explore_cap);
    let mut frontier: Vec<FrontierNode> = Vec::with_capacity(hop0_accepted.len());
    for cand in hop0_accepted {
        discovered.insert(cand.callee_idx, cand);
        frontier.push(FrontierNode {
            caller_idx: cand.callee_idx,
            in_loop: cand.flags.has(ImportFlags::IN_LOOP),
            sole_root: cand.sole_root,
        });
    }

    for hop in 1..MAX_IMPORT_HOPS {
        if frontier.is_empty() {
            break;
        }
        let deep_hop = hop >= BASE_IMPORT_HOPS;
        let remaining_explore = explore_cap.saturating_sub(discovered.len());
        let mut next_candidates: Vec<ImportCandidateIdx> = Vec::new();
        let mut upgraded_frontier: Vec<FrontierNode> = Vec::new();
        let mut local_seeds: Vec<(u32, Option<u32>)> = Vec::new();
        for parent in &frontier {
            let caller_idx = parent.caller_idx;
            let (_, caller_item) = ctx.entries[caller_idx as usize];
            let Some(thin) = valid_thin(caller_item) else {
                continue;
            };
            let mut parent_has_internal_loop_edge = false;
            for edge in thin.call_edges() {
                let Some(&callee_idx) = ctx.reach_index.get(edge.callee.as_str()) else {
                    continue;
                };
                if edge.in_loop {
                    parent_has_internal_loop_edge = true;
                }
                let edge_in_loop = parent.in_loop || edge.in_loop;
                if ctx.item_part[callee_idx as usize] == part_idx {
                    // Propagate `in_loop` transitively across compact local-partition closures /
                    // helpers invoked from an imported adapter loop (e.g.
                    // `find_matching_index -> Chain::find -> local closure -> ext is_match`)
                    // within the same hop so local closure chains consume zero cross-partition hops.
                    if edge_in_loop
                        && is_local_in_loop_bridge(ctx, thresholds, callee_idx)
                        && local_in_loop_expanded.insert(callee_idx)
                    {
                        local_seeds.push((callee_idx, Some(caller_idx)));
                    }
                    continue;
                }
                if let Some(existing) = discovered.get_mut(&callee_idx) {
                    if existing.flags.has(ImportFlags::DEEP_HOP) && !deep_hop {
                        existing.flags.clear(ImportFlags::DEEP_HOP);
                    }
                    // If an already-discovered callee was first reached outside a loop and is later
                    // reached inside a loop, upgrade it and re-expand its outgoing edges once with
                    // `in_loop = true` (zero extra import slots consumed).
                    if !existing.flags.has(ImportFlags::IN_LOOP) && edge_in_loop {
                        existing.flags.set(ImportFlags::IN_LOOP);
                        let existing_parent = existing.parent_import;
                        upgraded_frontier.push(FrontierNode {
                            caller_idx: callee_idx,
                            in_loop: true,
                            sole_root: existing.sole_root,
                        });
                        mark_hot_chain(&mut discovered, existing_parent);
                        mark_hot_chain(&mut discovered, Some(caller_idx));
                    }
                    continue;
                }
                if remaining_explore == 0 {
                    continue;
                }
                let sole_root = if parent.sole_root != NO_SOLE_CALLER
                    && ctx.sole_caller_of[callee_idx as usize] == caller_idx + 1
                {
                    parent.sole_root
                } else {
                    NO_SOLE_CALLER
                };
                consider_import_edge(
                    ctx,
                    thresholds,
                    ImportEdgeQuery {
                        callee_idx,
                        in_loop: edge_in_loop,
                        has_const_arg: edge.const_arg_mask != 0,
                        sole_root,
                        deep_hop,
                        parent_import: Some(caller_idx),
                    },
                    &mut next_candidates,
                );
            }
            if parent_has_internal_loop_edge {
                mark_hot_chain(&mut discovered, Some(caller_idx));
            }
            if remaining_explore > 0 {
                for dep in &caller_item.refs {
                    let Some(&callee_idx) = ctx.reach_index.get(dep.as_str()) else {
                        continue;
                    };
                    if ctx.item_part[callee_idx as usize] != part_idx
                        && !discovered.contains_key(&callee_idx)
                    {
                        consider_drop_glue_ref_import(
                            ctx,
                            thresholds,
                            callee_idx,
                            parent.in_loop,
                            deep_hop,
                            Some(caller_idx),
                            &mut next_candidates,
                        );
                    }
                }
            }
        }
        if !local_seeds.is_empty() {
            local_seeds.sort_unstable_by_key(|&(idx, _)| idx);
            expand_local_in_loop_bridges(
                ctx,
                thresholds,
                part_idx,
                deep_hop,
                local_seeds,
                &mut local_in_loop_expanded,
                &mut discovered,
                &mut next_candidates,
                &mut upgraded_frontier,
            );
        }
        let next_accepted = cap_hop_candidates(next_candidates, remaining_explore);
        let mut next_frontier = Vec::with_capacity(next_accepted.len() + upgraded_frontier.len());
        for cand in next_accepted {
            if cand.flags.has(ImportFlags::IN_LOOP) {
                mark_hot_chain(&mut discovered, cand.parent_import);
            }
            discovered.insert(cand.callee_idx, cand);
            next_frontier.push(FrontierNode {
                caller_idx: cand.callee_idx,
                in_loop: cand.flags.has(ImportFlags::IN_LOOP),
                sole_root: cand.sole_root,
            });
        }
        upgraded_frontier.sort_unstable_by_key(|n| n.caller_idx);
        upgraded_frontier.dedup_by_key(|n| n.caller_idx);
        next_frontier.extend(upgraded_frontier);
        frontier = next_frontier;
    }

    let mut accepted = select_final_imports(
        discovered,
        thresholds.max_imports_per_partition,
        thresholds.max_deep_hop_imports_per_partition,
    );

    let ssa_pic = matches!(ctx.opts.profile(), Some(Profile::ReleaseSpeed));
    let item_needs_cha = |item: &LinkItem| {
        item_has_virtual_call(item)
            || (ssa_pic && valid_thin(item).is_some_and(|t| t.drop_glue_ty().is_some()))
    };
    let has_virtual_calls = !ctx.globals.cha_targets.is_empty()
        && (part_items
            .iter()
            .any(|&idx| item_needs_cha(ctx.entries[idx as usize].1))
            || accepted
                .keys()
                .any(|&idx| item_needs_cha(ctx.entries[idx as usize].1)));

    // Under `ReleaseSpeed`, import small CHA/PIC target methods and concrete drop glues across
    // partitions so Stage 2 can inline them directly into SSA PIC arms.
    if has_virtual_calls && ssa_pic {
        let remaining = thresholds
            .max_imports_per_partition
            .saturating_sub(accepted.len());
        if remaining > 0 {
            let mut pic_candidates: Vec<ImportCandidateIdx> = Vec::new();
            for target in ctx.globals.cha_targets.values() {
                let Some((vtables, _)) = target.vtables() else {
                    continue;
                };
                // Never blindly import methods/drop-glues from wide traits (> MAX_PIC_TARGETS);
                // signature-filtered devirtualization still runs in Stage 2 via `relevant_cha`.
                if vtables.len() > MAX_PIC_TARGETS {
                    continue;
                }
                for vtable_name in vtables {
                    let Some(&vt_idx) = ctx.reach_index.get(vtable_name.as_str()) else {
                        continue;
                    };
                    let Some(vfact) =
                        valid_thin(ctx.entries[vt_idx as usize].1).and_then(|t| t.as_vtable())
                    else {
                        continue;
                    };
                    for method in vfact.methods.iter().flatten() {
                        if let Some(&m_idx) = ctx.reach_index.get(method.as_str()) {
                            if ctx.item_part[m_idx as usize] != part_idx
                                && !accepted.contains_key(&m_idx)
                            {
                                consider_import_edge(
                                    ctx,
                                    thresholds,
                                    ImportEdgeQuery {
                                        callee_idx: m_idx,
                                        in_loop: false,
                                        has_const_arg: false,
                                        sole_root: NO_SOLE_CALLER,
                                        deep_hop: false,
                                        parent_import: None,
                                    },
                                    &mut pic_candidates,
                                );
                            }
                        }
                    }
                    if let Some(dg) = ctx.drop_glue_from_summary.get(&vfact.concrete) {
                        if let Some(&dg_idx) = ctx.reach_index.get(dg.as_str()) {
                            if ctx.item_part[dg_idx as usize] != part_idx
                                && !accepted.contains_key(&dg_idx)
                            {
                                consider_import_edge(
                                    ctx,
                                    thresholds,
                                    ImportEdgeQuery {
                                        callee_idx: dg_idx,
                                        in_loop: false,
                                        has_const_arg: false,
                                        sole_root: NO_SOLE_CALLER,
                                        deep_hop: false,
                                        parent_import: None,
                                    },
                                    &mut pic_candidates,
                                );
                            }
                        }
                    }
                }
            }
            for cand in cap_hop_candidates(pic_candidates, remaining) {
                accepted.insert(cand.callee_idx, cand);
            }
        }
    }

    let mut import_indices: Vec<u32> = Vec::with_capacity(accepted.len());
    let mut imported_sole_callers: Vec<(u32, u32)> = Vec::new();
    for (callee_idx, cand) in accepted {
        import_indices.push(callee_idx);
        if cand.sole_root != NO_SOLE_CALLER {
            imported_sole_callers.push((callee_idx, cand.sole_root - 1));
        }
    }

    PartitionPreSlice {
        ext_reach,
        ext_non_reach,
        import_indices,
        imported_sole_callers,
        has_virtual_calls,
    }
}

pub(super) fn mark_imported_refs_externally_exposed(
    ctx: &SliceBuildCtx<'_>,
    src_idx: u32,
    importing_part: u32,
    exposed: &mut [bool],
) {
    if ctx.item_part[src_idx as usize] != importing_part {
        exposed[src_idx as usize] = true;
    }
    let (_, src_item) = ctx.entries[src_idx as usize];
    for dep in &src_item.refs {
        if let Some(&dep_idx) = ctx.reach_index.get(dep.as_str()) {
            if ctx.item_part[dep_idx as usize] != importing_part {
                exposed[dep_idx as usize] = true;
            }
            let (_, dep_item) = ctx.entries[dep_idx as usize];
            if dep_item.kind == ItemKind::Vtable {
                if let Some(vtable) = valid_thin(dep_item).and_then(|t| t.as_vtable()) {
                    for method in vtable.methods.iter().flatten() {
                        if let Some(&m_idx) = ctx.reach_index.get(method.as_str()) {
                            if ctx.item_part[m_idx as usize] != importing_part {
                                exposed[m_idx as usize] = true;
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(thin) = valid_thin(src_item) {
        for edge in thin.call_edges() {
            if let Some(&c_idx) = ctx.reach_index.get(edge.callee.as_str()) {
                if ctx.item_part[c_idx as usize] != importing_part {
                    exposed[c_idx as usize] = true;
                }
            }
        }
    }
}

pub(super) fn compute_externally_exposed_by_inline(
    ctx: &SliceBuildCtx<'_>,
    pre_slices: &[Option<PartitionPreSlice<'_>>],
) -> Vec<bool> {
    let mut exposed = vec![false; ctx.entries.len()];
    let mut cha_method_indices: Vec<u32> = Vec::new();
    for target in ctx.globals.cha_targets.values() {
        let Some((vtables, _)) = target.vtables() else {
            continue;
        };
        for vtable_name in vtables {
            let Some(&vt_idx) = ctx.reach_index.get(vtable_name.as_str()) else {
                continue;
            };
            if let Some(vtable) =
                valid_thin(ctx.entries[vt_idx as usize].1).and_then(|t| t.as_vtable())
            {
                for method in vtable.methods.iter().flatten() {
                    if let Some(&m_idx) = ctx.reach_index.get(method.as_str()) {
                        cha_method_indices.push(m_idx);
                    }
                }
                if let Some(dg) = ctx.drop_glue_from_summary.get(&vtable.concrete) {
                    if let Some(&dg_idx) = ctx.reach_index.get(dg.as_str()) {
                        cha_method_indices.push(dg_idx);
                    }
                }
            }
        }
    }
    cha_method_indices.sort_unstable();
    cha_method_indices.dedup();

    for (p_idx, pre_opt) in pre_slices.iter().enumerate() {
        let Some(pre) = pre_opt.as_ref() else {
            continue;
        };
        let importing_part = p_idx as u32;
        for &imp_idx in &pre.import_indices {
            mark_imported_refs_externally_exposed(ctx, imp_idx, importing_part, &mut exposed);
        }
        if pre.has_virtual_calls {
            for &m_idx in &cha_method_indices {
                mark_imported_refs_externally_exposed(ctx, m_idx, importing_part, &mut exposed);
            }
        }
    }
    exposed
}

pub(super) fn finish_partition_slice(
    ctx: &SliceBuildCtx<'_>,
    part_idx: u32,
    pid: &PartitionId,
    part_items: &[u32],
    pre: &PartitionPreSlice<'_>,
    exposed_by_inline: &[bool],
) -> ThinLtoPartitionSlice {
    let mut local_only_indices: Vec<u32> = Vec::new();
    for &idx_u32 in part_items {
        let idx = idx_u32 as usize;
        let (name, item) = ctx.entries[idx];
        if !ctx.has_missing_table_item
            && item.kind == ItemKind::Fn
            && is_offered_item(item, ctx.opts)
            && !is_externally_pinned(name, item, ctx.extra_roots)
            && ctx.callee_refs[idx].all_referrers_local()
            && !exposed_by_inline[idx]
        {
            local_only_indices.push(idx_u32);
        }
    }

    let relevant_cha = if pre.has_virtual_calls {
        ctx.globals.cha_targets.clone()
    } else {
        BTreeMap::new()
    };

    let full_key = compute_slice_full_key(
        ctx,
        &SliceKeyParts {
            part_idx,
            pid,
            part_items,
            import_indices: &pre.import_indices,
            imported_sole_callers: &pre.imported_sole_callers,
            ext_reach: &pre.ext_reach,
            ext_non_reach: &pre.ext_non_reach,
            has_relevant_cha: pre.has_virtual_calls,
            local_only_indices: &local_only_indices,
        },
    );

    let items: Vec<JsName> = part_items
        .iter()
        .map(|&idx| ctx.entries[idx as usize].0.clone())
        .collect();
    let inline_imports: BTreeSet<JsName> = pre
        .import_indices
        .iter()
        .map(|&idx| ctx.entries[idx as usize].0.clone())
        .collect();
    let imported_sole_callers: BTreeMap<JsName, JsName> = pre
        .imported_sole_callers
        .iter()
        .map(|&(callee_idx, caller_idx)| {
            (
                ctx.entries[callee_idx as usize].0.clone(),
                ctx.entries[caller_idx as usize].0.clone(),
            )
        })
        .collect();
    let external_deps: BTreeSet<JsName> = pre
        .ext_reach
        .iter()
        .map(|&idx| ctx.entries[idx as usize].0.clone())
        .chain(pre.ext_non_reach.iter().copied().cloned())
        .collect();
    let local_only_callees: BTreeSet<JsName> = local_only_indices
        .iter()
        .map(|&idx| ctx.entries[idx as usize].0.clone())
        .collect();

    ThinLtoPartitionSlice {
        partition: pid.clone(),
        items,
        inline_imports,
        imported_sole_callers,
        external_deps,
        relevant_cha,
        local_only_callees,
        full_key,
    }
}

/// Whether a partition-local function is compact and inlinable enough to propagate `in_loop`
/// transitively to its callees when invoked inside an enclosing loop (local or imported adapter).
fn is_local_in_loop_bridge(
    ctx: &SliceBuildCtx<'_>,
    thresholds: ImportThresholds,
    callee_idx: u32,
) -> bool {
    let callee_pos = callee_idx as usize;
    if ctx.self_recursive[callee_pos] {
        return false;
    }
    let callee_item = ctx.entries[callee_pos].1;
    if callee_item.kind != ItemKind::Fn
        || !is_offered_item(callee_item, ctx.opts)
        || !callee_item.zombies.is_empty()
    {
        return false;
    }
    let Some(callee_thin) = valid_thin(callee_item) else {
        return false;
    };
    if callee_thin.inline_hint().is_never()
        || callee_item
            .jir
            .summary()
            .and_then(ItemSummary::abi)
            .is_some_and(|abi| abi.inline.is_never())
    {
        return false;
    }
    let flags = callee_thin.flags;
    if flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE) || flags.contains(ThinFlags::IS_DIVERGING) {
        return false;
    }
    let est_bytes = u64::from(callee_thin.est_bytes);
    let cap = if flags.contains(ThinFlags::HAS_CLEANUP) {
        thresholds.cleanup_in_loop_max_bytes
    } else {
        thresholds.in_loop_max_bytes
    };
    est_bytes <= cap
}

/// Marks every imported ancestor along `parent_import` links as `hot_chain = true`, ensuring
/// multi-hop adapter chains leading to an `in_loop` callee outrank cold top-level imports.
fn mark_hot_chain(discovered: &mut BTreeMap<u32, ImportCandidateIdx>, mut cur: Option<u32>) {
    for _ in 0..MAX_IMPORT_HOPS {
        let Some(idx) = cur else {
            break;
        };
        let Some(entry) = discovered.get_mut(&idx) else {
            break;
        };
        if entry.flags.has(ImportFlags::HOT_CHAIN) {
            break;
        }
        entry.flags.set(ImportFlags::HOT_CHAIN);
        cur = entry.parent_import;
    }
}

/// Transitively expands compact partition-local `in_loop` bridges (e.g. `closure_1 -> closure_0`
/// invoked from a local loop or an imported iterator adapter) within the same BFS hop, propagating
/// `in_loop = true` to external callees without burning cross-partition hops.
#[expect(
    clippy::too_many_arguments,
    reason = "internal worklist helper sharing BFS state within collect_partition_pre_slice"
)]
fn expand_local_in_loop_bridges(
    ctx: &SliceBuildCtx<'_>,
    thresholds: ImportThresholds,
    part_idx: u32,
    deep_hop: bool,
    mut worklist: Vec<(u32, Option<u32>)>,
    local_in_loop_expanded: &mut BTreeSet<u32>,
    discovered: &mut BTreeMap<u32, ImportCandidateIdx>,
    candidates: &mut Vec<ImportCandidateIdx>,
    upgraded_frontier: &mut Vec<FrontierNode>,
) {
    while let Some((local_idx, parent_import)) = worklist.pop() {
        let (_, local_item) = ctx.entries[local_idx as usize];
        let Some(thin) = valid_thin(local_item) else {
            continue;
        };
        for edge in thin.call_edges() {
            let Some(&callee_idx) = ctx.reach_index.get(edge.callee.as_str()) else {
                continue;
            };
            if ctx.item_part[callee_idx as usize] == part_idx {
                if is_local_in_loop_bridge(ctx, thresholds, callee_idx)
                    && local_in_loop_expanded.insert(callee_idx)
                {
                    worklist.push((callee_idx, parent_import));
                }
                continue;
            }
            if let Some(existing) = discovered.get_mut(&callee_idx) {
                if existing.flags.has(ImportFlags::DEEP_HOP) && !deep_hop {
                    existing.flags.clear(ImportFlags::DEEP_HOP);
                }
                if !existing.flags.has(ImportFlags::IN_LOOP) {
                    existing.flags.set(ImportFlags::IN_LOOP);
                    let existing_parent = existing.parent_import;
                    upgraded_frontier.push(FrontierNode {
                        caller_idx: callee_idx,
                        in_loop: true,
                        sole_root: existing.sole_root,
                    });
                    mark_hot_chain(discovered, existing_parent);
                    mark_hot_chain(discovered, parent_import);
                }
                continue;
            }
            let sole_root = if ctx.sole_caller_of[callee_idx as usize] == local_idx + 1 {
                local_idx + 1
            } else {
                NO_SOLE_CALLER
            };
            consider_import_edge(
                ctx,
                thresholds,
                ImportEdgeQuery {
                    callee_idx,
                    in_loop: true,
                    has_const_arg: edge.const_arg_mask != 0,
                    sole_root,
                    deep_hop,
                    parent_import,
                },
                candidates,
            );
        }
    }
}

/// Considers a cross-partition `drop_glue` target referenced via `item.refs`
/// (`ThinSummary::call_edges` omits `Terminator::Drop { glue: DropGlue::Direct }`).
pub(super) fn consider_drop_glue_ref_import(
    ctx: &SliceBuildCtx<'_>,
    thresholds: ImportThresholds,
    callee_idx: u32,
    in_loop: bool,
    deep_hop: bool,
    parent_import: Option<u32>,
    candidates: &mut Vec<ImportCandidateIdx>,
) {
    if valid_thin(ctx.entries[callee_idx as usize].1).is_some_and(|t| t.drop_glue_ty().is_some()) {
        consider_import_edge(
            ctx,
            thresholds,
            ImportEdgeQuery {
                callee_idx,
                in_loop,
                has_const_arg: false,
                sole_root: NO_SOLE_CALLER,
                deep_hop,
                parent_import,
            },
            candidates,
        );
    }
}

pub(super) fn consider_import_edge(
    ctx: &SliceBuildCtx<'_>,
    thresholds: ImportThresholds,
    query: ImportEdgeQuery,
    candidates: &mut Vec<ImportCandidateIdx>,
) {
    let callee_pos = query.callee_idx as usize;
    if ctx.self_recursive[callee_pos] {
        return;
    }
    let callee_item = ctx.entries[callee_pos].1;
    if callee_item.kind != ItemKind::Fn
        || !is_offered_item(callee_item, ctx.opts)
        || !callee_item.zombies.is_empty()
    {
        return;
    }
    let Some(callee_thin) = valid_thin(callee_item) else {
        return;
    };
    if callee_thin.inline_hint().is_never()
        || callee_item
            .jir
            .summary()
            .and_then(ItemSummary::abi)
            .is_some_and(|abi| abi.inline.is_never())
    {
        return;
    }
    let flags = callee_thin.flags;
    let est_bytes = u64::from(callee_thin.est_bytes);
    if flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE) || flags.contains(ThinFlags::IS_DIVERGING) {
        return;
    }

    let inline_always = callee_thin.inline_hint().is_always();
    let inline_hint = callee_thin.inline_hint().is_hint();
    let is_pure_leaf = flags.contains(ThinFlags::IS_PURE_LEAF);
    let is_sole_caller = query.sole_root != NO_SOLE_CALLER;
    let is_small_drop_glue =
        callee_thin.drop_glue_ty().is_some() && est_bytes <= thresholds.drop_glue_max_bytes;
    let qualifies = is_small_drop_glue
        || if query.deep_hop {
            if flags.contains(ThinFlags::HAS_CLEANUP) {
                (query.in_loop && est_bytes <= thresholds.cleanup_in_loop_max_bytes)
                    || (inline_always
                        && est_bytes
                            <= thresholds
                                .cleanup_always_max_bytes
                                .min(thresholds.deep_hop_small_max_bytes))
                    || (is_sole_caller && est_bytes <= thresholds.cleanup_sole_caller_max_bytes)
                    || est_bytes <= thresholds.cleanup_general_max_bytes
            } else {
                (query.in_loop && est_bytes <= thresholds.in_loop_max_bytes)
                    || (inline_always && est_bytes <= thresholds.inline_hint_max_bytes)
                    || (inline_hint && est_bytes <= thresholds.deep_hop_small_max_bytes)
                    || (is_pure_leaf && est_bytes <= thresholds.deep_hop_small_max_bytes)
                    || (is_sole_caller && est_bytes <= thresholds.deep_hop_sole_caller_max_bytes)
                    || est_bytes <= thresholds.general_max_bytes
            }
        } else if flags.contains(ThinFlags::HAS_CLEANUP) {
            (inline_always && est_bytes <= thresholds.cleanup_always_max_bytes)
                || (query.in_loop && est_bytes <= thresholds.cleanup_in_loop_max_bytes)
                || (is_sole_caller && est_bytes <= thresholds.cleanup_sole_caller_max_bytes)
                || est_bytes <= thresholds.cleanup_general_max_bytes
        } else {
            (inline_always && est_bytes <= thresholds.always_max_bytes)
                || (inline_hint && est_bytes <= thresholds.inline_hint_max_bytes)
                || (is_pure_leaf && est_bytes <= thresholds.pure_leaf_max_bytes)
                || (query.in_loop && est_bytes <= thresholds.in_loop_max_bytes)
                || (query.has_const_arg && est_bytes <= thresholds.const_arg_max_bytes)
                || (is_sole_caller && est_bytes <= thresholds.sole_caller_max_bytes)
                || est_bytes <= thresholds.general_max_bytes
        };

    if !qualifies {
        return;
    }

    let mut cand_flags = ImportFlags::default();
    if query.in_loop {
        cand_flags.set(ImportFlags::IN_LOOP);
    }
    if inline_always {
        cand_flags.set(ImportFlags::INLINE_ALWAYS);
    }
    if inline_hint {
        cand_flags.set(ImportFlags::INLINE_HINT);
    }
    if is_pure_leaf {
        cand_flags.set(ImportFlags::IS_PURE_LEAF);
    }
    if query.deep_hop {
        cand_flags.set(ImportFlags::DEEP_HOP);
    }
    candidates.push(ImportCandidateIdx {
        callee_idx: query.callee_idx,
        flags: cand_flags,
        est_bytes,
        sole_root: query.sole_root,
        parent_import: query.parent_import,
    });
}

fn import_priority_cmp(a: &ImportCandidateIdx, b: &ImportCandidateIdx) -> std::cmp::Ordering {
    let a_compact_hint = a.flags.has(ImportFlags::INLINE_HINT)
        || a.flags.has(ImportFlags::IS_PURE_LEAF)
        || a.est_bytes <= 256;
    let b_compact_hint = b.flags.has(ImportFlags::INLINE_HINT)
        || b.flags.has(ImportFlags::IS_PURE_LEAF)
        || b.est_bytes <= 256;
    b.flags
        .has(ImportFlags::IN_LOOP)
        .cmp(&a.flags.has(ImportFlags::IN_LOOP))
        .then_with(|| {
            b.flags
                .has(ImportFlags::HOT_CHAIN)
                .cmp(&a.flags.has(ImportFlags::HOT_CHAIN))
        })
        .then_with(|| {
            b.flags
                .has(ImportFlags::INLINE_ALWAYS)
                .cmp(&a.flags.has(ImportFlags::INLINE_ALWAYS))
        })
        .then_with(|| b_compact_hint.cmp(&a_compact_hint))
        .then_with(|| (b.sole_root != NO_SOLE_CALLER).cmp(&(a.sole_root != NO_SOLE_CALLER)))
        .then_with(|| {
            a.flags
                .has(ImportFlags::DEEP_HOP)
                .cmp(&b.flags.has(ImportFlags::DEEP_HOP))
        })
        .then_with(|| a.est_bytes.cmp(&b.est_bytes))
        .then_with(|| a.callee_idx.cmp(&b.callee_idx))
}

pub(super) fn cap_hop_candidates(
    mut candidates: Vec<ImportCandidateIdx>,
    max_imports: usize,
) -> Vec<ImportCandidateIdx> {
    if candidates.is_empty() || max_imports == 0 {
        return Vec::new();
    }
    candidates.sort_unstable_by_key(|c| c.callee_idx);
    let mut write = 0usize;
    for read in 0..candidates.len() {
        let cand = candidates[read];
        if write > 0 && candidates[write - 1].callee_idx == cand.callee_idx {
            candidates[write - 1].flags.merge_from(cand.flags);
            if candidates[write - 1].sole_root == NO_SOLE_CALLER {
                candidates[write - 1].sole_root = cand.sole_root;
            }
            if candidates[write - 1].parent_import.is_none() || cand.flags.has(ImportFlags::IN_LOOP)
            {
                candidates[write - 1].parent_import = cand.parent_import;
            }
        } else {
            candidates[write] = cand;
            write += 1;
        }
    }
    candidates.truncate(write);

    if candidates.len() <= max_imports {
        return candidates;
    }
    candidates.sort_unstable_by(import_priority_cmp);
    candidates.truncate(max_imports);
    candidates.sort_unstable_by_key(|c| c.callee_idx);
    candidates
}

fn select_final_imports(
    discovered: BTreeMap<u32, ImportCandidateIdx>,
    max_imports: usize,
    max_deep_hop_imports: usize,
) -> BTreeMap<u32, ImportCandidateIdx> {
    if discovered.is_empty() || max_imports == 0 {
        return BTreeMap::new();
    }
    let mut all: Vec<ImportCandidateIdx> = discovered.into_values().collect();
    all.sort_unstable_by(import_priority_cmp);
    let mut selected: BTreeMap<u32, ImportCandidateIdx> = BTreeMap::new();
    let mut deep_hop_selected = 0usize;
    for cand in all {
        if selected.len() >= max_imports {
            break;
        }
        if cand.flags.has(ImportFlags::DEEP_HOP) {
            if deep_hop_selected >= max_deep_hop_imports {
                continue;
            }
            deep_hop_selected += 1;
        }
        selected.insert(cand.callee_idx, cand);
    }
    selected
}
