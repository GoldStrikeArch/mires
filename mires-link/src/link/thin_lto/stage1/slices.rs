//! Per-partition cross-partition import selection, external exposure analysis, and slice assembly.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jir::hash::Hash128;
use mires_object::jir::types::TypeId;
use mires_object::object::ItemKind;

use crate::fast_hash::LookupMap;
use crate::item::{JsName, LinkItem};
use crate::jir::summary::{ItemSummary, ThinFlags};
use crate::link::partition::PartitionId;
use crate::lower::js::ptr::ErasedCastFacts;
use crate::opt::devirtualize::MAX_PIC_TARGETS;
use crate::opts::{Opts, Profile};

use super::buckets::FastStrMap;
use super::keys::compute_slice_keys;
use super::summary::{
    is_externally_pinned, item_has_virtual_call, valid_thin, CalleeRefInfo, GlobalDecisions,
    NO_SOLE_CALLER,
};
use super::{ImportThresholds, ThinLtoPartitionSlice, MAX_IMPORT_HOPS};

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
    pub(super) erased_cast_facts: Option<&'a ErasedCastFacts>,
    pub(super) part_repr_slice_hashes: Option<&'a [Hash128]>,
    pub(super) part_ecast_slice_hashes: Option<&'a [Hash128]>,
    pub(super) part_heap_slice_hashes: Option<&'a [Hash128]>,
    pub(super) filtered_heap_slice_hashes: Option<&'a LookupMap<(u32, Vec<u32>), Hash128>>,
    pub(super) cha_digest: Hash128,
    pub(super) cha_repr_digest: Hash128,
    pub(super) cha_heap_digest: Hash128,
    pub(super) cha_erased_cast_digest: Hash128,
    pub(super) program_b1_key: Option<Hash128>,
    pub(super) all_custom_panic_hook_names: &'a BTreeSet<JsName>,
    pub(super) hook_install_reachable: bool,
}

#[derive(Clone, Copy)]
pub(super) struct ImportCandidateIdx {
    pub(super) callee_idx: u32,
    pub(super) in_loop: bool,
    pub(super) inline_always: bool,
    pub(super) same_crate: bool,
    pub(super) est_bytes: u64,
    /// `owner_idx + 1` when reached via a globally unique sole-caller chain from a single item in
    /// `part_items`; `NO_SOLE_CALLER` (`0`) otherwise.
    pub(super) sole_root: u32,
}

#[derive(Clone, Copy)]
pub(super) struct ImportEdgeQuery {
    pub(super) callee_idx: u32,
    pub(super) in_loop: bool,
    pub(super) has_const_arg: bool,
    pub(super) sole_root: u32,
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

pub(super) fn collect_partition_pre_slice<'a>(
    ctx: &SliceBuildCtx<'a>,
    part_idx: u32,
    part_items: &[u32],
) -> PartitionPreSlice<'a> {
    let thresholds = ImportThresholds::for_profile(ctx.opts.profile());
    let max_imports = thresholds.effective_max_imports(part_items.len());
    let part_crate_name = part_items
        .first()
        .map_or("", |&idx| ctx.entries[idx as usize].1.crate_name.as_str());
    let mut ext_reach: Vec<u32> = Vec::new();
    let mut ext_non_reach: Vec<&'a JsName> = Vec::new();
    let mut hop0_candidates: Vec<ImportCandidateIdx> = Vec::new();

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
                            part_crate_name,
                            dep_idx,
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
                        part_crate_name,
                        ImportEdgeQuery {
                            callee_idx,
                            in_loop: edge.in_loop,
                            has_const_arg: edge.const_arg_mask != 0,
                            sole_root,
                        },
                        &mut hop0_candidates,
                    );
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

    let mut accepted: BTreeMap<u32, ImportCandidateIdx> = BTreeMap::new();
    let mut frontier: Vec<ImportCandidateIdx> = cap_hop_candidates(hop0_candidates, max_imports);
    for &cand in &frontier {
        accepted.insert(cand.callee_idx, cand);
    }

    for _hop in 1..MAX_IMPORT_HOPS {
        let remaining = max_imports.saturating_sub(accepted.len());
        if frontier.is_empty() || remaining == 0 {
            break;
        }
        let mut next_candidates: Vec<ImportCandidateIdx> = Vec::new();
        for parent in &frontier {
            let caller_idx = parent.callee_idx;
            let (_, caller_item) = ctx.entries[caller_idx as usize];
            let Some(thin) = valid_thin(caller_item) else {
                continue;
            };
            for edge in thin.call_edges() {
                let Some(&callee_idx) = ctx.reach_index.get(edge.callee.as_str()) else {
                    continue;
                };
                if ctx.item_part[callee_idx as usize] == part_idx
                    || accepted.contains_key(&callee_idx)
                {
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
                    part_crate_name,
                    ImportEdgeQuery {
                        callee_idx,
                        in_loop: parent.in_loop || edge.in_loop,
                        has_const_arg: edge.const_arg_mask != 0,
                        sole_root,
                    },
                    &mut next_candidates,
                );
            }
            for dep in &caller_item.refs {
                let Some(&callee_idx) = ctx.reach_index.get(dep.as_str()) else {
                    continue;
                };
                if ctx.item_part[callee_idx as usize] != part_idx
                    && !accepted.contains_key(&callee_idx)
                {
                    consider_drop_glue_ref_import(
                        ctx,
                        thresholds,
                        part_crate_name,
                        callee_idx,
                        &mut next_candidates,
                    );
                }
            }
        }
        frontier = cap_hop_candidates(next_candidates, remaining);
        for &cand in &frontier {
            accepted.insert(cand.callee_idx, cand);
        }
    }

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
        let remaining = max_imports.saturating_sub(accepted.len());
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
                                    part_crate_name,
                                    ImportEdgeQuery {
                                        callee_idx: m_idx,
                                        in_loop: false,
                                        has_const_arg: false,
                                        sole_root: NO_SOLE_CALLER,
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
                                    part_crate_name,
                                    ImportEdgeQuery {
                                        callee_idx: dg_idx,
                                        in_loop: false,
                                        has_const_arg: false,
                                        sole_root: NO_SOLE_CALLER,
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

    // Track each imported item's distinct importing partitions (`0` = unseen, `p + 1` = seen by
    // one partition `p`, `u32::MAX` = seen by >= 2 distinct partitions -> every target is already
    // exposed regardless of its home partition). Eliminates O(partitions * |imports|) re-walks on
    // high-partition builds (`release-fast`).
    let mut seen_imp_part = vec![0u32; ctx.entries.len()];
    let mut virt_part_count = 0usize;
    let mut first_virt_part = 0u32;

    for (p_idx, pre_opt) in pre_slices.iter().enumerate() {
        let Some(pre) = pre_opt.as_ref() else {
            continue;
        };
        let importing_part = p_idx as u32;
        let encoded_part = importing_part + 1;
        for &imp_idx in &pre.import_indices {
            let slot = &mut seen_imp_part[imp_idx as usize];
            if *slot == 0 {
                *slot = encoded_part;
                mark_imported_refs_externally_exposed(ctx, imp_idx, importing_part, &mut exposed);
            } else if *slot != u32::MAX && *slot != encoded_part {
                *slot = u32::MAX;
                mark_imported_refs_externally_exposed(ctx, imp_idx, u32::MAX, &mut exposed);
            }
        }
        if pre.has_virtual_calls {
            if virt_part_count == 0 {
                first_virt_part = importing_part;
            }
            virt_part_count += 1;
        }
    }
    if virt_part_count == 1 {
        for &m_idx in &cha_method_indices {
            mark_imported_refs_externally_exposed(ctx, m_idx, first_virt_part, &mut exposed);
        }
    } else if virt_part_count >= 2 {
        for &m_idx in &cha_method_indices {
            mark_imported_refs_externally_exposed(ctx, m_idx, u32::MAX, &mut exposed);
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

    let (narrow_key, full_key) = compute_slice_keys(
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
        narrow_key,
        full_key,
    }
}

/// Considers a cross-partition `drop_glue` target referenced via `item.refs`
/// (`ThinSummary::call_edges` omits `Terminator::Drop { glue: DropGlue::Direct }`).
pub(super) fn consider_drop_glue_ref_import(
    ctx: &SliceBuildCtx<'_>,
    thresholds: ImportThresholds,
    part_crate_name: &str,
    callee_idx: u32,
    candidates: &mut Vec<ImportCandidateIdx>,
) {
    if valid_thin(ctx.entries[callee_idx as usize].1).is_some_and(|t| t.drop_glue_ty().is_some()) {
        consider_import_edge(
            ctx,
            thresholds,
            part_crate_name,
            ImportEdgeQuery {
                callee_idx,
                in_loop: false,
                has_const_arg: false,
                sole_root: NO_SOLE_CALLER,
            },
            candidates,
        );
    }
}

pub(super) fn consider_import_edge(
    ctx: &SliceBuildCtx<'_>,
    thresholds: ImportThresholds,
    part_crate_name: &str,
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
    let is_sole_caller = query.sole_root != NO_SOLE_CALLER;
    let is_small_drop_glue =
        callee_thin.drop_glue_ty().is_some() && est_bytes <= thresholds.drop_glue_max_bytes;
    let qualifies = is_small_drop_glue
        || if flags.contains(ThinFlags::HAS_CLEANUP) {
            (inline_always && est_bytes <= thresholds.cleanup_always_max_bytes)
                || (query.in_loop && est_bytes <= thresholds.cleanup_in_loop_max_bytes)
                || (is_sole_caller && est_bytes <= thresholds.cleanup_sole_caller_max_bytes)
                || est_bytes <= thresholds.cleanup_general_max_bytes
        } else {
            (inline_always && est_bytes <= thresholds.always_max_bytes)
                || (inline_hint && est_bytes <= thresholds.inline_hint_max_bytes)
                || (flags.contains(ThinFlags::IS_PURE_LEAF)
                    && est_bytes <= thresholds.pure_leaf_max_bytes)
                || (query.in_loop && est_bytes <= thresholds.in_loop_max_bytes)
                || (query.has_const_arg && est_bytes <= thresholds.const_arg_max_bytes)
                || (is_sole_caller && est_bytes <= thresholds.sole_caller_max_bytes)
                || est_bytes <= thresholds.general_max_bytes
        };

    if !qualifies {
        return;
    }

    candidates.push(ImportCandidateIdx {
        callee_idx: query.callee_idx,
        in_loop: query.in_loop,
        inline_always,
        same_crate: !part_crate_name.is_empty() && callee_item.crate_name == part_crate_name,
        est_bytes,
        sole_root: query.sole_root,
    });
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
            candidates[write - 1].in_loop |= cand.in_loop;
            candidates[write - 1].inline_always |= cand.inline_always;
            candidates[write - 1].same_crate |= cand.same_crate;
            if candidates[write - 1].sole_root == NO_SOLE_CALLER {
                candidates[write - 1].sole_root = cand.sole_root;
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
    candidates.sort_unstable_by(|a, b| {
        b.in_loop
            .cmp(&a.in_loop)
            .then_with(|| b.inline_always.cmp(&a.inline_always))
            .then_with(|| (b.sole_root != NO_SOLE_CALLER).cmp(&(a.sole_root != NO_SOLE_CALLER)))
            .then_with(|| b.same_crate.cmp(&a.same_crate))
            .then_with(|| a.est_bytes.cmp(&b.est_bytes))
            .then_with(|| a.callee_idx.cmp(&b.callee_idx))
    });
    candidates.truncate(max_imports);
    candidates.sort_unstable_by_key(|c| c.callee_idx);
    candidates
}
