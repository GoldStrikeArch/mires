//! Per-partition cross-partition import selection, external exposure analysis, and slice assembly.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::jir::hash::Hash128;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    Body, BodySemantic, CallSemantic, Callee, FnBody, HostPayload, Terminator,
};
use mires_object::jir::types::TypeId;
use mires_object::object::ItemKind;

use crate::descriptor::{Descriptor, Root as DescriptorRoot};
use crate::fast_hash::LookupMap;
use crate::item::{JsName, LinkItem};
use crate::jir::summary::{ItemSummary, ThinFlags, ThinSummary};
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

#[derive(Clone, Copy, Default)]
pub(super) struct ImportFlags(u8);

impl ImportFlags {
    pub(super) const IN_LOOP: u8 = 1 << 0;
    pub(super) const HOT_CHAIN: u8 = 1 << 1;
    pub(super) const INLINE_ALWAYS: u8 = 1 << 2;
    pub(super) const INLINE_HINT: u8 = 1 << 3;
    pub(super) const IS_PURE_LEAF: u8 = 1 << 4;
    pub(super) const DEEP_HOP: u8 = 1 << 5;
    pub(super) const SAME_CRATE: u8 = 1 << 6;

    #[cfg(test)]
    pub(super) const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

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

#[derive(Clone, Copy, Default)]
pub(super) struct ImportEdgeFlags(u8);

impl ImportEdgeFlags {
    pub(super) const IN_LOOP: u8 = 1 << 0;
    pub(super) const HAS_CONST_ARG: u8 = 1 << 1;
    pub(super) const CALLER_DIVERGING: u8 = 1 << 2;
    pub(super) const DEEP_HOP: u8 = 1 << 3;

    pub(super) const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    pub(super) const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

#[derive(Clone, Copy)]
pub(super) struct ImportEdgeQuery {
    pub(super) callee_idx: u32,
    pub(super) flags: ImportEdgeFlags,
    pub(super) sole_root: u32,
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
    let max_imports = thresholds.effective_max_imports(part_items.len());
    let part_crate_name = part_items
        .first()
        .map_or("", |&idx| ctx.entries[idx as usize].1.crate_name.as_str());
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
                            part_crate_name,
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
                    let edge_flags = ImportEdgeFlags::from_bits(
                        if edge.in_loop {
                            ImportEdgeFlags::IN_LOOP
                        } else {
                            0
                        } | if edge.const_arg_mask != 0 {
                            ImportEdgeFlags::HAS_CONST_ARG
                        } else {
                            0
                        } | if thin.flags.contains(ThinFlags::IS_DIVERGING) {
                            ImportEdgeFlags::CALLER_DIVERGING
                        } else {
                            0
                        },
                    );
                    consider_import_edge(
                        ctx,
                        thresholds,
                        part_crate_name,
                        ImportEdgeQuery {
                            callee_idx,
                            flags: edge_flags,
                            sole_root,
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

    // Explore up to a generous multiple of `max_imports` across all hops before
    // applying the final global priority cap, so cold top-level hop-0/1 imports never starve
    // deeper in-loop / closure / `#[inline]` adapter chains.
    let explore_cap = max_imports.saturating_mul(4);
    let mut discovered: BTreeMap<u32, ImportCandidateIdx> = BTreeMap::new();
    let mut unused_upgrades: Vec<FrontierNode> = Vec::new();
    if !local_hop0_seeds.is_empty() {
        local_hop0_seeds.sort_unstable_by_key(|&(idx, _)| idx);
        expand_local_in_loop_bridges(
            ctx,
            thresholds,
            part_idx,
            part_crate_name,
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
                let edge_flags = ImportEdgeFlags::from_bits(
                    if edge_in_loop {
                        ImportEdgeFlags::IN_LOOP
                    } else {
                        0
                    } | if edge.const_arg_mask != 0 {
                        ImportEdgeFlags::HAS_CONST_ARG
                    } else {
                        0
                    } | if thin.flags.contains(ThinFlags::IS_DIVERGING) {
                        ImportEdgeFlags::CALLER_DIVERGING
                    } else {
                        0
                    } | if deep_hop {
                        ImportEdgeFlags::DEEP_HOP
                    } else {
                        0
                    },
                );
                consider_import_edge(
                    ctx,
                    thresholds,
                    part_crate_name,
                    ImportEdgeQuery {
                        callee_idx,
                        flags: edge_flags,
                        sole_root,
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
                            part_crate_name,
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
                part_crate_name,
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
        max_imports,
        thresholds.max_deep_hop_imports_per_partition,
    );

    let ssa_pic = matches!(ctx.opts.profile(), Some(Profile::ReleaseSpeed));
    let mono_cha_import = matches!(ctx.opts.profile(), Some(Profile::ReleaseSize));
    let item_needs_cha = |item: &LinkItem| {
        item_has_virtual_call(item)
            || ((ssa_pic || mono_cha_import)
                && valid_thin(item).is_some_and(|t| t.drop_glue_ty().is_some()))
    };
    let part_has_virtual_call = part_items
        .iter()
        .any(|&idx| item_has_virtual_call(ctx.entries[idx as usize].1))
        || accepted
            .keys()
            .any(|&idx| item_has_virtual_call(ctx.entries[idx as usize].1));
    let has_virtual_calls = !ctx.globals.cha_targets.is_empty()
        && (part_items
            .iter()
            .any(|&idx| item_needs_cha(ctx.entries[idx as usize].1))
            || accepted
                .keys()
                .any(|&idx| item_needs_cha(ctx.entries[idx as usize].1)));

    // Under `ReleaseSpeed`, import small CHA/PIC target methods and concrete drop glues across
    // partitions so Stage 2 can inline them directly into SSA PIC arms. Under `ReleaseSize`,
    // import compact methods of closed-world monomorphic (`complete && vtables.len() == 1`) CHA
    // traits and compile-time constant vtables directly referenced by this virtual-calling
    // partition so Stage 2 local/monomorphic devirtualization can collapse calls and drop vtables.
    if (has_virtual_calls && (ssa_pic || mono_cha_import))
        || (mono_cha_import && part_has_virtual_call)
    {
        let remaining = max_imports.saturating_sub(accepted.len());
        if remaining > 0 {
            let mut pic_candidates: Vec<ImportCandidateIdx> = Vec::new();
            let vtable_thresholds = if mono_cha_import {
                ImportThresholds {
                    general_max_bytes: thresholds.always_max_bytes,
                    cleanup_general_max_bytes: thresholds.cleanup_always_max_bytes,
                    ..thresholds
                }
            } else {
                thresholds
            };
            let mut vtable_indices: Vec<u32> = Vec::new();
            if has_virtual_calls {
                for target in ctx.globals.cha_targets.values() {
                    let Some((vtables, complete)) = target.vtables() else {
                        continue;
                    };
                    if !ssa_pic && !(complete && vtables.len() == 1) {
                        continue;
                    }
                    // Never blindly import methods/drop-glues from wide traits (> MAX_PIC_TARGETS);
                    // signature-filtered devirtualization still runs in Stage 2 via `relevant_cha`.
                    if vtables.len() > MAX_PIC_TARGETS {
                        continue;
                    }
                    for vtable_name in vtables {
                        if let Some(&vt_idx) = ctx.reach_index.get(vtable_name.as_str()) {
                            vtable_indices.push(vt_idx);
                        }
                    }
                }
            }
            if mono_cha_import && part_has_virtual_call {
                for &src_idx in part_items.iter().chain(accepted.keys()) {
                    for dep in &ctx.entries[src_idx as usize].1.refs {
                        if let Some(&vt_idx) = ctx.reach_index.get(dep.as_str()) {
                            if ctx.entries[vt_idx as usize].1.kind == ItemKind::Vtable {
                                vtable_indices.push(vt_idx);
                            }
                        }
                    }
                }
            }
            vtable_indices.sort_unstable();
            vtable_indices.dedup();
            for vt_idx in vtable_indices {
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
                                vtable_thresholds,
                                part_crate_name,
                                ImportEdgeQuery {
                                    callee_idx: m_idx,
                                    flags: ImportEdgeFlags::default(),
                                    sole_root: NO_SOLE_CALLER,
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
                                part_crate_name,
                                ImportEdgeQuery {
                                    callee_idx: dg_idx,
                                    flags: ImportEdgeFlags::default(),
                                    sole_root: NO_SOLE_CALLER,
                                    parent_import: None,
                                },
                                &mut pic_candidates,
                            );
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

/// Whether a decoded `FnBody` contains only independent `HostPayload::Marker | Extern` host ops
/// (matching `opt/inline/eligibility.rs::independent_host` in speed mode, while strictly excluding
/// `HostPayload::Block`, `HostPayload::Map`, module-scoped `Extern`, helper-bearing markers,
/// JS export/marshal semantics, and non-sysroot runtime calls).
fn fn_body_has_only_independent_host_ops(fb: &FnBody, interns: &Interns) -> bool {
    if fb.semantic != BodySemantic::Ordinary {
        return false;
    }
    for block in &fb.blocks {
        let Terminator::Call(call) = &block.terminator else {
            continue;
        };
        if matches!(call.callee, Callee::Runtime { sysroot: false, .. }) {
            return false;
        }
        let CallSemantic::Host(payload) = &call.semantic else {
            continue;
        };
        let allowed = match payload {
            HostPayload::Marker {
                section, helpers, ..
            } if helpers.is_empty() => interns
                .str(*section)
                .and_then(|sec| sec.strip_prefix("mires.host."))
                .is_some_and(|marker| {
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
                                | "read"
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
                        )
                }),
            HostPayload::Extern(bytes_id) => interns
                .bytes(*bytes_id)
                .and_then(|bytes| std::str::from_utf8(bytes).ok())
                .and_then(|text| Descriptor::decode(text).ok())
                .is_some_and(|desc| desc.root() != DescriptorRoot::Module),
            HostPayload::Marker { .. } | HostPayload::Block(_) | HostPayload::Map { .. } => false,
        };
        if !allowed {
            return false;
        }
    }
    true
}

/// Whether an item flagged `ThinFlags::HAS_HOST_OR_ZOMBIE` is a compact, zombie-free,
/// `#[inline(always)]` or tiny-block wrapper over independent `HostPayload::Marker | Extern` ops
/// that can safely be imported across ThinLTO partitions under `ReleaseSpeed` and `ReleaseSize`.
///
/// Fails closed (`false`) whenever zombies exist, `HAS_HOST_BLOCK` or `IS_DIVERGING` is set, the
/// profile is neither `ReleaseSpeed` nor `ReleaseSize`, or the body is undecodable / `SummaryOnly`.
fn is_importable_independent_host_fn(
    callee_item: &LinkItem,
    callee_thin: &ThinSummary,
    allow_host_import: bool,
) -> bool {
    if !allow_host_import
        || !callee_item.zombies.is_empty()
        || callee_thin.flags.contains(ThinFlags::HAS_HOST_BLOCK)
        || callee_thin.flags.contains(ThinFlags::IS_DIVERGING)
    {
        return false;
    }
    let compact_host_wrapper = callee_thin.inline_hint().is_always()
        || callee_thin.inline_hint().is_hint()
        || (callee_thin.as_fn().is_some_and(|f| f.block_count <= 8)
            && u64::from(callee_thin.est_bytes) <= 512);
    if !compact_host_wrapper {
        return false;
    }
    let decoded_owned;
    let (fb, interns): (&FnBody, &Interns) =
        match (callee_item.jir.body(), callee_item.jir.interns()) {
            (Some(Body::Function(fb)), Some(interns)) => (fb, interns),
            _ => {
                let (Some(obj), Some(summary)) =
                    (callee_item.jir.object(), callee_item.jir.summary())
                else {
                    return false;
                };
                let Ok(interns) = obj.interns() else {
                    return false;
                };
                let Ok(Some(Body::Function(fb))) = obj.body(summary) else {
                    return false;
                };
                decoded_owned = fb;
                (&decoded_owned, interns)
            }
        };
    fn_body_has_only_independent_host_ops(fb, interns)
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
    let allow_host_import = matches!(
        ctx.opts.profile(),
        Some(Profile::ReleaseSpeed | Profile::ReleaseSize)
    );
    if flags.contains(ThinFlags::IS_DIVERGING)
        || (flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE)
            && !is_importable_independent_host_fn(callee_item, callee_thin, allow_host_import))
    {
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
    part_crate_name: &str,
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
            let edge_flags = ImportEdgeFlags::from_bits(
                ImportEdgeFlags::IN_LOOP
                    | if edge.const_arg_mask != 0 {
                        ImportEdgeFlags::HAS_CONST_ARG
                    } else {
                        0
                    }
                    | if thin.flags.contains(ThinFlags::IS_DIVERGING) {
                        ImportEdgeFlags::CALLER_DIVERGING
                    } else {
                        0
                    }
                    | if deep_hop {
                        ImportEdgeFlags::DEEP_HOP
                    } else {
                        0
                    },
            );
            consider_import_edge(
                ctx,
                thresholds,
                part_crate_name,
                ImportEdgeQuery {
                    callee_idx,
                    flags: edge_flags,
                    sole_root,
                    parent_import,
                },
                candidates,
            );
        }
    }
}

/// Considers a cross-partition `drop_glue` target referenced via `item.refs`
/// (`ThinSummary::call_edges` omits `Terminator::Drop { glue: DropGlue::Direct }`).
#[expect(
    clippy::too_many_arguments,
    reason = "drop-glue import helper threads slice context, thresholds, crate name, edge flags, and candidate buffer"
)]
pub(super) fn consider_drop_glue_ref_import(
    ctx: &SliceBuildCtx<'_>,
    thresholds: ImportThresholds,
    part_crate_name: &str,
    callee_idx: u32,
    in_loop: bool,
    deep_hop: bool,
    parent_import: Option<u32>,
    candidates: &mut Vec<ImportCandidateIdx>,
) {
    if valid_thin(ctx.entries[callee_idx as usize].1).is_some_and(|t| t.drop_glue_ty().is_some()) {
        let edge_flags = ImportEdgeFlags::from_bits(
            if in_loop { ImportEdgeFlags::IN_LOOP } else { 0 }
                | if deep_hop {
                    ImportEdgeFlags::DEEP_HOP
                } else {
                    0
                },
        );
        consider_import_edge(
            ctx,
            thresholds,
            part_crate_name,
            ImportEdgeQuery {
                callee_idx,
                flags: edge_flags,
                sole_root: NO_SOLE_CALLER,
                parent_import,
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
    let allow_host_import = matches!(
        ctx.opts.profile(),
        Some(Profile::ReleaseSpeed | Profile::ReleaseSize)
    );
    let allow_tiny_diverging = matches!(ctx.opts.profile(), Some(Profile::ReleaseSize))
        && query.flags.has(ImportEdgeFlags::CALLER_DIVERGING)
        && !flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE)
        && est_bytes <= super::IMPORT_CLEANUP_SMALL_MAX_BYTES;
    if (flags.contains(ThinFlags::IS_DIVERGING) && !allow_tiny_diverging)
        || (flags.contains(ThinFlags::HAS_HOST_OR_ZOMBIE)
            && !is_importable_independent_host_fn(callee_item, callee_thin, allow_host_import))
    {
        return;
    }

    let in_loop = query.flags.has(ImportEdgeFlags::IN_LOOP);
    let has_const_arg = query.flags.has(ImportEdgeFlags::HAS_CONST_ARG);
    let deep_hop = query.flags.has(ImportEdgeFlags::DEEP_HOP);
    let inline_always = callee_thin.inline_hint().is_always();
    let inline_hint = callee_thin.inline_hint().is_hint();
    let is_pure_leaf = flags.contains(ThinFlags::IS_PURE_LEAF);
    let is_sole_caller = query.sole_root != NO_SOLE_CALLER;
    let is_small_drop_glue =
        callee_thin.drop_glue_ty().is_some() && est_bytes <= thresholds.drop_glue_max_bytes;
    let qualifies = is_small_drop_glue
        || if deep_hop {
            if flags.contains(ThinFlags::HAS_CLEANUP) {
                (in_loop && est_bytes <= thresholds.cleanup_in_loop_max_bytes)
                    || (inline_always
                        && est_bytes
                            <= thresholds
                                .cleanup_always_max_bytes
                                .min(thresholds.deep_hop_small_max_bytes))
                    || (is_sole_caller && est_bytes <= thresholds.cleanup_sole_caller_max_bytes)
                    || est_bytes <= thresholds.cleanup_general_max_bytes
            } else {
                (in_loop && est_bytes <= thresholds.in_loop_max_bytes)
                    || (inline_always && est_bytes <= thresholds.inline_hint_max_bytes)
                    || (inline_hint && est_bytes <= thresholds.deep_hop_small_max_bytes)
                    || (is_pure_leaf && est_bytes <= thresholds.deep_hop_small_max_bytes)
                    || (is_sole_caller && est_bytes <= thresholds.deep_hop_sole_caller_max_bytes)
                    || est_bytes <= thresholds.general_max_bytes
            }
        } else if flags.contains(ThinFlags::HAS_CLEANUP) {
            (inline_always && est_bytes <= thresholds.cleanup_always_max_bytes)
                || (in_loop && est_bytes <= thresholds.cleanup_in_loop_max_bytes)
                || (is_sole_caller && est_bytes <= thresholds.cleanup_sole_caller_max_bytes)
                || est_bytes <= thresholds.cleanup_general_max_bytes
        } else {
            (inline_always && est_bytes <= thresholds.always_max_bytes)
                || (inline_hint && est_bytes <= thresholds.inline_hint_max_bytes)
                || (is_pure_leaf && est_bytes <= thresholds.pure_leaf_max_bytes)
                || (in_loop && est_bytes <= thresholds.in_loop_max_bytes)
                || (has_const_arg && est_bytes <= thresholds.const_arg_max_bytes)
                || (is_sole_caller && est_bytes <= thresholds.sole_caller_max_bytes)
                || est_bytes <= thresholds.general_max_bytes
        };

    if !qualifies {
        return;
    }

    let mut cand_flags = ImportFlags::default();
    if in_loop {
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
    if deep_hop {
        cand_flags.set(ImportFlags::DEEP_HOP);
    }
    if !part_crate_name.is_empty() && callee_item.crate_name == part_crate_name {
        cand_flags.set(ImportFlags::SAME_CRATE);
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
        .then_with(|| {
            b.flags
                .has(ImportFlags::SAME_CRATE)
                .cmp(&a.flags.has(ImportFlags::SAME_CRATE))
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

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use mires_object::index_vec::IndexVec;
    use mires_object::item::Zombie;
    use mires_object::item::{AllocatorProvider, ItemSummary, JsName};
    use mires_object::jir::hash::Hash128;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, BlockId, Body, BodySemantic, Call, CallSemantic, Callee,
        DefinitionId, DirectItemRef, FnBody, HostPayload, InlineHint, ItemId, Local, LocalId,
        LocalRole, Place, Signature, Terminator, Unwind,
    };
    use mires_object::jir::summary::{
        ItemClass, ThinCallEdge, ThinFlags, ThinFnSummary, ThinSummary, ThinSummaryKind,
    };
    use mires_object::jir::types::TypeId;
    use mires_object::object::ItemKind;

    use super::super::buckets::stage1_partition_id_for;
    use crate::item::{ItemMap, LinkItem, LinkJir, Linkage};
    use crate::link::thin_lto::stage1::{solve_stage1_with_str_prov_mode, StrProvenanceMode};
    use crate::opts::{Opts, Profile};

    fn mk_fn_body(
        local_hash: u64,
        semantic: BodySemantic,
        callee: Callee,
        call_sem: CallSemantic,
    ) -> FnBody {
        let block = BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Call(Call {
                callee,
                semantic: call_sem,
                arguments: Vec::new(),
                destination: Place {
                    local: LocalId(0),
                    projection: Vec::new(),
                    ty: TypeId(1),
                },
                target: Some(BlockId(1)),
                unwind: Unwind::Continue,
                track_caller: CallerLocation::None,
            }),
        };
        let ret_block = BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        };
        FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash,
                },
                instantiation: 0,
            },
            locals: IndexVec::from(vec![Local {
                ty: TypeId(1),
                role: LocalRole::Return,
            }]),
            blocks: IndexVec::from(vec![block, ret_block]),
            semantic,
            signature: Signature {
                arguments: Vec::new(),
                result: TypeId(1),
                abi: AbiSignature::default(),
            },
        }
    }

    fn mk_host_item(
        name: &str,
        crate_name: &str,
        debug_path: &str,
        thin: ThinSummary,
        body: Option<(FnBody, Interns)>,
        zombies: Vec<Zombie>,
        refs: &[&str],
    ) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        let h = Hash128::of(name.as_bytes());
        let abi = AbiSignature {
            parameters: u16::from(thin.param_count()),
            spread: None,
            caller_location: false,
            inline: thin.inline_hint(),
        };
        let summary = ItemSummary::synthetic_available(js_name.clone(), None)
            .with_hashes(h, h)
            .with_abi(Some(abi))
            .with_class(ItemClass::SCALAR_LEAF)
            .with_thin(Some(thin));
        let jir = match body {
            Some((fb, interns)) => LinkJir::from_decoded(
                summary,
                Body::Function(fb),
                OriginTable::empty(mires_object::jir::interns::StrId(0)),
                Arc::new(interns),
            ),
            None => LinkJir::from_summary(summary),
        };
        LinkItem {
            name: js_name,
            kind: ItemKind::Fn,
            js: String::new(),
            refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
            zombies,
            linkage: Linkage::internal(),
            debug_path: debug_path.to_owned(),
            crate_name: crate_name.to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Unknown,
            jir,
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises positive and fail-closed negative ThinLTO independent-host import gates"
    )]
    fn thin_lto_imports_compact_independent_host_wrappers_and_fails_closed_on_unsafe_cases() {
        let mk_thin = |flags: ThinFlags, est_bytes: u32, hint: InlineHint, block_count: u16| {
            ThinSummary::new(
                flags,
                est_bytes,
                ThinSummaryKind::Function(ThinFnSummary {
                    inline_hint: hint,
                    block_count,
                    op_count: 4,
                    param_count: 0,
                    call_edges: Vec::new(),
                    dyn_disqualified_traits: Vec::new(),
                    enum_escape_types: Vec::new(),
                    drop_glue_ty: None,
                }),
            )
        };

        let make_direct_callee = |interns: &mut Interns, hash: u64, sym: &str| {
            Callee::Direct(DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                link_name: interns.intern_str(sym),
            })
        };

        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut callee_names: Vec<&str> = Vec::new();
        let mut insert_b = |name: &'static str, item: LinkItem| {
            callee_names.push(name);
            table.insert(item.name.clone(), item);
        };

        // Positive 1: #[inline(always)] HostPayload::Extern(Object.assign) (non-Module root).
        {
            let mut interns = Interns::new();
            let desc = interns.intern_bytes(b"3.c-.-.0,13.Object.assign");
            let callee = make_direct_callee(&mut interns, 1, "ext_assign");
            let fb = mk_fn_body(
                10,
                BodySemantic::Ordinary,
                callee,
                CallSemantic::Host(HostPayload::Extern(desc)),
            );
            insert_b(
                "host_extern_always",
                mk_host_item(
                    "host_extern_always",
                    "crate_b",
                    "crate_b::host::apply_spread",
                    mk_thin(ThinFlags::HAS_HOST_OR_ZOMBIE, 180, InlineHint::Always, 2),
                    Some((fb, interns)),
                    Vec::new(),
                    &[],
                ),
            );
        }

        // Positive 2: tiny-block (<= 4 blocks, <= 256 B) HostPayload::Marker with empty helpers.
        {
            let mut interns = Interns::new();
            let section = interns.intern_str("mires.host.propget");
            let callee = make_direct_callee(&mut interns, 2, "marker_prop_get");
            let fb = mk_fn_body(
                11,
                BodySemantic::Ordinary,
                callee,
                CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 2,
                    },
                    helpers: Vec::new(),
                }),
            );
            insert_b(
                "host_marker_tiny",
                mk_host_item(
                    "host_marker_tiny",
                    "crate_b",
                    "crate_b::host::get_attr",
                    mk_thin(ThinFlags::HAS_HOST_OR_ZOMBIE, 120, InlineHint::None, 2),
                    Some((fb, interns)),
                    Vec::new(),
                    &[],
                ),
            );
        }

        // Positive 3: `#[inline]` (`InlineHint::Hint`) independent host wrapper with >4 blocks
        // (e.g. DOM getter decoding `null` -> `None` / `Some(read(...))`).
        {
            let mut interns = Interns::new();
            let section = interns.intern_str("mires.host.read");
            let callee = make_direct_callee(&mut interns, 22, "marker_read");
            let fb = mk_fn_body(
                22,
                BodySemantic::Ordinary,
                callee,
                CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 22,
                    },
                    helpers: Vec::new(),
                }),
            );
            insert_b(
                "host_marker_hint",
                mk_host_item(
                    "host_marker_hint",
                    "crate_b",
                    "crate_b::host::get_attribute",
                    mk_thin(ThinFlags::HAS_HOST_OR_ZOMBIE, 380, InlineHint::Hint, 6),
                    Some((fb, interns)),
                    Vec::new(),
                    &[],
                ),
            );
        }

        // Fail-closed 9: large non-hinted host wrapper (> 8 blocks, > 512 B).
        {
            let mut interns = Interns::new();
            let section = interns.intern_str("mires.host.read");
            let callee = make_direct_callee(&mut interns, 23, "marker_read_big");
            let fb = mk_fn_body(
                23,
                BodySemantic::Ordinary,
                callee,
                CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 23,
                    },
                    helpers: Vec::new(),
                }),
            );
            insert_b(
                "host_marker_oversized",
                mk_host_item(
                    "host_marker_oversized",
                    "crate_b",
                    "crate_b::host::big_wrapper",
                    mk_thin(ThinFlags::HAS_HOST_OR_ZOMBIE, 600, InlineHint::None, 10),
                    Some((fb, interns)),
                    Vec::new(),
                    &[],
                ),
            );
        }

        // Fail-closed 0: unrecognized HostPayload::Marker section name.
        {
            let mut interns = Interns::new();
            let section = interns.intern_str("mires.host.unknown_marker");
            let callee = make_direct_callee(&mut interns, 20, "marker_unknown");
            let fb = mk_fn_body(
                20,
                BodySemantic::Ordinary,
                callee,
                CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 20,
                    },
                    helpers: Vec::new(),
                }),
            );
            insert_b(
                "host_marker_unknown",
                mk_host_item(
                    "host_marker_unknown",
                    "crate_b",
                    "crate_b::host::unknown_marker",
                    mk_thin(ThinFlags::HAS_HOST_OR_ZOMBIE, 96, InlineHint::Always, 2),
                    Some((fb, interns)),
                    Vec::new(),
                    &[],
                ),
            );
        }

        // Fail-closed 1: HostPayload::Extern with Root::Module import.
        {
            let mut interns = Interns::new();
            let desc = interns.intern_bytes(b"3.cv.-.5,13.reactcreateElement");
            let callee = make_direct_callee(&mut interns, 3, "ext_mod");
            let fb = mk_fn_body(
                12,
                BodySemantic::Ordinary,
                callee,
                CallSemantic::Host(HostPayload::Extern(desc)),
            );
            insert_b(
                "host_extern_module",
                mk_host_item(
                    "host_extern_module",
                    "crate_b",
                    "crate_b::host::mod_extern",
                    mk_thin(ThinFlags::HAS_HOST_OR_ZOMBIE, 96, InlineHint::Always, 2),
                    Some((fb, interns)),
                    Vec::new(),
                    &[],
                ),
            );
        }

        // Fail-closed 2: HostPayload::Marker with non-empty helpers.
        {
            let mut interns = Interns::new();
            let section = interns.intern_str("mires.host.callback");
            let helper_key = interns.intern_str("drop");
            let helper_sym = interns.intern_str("helper_cb");
            let callee = make_direct_callee(&mut interns, 4, "marker_cb");
            let fb = mk_fn_body(
                13,
                BodySemantic::Ordinary,
                callee,
                CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 4,
                    },
                    helpers: vec![(
                        helper_key,
                        DirectItemRef {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 40,
                                },
                                instantiation: 0,
                            },
                            link_name: helper_sym,
                        },
                    )],
                }),
            );
            insert_b(
                "host_marker_helpers",
                mk_host_item(
                    "host_marker_helpers",
                    "crate_b",
                    "crate_b::host::marker_helpers",
                    mk_thin(ThinFlags::HAS_HOST_OR_ZOMBIE, 96, InlineHint::Always, 2),
                    Some((fb, interns)),
                    Vec::new(),
                    &[],
                ),
            );
        }

        // Fail-closed 3: HostPayload::Block (and HAS_HOST_BLOCK flag).
        {
            let mut interns = Interns::new();
            let src = interns.intern_bytes(b"return 1;");
            let callee = make_direct_callee(&mut interns, 5, "host_blk");
            let fb = mk_fn_body(
                14,
                BodySemantic::Ordinary,
                callee,
                CallSemantic::Host(HostPayload::Block(src)),
            );
            insert_b(
                "host_block_fn",
                mk_host_item(
                    "host_block_fn",
                    "crate_b",
                    "crate_b::host::blk",
                    mk_thin(
                        ThinFlags::HAS_HOST_OR_ZOMBIE.union(ThinFlags::HAS_HOST_BLOCK),
                        96,
                        InlineHint::Always,
                        2,
                    ),
                    Some((fb, interns)),
                    Vec::new(),
                    &[],
                ),
            );
        }

        // Fail-closed 4: HostPayload::Map.
        {
            let mut interns = Interns::new();
            let marker = interns.intern_str("get");
            let callee = make_direct_callee(&mut interns, 6, "host_map");
            let fb = mk_fn_body(
                15,
                BodySemantic::Ordinary,
                callee,
                CallSemantic::Host(HostPayload::Map { marker }),
            );
            insert_b(
                "host_map_fn",
                mk_host_item(
                    "host_map_fn",
                    "crate_b",
                    "crate_b::host::map",
                    mk_thin(ThinFlags::HAS_HOST_OR_ZOMBIE, 96, InlineHint::Always, 2),
                    Some((fb, interns)),
                    Vec::new(),
                    &[],
                ),
            );
        }

        // Fail-closed 5: non-empty zombies.
        {
            let mut interns = Interns::new();
            let desc = interns.intern_bytes(b"3.c-.-.0,13.Object.assign");
            let callee = make_direct_callee(&mut interns, 7, "ext_assign");
            let fb = mk_fn_body(
                16,
                BodySemantic::Ordinary,
                callee,
                CallSemantic::Host(HostPayload::Extern(desc)),
            );
            insert_b(
                "host_with_zombie",
                mk_host_item(
                    "host_with_zombie",
                    "crate_b",
                    "crate_b::host::zombie",
                    mk_thin(ThinFlags::HAS_HOST_OR_ZOMBIE, 96, InlineHint::Always, 2),
                    Some((fb, interns)),
                    vec![Zombie {
                        loc: "test.rs:1:1".to_owned(),
                        message: "unsupported".to_owned(),
                    }],
                    &[],
                ),
            );
        }

        // Fail-closed 6: non-Ordinary BodySemantic (JsExport).
        {
            let mut interns = Interns::new();
            let desc = interns.intern_bytes(b"3.c-.-.0,13.Object.assign");
            let callee = make_direct_callee(&mut interns, 8, "ext_assign");
            let fb = mk_fn_body(
                17,
                BodySemantic::JsExport,
                callee,
                CallSemantic::Host(HostPayload::Extern(desc)),
            );
            insert_b(
                "host_js_export",
                mk_host_item(
                    "host_js_export",
                    "crate_b",
                    "crate_b::host::export",
                    mk_thin(ThinFlags::HAS_HOST_OR_ZOMBIE, 96, InlineHint::Always, 2),
                    Some((fb, interns)),
                    Vec::new(),
                    &[],
                ),
            );
        }

        // Fail-closed 7: non-sysroot Callee::Runtime.
        {
            let mut interns = Interns::new();
            let member = interns.intern_str("custom_rt");
            let fb = mk_fn_body(
                18,
                BodySemantic::Ordinary,
                Callee::Runtime {
                    member,
                    sysroot: false,
                },
                CallSemantic::Ordinary,
            );
            insert_b(
                "host_user_runtime",
                mk_host_item(
                    "host_user_runtime",
                    "crate_b",
                    "crate_b::host::user_rt",
                    mk_thin(ThinFlags::HAS_HOST_OR_ZOMBIE, 96, InlineHint::Always, 2),
                    Some((fb, interns)),
                    Vec::new(),
                    &[],
                ),
            );
        }

        // Fail-closed 8: SummaryOnly stub (no body available to inspect).
        insert_b(
            "host_summary_only",
            mk_host_item(
                "host_summary_only",
                "crate_b",
                "crate_b::host::summary_only",
                mk_thin(ThinFlags::HAS_HOST_OR_ZOMBIE, 64, InlineHint::Always, 1),
                None,
                Vec::new(),
                &[],
            ),
        );

        // Caller in crate_a referencing all crate_b candidates.
        let mut caller_thin = mk_thin(ThinFlags::empty(), 120, InlineHint::None, 2);
        caller_thin.as_fn_mut().unwrap().call_edges = callee_names
            .iter()
            .map(|name| ThinCallEdge {
                callee: JsName::new((*name).to_owned()),
                in_loop: false,
                const_arg_mask: 0,
                call_count: 1,
            })
            .collect();
        let caller = mk_host_item(
            "caller_a",
            "crate_a",
            "crate_a::entry::main",
            caller_thin,
            None,
            Vec::new(),
            &callee_names,
        );
        let speed_opts = Opts::for_profile(Profile::ReleaseSpeed);
        let size_opts = Opts::for_profile(Profile::ReleaseSize);
        let fast_opts = Opts::for_profile(Profile::ReleaseFast);
        let pid_a_speed = stage1_partition_id_for(&caller, &speed_opts);
        let pid_a_size = stage1_partition_id_for(&caller, &size_opts);
        let pid_a_fast = stage1_partition_id_for(&caller, &fast_opts);
        table.insert(caller.name.clone(), caller);
        let reachable: Vec<JsName> = table.keys().cloned().collect();

        // ReleaseSpeed imports ONLY the valid compact independent-host wrappers.
        let speed_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &speed_opts,
            None,
            StrProvenanceMode::Auto,
        );
        let expected: BTreeSet<JsName> =
            ["host_extern_always", "host_marker_tiny", "host_marker_hint"]
                .into_iter()
                .map(|s| JsName::new(s.to_owned()))
                .collect();
        assert_eq!(speed_plan.slices[&pid_a_speed].inline_imports, expected);

        // Determinism: identical inputs produce identical slice full_key.
        let speed_plan_2 = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &speed_opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert_eq!(
            speed_plan.slices[&pid_a_speed].full_key,
            speed_plan_2.slices[&pid_a_speed].full_key
        );

        // ReleaseSize also imports the 3 valid compact independent-host wrappers (so SizeFirst
        // can collapse shrinking host wrappers when `net <= 0`), while still failing closed on
        // zombies, `HAS_HOST_BLOCK`, `IS_DIVERGING`, `Root::Module` externs, and `SummaryOnly`.
        let size_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &size_opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert_eq!(size_plan.slices[&pid_a_size].inline_imports, expected);

        // ReleaseFast fails closed and imports none of the HAS_HOST_OR_ZOMBIE wrappers.
        let fast_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &fast_opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert!(fast_plan.slices[&pid_a_fast].inline_imports.is_empty());
    }

    #[test]
    fn release_size_imports_direct_vtable_methods_and_diverging_to_diverging_tiny_wrappers() {
        use mires_object::jir::summary::ThinVtableFact;

        let mk_fn = |name: &str,
                     krate: &str,
                     est_bytes: u32,
                     flags: ThinFlags,
                     edges: &[&str],
                     refs: &[&str],
                     disqualified: Vec<DefinitionId>| {
            let thin = ThinSummary::new(
                flags,
                est_bytes,
                ThinSummaryKind::Function(ThinFnSummary {
                    inline_hint: InlineHint::None,
                    block_count: 1,
                    op_count: 4,
                    param_count: 0,
                    call_edges: edges
                        .iter()
                        .map(|c| ThinCallEdge {
                            callee: JsName::new((*c).to_owned()),
                            in_loop: false,
                            const_arg_mask: 0,
                            call_count: 1,
                        })
                        .collect(),
                    dyn_disqualified_traits: disqualified,
                    enum_escape_types: Vec::new(),
                    drop_glue_ty: None,
                }),
            );
            let mut all_refs: Vec<&str> = refs.to_vec();
            all_refs.extend_from_slice(edges);
            mk_host_item(
                name,
                krate,
                &format!("{krate}::{name}"),
                thin,
                None,
                Vec::new(),
                &all_refs,
            )
        };

        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        table.insert(
            JsName::new("buf_extend".to_owned()),
            mk_fn(
                "buf_extend",
                "crate_b",
                320,
                ThinFlags::HAS_CLEANUP,
                &[],
                &[],
                Vec::new(),
            ),
        );
        table.insert(
            JsName::new("buf_huge".to_owned()),
            mk_fn(
                "buf_huge",
                "crate_b",
                900,
                ThinFlags::EMPTY,
                &[],
                &[],
                Vec::new(),
            ),
        );
        table.insert(
            JsName::new("panic_leaf_tiny".to_owned()),
            mk_fn(
                "panic_leaf_tiny",
                "crate_b",
                64,
                ThinFlags::IS_DIVERGING,
                &[],
                &[],
                Vec::new(),
            ),
        );

        let trait_def = DefinitionId {
            crate_id: 77,
            local_hash: 1,
        };
        let vt_name = JsName::new("vt_buf".to_owned());
        let vt_hash = Hash128::of(b"vt_buf");
        let vt_thin = ThinSummary::new(
            ThinFlags::HAS_BOX_OR_UNSIZE,
            32,
            ThinSummaryKind::Vtable(ThinVtableFact {
                concrete: TypeId(42),
                trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    trait_def,
                )),
                methods: vec![
                    Some(JsName::new("buf_extend".to_owned())),
                    Some(JsName::new("buf_huge".to_owned())),
                ],
            }),
        );
        let vt_summary = ItemSummary::synthetic_available(vt_name.clone(), None)
            .with_kind(ItemKind::Vtable)
            .with_hashes(vt_hash, vt_hash)
            .with_class(ItemClass::VTABLE)
            .with_thin(Some(vt_thin));
        table.insert(
            vt_name.clone(),
            LinkItem {
                name: vt_name,
                kind: ItemKind::Vtable,
                js: String::new(),
                refs: BTreeSet::from([
                    JsName::new("buf_extend".to_owned()),
                    JsName::new("buf_huge".to_owned()),
                ]),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "crate_b::vt_buf".to_owned(),
                crate_name: "crate_b".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Unknown,
                jir: LinkJir::from_summary(vt_summary),
            },
        );

        let caller_virt = mk_fn(
            "caller_virt",
            "crate_a",
            200,
            ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL,
            &["panic_leaf_tiny"],
            &["vt_buf"],
            vec![trait_def],
        );
        let size_opts = Opts::for_profile(Profile::ReleaseSize);
        let fast_opts = Opts::for_profile(Profile::ReleaseFast);
        let pid_a_size = stage1_partition_id_for(&caller_virt, &size_opts);
        let pid_a_fast = stage1_partition_id_for(&caller_virt, &fast_opts);
        table.insert(caller_virt.name.clone(), caller_virt);

        let caller_div = mk_fn(
            "unwrap_failed_wrap",
            "crate_c",
            120,
            ThinFlags::IS_DIVERGING,
            &["panic_leaf_tiny"],
            &[],
            Vec::new(),
        );
        let pid_c_size = stage1_partition_id_for(&caller_div, &size_opts);
        let pid_c_fast = stage1_partition_id_for(&caller_div, &fast_opts);
        table.insert(caller_div.name.clone(), caller_div);

        let reachable: Vec<JsName> = table.keys().cloned().collect();
        let size_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &size_opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert_eq!(
            size_plan.slices[&pid_a_size].inline_imports,
            BTreeSet::from([JsName::new("buf_extend".to_owned())]),
            "ReleaseSize must import compact direct-vtable method `buf_extend`, skipping oversized `buf_huge` and normal->diverging `panic_leaf_tiny`"
        );
        assert_eq!(
            size_plan.slices[&pid_c_size].inline_imports,
            BTreeSet::from([JsName::new("panic_leaf_tiny".to_owned())]),
            "ReleaseSize must import tiny non-host diverging leaf into diverging wrapper"
        );

        let fast_plan = solve_stage1_with_str_prov_mode(
            &table,
            &reachable,
            &fast_opts,
            None,
            StrProvenanceMode::Auto,
        );
        assert!(
            fast_plan.slices[&pid_a_fast].inline_imports.is_empty()
                && fast_plan.slices[&pid_c_fast].inline_imports.is_empty(),
            "ReleaseFast must fail closed on both direct-vtable and diverging imports"
        );
    }
}
