//! Deterministic iterative connected-component solver for [`PtrWorldPlan`].

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::{Idx, IndexVec};
use mires_object::jir::semantic::DefinitionId;

use super::{
    ComponentByteView, ComponentFlags, ComponentSummary, PtrComponentId, PtrNode, PtrNodeId,
    PtrWorldKind, PtrWorldPartitionSummary, PtrWorldPlan, PtrWorldSolveConfig,
};

/// Whether whole-program pointer-world solving proved at least one `World2Linear` component,
/// justifying automatic activation of `World2Mode::Active { all_raw: false }` in `HeapPlan`.
#[inline]
pub const fn should_auto_enable_world2(plan: &PtrWorldPlan) -> bool {
    plan.any_world2_linear
}

/// Classifies aggregated [`ComponentFlags`] of one connected component into a [`ComponentSummary`].
pub(super) fn classify_flags(
    flags: ComponentFlags,
    is_opaque_component: bool,
    config: PtrWorldSolveConfig,
    has_opaque_fallback: bool,
) -> ComponentSummary {
    if is_opaque_component {
        let raw_alloc = flags.may_be_raw_alloc || config.global_raw_alloc_reachable;
        let int_to_ptr = flags.has_int_to_ptr || config.global_has_int_to_ptr;
        let bv = flags
            .byte_view
            .join(config.global_byte_view)
            .clamp_max(config.global_byte_view);
        let world = if raw_alloc || (config.world2_mode.is_all_raw() && int_to_ptr) {
            PtrWorldKind::MixedStraddling {
                needs_w2_guard: config.world2_mode.is_all_raw(),
                needs_blk_check: raw_alloc,
            }
        } else {
            PtrWorldKind::World1Managed
        };
        return ComponentSummary {
            world,
            byte_view: bv,
            may_be_raw_alloc: raw_alloc,
            has_int_to_ptr: int_to_ptr,
            touches_raw_bytes: flags.touches_raw_bytes
                || raw_alloc
                || int_to_ptr
                || !bv.elide_scale_scalar(),
            scalar_only_raw_alloc: false,
        };
    }

    let can_w2_linear = config.default_allocator
        && config.optimized
        && flags.may_be_raw_alloc
        && (flags.has_w2_demand || config.world2_mode.is_all_raw())
        && !flags.has_w1_source
        && !flags.has_non_linear_pointee
        && !flags.has_unsupported_w2_op
        && (!flags.has_byte_deref || config.global_byte_view.raw_byte_derefs());

    let world = if can_w2_linear {
        PtrWorldKind::World2Linear
    } else if flags.may_be_raw_alloc || (config.world2_mode.is_all_raw() && flags.has_int_to_ptr) {
        PtrWorldKind::MixedStraddling {
            needs_w2_guard: config.world2_mode.is_all_raw(),
            needs_blk_check: flags.has_blk_raw_alloc || flags.may_be_raw_alloc,
        }
    } else {
        PtrWorldKind::World1Managed
    };

    let byte_view = if can_w2_linear {
        // Pure World-2 linear components access bytes directly through `_w2_u8`/`_w2_i8` with no
        // World-1 byte-view proxies needed.
        ComponentByteView::ProxyFreeElideScalar
    } else {
        let promoted =
            if matches!(flags.byte_view, ComponentByteView::DirectInline) && flags.has_byte_deref {
                ComponentByteView::RawByteDerefs
            } else {
                flags.byte_view
            };
        promoted.clamp_max(config.global_byte_view)
    };

    let scalar_only_raw_alloc = config.default_allocator
        && !has_opaque_fallback
        && !can_w2_linear
        && flags.may_be_raw_alloc
        && !flags.has_non_numeric_raw_u8_pointee
        && (flags.has_byte_deref || flags.has_w1_source);

    ComponentSummary {
        world,
        byte_view,
        may_be_raw_alloc: flags.may_be_raw_alloc,
        has_int_to_ptr: flags.has_int_to_ptr,
        touches_raw_bytes: flags.touches_raw_bytes
            || flags.may_be_raw_alloc
            || flags.has_int_to_ptr
            || byte_view.raw_byte_derefs(),
        scalar_only_raw_alloc,
    }
}

/// Solves a merged [`PtrWorldPartitionSummary`] into a deterministic [`PtrWorldPlan`].
///
/// Uses an iterative path-halving union-find indexed in canonical `BTreeSet<PtrNode>` order so
/// monolithic linking and ThinLTO produce bit-for-bit identical component IDs and summaries.
pub fn solve_ptr_world(
    summary: &PtrWorldPartitionSummary,
    config: PtrWorldSolveConfig,
) -> PtrWorldPlan {
    // 1. Expand vtable method bindings against all pointer-carrying `FnParam`/`FnRet` nodes
    //    present in the merged summary (zero sibling decoding, bit-for-bit monolithic/ThinLTO parity).
    let mut fn_param_slots: BTreeMap<mires_object::jir::semantic::ItemId, BTreeSet<u16>> =
        BTreeMap::new();
    let mut fn_ret_items: BTreeSet<mires_object::jir::semantic::ItemId> = BTreeSet::new();
    let mut register_fn_node = |node: PtrNode| match node {
        PtrNode::FnParam { item, param_idx } => {
            fn_param_slots.entry(item).or_default().insert(param_idx);
        }
        PtrNode::FnRet { item } => {
            fn_ret_items.insert(item);
        }
        _ => {}
    };
    for &(a, b) in &summary.edges {
        register_fn_node(a);
        register_fn_node(b);
    }
    for &node in summary.node_flags.keys() {
        register_fn_node(node);
    }
    for (_, nodes) in summary.item_nodes.values() {
        for &node in nodes {
            register_fn_node(node);
        }
    }
    let mut vtable_edges: Vec<(PtrNode, PtrNode)> = Vec::new();
    for &(trait_def, vslot, method_item) in &summary.vtable_methods {
        if let Some(params) = fn_param_slots.get(&method_item) {
            for &pidx in params {
                vtable_edges.push((
                    PtrNode::FnParam {
                        item: method_item,
                        param_idx: pidx,
                    },
                    PtrNode::DynVtableSlot {
                        trait_def,
                        vtable_slot: vslot,
                        slot: super::IndirectSlot::Param(pidx),
                    },
                ));
            }
        }
        if fn_ret_items.contains(&method_item) {
            vtable_edges.push((
                PtrNode::FnRet { item: method_item },
                PtrNode::DynVtableSlot {
                    trait_def,
                    vtable_slot: vslot,
                    slot: super::IndirectSlot::Ret,
                },
            ));
        }
    }

    // 2. Collect all canonical nodes in deterministic `Ord` order (always including `OpaqueExternal`).
    let mut all_nodes: BTreeSet<PtrNode> = BTreeSet::new();
    all_nodes.insert(PtrNode::OpaqueExternal);
    for &(a, b) in &summary.edges {
        all_nodes.insert(a);
        all_nodes.insert(b);
    }
    for &(o, i) in &summary.stored_ptr_deps {
        all_nodes.insert(o);
        all_nodes.insert(i);
    }
    for &(a, b) in &vtable_edges {
        all_nodes.insert(a);
        all_nodes.insert(b);
    }
    for &node in summary.node_flags.keys() {
        all_nodes.insert(node);
    }
    for nodes in summary.struct_ptr_nodes.values() {
        all_nodes.extend(nodes.iter().copied());
    }
    for (_, nodes) in summary.item_nodes.values() {
        all_nodes.extend(nodes.iter().copied());
    }

    let mut id_to_node: IndexVec<PtrNodeId, PtrNode> = IndexVec::with_capacity(all_nodes.len());
    let mut node_to_id: BTreeMap<PtrNode, PtrNodeId> = BTreeMap::new();
    for node in all_nodes {
        let id = id_to_node.push(node);
        node_to_id.insert(node, id);
    }

    // 3. Iterative union-find with path halving (zero recursion).
    let n = id_to_node.len();
    let mut parent: IndexVec<PtrNodeId, PtrNodeId> = IndexVec::from_fn(n, |id| id);

    let find = |parent: &mut IndexVec<PtrNodeId, PtrNodeId>, mut x: PtrNodeId| -> PtrNodeId {
        while parent[x] != x {
            let p = parent[x];
            let gp = parent[p];
            parent[x] = gp;
            x = gp;
        }
        x
    };

    for &(a, b) in summary.edges.iter().chain(vtable_edges.iter()) {
        let ra = find(&mut parent, node_to_id[&a]);
        let rb = find(&mut parent, node_to_id[&b]);
        if ra != rb {
            if ra < rb {
                parent[rb] = ra;
            } else {
                parent[ra] = rb;
            }
        }
    }

    // 3. Assign dense `PtrComponentId`s in canonical root order and aggregate `ComponentFlags`.
    let opaque_root = find(&mut parent, node_to_id[&PtrNode::OpaqueExternal]);
    let mut root_to_comp: BTreeMap<PtrNodeId, PtrComponentId> = BTreeMap::new();
    let mut comp_flags: IndexVec<PtrComponentId, ComponentFlags> = IndexVec::new();
    let mut node_to_component: BTreeMap<PtrNode, PtrComponentId> = BTreeMap::new();

    for nid in (0..n).map(PtrNodeId::new) {
        let root = find(&mut parent, nid);
        let cid = *root_to_comp
            .entry(root)
            .or_insert_with(|| comp_flags.push(ComponentFlags::default()));
        let node = id_to_node[nid];
        node_to_component.insert(node, cid);
        if let Some(&fl) = summary.node_flags.get(&node) {
            comp_flags[cid].join_in_place(fl);
        }
    }

    let opaque_component = root_to_comp[&opaque_root];

    // 4. Classify every component into `ComponentSummary`.
    let mut components: IndexVec<PtrComponentId, ComponentSummary> =
        IndexVec::with_capacity(comp_flags.len());

    for (cid, &flags) in comp_flags.iter_enumerated() {
        let is_opaque = cid == opaque_component;
        components.push(classify_flags(
            flags,
            is_opaque,
            config,
            summary.has_opaque_fallback,
        ));
    }

    // 4b. Fail-closed fixed-point downgrade for thin pointers stored/loaded through World-2:
    //     a `World2Linear` component may only store/load thin pointers whose own component is also
    //     `World2Linear` (never a World-1 JS object into a 32-bit linear slot).
    if !summary.stored_ptr_deps.is_empty() {
        let comp_deps: Vec<(PtrComponentId, PtrComponentId)> = summary
            .stored_ptr_deps
            .iter()
            .filter_map(|(outer, inner)| {
                Some((
                    *node_to_component.get(outer)?,
                    *node_to_component.get(inner)?,
                ))
            })
            .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for &(outer_cid, inner_cid) in &comp_deps {
                if components[outer_cid].world.is_world2_linear()
                    && !components[inner_cid].world.is_world2_linear()
                {
                    let mut downgraded = comp_flags[outer_cid];
                    downgraded.has_unsupported_w2_op = true;
                    components[outer_cid] = classify_flags(
                        downgraded,
                        outer_cid == opaque_component,
                        config,
                        summary.has_opaque_fallback,
                    );
                    changed = true;
                }
            }
        }
    }

    let mut u16_pure_world1 = true;
    let mut any_world2_linear = false;
    for (cid, &cs) in components.iter_enumerated() {
        if cs.world.is_world2_linear() {
            any_world2_linear = true;
        }
        if comp_flags[cid].touches_u16_ptr
            && (!cs.world.is_world1_managed()
                || !cs.byte_view.elide_scale_scalar()
                || cs.may_be_raw_alloc)
        {
            u16_pure_world1 = false;
        }
    }

    // 5. Compute per-item join summaries (for post-`abi_flat` lowering fallback).
    let mut item_summaries = BTreeMap::new();
    for (&item_id, (param_count, nodes)) in &summary.item_nodes {
        let mut join = ComponentSummary::pure_world1();
        for node in nodes {
            if let Some(&cid) = node_to_component.get(node) {
                join = join.join(components[cid]);
            }
        }
        item_summaries.insert(item_id, (*param_count, join));
    }

    // 6. Compute per-struct raw-byte escape set for `smi_u32_fields` / `split_i64_fields`.
    let mut escaped_raw_byte_structs: BTreeSet<DefinitionId> = BTreeSet::new();
    for (&def, nodes) in &summary.struct_ptr_nodes {
        let escaped = nodes.iter().any(|node| {
            node_to_component.get(node).is_none_or(|&cid| {
                let cs = components[cid];
                cs.byte_view.raw_byte_derefs()
                    || cs.touches_raw_bytes
                    || !cs.world.is_world1_managed()
                    || cid == opaque_component
            })
        });
        if escaped {
            escaped_raw_byte_structs.insert(def);
        }
    }

    PtrWorldPlan {
        components,
        node_to_component,
        item_summaries,
        escaped_raw_byte_structs,
        u16_pure_world1,
        any_world2_linear,
        opaque_component,
        config,
    }
}
