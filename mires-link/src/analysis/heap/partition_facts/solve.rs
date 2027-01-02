//! Whole-program deterministic [`ByteViewPlan`] and [`HeapAnalysis`] solver over merged
//! [`PartitionHeapFacts`].

use std::collections::{BTreeMap, BTreeSet};

use mires_object::item::AllocatorProvider;
use mires_object::jir::semantic::{DefinitionId, ItemId};
use mires_object::jir::types::TypeId;
use mires_object::object::ItemKind;

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::ptr_world::{
    solve_ptr_world, ComponentFlags, PtrNode, PtrWorldPartitionSummary, PtrWorldPlan,
    PtrWorldSolveConfig,
};
use crate::analysis::reach::InterceptedOpPolicy;
use crate::fast_hash::{LookupMap, LookupSet};
use crate::item::JsName;
use crate::opts::Opts;
use crate::plan::native_types::NativeBody;

use super::dense_index::{
    dense_skips_hook_item, run_partition_heap_reachability_dense, solve_byte_views_from_index,
    DenseHeapIndex, DenseReachScratch, IndexedItem, TARGET_IDX_MASK, TARGET_NONE,
};
use super::{
    CompactBoxScanAcc, CompactBoxedSet, CompactTrackedZsts, HashFieldSlotKey, HashZstKey,
    ItemHeapFact, PartFieldRefCallDep, PartFieldRefParamSummary, PartRcHookTarget,
    PartitionHeapFacts, PartitionHeapSolveResult, FLAG_FB_SATURATE_NATIVE_RC,
    FLAG_FB_SATURATE_PACKED_ARR, FLAG_FB_SATURATE_UNBOXED_BOX, FLAG_HAS_REACT_MEMO_ANCHOR,
};
use crate::analysis::heap::addr_free::{
    solve_addr_free_ref_params_from_summaries_with_vtables,
    solve_offset0_only_params_from_summaries, AddrFreeParamSummary, AddrFreeUnsizeDep,
    Offset0CallDep, Offset0ParamSummary, SolvedAddrFreeRefParams, UnsizeVtableKey,
    DEEP_PARAM0_SLOT, UNSIZE_VTABLE_DEEP_BIT, UNSIZE_VTABLE_DIRECT_BIT,
};
use crate::analysis::heap::boxes::{
    apply_pending_field_slot_borrows, solve_safe_field_ref_params_from_summaries, BoxFinalizeCtx,
    BoxScanAcc, BoxedSet, FieldRefCallDep, FieldRefParamSummary, FinalizedBoxes,
    PendingFieldSlotBorrow,
};
use crate::analysis::heap::containers::{
    solve_noop_drop_dyn_principals, DynDropFuncFacts, DynDropSolveEnv, DynDropVtableFact,
    VtableDropDeps,
};
use crate::analysis::heap::native_rc::{
    close_disqualified_rcs_from_entries, close_intrusive_native_rc_from_entries,
    close_native_rc_plan_from_entries, native_rc_env_enabled, std_op_disqualifies_intrusive_rc,
    std_op_needs_rc_raw_map, std_op_observes_rc_count, std_op_produces_rc_raw_ptr,
    NativeRcAuditAcc, NativeRcPlan, RcFamilyEntry,
};
use crate::analysis::heap::{
    debug_enabled, native_string_env_enabled, native_vec_env_enabled, unboxed_box_env_enabled,
    AddrFreeRefParams, HeapAnalysis, HeapPlan, HeapPlanExt, HeapPlanFlags, HeapReachFlags,
    NonAdtBoxKey, NonAdtElemKey, RawAllocReach, TrackedSet, TypedHeapMode, World2Mode,
};

#[derive(Clone, Copy, Default)]
struct ConvergedFlags(u16);

impl ConvergedFlags {
    const TYPED_HEAP_ENABLED: u16 = 1 << 0;
    const EFF_NON_RC_RAW_ALLOC: u16 = 1 << 1;
    const BYTE_BUF_RETYPED_ON_TIER_A: u16 = 1 << 2;
    const NEXT_TYPED: u16 = 1 << 3;
    const NEXT_VEC: u16 = 1 << 4;
    const NEXT_STRING: u16 = 1 << 5;
    const ALL_RC_RETYPED: u16 = 1 << 6;
    const HAS_FALLBACK_FN: u16 = 1 << 7;
    const NEEDS_TIER_A_ISOLATION: u16 = 1 << 8;
    const RAW_ALLOC_NON_RC_PRE_ISO: u16 = 1 << 9;
    const ANY_BYTE_RETYPE_CANDIDATE: u16 = 1 << 10;
    const NEXT_NATIVE_RC: u16 = 1 << 11;

    const fn empty() -> Self {
        Self(0)
    }

    const fn with(mut self, mask: u16, enabled: bool) -> Self {
        if enabled {
            self.0 |= mask;
        }
        self
    }

    const fn has(self, mask: u16) -> bool {
        (self.0 & mask) != 0
    }
}

struct ReachFixpointConverged {
    reach: HeapReachFlags,
    flags: ConvergedFlags,
    next_disq_vecs: BTreeSet<TypeId>,
    native_rc_disqualified: TrackedSet<TypeId>,
}

fn collect_reachable_vec_rc_flags(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    has_fallback_fn: bool,
    vec_int_flag: bool,
    all_rc_retyped: bool,
) -> (TrackedSet<TypeId>, TrackedSet<TypeId>) {
    let mut vec_internally_accessed = if has_fallback_fn && vec_int_flag {
        TrackedSet::all()
    } else {
        TrackedSet::empty()
    };
    let mut rc_retyped = if all_rc_retyped {
        TrackedSet::all()
    } else {
        TrackedSet::empty()
    };
    let mut unowned_vec_consumers = BTreeSet::new();
    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        let part = facts[item.part_idx as usize];
        if !part.vec_int_types.is_empty() {
            if let Some((tys, all)) = part.vec_int_types.get(&item.local_idx) {
                if *all {
                    vec_internally_accessed.mark_all();
                } else {
                    vec_internally_accessed.extend_exact(tys.iter().copied());
                }
            }
        }
        if !part.rc_retype_types.is_empty() {
            if let Some(tys) = part.rc_retype_types.get(&item.local_idx) {
                rc_retyped.extend_exact(tys.iter().copied());
            }
        }
        if !part.unowned_vec_consumers.is_empty() {
            if let Some(tys) = part.unowned_vec_consumers.get(&item.local_idx) {
                unowned_vec_consumers.extend(tys.iter().copied());
            }
        }
    }
    if vec_internally_accessed
        .exact()
        .is_some_and(|set| set.iter().any(|v| unowned_vec_consumers.contains(v)))
    {
        vec_internally_accessed.mark_all();
    }
    (vec_internally_accessed, rc_retyped)
}

struct DensePtrWorldInput<'a> {
    facts: &'a [&'a PartitionHeapFacts],
    index: &'a DenseHeapIndex<'a>,
    color: &'a [u8],
    final_op_policy: InterceptedOpPolicy,
    vec_internally_accessed: &'a TrackedSet<TypeId>,
    rc_retyped: &'a TrackedSet<TypeId>,
    opts: &'a Opts,
    solve_cfg: PtrWorldSolveConfig,
}

fn skipped_hook_node_kind(node: PtrNode, skipped: &LookupSet<ItemId>) -> Option<bool> {
    match node {
        PtrNode::FnParam { item, .. } | PtrNode::ParamPointee { item, .. }
            if skipped.contains(&item) =>
        {
            Some(false)
        }
        PtrNode::FnRet { item } | PtrNode::RetPointee { item } if skipped.contains(&item) => {
            Some(true)
        }
        PtrNode::FnParam { .. }
        | PtrNode::FnRet { .. }
        | PtrNode::ParamPointee { .. }
        | PtrNode::RetPointee { .. }
        | PtrNode::AdtField { .. }
        | PtrNode::AnonField { .. }
        | PtrNode::IndirectPointee { .. }
        | PtrNode::Static { .. }
        | PtrNode::AllocSite { .. }
        | PtrNode::LocalClass { .. }
        | PtrNode::IndirectSig { .. }
        | PtrNode::DynVtableSlot { .. }
        | PtrNode::OpaqueExternal => None,
    }
}

#[derive(Default)]
struct FastPtrWorldAcc {
    edges: LookupSet<(PtrNode, PtrNode)>,
    node_flags: LookupMap<PtrNode, ComponentFlags>,
    struct_ptr_nodes: LookupMap<DefinitionId, Vec<PtrNode>>,
    item_nodes: LookupMap<ItemId, (u16, Vec<PtrNode>)>,
    vtable_methods: LookupSet<(Option<DefinitionId>, u32, ItemId)>,
    stored_ptr_deps: LookupSet<(PtrNode, PtrNode)>,
    has_opaque_fallback: bool,
}

fn reduce_parallel<T: Send>(mut items: Vec<T>, merge: impl Fn(T, T) -> T + Sync) -> Option<T> {
    if items.is_empty() {
        return None;
    }
    let threads = crate::par::num_threads();
    while items.len() > 1 {
        if threads > 1 && items.len() >= 4 {
            let mut pairs: Vec<(T, Option<T>)> = Vec::with_capacity(items.len().div_ceil(2));
            let mut iter = items.into_iter();
            while let Some(a) = iter.next() {
                pairs.push((a, iter.next()));
            }
            items = crate::par::map_owned(pairs, |(a, b)| match b {
                Some(b) => merge(a, b),
                None => a,
            });
        } else {
            let mut iter = items.into_iter();
            let mut acc = iter.next()?;
            for next in iter {
                acc = merge(acc, next);
            }
            return Some(acc);
        }
    }
    items.pop()
}

fn vec_to_btree_set_sorted(mut nodes: Vec<PtrNode>) -> BTreeSet<PtrNode> {
    // Fast path: most items appear in a single partition summary whose `BTreeSet` iteration
    // already yielded strictly ascending `PtrNode`s.
    if !nodes.windows(2).all(|w| w[0] < w[1]) {
        nodes.sort_unstable();
        nodes.dedup();
    }
    nodes.into_iter().collect()
}

impl FastPtrWorldAcc {
    fn with_estimated_items(item_count: usize) -> Self {
        Self {
            edges: LookupSet::with_capacity(item_count.saturating_mul(2)),
            node_flags: LookupMap::with_capacity(item_count.saturating_mul(2)),
            struct_ptr_nodes: LookupMap::with_capacity(item_count / 4),
            item_nodes: LookupMap::with_capacity(item_count),
            vtable_methods: LookupSet::new(),
            stored_ptr_deps: LookupSet::new(),
            has_opaque_fallback: false,
        }
    }

    #[inline]
    fn add_edge(&mut self, a: PtrNode, b: PtrNode) {
        if a != b {
            let pair = if a < b { (a, b) } else { (b, a) };
            self.edges.insert(pair);
        }
    }

    fn merge_summary(&mut self, other: &PtrWorldPartitionSummary) {
        for &edge in &other.edges {
            self.edges.insert(edge);
        }
        for (&node, &flags) in &other.node_flags {
            self.node_flags
                .entry(node)
                .or_default()
                .join_in_place(flags);
        }
        for (&def, nodes) in &other.struct_ptr_nodes {
            match self.struct_ptr_nodes.entry(def) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(nodes.iter().copied().collect());
                }
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    e.get_mut().extend(nodes.iter().copied());
                }
            }
        }
        for (&item, (pc, nodes)) in &other.item_nodes {
            match self.item_nodes.entry(item) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert((*pc, nodes.iter().copied().collect()));
                }
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    let entry = e.get_mut();
                    if entry.0 == 0 && *pc > 0 {
                        entry.0 = *pc;
                    }
                    entry.1.extend(nodes.iter().copied());
                }
            }
        }
        for &vm in &other.vtable_methods {
            self.vtable_methods.insert(vm);
        }
        for &dep in &other.stored_ptr_deps {
            self.stored_ptr_deps.insert(dep);
        }
        self.has_opaque_fallback |= other.has_opaque_fallback;
    }

    fn merge_summary_pruning_skipped_hooks(
        &mut self,
        pw: &PtrWorldPartitionSummary,
        skipped_hooks: &LookupSet<ItemId>,
    ) {
        let touches_skipped = !skipped_hooks.is_empty()
            && (pw.edges.iter().any(|(a, b)| {
                skipped_hook_node_kind(*a, skipped_hooks).is_some()
                    || skipped_hook_node_kind(*b, skipped_hooks).is_some()
            }) || pw
                .node_flags
                .keys()
                .any(|n| skipped_hook_node_kind(*n, skipped_hooks).is_some())
                || pw.struct_ptr_nodes.values().any(|ns| {
                    ns.iter()
                        .any(|n| skipped_hook_node_kind(*n, skipped_hooks).is_some())
                })
                || pw.item_nodes.values().any(|(_, ns)| {
                    ns.iter()
                        .any(|n| skipped_hook_node_kind(*n, skipped_hooks).is_some())
                })
                || pw.stored_ptr_deps.iter().any(|(o, i)| {
                    skipped_hook_node_kind(*o, skipped_hooks).is_some()
                        || skipped_hook_node_kind(*i, skipped_hooks).is_some()
                }));
        if !touches_skipped {
            self.merge_summary(pw);
            return;
        }

        // Build local adjacency within this single item so skipped hook `FnParam`/`FnRet` nodes
        // extracted under `PtrSkipContext::baseline()` are contracted into a local non-skipped
        // partner (preserving intra-item equivalence and attaching `HAS_W1_SOURCE` on skipped hook
        // returns) without unifying distinct callers across partitions.
        let mut adj: BTreeMap<PtrNode, Vec<PtrNode>> = BTreeMap::new();
        for &(a, b) in &pw.edges {
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        }
        let mut remap: BTreeMap<PtrNode, Option<PtrNode>> = BTreeMap::new();
        let mut visited: BTreeSet<PtrNode> = BTreeSet::new();
        let mut stack: Vec<PtrNode> = Vec::new();
        for &start in adj.keys() {
            if skipped_hook_node_kind(start, skipped_hooks).is_none() || remap.contains_key(&start)
            {
                continue;
            }
            visited.clear();
            stack.clear();
            visited.insert(start);
            stack.push(start);
            let mut comp_skipped = Vec::new();
            let mut best_real: Option<PtrNode> = None;
            while let Some(cur) = stack.pop() {
                if skipped_hook_node_kind(cur, skipped_hooks).is_some() {
                    comp_skipped.push(cur);
                } else {
                    best_real = Some(match best_real {
                        Some(prev) => prev.min(cur),
                        None => cur,
                    });
                }
                if let Some(nbs) = adj.get(&cur) {
                    for &nb in nbs {
                        if visited.insert(nb) {
                            stack.push(nb);
                        }
                    }
                }
            }
            for s in comp_skipped {
                remap.insert(s, best_real);
            }
        }
        let map_node = |n: PtrNode| -> Option<PtrNode> {
            if skipped_hook_node_kind(n, skipped_hooks).is_some() {
                remap.get(&n).copied().flatten()
            } else {
                Some(n)
            }
        };

        let mut active_nodes: BTreeSet<PtrNode> = BTreeSet::new();
        for &(a, b) in &pw.edges {
            if let (Some(ma), Some(mb)) = (map_node(a), map_node(b)) {
                if ma != mb {
                    self.add_edge(ma, mb);
                    active_nodes.insert(ma);
                    active_nodes.insert(mb);
                }
            }
        }
        for (&node, &flags) in &pw.node_flags {
            if let Some(target) = map_node(node) {
                self.node_flags
                    .entry(target)
                    .or_default()
                    .join_in_place(flags);
                active_nodes.insert(target);
            }
        }
        for (&s, &target_opt) in &remap {
            if skipped_hook_node_kind(s, skipped_hooks) == Some(true) {
                if let Some(target) = target_opt {
                    self.node_flags
                        .entry(target)
                        .or_default()
                        .join_in_place(ComponentFlags::from_bits(ComponentFlags::HAS_W1_SOURCE));
                    active_nodes.insert(target);
                }
            }
        }
        for (&def, nodes) in &pw.struct_ptr_nodes {
            for &n in nodes {
                if let Some(target) = map_node(n) {
                    self.struct_ptr_nodes.entry(def).or_default().push(target);
                    active_nodes.insert(target);
                }
            }
        }
        for &(o, i) in &pw.stored_ptr_deps {
            if let (Some(mo), Some(mi)) = (map_node(o), map_node(i)) {
                self.stored_ptr_deps.insert((mo, mi));
                active_nodes.insert(mo);
                active_nodes.insert(mi);
            }
        }
        for (&item_id, (pc, nodes)) in &pw.item_nodes {
            let entry = self.item_nodes.entry(item_id).or_insert((*pc, Vec::new()));
            if entry.0 == 0 && *pc > 0 {
                entry.0 = *pc;
            }
            for &n in nodes {
                if let Some(target) = map_node(n) {
                    if !matches!(
                        target,
                        PtrNode::ParamPointee { .. } | PtrNode::RetPointee { .. }
                    ) || active_nodes.contains(&target)
                    {
                        entry.1.push(target);
                    }
                }
            }
        }
        for &vm in &pw.vtable_methods {
            self.vtable_methods.insert(vm);
        }
        self.has_opaque_fallback |= pw.has_opaque_fallback;
    }

    /// Merges `other` into `self` (commutative, order-independent, always inserting the smaller
    /// map into the larger one).
    fn merge_fast(&mut self, mut other: Self) {
        self.edges.extend_from_set(other.edges);
        if self.node_flags.len() < other.node_flags.len() {
            std::mem::swap(&mut self.node_flags, &mut other.node_flags);
        }
        self.node_flags
            .merge_from(other.node_flags, |existing, incoming| {
                existing.join_in_place(incoming);
            });
        if self.struct_ptr_nodes.len() < other.struct_ptr_nodes.len() {
            std::mem::swap(&mut self.struct_ptr_nodes, &mut other.struct_ptr_nodes);
        }
        self.struct_ptr_nodes
            .merge_from(other.struct_ptr_nodes, |existing, mut incoming| {
                if existing.len() < incoming.len() {
                    std::mem::swap(existing, &mut incoming);
                }
                existing.append(&mut incoming);
            });
        if self.item_nodes.len() < other.item_nodes.len() {
            std::mem::swap(&mut self.item_nodes, &mut other.item_nodes);
        }
        self.item_nodes
            .merge_from(other.item_nodes, |existing, (pc, mut nodes)| {
                if existing.0 == 0 && pc > 0 {
                    existing.0 = pc;
                }
                if existing.1.len() < nodes.len() {
                    std::mem::swap(&mut existing.1, &mut nodes);
                }
                existing.1.append(&mut nodes);
            });
        self.vtable_methods.extend_from_set(other.vtable_methods);
        self.stored_ptr_deps.extend_from_set(other.stored_ptr_deps);
        self.has_opaque_fallback |= other.has_opaque_fallback;
    }

    fn into_summary(self) -> PtrWorldPartitionSummary {
        let Self {
            edges,
            node_flags,
            struct_ptr_nodes,
            item_nodes,
            vtable_methods,
            stored_ptr_deps,
            has_opaque_fallback,
        } = self;

        enum SummaryFieldPart {
            Edges(BTreeSet<(PtrNode, PtrNode)>),
            NodeFlags(BTreeMap<PtrNode, ComponentFlags>),
            Rest {
                struct_ptr_nodes: BTreeMap<DefinitionId, BTreeSet<PtrNode>>,
                item_nodes: BTreeMap<ItemId, (u16, BTreeSet<PtrNode>)>,
                vtable_methods: BTreeSet<(Option<DefinitionId>, u32, ItemId)>,
                stored_ptr_deps: BTreeSet<(PtrNode, PtrNode)>,
            },
        }
        enum SummaryFieldInput {
            Edges(LookupSet<(PtrNode, PtrNode)>),
            NodeFlags(LookupMap<PtrNode, ComponentFlags>),
            Rest {
                struct_ptr_nodes: LookupMap<DefinitionId, Vec<PtrNode>>,
                item_nodes: LookupMap<ItemId, (u16, Vec<PtrNode>)>,
                vtable_methods: LookupSet<(Option<DefinitionId>, u32, ItemId)>,
                stored_ptr_deps: LookupSet<(PtrNode, PtrNode)>,
            },
        }

        let convert = |part: SummaryFieldInput| -> SummaryFieldPart {
            match part {
                SummaryFieldInput::Edges(e) => {
                    SummaryFieldPart::Edges(e.into_sorted_vec().into_iter().collect())
                }
                SummaryFieldInput::NodeFlags(nf) => {
                    SummaryFieldPart::NodeFlags(nf.into_sorted_vec().into_iter().collect())
                }
                SummaryFieldInput::Rest {
                    struct_ptr_nodes,
                    item_nodes,
                    vtable_methods,
                    stored_ptr_deps,
                } => SummaryFieldPart::Rest {
                    struct_ptr_nodes: struct_ptr_nodes
                        .into_sorted_vec()
                        .into_iter()
                        .map(|(def, nodes)| (def, vec_to_btree_set_sorted(nodes)))
                        .collect(),
                    item_nodes: item_nodes
                        .into_sorted_vec()
                        .into_iter()
                        .map(|(item, (pc, nodes))| (item, (pc, vec_to_btree_set_sorted(nodes))))
                        .collect(),
                    vtable_methods: vtable_methods.into_sorted_vec().into_iter().collect(),
                    stored_ptr_deps: stored_ptr_deps.into_sorted_vec().into_iter().collect(),
                },
            }
        };

        let inputs = vec![
            SummaryFieldInput::Edges(edges),
            SummaryFieldInput::NodeFlags(node_flags),
            SummaryFieldInput::Rest {
                struct_ptr_nodes,
                item_nodes,
                vtable_methods,
                stored_ptr_deps,
            },
        ];
        let mut parts = if crate::par::num_threads() > 1 {
            crate::par::map_owned(inputs, convert).into_iter()
        } else {
            inputs
                .into_iter()
                .map(convert)
                .collect::<Vec<_>>()
                .into_iter()
        };
        let SummaryFieldPart::Edges(edges) = parts.next().expect("invariant: edges part") else {
            unreachable!()
        };
        let SummaryFieldPart::NodeFlags(node_flags) =
            parts.next().expect("invariant: node_flags part")
        else {
            unreachable!()
        };
        let SummaryFieldPart::Rest {
            struct_ptr_nodes,
            item_nodes,
            vtable_methods,
            stored_ptr_deps,
        } = parts.next().expect("invariant: rest part")
        else {
            unreachable!()
        };

        PtrWorldPartitionSummary {
            edges,
            node_flags,
            struct_ptr_nodes,
            item_nodes,
            vtable_methods,
            stored_ptr_deps,
            has_opaque_fallback,
        }
    }
}

struct PtrWorldAccumCx<'a> {
    facts: &'a [&'a PartitionHeapFacts],
    index: &'a DenseHeapIndex<'a>,
    color: &'a [u8],
    final_op_policy: InterceptedOpPolicy,
    vec_disq_for_pw: &'a BTreeSet<TypeId>,
    rc_retyped: &'a TrackedSet<TypeId>,
    rc_retyped_for_pw: &'a BTreeSet<TypeId>,
    skipped_hooks: &'a LookupSet<ItemId>,
    cli_roots: &'a LookupSet<&'a str>,
}

fn accumulate_ptr_world_range(
    cx: &PtrWorldAccumCx<'_>,
    start: usize,
    end: usize,
) -> FastPtrWorldAcc {
    let mut acc = FastPtrWorldAcc::with_estimated_items(end.saturating_sub(start));
    let check_roots = !cx.cli_roots.is_empty();
    for idx in start..end {
        if cx.color[idx] == 0 {
            continue;
        }
        let item = &cx.index.items[idx];
        let part = cx.facts[item.part_idx as usize];
        if part.ptr_world_items.is_empty() {
            continue;
        }
        if dense_skips_hook_item(
            cx.facts,
            cx.index,
            item,
            cx.final_op_policy,
            cx.vec_disq_for_pw,
            cx.rc_retyped.exact(),
            cx.rc_retyped_for_pw,
        ) {
            continue;
        }
        if let Some(pw) = part.ptr_world_items.get(&item.local_idx) {
            acc.merge_summary_pruning_skipped_hooks(pw, cx.skipped_hooks);
            if check_roots && cx.cli_roots.contains(item.name.as_str()) {
                for (&item_id, &(pc, _)) in &pw.item_nodes {
                    for pi in 0..pc {
                        acc.add_edge(
                            PtrNode::FnParam {
                                item: item_id,
                                param_idx: pi,
                            },
                            PtrNode::OpaqueExternal,
                        );
                    }
                    acc.add_edge(PtrNode::FnRet { item: item_id }, PtrNode::OpaqueExternal);
                }
            }
        }
    }
    acc
}

fn merge_and_solve_ptr_world_dense(input: DensePtrWorldInput<'_>) -> PtrWorldPlan {
    let DensePtrWorldInput {
        facts,
        index,
        color,
        final_op_policy,
        vec_internally_accessed,
        rc_retyped,
        opts,
        solve_cfg,
    } = input;
    let cli_roots: LookupSet<&str> = opts.roots().iter().map(String::as_str).collect();
    let empty_type_set = BTreeSet::new();
    let vec_disq_for_pw = vec_internally_accessed.exact().unwrap_or(&empty_type_set);
    let rc_retyped_for_pw = rc_retyped.exact().unwrap_or(&empty_type_set);
    let mut skipped_hooks: LookupSet<ItemId> = LookupSet::new();
    for item in &index.items {
        if dense_skips_hook_item(
            facts,
            index,
            item,
            final_op_policy,
            vec_disq_for_pw,
            rc_retyped.exact(),
            rc_retyped_for_pw,
        ) {
            if let Some(pw) = facts[item.part_idx as usize]
                .ptr_world_items
                .get(&item.local_idx)
            {
                skipped_hooks.extend(pw.item_nodes.keys().copied());
            }
        }
    }
    let cx = PtrWorldAccumCx {
        facts,
        index,
        color,
        final_op_policy,
        vec_disq_for_pw,
        rc_retyped,
        rc_retyped_for_pw,
        skipped_hooks: &skipped_hooks,
        cli_roots: &cli_roots,
    };
    let n = index.items.len();
    let threads = crate::par::num_threads();
    let merged_acc = if threads > 1 && n >= 256 {
        let chunk_size = (n / (threads * 2)).clamp(128, 512);
        let ranges: Vec<(usize, usize)> = (0..n)
            .step_by(chunk_size)
            .map(|start| (start, (start + chunk_size).min(n)))
            .collect();
        let partials = crate::par::map(&ranges, |&(start, end)| {
            accumulate_ptr_world_range(&cx, start, end)
        });
        reduce_parallel(partials, |mut a, b| {
            a.merge_fast(b);
            a
        })
        .unwrap_or_default()
    } else {
        accumulate_ptr_world_range(&cx, 0, n)
    };
    let merged_ptr_world = merged_acc.into_summary();
    solve_ptr_world(&merged_ptr_world, solve_cfg)
}

#[derive(Clone, Copy)]
struct PartitionStrProv {
    fat_str: bool,
    observed: bool,
}

struct FinalizePartitionInput<'a> {
    facts: &'a [&'a PartitionHeapFacts],
    index: &'a DenseHeapIndex<'a>,
    scratch: &'a DenseReachScratch,
    opts: &'a Opts,
    byte_views: ByteViewPlan,
    default_allocator: bool,
    default_opt: bool,
    str_prov: PartitionStrProv,
}

fn solve_packed_and_smi_vecs_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    scratch: &DenseReachScratch,
    next_vec: bool,
    proxy_free_no_fb: bool,
    next_disq_vecs: &BTreeSet<TypeId>,
) -> (BTreeSet<TypeId>, BTreeSet<TypeId>) {
    let packed = if next_vec {
        solve_packed_arr_vec_types_dense(
            index,
            &scratch.reachable_jir_list,
            &scratch.fallback_items_list,
        )
        .into_iter()
        .filter(|ty| !next_disq_vecs.contains(ty))
        .collect()
    } else {
        BTreeSet::new()
    };
    let smi = if next_vec && proxy_free_no_fb {
        solve_smi_arr_vec_types_dense(
            facts,
            index,
            &scratch.reachable_jir_list,
            &scratch.fallback_items_list,
        )
        .into_iter()
        .filter(|ty| !next_disq_vecs.contains(ty))
        .collect()
    } else {
        BTreeSet::new()
    };
    (packed, smi)
}

struct FinalizeTaskCx<'a> {
    facts: &'a [&'a PartitionHeapFacts],
    index: &'a DenseHeapIndex<'a>,
    scratch: &'a DenseReachScratch,
    opts: &'a Opts,
    reach: HeapReachFlags,
    conv_flags: ConvergedFlags,
    next_disq_vecs: &'a BTreeSet<TypeId>,
    native_rc_disqualified: &'a TrackedSet<TypeId>,
    typed_heap_mode: TypedHeapMode,
    effective_raw_alloc: RawAllocReach,
    byte_views: ByteViewPlan,
    default_allocator: bool,
    base_world2_mode: World2Mode,
    has_int_to_ptr: bool,
    fat_str: bool,
}

fn finalize_boxes_task(cx: &FinalizeTaskCx<'_>) -> (FinalizedBoxes, BTreeSet<TypeId>) {
    let typed_heap_enabled = cx.conv_flags.has(ConvergedFlags::TYPED_HEAP_ENABLED);
    let has_fallback_fn = cx.conv_flags.has(ConvergedFlags::HAS_FALLBACK_FN);
    let box_acc = aggregate_box_acc_dense(
        cx.facts,
        cx.index,
        &cx.scratch.reachable_jir_list,
        cx.reach.has(HeapReachFlags::HAS_FALLBACK_BOXES),
    );
    let boxes = box_acc.finalize(BoxFinalizeCtx {
        typed_heap_enabled,
        raw_alloc_reach: cx.effective_raw_alloc,
        byte_views: cx.byte_views,
        has_fallback_fn,
    });
    let unboxed_box_types = if unboxed_box_env_enabled()
        && cx.typed_heap_mode.is_unregistered()
        && !cx.effective_raw_alloc.any()
        && !has_fallback_fn
        && !cx.reach.has(HeapReachFlags::NATIVE_VEC_FROM_RAW_PARTS)
    {
        solve_unboxed_box_types_dense(
            cx.facts,
            cx.index,
            &cx.scratch.reachable_jir_list,
            &cx.scratch.fallback_items_list,
            &boxes,
        )
    } else {
        BTreeSet::new()
    };
    (boxes, unboxed_box_types)
}

struct PtrWorldTaskOutput {
    vec_internally_accessed: TrackedSet<TypeId>,
    rc_retyped: TrackedSet<TypeId>,
    native_rc_plan: NativeRcPlan,
    intrusive_native_rc_types: BTreeSet<TypeId>,
    intrusive_native_rc_pointees: BTreeSet<TypeId>,
    ptr_world: PtrWorldPlan,
    world2_mode: World2Mode,
    noop_drop_dyn_principals: BTreeSet<DefinitionId>,
    noop_drop_dyn_tys: BTreeSet<TypeId>,
}

fn finalize_ptr_world_task(cx: &FinalizeTaskCx<'_>) -> PtrWorldTaskOutput {
    let next_string = cx.conv_flags.has(ConvergedFlags::NEXT_STRING);
    let next_vec = cx.conv_flags.has(ConvergedFlags::NEXT_VEC);
    let next_native_rc = cx.conv_flags.has(ConvergedFlags::NEXT_NATIVE_RC);
    let all_rc_retyped = cx.conv_flags.has(ConvergedFlags::ALL_RC_RETYPED);
    let has_fallback_fn = cx.conv_flags.has(ConvergedFlags::HAS_FALLBACK_FN);
    let (vec_internally_accessed, mut rc_retyped) = collect_reachable_vec_rc_flags(
        cx.facts,
        cx.index,
        &cx.scratch.reachable_jir_list,
        has_fallback_fn,
        cx.reach.has(HeapReachFlags::VEC_INTERNALLY_ACCESSED),
        all_rc_retyped,
    );
    // Compute `rc_retype_reachable` strictly from genuine `retype_rc` hits BEFORE merging
    // per-type disqualified `NativeRc`/`NativeWeak` handles into `ext.rc_retyped` (their key
    // spaces are disjoint: handles vs `RcInner`/slice tails), matching monolithic `finalize_plan`.
    let (native_rc_plan, intrusive_native_rc_types, intrusive_native_rc_pointees) =
        if next_native_rc {
            solve_native_rc_plan_and_intrusive_dense(
                cx.facts,
                cx.index,
                &cx.scratch.reachable_jir_list,
                &cx.scratch.fallback_items_list,
                cx.native_rc_disqualified,
                cx.fat_str,
                has_fallback_fn,
                cx.byte_views.raw_byte_derefs(),
            )
        } else {
            (
                NativeRcPlan::conservative(),
                BTreeSet::new(),
                BTreeSet::new(),
            )
        };
    if next_native_rc {
        rc_retyped.merge(cx.native_rc_disqualified.clone());
    }
    let native_vec_enabled = next_vec && !vec_internally_accessed.is_all();
    let dyn_flags = DynDropPartitionFlags {
        has_fallback_fn,
        native_string_enabled: next_string,
        native_vec_enabled,
        unregistered_box_enabled: cx.typed_heap_mode.is_unregistered()
            && !cx.effective_raw_alloc.non_rc(),
        native_rc_enabled: next_native_rc,
        fat_str: cx.fat_str,
    };
    let final_op_policy = build_final_op_policy(cx.typed_heap_mode, &dyn_flags, all_rc_retyped);
    let ptr_world = merge_and_solve_ptr_world_dense(DensePtrWorldInput {
        facts: cx.facts,
        index: cx.index,
        color: &cx.scratch.color,
        final_op_policy,
        vec_internally_accessed: &vec_internally_accessed,
        rc_retyped: &rc_retyped,
        opts: cx.opts,
        solve_cfg: PtrWorldSolveConfig::from_modes(
            cx.default_allocator,
            cx.opts.is_optimized(),
            cx.base_world2_mode,
            cx.byte_views.mode(),
            cx.effective_raw_alloc.any(),
            cx.has_int_to_ptr,
        ),
    });
    let world2_mode =
        if cx.base_world2_mode == World2Mode::Off && ptr_world.should_auto_enable_world2() {
            World2Mode::Active { all_raw: false }
        } else {
            cx.base_world2_mode
        };
    let (noop_drop_dyn_principals, noop_drop_dyn_tys) =
        solve_noop_drop_dyn_principals_for_partition(
            cx.facts,
            cx.index,
            cx.scratch,
            &dyn_flags,
            &vec_internally_accessed,
            &rc_retyped,
            &native_rc_plan,
        );
    PtrWorldTaskOutput {
        vec_internally_accessed,
        rc_retyped,
        native_rc_plan,
        intrusive_native_rc_types,
        intrusive_native_rc_pointees,
        ptr_world,
        world2_mode,
        noop_drop_dyn_principals,
        noop_drop_dyn_tys,
    }
}

fn finalize_vec_plans_task(
    cx: &FinalizeTaskCx<'_>,
) -> (
    BTreeSet<TypeId>,
    BTreeSet<TypeId>,
    BTreeSet<TypeId>,
    BTreeSet<JsName>,
) {
    let next_vec = cx.conv_flags.has(ConvergedFlags::NEXT_VEC);
    let has_fallback_fn = cx.conv_flags.has(ConvergedFlags::HAS_FALLBACK_FN);
    let needs_tier_a_isolation = cx.conv_flags.has(ConvergedFlags::NEEDS_TIER_A_ISOLATION);
    let (packed_arr_vec_types, smi_arr_vec_types) = solve_packed_and_smi_vecs_dense(
        cx.facts,
        cx.index,
        cx.scratch,
        next_vec,
        cx.byte_views.proxy_free() && !has_fallback_fn,
        cx.next_disq_vecs,
    );
    let bare_arr_vec_types = if next_vec && !has_fallback_fn {
        solve_bare_arr_vec_types_dense(
            cx.facts,
            cx.index,
            &cx.scratch.reachable_jir_list,
            &cx.scratch.fallback_items_list,
            &packed_arr_vec_types,
            &smi_arr_vec_types,
        )
    } else {
        BTreeSet::new()
    };
    let reachable_jir = if needs_tier_a_isolation {
        let mut names: Vec<&JsName> = cx
            .scratch
            .reachable_jir_list
            .iter()
            .map(|&idx| cx.index.items[idx as usize].name)
            .collect();
        names.sort_unstable();
        names.into_iter().cloned().collect()
    } else {
        BTreeSet::new()
    };
    (
        packed_arr_vec_types,
        smi_arr_vec_types,
        bare_arr_vec_types,
        reachable_jir,
    )
}

enum FinalizeTaskOutput {
    Boxes {
        boxes: FinalizedBoxes,
        unboxed_box_types: BTreeSet<TypeId>,
    },
    AddrFree {
        solved: SolvedAddrFreeRefParams,
        identity_free_array_params: BTreeMap<JsName, u64>,
    },
    PtrWorld(Box<PtrWorldTaskOutput>),
    VecPlans {
        packed_arr_vec_types: BTreeSet<TypeId>,
        smi_arr_vec_types: BTreeSet<TypeId>,
        bare_arr_vec_types: BTreeSet<TypeId>,
        reachable_jir: BTreeSet<JsName>,
    },
}

fn assemble_partition_heap_solve_result(
    cx: &FinalizeTaskCx<'_>,
    outputs: Vec<FinalizeTaskOutput>,
    isolated_raw_alloc_needs_byte_slice_ref: bool,
    raw_alloc_non_rc_pre_iso: bool,
    any_byte_retype_candidate: bool,
) -> PartitionHeapSolveResult {
    let next_vec = cx.conv_flags.has(ConvergedFlags::NEXT_VEC);
    let next_string = cx.conv_flags.has(ConvergedFlags::NEXT_STRING);
    let next_native_rc = cx.conv_flags.has(ConvergedFlags::NEXT_NATIVE_RC);
    let has_fallback_fn = cx.conv_flags.has(ConvergedFlags::HAS_FALLBACK_FN);
    let needs_tier_a_isolation = cx.conv_flags.has(ConvergedFlags::NEEDS_TIER_A_ISOLATION);

    let mut out_iter = outputs.into_iter();
    let FinalizeTaskOutput::Boxes {
        boxes,
        unboxed_box_types,
    } = out_iter.next().expect("invariant: task 0 produced Boxes")
    else {
        unreachable!("invariant: task 0 produces Boxes");
    };
    let FinalizeTaskOutput::AddrFree {
        solved:
            SolvedAddrFreeRefParams {
                params,
                unsize_vtables,
                offset0_only_read,
                offset0_only_rw,
                std_crate_ids,
            },
        identity_free_array_params,
    } = out_iter
        .next()
        .expect("invariant: task 1 produced AddrFree")
    else {
        unreachable!("invariant: task 1 produces AddrFree");
    };
    let FinalizeTaskOutput::PtrWorld(pw_out) = out_iter
        .next()
        .expect("invariant: task 2 produced PtrWorld")
    else {
        unreachable!("invariant: task 2 produces PtrWorld");
    };
    let PtrWorldTaskOutput {
        vec_internally_accessed,
        rc_retyped,
        native_rc_plan,
        intrusive_native_rc_types,
        intrusive_native_rc_pointees,
        ptr_world,
        world2_mode,
        noop_drop_dyn_principals,
        noop_drop_dyn_tys,
    } = *pw_out;
    let FinalizeTaskOutput::VecPlans {
        packed_arr_vec_types,
        smi_arr_vec_types,
        bare_arr_vec_types,
        reachable_jir,
    } = out_iter
        .next()
        .expect("invariant: task 3 produced VecPlans")
    else {
        unreachable!("invariant: task 3 produces VecPlans");
    };
    let addr_free_ref_params =
        AddrFreeRefParams::from_parts(params, offset0_only_read, offset0_only_rw);
    let native_vec_enabled = next_vec && !vec_internally_accessed.is_all();
    let rc_retype_reachable = cx.reach.has(HeapReachFlags::RC_RETYPE_REACHABLE) || has_fallback_fn;
    let plan_flags = HeapPlanFlags::empty()
        .with(HeapPlanFlags::NATIVE_STRING, next_string)
        .with(
            HeapPlanFlags::STRING_CAPACITY_OBSERVED,
            cx.reach.string_capacity_observed(),
        )
        .with(HeapPlanFlags::NATIVE_VEC, native_vec_enabled)
        .with(HeapPlanFlags::NATIVE_RC, next_native_rc)
        .with(HeapPlanFlags::RC_RETYPE_REACHABLE, rc_retype_reachable)
        .with(HeapPlanFlags::FAT_STR, cx.fat_str)
        .with(
            HeapPlanFlags::ESCAPING_FIELD_SLOT_PTRS,
            boxes.has_escaping_field_slot_ptrs || has_fallback_fn,
        );
    let plain_box_only = boxes.plain_box_only;
    let plan = build_final_heap_plan(FinalHeapPlanParts {
        typed_heap_mode: cx.typed_heap_mode,
        world2_mode,
        plan_flags,
        effective_raw_alloc: cx.effective_raw_alloc,
        boxes,
        packed_arr_vec_types,
        smi_arr_vec_types,
        bare_arr_vec_types,
        unboxed_box_types,
        identity_free_array_params,
        addr_free_ref_params,
        unsize_vtables,
        std_crate_ids,
        vec_internally_accessed,
        rc_retyped,
        native_rc_plan,
        intrusive_native_rc_types,
        intrusive_native_rc_pointees,
        noop_drop_dyn_principals,
        noop_drop_dyn_tys,
        isolated_raw_alloc_needs_byte_slice_ref,
        ptr_world,
    });
    let analysis = HeapAnalysis {
        plan,
        typed_heap_mode: cx.typed_heap_mode,
        plain_box_only,
        windowed_chunk_slice_params: BTreeMap::new(),
        has_int_to_ptr: cx.has_int_to_ptr,
    };
    PartitionHeapSolveResult {
        byte_views: cx.byte_views,
        analysis,
        needs_tier_a_isolation,
        reachable_jir,
        raw_alloc_non_rc_pre_iso,
        any_byte_retype_candidate,
    }
}

fn finalize_partition_heap_solve(
    input: FinalizePartitionInput<'_>,
    conv: ReachFixpointConverged,
) -> PartitionHeapSolveResult {
    let FinalizePartitionInput {
        facts,
        index,
        scratch,
        opts,
        byte_views,
        default_allocator,
        default_opt,
        str_prov:
            PartitionStrProv {
                fat_str,
                observed: string_provenance_observed,
            },
    } = input;
    let ReachFixpointConverged {
        reach,
        flags: conv_flags,
        next_disq_vecs,
        native_rc_disqualified,
    } = conv;
    let eff_non_rc_raw_alloc = conv_flags.has(ConvergedFlags::EFF_NON_RC_RAW_ALLOC);
    let byte_buf_retyped_on_tier_a = conv_flags.has(ConvergedFlags::BYTE_BUF_RETYPED_ON_TIER_A);
    let next_typed = conv_flags.has(ConvergedFlags::NEXT_TYPED);
    let mut raw_alloc_non_rc_pre_iso = conv_flags.has(ConvergedFlags::RAW_ALLOC_NON_RC_PRE_ISO);
    let mut any_byte_retype_candidate = conv_flags.has(ConvergedFlags::ANY_BYTE_RETYPE_CANDIDATE);

    if !default_opt {
        raw_alloc_non_rc_pre_iso = reach.raw_alloc_reach.non_rc();
        any_byte_retype_candidate = reach.has(HeapReachFlags::ANY_BYTE_RETYPE_CANDIDATE);
    }
    let typed_heap_mode = if next_typed {
        TypedHeapMode::Unregistered
    } else if default_opt
        && eff_non_rc_raw_alloc
        && !byte_buf_retyped_on_tier_a
        && !byte_views.raw_byte_derefs()
    {
        TypedHeapMode::BlkRegistered
    } else {
        TypedHeapMode::Off
    };
    if debug_enabled() {
        log_partition_heap_summary(
            typed_heap_mode,
            &reach,
            conv_flags,
            native_rc_disqualified.exact_len(),
            byte_views,
            fat_str,
            string_provenance_observed,
        );
    }
    let effective_raw_alloc =
        RawAllocReach::from_flags(reach.raw_alloc_reach.any(), eff_non_rc_raw_alloc);
    let has_int_to_ptr = reach.effective_has_int_to_ptr();
    // Use pre-isolation `reach.raw_alloc_reach.non_rc()` matching monolithic `finalize_plan`.
    let base_world2_mode = World2Mode::compute(reach.world2_demand(default_allocator));
    if debug_enabled() {
        eprintln!("[heap.part.w2] world2_mode={base_world2_mode:?}");
    }
    let isolated_raw_alloc_needs_byte_slice_ref =
        reach.raw_alloc_reach.non_rc() && !eff_non_rc_raw_alloc && !byte_views.raw_byte_derefs();

    let task_cx = FinalizeTaskCx {
        facts,
        index,
        scratch,
        opts,
        reach,
        conv_flags,
        next_disq_vecs: &next_disq_vecs,
        native_rc_disqualified: &native_rc_disqualified,
        typed_heap_mode,
        effective_raw_alloc,
        byte_views,
        default_allocator,
        base_world2_mode,
        has_int_to_ptr,
        fat_str,
    };

    let run_task = |task_id: usize| -> FinalizeTaskOutput {
        match task_id {
            0 => {
                let (boxes, unboxed_box_types) = finalize_boxes_task(&task_cx);
                FinalizeTaskOutput::Boxes {
                    boxes,
                    unboxed_box_types,
                }
            }
            1 => {
                let solved = solve_addr_free_ref_params_dense(
                    facts,
                    index,
                    &scratch.reachable_jir_list,
                    &scratch.color,
                );
                let identity_free_array_params =
                    if opts.is_optimized() && !byte_views.raw_byte_derefs() {
                        solve_id_free_array_params_dense(facts, index, &scratch.reachable_jir_list)
                    } else {
                        BTreeMap::new()
                    };
                FinalizeTaskOutput::AddrFree {
                    solved,
                    identity_free_array_params,
                }
            }
            2 => FinalizeTaskOutput::PtrWorld(Box::new(finalize_ptr_world_task(&task_cx))),
            _ => {
                let (packed_arr_vec_types, smi_arr_vec_types, bare_arr_vec_types, reachable_jir) =
                    finalize_vec_plans_task(&task_cx);
                FinalizeTaskOutput::VecPlans {
                    packed_arr_vec_types,
                    smi_arr_vec_types,
                    bare_arr_vec_types,
                    reachable_jir,
                }
            }
        }
    };

    let task_ids = [0usize, 1, 2, 3];
    let outputs: Vec<FinalizeTaskOutput> =
        if crate::par::num_threads() > 1 && scratch.reachable_jir_list.len() >= 128 {
            crate::par::map(&task_ids, |&id| run_task(id))
        } else {
            task_ids.into_iter().map(run_task).collect()
        };
    assemble_partition_heap_solve_result(
        &task_cx,
        outputs,
        isolated_raw_alloc_needs_byte_slice_ref,
        raw_alloc_non_rc_pre_iso,
        any_byte_retype_candidate,
    )
}

struct FinalHeapPlanParts {
    typed_heap_mode: TypedHeapMode,
    world2_mode: World2Mode,
    plan_flags: HeapPlanFlags,
    effective_raw_alloc: RawAllocReach,
    boxes: crate::analysis::heap::boxes::FinalizedBoxes,
    packed_arr_vec_types: BTreeSet<TypeId>,
    smi_arr_vec_types: BTreeSet<TypeId>,
    bare_arr_vec_types: BTreeSet<TypeId>,
    unboxed_box_types: BTreeSet<TypeId>,
    identity_free_array_params: BTreeMap<JsName, u64>,
    addr_free_ref_params: AddrFreeRefParams,
    unsize_vtables: BTreeMap<(TypeId, Option<DefinitionId>), u8>,
    std_crate_ids: BTreeSet<u64>,
    vec_internally_accessed: TrackedSet<TypeId>,
    rc_retyped: TrackedSet<TypeId>,
    native_rc_plan: NativeRcPlan,
    intrusive_native_rc_types: BTreeSet<TypeId>,
    intrusive_native_rc_pointees: BTreeSet<TypeId>,
    noop_drop_dyn_principals: BTreeSet<DefinitionId>,
    noop_drop_dyn_tys: BTreeSet<TypeId>,
    isolated_raw_alloc_needs_byte_slice_ref: bool,
    ptr_world: PtrWorldPlan,
}

fn log_partition_heap_summary(
    typed_heap_mode: TypedHeapMode,
    reach: &HeapReachFlags,
    conv_flags: ConvergedFlags,
    rc_disq: usize,
    byte_views: ByteViewPlan,
    fat_str: bool,
    string_provenance_observed: bool,
) {
    eprintln!(
        "[heap.part] typed={} typed_mode={:?} nvec={} nstr={} nrc={} rc_disq={} raw_alloc={} non_rc_raw={} raw_non_rc_pre_iso={} retype_block={} needs_iso={} str_int={} vec_int={} str_into_bytes={} str_from_vec={} vec_from_raw={} bv_raw={} bv_elide_scalar={} fat_str={} str_prov_obs={}",
        conv_flags.has(ConvergedFlags::TYPED_HEAP_ENABLED),
        typed_heap_mode,
        conv_flags.has(ConvergedFlags::NEXT_VEC),
        conv_flags.has(ConvergedFlags::NEXT_STRING),
        conv_flags.has(ConvergedFlags::NEXT_NATIVE_RC),
        rc_disq,
        reach.raw_alloc_reach.any(),
        conv_flags.has(ConvergedFlags::EFF_NON_RC_RAW_ALLOC),
        conv_flags.has(ConvergedFlags::RAW_ALLOC_NON_RC_PRE_ISO),
        conv_flags.has(ConvergedFlags::BYTE_BUF_RETYPED_ON_TIER_A),
        conv_flags.has(ConvergedFlags::NEEDS_TIER_A_ISOLATION),
        reach.has(HeapReachFlags::STRING_INTERNALLY_ACCESSED),
        reach.has(HeapReachFlags::VEC_INTERNALLY_ACCESSED),
        reach.has(HeapReachFlags::NATIVE_STR_INTO_BYTES),
        reach.has(HeapReachFlags::NATIVE_STR_FROM_VEC),
        reach.has(HeapReachFlags::NATIVE_VEC_FROM_RAW_PARTS),
        byte_views.raw_byte_derefs(),
        byte_views.elide_scale_scalar(),
        fat_str,
        string_provenance_observed,
    );
}

fn build_final_heap_plan(parts: FinalHeapPlanParts) -> HeapPlan {
    let mut plan = HeapPlan {
        typed_heap_mode: parts.typed_heap_mode,
        world2_mode: parts.world2_mode,
        flags: parts.plan_flags,
        raw_alloc_reach: parts.effective_raw_alloc,
        boxed_defs: parts.boxes.boxed_defs,
        boxed_non_adt_keys: parts.boxes.boxed_non_adt_keys,
        raw_field_projected_defs: parts.boxes.raw_field_projected_defs,
        raw_field_projected_non_adt_keys: parts.boxes.raw_field_projected_non_adt_keys,
        slot_mutated_boxed_defs: parts.boxes.slot_mutated_boxed_defs,
        smi_u32_fields: BTreeSet::new(),
        split_i64_fields: BTreeSet::new(),
        packed_arr_vec_types: parts.packed_arr_vec_types,
        smi_arr_vec_types: parts.smi_arr_vec_types,
        bare_arr_vec_types: parts.bare_arr_vec_types,
        unboxed_box_types: parts.unboxed_box_types,
        identity_free_array_params: parts.identity_free_array_params,
        addr_free_ref_params: parts.addr_free_ref_params,
        unsize_vtables: parts.unsize_vtables,
        std_crate_ids: parts.std_crate_ids,
        observed_zst_fields: parts.boxes.observed_zst_fields,
        ext: None,
    };
    plan.set_ext(HeapPlanExt {
        vec_internally_accessed: parts.vec_internally_accessed,
        vec_from_raw_disqualified: TrackedSet::empty(),
        rc_retyped: parts.rc_retyped,
        boxed_array_elems: parts.boxes.boxed_array_elems,
        isolated_raw_alloc_needs_byte_slice_ref: parts.isolated_raw_alloc_needs_byte_slice_ref,
        ptr_world: Some(parts.ptr_world),
        native_rc: parts.native_rc_plan,
        intrusive_native_rc_types: parts.intrusive_native_rc_types,
        intrusive_native_rc_pointees: parts.intrusive_native_rc_pointees,
        noop_drop_dyn_principals: parts.noop_drop_dyn_principals,
        noop_drop_dyn_tys: parts.noop_drop_dyn_tys,
    });
    plan
}

/// Deterministically solves whole-program [`ByteViewPlan`] and [`HeapAnalysis`] from merged
/// per-partition [`PartitionHeapFacts`] using an explicit whole-table [`AllocatorProvider`].
///
/// Use this overload when the crate graph's allocator marker item (`__rust_no_alloc_shim_is_unstable`)
/// may live outside all reachable partitions.
pub fn solve_heap_and_byte_views_from_partition_facts_with_allocator(
    facts: &[&PartitionHeapFacts],
    allocator_provider: AllocatorProvider,
    opts: &Opts,
    fat_str: bool,
    string_provenance_observed: bool,
    native_bodies: &BTreeMap<JsName, NativeBody>,
    isolation_override: Option<(bool, bool)>,
) -> PartitionHeapSolveResult {
    let index = crate::profile::time("heap_solve.index", || {
        DenseHeapIndex::build(facts, native_bodies, opts)
    });
    let byte_views = crate::profile::time("heap_solve.bv", || solve_byte_views_from_index(&index));

    let default_allocator = allocator_provider == AllocatorProvider::Default;
    let default_opt = opts.is_optimized() && default_allocator;
    let mut typed_heap_enabled = default_opt;
    let mut skip_rc_alloc_slice = typed_heap_enabled;
    let mut skip_native_string =
        default_opt && (!fat_str || !string_provenance_observed) && native_string_env_enabled();
    let mut skip_native_vec = typed_heap_enabled && native_vec_env_enabled();
    let mut skip_native_rc = typed_heap_enabled && native_rc_env_enabled();
    let mut observed_tier_a_byte_retype = false;
    let mut needs_tier_a_isolation = false;
    let mut raw_alloc_non_rc_pre_iso = false;
    let mut any_byte_retype_candidate = false;

    let mut scratch = DenseReachScratch::new(index.items.len(), index.seeds.len());
    let mut disqualified_vecs: BTreeSet<TypeId> = BTreeSet::new();
    let mut disqualified_rcs: BTreeSet<TypeId> = BTreeSet::new();
    let mut retyped_rc_types: BTreeSet<TypeId> = BTreeSet::new();
    let mut first_iter = true;

    loop {
        if !first_iter {
            scratch.reset();
        }
        first_iter = false;

        let policy = InterceptedOpPolicy::baseline()
            .with_flag(InterceptedOpPolicy::TYPED_HEAP, typed_heap_enabled)
            .with_flag(InterceptedOpPolicy::RC_ALLOC_SLICE, skip_rc_alloc_slice)
            .with_flag(InterceptedOpPolicy::NATIVE_STRING, skip_native_string)
            .with_flag(InterceptedOpPolicy::NATIVE_VEC, skip_native_vec)
            .with_flag(InterceptedOpPolicy::NATIVE_RC, skip_native_rc)
            .with_flag(InterceptedOpPolicy::FAT_STR, fat_str)
            .with_flag(InterceptedOpPolicy::SKIP_FAST_STR_HOOKS, typed_heap_enabled);
        let reach = crate::profile::time("heap_solve.bfs", || {
            run_partition_heap_reachability_dense(
                facts,
                &index,
                policy,
                &disqualified_vecs,
                &disqualified_rcs,
                &retyped_rc_types,
                &mut scratch,
            )
        });

        let has_fallback_fn = reach.has(HeapReachFlags::HAS_FALLBACK_FN);
        let has_fallback_byte_retype = reach.has(HeapReachFlags::HAS_FALLBACK_BYTE_RETYPE);
        let reach_any_byte_retype_candidate = reach.has(HeapReachFlags::ANY_BYTE_RETYPE_CANDIDATE);
        let (eff_non_rc_raw_alloc, byte_buf_retyped_on_tier_a) = if typed_heap_enabled {
            raw_alloc_non_rc_pre_iso |= reach.raw_alloc_reach.non_rc();
            any_byte_retype_candidate |= reach_any_byte_retype_candidate;
            let (non_rc, retype) = match isolation_override {
                Some((iso_non_rc, iso_retype)) => (iso_non_rc, iso_retype),
                None => {
                    let raw_alloc_isolatable = reach.raw_alloc_reach.non_rc() && !has_fallback_fn;
                    let retype_isolatable =
                        reach_any_byte_retype_candidate && !has_fallback_byte_retype;
                    if default_opt && (raw_alloc_isolatable || retype_isolatable) {
                        needs_tier_a_isolation = true;
                    }
                    (
                        reach.raw_alloc_reach.non_rc(),
                        reach_any_byte_retype_candidate || has_fallback_byte_retype,
                    )
                }
            };
            observed_tier_a_byte_retype |= retype;
            (non_rc, retype)
        } else {
            (
                reach.raw_alloc_reach.non_rc(),
                observed_tier_a_byte_retype || has_fallback_byte_retype,
            )
        };

        let mut next_disq_vecs = disqualified_vecs.clone();
        let mut all_vecs_int =
            has_fallback_fn && reach.has(HeapReachFlags::VEC_INTERNALLY_ACCESSED);
        let mut unowned_vec_consumers = BTreeSet::new();
        let mut next_rc_retyped = retyped_rc_types.clone();
        for &idx in &scratch.reachable_jir_list {
            let item = &index.items[idx as usize];
            let part = facts[item.part_idx as usize];
            if !part.vec_int_types.is_empty() {
                if let Some((tys, all)) = part.vec_int_types.get(&item.local_idx) {
                    next_disq_vecs.extend(tys.iter().copied());
                    all_vecs_int |= *all;
                }
            }
            if !part.rc_retype_types.is_empty() {
                if let Some(tys) = part.rc_retype_types.get(&item.local_idx) {
                    next_rc_retyped.extend(tys.iter().copied());
                }
            }
            if !part.unowned_vec_consumers.is_empty() {
                if let Some(tys) = part.unowned_vec_consumers.get(&item.local_idx) {
                    unowned_vec_consumers.extend(tys.iter().copied());
                }
            }
        }
        if next_disq_vecs
            .iter()
            .any(|v| unowned_vec_consumers.contains(v))
        {
            all_vecs_int = true;
        }
        let all_rc_retyped = has_fallback_fn;

        let native_rc_disqualified = if skip_native_rc {
            solve_native_rc_disqualified_dense(
                facts,
                &index,
                &scratch.reachable_jir_list,
                &scratch.fallback_items_list,
                skip_native_vec,
                skip_native_string,
                &disqualified_vecs,
                fat_str,
            )
        } else {
            TrackedSet::empty()
        };
        let mut next_disq_rcs = disqualified_rcs.clone();
        if let Some(exact) = native_rc_disqualified.exact() {
            next_disq_rcs.extend(exact.iter().copied());
        }
        let all_rcs_disq = native_rc_disqualified.is_all() || has_fallback_fn;

        let next_typed = typed_heap_enabled && !eff_non_rc_raw_alloc && !byte_buf_retyped_on_tier_a;
        let next_rc_alloc_slice = next_typed && skip_rc_alloc_slice && !all_rc_retyped;
        let next_vec = next_typed && skip_native_vec && !all_vecs_int && !eff_non_rc_raw_alloc;
        let next_native_rc = next_typed && skip_native_rc && !all_rcs_disq;
        let next_string =
            skip_native_string && !reach.has(HeapReachFlags::STRING_INTERNALLY_ACCESSED);

        if next_typed == typed_heap_enabled
            && next_rc_alloc_slice == skip_rc_alloc_slice
            && next_string == skip_native_string
            && next_vec == skip_native_vec
            && next_native_rc == skip_native_rc
            && next_disq_vecs == disqualified_vecs
            && next_disq_rcs == disqualified_rcs
            && next_rc_retyped == retyped_rc_types
        {
            return crate::profile::time("heap_solve.finalize", || {
                finalize_partition_heap_solve(
                    FinalizePartitionInput {
                        facts,
                        index: &index,
                        scratch: &scratch,
                        opts,
                        byte_views,
                        default_allocator,
                        default_opt,
                        str_prov: PartitionStrProv {
                            fat_str,
                            observed: string_provenance_observed,
                        },
                    },
                    ReachFixpointConverged {
                        reach,
                        flags: ConvergedFlags::empty()
                            .with(ConvergedFlags::TYPED_HEAP_ENABLED, typed_heap_enabled)
                            .with(ConvergedFlags::EFF_NON_RC_RAW_ALLOC, eff_non_rc_raw_alloc)
                            .with(
                                ConvergedFlags::BYTE_BUF_RETYPED_ON_TIER_A,
                                byte_buf_retyped_on_tier_a,
                            )
                            .with(ConvergedFlags::NEXT_TYPED, next_typed)
                            .with(ConvergedFlags::NEXT_VEC, next_vec)
                            .with(ConvergedFlags::NEXT_STRING, next_string)
                            .with(ConvergedFlags::NEXT_NATIVE_RC, next_native_rc)
                            .with(ConvergedFlags::ALL_RC_RETYPED, all_rc_retyped)
                            .with(ConvergedFlags::HAS_FALLBACK_FN, has_fallback_fn)
                            .with(
                                ConvergedFlags::NEEDS_TIER_A_ISOLATION,
                                needs_tier_a_isolation,
                            )
                            .with(
                                ConvergedFlags::RAW_ALLOC_NON_RC_PRE_ISO,
                                raw_alloc_non_rc_pre_iso,
                            )
                            .with(
                                ConvergedFlags::ANY_BYTE_RETYPE_CANDIDATE,
                                any_byte_retype_candidate,
                            ),
                        next_disq_vecs,
                        native_rc_disqualified,
                    },
                )
            });
        }

        typed_heap_enabled = next_typed;
        skip_rc_alloc_slice = next_rc_alloc_slice;
        skip_native_string = next_string;
        skip_native_vec = next_vec;
        skip_native_rc = next_native_rc;
        disqualified_vecs = next_disq_vecs;
        disqualified_rcs = next_disq_rcs;
        retyped_rc_types = next_rc_retyped;
    }
}

fn record_cross_part_rc_hooks_dense(
    acc: &mut NativeRcAuditAcc,
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    fallback_items_list: &[u32],
    entry_by_handle: &BTreeMap<TypeId, RcFamilyEntry>,
) {
    // Catch cross-partition direct or address-taken references to `NativeRc*`/`NativeWeak*`
    // hook items recorded in `bv_direct_refs` (reachable JIR blocks) or `item_refs` (fallback
    // statics/vtables).
    let mut record_ref_hook = |part_idx: u32, r_str: u32| {
        let str_map = &index.part_str_maps[part_idx as usize];
        let target = str_map[r_str as usize] & TARGET_IDX_MASK;
        if target == TARGET_NONE {
            return;
        }
        let t_item = &index.items[target as usize];
        let Some(op) = t_item.fact.std_op else {
            return;
        };
        let needs_raw = std_op_needs_rc_raw_map(op);
        let obs_count = std_op_observes_rc_count(op);
        let disq_intrusive = std_op_disqualifies_intrusive_rc(op);
        let prod_raw = std_op_produces_rc_raw_ptr(op);
        if !needs_raw && !obs_count && !disq_intrusive && !prod_raw {
            return;
        }
        if let Some(hook) = facts[t_item.part_idx as usize]
            .item_rc_hooks
            .get(&t_item.local_idx)
        {
            match hook.target {
                PartRcHookTarget::Handle(h) => {
                    if needs_raw {
                        if hook.is_dyn_pointee {
                            acc.raw_map_handles.mark_all();
                        } else {
                            acc.raw_map_handles.insert(h);
                        }
                    }
                    if obs_count {
                        acc.count_observed_handles.insert(h);
                    }
                    if disq_intrusive {
                        acc.intrusive_disq_handles.insert(h);
                    }
                    if prod_raw {
                        if let Some(e) = entry_by_handle.get(&h) {
                            acc.intrusive_raw_ptr_pointees.insert(e.peeled_pointee_ty);
                        } else {
                            acc.intrusive_disq_handles.insert(h);
                        }
                    }
                }
                PartRcHookTarget::Pointee {
                    pointee_ty,
                    peeled_pointee_ty,
                    ..
                } => {
                    if needs_raw {
                        if hook.is_dyn_pointee {
                            acc.raw_map_handles.mark_all();
                        } else {
                            acc.raw_map_pointees.insert(pointee_ty);
                            acc.raw_map_pointees.insert(peeled_pointee_ty);
                        }
                    }
                    if obs_count {
                        acc.count_observed_pointees.insert(pointee_ty);
                        acc.count_observed_pointees.insert(peeled_pointee_ty);
                    }
                    if disq_intrusive {
                        acc.intrusive_disq_pointees.insert(peeled_pointee_ty);
                    }
                    if prod_raw {
                        acc.intrusive_raw_ptr_pointees.insert(peeled_pointee_ty);
                    }
                }
            }
        } else if op.is_native_rc_or_weak() {
            if needs_raw {
                acc.raw_map_handles.mark_all();
            }
            if obs_count {
                acc.count_observed_handles.mark_all();
            }
            if disq_intrusive || prod_raw {
                acc.intrusive_disq_all = true;
            }
        }
    };

    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        for &r_str in &item.fact.bv_direct_refs {
            record_ref_hook(item.part_idx, r_str);
        }
    }
    for &idx in fallback_items_list {
        let item = &index.items[idx as usize];
        for &r_str in &item.fact.item_refs {
            record_ref_hook(item.part_idx, r_str);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "dense NativeRc closure consumes reachability lists, container mode flags, and fat_str mode"
)]
fn solve_native_rc_disqualified_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    fallback_items_list: &[u32],
    skip_native_vec: bool,
    skip_native_string: bool,
    disqualified_vecs: &BTreeSet<TypeId>,
    fat_str: bool,
) -> TrackedSet<TypeId> {
    let mut acc = NativeRcAuditAcc::default();
    let mut active_tables: BTreeSet<(u32, u32)> = BTreeSet::new();

    for &idx in fallback_items_list {
        let item = &index.items[idx as usize];
        let part = facts[item.part_idx as usize];
        if let Some(&tbl_idx) = part.item_rc_table.get(&item.local_idx) {
            active_tables.insert((item.part_idx, tbl_idx));
        }
        if item.fact.has_flag(FLAG_FB_SATURATE_NATIVE_RC) {
            acc.mark_all();
            return TrackedSet::All;
        }
        if let Some(audit) = part.native_rc_audit.get(&item.local_idx) {
            if audit.all {
                acc.mark_all();
                return TrackedSet::All;
            }
            merge_part_native_rc_plan_audit(&mut acc, audit);
        }
    }

    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        let part = facts[item.part_idx as usize];
        if let Some(&tbl_idx) = part.item_rc_table.get(&item.local_idx) {
            active_tables.insert((item.part_idx, tbl_idx));
        }
        if let Some(audit) = part.native_rc_audit.get(&item.local_idx) {
            if audit.all {
                acc.mark_all();
                return TrackedSet::All;
            }
            merge_part_native_rc_plan_audit(&mut acc, audit);
            for &(vec_opt, rc_ty) in &audit.from_vec_deps {
                let vec_ok =
                    skip_native_vec && vec_opt.is_some_and(|vt| !disqualified_vecs.contains(&vt));
                if !vec_ok {
                    acc.disqualified_handles.insert(rc_ty);
                }
            }
            if !skip_native_string {
                for &rc_ty in &audit.from_string_deps {
                    acc.disqualified_handles.insert(rc_ty);
                }
            }
        }
    }

    let entries = active_tables
        .into_iter()
        .flat_map(|(part_idx, tbl_idx)| {
            facts[part_idx as usize].rc_tables[tbl_idx as usize]
                .iter()
                .copied()
        })
        .collect::<Vec<RcFamilyEntry>>();
    let mut entry_by_handle: BTreeMap<TypeId, RcFamilyEntry> = BTreeMap::new();
    for &entry in &entries {
        entry_by_handle.insert(entry.handle_ty, entry);
    }
    record_cross_part_rc_hooks_dense(
        &mut acc,
        facts,
        index,
        reachable_jir_list,
        fallback_items_list,
        &entry_by_handle,
    );
    close_disqualified_rcs_from_entries(&acc, entries, fat_str)
}

fn merge_part_native_rc_plan_audit(acc: &mut NativeRcAuditAcc, audit: &super::PartNativeRcAudit) {
    if audit.all {
        acc.mark_all();
        return;
    }
    acc.disqualified_handles
        .extend_exact(audit.handles.iter().copied());
    acc.disqualified_inners.extend(audit.inners.iter().copied());
    acc.equiv_edges.extend(audit.equiv_edges.iter().copied());
    if audit.raw_map_all {
        acc.raw_map_handles.mark_all();
    } else {
        acc.raw_map_handles
            .extend_exact(audit.raw_map_handles.iter().copied());
    }
    acc.raw_map_pointees
        .extend(audit.raw_map_pointees.iter().copied());
    acc.raw_ptr_cast_edges
        .extend(audit.raw_ptr_cast_edges.iter().copied());
    acc.raw_int_to_ptr_pointees
        .extend(audit.raw_int_to_ptr_pointees.iter().copied());
    if audit.count_obs_all {
        acc.count_observed_handles.mark_all();
    } else {
        acc.count_observed_handles
            .extend_exact(audit.count_obs_handles.iter().copied());
    }
    acc.count_observed_pointees
        .extend(audit.count_obs_pointees.iter().copied());
    acc.intrusive_disq_all |= audit.intrusive_disq_all;
    acc.intrusive_disq_handles
        .extend(audit.intrusive_disq_handles.iter().copied());
    acc.intrusive_disq_pointees
        .extend(audit.intrusive_disq_pointees.iter().copied());
    acc.intrusive_raw_ptr_pointees
        .extend(audit.intrusive_raw_ptr_pointees.iter().copied());
    acc.whole_struct_mutated_pointees
        .extend(audit.whole_struct_mutated_pointees.iter().copied());
    acc.non_zst_raw_ptr_cast_pointees
        .extend(audit.non_zst_raw_ptr_cast_pointees.iter().copied());
}

#[expect(
    clippy::too_many_arguments,
    reason = "dense NativeRc plan and intrusive solver consumes reachability lists, disqualified set, and mode flags"
)]
fn solve_native_rc_plan_and_intrusive_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    fallback_items_list: &[u32],
    disqualified_rcs: &TrackedSet<TypeId>,
    fat_str: bool,
    has_fallback_fn: bool,
    raw_byte_derefs: bool,
) -> (NativeRcPlan, BTreeSet<TypeId>, BTreeSet<TypeId>) {
    if has_fallback_fn {
        return (
            NativeRcPlan::conservative(),
            BTreeSet::new(),
            BTreeSet::new(),
        );
    }
    let mut acc = NativeRcAuditAcc::default();
    let mut active_tables: BTreeSet<(u32, u32)> = BTreeSet::new();

    for &idx in fallback_items_list {
        let item = &index.items[idx as usize];
        let part = facts[item.part_idx as usize];
        if let Some(&tbl_idx) = part.item_rc_table.get(&item.local_idx) {
            active_tables.insert((item.part_idx, tbl_idx));
        }
        if item.fact.has_flag(FLAG_FB_SATURATE_NATIVE_RC) {
            return (
                NativeRcPlan::conservative(),
                BTreeSet::new(),
                BTreeSet::new(),
            );
        }
        if let Some(audit) = part.native_rc_audit.get(&item.local_idx) {
            merge_part_native_rc_plan_audit(&mut acc, audit);
        }
    }

    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        let part = facts[item.part_idx as usize];
        if let Some(&tbl_idx) = part.item_rc_table.get(&item.local_idx) {
            active_tables.insert((item.part_idx, tbl_idx));
        }
        if let Some(audit) = part.native_rc_audit.get(&item.local_idx) {
            merge_part_native_rc_plan_audit(&mut acc, audit);
        }
    }

    let entries: Vec<RcFamilyEntry> = active_tables
        .into_iter()
        .flat_map(|(part_idx, tbl_idx)| {
            facts[part_idx as usize].rc_tables[tbl_idx as usize]
                .iter()
                .copied()
        })
        .collect();
    let mut entry_by_handle: BTreeMap<TypeId, RcFamilyEntry> = BTreeMap::new();
    for &entry in &entries {
        entry_by_handle.insert(entry.handle_ty, entry);
    }

    record_cross_part_rc_hooks_dense(
        &mut acc,
        facts,
        index,
        reachable_jir_list,
        fallback_items_list,
        &entry_by_handle,
    );

    let mut plan =
        close_native_rc_plan_from_entries(&acc, entries.iter().copied(), has_fallback_fn);
    plan.disqualified_pointees = super::super::native_rc::disqualified_rc_pointees_from_entries(
        disqualified_rcs,
        entries.iter().copied(),
    );
    let (intrusive_handles, intrusive_pointees) = close_intrusive_native_rc_from_entries(
        &acc,
        &entries,
        disqualified_rcs,
        &plan,
        fat_str,
        has_fallback_fn || raw_byte_derefs,
    );
    (plan, intrusive_handles, intrusive_pointees)
}

#[cfg(test)]
pub(super) fn solve_native_rc_plan_from_partition_facts(
    facts: &[&PartitionHeapFacts],
    opts: &Opts,
    fat_str: bool,
) -> NativeRcPlan {
    let empty_native = BTreeMap::new();
    let index = DenseHeapIndex::build(facts, &empty_native, opts);
    let mut scratch = DenseReachScratch::new(index.items.len(), index.seeds.len());
    let policy = InterceptedOpPolicy::baseline()
        .with_flag(InterceptedOpPolicy::TYPED_HEAP, true)
        .with_flag(InterceptedOpPolicy::NATIVE_STRING, !fat_str)
        .with_flag(InterceptedOpPolicy::NATIVE_VEC, true)
        .with_flag(InterceptedOpPolicy::NATIVE_RC, true)
        .with_flag(InterceptedOpPolicy::FAT_STR, fat_str)
        .with_flag(InterceptedOpPolicy::SKIP_FAST_STR_HOOKS, true);
    let empty_set = BTreeSet::new();
    let reach = run_partition_heap_reachability_dense(
        facts,
        &index,
        policy,
        &empty_set,
        &empty_set,
        &empty_set,
        &mut scratch,
    );
    solve_native_rc_plan_and_intrusive_dense(
        facts,
        &index,
        &scratch.reachable_jir_list,
        &scratch.fallback_items_list,
        &TrackedSet::empty(),
        fat_str,
        reach.has(HeapReachFlags::HAS_FALLBACK_FN),
        false,
    )
    .0
}

#[derive(Default)]
struct FastBoxedSet {
    boxed_defs: LookupSet<DefinitionId>,
    boxed_non_adt_keys: BTreeSet<NonAdtBoxKey>,
    boxed_array_elems: BTreeSet<NonAdtElemKey>,
    all_arrays_boxed: bool,
    all_non_adt_boxed: bool,
    all_adts_boxed: bool,
}

impl FastBoxedSet {
    fn merge_compact(&mut self, other: &CompactBoxedSet) {
        self.boxed_defs.extend(other.boxed_defs.iter().copied());
        if !other.boxed_non_adt_keys.is_empty() {
            self.boxed_non_adt_keys
                .extend(other.boxed_non_adt_keys.iter().cloned());
        }
        if !other.boxed_array_elems.is_empty() {
            self.boxed_array_elems
                .extend(other.boxed_array_elems.iter().copied());
        }
        self.all_arrays_boxed |= other.all_arrays_boxed;
        self.all_non_adt_boxed |= other.all_non_adt_boxed;
        self.all_adts_boxed |= other.all_adts_boxed;
    }

    fn merge_fast(&mut self, other: Self) {
        self.boxed_defs.extend_from_set(other.boxed_defs);
        if self.boxed_non_adt_keys.len() < other.boxed_non_adt_keys.len() {
            let old = std::mem::replace(&mut self.boxed_non_adt_keys, other.boxed_non_adt_keys);
            self.boxed_non_adt_keys.extend(old);
        } else {
            self.boxed_non_adt_keys.extend(other.boxed_non_adt_keys);
        }
        if self.boxed_array_elems.len() < other.boxed_array_elems.len() {
            let old = std::mem::replace(&mut self.boxed_array_elems, other.boxed_array_elems);
            self.boxed_array_elems.extend(old);
        } else {
            self.boxed_array_elems.extend(other.boxed_array_elems);
        }
        self.all_arrays_boxed |= other.all_arrays_boxed;
        self.all_non_adt_boxed |= other.all_non_adt_boxed;
        self.all_adts_boxed |= other.all_adts_boxed;
    }

    fn into_boxed_set(self) -> BoxedSet {
        BoxedSet {
            boxed_defs: self.boxed_defs.into_sorted_vec().into_iter().collect(),
            boxed_non_adt_keys: self.boxed_non_adt_keys,
            boxed_array_elems: self.boxed_array_elems,
            all_arrays_boxed: self.all_arrays_boxed,
            all_non_adt_boxed: self.all_non_adt_boxed,
            all_adts_boxed: self.all_adts_boxed,
        }
    }
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors BoxScanAcc's independent monotonic whole-program accumulator flags"
)]
#[derive(Default)]
struct FastBoxScanAcc {
    boxed: FastBoxedSet,
    copy_one_boxed: FastBoxedSet,
    tail_adts: FastBoxedSet,
    dyn_unsized: FastBoxedSet,
    dyn_unsized_zsts_all: bool,
    dyn_unsized_zsts: LookupSet<HashZstKey>,
    dyn_unsized_by_principal: LookupMap<TypeId, FastBoxedSet>,
    dyn_unsized_zsts_by_principal: LookupMap<TypeId, (bool, LookupSet<HashZstKey>)>,
    dyn_unref_principals: LookupSet<TypeId>,
    dyn_upcast_edges: LookupSet<(TypeId, TypeId)>,
    any_opaque_dyn_unref: bool,
    has_identity_only_raw_ptrs: bool,
    identity_map_key_ptrs: FastBoxedSet,
    identity_eq_ptrs: LookupSet<DefinitionId>,
    slot_mutated: FastBoxedSet,
    zst_erased_refs: LookupMap<HashZstKey, FastBoxedSet>,
    zst_ptr_edges: LookupSet<(HashZstKey, HashZstKey)>,
    observed_zst_ptrs: LookupSet<HashZstKey>,
    zst_field_containers: LookupMap<HashZstKey, FastBoxedSet>,
    ref_to_raw_zst_ptrs: LookupSet<HashZstKey>,
    field_slot_containers: LookupMap<HashFieldSlotKey, FastBoxedSet>,
    slot_ptr_edges: LookupSet<(HashFieldSlotKey, HashFieldSlotKey)>,
    slot_to_zst_edges: LookupSet<(HashFieldSlotKey, HashZstKey)>,
    observed_slot_ptrs: LookupSet<HashFieldSlotKey>,
    ref_to_raw_slot_ptrs: LookupSet<HashFieldSlotKey>,
    needs_weakmap_box: LookupSet<DefinitionId>,
    raw_field_projected: FastBoxedSet,
    has_prefix_or_field_raw_ptrs: bool,
    adt_inline_embeds_known: LookupMap<DefinitionId, LookupSet<DefinitionId>>,
    adt_inline_embeds_opaque: LookupSet<DefinitionId>,
}

impl FastBoxScanAcc {
    fn merge_compact(&mut self, other: &CompactBoxScanAcc) {
        self.boxed.merge_compact(&other.boxed);
        self.copy_one_boxed.merge_compact(&other.copy_one_boxed);
        self.tail_adts.merge_compact(&other.tail_adts);
        self.dyn_unsized.merge_compact(&other.dyn_unsized);
        match &other.dyn_unsized_zsts {
            CompactTrackedZsts::All => self.dyn_unsized_zsts_all = true,
            CompactTrackedZsts::Specific(v) if !self.dyn_unsized_zsts_all => {
                self.dyn_unsized_zsts
                    .extend(v.iter().map(|&z| HashZstKey(z)));
            }
            CompactTrackedZsts::Specific(_) => {}
        }
        for (p, v) in &other.dyn_unsized_by_principal {
            self.dyn_unsized_by_principal
                .entry(*p)
                .or_default()
                .merge_compact(v);
        }
        for (p, zsts) in &other.dyn_unsized_zsts_by_principal {
            let entry = self.dyn_unsized_zsts_by_principal.entry(*p).or_default();
            match zsts {
                CompactTrackedZsts::All => {
                    entry.0 = true;
                    entry.1.clear();
                }
                CompactTrackedZsts::Specific(v) if !entry.0 => {
                    entry.1.extend(v.iter().map(|&z| HashZstKey(z)));
                }
                CompactTrackedZsts::Specific(_) => {}
            }
        }
        self.dyn_unref_principals
            .extend(other.dyn_unref_principals.iter().copied());
        self.dyn_upcast_edges
            .extend(other.dyn_upcast_edges.iter().copied());
        self.any_opaque_dyn_unref |= other.any_opaque_dyn_unref;
        self.has_identity_only_raw_ptrs |= other.has_identity_only_raw_ptrs;
        self.identity_map_key_ptrs
            .merge_compact(&other.identity_map_key_ptrs);
        self.identity_eq_ptrs
            .extend(other.identity_eq_ptrs.iter().copied());
        self.slot_mutated.merge_compact(&other.slot_mutated);
        for (k, v) in &other.zst_erased_refs {
            self.zst_erased_refs
                .entry(HashZstKey(*k))
                .or_default()
                .merge_compact(v);
        }
        self.zst_ptr_edges.extend(
            other
                .zst_ptr_edges
                .iter()
                .map(|&(a, b)| (HashZstKey(a), HashZstKey(b))),
        );
        self.observed_zst_ptrs
            .extend(other.observed_zst_ptrs.iter().map(|&z| HashZstKey(z)));
        for (k, v) in &other.zst_field_containers {
            self.zst_field_containers
                .entry(HashZstKey(*k))
                .or_default()
                .merge_compact(v);
        }
        self.ref_to_raw_zst_ptrs
            .extend(other.ref_to_raw_zst_ptrs.iter().map(|&z| HashZstKey(z)));
        for (k, v) in &other.field_slot_containers {
            self.field_slot_containers
                .entry(HashFieldSlotKey(*k))
                .or_default()
                .merge_compact(v);
        }
        self.slot_ptr_edges.extend(
            other
                .slot_ptr_edges
                .iter()
                .map(|&(a, b)| (HashFieldSlotKey(a), HashFieldSlotKey(b))),
        );
        self.slot_to_zst_edges.extend(
            other
                .slot_to_zst_edges
                .iter()
                .map(|&(f, z)| (HashFieldSlotKey(f), HashZstKey(z))),
        );
        self.observed_slot_ptrs.extend(
            other
                .observed_slot_ptrs
                .iter()
                .map(|&f| HashFieldSlotKey(f)),
        );
        self.ref_to_raw_slot_ptrs.extend(
            other
                .ref_to_raw_slot_ptrs
                .iter()
                .map(|&f| HashFieldSlotKey(f)),
        );
        self.needs_weakmap_box
            .extend(other.needs_weakmap_box.iter().copied());
        self.raw_field_projected
            .merge_compact(&other.raw_field_projected);
        self.has_prefix_or_field_raw_ptrs |= other.has_prefix_or_field_raw_ptrs;
        for (def, embedded) in &other.adt_inline_embeds_known {
            self.adt_inline_embeds_known
                .entry(*def)
                .or_default()
                .extend(embedded.iter().copied());
        }
        self.adt_inline_embeds_opaque
            .extend(other.adt_inline_embeds_opaque.iter().copied());
    }

    fn merge_fast(&mut self, mut other: Self) {
        self.boxed.merge_fast(other.boxed);
        self.copy_one_boxed.merge_fast(other.copy_one_boxed);
        self.tail_adts.merge_fast(other.tail_adts);
        self.dyn_unsized.merge_fast(other.dyn_unsized);
        if other.dyn_unsized_zsts_all {
            self.dyn_unsized_zsts_all = true;
            self.dyn_unsized_zsts.clear();
        } else if !self.dyn_unsized_zsts_all {
            self.dyn_unsized_zsts
                .extend_from_set(other.dyn_unsized_zsts);
        }
        if self.dyn_unsized_by_principal.len() < other.dyn_unsized_by_principal.len() {
            std::mem::swap(
                &mut self.dyn_unsized_by_principal,
                &mut other.dyn_unsized_by_principal,
            );
        }
        self.dyn_unsized_by_principal.merge_from(
            other.dyn_unsized_by_principal,
            |existing, incoming| {
                existing.merge_fast(incoming);
            },
        );
        if self.dyn_unsized_zsts_by_principal.len() < other.dyn_unsized_zsts_by_principal.len() {
            std::mem::swap(
                &mut self.dyn_unsized_zsts_by_principal,
                &mut other.dyn_unsized_zsts_by_principal,
            );
        }
        self.dyn_unsized_zsts_by_principal.merge_from(
            other.dyn_unsized_zsts_by_principal,
            |existing, (in_all, in_set)| {
                if in_all {
                    existing.0 = true;
                    existing.1.clear();
                } else if !existing.0 {
                    existing.1.extend_from_set(in_set);
                }
            },
        );
        self.dyn_unref_principals
            .extend_from_set(other.dyn_unref_principals);
        self.dyn_upcast_edges
            .extend_from_set(other.dyn_upcast_edges);
        self.any_opaque_dyn_unref |= other.any_opaque_dyn_unref;
        self.has_identity_only_raw_ptrs |= other.has_identity_only_raw_ptrs;
        self.identity_map_key_ptrs
            .merge_fast(other.identity_map_key_ptrs);
        self.identity_eq_ptrs
            .extend_from_set(other.identity_eq_ptrs);
        self.slot_mutated.merge_fast(other.slot_mutated);
        if self.zst_erased_refs.len() < other.zst_erased_refs.len() {
            std::mem::swap(&mut self.zst_erased_refs, &mut other.zst_erased_refs);
        }
        self.zst_erased_refs
            .merge_from(other.zst_erased_refs, |existing, incoming| {
                existing.merge_fast(incoming);
            });
        self.zst_ptr_edges.extend_from_set(other.zst_ptr_edges);
        self.observed_zst_ptrs
            .extend_from_set(other.observed_zst_ptrs);
        if self.zst_field_containers.len() < other.zst_field_containers.len() {
            std::mem::swap(
                &mut self.zst_field_containers,
                &mut other.zst_field_containers,
            );
        }
        self.zst_field_containers
            .merge_from(other.zst_field_containers, |existing, incoming| {
                existing.merge_fast(incoming);
            });
        self.ref_to_raw_zst_ptrs
            .extend_from_set(other.ref_to_raw_zst_ptrs);
        if self.field_slot_containers.len() < other.field_slot_containers.len() {
            std::mem::swap(
                &mut self.field_slot_containers,
                &mut other.field_slot_containers,
            );
        }
        self.field_slot_containers
            .merge_from(other.field_slot_containers, |existing, incoming| {
                existing.merge_fast(incoming);
            });
        self.slot_ptr_edges.extend_from_set(other.slot_ptr_edges);
        self.slot_to_zst_edges
            .extend_from_set(other.slot_to_zst_edges);
        self.observed_slot_ptrs
            .extend_from_set(other.observed_slot_ptrs);
        self.ref_to_raw_slot_ptrs
            .extend_from_set(other.ref_to_raw_slot_ptrs);
        self.needs_weakmap_box
            .extend_from_set(other.needs_weakmap_box);
        self.raw_field_projected
            .merge_fast(other.raw_field_projected);
        self.has_prefix_or_field_raw_ptrs |= other.has_prefix_or_field_raw_ptrs;
        if self.adt_inline_embeds_known.len() < other.adt_inline_embeds_known.len() {
            std::mem::swap(
                &mut self.adt_inline_embeds_known,
                &mut other.adt_inline_embeds_known,
            );
        }
        self.adt_inline_embeds_known.merge_from(
            other.adt_inline_embeds_known,
            |existing, incoming| {
                existing.extend_from_set(incoming);
            },
        );
        self.adt_inline_embeds_opaque
            .extend_from_set(other.adt_inline_embeds_opaque);
    }

    fn into_box_scan_acc(self) -> BoxScanAcc {
        let dyn_unsized_zsts = if self.dyn_unsized_zsts_all {
            TrackedSet::All
        } else {
            TrackedSet::Exact(
                self.dyn_unsized_zsts
                    .into_sorted_vec()
                    .into_iter()
                    .map(|z| z.0)
                    .collect(),
            )
        };
        let dyn_unsized_zsts_by_principal = self
            .dyn_unsized_zsts_by_principal
            .into_sorted_vec()
            .into_iter()
            .map(|(p, (all, set))| {
                let tracked = if all {
                    TrackedSet::All
                } else {
                    TrackedSet::Exact(set.into_sorted_vec().into_iter().map(|z| z.0).collect())
                };
                (p, tracked)
            })
            .collect();
        BoxScanAcc {
            boxed: self.boxed.into_boxed_set(),
            copy_one_boxed: self.copy_one_boxed.into_boxed_set(),
            tail_adts: self.tail_adts.into_boxed_set(),
            dyn_unsized: self.dyn_unsized.into_boxed_set(),
            dyn_unsized_zsts,
            dyn_unsized_by_principal: self
                .dyn_unsized_by_principal
                .into_sorted_vec()
                .into_iter()
                .map(|(p, v)| (p, v.into_boxed_set()))
                .collect(),
            dyn_unsized_zsts_by_principal,
            dyn_unref_principals: self
                .dyn_unref_principals
                .into_sorted_vec()
                .into_iter()
                .collect(),
            dyn_upcast_edges: self
                .dyn_upcast_edges
                .into_sorted_vec()
                .into_iter()
                .collect(),
            any_opaque_dyn_unref: self.any_opaque_dyn_unref,
            has_identity_only_raw_ptrs: self.has_identity_only_raw_ptrs,
            identity_map_key_ptrs: self.identity_map_key_ptrs.into_boxed_set(),
            identity_eq_ptrs: self
                .identity_eq_ptrs
                .into_sorted_vec()
                .into_iter()
                .collect(),
            slot_mutated: self.slot_mutated.into_boxed_set(),
            zst_erased_refs: self
                .zst_erased_refs
                .into_sorted_vec()
                .into_iter()
                .map(|(k, v)| (k.0, v.into_boxed_set()))
                .collect(),
            zst_ptr_edges: self
                .zst_ptr_edges
                .into_sorted_vec()
                .into_iter()
                .map(|(a, b)| (a.0, b.0))
                .collect(),
            observed_zst_ptrs: self
                .observed_zst_ptrs
                .into_sorted_vec()
                .into_iter()
                .map(|z| z.0)
                .collect(),
            zst_field_containers: self
                .zst_field_containers
                .into_sorted_vec()
                .into_iter()
                .map(|(k, v)| (k.0, v.into_boxed_set()))
                .collect(),
            ref_to_raw_zst_ptrs: self
                .ref_to_raw_zst_ptrs
                .into_sorted_vec()
                .into_iter()
                .map(|z| z.0)
                .collect(),
            field_slot_containers: self
                .field_slot_containers
                .into_sorted_vec()
                .into_iter()
                .map(|(k, v)| (k.0, v.into_boxed_set()))
                .collect(),
            slot_ptr_edges: self
                .slot_ptr_edges
                .into_sorted_vec()
                .into_iter()
                .map(|(a, b)| (a.0, b.0))
                .collect(),
            slot_to_zst_edges: self
                .slot_to_zst_edges
                .into_sorted_vec()
                .into_iter()
                .map(|(f, z)| (f.0, z.0))
                .collect(),
            observed_slot_ptrs: self
                .observed_slot_ptrs
                .into_sorted_vec()
                .into_iter()
                .map(|f| f.0)
                .collect(),
            ref_to_raw_slot_ptrs: self
                .ref_to_raw_slot_ptrs
                .into_sorted_vec()
                .into_iter()
                .map(|f| f.0)
                .collect(),
            needs_weakmap_box: self
                .needs_weakmap_box
                .into_sorted_vec()
                .into_iter()
                .collect(),
            raw_field_projected: self.raw_field_projected.into_boxed_set(),
            has_prefix_or_field_raw_ptrs: self.has_prefix_or_field_raw_ptrs,
            adt_inline_embeds: super::super::boxes::AdtInlineEmbeds {
                known: self
                    .adt_inline_embeds_known
                    .into_sorted_vec()
                    .into_iter()
                    .map(|(d, s)| (d, s.into_btree_set()))
                    .collect(),
                opaque: self.adt_inline_embeds_opaque.into_btree_set(),
            },
        }
    }
}

#[inline]
fn dep_satisfied_dense(
    dep: PartFieldRefCallDep,
    str_map: &[u32],
    no_raw_no_ret: &[u64],
    no_raw_may_ret: &[u64],
) -> bool {
    if dep.arg_idx >= 64 {
        return false;
    }
    let target = str_map[dep.callee as usize] & TARGET_IDX_MASK;
    if target == TARGET_NONE {
        return false;
    }
    let bit = 1u64 << dep.arg_idx;
    let mask = if dep.needs_no_ret {
        no_raw_no_ret[target as usize]
    } else {
        no_raw_may_ret[target as usize]
    };
    (mask & bit) != 0
}

fn solve_param_summaries_dense(
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    params_of: impl Fn(&ItemHeapFact) -> &[PartFieldRefParamSummary],
) -> (Vec<u64>, Vec<u64>) {
    let n = index.items.len();
    let mut no_raw_no_ret: Vec<u64> = vec![0; n];
    let mut no_raw_may_ret: Vec<u64> = vec![0; n];
    let mut active_fns: Vec<u32> = Vec::new();

    for &idx in reachable_jir_list {
        let params = params_of(index.items[idx as usize].fact);
        if params.is_empty() {
            continue;
        }
        let mut init_may = 0u64;
        let mut init_no = 0u64;
        for p in params {
            if p.param_idx >= 64 {
                continue;
            }
            let bit = 1u64 << p.param_idx;
            init_may |= bit;
            if p.deps_no_ret.is_some() {
                init_no |= bit;
            }
        }
        if init_may != 0 || init_no != 0 {
            no_raw_may_ret[idx as usize] = init_may;
            no_raw_no_ret[idx as usize] = init_no;
            active_fns.push(idx);
        }
    }

    if active_fns.is_empty() {
        return (no_raw_no_ret, no_raw_may_ret);
    }

    loop {
        let mut changed = false;
        for &idx in &active_fns {
            let cur_may = no_raw_may_ret[idx as usize];
            let cur_no = no_raw_no_ret[idx as usize];
            if cur_may == 0 && cur_no == 0 {
                continue;
            }
            let item = &index.items[idx as usize];
            let str_map = &index.part_str_maps[item.part_idx as usize];
            let mut next_may = cur_may;
            let mut next_no = cur_no;
            for p in params_of(item.fact) {
                if p.param_idx >= 64 {
                    continue;
                }
                let bit = 1u64 << p.param_idx;
                if (cur_may & bit) != 0
                    && !p
                        .deps_may_ret
                        .iter()
                        .all(|&d| dep_satisfied_dense(d, str_map, &no_raw_no_ret, &no_raw_may_ret))
                {
                    next_may &= !bit;
                    next_no &= !bit;
                } else if (cur_no & bit) != 0
                    && !p.deps_no_ret.as_ref().is_some_and(|deps| {
                        deps.iter().all(|&d| {
                            dep_satisfied_dense(d, str_map, &no_raw_no_ret, &no_raw_may_ret)
                        })
                    })
                {
                    next_no &= !bit;
                }
            }
            if next_may != cur_may || next_no != cur_no {
                no_raw_may_ret[idx as usize] = next_may;
                no_raw_no_ret[idx as usize] = next_no;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    (no_raw_no_ret, no_raw_may_ret)
}

fn solve_safe_field_ref_params_dense(
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
) -> (Vec<u64>, Vec<u64>) {
    solve_param_summaries_dense(index, reachable_jir_list, |f| &f.field_ref_params)
}

fn solve_id_free_array_params_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
) -> BTreeMap<JsName, u64> {
    let n = index.items.len();
    let mut id_free: Vec<u64> = vec![0; n];
    let mut ret_ok: Vec<u64> = vec![0; n];
    let mut active_fns: Vec<u32> = Vec::new();

    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        let Some(params) = facts[item.part_idx as usize]
            .id_free_array_params
            .get(&item.local_idx)
        else {
            continue;
        };
        if params.is_empty() {
            continue;
        }
        let mut init_may = 0u64;
        let mut init_no = 0u64;
        for p in params {
            if p.param_idx >= 64 {
                continue;
            }
            let bit = 1u64 << p.param_idx;
            init_may |= bit;
            if p.deps_no_ret.is_some() {
                init_no |= bit;
            }
        }
        if init_may != 0 || init_no != 0 {
            ret_ok[idx as usize] = init_may;
            id_free[idx as usize] = init_no;
            active_fns.push(idx);
        }
    }

    if active_fns.is_empty() {
        return BTreeMap::new();
    }

    loop {
        let mut changed = false;
        for &idx in &active_fns {
            let cur_may = ret_ok[idx as usize];
            let cur_no = id_free[idx as usize];
            if cur_may == 0 && cur_no == 0 {
                continue;
            }
            let item = &index.items[idx as usize];
            let str_map = &index.part_str_maps[item.part_idx as usize];
            let params = &facts[item.part_idx as usize].id_free_array_params[&item.local_idx];
            let mut next_may = cur_may;
            let mut next_no = cur_no;
            for p in params {
                if p.param_idx >= 64 {
                    continue;
                }
                let bit = 1u64 << p.param_idx;
                if (cur_may & bit) != 0
                    && !p
                        .deps_may_ret
                        .iter()
                        .all(|&d| dep_satisfied_dense(d, str_map, &id_free, &ret_ok))
                {
                    next_may &= !bit;
                    next_no &= !bit;
                } else if (cur_no & bit) != 0
                    && !p.deps_no_ret.as_ref().is_some_and(|deps| {
                        deps.iter()
                            .all(|&d| dep_satisfied_dense(d, str_map, &id_free, &ret_ok))
                    })
                {
                    next_no &= !bit;
                }
            }
            if next_may != cur_may || next_no != cur_no {
                ret_ok[idx as usize] = next_may;
                id_free[idx as usize] = next_no;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut out = BTreeMap::new();
    for &idx in &active_fns {
        let mask = id_free[idx as usize];
        if mask != 0 {
            out.insert(index.items[idx as usize].name.clone(), mask);
        }
    }
    out
}

#[inline]
fn unsize_dep_satisfied_dense(
    dep: AddrFreeUnsizeDep,
    index: &DenseHeapIndex<'_>,
    vtable_bits: &[u8],
) -> bool {
    let bit = if dep.is_deep {
        UNSIZE_VTABLE_DEEP_BIT
    } else {
        UNSIZE_VTABLE_DIRECT_BIT
    };
    if let Some(&target) = index
        .addr_free_vtables
        .get(&(dep.concrete, Some(dep.principal)))
    {
        return target != TARGET_NONE && (vtable_bits[target as usize] & bit) != 0;
    }
    if dep.peeled != dep.concrete {
        if let Some(&target) = index
            .addr_free_vtables
            .get(&(dep.peeled, Some(dep.principal)))
        {
            return target != TARGET_NONE && (vtable_bits[target as usize] & bit) != 0;
        }
    }
    false
}

fn solve_addr_free_ref_params_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    color: &[u8],
) -> SolvedAddrFreeRefParams {
    let n = index.items.len();
    let mut no_addr_no_ret_vec: Vec<u64> = vec![0; n];
    let mut no_addr_may_ret_vec: Vec<u64> = vec![0; n];
    let mut vtable_bits_vec: Vec<u8> = vec![0; n];
    let mut active_fns: Vec<u32> = Vec::new();
    let mut active_vtables: Vec<((TypeId, Option<DefinitionId>), u32)> = Vec::new();

    for &idx in reachable_jir_list {
        let params = &index.items[idx as usize].fact.addr_free_ref_params;
        if params.is_empty() {
            continue;
        }
        let mut init_may = 0u64;
        let mut init_no = 0u64;
        for p in params {
            if p.param_idx >= 64 {
                continue;
            }
            let bit = 1u64 << p.param_idx;
            init_may |= bit;
            if p.deps_no_ret.is_some() && p.unsize_deps_no_ret.is_some() {
                init_no |= bit;
            }
        }
        if init_may != 0 || init_no != 0 {
            no_addr_may_ret_vec[idx as usize] = init_may;
            no_addr_no_ret_vec[idx as usize] = init_no;
            active_fns.push(idx);
        }
    }

    for (&key, &vidx) in index.addr_free_vtables.sorted_entries() {
        if vidx == TARGET_NONE || color[vidx as usize] == 0 {
            continue;
        }
        let params = &index.items[vidx as usize].fact.addr_free_ref_params;
        if params.is_empty() {
            continue;
        }
        let mut init = 0u8;
        for p in params {
            if p.param_idx == 0 && p.deps_no_ret.is_some() {
                init |= UNSIZE_VTABLE_DIRECT_BIT;
            } else if p.param_idx as usize == DEEP_PARAM0_SLOT && p.deps_no_ret.is_some() {
                init |= UNSIZE_VTABLE_DEEP_BIT;
            }
        }
        if init != 0 {
            vtable_bits_vec[vidx as usize] = init;
            active_vtables.push((key, vidx));
        }
    }

    if !active_fns.is_empty() || !active_vtables.is_empty() {
        loop {
            let mut changed = false;
            for &(_, vidx) in &active_vtables {
                let cur = vtable_bits_vec[vidx as usize];
                if cur == 0 {
                    continue;
                }
                let item = &index.items[vidx as usize];
                let str_map = &index.part_str_maps[item.part_idx as usize];
                let mut next = cur;
                for p in &item.fact.addr_free_ref_params {
                    let bit = if p.param_idx == 0 {
                        UNSIZE_VTABLE_DIRECT_BIT
                    } else if p.param_idx as usize == DEEP_PARAM0_SLOT {
                        UNSIZE_VTABLE_DEEP_BIT
                    } else {
                        continue;
                    };
                    if (cur & bit) != 0
                        && !p.deps_no_ret.as_ref().is_some_and(|deps| {
                            deps.iter().all(|&d| {
                                dep_satisfied_dense(
                                    d,
                                    str_map,
                                    &no_addr_no_ret_vec,
                                    &no_addr_may_ret_vec,
                                )
                            })
                        })
                    {
                        next &= !bit;
                    }
                }
                if next != cur {
                    vtable_bits_vec[vidx as usize] = next;
                    changed = true;
                }
            }
            for &idx in &active_fns {
                let cur_may = no_addr_may_ret_vec[idx as usize];
                let cur_no = no_addr_no_ret_vec[idx as usize];
                if cur_may == 0 && cur_no == 0 {
                    continue;
                }
                let item = &index.items[idx as usize];
                let str_map = &index.part_str_maps[item.part_idx as usize];
                let mut next_may = cur_may;
                let mut next_no = cur_no;
                for p in &item.fact.addr_free_ref_params {
                    if p.param_idx >= 64 {
                        continue;
                    }
                    let bit = 1u64 << p.param_idx;
                    let may_ok = p.deps_may_ret.iter().all(|&d| {
                        dep_satisfied_dense(d, str_map, &no_addr_no_ret_vec, &no_addr_may_ret_vec)
                    }) && p
                        .unsize_deps_may_ret
                        .iter()
                        .all(|&u| unsize_dep_satisfied_dense(u, index, &vtable_bits_vec));
                    if (cur_may & bit) != 0 && !may_ok {
                        next_may &= !bit;
                        next_no &= !bit;
                    } else if (cur_no & bit) != 0 {
                        let no_ok = p.deps_no_ret.as_ref().is_some_and(|deps| {
                            deps.iter().all(|&d| {
                                dep_satisfied_dense(
                                    d,
                                    str_map,
                                    &no_addr_no_ret_vec,
                                    &no_addr_may_ret_vec,
                                )
                            })
                        }) && p.unsize_deps_no_ret.as_ref().is_some_and(|us| {
                            us.iter()
                                .all(|&u| unsize_dep_satisfied_dense(u, index, &vtable_bits_vec))
                        });
                        if !no_ok {
                            next_no &= !bit;
                        }
                    }
                }
                if next_may != cur_may || next_no != cur_no {
                    no_addr_may_ret_vec[idx as usize] = next_may;
                    no_addr_no_ret_vec[idx as usize] = next_no;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    let mut no_addr_no_ret = BTreeMap::new();
    let mut no_addr_may_ret = BTreeMap::new();
    for &idx in reachable_jir_list {
        let no_mask = no_addr_no_ret_vec[idx as usize];
        let may_mask = no_addr_may_ret_vec[idx as usize];
        if no_mask != 0 || may_mask != 0 {
            let name = index.items[idx as usize].name;
            if no_mask != 0 {
                no_addr_no_ret.insert(name.clone(), no_mask);
            }
            if may_mask != 0 {
                no_addr_may_ret.insert(name.clone(), may_mask);
            }
        }
    }
    let mut unsize_vtables = BTreeMap::new();
    for &(key, vidx) in &active_vtables {
        let bits = vtable_bits_vec[vidx as usize];
        if bits != 0 {
            unsize_vtables.insert(key, bits);
        }
    }

    let mut merged_std_crate_ids: BTreeSet<u64> = BTreeSet::new();
    for fact in facts {
        merged_std_crate_ids.extend(fact.std_crate_ids.iter().copied());
    }

    let (offset0_only_read, offset0_only_rw) =
        solve_offset0_only_params_dense(facts, index, reachable_jir_list);

    let result = SolvedAddrFreeRefParams {
        params: crate::analysis::heap::addr_free::AddrFreeRefParams {
            no_addr_no_ret,
            no_addr_may_ret,
        },
        unsize_vtables,
        offset0_only_read,
        offset0_only_rw,
        std_crate_ids: merged_std_crate_ids.clone(),
    };

    if cfg!(debug_assertions) && reachable_jir_list.len() <= 16 {
        debug_verify_addr_free_ref_params_dense(
            facts,
            index,
            reachable_jir_list,
            &active_vtables,
            merged_std_crate_ids,
            &result,
        );
    }

    result
}

fn debug_verify_addr_free_ref_params_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    active_vtables: &[(UnsizeVtableKey, u32)],
    merged_std_crate_ids: BTreeSet<u64>,
    result: &SolvedAddrFreeRefParams,
) {
    let materialize_params = |item: &IndexedItem<'_>| -> Vec<AddrFreeParamSummary> {
        let pool = &facts[item.part_idx as usize].str_pool;
        let to_dep = |d: PartFieldRefCallDep| FieldRefCallDep {
            callee: pool[d.callee as usize].clone(),
            arg_idx: d.arg_idx,
            needs_no_ret: d.needs_no_ret,
        };
        item.fact
            .addr_free_ref_params
            .iter()
            .map(|p| AddrFreeParamSummary {
                param_idx: p.param_idx,
                deps_may_ret: p.deps_may_ret.iter().copied().map(to_dep).collect(),
                deps_no_ret: p
                    .deps_no_ret
                    .as_ref()
                    .map(|ds| ds.iter().copied().map(to_dep).collect()),
                unsize_deps_may_ret: p.unsize_deps_may_ret.clone(),
                unsize_deps_no_ret: p.unsize_deps_no_ret.clone(),
            })
            .collect()
    };
    let mut owned_summaries: Vec<(&JsName, Vec<AddrFreeParamSummary>)> = Vec::new();
    let mut owned_off0: Vec<(&JsName, Vec<Offset0ParamSummary>)> = Vec::new();
    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        if !item.fact.addr_free_ref_params.is_empty() {
            owned_summaries.push((item.name, materialize_params(item)));
        }
        if let Some(ps) = facts[item.part_idx as usize]
            .offset0_only_params
            .get(&item.local_idx)
        {
            let pool = &facts[item.part_idx as usize].str_pool;
            let mat = ps
                .iter()
                .map(|p| Offset0ParamSummary {
                    param_idx: p.param_idx,
                    writes: p.writes,
                    deps: p
                        .deps
                        .iter()
                        .map(|&(c, a)| Offset0CallDep {
                            callee: pool[c as usize].clone(),
                            arg_idx: a,
                        })
                        .collect(),
                })
                .collect();
            owned_off0.push((item.name, mat));
        }
    }
    let mut owned_vtables: Vec<(UnsizeVtableKey, Vec<AddrFreeParamSummary>)> = Vec::new();
    for &(key, vidx) in active_vtables {
        let item = &index.items[vidx as usize];
        owned_vtables.push((key, materialize_params(item)));
    }
    let mut solved_ref = solve_addr_free_ref_params_from_summaries_with_vtables(
        owned_summaries.iter().map(|(n, ps)| (*n, ps.as_slice())),
        owned_vtables.iter().map(|(k, ps)| (*k, ps.as_slice())),
    );
    let (ref_r, ref_rw) = solve_offset0_only_params_from_summaries(
        owned_off0.iter().map(|(n, ps)| (*n, ps.as_slice())),
    );
    solved_ref.offset0_only_read = ref_r;
    solved_ref.offset0_only_rw = ref_rw;
    solved_ref.std_crate_ids = merged_std_crate_ids;
    debug_assert_eq!(
        result, &solved_ref,
        "invariant: dense AddrFreeRefParams solve must match reference addr_free.rs solver"
    );
}

fn solve_offset0_only_params_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
) -> (BTreeMap<JsName, u64>, BTreeMap<JsName, u64>) {
    let n = index.items.len();
    let mut off0_read_vec: Vec<u64> = vec![0; n];
    let mut off0_rw_vec: Vec<u64> = vec![0; n];
    let mut active_off0: Vec<(u32, &[super::PartOffset0ParamSummary])> = Vec::new();
    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        let part = facts[item.part_idx as usize];
        if part.offset0_only_params.is_empty() {
            continue;
        }
        let Some(params) = part.offset0_only_params.get(&item.local_idx) else {
            continue;
        };
        let mut init_read = 0u64;
        let mut init_rw = 0u64;
        for p in params {
            if p.param_idx >= 64 {
                continue;
            }
            let bit = 1u64 << p.param_idx;
            init_rw |= bit;
            if !p.writes {
                init_read |= bit;
            }
        }
        if init_rw != 0 {
            off0_rw_vec[idx as usize] = init_rw;
            off0_read_vec[idx as usize] = init_read;
            active_off0.push((idx, params.as_slice()));
        }
    }
    if !active_off0.is_empty() {
        loop {
            let mut changed = false;
            for &(idx, params) in &active_off0 {
                let cur_rw = off0_rw_vec[idx as usize];
                let cur_read = off0_read_vec[idx as usize];
                if cur_rw == 0 {
                    continue;
                }
                let item = &index.items[idx as usize];
                let str_map = &index.part_str_maps[item.part_idx as usize];
                let mut next_rw = cur_rw;
                let mut next_read = cur_read;
                for p in params {
                    if p.param_idx >= 64 {
                        continue;
                    }
                    let bit = 1u64 << p.param_idx;
                    if (cur_rw & bit) == 0 {
                        continue;
                    }
                    let rw_ok = p.deps.iter().all(|&(callee_str, arg_idx)| {
                        if arg_idx >= 64 {
                            return false;
                        }
                        let target = str_map[callee_str as usize] & TARGET_IDX_MASK;
                        target != TARGET_NONE
                            && (off0_rw_vec[target as usize] & (1u64 << arg_idx)) != 0
                    });
                    if !rw_ok {
                        next_rw &= !bit;
                        next_read &= !bit;
                    } else if (cur_read & bit) != 0 {
                        let read_ok = p.deps.iter().all(|&(callee_str, arg_idx)| {
                            if arg_idx >= 64 {
                                return false;
                            }
                            let target = str_map[callee_str as usize] & TARGET_IDX_MASK;
                            target != TARGET_NONE
                                && (off0_read_vec[target as usize] & (1u64 << arg_idx)) != 0
                        });
                        if !read_ok {
                            next_read &= !bit;
                        }
                    }
                }
                if next_rw != cur_rw || next_read != cur_read {
                    off0_rw_vec[idx as usize] = next_rw;
                    off0_read_vec[idx as usize] = next_read;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
    let mut offset0_only_read = BTreeMap::new();
    let mut offset0_only_rw = BTreeMap::new();
    for &(idx, _) in &active_off0 {
        let r_mask = off0_read_vec[idx as usize];
        let rw_mask = off0_rw_vec[idx as usize];
        if r_mask != 0 || rw_mask != 0 {
            let name = index.items[idx as usize].name;
            if r_mask != 0 {
                offset0_only_read.insert(name.clone(), r_mask);
            }
            if rw_mask != 0 {
                offset0_only_rw.insert(name.clone(), rw_mask);
            }
        }
    }
    (offset0_only_read, offset0_only_rw)
}

fn accumulate_box_acc_slice(
    index: &DenseHeapIndex<'_>,
    indices: &[u32],
    no_raw_no_ret: &[u64],
    no_raw_may_ret: &[u64],
) -> FastBoxScanAcc {
    let mut fast_acc = FastBoxScanAcc::default();
    for &idx in indices {
        let item = &index.items[idx as usize];
        let fact = item.fact;
        if let Some(acc) = fact.box_acc.as_deref() {
            fast_acc.merge_compact(acc);
        }
        if !fact.pending_field_slot_borrows.is_empty() {
            let str_map = &index.part_str_maps[item.part_idx as usize];
            for borrow in &fact.pending_field_slot_borrows {
                if !borrow
                    .deps
                    .iter()
                    .all(|&d| dep_satisfied_dense(d, str_map, no_raw_no_ret, no_raw_may_ret))
                {
                    fast_acc
                        .field_slot_containers
                        .entry(HashFieldSlotKey(borrow.key))
                        .or_default()
                        .merge_compact(&borrow.containers);
                }
            }
        }
    }
    fast_acc
}

fn aggregate_box_acc_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    has_fallback_boxes: bool,
) -> BoxScanAcc {
    let mut fast_acc = if reachable_jir_list.is_empty() {
        FastBoxScanAcc::default()
    } else {
        let (no_raw_no_ret, no_raw_may_ret) =
            solve_safe_field_ref_params_dense(index, reachable_jir_list);
        let threads = crate::par::num_threads();
        if threads > 1 && reachable_jir_list.len() >= 256 {
            let chunk_size = (reachable_jir_list.len() / (threads * 2)).clamp(128, 512);
            let chunks: Vec<&[u32]> = reachable_jir_list.chunks(chunk_size).collect();
            let partials = crate::par::map(&chunks, |chunk| {
                accumulate_box_acc_slice(index, chunk, &no_raw_no_ret, &no_raw_may_ret)
            });
            reduce_parallel(partials, |mut a, b| {
                a.merge_fast(b);
                a
            })
            .unwrap_or_default()
        } else {
            accumulate_box_acc_slice(index, reachable_jir_list, &no_raw_no_ret, &no_raw_may_ret)
        }
    };
    if has_fallback_boxes {
        fast_acc.boxed.all_adts_boxed = true;
        fast_acc.boxed.all_non_adt_boxed = true;
    }
    let box_acc = fast_acc.into_box_scan_acc();

    // Debug-build differential cross-check on small graphs against the canonical `boxes.rs`
    // reference helpers (compiled out in release builds; zero cost on large graphs).
    if cfg!(debug_assertions) && reachable_jir_list.len() <= 16 {
        let mut owned_summaries: Vec<(&JsName, Vec<FieldRefParamSummary>)> = Vec::new();
        for &idx in reachable_jir_list {
            let item = &index.items[idx as usize];
            if item.fact.field_ref_params.is_empty() {
                continue;
            }
            let pool = &facts[item.part_idx as usize].str_pool;
            let to_dep = |d: PartFieldRefCallDep| FieldRefCallDep {
                callee: pool[d.callee as usize].clone(),
                arg_idx: d.arg_idx,
                needs_no_ret: d.needs_no_ret,
            };
            let params = item
                .fact
                .field_ref_params
                .iter()
                .map(|p| FieldRefParamSummary {
                    param_idx: p.param_idx,
                    deps_may_ret: p.deps_may_ret.iter().copied().map(to_dep).collect(),
                    deps_no_ret: p
                        .deps_no_ret
                        .as_ref()
                        .map(|ds| ds.iter().copied().map(to_dep).collect()),
                })
                .collect();
            owned_summaries.push((item.name, params));
        }
        let ref_safe = solve_safe_field_ref_params_from_summaries(
            owned_summaries.iter().map(|(n, ps)| (*n, ps.as_slice())),
        );
        let mut ref_acc = BoxScanAcc::default();
        if has_fallback_boxes {
            ref_acc.mark_all_boxed();
        }
        for &idx in reachable_jir_list {
            let item = &index.items[idx as usize];
            let pool = &facts[item.part_idx as usize].str_pool;
            if let Some(acc) = item.fact.box_acc.as_deref() {
                let full = acc.to_box_acc();
                ref_acc.merge_ref(&full);
            }
            if !item.fact.pending_field_slot_borrows.is_empty() {
                let pending: Vec<PendingFieldSlotBorrow> = item
                    .fact
                    .pending_field_slot_borrows
                    .iter()
                    .map(|b| PendingFieldSlotBorrow {
                        key: b.key,
                        containers: b.containers.to_boxed_set(),
                        deps: b
                            .deps
                            .iter()
                            .map(|&d| FieldRefCallDep {
                                callee: pool[d.callee as usize].clone(),
                                arg_idx: d.arg_idx,
                                needs_no_ret: d.needs_no_ret,
                            })
                            .collect(),
                    })
                    .collect();
                apply_pending_field_slot_borrows(&pending, &ref_safe, &mut ref_acc);
            }
        }
        debug_assert_eq!(
            box_acc, ref_acc,
            "invariant: dense BoxScanAcc aggregation must match reference boxes.rs solver"
        );
    }

    box_acc
}

fn solve_packed_arr_vec_types_dense(
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    fallback_items_list: &[u32],
) -> BTreeSet<TypeId> {
    let mut disq: LookupSet<TypeId> = LookupSet::new();
    for &idx in fallback_items_list {
        let fact = index.items[idx as usize].fact;
        if fact.kind == ItemKind::Fn {
            return BTreeSet::new();
        }
        if fact.kind == ItemKind::Static {
            if fact.has_flag(FLAG_FB_SATURATE_PACKED_ARR) {
                return BTreeSet::new();
            }
            disq.extend(fact.packed_arr_disqualified.iter().copied());
        }
    }
    let mut cands: LookupSet<TypeId> = LookupSet::new();
    for &idx in reachable_jir_list {
        let fact = index.items[idx as usize].fact;
        cands.extend(fact.packed_arr_candidates.iter().copied());
        disq.extend(fact.packed_arr_disqualified.iter().copied());
    }
    cands
        .into_sorted_vec()
        .into_iter()
        .filter(|ty| !disq.contains(ty))
        .collect()
}

fn solve_smi_arr_vec_types_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    fallback_items_list: &[u32],
) -> BTreeSet<TypeId> {
    let mut disq: LookupSet<TypeId> = LookupSet::new();
    for &idx in fallback_items_list {
        let item = &index.items[idx as usize];
        let fact = item.fact;
        if fact.kind == ItemKind::Fn {
            return BTreeSet::new();
        }
        if fact.kind == ItemKind::Static {
            if fact.has_flag(FLAG_FB_SATURATE_PACKED_ARR) {
                return BTreeSet::new();
            }
            if let Some(tys) = facts[item.part_idx as usize]
                .smi_arr_disqualified
                .get(&item.local_idx)
            {
                disq.extend(tys.iter().copied());
            }
        }
    }
    let mut adt_contained: LookupSet<TypeId> = LookupSet::new();
    let mut cloned: LookupSet<TypeId> = LookupSet::new();
    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        let pf = facts[item.part_idx as usize];
        if !pf.smi_arr_adt_contained.is_empty() {
            if let Some(tys) = pf.smi_arr_adt_contained.get(&item.local_idx) {
                adt_contained.extend(tys.iter().copied());
            }
        }
        if !pf.smi_arr_cloned.is_empty() {
            if let Some(tys) = pf.smi_arr_cloned.get(&item.local_idx) {
                cloned.extend(tys.iter().copied());
            }
        }
        if !pf.smi_arr_disqualified.is_empty() {
            if let Some(tys) = pf.smi_arr_disqualified.get(&item.local_idx) {
                disq.extend(tys.iter().copied());
            }
        }
    }
    adt_contained
        .into_sorted_vec()
        .into_iter()
        .filter(|ty| cloned.contains(ty) && !disq.contains(ty))
        .collect()
}

fn solve_bare_arr_vec_types_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    fallback_items_list: &[u32],
    packed_arr_vec_types: &BTreeSet<TypeId>,
    smi_arr_vec_types: &BTreeSet<TypeId>,
) -> BTreeSet<TypeId> {
    if packed_arr_vec_types.is_empty() && smi_arr_vec_types.is_empty() {
        return BTreeSet::new();
    }
    let mut disq: LookupSet<TypeId> = LookupSet::new();
    for &idx in fallback_items_list {
        let item = &index.items[idx as usize];
        let fact = item.fact;
        if fact.kind == ItemKind::Fn {
            return BTreeSet::new();
        }
        if fact.kind == ItemKind::Static && fact.has_flag(FLAG_FB_SATURATE_PACKED_ARR) {
            return BTreeSet::new();
        }
        if let Some(tys) = facts[item.part_idx as usize]
            .bare_arr_disqualified
            .get(&item.local_idx)
        {
            disq.extend(tys.iter().copied());
        }
    }
    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        let _ = item.fact.has_flag(FLAG_HAS_REACT_MEMO_ANCHOR);
        let pf = facts[item.part_idx as usize];
        if !pf.bare_arr_disqualified.is_empty() {
            if let Some(tys) = pf.bare_arr_disqualified.get(&item.local_idx) {
                disq.extend(tys.iter().copied());
            }
        }
    }
    packed_arr_vec_types
        .iter()
        .chain(smi_arr_vec_types.iter())
        .copied()
        .filter(|ty| !disq.contains(ty))
        .collect()
}

fn solve_unboxed_box_types_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    fallback_items_list: &[u32],
    boxes: &FinalizedBoxes,
) -> BTreeSet<TypeId> {
    if boxes.boxed_defs.is_all() {
        return BTreeSet::new();
    }
    let mut disq = TrackedSet::empty();
    for &idx in fallback_items_list {
        let item = &index.items[idx as usize];
        let fact = item.fact;
        if fact.has_flag(FLAG_FB_SATURATE_UNBOXED_BOX) {
            return BTreeSet::new();
        }
        if let Some(tys) = facts[item.part_idx as usize]
            .unboxed_box_disqualified
            .get(&item.local_idx)
        {
            disq.extend_exact(tys.iter().copied());
        }
    }
    let mut cands = BTreeMap::new();
    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        let pf = facts[item.part_idx as usize];
        if !pf.unboxed_box_candidates.is_empty() {
            if let Some(entries) = pf.unboxed_box_candidates.get(&item.local_idx) {
                for (box_ty, meta) in entries {
                    cands.entry(*box_ty).or_insert_with(|| meta.clone());
                }
            }
        }
        if !pf.unboxed_box_disqualified.is_empty() {
            if let Some(tys) = pf.unboxed_box_disqualified.get(&item.local_idx) {
                disq.extend_exact(tys.iter().copied());
            }
        }
    }
    super::super::unboxed_box::solve_unboxed_box_types(
        &cands,
        &disq,
        &boxes.boxed_defs,
        &boxes.raw_field_projected_defs,
        &boxes.slot_mutated_boxed_defs,
    )
}

fn solve_noop_drop_dyn_principals_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    fallback_items_list: &[u32],
    env: &DynDropSolveEnv<'_>,
) -> (BTreeSet<DefinitionId>, BTreeSet<TypeId>) {
    if env.has_fallback_fn {
        return (BTreeSet::new(), BTreeSet::new());
    }
    let mut func_facts: Vec<&DynDropFuncFacts> = Vec::new();
    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        if let Some(ff) = facts[item.part_idx as usize]
            .dyn_drop_funcs
            .get(&item.local_idx)
        {
            func_facts.push(ff);
        }
    }
    let mut owned_vtables: Vec<(&JsName, DynDropVtableFact<&JsName>)> = Vec::new();
    for &idx in fallback_items_list {
        let item = &index.items[idx as usize];
        let pf = facts[item.part_idx as usize];
        match item.fact.kind {
            ItemKind::Fn => return (BTreeSet::new(), BTreeSet::new()),
            ItemKind::Static => {
                if let Some(ff) = pf.dyn_drop_funcs.get(&item.local_idx) {
                    func_facts.push(ff);
                }
            }
            ItemKind::Vtable => {
                let resolved = match pf.dyn_drop_vtables.get(&item.local_idx) {
                    Some(vt) => DynDropVtableFact {
                        concrete: vt.concrete,
                        trait_ref: vt.trait_ref,
                        opaque: vt.opaque,
                        drop_deps: vt.drop_deps.clone(),
                        super_vtables: vt
                            .super_vtables
                            .iter()
                            .map(|&s| &pf.str_pool[s as usize])
                            .collect(),
                    },
                    None => DynDropVtableFact {
                        concrete: None,
                        trait_ref: None,
                        opaque: true,
                        drop_deps: VtableDropDeps {
                            always_needs_drop: true,
                            ..VtableDropDeps::default()
                        },
                        super_vtables: Vec::new(),
                    },
                };
                owned_vtables.push((item.name, resolved));
            }
            ItemKind::Alloc | ItemKind::Const | ItemKind::Import => {}
        }
    }
    let vtable_refs: Vec<(&JsName, &DynDropVtableFact<&JsName>)> =
        owned_vtables.iter().map(|(n, vt)| (*n, vt)).collect();
    solve_noop_drop_dyn_principals(env, &func_facts, &vtable_refs)
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "finalized partition heap-mode flags passed into dyn-drop solver"
)]
struct DynDropPartitionFlags {
    has_fallback_fn: bool,
    native_string_enabled: bool,
    native_vec_enabled: bool,
    unregistered_box_enabled: bool,
    native_rc_enabled: bool,
    fat_str: bool,
}

fn solve_noop_drop_dyn_principals_for_partition(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    scratch: &DenseReachScratch,
    flags: &DynDropPartitionFlags,
    vec_internally_accessed: &TrackedSet<TypeId>,
    rc_retyped: &TrackedSet<TypeId>,
    native_rc_plan: &NativeRcPlan,
) -> (BTreeSet<DefinitionId>, BTreeSet<TypeId>) {
    let empty_vec_from_raw = TrackedSet::empty();
    solve_noop_drop_dyn_principals_dense(
        facts,
        index,
        &scratch.reachable_jir_list,
        &scratch.fallback_items_list,
        &DynDropSolveEnv {
            has_fallback_fn: flags.has_fallback_fn,
            native_string_enabled: flags.native_string_enabled,
            native_vec_enabled: flags.native_vec_enabled,
            vec_internally_accessed,
            vec_from_raw_disqualified: &empty_vec_from_raw,
            unregistered_box_enabled: flags.unregistered_box_enabled,
            native_rc_enabled: flags.native_rc_enabled,
            rc_retyped,
            native_rc_plan,
            fat_str: flags.fat_str,
        },
    )
}

fn build_final_op_policy(
    typed_heap_mode: TypedHeapMode,
    flags: &DynDropPartitionFlags,
    all_rc_retyped: bool,
) -> InterceptedOpPolicy {
    InterceptedOpPolicy::baseline()
        .with_flag(
            InterceptedOpPolicy::TYPED_HEAP,
            !matches!(typed_heap_mode, TypedHeapMode::Off),
        )
        .with_flag(
            InterceptedOpPolicy::NATIVE_STRING,
            flags.native_string_enabled,
        )
        .with_flag(InterceptedOpPolicy::NATIVE_VEC, flags.native_vec_enabled)
        .with_flag(InterceptedOpPolicy::NATIVE_RC, flags.native_rc_enabled)
        .with_flag(InterceptedOpPolicy::FAT_STR, flags.fat_str)
        .with_flag(
            InterceptedOpPolicy::RC_ALLOC_SLICE,
            typed_heap_mode.is_unregistered() && !all_rc_retyped,
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::ptr_world::ComponentByteView;

    #[test]
    fn fast_ptr_world_acc_chunked_merge_matches_sequential_summary_merge() {
        let mk_def = |h: u64| DefinitionId {
            crate_id: 7,
            local_hash: h,
        };
        let mk_item = |h: u64| ItemId {
            definition: mk_def(h),
            instantiation: h as u128,
        };
        let mut summaries: Vec<PtrWorldPartitionSummary> = Vec::new();
        for i in 0..64u64 {
            let mut s = PtrWorldPartitionSummary::default();
            let a = PtrNode::FnParam {
                item: mk_item(i),
                param_idx: 0,
            };
            let b = PtrNode::FnRet {
                item: mk_item((i + 1) % 64),
            };
            s.add_edge(a, b);
            let mut f = ComponentFlags::default();
            f.set_if(ComponentFlags::MAY_BE_RAW_ALLOC, i % 3 == 0);
            f.set_if(ComponentFlags::HAS_W1_SOURCE, i % 5 == 0);
            if i % 4 == 0 {
                f.join_byte_view(ComponentByteView::DirectInline);
            }
            s.add_flags(a, f);
            s.record_struct_node(mk_def(i % 8), a);
            s.record_item_node(
                mk_item(i % 12),
                if i % 2 == 0 { 0 } else { (i % 5) as u16 + 1 },
                b,
            );
            s.vtable_methods
                .insert((Some(mk_def(i % 4)), (i % 3) as u32, mk_item(i)));
            if i % 7 == 0 {
                s.add_stored_ptr_dep(a, b);
            }
            s.has_opaque_fallback = i == 63;
            summaries.push(s);
        }

        let expected = PtrWorldPartitionSummary::merge_all(summaries.iter());

        for chunk_size in [1usize, 3, 7, 16, 64] {
            let chunks: Vec<&[PtrWorldPartitionSummary]> = summaries.chunks(chunk_size).collect();
            let partials = crate::par::map(&chunks, |chunk| {
                let mut acc = FastPtrWorldAcc::default();
                for s in *chunk {
                    acc.merge_summary(s);
                }
                acc
            });
            let mut iter = partials.into_iter();
            let mut combined = iter.next().unwrap_or_default();
            for p in iter {
                combined.merge_fast(p);
            }
            assert_eq!(combined.into_summary(), expected, "chunk_size={chunk_size}");
        }
    }

    #[test]
    fn fast_box_scan_acc_chunked_merge_matches_sequential() {
        let mk_def = |h: u64| DefinitionId {
            crate_id: 3,
            local_hash: h,
        };
        let mut compacts: Vec<CompactBoxScanAcc> = Vec::new();
        for i in 0..48u64 {
            let mut c = CompactBoxScanAcc::from_box_acc(&BoxScanAcc::default());
            c.boxed.boxed_defs.push(mk_def(i % 10));
            c.copy_one_boxed.boxed_defs.push(mk_def(i % 7));
            c.needs_weakmap_box.push(mk_def(i % 5));
            c.dyn_unref_principals.push(TypeId(u128::from(i % 4) + 1));
            c.adt_inline_embeds_known
                .push((mk_def(i % 6), vec![mk_def((i + 1) % 6)]));
            c.any_opaque_dyn_unref = i == 19;
            if i == 31 {
                c.dyn_unsized_zsts = CompactTrackedZsts::All;
            }
            compacts.push(c);
        }
        let mut seq = FastBoxScanAcc::default();
        for c in &compacts {
            seq.merge_compact(c);
        }
        let expected = seq.into_box_scan_acc();

        for chunk_size in [1usize, 5, 11, 48] {
            let chunks: Vec<&[CompactBoxScanAcc]> = compacts.chunks(chunk_size).collect();
            let partials = crate::par::map(&chunks, |chunk| {
                let mut acc = FastBoxScanAcc::default();
                for c in *chunk {
                    acc.merge_compact(c);
                }
                acc
            });
            let mut iter = partials.into_iter();
            let mut combined = iter.next().unwrap_or_default();
            for p in iter {
                combined.merge_fast(p);
            }
            assert_eq!(
                combined.into_box_scan_acc(),
                expected,
                "chunk_size={chunk_size}"
            );
        }
    }
}
