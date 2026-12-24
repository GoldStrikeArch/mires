//! Whole-program deterministic [`ByteViewPlan`] and [`HeapAnalysis`] solver over merged
//! [`PartitionHeapFacts`].

use std::collections::{BTreeMap, BTreeSet};

use mires_object::item::AllocatorProvider;
use mires_object::jir::semantic::DefinitionId;
use mires_object::jir::types::TypeId;
use mires_object::object::ItemKind;

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::ptr_world::{
    solve_ptr_world, PtrNode, PtrWorldPartitionSummary, PtrWorldPlan, PtrWorldSolveConfig,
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
    ItemHeapFact, PartFieldRefCallDep, PartFieldRefParamSummary, PartitionHeapFacts,
    PartitionHeapSolveResult, FLAG_FB_SATURATE_PACKED_ARR, FLAG_FB_SATURATE_UNBOXED_BOX,
    FLAG_HAS_REACT_MEMO_ANCHOR,
};
use crate::analysis::heap::addr_free::{
    solve_addr_free_ref_params_from_summaries_with_vtables,
    solve_offset0_only_params_from_summaries, AddrFreeParamSummary, AddrFreeUnsizeDep,
    Offset0CallDep, Offset0ParamSummary, SolvedAddrFreeRefParams, UnsizeVtableKey,
    DEEP_PARAM0_SLOT, UNSIZE_VTABLE_DEEP_BIT, UNSIZE_VTABLE_DIRECT_BIT,
};
use crate::analysis::heap::boxes::{
    apply_pending_field_slot_borrows, solve_safe_field_ref_params_from_summaries, BoxFinalizeCtx,
    BoxScanAcc, BoxedSet, FieldRefCallDep, FieldRefParamSummary, PendingFieldSlotBorrow,
};
use crate::analysis::heap::{
    debug_enabled, AddrFreeRefParams, HeapAnalysis, HeapPlan, HeapPlanExt, HeapPlanFlags,
    HeapReachFlags, NonAdtBoxKey, NonAdtElemKey, RawAllocReach, TrackedSet, TypedHeapMode,
    World2Mode,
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
        if let Some((tys, all)) = part.vec_int_types.get(&item.local_idx) {
            if *all {
                vec_internally_accessed.mark_all();
            } else {
                vec_internally_accessed.extend_exact(tys.iter().copied());
            }
        }
        if let Some(tys) = part.rc_retype_types.get(&item.local_idx) {
            rc_retyped.extend_exact(tys.iter().copied());
        }
        if let Some(tys) = part.unowned_vec_consumers.get(&item.local_idx) {
            unowned_vec_consumers.extend(tys.iter().copied());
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
    let mut merged_ptr_world = PtrWorldPartitionSummary::default();
    let cli_roots: BTreeSet<&str> = opts.roots().iter().map(String::as_str).collect();
    let empty_type_set = BTreeSet::new();
    let vec_disq_for_pw = vec_internally_accessed.exact().unwrap_or(&empty_type_set);
    let rc_retyped_for_pw = rc_retyped.exact().unwrap_or(&empty_type_set);
    for (idx, item) in index.items.iter().enumerate() {
        if color[idx] == 0 {
            continue;
        }
        if dense_skips_hook_item(
            facts,
            item,
            final_op_policy,
            vec_disq_for_pw,
            rc_retyped_for_pw,
        ) {
            continue;
        }
        if let Some(pw) = facts[item.part_idx as usize]
            .ptr_world_items
            .get(&item.local_idx)
        {
            merged_ptr_world.merge(pw);
            if cli_roots.contains(item.name.as_str()) {
                for (&item_id, &(pc, _)) in &pw.item_nodes {
                    for pi in 0..pc {
                        merged_ptr_world.add_edge(
                            PtrNode::FnParam {
                                item: item_id,
                                param_idx: pi,
                            },
                            PtrNode::OpaqueExternal,
                        );
                    }
                    merged_ptr_world
                        .add_edge(PtrNode::FnRet { item: item_id }, PtrNode::OpaqueExternal);
                }
            }
        }
    }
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
    } = conv;
    let typed_heap_enabled = conv_flags.has(ConvergedFlags::TYPED_HEAP_ENABLED);
    let eff_non_rc_raw_alloc = conv_flags.has(ConvergedFlags::EFF_NON_RC_RAW_ALLOC);
    let byte_buf_retyped_on_tier_a = conv_flags.has(ConvergedFlags::BYTE_BUF_RETYPED_ON_TIER_A);
    let next_typed = conv_flags.has(ConvergedFlags::NEXT_TYPED);
    let next_vec = conv_flags.has(ConvergedFlags::NEXT_VEC);
    let next_string = conv_flags.has(ConvergedFlags::NEXT_STRING);
    let all_rc_retyped = conv_flags.has(ConvergedFlags::ALL_RC_RETYPED);
    let has_fallback_fn = conv_flags.has(ConvergedFlags::HAS_FALLBACK_FN);
    let needs_tier_a_isolation = conv_flags.has(ConvergedFlags::NEEDS_TIER_A_ISOLATION);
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
        eprintln!(
            "[heap.part] typed={} typed_mode={:?} nvec={} nstr={} raw_alloc={} non_rc_raw={} raw_non_rc_pre_iso={} retype_block={} needs_iso={} str_int={} vec_int={} str_into_bytes={} str_from_vec={} vec_from_raw={} bv_raw={} bv_elide_scalar={} fat_str={} str_prov_obs={}",
            typed_heap_enabled,
            typed_heap_mode,
            next_vec,
            next_string,
            reach.raw_alloc_reach.any(),
            eff_non_rc_raw_alloc,
            raw_alloc_non_rc_pre_iso,
            byte_buf_retyped_on_tier_a,
            needs_tier_a_isolation,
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
    let effective_raw_alloc =
        RawAllocReach::from_flags(reach.raw_alloc_reach.any(), eff_non_rc_raw_alloc);
    let box_acc = aggregate_box_acc_dense(
        facts,
        index,
        &scratch.reachable_jir_list,
        reach.has(HeapReachFlags::HAS_FALLBACK_BOXES),
    );
    let boxes = box_acc.finalize(BoxFinalizeCtx {
        typed_heap_enabled,
        raw_alloc_reach: effective_raw_alloc,
        byte_views,
        has_fallback_fn,
    });
    let (packed_arr_vec_types, smi_arr_vec_types) = solve_packed_and_smi_vecs_dense(
        facts,
        index,
        scratch,
        next_vec,
        byte_views.proxy_free() && !has_fallback_fn,
        &next_disq_vecs,
    );
    let bare_arr_vec_types = if next_vec && !has_fallback_fn {
        solve_bare_arr_vec_types_dense(
            facts,
            index,
            &scratch.reachable_jir_list,
            &scratch.fallback_items_list,
            &packed_arr_vec_types,
            &smi_arr_vec_types,
        )
    } else {
        BTreeSet::new()
    };
    let unboxed_box_types = if typed_heap_mode.is_unregistered()
        && !effective_raw_alloc.any()
        && !has_fallback_fn
        && !reach.has(HeapReachFlags::NATIVE_VEC_FROM_RAW_PARTS)
    {
        solve_unboxed_box_types_dense(
            facts,
            index,
            &scratch.reachable_jir_list,
            &scratch.fallback_items_list,
            &boxes.boxed_defs,
            &boxes.raw_field_projected_defs,
        )
    } else {
        BTreeSet::new()
    };
    let SolvedAddrFreeRefParams {
        params,
        unsize_vtables,
        offset0_only_read,
        offset0_only_rw,
        std_crate_ids,
    } = solve_addr_free_ref_params_dense(facts, index, &scratch.reachable_jir_list, &scratch.color);
    let addr_free_ref_params =
        AddrFreeRefParams::from_parts(params, offset0_only_read, offset0_only_rw);
    let reachable_jir = if needs_tier_a_isolation {
        let mut names: Vec<&JsName> = scratch
            .reachable_jir_list
            .iter()
            .map(|&idx| index.items[idx as usize].name)
            .collect();
        names.sort_unstable();
        names.into_iter().cloned().collect()
    } else {
        BTreeSet::new()
    };
    let has_int_to_ptr = reach.effective_has_int_to_ptr();
    let (vec_internally_accessed, rc_retyped) = collect_reachable_vec_rc_flags(
        facts,
        index,
        &scratch.reachable_jir_list,
        has_fallback_fn,
        reach.has(HeapReachFlags::VEC_INTERNALLY_ACCESSED),
        all_rc_retyped,
    );
    // Use pre-isolation `reach.raw_alloc_reach.non_rc()` matching monolithic `finalize_plan`.
    let world2_mode = World2Mode::compute(reach.world2_demand(default_allocator));
    if debug_enabled() {
        eprintln!("[heap.part.w2] world2_mode={world2_mode:?}");
    }
    let isolated_raw_alloc_needs_byte_slice_ref =
        reach.raw_alloc_reach.non_rc() && !eff_non_rc_raw_alloc && !byte_views.raw_byte_derefs();
    let final_op_policy = InterceptedOpPolicy::baseline()
        .with_flag(
            InterceptedOpPolicy::TYPED_HEAP,
            !matches!(typed_heap_mode, TypedHeapMode::Off),
        )
        .with_flag(InterceptedOpPolicy::NATIVE_STRING, next_string)
        .with_flag(
            InterceptedOpPolicy::NATIVE_VEC,
            next_vec && !vec_internally_accessed.is_all(),
        )
        .with_flag(InterceptedOpPolicy::FAT_STR, fat_str)
        .with_flag(
            InterceptedOpPolicy::RC_ALLOC_SLICE,
            typed_heap_mode.is_unregistered() && !all_rc_retyped,
        );
    let ptr_world = merge_and_solve_ptr_world_dense(DensePtrWorldInput {
        facts,
        index,
        color: &scratch.color,
        final_op_policy,
        vec_internally_accessed: &vec_internally_accessed,
        rc_retyped: &rc_retyped,
        opts,
        solve_cfg: PtrWorldSolveConfig::from_modes(
            default_allocator,
            opts.is_optimized(),
            world2_mode,
            byte_views.mode(),
            effective_raw_alloc.any(),
            has_int_to_ptr,
        ),
    });
    let world2_mode = if world2_mode == World2Mode::Off && ptr_world.should_auto_enable_world2() {
        World2Mode::Active { all_raw: false }
    } else {
        world2_mode
    };
    let native_vec_enabled = next_vec && !vec_internally_accessed.is_all();
    let plan_flags = HeapPlanFlags::empty()
        .with(HeapPlanFlags::NATIVE_STRING, next_string)
        .with(
            HeapPlanFlags::STRING_CAPACITY_OBSERVED,
            reach.string_capacity_observed(),
        )
        .with(HeapPlanFlags::NATIVE_VEC, native_vec_enabled)
        .with(
            HeapPlanFlags::RC_RETYPE_REACHABLE,
            reach.has(HeapReachFlags::RC_RETYPE_REACHABLE) || has_fallback_fn,
        )
        .with(HeapPlanFlags::FAT_STR, fat_str);
    let mut plan = HeapPlan {
        typed_heap_mode,
        world2_mode,
        flags: plan_flags,
        raw_alloc_reach: effective_raw_alloc,
        boxed_defs: boxes.boxed_defs,
        boxed_non_adt_keys: boxes.boxed_non_adt_keys,
        raw_field_projected_defs: boxes.raw_field_projected_defs,
        raw_field_projected_non_adt_keys: boxes.raw_field_projected_non_adt_keys,
        smi_u32_fields: BTreeSet::new(),
        split_i64_fields: BTreeSet::new(),
        packed_arr_vec_types,
        smi_arr_vec_types,
        bare_arr_vec_types,
        unboxed_box_types,
        identity_free_array_params: BTreeMap::new(),
        addr_free_ref_params,
        unsize_vtables,
        std_crate_ids,
        observed_zst_fields: boxes.observed_zst_fields,
        ext: None,
    };
    plan.set_ext(HeapPlanExt {
        vec_internally_accessed,
        vec_from_raw_disqualified: TrackedSet::empty(),
        rc_retyped,
        boxed_array_elems: boxes.boxed_array_elems,
        isolated_raw_alloc_needs_byte_slice_ref,
        ptr_world: Some(ptr_world),
    });
    let analysis = HeapAnalysis {
        plan,
        typed_heap_mode,
        plain_box_only: boxes.plain_box_only,
        windowed_chunk_slice_params: BTreeMap::new(),
        has_int_to_ptr,
    };
    PartitionHeapSolveResult {
        byte_views,
        analysis,
        needs_tier_a_isolation,
        reachable_jir,
        raw_alloc_non_rc_pre_iso,
        any_byte_retype_candidate,
    }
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
    let mut skip_native_string = default_opt && (!fat_str || !string_provenance_observed);
    let mut skip_native_vec = typed_heap_enabled;
    let mut observed_tier_a_byte_retype = false;
    let mut needs_tier_a_isolation = false;
    let mut raw_alloc_non_rc_pre_iso = false;
    let mut any_byte_retype_candidate = false;

    let mut scratch = DenseReachScratch::new(index.items.len(), index.seeds.len());
    let mut disqualified_vecs: BTreeSet<TypeId> = BTreeSet::new();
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
            .with_flag(InterceptedOpPolicy::FAT_STR, fat_str)
            .with_flag(InterceptedOpPolicy::SKIP_FAST_STR_HOOKS, typed_heap_enabled);
        let reach = crate::profile::time("heap_solve.bfs", || {
            run_partition_heap_reachability_dense(
                facts,
                &index,
                policy,
                &disqualified_vecs,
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
            if let Some((tys, all)) = part.vec_int_types.get(&item.local_idx) {
                next_disq_vecs.extend(tys.iter().copied());
                all_vecs_int |= *all;
            }
            if let Some(tys) = part.rc_retype_types.get(&item.local_idx) {
                next_rc_retyped.extend(tys.iter().copied());
            }
            if let Some(tys) = part.unowned_vec_consumers.get(&item.local_idx) {
                unowned_vec_consumers.extend(tys.iter().copied());
            }
        }
        if next_disq_vecs
            .iter()
            .any(|v| unowned_vec_consumers.contains(v))
        {
            all_vecs_int = true;
        }
        let all_rc_retyped = has_fallback_fn;

        let next_typed = typed_heap_enabled && !eff_non_rc_raw_alloc && !byte_buf_retyped_on_tier_a;
        let next_rc_alloc_slice = next_typed && skip_rc_alloc_slice && !all_rc_retyped;
        let next_vec = next_typed && skip_native_vec && !all_vecs_int && !eff_non_rc_raw_alloc;
        let next_string =
            skip_native_string && !reach.has(HeapReachFlags::STRING_INTERNALLY_ACCESSED);

        if next_typed == typed_heap_enabled
            && next_rc_alloc_slice == skip_rc_alloc_slice
            && next_string == skip_native_string
            && next_vec == skip_native_vec
            && next_disq_vecs == disqualified_vecs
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
                    },
                )
            });
        }

        typed_heap_enabled = next_typed;
        skip_rc_alloc_slice = next_rc_alloc_slice;
        skip_native_string = next_string;
        skip_native_vec = next_vec;
        disqualified_vecs = next_disq_vecs;
        retyped_rc_types = next_rc_retyped;
    }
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

    fn into_boxed_set(self) -> BoxedSet {
        BoxedSet {
            boxed_defs: self.boxed_defs.into_btree_set(),
            boxed_non_adt_keys: self.boxed_non_adt_keys,
            boxed_array_elems: self.boxed_array_elems,
            all_arrays_boxed: self.all_arrays_boxed,
            all_non_adt_boxed: self.all_non_adt_boxed,
            all_adts_boxed: self.all_adts_boxed,
        }
    }
}

#[derive(Default)]
struct FastBoxScanAcc {
    boxed: FastBoxedSet,
    copy_one_boxed: FastBoxedSet,
    tail_adts: FastBoxedSet,
    dyn_unsized: FastBoxedSet,
    dyn_unsized_zsts_all: bool,
    dyn_unsized_zsts: LookupSet<HashZstKey>,
    any_dyn_unref: bool,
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
        self.any_dyn_unref |= other.any_dyn_unref;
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
        BoxScanAcc {
            boxed: self.boxed.into_boxed_set(),
            copy_one_boxed: self.copy_one_boxed.into_boxed_set(),
            tail_adts: self.tail_adts.into_boxed_set(),
            dyn_unsized: self.dyn_unsized.into_boxed_set(),
            dyn_unsized_zsts,
            any_dyn_unref: self.any_dyn_unref,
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
            needs_weakmap_box: self.needs_weakmap_box.into_btree_set(),
            raw_field_projected: self.raw_field_projected.into_boxed_set(),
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
    if let Some(&target) = index.vtables.get(&(dep.concrete, Some(dep.principal))) {
        if target != TARGET_NONE {
            return (vtable_bits[target as usize] & bit) != 0;
        }
    }
    if dep.peeled != dep.concrete {
        if let Some(&target) = index.vtables.get(&(dep.peeled, Some(dep.principal))) {
            if target != TARGET_NONE {
                return (vtable_bits[target as usize] & bit) != 0;
            }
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

    for (&key, &vidx) in index.vtables.sorted_entries() {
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
    let mut active_off0: Vec<u32> = Vec::new();
    for &idx in reachable_jir_list {
        let item = &index.items[idx as usize];
        let Some(params) = facts[item.part_idx as usize]
            .offset0_only_params
            .get(&item.local_idx)
        else {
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
            active_off0.push(idx);
        }
    }
    if !active_off0.is_empty() {
        loop {
            let mut changed = false;
            for &idx in &active_off0 {
                let cur_rw = off0_rw_vec[idx as usize];
                let cur_read = off0_read_vec[idx as usize];
                if cur_rw == 0 {
                    continue;
                }
                let item = &index.items[idx as usize];
                let str_map = &index.part_str_maps[item.part_idx as usize];
                let params = &facts[item.part_idx as usize].offset0_only_params[&item.local_idx];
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
    for &idx in &active_off0 {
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

fn aggregate_box_acc_dense(
    facts: &[&PartitionHeapFacts],
    index: &DenseHeapIndex<'_>,
    reachable_jir_list: &[u32],
    has_fallback_boxes: bool,
) -> BoxScanAcc {
    let mut fast_acc = FastBoxScanAcc::default();
    if has_fallback_boxes {
        fast_acc.boxed.all_adts_boxed = true;
        fast_acc.boxed.all_non_adt_boxed = true;
    }
    if !reachable_jir_list.is_empty() {
        let (no_raw_no_ret, no_raw_may_ret) =
            solve_safe_field_ref_params_dense(index, reachable_jir_list);
        for &idx in reachable_jir_list {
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
                        .all(|&d| dep_satisfied_dense(d, str_map, &no_raw_no_ret, &no_raw_may_ret))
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
        if let Some(tys) = pf.smi_arr_adt_contained.get(&item.local_idx) {
            adt_contained.extend(tys.iter().copied());
        }
        if let Some(tys) = pf.smi_arr_cloned.get(&item.local_idx) {
            cloned.extend(tys.iter().copied());
        }
        if let Some(tys) = pf.smi_arr_disqualified.get(&item.local_idx) {
            disq.extend(tys.iter().copied());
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
        if let Some(tys) = facts[item.part_idx as usize]
            .bare_arr_disqualified
            .get(&item.local_idx)
        {
            disq.extend(tys.iter().copied());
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
    boxed_defs: &TrackedSet<DefinitionId>,
    raw_field_projected_defs: &BTreeSet<DefinitionId>,
) -> BTreeSet<TypeId> {
    if boxed_defs.is_all() {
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
        if let Some(entries) = pf.unboxed_box_candidates.get(&item.local_idx) {
            for (box_ty, meta) in entries {
                cands.entry(*box_ty).or_insert_with(|| meta.clone());
            }
        }
        if let Some(tys) = pf.unboxed_box_disqualified.get(&item.local_idx) {
            disq.extend_exact(tys.iter().copied());
        }
    }
    super::super::unboxed_box::solve_unboxed_box_types(
        &cands,
        &disq,
        boxed_defs,
        raw_field_projected_defs,
    )
}
