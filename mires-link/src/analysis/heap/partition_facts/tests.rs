#![expect(
    clippy::too_many_lines,
    reason = "unit tests build multi-partition JIR fixtures inline"
)]

use std::num::NonZeroU64;
use std::sync::Arc;

use mires_jir_ssa::repr::{
    Carrier, Func, Op, OpKind, Proj, RBlock, RCallee, RTerm, Root, ValueDef, ValueId,
};
use mires_object::index_vec::IndexVec;
use mires_object::jir::hash::Hasher128;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, CastKind, DefinitionId,
    DirectItemRef, FnBody, ItemId, Signature, StandardOperation, VtableBody, VtableMethod,
};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{
    AdtKind, FieldDescriptor, FieldKey, FloatWidth, HeapAllocator, IntFacts, IntWidth, JsFacts,
    JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
    TypeDescriptor, TypeKind,
};
use mires_object::object::Linkage;

use super::wire::WirePartitionHeapFacts;
use super::*;
use crate::analysis::byte_views::{
    analyze_reachable as bv_analyze_reachable, collect_std_crate_ids,
};
use crate::analysis::heap::array_identity::compute_partition_array_params;
use crate::analysis::heap::{
    analyze_reachable_with_str_prov_and_pod_flat_ex, run_exact_tier_a_isolation, HeapAnalysisInput,
    HeapPlan, TypedHeapMode,
};
use crate::item::{LinkItem, LinkJir};
use crate::jir::decline::Decline;
use crate::opts::{OptimizerConfig, Opts, Profile};
use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};

const NO_ORIGIN: OriginId = OriginId(0);

fn speed_opts() -> Opts {
    Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed))
}

fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
    let tid = TypeId(id);
    let shape = match kind {
        TypeKind::Integer { signed, width } => JsShape::Int(IntFacts { signed, width }),
        _ => JsShape::Plain,
    };
    let layout = if size == 0 {
        LayoutFacts::zst()
    } else {
        LayoutFacts::sized(size, NonZeroU64::new(size).unwrap())
    };
    TypeDescriptor {
        id: tid,
        name: None,
        kind,
        layout,
        js: JsFacts {
            is_indirect,
            needs_clone: is_indirect,
            shape,
            ..JsFacts::plain(tid)
        },
    }
}

fn mk_ptr_desc(
    id: u128,
    pointee: TypeId,
    raw: bool,
    mutable: bool,
    form: PointerForm,
) -> TypeDescriptor {
    let kind = if raw {
        TypeKind::RawPointer { pointee, mutable }
    } else {
        TypeKind::Reference { pointee, mutable }
    };
    let mut d = mk_desc(id, kind, 4, false);
    d.js.shape = JsShape::Pointer(form);
    d
}

fn mk_struct_desc(
    id: u128,
    def: DefinitionId,
    name: StrId,
    fields: Vec<FieldDescriptor>,
    size: u64,
    meta: StructMeta,
) -> TypeDescriptor {
    mk_desc(
        id,
        TypeKind::Adt {
            def,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name,
                fields: IndexVec::from(fields),
                meta,
            },
        },
        size,
        size > 0,
    )
}

struct FnItemSpec<'a> {
    name: &'a str,
    crate_name: &'a str,
    debug_path: &'a str,
    root: bool,
    provider: AllocatorProvider,
    interns: Arc<Interns>,
    semantic: BodySemantic,
    refs: &'a [&'a str],
    crate_id: u64,
    local_hash: u64,
}

fn mk_fn_item(spec: FnItemSpec<'_>) -> LinkItem {
    let FnItemSpec {
        name,
        crate_name,
        debug_path,
        root,
        provider,
        interns,
        semantic,
        refs,
        crate_id,
        local_hash,
    } = spec;
    let linkage = if root {
        Linkage::rooted(JsName::from(name))
    } else {
        Linkage::internal()
    };
    let item_id = ItemId {
        definition: DefinitionId {
            crate_id,
            local_hash,
        },
        instantiation: 0,
    };
    let body = Body::Function(FnBody {
        item: item_id,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic,
        signature: Signature {
            arguments: Vec::new(),
            result: TypeId(1),
            abi: AbiSignature::default(),
        },
    });
    let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id))
        .with_kind(ItemKind::Fn)
        .with_linkage(linkage.clone());
    let jir = LinkJir::from_decoded(summary, body, OriginTable::empty(StrId(0)), interns);
    LinkItem {
        name: JsName::from(name),
        kind: ItemKind::Fn,
        crate_name: crate_name.to_owned(),
        debug_path: debug_path.to_owned(),
        js: String::new(),
        refs: refs.iter().map(|s| JsName::from(*s)).collect(),
        zombies: Vec::new(),
        linkage,
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: provider,
        jir,
    }
}

fn mk_alloc_item(name: &str, provider: AllocatorProvider) -> LinkItem {
    LinkItem {
        name: JsName::from(name),
        kind: ItemKind::Alloc,
        crate_name: "alloc".to_owned(),
        debug_path: format!("__rustc::{name}"),
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::fixed(JsName::from(name)),
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: provider,
        jir: LinkJir::Synthesized,
    }
}

fn mk_func(
    local_hash: u64,
    params: Vec<ValueId>,
    param_tys: Vec<TypeId>,
    result_ty: TypeId,
    ops: Vec<Op>,
    values: Vec<ValueDef>,
    term: RTerm,
) -> Func {
    Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 10,
                local_hash,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: param_tys,
            result: result_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(values),
        blocks: IndexVec::from(vec![RBlock {
            params,
            plain_ops: ops,
            term,
        }]),
    }
}

/// Strips sibling partitions' items in `table` down to `LinkJir::SummaryOnly` (NO decoded
/// `Body`, NO `Interns`) and removes sibling entries from `funcs` so tests prove
/// `scan_partition_heap_facts` NEVER requires sibling decoding.
fn scan_partitions_isolated(
    full_table: &BTreeMap<JsName, LinkItem>,
    full_funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    partitions: &[Vec<JsName>],
    std_crate_ids: &BTreeSet<u64>,
    pod_flat: Option<&PodFlatPlan>,
) -> Vec<PartitionHeapFacts> {
    partitions
        .iter()
        .map(|part_items| {
            let own_set: BTreeSet<&JsName> = part_items.iter().collect();
            let mut part_table = BTreeMap::new();
            for (name, item) in full_table {
                if own_set.contains(name) {
                    part_table.insert(name.clone(), item.clone());
                } else {
                    let mut stripped = item.clone();
                    stripped.jir = match item.jir.summary() {
                        Some(summary) => LinkJir::from_summary(summary.clone()),
                        None => LinkJir::Synthesized,
                    };
                    part_table.insert(name.clone(), stripped);
                }
            }
            let mut part_funcs: BTreeMap<JsName, Result<&Func, Decline>> = BTreeMap::new();
            for name in part_items {
                if let Some(entry) = full_funcs.get(name) {
                    let borrowed = match entry {
                        Ok(f) => Ok(f),
                        Err(e) => Err(e.clone()),
                    };
                    part_funcs.insert(name.clone(), borrowed);
                }
            }
            let facts = scan_partition_heap_facts(
                &part_table,
                &part_funcs,
                part_items,
                std_crate_ids,
                pod_flat,
            );
            let bytes = facts.to_wire_bytes();
            let decoded = PartitionHeapFacts::from_wire_bytes(&bytes)
                .expect("freshly serialized PartitionHeapFacts must decode cleanly");
            assert_eq!(decoded, facts, "wire round-trip must be lossless");
            decoded
        })
        .collect()
}

#[derive(Clone, Copy, Default)]
enum ExactIsoMode {
    #[default]
    RunIfNeeded,
    Skip,
}

#[derive(Clone, Copy, Default)]
struct ParityConfig<'a> {
    fat_str: bool,
    string_provenance_observed: bool,
    pod_flat: Option<&'a PodFlatPlan>,
    exact_iso: ExactIsoMode,
}

fn assert_full_parity(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<Func, Decline>>,
    partitions: &[Vec<JsName>],
    opts: &Opts,
    cfg: ParityConfig<'_>,
) -> PartitionHeapSolveResult {
    let ParityConfig {
        fat_str,
        string_provenance_observed,
        pod_flat,
        exact_iso,
    } = cfg;
    let native_bodies = BTreeMap::new();
    let std_crate_ids = collect_std_crate_ids(table);
    let mono_bv = bv_analyze_reachable(table, funcs, &native_bodies, opts.roots(), pod_flat);
    let base_input = HeapAnalysisInput {
        table,
        funcs,
        native_bodies: &native_bodies,
        opts,
        byte_views: mono_bv,
        fat_str,
        string_provenance_observed,
        pod_flat,
    };
    let mono_heap = analyze_reachable_with_str_prov_and_pod_flat_ex(base_input);

    let part_facts = scan_partitions_isolated(table, funcs, partitions, &std_crate_ids, pod_flat);
    let refs: Vec<&PartitionHeapFacts> = part_facts.iter().collect();
    let mut solved = solve_heap_and_byte_views_from_partition_facts(
        &refs,
        opts,
        fat_str,
        string_provenance_observed,
        &native_bodies,
        None,
    );
    if matches!(exact_iso, ExactIsoMode::RunIfNeeded) && solved.needs_tier_a_isolation {
        let iso = run_exact_tier_a_isolation(HeapAnalysisInput {
            byte_views: solved.byte_views,
            ..base_input
        });
        solved = solve_heap_and_byte_views_from_partition_facts(
            &refs,
            opts,
            fat_str,
            string_provenance_observed,
            &native_bodies,
            Some(iso),
        );
        assert!(
            !solved.needs_tier_a_isolation,
            "isolation_override must clear needs_tier_a_isolation"
        );
    }

    assert_eq!(solved.byte_views, mono_bv, "ByteViewPlan parity mismatch");
    // Monolithic populates `identity_free_array_params` & `windowed_chunk_slice_params`
    // (computed partition-locally in ThinLTO Stage 2 via `compute_partition_array_params`).
    let mut expected = mono_heap;
    expected.plan.identity_free_array_params.clear();
    expected.windowed_chunk_slice_params.clear();
    assert_eq!(solved.analysis, expected, "HeapAnalysis parity mismatch");
    solved
}

#[test]
fn wire_round_trip_and_fail_closed_corruption() {
    let def_a = DefinitionId {
        crate_id: 1,
        local_hash: 101,
    };
    let def_b = DefinitionId {
        crate_id: 2,
        local_hash: 202,
    };
    let def_c = DefinitionId {
        crate_id: 3,
        local_hash: 303,
    };
    let non_adt_tuple = NonAdtBoxKey::Tuple(vec![
        NonAdtElemKey::Adt(def_a),
        NonAdtElemKey::Int(false, IntWidth::W8),
        NonAdtElemKey::Int(true, IntWidth::W128),
        NonAdtElemKey::Float(FloatWidth::F64),
        NonAdtElemKey::Bool,
        NonAdtElemKey::Char,
        NonAdtElemKey::Str,
        NonAdtElemKey::Ref,
        NonAdtElemKey::Raw,
        NonAdtElemKey::Array(16),
        NonAdtElemKey::Slice,
        NonAdtElemKey::Tuple(2),
        NonAdtElemKey::Closure(def_b),
        NonAdtElemKey::Coroutine(def_c),
        NonAdtElemKey::CoroutineClosure(def_a),
        NonAdtElemKey::Other,
    ]);
    let mut boxed_set = BoxedSet::default();
    boxed_set.boxed_defs.insert(def_a);
    boxed_set.boxed_non_adt_keys.insert(non_adt_tuple.clone());
    boxed_set
        .boxed_non_adt_keys
        .insert(NonAdtBoxKey::Closure(def_b));
    boxed_set
        .boxed_non_adt_keys
        .insert(NonAdtBoxKey::Coroutine(def_c));
    boxed_set
        .boxed_non_adt_keys
        .insert(NonAdtBoxKey::CoroutineClosure(def_a));
    boxed_set.boxed_non_adt_keys.insert(NonAdtBoxKey::Other);

    let mut acc = BoxScanAcc {
        boxed: boxed_set.clone(),
        copy_one_boxed: boxed_set.clone(),
        tail_adts: BoxedSet {
            all_adts_boxed: true,
            ..BoxedSet::default()
        },
        dyn_unsized: boxed_set.clone(),
        dyn_unsized_zsts: TrackedSet::Exact(BTreeSet::from([
            ZstKey::Unit,
            ZstKey::Adt(def_a),
            ZstKey::Array0,
            ZstKey::Other,
        ])),
        any_dyn_unref: true,
        zst_erased_refs: BTreeMap::from([(ZstKey::Adt(def_b), boxed_set.clone())]),
        zst_ptr_edges: BTreeSet::from([(ZstKey::Unit, ZstKey::Adt(def_a))]),
        observed_zst_ptrs: BTreeSet::from([ZstKey::Array0]),
        zst_field_containers: BTreeMap::from([(ZstKey::Other, boxed_set.clone())]),
        ref_to_raw_zst_ptrs: BTreeSet::from([ZstKey::Unit]),
        field_slot_containers: BTreeMap::from([
            (FieldSlotKey::Int(IntWidth::W32, true), boxed_set.clone()),
            (FieldSlotKey::Float(FloatWidth::F32), BoxedSet::default()),
        ]),
        slot_ptr_edges: BTreeSet::from([(
            FieldSlotKey::Int(IntWidth::W16, false),
            FieldSlotKey::Bool,
        )]),
        slot_to_zst_edges: BTreeSet::from([(FieldSlotKey::Char, ZstKey::Unit)]),
        observed_slot_ptrs: BTreeSet::from([
            FieldSlotKey::Adt(def_a),
            FieldSlotKey::PtrStr,
            FieldSlotKey::PtrSlice,
            FieldSlotKey::PtrDyn,
            FieldSlotKey::PtrOther,
            FieldSlotKey::FnPtr,
            FieldSlotKey::Tuple(3),
            FieldSlotKey::Array(8),
            FieldSlotKey::Other,
        ]),
        ref_to_raw_slot_ptrs: BTreeSet::from([FieldSlotKey::Int(IntWidth::W64, true)]),
        needs_weakmap_box: BTreeSet::from([def_a, def_c]),
        raw_field_projected: boxed_set.clone(),
    };
    assert!(!acc.is_empty());

    let mut pool = StrPoolBuilder::default();
    let s_entry = pool.intern_str("entry_fn");
    let s_helper = pool.intern_str("helper_fn");
    let s_vt_a = pool.intern_str("vtable$A");
    let s_dead_swap = pool.intern_str("dead_swap");
    let s_typed_alloc = pool.intern_str("mires_typed_alloc");
    let s_vec_resize = pool.intern_str("vec_resize");
    let s_drop_vec = pool.intern_str("drop_vec");
    let s_zst_all = pool.intern_str("zst_all_fn");
    let s_vt_send = pool.intern_str("vtable$Send");

    let dep = PartFieldRefCallDep {
        callee: s_helper,
        arg_idx: 2,
        needs_no_ret: true,
    };
    let item_full = ItemHeapFact {
        name: s_entry,
        kind: ItemKind::Fn,
        flags: FLAG_IS_ROOT | FLAG_HAS_FUNC_ENTRY | FLAG_IS_JIR_FUNC | FLAG_HAS_INT_TO_PTR,
        std_op: Some(StandardOperation::TypedAlloc),
        item_refs: vec![s_helper, s_vt_a],
        dead_intrinsic_fallbacks: vec![s_dead_swap],
        bv_direct_refs: vec![s_helper],
        unsize_vtable_queries: vec![(TypeId(7), Some(def_b)), (TypeId(8), None)],
        jir_callees: vec![
            HeapCalleeEdge {
                callee: s_helper,
                guard: HeapCalleeGuard::Always,
            },
            HeapCalleeEdge {
                callee: s_typed_alloc,
                guard: HeapCalleeGuard::StandardCall(StandardOperation::TypedAlloc),
            },
            HeapCalleeEdge {
                callee: s_vec_resize,
                guard: HeapCalleeGuard::VecResizeTa,
            },
            HeapCalleeEdge {
                callee: s_drop_vec,
                guard: HeapCalleeGuard::DropMask(DROP_SKIP_NSTR | DROP_SKIP_NVEC),
            },
        ],
        packed_arr_candidates: vec![TypeId(10)],
        packed_arr_disqualified: vec![TypeId(11)],
        box_acc: Some(Box::new(CompactBoxScanAcc::from_box_acc(&acc))),
        field_ref_params: vec![PartFieldRefParamSummary {
            param_idx: 0,
            deps_may_ret: vec![dep],
            deps_no_ret: Some(vec![dep]),
        }],
        addr_free_ref_params: vec![PartAddrFreeParamSummary {
            param_idx: 1,
            deps_may_ret: vec![dep],
            deps_no_ret: None,
            unsize_deps_may_ret: vec![AddrFreeUnsizeDep {
                concrete: TypeId(7),
                peeled: TypeId(7),
                principal: def_b,
                is_deep: true,
            }],
            unsize_deps_no_ret: None,
        }],
        pending_field_slot_borrows: vec![PartPendingFieldSlotBorrow {
            key: FieldSlotKey::Int(IntWidth::W32, false),
            containers: CompactBoxedSet::from_boxed_set(&boxed_set),
            deps: vec![dep],
        }],
        raw_alloc: Some(Box::new(PartRawAllocSummary {
            direct_return_carrier: Some(RawAllocCarrier::StructField {
                adt_def: def_a,
                field_idx: 2,
            }),
            has_locally_initialized_alloc: true,
            call_sites: vec![PartRawAllocCallSite {
                callee: s_helper,
                if_direct_ptr: CallSiteHandling::ByteInitialized,
                if_struct_fields: vec![
                    (
                        def_b,
                        0,
                        CallSiteHandling::Forwards(RawAllocCarrier::DirectPtr),
                    ),
                    (def_c, 1, CallSiteHandling::EscapesUninitialized),
                ],
            }],
            addr_taken_callees: vec![s_vt_a],
            param0_non_scalar_unscale_size: Some(24),
            catch_unwind_checks: vec![(s_helper, 24)],
        })),
    };
    acc.dyn_unsized_zsts = TrackedSet::All;
    let item_all_zst = ItemHeapFact {
        name: s_zst_all,
        kind: ItemKind::Fn,
        flags: FLAG_HAS_FUNC_ENTRY | FLAG_IS_JIR_FUNC,
        std_op: None,
        item_refs: Vec::new(),
        dead_intrinsic_fallbacks: Vec::new(),
        bv_direct_refs: Vec::new(),
        unsize_vtable_queries: Vec::new(),
        jir_callees: Vec::new(),
        packed_arr_candidates: Vec::new(),
        packed_arr_disqualified: Vec::new(),
        box_acc: Some(Box::new(CompactBoxScanAcc::from_box_acc(&acc))),
        field_ref_params: Vec::new(),
        addr_free_ref_params: Vec::new(),
        pending_field_slot_borrows: Vec::new(),
        raw_alloc: None,
    };

    let facts = PartitionHeapFacts {
        allocator_provider: AllocatorProvider::Default,
        has_native_type_candidate: false,
        str_pool: pool.strs,
        items: vec![item_full, item_all_zst],
        vtables: vec![
            (TypeId(7), Some(def_b), s_vt_a),
            (TypeId(8), None, s_vt_send),
        ],
        referenced_adt_defs: vec![def_a, def_b, def_c],
        referenced_adt_types: vec![TypeId(7), TypeId(8)],
        referenced_non_adt_keys: vec![non_adt_tuple],
        referenced_zst_keys: vec![ZstKey::Unit, ZstKey::Adt(def_a)],
        referenced_arr_vec_types: vec![TypeId(10)],
        referenced_smi_vec_types: vec![TypeId(12)],
        referenced_unboxed_box_types: vec![TypeId(13)],
        ptr_world_items: BTreeMap::new(),
        vec_int_types: BTreeMap::new(),
        rc_retype_types: BTreeMap::new(),
        unowned_vec_consumers: BTreeMap::new(),
        item_vec_tys: BTreeMap::new(),
        item_rc_slice_tys: BTreeMap::new(),
        offset0_only_params: BTreeMap::from([(
            0,
            vec![PartOffset0ParamSummary {
                param_idx: 0,
                writes: true,
                deps: vec![(s_vt_a, 0)],
            }],
        )]),
        std_crate_ids: vec![1, 2],
        smi_arr_adt_contained: BTreeMap::from([(0, vec![TypeId(12)])]),
        smi_arr_cloned: BTreeMap::from([(0, vec![TypeId(12)])]),
        smi_arr_disqualified: BTreeMap::new(),
        unboxed_box_candidates: BTreeMap::from([(
            0,
            vec![(
                TypeId(13),
                UnboxedBoxMeta {
                    pointee_def: def_a,
                    inner_boxes: vec![TypeId(13)],
                },
            )],
        )]),
        unboxed_box_disqualified: BTreeMap::new(),
        bare_arr_disqualified: BTreeMap::from([(0, vec![TypeId(10)])]),
    };

    let bytes1 = facts.to_wire_bytes();
    let bytes2 = facts.to_wire_bytes();
    assert_eq!(bytes1, bytes2, "serialization must be deterministic");
    assert_eq!(PartitionHeapFacts::from_wire_bytes(&bytes1), Some(facts));

    // Fail-closed corruption checks.
    assert_eq!(PartitionHeapFacts::from_wire_bytes(&[]), None);
    assert_eq!(
        PartitionHeapFacts::from_wire_bytes(&bytes1[..bytes1.len() / 2]),
        None
    );
    let mut trailing = bytes1.clone();
    trailing.push(0xAA);
    assert_eq!(PartitionHeapFacts::from_wire_bytes(&trailing), None);

    // Wrong schema version.
    let mut wrong_schema = bytes1;
    wrong_schema[0] = (PARTITION_HEAP_FACTS_SCHEMA + 1) as u8;
    assert_eq!(PartitionHeapFacts::from_wire_bytes(&wrong_schema), None);

    // Corrupt unknown flag bit / invalid DropMask / out-of-bounds pool index.
    let bad_flag_wire: WirePartitionHeapFacts = (
        PARTITION_HEAP_FACTS_SCHEMA,
        AllocatorProvider::Default,
        false,
        (vec![JsName::from("x")], Vec::new(), Vec::new()),
        vec![(
            (
                0,
                ItemKind::Fn,
                !ALL_VALID_FLAGS,
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                None,
            ),
        )],
        Vec::new(),
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        Vec::new(),
    );
    let bad_flag_bytes = postcard::to_allocvec(&bad_flag_wire).unwrap();
    assert_eq!(PartitionHeapFacts::from_wire_bytes(&bad_flag_bytes), None);

    let bad_drop_wire: WirePartitionHeapFacts = (
        PARTITION_HEAP_FACTS_SCHEMA,
        AllocatorProvider::Default,
        false,
        (vec![JsName::from("x")], Vec::new(), Vec::new()),
        vec![(
            (
                0,
                ItemKind::Fn,
                0,
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
            (
                vec![(0, 3, None, 0x08)],
                Vec::new(),
                Vec::new(),
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                None,
            ),
        )],
        Vec::new(),
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        Vec::new(),
    );
    let bad_drop_bytes = postcard::to_allocvec(&bad_drop_wire).unwrap();
    assert_eq!(PartitionHeapFacts::from_wire_bytes(&bad_drop_bytes), None);

    let oob_pool_wire: WirePartitionHeapFacts = (
        PARTITION_HEAP_FACTS_SCHEMA,
        AllocatorProvider::Default,
        false,
        (Vec::new(), Vec::new(), Vec::new()),
        vec![(
            (
                99,
                ItemKind::Fn,
                0,
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                None,
            ),
        )],
        Vec::new(),
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        Vec::new(),
    );
    let oob_pool_bytes = postcard::to_allocvec(&oob_pool_wire).unwrap();
    assert_eq!(PartitionHeapFacts::from_wire_bytes(&oob_pool_bytes), None);

    let bad_raw_alloc_wire: WirePartitionHeapFacts = (
        PARTITION_HEAP_FACTS_SCHEMA,
        AllocatorProvider::Default,
        false,
        (vec![JsName::from("x")], Vec::new(), Vec::new()),
        vec![(
            (
                0,
                ItemKind::Fn,
                0,
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                None,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Some((
                    Some((9, 0, 0)),
                    false,
                    Vec::new(),
                    Vec::new(),
                    None,
                    Vec::new(),
                )),
            ),
        )],
        Vec::new(),
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        Vec::new(),
    );
    let bad_raw_alloc_bytes = postcard::to_allocvec(&bad_raw_alloc_wire).unwrap();
    assert_eq!(
        PartitionHeapFacts::from_wire_bytes(&bad_raw_alloc_bytes),
        None
    );
}

#[test]
fn parity_clean_tier_a_multi_partition_without_sibling_decoding() {
    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let str_def = DefinitionId {
        crate_id: 2,
        local_hash: 10,
    };
    let vec_def = DefinitionId {
        crate_id: 2,
        local_hash: 11,
    };
    let str_ty = TypeId(3);
    let vec_ty = TypeId(4);
    let p_u8_ty = TypeId(5);
    let s_str = interns.intern_str("String");
    let s_vec = interns.intern_str("Vec");
    let f_vec = interns.intern_str("vec");
    let f_buf = interns.intern_str("buf");
    let hook_alloc = interns.intern_str("alloc$alloc$mires_typed_alloc");
    let hook_str = interns.intern_str("alloc$string$mires_str_new");
    let hook_vec = interns.intern_str("alloc$vec$mires_vec_new");
    let rc_alloc = interns.intern_str("alloc$rc$Rc$alloc_slice");
    let raw_alloc = interns.intern_str("__rustc$__rust_alloc");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_struct_desc(
        3,
        str_def,
        s_str,
        vec![FieldDescriptor {
            key: FieldKey::Name(f_vec),
            ty: vec_ty,
            offset: 0,
        }],
        12,
        StructMeta {
            candidate: StructCandidate::String,
            ..StructMeta::default()
        },
    ));
    interns.types.insert(mk_struct_desc(
        4,
        vec_def,
        s_vec,
        vec![FieldDescriptor {
            key: FieldKey::Name(f_buf),
            ty: u8_ty,
            offset: 0,
        }],
        12,
        StructMeta {
            candidate: StructCandidate::Vec(HeapAllocator::Global),
            ..StructMeta::default()
        },
    ));
    interns
        .types
        .insert(mk_ptr_desc(5, u8_ty, true, true, PointerForm::Slot));
    let interns = Arc::new(interns);

    // Partition 0: entry calls intercepted typed-heap, native-String, and native-Vec hooks.
    let mk_direct_call = |link: StrId, sem: CallSemantic| Op {
        result: None,
        origin: NO_ORIGIN,
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                link_name: link,
            },
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: sem,
        },
    };
    let entry_clean_func = mk_func(
        1,
        Vec::new(),
        Vec::new(),
        unit_ty,
        vec![
            mk_direct_call(
                hook_alloc,
                CallSemantic::Standard(StandardOperation::TypedAlloc),
            ),
            mk_direct_call(
                hook_str,
                CallSemantic::Standard(StandardOperation::NativeStrNew),
            ),
            mk_direct_call(
                hook_vec,
                CallSemantic::Standard(StandardOperation::NativeVecNew),
            ),
        ],
        Vec::new(),
        RTerm::Return(None),
    );
    let entry_with_rc_func = mk_func(
        1,
        Vec::new(),
        Vec::new(),
        unit_ty,
        vec![
            mk_direct_call(
                hook_alloc,
                CallSemantic::Standard(StandardOperation::TypedAlloc),
            ),
            mk_direct_call(
                hook_str,
                CallSemantic::Standard(StandardOperation::NativeStrNew),
            ),
            mk_direct_call(
                hook_vec,
                CallSemantic::Standard(StandardOperation::NativeVecNew),
            ),
            mk_direct_call(rc_alloc, CallSemantic::Ordinary),
        ],
        Vec::new(),
        RTerm::Return(None),
    );
    // Partition 1: `alloc::rc` calls raw `__rust_alloc` -> `*mut u8` (RC-only -> non_rc stays
    // false, while `raw_alloc_reachable` becomes true!).
    let rc_func = mk_func(
        2,
        Vec::new(),
        Vec::new(),
        unit_ty,
        vec![Op {
            result: Some(ValueId(0)),
            origin: NO_ORIGIN,
            kind: OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 99,
                    },
                    symbol: raw_alloc,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        }],
        vec![ValueDef {
            ty: p_u8_ty,
            origin: NO_ORIGIN,
            carrier: Carrier::Baseline,
        }],
        RTerm::Return(None),
    );
    // Partition 2: fallback bodies for intercepted hooks (dead under Tier A; if wrongly
    // followed, they would poison `non_rc_raw_alloc`, `string_internally_accessed`, and
    // `vec_internally_accessed`!).
    let hook_alloc_func = rc_func.clone();
    let hook_str_func = mk_func(
        4,
        vec![ValueId(0)],
        vec![str_ty],
        unit_ty,
        vec![Op {
            result: Some(ValueId(1)),
            origin: NO_ORIGIN,
            kind: OpKind::Field {
                base: ValueId(0),
                variant: None,
                field: 0,
            },
        }],
        vec![
            ValueDef {
                ty: str_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: vec_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(None),
    );
    let hook_vec_func = mk_func(
        5,
        vec![ValueId(0)],
        vec![vec_ty],
        unit_ty,
        vec![Op {
            result: Some(ValueId(1)),
            origin: NO_ORIGIN,
            kind: OpKind::Field {
                base: ValueId(0),
                variant: None,
                field: 0,
            },
        }],
        vec![
            ValueDef {
                ty: vec_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: u8_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(None),
    );

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("entry"),
        mk_fn_item(FnItemSpec {
            name: "entry",
            crate_name: "app",
            debug_path: "app::entry",
            root: true,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &[
                "alloc$alloc$mires_typed_alloc",
                "alloc$string$mires_str_new",
                "alloc$vec$mires_vec_new",
            ],
            crate_id: 10,
            local_hash: 1,
        }),
    );
    table.insert(
        JsName::from("alloc$rc$Rc$alloc_slice"),
        mk_fn_item(FnItemSpec {
            name: "alloc$rc$Rc$alloc_slice",
            crate_name: "alloc",
            debug_path: "alloc::rc::Rc::alloc_slice",
            root: false,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &["__rustc$__rust_alloc"],
            crate_id: 2,
            local_hash: 2,
        }),
    );
    table.insert(
        JsName::from("alloc$alloc$mires_typed_alloc"),
        mk_fn_item(FnItemSpec {
            name: "alloc$alloc$mires_typed_alloc",
            crate_name: "alloc",
            debug_path: "alloc::alloc::mires_typed_alloc",
            root: false,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Standard(StandardOperation::TypedAlloc),
            refs: &["__rustc$__rust_alloc"],
            crate_id: 2,
            local_hash: 3,
        }),
    );
    table.insert(
        JsName::from("alloc$string$mires_str_new"),
        mk_fn_item(FnItemSpec {
            name: "alloc$string$mires_str_new",
            crate_name: "alloc",
            debug_path: "alloc::string::mires_str_new",
            root: false,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Standard(StandardOperation::NativeStrNew),
            refs: &[],
            crate_id: 2,
            local_hash: 4,
        }),
    );
    table.insert(
        JsName::from("alloc$vec$mires_vec_new"),
        mk_fn_item(FnItemSpec {
            name: "alloc$vec$mires_vec_new",
            crate_name: "alloc",
            debug_path: "alloc::vec::mires_vec_new",
            root: false,
            provider: AllocatorProvider::Default,
            interns,
            semantic: BodySemantic::Standard(StandardOperation::NativeVecNew),
            refs: &[],
            crate_id: 2,
            local_hash: 5,
        }),
    );
    table.insert(
        JsName::from("__rustc$__rust_alloc"),
        mk_alloc_item("__rustc$__rust_alloc", AllocatorProvider::Default),
    );

    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::from("entry"), Ok(entry_clean_func));
    funcs.insert(JsName::from("alloc$rc$Rc$alloc_slice"), Ok(rc_func));
    funcs.insert(
        JsName::from("alloc$alloc$mires_typed_alloc"),
        Ok(hook_alloc_func),
    );
    funcs.insert(
        JsName::from("alloc$string$mires_str_new"),
        Ok(hook_str_func),
    );
    funcs.insert(JsName::from("alloc$vec$mires_vec_new"), Ok(hook_vec_func));

    let partitions = vec![
        vec![JsName::from("entry")],
        vec![JsName::from("alloc$rc$Rc$alloc_slice")],
        vec![
            JsName::from("alloc$alloc$mires_typed_alloc"),
            JsName::from("alloc$string$mires_str_new"),
            JsName::from("alloc$vec$mires_vec_new"),
            JsName::from("__rustc$__rust_alloc"),
        ],
    ];
    // Variant 1: Pure Tier-A (all hooks intercepted, no raw alloc reachable -> plain_box_only).
    let solved = assert_full_parity(
        &table,
        &funcs,
        &partitions,
        &speed_opts(),
        ParityConfig::default(),
    );
    assert_eq!(solved.byte_views, ByteViewPlan::ProxyFreeElideScalar);
    assert_eq!(solved.analysis.typed_heap_mode, TypedHeapMode::Unregistered);
    assert!(solved.analysis.plan.typed_heap_enabled());
    assert!(solved.analysis.plan.native_vec_enabled());
    assert!(solved.analysis.plan.native_string_enabled());
    assert!(!solved.analysis.plan.raw_alloc_reachable());
    assert!(!solved.analysis.plan.non_rc_raw_alloc_reachable());
    assert!(solved.analysis.plain_box_only);
    assert!(!solved.analysis.plan.any_boxed());
    assert!(solved.analysis.plan.boxed_defs().is_empty());
    assert!(!solved.needs_tier_a_isolation);

    // Variant 2: RC-only raw alloc (`alloc::rc` calls `__rust_alloc`) keeps `Unregistered` and
    // `non_rc_raw_alloc_reachable = false` without needing Tier-A isolation.
    table
        .get_mut(&JsName::from("entry"))
        .unwrap()
        .refs
        .insert(JsName::from("alloc$rc$Rc$alloc_slice"));
    funcs.insert(JsName::from("entry"), Ok(entry_with_rc_func));
    let solved_rc = assert_full_parity(
        &table,
        &funcs,
        &partitions,
        &speed_opts(),
        ParityConfig::default(),
    );
    assert_eq!(solved_rc.byte_views, ByteViewPlan::ProxyFreeElideScalar);
    assert_eq!(
        solved_rc.analysis.typed_heap_mode,
        TypedHeapMode::Unregistered
    );
    assert!(solved_rc.analysis.plan.typed_heap_enabled());
    assert!(solved_rc.analysis.plan.native_vec_enabled());
    assert!(solved_rc.analysis.plan.native_string_enabled());
    assert!(solved_rc.analysis.plan.raw_alloc_reachable());
    assert!(!solved_rc.analysis.plan.non_rc_raw_alloc_reachable());
    assert!(!solved_rc.analysis.plain_box_only);
    assert!(!solved_rc.needs_tier_a_isolation);
}

#[test]
fn parity_specific_boxed_adts_cross_partition_field_ref_and_narrow_slice_hash() {
    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    let i32_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let adt_a_ty = TypeId(4);
    let adt_b_ty = TypeId(5);
    let adt_c_ty = TypeId(6);
    let ref_a_ty = TypeId(7);
    let raw_a_ty = TypeId(8);
    let ref_b_ty = TypeId(9);
    let ref_c_ty = TypeId(10);
    let ref_i32_ty = TypeId(11);
    let raw_i32_ty = TypeId(12);
    let bool_ty = TypeId(13);

    let def_a = DefinitionId {
        crate_id: 10,
        local_hash: 100,
    };
    let def_b = DefinitionId {
        crate_id: 10,
        local_hash: 101,
    };
    let def_c = DefinitionId {
        crate_id: 11,
        local_hash: 102,
    };
    let s_a = interns.intern_str("AdtA");
    let s_b = interns.intern_str("AdtB");
    let s_c = interns.intern_str("AdtC");
    let f_x = interns.intern_str("x");
    let f_y = interns.intern_str("y");
    let safe_reader_sym = interns.intern_str("safe_read_i32");
    let part1_entry_sym = interns.intern_str("part1_observe");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(13, TypeKind::Bool, 1, false));
    for (tid, def, sname) in [(4, def_a, s_a), (5, def_b, s_b), (6, def_c, s_c)] {
        interns.types.insert(mk_struct_desc(
            tid,
            def,
            sname,
            vec![
                FieldDescriptor {
                    key: FieldKey::Name(f_x),
                    ty: i32_ty,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(f_y),
                    ty: i32_ty,
                    offset: 4,
                },
            ],
            8,
            StructMeta::default(),
        ));
    }
    interns
        .types
        .insert(mk_ptr_desc(7, adt_a_ty, false, false, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(8, adt_a_ty, true, false, PointerForm::Slot));
    interns
        .types
        .insert(mk_ptr_desc(9, adt_b_ty, false, false, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(10, adt_c_ty, false, false, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(11, i32_ty, false, false, PointerForm::Slot));
    interns
        .types
        .insert(mk_ptr_desc(12, i32_ty, true, false, PointerForm::Slot));

    // Build two distinct Interns so Partition 1 does NOT reference `def_a` (for cache-slice test).
    let mut interns_p0 = interns.clone();
    interns_p0.types = interns.types.clone();
    let mut interns_p1 = Interns::new();
    let _ = interns_p1.intern_str("AdtC");
    let f_x_p1 = interns_p1.intern_str("x");
    let f_y_p1 = interns_p1.intern_str("y");
    let s_c_p1 = interns_p1.intern_str("AdtC");
    interns_p1
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns_p1.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns_p1
        .types
        .insert(mk_desc(13, TypeKind::Bool, 1, false));
    interns_p1.types.insert(mk_struct_desc(
        6,
        def_c,
        s_c_p1,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(f_x_p1),
                ty: i32_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_y_p1),
                ty: i32_ty,
                offset: 4,
            },
        ],
        8,
        StructMeta::default(),
    ));
    interns_p1
        .types
        .insert(mk_ptr_desc(10, adt_c_ty, false, false, PointerForm::Thin));
    interns_p1
        .types
        .insert(mk_ptr_desc(11, i32_ty, false, false, PointerForm::Slot));
    interns_p1
        .types
        .insert(mk_ptr_desc(12, i32_ty, true, false, PointerForm::Slot));

    let interns_p0 = Arc::new(interns_p0);
    let interns_p1 = Arc::new(interns_p1);

    // Partition 0 (`entry`):
    // 1. Casts `&AdtA -> *const AdtA -> usize` (exposes address => `def_a` boxed).
    // 2. Borrows `&(*b).x` (`&i32`) and passes it to cross-partition `safe_read_i32(&i32) -> i32`.
    //    Because `safe_read_i32` only derefs its `&i32` param and returns `i32` (not the ref),
    //    `def_b` must NOT become boxed even though Partition 1 observes `*const i32` ordering!
    // 3. Calls `part1_observe(&AdtC)`.
    let entry_func = mk_func(
        1,
        vec![ValueId(0), ValueId(1), ValueId(2)],
        vec![ref_a_ty, ref_b_ty, ref_c_ty],
        unit_ty,
        vec![
            Op {
                result: Some(ValueId(3)),
                origin: NO_ORIGIN,
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: ref_a_ty,
                    to: raw_a_ty,
                },
            },
            Op {
                result: Some(ValueId(4)),
                origin: NO_ORIGIN,
                kind: OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(3),
                    from: raw_a_ty,
                    to: usize_ty,
                },
            },
            Op {
                result: Some(ValueId(5)),
                origin: NO_ORIGIN,
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(1)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: i32_ty,
                        },
                    ],
                    mutable: false,
                },
            },
            Op {
                result: Some(ValueId(6)),
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 11,
                                local_hash: 2,
                            },
                            instantiation: 0,
                        },
                        link_name: safe_reader_sym,
                    },
                    args: vec![ValueId(5)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
            Op {
                result: None,
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 11,
                                local_hash: 3,
                            },
                            instantiation: 0,
                        },
                        link_name: part1_entry_sym,
                    },
                    args: vec![ValueId(2)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
        ],
        vec![
            ValueDef {
                ty: ref_a_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ref_b_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ref_c_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: raw_a_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: usize_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ref_i32_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: i32_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(None),
    );

    // Partition 1 (`safe_read_i32`): only derefs `&i32` and returns `i32`.
    let safe_read_func = mk_func(
        2,
        vec![ValueId(0)],
        vec![ref_i32_ty],
        i32_ty,
        vec![Op {
            result: Some(ValueId(1)),
            origin: NO_ORIGIN,
            kind: OpKind::Deref(ValueId(0)),
        }],
        vec![
            ValueDef {
                ty: ref_i32_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: i32_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(Some(ValueId(1))),
    );

    // Partition 1 (`part1_observe`): takes `&raw const (*c).x` and compares `<` (observing
    // `FieldSlotKey::Int(W32, true)` -> marks `def_c` boxed, NOT `def_b`!).
    let part1_observe_func = mk_func(
        3,
        vec![ValueId(0)],
        vec![ref_c_ty],
        bool_ty,
        vec![
            Op {
                result: Some(ValueId(1)),
                origin: NO_ORIGIN,
                kind: OpKind::RawView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: i32_ty,
                        },
                    ],
                    mutable: false,
                },
            },
            Op {
                result: Some(ValueId(2)),
                origin: NO_ORIGIN,
                kind: OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: ValueId(1),
                    r: ValueId(1),
                    ty: raw_i32_ty,
                },
            },
        ],
        vec![
            ValueDef {
                ty: ref_c_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: raw_i32_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: bool_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(Some(ValueId(2))),
    );

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("entry"),
        mk_fn_item(FnItemSpec {
            name: "entry",
            crate_name: "crate_a",
            debug_path: "crate_a::entry",
            root: true,
            provider: AllocatorProvider::Default,
            interns: interns_p0,
            semantic: BodySemantic::Ordinary,
            refs: &["safe_read_i32", "part1_observe"],
            crate_id: 10,
            local_hash: 1,
        }),
    );
    table.insert(
        JsName::from("safe_read_i32"),
        mk_fn_item(FnItemSpec {
            name: "safe_read_i32",
            crate_name: "crate_b",
            debug_path: "crate_b::safe_read_i32",
            root: false,
            provider: AllocatorProvider::Default,
            interns: interns_p1.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &[],
            crate_id: 11,
            local_hash: 2,
        }),
    );
    table.insert(
        JsName::from("part1_observe"),
        mk_fn_item(FnItemSpec {
            name: "part1_observe",
            crate_name: "crate_b",
            debug_path: "crate_b::part1_observe",
            root: false,
            provider: AllocatorProvider::Default,
            interns: interns_p1,
            semantic: BodySemantic::Ordinary,
            refs: &[],
            crate_id: 11,
            local_hash: 3,
        }),
    );

    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::from("entry"), Ok(entry_func));
    funcs.insert(JsName::from("safe_read_i32"), Ok(safe_read_func));
    funcs.insert(JsName::from("part1_observe"), Ok(part1_observe_func));

    let partitions = vec![
        vec![JsName::from("entry")],
        vec![JsName::from("safe_read_i32"), JsName::from("part1_observe")],
    ];
    let solved = assert_full_parity(
        &table,
        &funcs,
        &partitions,
        &speed_opts(),
        ParityConfig::default(),
    );
    assert!(!solved.analysis.plan.boxed_defs().is_all());
    assert!(solved.analysis.plan.any_boxed());
    assert!(solved.analysis.plan.boxed_defs().contains(&def_a));
    assert!(solved.analysis.plan.boxed_defs().contains(&def_c));
    assert!(
        !solved.analysis.plan.boxed_defs().contains(&def_b),
        "cross-partition safe_read_i32 must keep AdtB out of boxed_defs: {:?}",
        solved.analysis.plan.boxed_defs()
    );

    // Narrow Stage 2 cache-slice hashing isolation check:
    // Mutating an ADT in `boxed_defs` that Partition 1 does NOT reference (`def_a` or `def_x`)
    // must NOT change Partition 1's slice hash, while mutating `def_c` MUST change it.
    let std_crate_ids = collect_std_crate_ids(&table);
    let pfacts = scan_partitions_isolated(&table, &funcs, &partitions, &std_crate_ids, None);
    let p1_facts = &pfacts[1];
    let hash_of = |plan: &HeapPlan| {
        let mut h = Hasher128::new();
        hash_partition_heap_slice(
            &mut h,
            p1_facts,
            plan,
            solved.byte_views,
            solved.analysis.plain_box_only,
            solved.analysis.has_int_to_ptr,
        );
        h.finish()
    };
    let base_hash = hash_of(&solved.analysis.plan);

    let mut with_unrelated = solved.analysis.plan.clone();
    with_unrelated.boxed_defs.insert(DefinitionId {
        crate_id: 999,
        local_hash: 42,
    });
    assert_eq!(
        hash_of(&with_unrelated),
        base_hash,
        "adding an unrelated boxed ADT in crate A must not invalidate crate B's slice key"
    );

    let mut without_def_c = solved.analysis.plan.clone();
    without_def_c
        .boxed_defs
        .exact_mut()
        .expect("exact boxed_defs")
        .remove(&def_c);
    assert_ne!(
        hash_of(&without_def_c),
        base_hash,
        "changing a boxed ADT referenced by crate B must invalidate crate B's slice key"
    );
}

#[test]
fn parity_fat_str_decoupled_native_string() {
    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    let interns = Arc::new(interns);

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("entry"),
        mk_fn_item(FnItemSpec {
            name: "entry",
            crate_name: "app",
            debug_path: "app::entry",
            root: true,
            provider: AllocatorProvider::Default,
            interns,
            semantic: BodySemantic::Ordinary,
            refs: &[],
            crate_id: 10,
            local_hash: 1,
        }),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(
        JsName::from("entry"),
        Ok(mk_func(
            1,
            Vec::new(),
            Vec::new(),
            unit_ty,
            Vec::new(),
            Vec::new(),
            RTerm::Return(None),
        )),
    );
    let partitions = vec![vec![JsName::from("entry")]];

    let decoupled = assert_full_parity(
        &table,
        &funcs,
        &partitions,
        &speed_opts(),
        ParityConfig {
            fat_str: true,
            ..ParityConfig::default()
        },
    );
    assert!(decoupled.analysis.plan.fat_str());
    assert!(
        decoupled.analysis.plan.native_string_enabled(),
        "fat_str=true with string_provenance_observed=false must keep native_string_enabled=true"
    );

    let observed = assert_full_parity(
        &table,
        &funcs,
        &partitions,
        &speed_opts(),
        ParityConfig {
            fat_str: true,
            string_provenance_observed: true,
            ..ParityConfig::default()
        },
    );
    assert!(observed.analysis.plan.fat_str());
    assert!(
        !observed.analysis.plan.native_string_enabled(),
        "fat_str=true with string_provenance_observed=true must disable native_string_enabled"
    );
}

#[test]
fn parity_non_rc_raw_alloc_blk_registered_vs_off() {
    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let s_wide = interns.intern_str("Wide");
    let f0 = interns.intern_str("a");
    let wide_ty = TypeId(4);
    let p_wide_ty = TypeId(5);
    let p_u8_ty = TypeId(6);
    let raw_alloc_sym = interns.intern_str("__rustc$__rust_alloc");
    let raw_dealloc_sym = interns.intern_str("__rustc$__rust_dealloc");
    let helper_sym = interns.intern_str("part1_helper");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_struct_desc(
        4,
        DefinitionId {
            crate_id: 10,
            local_hash: 50,
        },
        s_wide,
        vec![FieldDescriptor {
            key: FieldKey::Name(f0),
            ty: u32_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    ));
    interns
        .types
        .insert(mk_ptr_desc(5, wide_ty, true, true, PointerForm::Slot));
    interns
        .types
        .insert(mk_ptr_desc(6, u8_ty, true, true, PointerForm::Slot));
    let interns = Arc::new(interns);

    // Entry passing an unknown-provenance parameter pointer to `__rust_dealloc`:
    // unisolated non-RC raw dealloc (fails `verify_tier_a_isolation` cleanly!).
    let entry_dealloc_param = mk_func(
        1,
        vec![ValueId(0), ValueId(1)],
        vec![p_wide_ty, p_u8_ty],
        p_u8_ty,
        vec![
            Op {
                result: None,
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 98,
                        },
                        symbol: raw_dealloc_sym,
                    },
                    args: vec![ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
            Op {
                result: Some(ValueId(2)),
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 11,
                                local_hash: 2,
                            },
                            instantiation: 0,
                        },
                        link_name: helper_sym,
                    },
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
        ],
        vec![
            ValueDef {
                ty: p_wide_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: p_u8_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: p_u8_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(Some(ValueId(2))),
    );
    // Entry whose raw alloc is completely isolated (`__rust_alloc() -> p`, `__rust_dealloc(p)`):
    // conservative solve without isolation fails closed to `BlkRegistered` with
    // `needs_tier_a_isolation = true`, while exact isolation upgrades to `Unregistered`.
    let entry_isolated_alloc = mk_func(
        1,
        vec![ValueId(0)],
        vec![p_wide_ty],
        p_u8_ty,
        vec![
            Op {
                result: Some(ValueId(1)),
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 99,
                        },
                        symbol: raw_alloc_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
            Op {
                result: None,
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 98,
                        },
                        symbol: raw_dealloc_sym,
                    },
                    args: vec![ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
            Op {
                result: Some(ValueId(2)),
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 11,
                                local_hash: 2,
                            },
                            instantiation: 0,
                        },
                        link_name: helper_sym,
                    },
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
        ],
        vec![
            ValueDef {
                ty: p_wide_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: p_u8_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: p_u8_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(Some(ValueId(2))),
    );
    let clean_helper = mk_func(
        2,
        vec![ValueId(0)],
        vec![p_wide_ty],
        p_u8_ty,
        Vec::new(),
        vec![ValueDef {
            ty: p_wide_ty,
            origin: NO_ORIGIN,
            carrier: Carrier::Baseline,
        }],
        RTerm::Return(None),
    );
    // Case B helper: non-scalar `*mut Wide -> *mut u8` escaping to return -> `RawByteDerefs`
    // + non-RC raw alloc -> `TypedHeapMode::Off`!
    let dirty_helper = mk_func(
        2,
        vec![ValueId(0)],
        vec![p_wide_ty],
        p_u8_ty,
        vec![Op {
            result: Some(ValueId(1)),
            origin: NO_ORIGIN,
            kind: OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: ValueId(0),
                from: p_wide_ty,
                to: p_u8_ty,
            },
        }],
        vec![
            ValueDef {
                ty: p_wide_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: p_u8_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(Some(ValueId(1))),
    );

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("entry"),
        mk_fn_item(FnItemSpec {
            name: "entry",
            crate_name: "app",
            debug_path: "app::entry",
            root: true,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &[
                "__rustc$__rust_alloc",
                "__rustc$__rust_dealloc",
                "part1_helper",
            ],
            crate_id: 10,
            local_hash: 1,
        }),
    );
    table.insert(
        JsName::from("part1_helper"),
        mk_fn_item(FnItemSpec {
            name: "part1_helper",
            crate_name: "lib_b",
            debug_path: "lib_b::part1_helper",
            root: false,
            provider: AllocatorProvider::Default,
            interns,
            semantic: BodySemantic::Ordinary,
            refs: &[],
            crate_id: 11,
            local_hash: 2,
        }),
    );
    table.insert(
        JsName::from("__rustc$__rust_alloc"),
        mk_alloc_item("__rustc$__rust_alloc", AllocatorProvider::Default),
    );
    table.insert(
        JsName::from("__rustc$__rust_dealloc"),
        mk_alloc_item("__rustc$__rust_dealloc", AllocatorProvider::Default),
    );
    let partitions = vec![
        vec![JsName::from("entry")],
        vec![
            JsName::from("part1_helper"),
            JsName::from("__rustc$__rust_alloc"),
            JsName::from("__rustc$__rust_dealloc"),
        ],
    ];

    // Case A: Unisolated non-RC raw dealloc + clean byte views -> Stage 1 requests exact
    // Tier-A isolation (no Catch-22 bailout on `!raw_byte_derefs`), and exact isolation still
    // fails closed to `BlkRegistered` for an unisolated raw dealloc parameter.
    let mut funcs_clean = BTreeMap::new();
    funcs_clean.insert(JsName::from("entry"), Ok(entry_dealloc_param.clone()));
    funcs_clean.insert(JsName::from("part1_helper"), Ok(clean_helper));
    let solved_blk = assert_full_parity(
        &table,
        &funcs_clean,
        &partitions,
        &speed_opts(),
        ParityConfig {
            exact_iso: ExactIsoMode::Skip,
            ..ParityConfig::default()
        },
    );
    assert!(solved_blk.needs_tier_a_isolation);
    assert!(solved_blk.raw_alloc_non_rc_pre_iso);
    assert_eq!(solved_blk.byte_views, ByteViewPlan::ProxyFreeElideScalar);
    assert_eq!(
        solved_blk.analysis.typed_heap_mode,
        TypedHeapMode::BlkRegistered
    );
    assert!(!solved_blk.analysis.plan.typed_heap_enabled());
    assert!(!solved_blk.analysis.plan.native_vec_enabled());
    assert!(solved_blk.analysis.plan.native_string_enabled());

    // Case B: Unisolated non-RC raw dealloc + `RawByteDerefs` -> `TypedHeapMode::Off` (both
    // conservative and exact parity with monolithic).
    let mut funcs_dirty = BTreeMap::new();
    funcs_dirty.insert(JsName::from("entry"), Ok(entry_dealloc_param));
    funcs_dirty.insert(JsName::from("part1_helper"), Ok(dirty_helper.clone()));
    let solved_off = assert_full_parity(
        &table,
        &funcs_dirty,
        &partitions,
        &speed_opts(),
        ParityConfig::default(),
    );
    assert_eq!(solved_off.byte_views, ByteViewPlan::RawByteDerefs);
    assert_eq!(solved_off.analysis.typed_heap_mode, TypedHeapMode::Off);
    assert!(!solved_off.analysis.plan.typed_heap_enabled());
    assert!(!solved_off.analysis.plan.native_vec_enabled());
    assert!(solved_off.analysis.plan.native_string_enabled());

    // Case C: Isolated non-RC raw alloc+dealloc with `RawByteDerefs` -> conservative `None`
    // fails closed to `Off` with `needs_tier_a_isolation = true`, while exact isolation proves
    // `(false, false)` and upgrades to `Unregistered` matching monolithic 100%.
    let mut funcs_iso = BTreeMap::new();
    funcs_iso.insert(JsName::from("entry"), Ok(entry_isolated_alloc));
    funcs_iso.insert(JsName::from("part1_helper"), Ok(dirty_helper));
    let std_crate_ids = collect_std_crate_ids(&table);
    let pfacts = scan_partitions_isolated(&table, &funcs_iso, &partitions, &std_crate_ids, None);
    let pref: Vec<&PartitionHeapFacts> = pfacts.iter().collect();
    let conservative = solve_heap_and_byte_views_from_partition_facts(
        &pref,
        &speed_opts(),
        false,
        false,
        &BTreeMap::new(),
        None,
    );
    assert!(conservative.needs_tier_a_isolation);
    assert_eq!(conservative.byte_views, ByteViewPlan::RawByteDerefs);
    assert_eq!(conservative.analysis.typed_heap_mode, TypedHeapMode::Off);
    let exact = assert_full_parity(
        &table,
        &funcs_iso,
        &partitions,
        &speed_opts(),
        ParityConfig::default(),
    );
    assert_eq!(exact.byte_views, ByteViewPlan::RawByteDerefs);
    assert_eq!(exact.analysis.typed_heap_mode, TypedHeapMode::Unregistered);
    let _ = unit_ty;
}

#[test]
fn parity_pod_flat_eliminates_byte_retype_and_raw_byte_derefs() {
    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let pod_ty = TypeId(3);
    let p_u8 = TypeId(4);
    let p_pod = TypeId(5);
    let helper_sym = interns.intern_str("pod_cast_helper");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Tuple(vec![u8_ty, u8_ty, u8_ty, u8_ty]),
        4,
        true,
    ));
    interns
        .types
        .insert(mk_ptr_desc(4, u8_ty, true, true, PointerForm::Slot));
    interns
        .types
        .insert(mk_ptr_desc(5, pod_ty, true, true, PointerForm::Slot));
    let interns = Arc::new(interns);

    let entry_func = mk_func(
        1,
        vec![ValueId(0)],
        vec![p_u8],
        p_u8,
        vec![Op {
            result: Some(ValueId(1)),
            origin: NO_ORIGIN,
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 11,
                            local_hash: 2,
                        },
                        instantiation: 0,
                    },
                    link_name: helper_sym,
                },
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        }],
        vec![
            ValueDef {
                ty: p_u8,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: p_u8,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(Some(ValueId(1))),
    );
    // Partition 1 casts `*mut u8 -> *mut (u8,u8,u8,u8)` and back to `*mut u8` (escaping to ret).
    let helper_func = mk_func(
        2,
        vec![ValueId(0)],
        vec![p_u8],
        p_u8,
        vec![
            Op {
                result: Some(ValueId(1)),
                origin: NO_ORIGIN,
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: p_u8,
                    to: p_pod,
                },
            },
            Op {
                result: Some(ValueId(2)),
                origin: NO_ORIGIN,
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(1),
                    from: p_pod,
                    to: p_u8,
                },
            },
        ],
        vec![
            ValueDef {
                ty: p_u8,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: p_pod,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: p_u8,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(Some(ValueId(2))),
    );

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("entry"),
        mk_fn_item(FnItemSpec {
            name: "entry",
            crate_name: "app",
            debug_path: "app::entry",
            root: true,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &["pod_cast_helper"],
            crate_id: 10,
            local_hash: 1,
        }),
    );
    table.insert(
        JsName::from("pod_cast_helper"),
        mk_fn_item(FnItemSpec {
            name: "pod_cast_helper",
            crate_name: "lib_b",
            debug_path: "lib_b::pod_cast_helper",
            root: false,
            provider: AllocatorProvider::Default,
            interns,
            semantic: BodySemantic::Ordinary,
            refs: &[],
            crate_id: 11,
            local_hash: 2,
        }),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::from("entry"), Ok(entry_func));
    funcs.insert(JsName::from("pod_cast_helper"), Ok(helper_func));
    let partitions = vec![
        vec![JsName::from("entry")],
        vec![JsName::from("pod_cast_helper")],
    ];

    // Without PodFlat: RawByteDerefs + byte-retype candidate disables Tier A (`Off`).
    let without_pod = assert_full_parity(
        &table,
        &funcs,
        &partitions,
        &speed_opts(),
        ParityConfig::default(),
    );
    assert_eq!(without_pod.byte_views, ByteViewPlan::RawByteDerefs);
    assert!(without_pod.any_byte_retype_candidate);
    assert_eq!(without_pod.analysis.typed_heap_mode, TypedHeapMode::Off);

    // With PodFlat selecting `pod_ty`: eliminates BOTH RawByteDerefs AND byte-retype!
    let mut layouts = BTreeMap::new();
    layouts.insert(
        pod_ty,
        PodFlatLayout {
            elem: PodFlatElem::U8,
            len: 4,
            depth: 1,
            fields: (0..4)
                .map(|offset| PodFlatFieldKind::ByteLeaf { offset })
                .collect(),
            nested_pod_flat: Vec::new(),
        },
    );
    let pod_flat = PodFlatPlan::from_layouts(layouts);
    let with_pod = assert_full_parity(
        &table,
        &funcs,
        &partitions,
        &speed_opts(),
        ParityConfig {
            pod_flat: Some(&pod_flat),
            ..ParityConfig::default()
        },
    );
    assert_eq!(with_pod.byte_views, ByteViewPlan::ProxyFreeElideScalar);
    assert!(!with_pod.any_byte_retype_candidate);
    assert!(!with_pod.needs_tier_a_isolation);
    assert_eq!(
        with_pod.analysis.typed_heap_mode,
        TypedHeapMode::Unregistered
    );
    assert!(with_pod.analysis.plan.native_vec_enabled());
    assert!(with_pod.analysis.plan.native_string_enabled());
    let _ = unit_ty;
}

#[test]
fn parity_cross_partition_vtable_unsize_and_partition_array_params() {
    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let conc_def = DefinitionId {
        crate_id: 10,
        local_hash: 60,
    };
    let trait_def = DefinitionId {
        crate_id: 11,
        local_hash: 70,
    };
    let conc_ty = TypeId(3);
    let dyn_ty = TypeId(4);
    let ref_conc = TypeId(5);
    let ref_dyn = TypeId(6);
    let arr_ty = TypeId(7);
    let ref_arr = TypeId(8);
    let p_u8 = TypeId(9);
    let s_conc = interns.intern_str("Impl");
    let f_v = interns.intern_str("v");
    let method_sym = interns.intern_str("trait_method_alloc");
    let raw_dealloc_sym = interns.intern_str("__rustc$__rust_dealloc");
    let unknown_callee = interns.intern_str("cross_part_callee");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_struct_desc(
        3,
        conc_def,
        s_conc,
        vec![FieldDescriptor {
            key: FieldKey::Name(f_v),
            ty: u8_ty,
            offset: 0,
        }],
        1,
        StructMeta::default(),
    ));
    interns.types.insert(TypeDescriptor {
        id: dyn_ty,
        name: None,
        kind: TypeKind::Dynamic {
            principal: Some(trait_def),
            auto: Vec::new(),
        },
        layout: LayoutFacts::unknown(false),
        js: JsFacts::plain(dyn_ty),
    });
    interns
        .types
        .insert(mk_ptr_desc(5, conc_ty, false, false, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(6, dyn_ty, false, false, PointerForm::FatDyn));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Array {
            element: u8_ty,
            length: 8,
        },
        8,
        true,
    ));
    interns
        .types
        .insert(mk_ptr_desc(8, arr_ty, false, false, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(9, u8_ty, true, true, PointerForm::Slot));
    let interns = Arc::new(interns);

    // Partition 0: unsizes `&Impl -> &dyn Trait` WITHOUT listing `vtable$Impl` in `item.refs`!
    let entry_func = mk_func(
        1,
        vec![ValueId(0)],
        vec![ref_conc],
        ref_dyn,
        vec![Op {
            result: Some(ValueId(1)),
            origin: NO_ORIGIN,
            kind: OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: ValueId(0),
                from: ref_conc,
                to: ref_dyn,
            },
        }],
        vec![
            ValueDef {
                ty: ref_conc,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ref_dyn,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(Some(ValueId(1))),
    );
    // Partition 2: trait method calls `__rust_dealloc(param)` (unisolated non-RC raw dealloc
    // with clean byte views -> `TypedHeapMode::BlkRegistered`).
    let method_func = mk_func(
        2,
        vec![ValueId(0)],
        vec![p_u8],
        unit_ty,
        vec![Op {
            result: None,
            origin: NO_ORIGIN,
            kind: OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 98,
                    },
                    symbol: raw_dealloc_sym,
                },
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        }],
        vec![ValueDef {
            ty: p_u8,
            origin: NO_ORIGIN,
            carrier: Carrier::Baseline,
        }],
        RTerm::Return(None),
    );

    // Partition 1: `Body::Vtable` referencing `trait_method_alloc`.
    let vtable_id = ItemId {
        definition: DefinitionId {
            crate_id: 11,
            local_hash: 71,
        },
        instantiation: 0,
    };
    let vtable_body = Body::Vtable(VtableBody {
        item: vtable_id,
        concrete: conc_ty,
        trait_ref: Some(trait_def),
        drop_in_place: None,
        size: 1,
        align: NonZeroU64::new(1).unwrap(),
        methods: vec![VtableMethod::Method(DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 12,
                    local_hash: 2,
                },
                instantiation: 0,
            },
            link_name: method_sym,
        })],
    });
    let vtable_summary =
        ItemSummary::synthetic_available(JsName::from("vtable$Impl"), Some(vtable_id))
            .with_kind(ItemKind::Vtable)
            .with_linkage(Linkage::internal());
    let vtable_item = LinkItem {
        name: JsName::from("vtable$Impl"),
        kind: ItemKind::Vtable,
        crate_name: "lib_vt".to_owned(),
        debug_path: "vtable<Impl as Trait>".to_owned(),
        js: String::new(),
        refs: BTreeSet::from([JsName::from("trait_method_alloc")]),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Default,
        jir: LinkJir::from_decoded(
            vtable_summary,
            vtable_body,
            OriginTable::empty(StrId(0)),
            interns.clone(),
        ),
    };

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("entry"),
        mk_fn_item(FnItemSpec {
            name: "entry",
            crate_name: "app",
            debug_path: "app::entry",
            root: true,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &[],
            crate_id: 10,
            local_hash: 1,
        }),
    );
    table.insert(JsName::from("vtable$Impl"), vtable_item);
    table.insert(
        JsName::from("trait_method_alloc"),
        mk_fn_item(FnItemSpec {
            name: "trait_method_alloc",
            crate_name: "lib_impl",
            debug_path: "lib_impl::method",
            root: false,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &["__rustc$__rust_dealloc"],
            crate_id: 12,
            local_hash: 2,
        }),
    );
    table.insert(
        JsName::from("__rustc$__rust_dealloc"),
        mk_alloc_item("__rustc$__rust_dealloc", AllocatorProvider::Default),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::from("entry"), Ok(entry_func));
    funcs.insert(JsName::from("trait_method_alloc"), Ok(method_func));

    let partitions = vec![
        vec![JsName::from("entry")],
        vec![JsName::from("vtable$Impl")],
        vec![
            JsName::from("trait_method_alloc"),
            JsName::from("__rustc$__rust_dealloc"),
        ],
    ];
    let solved = assert_full_parity(
        &table,
        &funcs,
        &partitions,
        &speed_opts(),
        ParityConfig::default(),
    );
    assert!(
        solved.raw_alloc_non_rc_pre_iso,
        "cross-partition PointerCoercion vtable must pull trait_method_alloc's raw dealloc"
    );
    assert_eq!(solved.byte_views, ByteViewPlan::ProxyFreeElideScalar);
    assert_eq!(
        solved.analysis.typed_heap_mode,
        TypedHeapMode::BlkRegistered
    );

    // Also verify `compute_partition_array_params` treats unknown cross-partition callees
    // conservatively (`0`).
    let pure_leaf = mk_func(
        10,
        vec![ValueId(0)],
        vec![ref_arr],
        unit_ty,
        Vec::new(),
        vec![ValueDef {
            ty: ref_arr,
            origin: NO_ORIGIN,
            carrier: Carrier::Baseline,
        }],
        RTerm::Return(None),
    );
    let calls_unknown = mk_func(
        11,
        vec![ValueId(0)],
        vec![ref_arr],
        unit_ty,
        vec![Op {
            result: None,
            origin: NO_ORIGIN,
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 99,
                            local_hash: 1,
                        },
                        instantiation: 0,
                    },
                    link_name: unknown_callee,
                },
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        }],
        vec![ValueDef {
            ty: ref_arr,
            origin: NO_ORIGIN,
            carrier: Carrier::Baseline,
        }],
        RTerm::Return(None),
    );
    table.insert(
        JsName::from("pure_leaf"),
        mk_fn_item(FnItemSpec {
            name: "pure_leaf",
            crate_name: "app",
            debug_path: "app::pure_leaf",
            root: false,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &[],
            crate_id: 10,
            local_hash: 10,
        }),
    );
    table.insert(
        JsName::from("calls_unknown"),
        mk_fn_item(FnItemSpec {
            name: "calls_unknown",
            crate_name: "app",
            debug_path: "app::calls_unknown",
            root: false,
            provider: AllocatorProvider::Default,
            interns,
            semantic: BodySemantic::Ordinary,
            refs: &[],
            crate_id: 10,
            local_hash: 11,
        }),
    );
    funcs.insert(JsName::from("pure_leaf"), Ok(pure_leaf));
    funcs.insert(JsName::from("calls_unknown"), Ok(calls_unknown));
    let own = BTreeSet::from([JsName::from("pure_leaf"), JsName::from("calls_unknown")]);
    let (id_free, _win) = compute_partition_array_params(&table, &funcs, &own, None);
    assert_eq!(id_free.get("pure_leaf").copied(), Some(1u64));
    assert!(
        !id_free.contains_key("calls_unknown"),
        "unknown cross-partition callee must conservatively disqualify array param: {id_free:?}"
    );
}

#[test]
fn addr_free_ref_params_slice_hash_tracks_relevant_and_ignores_unrelated() {
    let mut pool = StrPoolBuilder::default();
    let s_entry = pool.intern_str("app$entry");
    let s_callee = pool.intern_str("app$callee");
    let facts = PartitionHeapFacts {
        allocator_provider: AllocatorProvider::Default,
        has_native_type_candidate: false,
        str_pool: pool.strs,
        items: vec![ItemHeapFact {
            name: s_entry,
            kind: ItemKind::Fn,
            flags: FLAG_IS_ROOT | FLAG_HAS_FUNC_ENTRY | FLAG_IS_JIR_FUNC,
            std_op: None,
            item_refs: vec![s_callee],
            dead_intrinsic_fallbacks: Vec::new(),
            bv_direct_refs: Vec::new(),
            unsize_vtable_queries: Vec::new(),
            jir_callees: vec![HeapCalleeEdge {
                callee: s_callee,
                guard: HeapCalleeGuard::Always,
            }],
            packed_arr_candidates: Vec::new(),
            packed_arr_disqualified: Vec::new(),
            box_acc: None,
            field_ref_params: Vec::new(),
            addr_free_ref_params: Vec::new(),
            pending_field_slot_borrows: Vec::new(),
            raw_alloc: None,
        }],
        vtables: Vec::new(),
        referenced_adt_defs: Vec::new(),
        referenced_adt_types: Vec::new(),
        referenced_non_adt_keys: Vec::new(),
        referenced_zst_keys: Vec::new(),
        referenced_arr_vec_types: Vec::new(),
        referenced_smi_vec_types: Vec::new(),
        referenced_unboxed_box_types: Vec::new(),
        ptr_world_items: BTreeMap::new(),
        vec_int_types: BTreeMap::new(),
        rc_retype_types: BTreeMap::new(),
        unowned_vec_consumers: BTreeMap::new(),
        item_vec_tys: BTreeMap::new(),
        item_rc_slice_tys: BTreeMap::new(),
        offset0_only_params: BTreeMap::new(),
        std_crate_ids: Vec::new(),
        smi_arr_adt_contained: BTreeMap::new(),
        smi_arr_cloned: BTreeMap::new(),
        smi_arr_disqualified: BTreeMap::new(),
        unboxed_box_candidates: BTreeMap::new(),
        unboxed_box_disqualified: BTreeMap::new(),
        bare_arr_disqualified: BTreeMap::new(),
    };

    let hash_of = |heap: &HeapPlan| {
        let mut h = Hasher128::new();
        hash_partition_heap_slice(&mut h, &facts, heap, ByteViewPlan::default(), false, false);
        h.finish()
    };

    let base = HeapPlan::default();
    let h_base = hash_of(&base);

    let mut unrelated = base.clone();
    unrelated
        .addr_free_ref_params
        .no_addr_no_ret
        .insert(JsName::from("other_crate$unrelated"), 0b11);
    assert_eq!(
        hash_of(&unrelated),
        h_base,
        "unrelated callee in addr_free_ref_params must not invalidate partition cache key"
    );

    let mut relevant = base.clone();
    relevant
        .addr_free_ref_params
        .no_addr_no_ret
        .insert(JsName::from("app$callee"), 0b1);
    assert_ne!(
        hash_of(&relevant),
        h_base,
        "partition-referenced callee in addr_free_ref_params must invalidate partition cache key"
    );

    let mut unrelated_off0 = base.clone();
    unrelated_off0
        .addr_free_ref_params
        .offset0_only_rw
        .insert(JsName::from("other_crate$unrelated"), 0b1);
    assert_eq!(
        hash_of(&unrelated_off0),
        h_base,
        "unrelated callee in offset0_only_rw must not invalidate partition cache key"
    );

    let mut relevant_off0 = base.clone();
    relevant_off0
        .addr_free_ref_params
        .offset0_only_rw
        .insert(JsName::from("app$callee"), 0b1);
    assert_ne!(
        hash_of(&relevant_off0),
        h_base,
        "partition-referenced callee in offset0_only_rw must invalidate partition cache key"
    );

    let mut with_std_crate = base;
    with_std_crate.std_crate_ids.insert(42);
    assert_ne!(
        hash_of(&with_std_crate),
        h_base,
        "std_crate_ids change must invalidate partition cache key"
    );
}

#[test]
fn parity_raw_byte_initialized_cross_partition_wire_round_trip_and_fail_closed() {
    let mut interns = Interns::new();
    let s_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
    let s_write_bytes = interns.intern_str("write_bytes");
    let s_alloc_wrap = interns.intern_str("app$alloc_wrap");
    let s_table = interns.intern_str("Table");
    let s_ctrl = interns.intern_str("ctrl");

    let t_unit = TypeId(1);
    let t_u8 = TypeId(2);
    let t_usize = TypeId(3);
    let t_u64 = TypeId(4);
    let t_u8_mut = TypeId(5);
    let t_u64_mut = TypeId(6);
    let t_u8_slice = TypeId(7);
    let t_u8_slice_mut = TypeId(8);
    let t_table = TypeId(9);

    let table_def = DefinitionId {
        crate_id: 10,
        local_hash: 90,
    };
    let wrap_def = DefinitionId {
        crate_id: 10,
        local_hash: 2,
    };
    let alloc_def = DefinitionId {
        crate_id: 1,
        local_hash: 1,
    };

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        false,
    ));
    interns
        .types
        .insert(mk_ptr_desc(5, t_u8, true, true, PointerForm::Slot));
    interns
        .types
        .insert(mk_ptr_desc(6, t_u64, true, true, PointerForm::Slot));
    let mut d_slice = mk_desc(7, TypeKind::Slice(t_u8), 0, true);
    d_slice.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap());
    interns.types.insert(d_slice);
    interns.types.insert(mk_ptr_desc(
        8,
        t_u8_slice,
        true,
        true,
        PointerForm::FatSlice,
    ));
    interns.types.insert(mk_struct_desc(
        9,
        table_def,
        s_table,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_ctrl),
            ty: t_u8_mut,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    ));
    let interns = Arc::new(interns);

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: NO_ORIGIN,
    };
    let mk_op = |res: Option<u32>, kind: OpKind| Op {
        result: res.map(ValueId),
        kind,
        origin: NO_ORIGIN,
    };

    // Partition 1: `app$alloc_wrap` allocates via `__rust_alloc` and returns `Table { ctrl }`.
    let f_wrap = mk_func(
        2,
        vec![],
        vec![],
        t_table,
        vec![
            mk_op(
                Some(0),
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 64,
                    width: IntWidth::W32,
                }),
            ),
            mk_op(
                Some(1),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: alloc_def,
                            instantiation: 0,
                        },
                        link_name: s_alloc,
                    },
                    args: vec![ValueId(0)],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
            ),
            mk_op(
                Some(2),
                OpKind::Aggregate {
                    ty: t_table,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(1)],
                },
            ),
        ],
        vec![vdef(t_usize), vdef(t_u8_mut), vdef(t_table)],
        RTerm::Return(Some(ValueId(2))),
    );

    // Partition 2: `app$entry` calls `app$alloc_wrap`, writes 16 ctrl bytes via `write_bytes`,
    // then casts `ctrl` to `*mut u64`.
    let f_entry_init = mk_func(
        1,
        vec![],
        vec![],
        t_u64_mut,
        vec![
            mk_op(
                Some(0),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: wrap_def,
                            instantiation: 0,
                        },
                        link_name: s_alloc_wrap,
                    },
                    args: vec![],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
            ),
            mk_op(
                Some(1),
                OpKind::Field {
                    base: ValueId(0),
                    variant: None,
                    field: 0,
                },
            ),
            mk_op(
                Some(2),
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 0xff,
                    width: IntWidth::W8,
                }),
            ),
            mk_op(
                Some(3),
                OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                    bits: 16,
                    width: IntWidth::W32,
                }),
            ),
            mk_op(
                None,
                OpKind::Intrinsic {
                    name: s_write_bytes,
                    types: Vec::new(),
                    args: vec![ValueId(1), ValueId(2), ValueId(3)],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
            ),
            mk_op(
                Some(4),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(1),
                    from: t_u8_mut,
                    to: t_u64_mut,
                },
            ),
        ],
        vec![
            vdef(t_table),
            vdef(t_u8_mut),
            vdef(t_u8),
            vdef(t_usize),
            vdef(t_u64_mut),
        ],
        RTerm::Return(Some(ValueId(4))),
    );

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("app$alloc_wrap"),
        mk_fn_item(FnItemSpec {
            name: "app$alloc_wrap",
            crate_name: "app",
            debug_path: "app::alloc_wrap",
            root: false,
            provider: AllocatorProvider::Default,
            interns: Arc::clone(&interns),
            semantic: BodySemantic::Ordinary,
            refs: &["_RNvCs1_7___rustc12___rust_alloc"],
            crate_id: 10,
            local_hash: 2,
        }),
    );
    table.insert(
        JsName::from("app$entry"),
        mk_fn_item(FnItemSpec {
            name: "app$entry",
            crate_name: "app",
            debug_path: "app::entry",
            root: true,
            provider: AllocatorProvider::Default,
            interns: Arc::clone(&interns),
            semantic: BodySemantic::Ordinary,
            refs: &["app$alloc_wrap"],
            crate_id: 10,
            local_hash: 1,
        }),
    );
    table.insert(
        JsName::from("_RNvCs1_7___rustc12___rust_alloc"),
        mk_alloc_item(
            "_RNvCs1_7___rustc12___rust_alloc",
            AllocatorProvider::Default,
        ),
    );

    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("app$alloc_wrap"), Ok(f_wrap));
    funcs.insert(JsName::from("app$entry"), Ok(f_entry_init));

    let partitions = vec![
        vec![
            JsName::from("app$alloc_wrap"),
            JsName::from("_RNvCs1_7___rustc12___rust_alloc"),
        ],
        vec![JsName::from("app$entry")],
    ];
    let std_crate_ids = collect_std_crate_ids(&table);
    let opts = speed_opts();
    let native_bodies = BTreeMap::new();

    // 1. Positive cross-partition parity (with full wire encode/decode round-trip!).
    let part_facts = scan_partitions_isolated(&table, &funcs, &partitions, &std_crate_ids, None);
    let round_tripped: Vec<PartitionHeapFacts> = part_facts
        .iter()
        .map(|pf| {
            let wire = pf.to_wire_bytes();
            PartitionHeapFacts::from_wire_bytes(&wire).expect("wire round-trip")
        })
        .collect();
    let fact_refs: Vec<&PartitionHeapFacts> = round_tripped.iter().collect();
    let solved = solve_heap_and_byte_views_from_partition_facts(
        &fact_refs,
        &opts,
        false,
        false,
        &native_bodies,
        None,
    );
    let mono_bv = bv_analyze_reachable(&table, &funcs, &native_bodies, opts.roots(), None);
    assert_eq!(mono_bv, ByteViewPlan::RawByteInitialized);
    assert_eq!(
        solved.byte_views, mono_bv,
        "ThinLTO cross-partition RawByteInitialized must match whole-program 1:1"
    );

    // 2. Partition cache hash must distinguish `RawByteInitialized` from `RawByteDerefs`.
    let mut h_init = Hasher128::new();
    let mut h_full = Hasher128::new();
    hash_partition_heap_slice(
        &mut h_init,
        &round_tripped[1],
        &solved.analysis.plan,
        ByteViewPlan::RawByteInitialized,
        false,
        false,
    );
    hash_partition_heap_slice(
        &mut h_full,
        &round_tripped[1],
        &solved.analysis.plan,
        ByteViewPlan::RawByteDerefs,
        false,
        false,
    );
    assert_ne!(
        h_init.finish(),
        h_full.finish(),
        "Stage 2 slice hash must distinguish RawByteInitialized vs RawByteDerefs"
    );

    // 3. Negative cross-partition fail-closed parity: casting to `*mut u64` BEFORE writing bytes
    //    must fail closed to `ByteViewPlan::RawByteDerefs` in BOTH whole-program and ThinLTO.
    let f_entry_uninit = mk_func(
        1,
        vec![],
        vec![],
        t_u64_mut,
        vec![
            mk_op(
                Some(0),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: wrap_def,
                            instantiation: 0,
                        },
                        link_name: s_alloc_wrap,
                    },
                    args: vec![],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
            ),
            mk_op(
                Some(1),
                OpKind::Field {
                    base: ValueId(0),
                    variant: None,
                    field: 0,
                },
            ),
            mk_op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(1),
                    from: t_u8_mut,
                    to: t_u64_mut,
                },
            ),
        ],
        vec![vdef(t_table), vdef(t_u8_mut), vdef(t_u64_mut)],
        RTerm::Return(Some(ValueId(2))),
    );
    funcs.insert(JsName::from("app$entry"), Ok(f_entry_uninit));
    let part_facts_neg =
        scan_partitions_isolated(&table, &funcs, &partitions, &std_crate_ids, None);
    let rt_neg: Vec<PartitionHeapFacts> = part_facts_neg
        .iter()
        .map(|pf| PartitionHeapFacts::from_wire_bytes(&pf.to_wire_bytes()).expect("wire"))
        .collect();
    let ref_neg: Vec<&PartitionHeapFacts> = rt_neg.iter().collect();
    let solved_neg = solve_heap_and_byte_views_from_partition_facts(
        &ref_neg,
        &opts,
        false,
        false,
        &native_bodies,
        None,
    );
    let mono_neg = bv_analyze_reachable(&table, &funcs, &native_bodies, opts.roots(), None);
    assert_eq!(mono_neg, ByteViewPlan::RawByteDerefs);
    assert_eq!(solved_neg.byte_views, ByteViewPlan::RawByteDerefs);
    let _ = (t_unit, t_u8_slice_mut);
}

#[test]
fn weak_getrandom_stub_preserves_typed_heap_and_parity() {
    let mut interns = Interns::new();
    let t_unit = TypeId(1);
    let s_getrandom = interns.intern_str("__getrandom_v03_custom");
    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    let interns = Arc::new(interns);

    let entry_func = mk_func(
        1,
        vec![],
        vec![],
        t_unit,
        vec![Op {
            result: None,
            kind: OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 77,
                    },
                    symbol: s_getrandom,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            origin: NO_ORIGIN,
        }],
        vec![],
        RTerm::Return(None),
    );

    let entry_item = mk_fn_item(FnItemSpec {
        name: "app$entry",
        crate_name: "app",
        debug_path: "app::entry",
        root: true,
        provider: AllocatorProvider::Default,
        interns,
        semantic: BodySemantic::Ordinary,
        refs: &["__getrandom_v03_custom"],
        crate_id: 10,
        local_hash: 1,
    });
    let weak_stub = LinkItem {
        name: JsName::from("__getrandom_v03_custom"),
        kind: ItemKind::Fn,
        crate_name: "generated".to_owned(),
        debug_path: "mires weak fallback for `__getrandom_v03_custom`".to_owned(),
        js: "function __getrandom_v03_custom(a,b){const c=__rt.js_getrandom_bytes(a,b);return c===0?{TAG:\"Ok\",_0:void 0}:{TAG:\"Err\",_0:{_0:c}}}\n".to_owned(),
        refs: BTreeSet::from([JsName::from(crate::link::SHIM_NAMESPACE)]),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Default,
        jir: LinkJir::Synthesized,
    };

    let mut table = BTreeMap::new();
    table.insert(entry_item.name.clone(), entry_item);
    table.insert(weak_stub.name.clone(), weak_stub);
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("app$entry"), Ok(entry_func));
    let partitions = vec![
        vec![JsName::from("app$entry")],
        vec![JsName::from("__getrandom_v03_custom")],
    ];
    let opts = speed_opts();

    // 1. Weak getrandom stub must NOT set `HAS_FALLBACK_FN`: both monolithic and ThinLTO keep
    //    `TypedHeap`, `RcAllocSlice`, and `string_capacity_observed == false`, and match 1:1
    //    across wire round-trip.
    let solved = assert_full_parity(&table, &funcs, &partitions, &opts, ParityConfig::default());
    assert!(
        solved.analysis.plan.typed_heap_enabled(),
        "weak getrandom stub must not disable TypedHeap"
    );
    assert!(
        solved.analysis.plan.rc_alloc_slice_enabled(),
        "weak getrandom stub must not poison rc_alloc_slice_enabled via HAS_FALLBACK_FN"
    );
    assert!(
        !solved.analysis.plan.rc_retype_reachable(),
        "weak getrandom stub must not set rc_retype_reachable"
    );
    assert!(
        !solved.analysis.plan.string_capacity_observed(),
        "weak getrandom stub must not set string_capacity_observed via HAS_FALLBACK_FN"
    );
    let std_crate_ids = collect_std_crate_ids(&table);
    let raw_parts = scan_partitions_isolated(&table, &funcs, &partitions, &std_crate_ids, None);
    let rt_parts: Vec<PartitionHeapFacts> = raw_parts
        .iter()
        .map(|pf| PartitionHeapFacts::from_wire_bytes(&pf.to_wire_bytes()).expect("wire"))
        .collect();
    assert_eq!(
        rt_parts, raw_parts,
        "wire round-trip must preserve weak getrandom flag"
    );

    // 2. Negative control: a non-weak bodyless `ItemKind::Fn` (e.g. declined user override) MUST
    //    still set `HAS_FALLBACK_FN` and fail closed in BOTH whole-program and ThinLTO.
    let user_fallback = LinkItem {
        name: JsName::from("__getrandom_v03_custom"),
        kind: ItemKind::Fn,
        crate_name: "user_crate".to_owned(),
        debug_path: "user_crate::__getrandom_v03_custom".to_owned(),
        js: "function __getrandom_v03_custom(a,b){return {TAG:\"Ok\",_0:void 0};}\n".to_owned(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Default,
        jir: LinkJir::Synthesized,
    };
    table.insert(user_fallback.name.clone(), user_fallback);
    let solved_neg =
        assert_full_parity(&table, &funcs, &partitions, &opts, ParityConfig::default());
    assert!(
        !solved_neg.analysis.plan.rc_alloc_slice_enabled(),
        "non-weak fallback fn must still set HAS_FALLBACK_FN and disable rc_alloc_slice_enabled"
    );
    assert!(
        solved_neg.analysis.plan.rc_retype_reachable(),
        "non-weak fallback fn must still set rc_retype_reachable via HAS_FALLBACK_FN"
    );
    assert!(
        solved_neg.analysis.plan.string_capacity_observed(),
        "non-weak fallback fn must still set string_capacity_observed via HAS_FALLBACK_FN"
    );
}

#[test]
fn partition_facts_parity_for_smi_arr_vecs_and_slice_hash() {
    let mut interns = Interns::new();
    let sym_clone = interns.intern_str("alloc$vec$Vec$clone");
    let i32_ty = TypeId(1);
    let vec_i32 = TypeId(2);
    let ref_vec_i32 = TypeId(3);
    let rc_vec_ty = TypeId(4);

    let i32_desc = mk_desc(
        1,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    );
    interns.types.insert(i32_desc);
    let mut vec_desc = mk_desc(
        2,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 901,
            },
            args: vec![i32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: mires_object::jir::types::StructMeta {
                    candidate: mires_object::jir::types::StructCandidate::Vec(
                        mires_object::jir::types::HeapAllocator::Global,
                    ),
                    ..Default::default()
                },
            },
        },
        24,
        true,
    );
    vec_desc.js.is_indirect = true;
    interns.types.insert(vec_desc);
    let mut ref_desc = mk_desc(
        3,
        TypeKind::Reference {
            pointee: vec_i32,
            mutable: false,
        },
        8,
        false,
    );
    ref_desc.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(ref_desc);
    interns.types.insert(mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 902,
            },
            args: vec![vec_i32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: mires_object::jir::types::StructMeta {
                    candidate: mires_object::jir::types::StructCandidate::Rc(
                        mires_object::jir::types::HeapAllocator::Global,
                    ),
                    ..Default::default()
                },
            },
        },
        8,
        false,
    ));
    let unit_ty = TypeId(5);
    interns
        .types
        .insert(mk_desc(5, TypeKind::Tuple(Vec::new()), 0, false));
    let _ = rc_vec_ty;
    let interns = Arc::new(interns);

    let entry_func = mk_func(
        1,
        Vec::new(),
        Vec::new(),
        unit_ty,
        vec![Op {
            result: Some(ValueId(1)),
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 903,
                        },
                        instantiation: 0,
                    },
                    link_name: sym_clone,
                },
                args: vec![ValueId(0)],
                semantic: CallSemantic::Standard(StandardOperation::VecClone),
                track_caller: mires_object::jir::CallerLocation::None,
            },
        }],
        vec![
            ValueDef {
                ty: ref_vec_i32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: vec_i32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(None),
    );
    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("app$entry"),
        mk_fn_item(FnItemSpec {
            name: "app$entry",
            crate_name: "app",
            debug_path: "app::entry",
            root: true,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &[],
            crate_id: 10,
            local_hash: 1,
        }),
    );
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("app$entry"), Ok(entry_func));
    let partitions = vec![vec![JsName::from("app$entry")]];
    let opts = speed_opts();

    let solved = assert_full_parity(&table, &funcs, &partitions, &opts, ParityConfig::default());
    assert!(
        solved.analysis.plan.is_smi_arr_vec(&interns.types, vec_i32),
        "partition_facts must match monolithic smi_arr_vec_types selection"
    );

    // Wire round-trip + Section 12 partition slice hash sensitivity.
    let std_crate_ids = collect_std_crate_ids(&table);
    let raw_parts = scan_partitions_isolated(&table, &funcs, &partitions, &std_crate_ids, None);
    let rt_part = PartitionHeapFacts::from_wire_bytes(&raw_parts[0].to_wire_bytes())
        .expect("wire round-trip");
    assert_eq!(rt_part, raw_parts[0]);
    assert!(rt_part.referenced_smi_vec_types.contains(&vec_i32));

    let hash_of = |heap: &HeapPlan| {
        let mut h = Hasher128::new();
        hash_partition_heap_slice(
            &mut h,
            &rt_part,
            heap,
            ByteViewPlan::proxy_free_elide_scalar(),
            false,
            false,
        );
        h.finish()
    };
    let h_with = hash_of(&solved.analysis.plan);
    let without = solved.analysis.plan.with_smi_arr_vec_types(BTreeSet::new());
    let h_without = hash_of(&without);
    assert_ne!(
        h_with, h_without,
        "changing partition-referenced smi_arr_vec_types must invalidate partition heap slice hash"
    );
}

#[test]
fn partition_facts_parity_for_packed_arr_vec_intercepted_methods() {
    let mut interns = Interns::new();
    let x_key = interns.intern_str("x");
    let sym_remove = interns.intern_str("vec_remove_fallback");
    let sym_hook = interns.intern_str("alloc$vec$mires_vec_hook$h1");

    let unit_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let obj_ty = TypeId(4);
    let vec_ty = TypeId(5);
    let ref_vec_ty = TypeId(6);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_struct_desc(
        4,
        DefinitionId {
            crate_id: 9,
            local_hash: 401,
        },
        x_key,
        vec![FieldDescriptor {
            key: FieldKey::Name(x_key),
            ty: u32_ty,
            offset: 0,
        }],
        8,
        StructMeta::default(),
    ));
    let mut vec_desc = mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 402,
            },
            args: vec![obj_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: x_key,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..Default::default()
                },
            },
        },
        24,
        true,
    );
    vec_desc.js.is_indirect = true;
    interns.types.insert(vec_desc);
    interns
        .types
        .insert(mk_ptr_desc(6, vec_ty, false, true, PointerForm::Thin));
    let interns = Arc::new(interns);

    let entry_func = mk_func(
        1,
        Vec::new(),
        Vec::new(),
        unit_ty,
        vec![
            Op {
                result: Some(ValueId(0)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 410,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_hook,
                    },
                    args: Vec::new(),
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
                    track_caller: mires_object::jir::CallerLocation::None,
                },
            },
            Op {
                result: Some(ValueId(3)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 411,
                            },
                            instantiation: 0,
                        },
                        link_name: sym_remove,
                    },
                    args: vec![ValueId(1), ValueId(2)],
                    semantic: CallSemantic::Standard(StandardOperation::VecRemove),
                    track_caller: mires_object::jir::CallerLocation::None,
                },
            },
        ],
        vec![
            ValueDef {
                ty: vec_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ref_vec_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: usize_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: obj_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(None),
    );
    let fallback_func = mk_func(
        2,
        vec![ValueId(0)],
        vec![ref_vec_ty],
        unit_ty,
        vec![Op {
            result: Some(ValueId(1)),
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 412,
                        },
                        instantiation: 0,
                    },
                    link_name: sym_hook,
                },
                args: vec![ValueId(0)],
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                track_caller: mires_object::jir::CallerLocation::None,
            },
        }],
        vec![
            ValueDef {
                ty: ref_vec_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: usize_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ],
        RTerm::Return(None),
    );

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("app$entry"),
        mk_fn_item(FnItemSpec {
            name: "app$entry",
            crate_name: "app",
            debug_path: "app::entry",
            root: true,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &["vec_remove_fallback"],
            crate_id: 10,
            local_hash: 1,
        }),
    );
    table.insert(
        JsName::from("vec_remove_fallback"),
        mk_fn_item(FnItemSpec {
            name: "vec_remove_fallback",
            crate_name: "alloc",
            debug_path: "alloc::vec::Vec::remove",
            root: false,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &[],
            crate_id: 2,
            local_hash: 2,
        }),
    );
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("app$entry"), Ok(entry_func));
    funcs.insert(JsName::from("vec_remove_fallback"), Ok(fallback_func));
    let partitions = vec![
        vec![JsName::from("app$entry")],
        vec![JsName::from("vec_remove_fallback")],
    ];
    let opts = speed_opts();

    let solved = assert_full_parity(&table, &funcs, &partitions, &opts, ParityConfig::default());
    assert!(
        solved
            .analysis
            .plan
            .is_packed_arr_vec(&interns.types, vec_ty),
        "partition_facts must skip intercepted VecRemove fallback and retain packed_arr_vec_types"
    );
}

#[test]
fn scan_partition_heap_facts_parallel_and_item_ram_cache_match_serial_bit_exact() {
    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    interns.types.insert(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let interns = Arc::new(interns);

    // Build 40 items (`>= 32` threshold) so intra-partition parallel scanning activates.
    let mut table = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    let mut part_items = Vec::new();
    for i in 0..40u64 {
        let name_str = format!("big_part$fn_{i:02}");
        let name = JsName::new(name_str.clone());
        let item = mk_fn_item(FnItemSpec {
            name: &name_str,
            crate_name: "big_crate",
            debug_path: &format!("big_crate::fn_{i:02}"),
            root: i == 0,
            provider: AllocatorProvider::Default,
            interns: Arc::clone(&interns),
            semantic: BodySemantic::Ordinary,
            refs: &[],
            crate_id: 55,
            local_hash: i + 1,
        });
        let func = mk_func(
            i + 1,
            vec![ValueId(0)],
            vec![u32_ty],
            u32_ty,
            Vec::new(),
            vec![ValueDef {
                ty: u32_ty,
                origin: NO_ORIGIN,
                carrier: Carrier::Baseline,
            }],
            RTerm::Return(Some(ValueId(0))),
        );
        table.insert(name.clone(), item);
        funcs.insert(name.clone(), Ok(func));
        part_items.push(name);
    }

    let std_ids = BTreeSet::new();
    let serial = scan_partition_heap_facts(&table, &funcs, &part_items, &std_ids, None);
    let par_no_cache = scan_partition_heap_facts_with_cache(
        &table,
        &funcs,
        &part_items,
        &std_ids,
        None,
        true,
        None,
    );
    assert_eq!(
        par_no_cache, serial,
        "intra-partition parallel heap scan must be bit-identical to serial scan"
    );

    let item_cache = crate::daemon::ItemHeapFactsMemCache::new();
    let key_for = |name: &JsName, _item: &LinkItem| {
        Some(crate::daemon::ItemHeapFactKey::from_hash(
            mires_object::jir::hash::Hash128::of(name.as_str().as_bytes()),
        ))
    };
    let cached_cold = scan_partition_heap_facts_with_cache(
        &table,
        &funcs,
        &part_items,
        &std_ids,
        None,
        true,
        Some(ItemHeapCacheLookup {
            cache: &item_cache,
            key_fn: &key_for,
        }),
    );
    assert_eq!(cached_cold, serial);
    assert_eq!(item_cache.len(), 40);

    let cached_warm = scan_partition_heap_facts_with_cache(
        &table,
        &funcs,
        &part_items,
        &std_ids,
        None,
        true,
        Some(ItemHeapCacheLookup {
            cache: &item_cache,
            key_fn: &key_for,
        }),
    );
    assert_eq!(
        cached_warm, serial,
        "per-item RAM cache warm hits must reconstruct bit-identical PartitionHeapFacts"
    );
}
