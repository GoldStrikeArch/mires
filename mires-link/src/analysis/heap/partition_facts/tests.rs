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
    // Monolithic populates `windowed_chunk_slice_params` (computed partition-locally in ThinLTO
    // Stage 2); `identity_free_array_params` MUST match monolithic bit-for-bit across partitions.
    let mut expected = mono_heap;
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
        dyn_unsized_by_principal: BTreeMap::from([(TypeId(901), boxed_set.clone())]),
        dyn_unsized_zsts_by_principal: BTreeMap::from([(
            TypeId(901),
            TrackedSet::Exact(BTreeSet::from([ZstKey::Unit, ZstKey::Adt(def_b)])),
        )]),
        dyn_unref_principals: BTreeSet::from([TypeId(902)]),
        dyn_upcast_edges: BTreeSet::from([(TypeId(901), TypeId(902))]),
        any_opaque_dyn_unref: true,
        has_identity_only_raw_ptrs: true,
        has_prefix_or_field_raw_ptrs: true,
        identity_map_key_ptrs: BoxedSet {
            boxed_defs: BTreeSet::from([def_c]),
            ..BoxedSet::default()
        },
        identity_eq_ptrs: BTreeSet::from([def_a]),
        slot_mutated: BoxedSet {
            boxed_defs: BTreeSet::from([def_b]),
            ..BoxedSet::default()
        },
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
            FieldSlotKey::Adt(def_a, super::super::boxes::SlotArgKey::None),
            FieldSlotKey::Adt(
                def_a,
                super::super::boxes::SlotArgKey::Adt(def_b, Some(def_c)),
            ),
            FieldSlotKey::PtrStr,
            FieldSlotKey::PtrSlice,
            FieldSlotKey::PtrDyn,
            FieldSlotKey::PtrAdt(def_b, super::super::boxes::SlotArgKey::None),
            FieldSlotKey::PtrAdt(
                def_b,
                super::super::boxes::SlotArgKey::Adt(def_a, Some(def_c)),
            ),
            FieldSlotKey::PtrAdt(
                def_b,
                super::super::boxes::SlotArgKey::Int(IntWidth::W32, false),
            ),
            FieldSlotKey::PtrAdt(def_b, super::super::boxes::SlotArgKey::Str),
            FieldSlotKey::PtrAdt(def_b, super::super::boxes::SlotArgKey::Dyn(Some(def_c))),
            FieldSlotKey::PtrAdt(def_b, super::super::boxes::SlotArgKey::Opaque),
            FieldSlotKey::PtrInt(IntWidth::W32, false),
            FieldSlotKey::PtrInt(IntWidth::W64, true),
            FieldSlotKey::PtrFloat(FloatWidth::F64),
            FieldSlotKey::PtrBool,
            FieldSlotKey::PtrChar,
            FieldSlotKey::PtrFn,
            FieldSlotKey::PtrTuple(2),
            FieldSlotKey::PtrArray(4),
            FieldSlotKey::PtrPtr,
            FieldSlotKey::PtrClosure(def_c),
            FieldSlotKey::PtrForeign(def_a),
            FieldSlotKey::PtrOpaque,
            FieldSlotKey::FnPtr,
            FieldSlotKey::Tuple(3),
            FieldSlotKey::Array(8),
            FieldSlotKey::Other,
        ]),
        ref_to_raw_slot_ptrs: BTreeSet::from([FieldSlotKey::Int(IntWidth::W64, true)]),
        needs_weakmap_box: BTreeSet::from([def_a, def_c]),
        raw_field_projected: boxed_set.clone(),
        adt_inline_embeds: super::super::boxes::AdtInlineEmbeds {
            known: BTreeMap::from([(def_a, BTreeSet::from([def_b]))]),
            opaque: BTreeSet::from([def_c]),
        },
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
        unsize_vtable_queries: vec![
            (
                TypeId(7),
                Some(mires_object::jir::semantic::TraitRefKey::new(def_b, 0x1234)),
            ),
            (TypeId(8), None),
        ],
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
            (
                TypeId(7),
                Some(mires_object::jir::semantic::TraitRefKey::new(def_b, 0x1234)),
                s_vt_a,
            ),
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
        drop_glues: vec![(TypeId(7), s_vt_a)],
        rc_tables: vec![vec![RcFamilyEntry {
            handle_ty: TypeId(20),
            pointee_ty: TypeId(7),
            peeled_pointee_ty: TypeId(7),
            inner_ty: Some(TypeId(21)),
            elig_non_fat: true,
            elig_fat: true,
            is_dyn_pointee: false,
            intrusive_payload_elig: true,
            pointee_has_own_drop: false,
        }]],
        item_rc_table: BTreeMap::from([(0, 0)]),
        item_rc_hooks: BTreeMap::from([
            (
                0,
                PartRcHookItem {
                    target: PartRcHookTarget::Handle(TypeId(20)),
                    drop_tys: vec![TypeId(7)],
                    is_dyn_pointee: false,
                },
            ),
            (
                1,
                PartRcHookItem {
                    target: PartRcHookTarget::Pointee {
                        pointee_ty: TypeId(7),
                        peeled_pointee_ty: TypeId(7),
                        elig_non_fat: true,
                        elig_fat: false,
                    },
                    drop_tys: vec![TypeId(7)],
                    is_dyn_pointee: false,
                },
            ),
        ]),
        item_rc_call_edges: BTreeMap::from([(
            0,
            vec![PartRcCallEdge {
                callee: s_vt_a,
                target: PartRcHookTarget::Handle(TypeId(20)),
                drop_tys: vec![TypeId(7)],
            }],
        )]),
        native_rc_audit: BTreeMap::from([(
            0,
            PartNativeRcAudit {
                all: false,
                handles: vec![TypeId(20)],
                inners: vec![TypeId(21)],
                equiv_edges: vec![(TypeId(20), TypeId(22))],
                from_vec_deps: vec![(Some(TypeId(10)), TypeId(23)), (None, TypeId(24))],
                from_string_deps: vec![TypeId(25)],
                raw_map_all: false,
                raw_map_handles: vec![TypeId(20)],
                raw_map_pointees: vec![TypeId(7)],
                raw_ptr_cast_edges: vec![(TypeId(7), TypeId(10))],
                raw_int_to_ptr_pointees: vec![TypeId(23)],
                count_obs_all: false,
                count_obs_handles: vec![TypeId(20)],
                count_obs_pointees: vec![TypeId(7)],
                intrusive_disq_all: false,
                intrusive_disq_handles: vec![TypeId(22)],
                intrusive_disq_pointees: vec![TypeId(10)],
                intrusive_raw_ptr_pointees: vec![TypeId(7)],
                whole_struct_mutated_pointees: vec![TypeId(13)],
                non_zst_raw_ptr_cast_pointees: vec![TypeId(25)],
            },
        )]),
        referenced_dyn_principals: vec![def_b],
        referenced_dyn_tys: vec![TypeId(30)],
        dyn_drop_funcs: BTreeMap::from([(
            0,
            crate::analysis::heap::containers::DynDropFuncFacts {
                fail_closed_all: false,
                disqualified: vec![def_c],
                upcast_edges: vec![(def_a, def_b)],
                disqualified_dyn_tys: vec![TypeId(31)],
                unsize_edges: vec![(TypeId(30), def_b, TypeId(40))],
                dyn_ty_upcast_edges: vec![((TypeId(32), def_a), (TypeId(30), def_b))],
                opaque_unsize_principals: vec![def_c],
            },
        )]),
        dyn_drop_vtables: BTreeMap::from([(
            1,
            crate::analysis::heap::containers::DynDropVtableFact {
                concrete: Some(TypeId(40)),
                trait_ref: Some(def_b),
                opaque: false,
                drop_deps: crate::analysis::heap::containers::VtableDropDeps {
                    always_needs_drop: false,
                    needs_native_string: true,
                    needs_unregistered_box: true,
                    needs_non_fat_rc: false,
                    req_native_vecs: vec![TypeId(10)],
                    req_unobserved_native_rcs: vec![TypeId(20)],
                    req_noop_dyn_principals: vec![def_a],
                    req_noop_dyn_tys: vec![(TypeId(32), def_a)],
                },
                super_vtables: vec![s_vt_a],
            },
        )]),
        id_free_array_params: BTreeMap::from([(
            0,
            vec![PartFieldRefParamSummary {
                param_idx: 0,
                deps_may_ret: vec![dep],
                deps_no_ret: Some(vec![dep]),
            }],
        )]),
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

    // Out-of-bounds `item_rc_table` table index and corrupt `PartRcHookTarget` tag fail closed.
    let bad_rc_v9 = postcard::to_allocvec(&(
        Vec::<(u32, Vec<u8>)>::new(),
        Vec::<(u32, Vec<u32>, bool)>::new(),
        Vec::<(u32, Vec<u32>)>::new(),
        Vec::<(u32, Vec<u32>)>::new(),
        Vec::<(u32, u32)>::new(),
        Vec::<(u32, u32, Option<u32>)>::new(),
        Vec::<(u32, Vec<(u8, bool, Vec<(u32, u8)>)>)>::new(),
        Vec::<u64>::new(),
        Vec::<u32>::new(),
        Vec::<(u32, Vec<u32>)>::new(),
        Vec::<(u32, Vec<u32>)>::new(),
        Vec::<(u32, Vec<u32>)>::new(),
        Vec::<u32>::new(),
        Vec::<(u32, Vec<(u32, u32, Vec<u32>)>)>::new(),
        Vec::<(u32, Vec<u32>)>::new(),
        (
            Vec::<(u32, Vec<u32>)>::new(),
            (
                Vec::<(u32, u32)>::new(),
                Vec::<Vec<(u32, u32, u32, Option<u32>, bool, bool)>>::new(),
                vec![(0u32, 9u32)],
                Vec::<(u32, (u8, u32, u32, bool, bool), Vec<u32>)>::new(),
                Vec::<(u32, Vec<(u32, (u8, u32, u32, bool, bool), Vec<u32>)>)>::new(),
                Vec::<(
                    u32,
                    bool,
                    Vec<u32>,
                    Vec<u32>,
                    Vec<(u32, u32)>,
                    Vec<(Option<u32>, u32)>,
                    Vec<u32>,
                )>::new(),
            ),
        ),
    ))
    .unwrap();
    let bad_rc_tbl_wire: WirePartitionHeapFacts = (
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
                None,
            ),
        )],
        Vec::new(),
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        bad_rc_v9,
    );
    let bad_rc_tbl_bytes = postcard::to_allocvec(&bad_rc_tbl_wire).unwrap();
    assert_eq!(PartitionHeapFacts::from_wire_bytes(&bad_rc_tbl_bytes), None);

    let bad_rc_tag_v9 = postcard::to_allocvec(&(
        Vec::<(u32, Vec<u8>)>::new(),
        Vec::<(u32, Vec<u32>, bool)>::new(),
        Vec::<(u32, Vec<u32>)>::new(),
        Vec::<(u32, Vec<u32>)>::new(),
        Vec::<(u32, u32)>::new(),
        Vec::<(u32, u32, Option<u32>)>::new(),
        Vec::<(u32, Vec<(u8, bool, Vec<(u32, u8)>)>)>::new(),
        Vec::<u64>::new(),
        Vec::<u32>::new(),
        Vec::<(u32, Vec<u32>)>::new(),
        Vec::<(u32, Vec<u32>)>::new(),
        Vec::<(u32, Vec<u32>)>::new(),
        Vec::<u32>::new(),
        Vec::<(u32, Vec<(u32, u32, Vec<u32>)>)>::new(),
        Vec::<(u32, Vec<u32>)>::new(),
        (
            Vec::<(u32, Vec<u32>)>::new(),
            (
                Vec::<(u32, u32)>::new(),
                Vec::<Vec<(u32, u32, u32, Option<u32>, bool, bool)>>::new(),
                Vec::<(u32, u32)>::new(),
                vec![(0u32, (9u8, 0u32, 0u32, false, false), Vec::<u32>::new())],
                Vec::<(u32, Vec<(u32, (u8, u32, u32, bool, bool), Vec<u32>)>)>::new(),
                Vec::<(
                    u32,
                    bool,
                    Vec<u32>,
                    Vec<u32>,
                    Vec<(u32, u32)>,
                    Vec<(Option<u32>, u32)>,
                    Vec<u32>,
                )>::new(),
            ),
        ),
    ))
    .unwrap();
    let bad_rc_tag_wire: WirePartitionHeapFacts = (
        PARTITION_HEAP_FACTS_SCHEMA,
        AllocatorProvider::Default,
        false,
        (vec![JsName::from("x")], Vec::new(), vec![TypeId(1)]),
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
                None,
            ),
        )],
        Vec::new(),
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        bad_rc_tag_v9,
    );
    let bad_rc_tag_bytes = postcard::to_allocvec(&bad_rc_tag_wire).unwrap();
    assert_eq!(PartitionHeapFacts::from_wire_bytes(&bad_rc_tag_bytes), None);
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
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                trait_def,
            )),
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
        trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
            trait_def,
        )),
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
        drop_glues: Vec::new(),
        rc_tables: Vec::new(),
        item_rc_table: BTreeMap::new(),
        item_rc_hooks: BTreeMap::new(),
        item_rc_call_edges: BTreeMap::new(),
        native_rc_audit: BTreeMap::new(),
        referenced_dyn_principals: Vec::new(),
        referenced_dyn_tys: Vec::new(),
        dyn_drop_funcs: BTreeMap::new(),
        dyn_drop_vtables: BTreeMap::new(),
        id_free_array_params: BTreeMap::new(),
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
fn partition_facts_parity_for_native_rc_and_narrow_slice_hash() {
    use mires_object::jir::semantic::{ConstTree, DropGlueLoop, StaticBody};
    use mires_object::jir::types::{DropKind, StructBoundaryKind};

    let mut interns = Interns::new();
    let alloc_crate = 2u64;
    let s_global = interns.intern_str("Global");
    let s_cell = interns.intern_str("Cell");
    let s_rc = interns.intern_str("Rc");
    let s_weak = interns.intern_str("Weak");
    let s_rc_inner = interns.intern_str("RcInner");
    let s_vec = interns.intern_str("Vec");
    let s_strong = interns.intern_str("strong");
    let s_weak_f = interns.intern_str("weak");
    let s_value = interns.intern_str("value");
    let s_ptr = interns.intern_str("ptr");
    let s_alloc = interns.intern_str("alloc");
    let s_buf = interns.intern_str("buf");

    let s_drop_u32 = interns.intern_str("mires_rc_drop_u32");
    let s_ptr_eq_u32 = interns.intern_str("mires_rc_ptr_eq_u32");
    let s_drop_i32 = interns.intern_str("mires_rc_drop_i32");
    let s_escape_i32 = interns.intern_str("app$escape_i32");
    let s_from_vec_u32 = interns.intern_str("mires_rc_from_vec_u32");
    let s_disq_vec_u32 = interns.intern_str("app$disq_vec_u32");
    let s_raw_alloc = interns.intern_str("__rust_alloc");

    let unit_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let i32_ty = TypeId(3);
    let slice_u32 = TypeId(4);
    let dyn_ty = TypeId(5);
    let global_ty = TypeId(6);
    let cell_usize_ty = TypeId(7);
    let ptr_unit_ty = TypeId(8);
    let ptr_mut_u32 = TypeId(9);
    let vec_u32_ty = TypeId(10);
    let ref_vec_u32 = TypeId(11);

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
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let mut slice_desc = mk_desc(4, TypeKind::Slice(u32_ty), 0, true);
    slice_desc.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap());
    interns.types.insert(slice_desc);
    let mut dyn_desc = mk_desc(
        5,
        TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                DefinitionId {
                    crate_id: 10,
                    local_hash: 77,
                },
            )),
            auto: Vec::new(),
        },
        0,
        true,
    );
    dyn_desc.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap());
    interns.types.insert(dyn_desc);
    interns.types.insert(mk_struct_desc(
        6,
        DefinitionId {
            crate_id: alloc_crate,
            local_hash: 1,
        },
        s_global,
        Vec::new(),
        0,
        StructMeta::default(),
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 2,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_cell,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    ));
    interns
        .types
        .insert(mk_ptr_desc(8, unit_ty, true, false, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(9, u32_ty, true, true, PointerForm::Thin));
    let mut vec_desc = mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 3,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_buf),
                    ty: ptr_mut_u32,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
    );
    vec_desc.layout.drop = DropKind::Own;
    interns.types.insert(vec_desc);
    interns
        .types
        .insert(mk_ptr_desc(11, vec_u32_ty, false, false, PointerForm::Thin));

    let mut next_id = 100u128;
    let mut alloc_rc_family = |interns: &mut Interns, pointee: TypeId| {
        let inner_id = TypeId(next_id);
        let ptr_inner_id = TypeId(next_id + 1);
        let rc_id = TypeId(next_id + 2);
        let weak_id = TypeId(next_id + 3);
        next_id += 4;
        let sized = interns
            .types
            .get(pointee)
            .is_some_and(|d| d.layout.is_sized());
        let inner_layout = if sized {
            LayoutFacts::sized(12, NonZeroU64::new(4).unwrap())
        } else {
            LayoutFacts::unsized_layout(8, NonZeroU64::new(4).unwrap())
        };
        let mut inner_desc = TypeDescriptor {
            id: inner_id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 200,
                },
                args: vec![pointee],
                abi: NominalAbi::C,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: cell_usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_weak_f),
                            ty: cell_usize_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: pointee,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: inner_layout,
            js: JsFacts::plain(inner_id),
        };
        inner_desc.js.is_indirect = true;
        interns.types.insert(inner_desc);

        let mut ptr_desc = mk_ptr_desc(
            ptr_inner_id.0,
            inner_id,
            true,
            false,
            if sized {
                PointerForm::Thin
            } else {
                PointerForm::FatTail
            },
        );
        if !sized {
            ptr_desc.layout = LayoutFacts::sized(8, NonZeroU64::new(4).unwrap());
        }
        interns.types.insert(ptr_desc);

        let rc_size = if sized { 4 } else { 8 };
        let mut rc_desc = mk_desc(
            rc_id.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 210,
                },
                args: vec![pointee, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner_id,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: global_ty,
                            offset: rc_size,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            rc_size,
            true,
        );
        rc_desc.layout.drop = DropKind::Own;
        interns.types.insert(rc_desc);

        let mut weak_desc = mk_desc(
            weak_id.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 220,
                },
                args: vec![pointee, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_weak,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner_id,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: global_ty,
                            offset: rc_size,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            rc_size,
            true,
        );
        weak_desc.layout.drop = DropKind::Own;
        interns.types.insert(weak_desc);
        (rc_id, weak_id, inner_id, ptr_inner_id)
    };

    let (rc_u32, weak_u32, _inner_u32, ptr_inner_u32) = alloc_rc_family(&mut interns, u32_ty);
    let (rc_i32, weak_i32, inner_i32, _) = alloc_rc_family(&mut interns, i32_ty);
    let (rc_dyn, weak_dyn, _, _) = alloc_rc_family(&mut interns, dyn_ty);
    let (rc_slice_u32, _, _, _) = alloc_rc_family(&mut interns, slice_u32);

    let ref_rc_u32 = TypeId(300);
    let ref_mut_rc_u32 = TypeId(301);
    let ref_mut_rc_i32 = TypeId(302);
    let ref_inner_i32 = TypeId(303);
    interns
        .types
        .insert(mk_ptr_desc(300, rc_u32, false, false, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(301, rc_u32, false, true, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(302, rc_i32, false, true, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(303, inner_i32, false, false, PointerForm::Thin));
    let interns = Arc::new(interns);

    let vd = |ty: TypeId| ValueDef {
        ty,
        origin: NO_ORIGIN,
        carrier: Carrier::Baseline,
    };
    let mk_sig_fn_item = |name: &str,
                          crate_name: &str,
                          root: bool,
                          sig: Signature,
                          semantic: BodySemantic,
                          refs: &[&str],
                          crate_id: u64,
                          local_hash: u64| {
        let mut item = mk_fn_item(FnItemSpec {
            name,
            crate_name,
            debug_path: name,
            root,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic,
            refs,
            crate_id,
            local_hash,
        });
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
            signature: sig,
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(item.linkage.clone());
        item.jir =
            LinkJir::from_decoded(summary, body, OriginTable::empty(StrId(0)), interns.clone());
        item
    };

    let entry_sig = Signature {
        arguments: vec![
            ref_mut_rc_u32,
            ref_rc_u32,
            ref_mut_rc_i32,
            ref_inner_i32,
            rc_i32,
            vec_u32_ty,
            ref_vec_u32,
        ],
        result: unit_ty,
        abi: AbiSignature::default(),
    };
    let entry_func = mk_func(
        1,
        vec![
            ValueId(0),
            ValueId(1),
            ValueId(2),
            ValueId(3),
            ValueId(4),
            ValueId(5),
            ValueId(6),
        ],
        entry_sig.arguments.clone(),
        unit_ty,
        vec![
            Op {
                result: None,
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: alloc_crate,
                                local_hash: 10,
                            },
                            instantiation: 0,
                        },
                        link_name: s_drop_u32,
                    },
                    args: vec![ValueId(0)],
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDrop),
                    track_caller: CallerLocation::None,
                },
            },
            Op {
                result: None,
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: alloc_crate,
                                local_hash: 11,
                            },
                            instantiation: 0,
                        },
                        link_name: s_ptr_eq_u32,
                    },
                    args: vec![ValueId(1), ValueId(1)],
                    semantic: CallSemantic::Standard(StandardOperation::RcPtrEq),
                    track_caller: CallerLocation::None,
                },
            },
            Op {
                result: None,
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: alloc_crate,
                                local_hash: 12,
                            },
                            instantiation: 0,
                        },
                        link_name: s_drop_i32,
                    },
                    args: vec![ValueId(2)],
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDrop),
                    track_caller: CallerLocation::None,
                },
            },
            Op {
                result: Some(ValueId(7)),
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 10,
                                local_hash: 13,
                            },
                            instantiation: 0,
                        },
                        link_name: s_escape_i32,
                    },
                    args: vec![ValueId(3), ValueId(4)],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
            },
            Op {
                result: Some(ValueId(8)),
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: alloc_crate,
                                local_hash: 14,
                            },
                            instantiation: 0,
                        },
                        link_name: s_from_vec_u32,
                    },
                    args: vec![ValueId(5)],
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcFromVec),
                    track_caller: CallerLocation::None,
                },
            },
            Op {
                result: None,
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 10,
                                local_hash: 15,
                            },
                            instantiation: 0,
                        },
                        link_name: s_disq_vec_u32,
                    },
                    args: vec![ValueId(6)],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
            },
        ],
        vec![
            vd(ref_mut_rc_u32),
            vd(ref_rc_u32),
            vd(ref_mut_rc_i32),
            vd(ref_inner_i32),
            vd(rc_i32),
            vd(vec_u32_ty),
            vd(ref_vec_u32),
            vd(rc_dyn),
            vd(rc_slice_u32),
        ],
        RTerm::Return(None),
    );

    let drop_u32_sig = Signature {
        arguments: vec![ref_mut_rc_u32],
        result: unit_ty,
        abi: AbiSignature::default(),
    };
    let mut drop_u32_func = mk_func(
        10,
        vec![ValueId(0)],
        vec![ref_mut_rc_u32],
        unit_ty,
        vec![Op {
            result: None,
            origin: NO_ORIGIN,
            kind: OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: alloc_crate,
                        local_hash: 999,
                    },
                    symbol: s_raw_alloc,
                },
                args: Vec::new(),
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
        }],
        vec![vd(ref_mut_rc_u32)],
        RTerm::Return(None),
    );
    drop_u32_func.item.definition.crate_id = alloc_crate;

    // `mires_rc_ptr_eq_u32` accesses `this.ptr` AND casts `*const RcInner<u32> -> *const ()`.
    let ptr_eq_sig = Signature {
        arguments: vec![ref_rc_u32, ref_rc_u32],
        result: unit_ty,
        abi: AbiSignature::default(),
    };
    let mut ptr_eq_func = mk_func(
        11,
        vec![ValueId(0), ValueId(1)],
        vec![ref_rc_u32, ref_rc_u32],
        unit_ty,
        vec![
            Op {
                result: Some(ValueId(2)),
                origin: NO_ORIGIN,
                kind: OpKind::Deref(ValueId(0)),
            },
            Op {
                result: Some(ValueId(3)),
                origin: NO_ORIGIN,
                kind: OpKind::Field {
                    base: ValueId(2),
                    variant: None,
                    field: 0,
                },
            },
            Op {
                result: Some(ValueId(4)),
                origin: NO_ORIGIN,
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(3),
                    from: ptr_inner_u32,
                    to: ptr_unit_ty,
                },
            },
        ],
        vec![
            vd(ref_rc_u32),
            vd(ref_rc_u32),
            vd(rc_u32),
            vd(ptr_inner_u32),
            vd(ptr_unit_ty),
        ],
        RTerm::Return(None),
    );
    ptr_eq_func.item.definition.crate_id = alloc_crate;

    let drop_i32_sig = Signature {
        arguments: vec![ref_mut_rc_i32],
        result: unit_ty,
        abi: AbiSignature::default(),
    };
    let mut drop_i32_func = mk_func(
        12,
        vec![ValueId(0)],
        vec![ref_mut_rc_i32],
        unit_ty,
        Vec::new(),
        vec![vd(ref_mut_rc_i32)],
        RTerm::Return(None),
    );
    drop_i32_func.item.definition.crate_id = alloc_crate;

    let escape_sig = Signature {
        arguments: vec![ref_inner_i32, rc_i32],
        result: rc_dyn,
        abi: AbiSignature::default(),
    };
    let escape_func = mk_func(
        13,
        vec![ValueId(0), ValueId(1)],
        vec![ref_inner_i32, rc_i32],
        rc_dyn,
        vec![
            Op {
                result: Some(ValueId(2)),
                origin: NO_ORIGIN,
                kind: OpKind::Deref(ValueId(0)),
            },
            Op {
                result: Some(ValueId(3)),
                origin: NO_ORIGIN,
                kind: OpKind::Field {
                    base: ValueId(2),
                    variant: None,
                    field: 0,
                },
            },
            Op {
                result: Some(ValueId(4)),
                origin: NO_ORIGIN,
                kind: OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ValueId(1),
                    from: rc_i32,
                    to: rc_dyn,
                },
            },
        ],
        vec![
            vd(ref_inner_i32),
            vd(rc_i32),
            vd(inner_i32),
            vd(cell_usize_ty),
            vd(rc_dyn),
        ],
        RTerm::Return(Some(ValueId(4))),
    );

    let from_vec_sig = Signature {
        arguments: vec![vec_u32_ty],
        result: rc_slice_u32,
        abi: AbiSignature::default(),
    };
    let mut from_vec_func = mk_func(
        14,
        vec![ValueId(0)],
        vec![vec_u32_ty],
        rc_slice_u32,
        Vec::new(),
        vec![vd(vec_u32_ty)],
        RTerm::Return(None),
    );
    from_vec_func.item.definition.crate_id = alloc_crate;

    let disq_vec_sig = Signature {
        arguments: vec![ref_vec_u32],
        result: unit_ty,
        abi: AbiSignature::default(),
    };
    let disq_vec_func = mk_func(
        15,
        vec![ValueId(0)],
        vec![ref_vec_u32],
        unit_ty,
        vec![
            Op {
                result: Some(ValueId(1)),
                origin: NO_ORIGIN,
                kind: OpKind::Deref(ValueId(0)),
            },
            Op {
                result: Some(ValueId(2)),
                origin: NO_ORIGIN,
                kind: OpKind::Field {
                    base: ValueId(1),
                    variant: None,
                    field: 0,
                },
            },
        ],
        vec![vd(ref_vec_u32), vd(vec_u32_ty), vd(ptr_mut_u32)],
        RTerm::Return(None),
    );

    let glue_u32_sig = Signature {
        arguments: vec![ptr_mut_u32],
        result: unit_ty,
        abi: AbiSignature::default(),
    };
    let mut glue_u32_func = mk_func(
        16,
        vec![ValueId(0)],
        vec![ptr_mut_u32],
        unit_ty,
        Vec::new(),
        vec![vd(ptr_mut_u32)],
        RTerm::Return(None),
    );
    glue_u32_func.item.definition.crate_id = 1;

    // Dangling `Weak::<u32>::new()` static in Partition 2 must NOT disqualify `Weak<u32>`.
    let weak_static_id = ItemId {
        definition: DefinitionId {
            crate_id: 10,
            local_hash: 17,
        },
        instantiation: 0,
    };
    let weak_static_body = Body::Static(StaticBody {
        item: weak_static_id,
        ty: weak_u32,
        init: ConstTree::Aggregate(vec![
            ConstTree::Address(u64::from(u32::MAX)),
            ConstTree::Unit,
        ]),
        mutable: false,
    });
    let weak_static_item = LinkItem {
        name: JsName::from("app$WEAK_EMPTY"),
        kind: ItemKind::Static,
        crate_name: "app".to_owned(),
        debug_path: "app::WEAK_EMPTY".to_owned(),
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Default,
        jir: LinkJir::from_decoded(
            ItemSummary::synthetic_available(JsName::from("app$WEAK_EMPTY"), Some(weak_static_id))
                .with_kind(ItemKind::Static)
                .with_linkage(Linkage::internal()),
            weak_static_body,
            OriginTable::empty(StrId(0)),
            interns.clone(),
        ),
    };

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("app$entry"),
        mk_sig_fn_item(
            "app$entry",
            "app",
            true,
            entry_sig,
            BodySemantic::Ordinary,
            &[
                "mires_rc_drop_u32",
                "mires_rc_ptr_eq_u32",
                "mires_rc_drop_i32",
                "app$escape_i32",
                "mires_rc_from_vec_u32",
                "app$disq_vec_u32",
                "app$WEAK_EMPTY",
            ],
            10,
            1,
        ),
    );
    table.insert(
        JsName::from("mires_rc_drop_u32"),
        mk_sig_fn_item(
            "mires_rc_drop_u32",
            "alloc",
            false,
            drop_u32_sig,
            BodySemantic::Standard(StandardOperation::NativeRcDrop),
            &["__rust_alloc"],
            alloc_crate,
            10,
        ),
    );
    table.insert(
        JsName::from("mires_rc_ptr_eq_u32"),
        mk_sig_fn_item(
            "mires_rc_ptr_eq_u32",
            "alloc",
            false,
            ptr_eq_sig,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            &[],
            alloc_crate,
            11,
        ),
    );
    table.insert(
        JsName::from("mires_rc_drop_i32"),
        mk_sig_fn_item(
            "mires_rc_drop_i32",
            "alloc",
            false,
            drop_i32_sig,
            BodySemantic::Standard(StandardOperation::NativeRcDrop),
            &[],
            alloc_crate,
            12,
        ),
    );
    table.insert(
        JsName::from("app$escape_i32"),
        mk_sig_fn_item(
            "app$escape_i32",
            "app",
            false,
            escape_sig,
            BodySemantic::Ordinary,
            &[],
            10,
            13,
        ),
    );
    table.insert(
        JsName::from("mires_rc_from_vec_u32"),
        mk_sig_fn_item(
            "mires_rc_from_vec_u32",
            "alloc",
            false,
            from_vec_sig,
            BodySemantic::Standard(StandardOperation::NativeRcFromVec),
            &[],
            alloc_crate,
            14,
        ),
    );
    table.insert(
        JsName::from("app$disq_vec_u32"),
        mk_sig_fn_item(
            "app$disq_vec_u32",
            "app",
            false,
            disq_vec_sig,
            BodySemantic::Ordinary,
            &[],
            10,
            15,
        ),
    );
    table.insert(
        JsName::from("drop_glue_u32"),
        mk_sig_fn_item(
            "drop_glue_u32",
            "core",
            false,
            glue_u32_sig,
            BodySemantic::DropGlue {
                ty: u32_ty,
                loop_bound: DropGlueLoop::General,
            },
            &[],
            1,
            16,
        ),
    );
    table.insert(JsName::from("app$WEAK_EMPTY"), weak_static_item);
    table.insert(
        JsName::from("__rust_alloc"),
        mk_alloc_item("__rust_alloc", AllocatorProvider::Default),
    );

    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("app$entry"), Ok(entry_func));
    funcs.insert(JsName::from("mires_rc_drop_u32"), Ok(drop_u32_func));
    funcs.insert(JsName::from("mires_rc_ptr_eq_u32"), Ok(ptr_eq_func));
    funcs.insert(JsName::from("mires_rc_drop_i32"), Ok(drop_i32_func));
    funcs.insert(JsName::from("app$escape_i32"), Ok(escape_func));
    funcs.insert(JsName::from("mires_rc_from_vec_u32"), Ok(from_vec_func));
    funcs.insert(JsName::from("app$disq_vec_u32"), Ok(disq_vec_func));
    funcs.insert(JsName::from("drop_glue_u32"), Ok(glue_u32_func));

    let partitions = vec![
        vec![JsName::from("app$entry")],
        vec![
            JsName::from("mires_rc_drop_u32"),
            JsName::from("mires_rc_ptr_eq_u32"),
            JsName::from("app$escape_i32"),
            JsName::from("app$disq_vec_u32"),
        ],
        vec![
            JsName::from("mires_rc_drop_i32"),
            JsName::from("mires_rc_from_vec_u32"),
            JsName::from("drop_glue_u32"),
            JsName::from("app$WEAK_EMPTY"),
            JsName::from("__rust_alloc"),
        ],
    ];
    let opts = speed_opts();

    let solved = assert_full_parity(&table, &funcs, &partitions, &opts, ParityConfig::default());
    let plan = &solved.analysis.plan;
    assert!(
        plan.native_rc_enabled(),
        "NativeRc must stay enabled in ThinLTO"
    );
    assert!(
        !plan.raw_alloc_reachable(),
        "skipped mires_rc_drop_u32 fallback body must NOT pull __rust_alloc into reachability"
    );
    assert!(
        !plan.rc_retype_reachable(),
        "per-type NativeRc disqualifications must NOT flip rc_retype_reachable"
    );
    assert!(
        plan.is_native_rc_ty(&interns.types, rc_u32),
        "clean Rc<u32> with RcPtrEq must stay active"
    );
    assert!(
        plan.is_native_weak_ty(&interns.types, weak_u32),
        "dangling Weak::<u32>::new() static must keep Weak<u32> active"
    );
    assert!(
        !plan.is_native_rc_ty(&interns.types, rc_i32)
            && !plan.is_native_weak_ty(&interns.types, weak_i32)
            && !plan.is_native_rc_ty(&interns.types, rc_dyn)
            && !plan.is_native_weak_ty(&interns.types, weak_dyn),
        "cross-partition RcInner<i32> escape + dyn coercion must disqualify family"
    );
    assert!(
        !plan.is_native_rc_ty(&interns.types, rc_slice_u32),
        "disqualified Vec<u32> must disqualify NativeRcFromVec target Rc<[u32]>"
    );

    // Narrow Stage 2 slice hash checks on Partition 0 (`app$entry`).
    let std_crate_ids = collect_std_crate_ids(&table);
    let raw_parts = scan_partitions_isolated(&table, &funcs, &partitions, &std_crate_ids, None);
    let hash_of = |heap: &HeapPlan| {
        let mut h = Hasher128::new();
        hash_partition_heap_slice(
            &mut h,
            &raw_parts[0],
            heap,
            ByteViewPlan::proxy_free_elide_scalar(),
            false,
            false,
        );
        h.finish()
    };
    let h_base = hash_of(plan);
    let disabled_rc = plan.clone().with_native_rc(false);
    assert_ne!(
        hash_of(&disabled_rc),
        h_base,
        "toggling HeapPlanFlags::NATIVE_RC must invalidate partition cache key"
    );

    let mut unrelated_disq = plan.clone();
    Arc::make_mut(unrelated_disq.ext.as_mut().unwrap())
        .rc_retyped
        .insert(TypeId(999_999));
    assert_eq!(
        hash_of(&unrelated_disq),
        h_base,
        "disqualifying an unrelated Rc handle must NOT invalidate partition cache key"
    );

    let mut relevant_disq = plan.clone();
    Arc::make_mut(relevant_disq.ext.as_mut().unwrap())
        .rc_retyped
        .insert(rc_u32);
    assert_ne!(
        hash_of(&relevant_disq),
        h_base,
        "disqualifying a partition-referenced Rc handle must invalidate partition cache key"
    );
}

#[test]
fn native_rc_plan_cross_partition_raw_map_count_obs_wire_roundtrip_and_narrow_hash() {
    use crate::analysis::heap::native_rc::{
        close_native_rc_plan, scan_func_for_native_rc_core, NativeRcAuditAcc, NativeRcPlan,
    };
    use crate::analysis::heap::partition_facts::hash::hash_native_rc_plan_slice;
    use crate::analysis::heap::partition_facts::solve::solve_native_rc_plan_from_partition_facts;
    use mires_object::jir::semantic::{ConstTree, GlobalReference};
    use mires_object::jir::types::{DropKind, SigAbi, SigDescriptor};

    let mut interns_raw = Interns::new();
    let alloc_crate = 2u64;
    let unit_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let i32_ty = TypeId(3);
    let str_ty = TypeId(4);
    let global_ty = TypeId(5);
    let inner_u32 = TypeId(10);
    let ptr_inner_u32 = TypeId(11);
    let rc_u32 = TypeId(12);
    let weak_u32 = TypeId(13);
    let inner_i32 = TypeId(20);
    let ptr_inner_i32 = TypeId(21);
    let rc_i32 = TypeId(22);
    let inner_str = TypeId(30);
    let ptr_inner_str = TypeId(31);
    let rc_str = TypeId(32);
    let inner_u8 = TypeId(40);
    let ptr_inner_u8 = TypeId(41);
    let rc_u8 = TypeId(42);
    let u8_ty = TypeId(43);
    let ptr_u32 = TypeId(50);
    let ptr_u8 = TypeId(51);
    let ref_rc_i32 = TypeId(52);
    let ref_rc_str = TypeId(53);
    let fn_ptr_u8 = TypeId(54);

    let s_global = interns_raw.intern_str("Global");
    let s_inner = interns_raw.intern_str("RcInner");
    let s_rc = interns_raw.intern_str("Rc");
    let s_weak = interns_raw.intern_str("Weak");
    let s_strong = interns_raw.intern_str("strong");
    let s_weak_f = interns_raw.intern_str("weak");
    let s_val = interns_raw.intern_str("value");
    let s_ptr = interns_raw.intern_str("ptr");
    let s_alloc = interns_raw.intern_str("alloc");
    let s_helper = interns_raw.intern_str("part1$helper");
    let s_from_raw_u32 = interns_raw.intern_str("mires_rc_from_raw_u32");
    let s_strong_cnt_i32 = interns_raw.intern_str("mires_rc_strong_count_i32");
    let s_as_ptr_str = interns_raw.intern_str("mires_rc_as_ptr_str");
    let s_inc_strong_u8 = interns_raw.intern_str("mires_rc_inc_strong_u8");

    let nz1 = NonZeroU64::new(1).unwrap();
    let nz4 = NonZeroU64::new(4).unwrap();
    interns_raw.types.insert(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, nz1),
        js: JsFacts::plain(unit_ty),
    });
    for (id, w, sz) in [(u32_ty, IntWidth::W32, 4), (u8_ty, IntWidth::W8, 1)] {
        interns_raw.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: w,
            },
            layout: LayoutFacts::sized(sz, if sz == 4 { nz4 } else { nz1 }),
            js: JsFacts::plain(id),
        });
    }
    interns_raw.types.insert(TypeDescriptor {
        id: i32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(i32_ty),
    });
    interns_raw.types.insert(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, nz1),
        js: JsFacts::plain(str_ty),
    });
    interns_raw.types.insert(TypeDescriptor {
        id: global_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_global,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(0, nz1),
        js: JsFacts::plain(global_ty),
    });

    let add_rc = |interns: &mut Interns,
                  pointee: TypeId,
                  inner_id: TypeId,
                  ptr_id: TypeId,
                  rc_id: TypeId,
                  weak_opt: Option<TypeId>,
                  hash_base: u64,
                  sized: bool| {
        let psz = if sized { 4 } else { 8 };
        interns.types.insert(TypeDescriptor {
            id: inner_id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: hash_base,
                },
                args: vec![pointee],
                abi: NominalAbi::C,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_weak_f),
                            ty: u32_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: pointee,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: if sized {
                LayoutFacts::sized(12, nz4)
            } else {
                LayoutFacts::unsized_layout(8, nz4)
            },
            js: JsFacts::plain(inner_id),
        });
        interns.types.insert(TypeDescriptor {
            id: ptr_id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: inner_id,
                mutable: false,
            },
            layout: LayoutFacts::sized(psz, nz4),
            js: JsFacts::plain(ptr_id),
        });
        let mut rc_desc = TypeDescriptor {
            id: rc_id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: hash_base + 1,
                },
                args: vec![pointee, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_id,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: global_ty,
                            offset: psz,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(psz, nz4),
            js: JsFacts::plain(rc_id),
        };
        rc_desc.layout.drop = DropKind::Own;
        interns.types.insert(rc_desc);
        if let Some(wk_id) = weak_opt {
            let mut wk_desc = TypeDescriptor {
                id: wk_id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: alloc_crate,
                        local_hash: hash_base + 2,
                    },
                    args: vec![pointee, global_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_weak,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_ptr),
                                ty: ptr_id,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_alloc),
                                ty: global_ty,
                                offset: psz,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(psz, nz4),
                js: JsFacts::plain(wk_id),
            };
            wk_desc.layout.drop = DropKind::Own;
            interns.types.insert(wk_desc);
        }
    };
    add_rc(
        &mut interns_raw,
        u32_ty,
        inner_u32,
        ptr_inner_u32,
        rc_u32,
        Some(weak_u32),
        10,
        true,
    );
    add_rc(
        &mut interns_raw,
        i32_ty,
        inner_i32,
        ptr_inner_i32,
        rc_i32,
        None,
        20,
        true,
    );
    add_rc(
        &mut interns_raw,
        str_ty,
        inner_str,
        ptr_inner_str,
        rc_str,
        None,
        30,
        false,
    );
    add_rc(
        &mut interns_raw,
        u8_ty,
        inner_u8,
        ptr_inner_u8,
        rc_u8,
        None,
        40,
        true,
    );
    let fn_ptr_u8_sig = interns_raw.intern_sig(SigDescriptor {
        inputs: vec![ptr_u8],
        output: unit_ty,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    for (id, kind, sz) in [
        (
            ptr_u32,
            TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: false,
            },
            4,
        ),
        (
            ptr_u8,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: false,
            },
            4,
        ),
        (
            ref_rc_i32,
            TypeKind::Reference {
                pointee: rc_i32,
                mutable: false,
            },
            4,
        ),
        (
            ref_rc_str,
            TypeKind::Reference {
                pointee: rc_str,
                mutable: false,
            },
            4,
        ),
        (fn_ptr_u8, TypeKind::FnPtr { sig: fn_ptr_u8_sig }, 4),
    ] {
        interns_raw.types.insert(TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(sz, nz4),
            js: JsFacts::plain(id),
        });
    }
    let interns = Arc::new(interns_raw);

    let vd = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: NO_ORIGIN,
    };
    let mk_item = |name: &str,
                   crate_name: &str,
                   root: bool,
                   sig: Signature,
                   sem: BodySemantic,
                   refs: &[&str],
                   cid: u64,
                   hash: u64| {
        let id = ItemId {
            definition: DefinitionId {
                crate_id: cid,
                local_hash: hash,
            },
            instantiation: 0,
        };
        let linkage = if root {
            Linkage::exported(JsName::from(name))
        } else {
            Linkage::internal()
        };
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: sem,
            signature: sig,
        });
        LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Fn,
            crate_name: crate_name.to_owned(),
            debug_path: format!("{crate_name}::{name}"),
            js: String::new(),
            refs: refs.iter().map(|&r| JsName::from(r)).collect(),
            zombies: Vec::new(),
            linkage: linkage.clone(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: LinkJir::from_decoded(
                ItemSummary::synthetic_available(JsName::from(name), Some(id))
                    .with_linkage(linkage),
                body,
                OriginTable::empty(StrId(0)),
                Arc::clone(&interns),
            ),
        }
    };

    // Partition 0 (`app$entry`): calls `Rc::<str>::as_ptr` and calls `part1$helper`.
    let entry_sig = Signature {
        arguments: vec![ptr_u32, ref_rc_i32, ref_rc_str],
        result: unit_ty,
        abi: AbiSignature::default(),
    };
    let entry_func = mk_func(
        1,
        vec![ValueId(0), ValueId(1), ValueId(2)],
        entry_sig.arguments.clone(),
        unit_ty,
        vec![
            Op {
                result: Some(ValueId(3)),
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: alloc_crate,
                                local_hash: 103,
                            },
                            instantiation: 0,
                        },
                        link_name: s_as_ptr_str,
                    },
                    args: vec![ValueId(2)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcAsPtr),
                },
            },
            Op {
                result: None,
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 10,
                                local_hash: 2,
                            },
                            instantiation: 0,
                        },
                        link_name: s_helper,
                    },
                    args: vec![ValueId(0), ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
        ],
        vec![vd(ptr_u32), vd(ref_rc_i32), vd(ref_rc_str), vd(ptr_u32)],
        RTerm::Return(None),
    );

    // Partition 1 (`part1$helper`): calls `NativeRcFromRaw(Rc<u32>)`, `NativeRcStrongCount(Rc<i32>)`,
    // and takes a function pointer to `mires_rc_inc_strong_u8` in Partition 2 via `OpKind::Const`.
    let helper_sig = Signature {
        arguments: vec![ptr_u32, ref_rc_i32],
        result: fn_ptr_u8,
        abi: AbiSignature::default(),
    };
    let inc_u8_id = ItemId {
        definition: DefinitionId {
            crate_id: alloc_crate,
            local_hash: 104,
        },
        instantiation: 0,
    };
    let helper_func = mk_func(
        2,
        vec![ValueId(0), ValueId(1)],
        helper_sig.arguments.clone(),
        fn_ptr_u8,
        vec![
            Op {
                result: Some(ValueId(2)),
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: alloc_crate,
                                local_hash: 101,
                            },
                            instantiation: 0,
                        },
                        link_name: s_from_raw_u32,
                    },
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcFromRaw),
                },
            },
            Op {
                result: Some(ValueId(3)),
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: alloc_crate,
                                local_hash: 102,
                            },
                            instantiation: 0,
                        },
                        link_name: s_strong_cnt_i32,
                    },
                    args: vec![ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcStrongCount),
                },
            },
            Op {
                result: Some(ValueId(4)),
                origin: NO_ORIGIN,
                kind: OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Function(DirectItemRef {
                        item: inc_u8_id,
                        link_name: s_inc_strong_u8,
                    }),
                    offset: 0,
                }),
            },
        ],
        vec![
            vd(ptr_u32),
            vd(ref_rc_i32),
            vd(rc_u32),
            vd(u32_ty),
            vd(fn_ptr_u8),
        ],
        RTerm::Return(Some(ValueId(4))),
    );

    let from_raw_sig = Signature {
        arguments: vec![ptr_u32],
        result: rc_u32,
        abi: AbiSignature::default(),
    };
    let strong_cnt_sig = Signature {
        arguments: vec![ref_rc_i32],
        result: u32_ty,
        abi: AbiSignature::default(),
    };
    let as_ptr_str_sig = Signature {
        arguments: vec![ref_rc_str],
        result: ptr_u32,
        abi: AbiSignature::default(),
    };
    let inc_u8_sig = Signature {
        arguments: vec![ptr_u8],
        result: unit_ty,
        abi: AbiSignature::default(),
    };

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("app$entry"),
        mk_item(
            "app$entry",
            "app",
            true,
            entry_sig,
            BodySemantic::Ordinary,
            &["mires_rc_as_ptr_str", "part1$helper"],
            10,
            1,
        ),
    );
    table.insert(
        JsName::from("part1$helper"),
        mk_item(
            "part1$helper",
            "part1",
            false,
            helper_sig,
            BodySemantic::Ordinary,
            &[
                "mires_rc_from_raw_u32",
                "mires_rc_strong_count_i32",
                "mires_rc_inc_strong_u8",
            ],
            10,
            2,
        ),
    );
    table.insert(
        JsName::from("mires_rc_from_raw_u32"),
        mk_item(
            "mires_rc_from_raw_u32",
            "alloc",
            false,
            from_raw_sig.clone(),
            BodySemantic::Standard(StandardOperation::NativeRcFromRaw),
            &[],
            alloc_crate,
            101,
        ),
    );
    table.insert(
        JsName::from("mires_rc_strong_count_i32"),
        mk_item(
            "mires_rc_strong_count_i32",
            "alloc",
            false,
            strong_cnt_sig.clone(),
            BodySemantic::Standard(StandardOperation::NativeRcStrongCount),
            &[],
            alloc_crate,
            102,
        ),
    );
    table.insert(
        JsName::from("mires_rc_as_ptr_str"),
        mk_item(
            "mires_rc_as_ptr_str",
            "alloc",
            false,
            as_ptr_str_sig.clone(),
            BodySemantic::Standard(StandardOperation::NativeRcAsPtr),
            &[],
            alloc_crate,
            103,
        ),
    );
    table.insert(
        JsName::from("mires_rc_inc_strong_u8"),
        mk_item(
            "mires_rc_inc_strong_u8",
            "alloc",
            false,
            inc_u8_sig.clone(),
            BodySemantic::Standard(StandardOperation::NativeRcIncStrong),
            &[],
            alloc_crate,
            104,
        ),
    );

    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("app$entry"), Ok(entry_func));
    funcs.insert(JsName::from("part1$helper"), Ok(helper_func));
    for (name, sig, hash) in [
        ("mires_rc_from_raw_u32", from_raw_sig, 101),
        ("mires_rc_strong_count_i32", strong_cnt_sig, 102),
        ("mires_rc_as_ptr_str", as_ptr_str_sig, 103),
        ("mires_rc_inc_strong_u8", inc_u8_sig, 104),
    ] {
        let mut f = mk_func(
            hash,
            vec![ValueId(0)],
            sig.arguments.clone(),
            sig.result,
            Vec::new(),
            vec![vd(sig.arguments[0])],
            RTerm::Return(None),
        );
        f.item.definition.crate_id = alloc_crate;
        funcs.insert(JsName::from(name), Ok(f));
    }

    let partitions = vec![
        vec![JsName::from("app$entry")],
        vec![JsName::from("part1$helper")],
        vec![
            JsName::from("mires_rc_from_raw_u32"),
            JsName::from("mires_rc_strong_count_i32"),
            JsName::from("mires_rc_as_ptr_str"),
            JsName::from("mires_rc_inc_strong_u8"),
        ],
    ];
    let std_crate_ids = collect_std_crate_ids(&table);
    let raw_parts = scan_partitions_isolated(&table, &funcs, &partitions, &std_crate_ids, None);
    let roundtripped: Vec<PartitionHeapFacts> = raw_parts
        .iter()
        .map(|p| PartitionHeapFacts::from_wire_bytes(&p.to_wire_bytes()).expect("wire roundtrip"))
        .collect();
    assert_eq!(roundtripped, raw_parts);
    let part_refs: Vec<&PartitionHeapFacts> = roundtripped.iter().collect();
    let opts = speed_opts();
    let thin_plan = solve_native_rc_plan_from_partition_facts(&part_refs, &opts, false);

    // Compare bit-for-bit against monolithic scanning + closure over the reachable callers.
    let mut mono_acc = NativeRcAuditAcc::default();
    for name in ["app$entry", "part1$helper"] {
        let item = table.get(name).unwrap();
        let func = funcs.get(name).unwrap().as_ref().unwrap();
        scan_func_for_native_rc_core(
            item,
            func,
            &interns,
            &table,
            &std_crate_ids,
            None,
            &mut mono_acc,
        );
    }
    let empty_disq = TrackedSet::default();
    let mono_plan = close_native_rc_plan(
        &mono_acc,
        &empty_disq,
        &[&interns.types],
        false,
        false,
        &std_crate_ids,
        false,
    );
    assert_eq!(
        thin_plan, mono_plan,
        "ThinLTO cross-partition NativeRcPlan must match monolithic bit-for-bit"
    );

    assert!(thin_plan.needs_raw_map(rc_u32) && thin_plan.needs_raw_map(weak_u32));
    assert!(thin_plan.is_count_observed(rc_u32) && thin_plan.is_count_observed(weak_u32));
    assert!(!thin_plan.needs_raw_map(rc_i32) && thin_plan.is_count_observed(rc_i32));
    assert!(!thin_plan.needs_raw_map(rc_str) && !thin_plan.is_count_observed(rc_str));
    assert!(
        thin_plan.needs_raw_map(rc_u8) && thin_plan.is_count_observed(rc_u8),
        "cross-partition address-taken NativeRcIncStrong must mark Rc<u8> in ThinLTO"
    );

    // Narrow Stage 2 slice hash on Partition 0 (`app$entry`):
    let hash_plan = |plan: Option<&NativeRcPlan>| {
        let mut h = Hasher128::new();
        hash_native_rc_plan_slice(&mut h, &roundtripped[0], plan);
        h.finish()
    };
    let h_base = hash_plan(Some(&thin_plan));
    let mut unrelated = thin_plan.clone();
    unrelated.raw_map_handles.insert(TypeId(999_999));
    unrelated.count_observed_handles.insert(TypeId(999_999));
    assert_eq!(
        hash_plan(Some(&unrelated)),
        h_base,
        "unrelated Rc handle in NativeRcPlan must NOT invalidate Partition 0 cache key"
    );
    let mut rel_raw = thin_plan.clone();
    rel_raw.raw_map_handles.insert(rc_str);
    assert_ne!(
        hash_plan(Some(&rel_raw)),
        h_base,
        "adding partition-referenced Rc<str> to raw_map_handles MUST invalidate cache key"
    );
    let mut rel_obs = thin_plan;
    rel_obs.count_observed_handles.insert(rc_str);
    assert_ne!(
        hash_plan(Some(&rel_obs)),
        h_base,
        "adding partition-referenced Rc<str> to count_observed_handles MUST invalidate cache key"
    );
}

#[test]
fn closed_world_dyn_trait_drop_freeness_monolithic_thinlto_parity_and_fail_closed() {
    use mires_object::jir::semantic::{ConstTree, HostPayload};
    use mires_object::jir::types::DropKind;

    let mut interns = Interns::new();
    let std_crate = 1u64;
    let alloc_crate = 2u64;
    let user_crate = 11u64;

    let unit_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let i32_ty = TypeId(3);
    let str_ty = TypeId(4);
    let string_ty = TypeId(5);
    let vec_u32_ty = TypeId(6);
    let rc_str_ty = TypeId(7);
    let rc_i32_ty = TypeId(8);

    let def_clean = DefinitionId {
        crate_id: user_crate,
        local_hash: 100,
    };
    let def_drop = DefinitionId {
        crate_id: user_crate,
        local_hash: 101,
    };
    let def_super = DefinitionId {
        crate_id: user_crate,
        local_hash: 102,
    };
    let def_forged = DefinitionId {
        crate_id: user_crate,
        local_hash: 103,
    };
    let def_count_obs = DefinitionId {
        crate_id: user_crate,
        local_hash: 104,
    };
    let def_unrelated = DefinitionId {
        crate_id: user_crate,
        local_hash: 999,
    };

    let dyn_clean_ty = TypeId(20);
    let dyn_drop_ty = TypeId(21);
    let dyn_super_ty = TypeId(22);
    let dyn_forged_ty = TypeId(23);
    let dyn_count_obs_ty = TypeId(24);
    let dyn_auto_only_ty = TypeId(25);

    let box_dyn_clean_ty = TypeId(30);
    let box_dyn_drop_ty = TypeId(31);
    let box_dyn_super_ty = TypeId(32);
    let box_dyn_forged_ty = TypeId(33);
    let box_dyn_count_obs_ty = TypeId(34);
    let box_dyn_auto_ty = TypeId(35);
    let rc_dyn_clean_ty = TypeId(36);
    let slice_box_dyn_clean_ty = TypeId(37);
    let rc_slice_box_dyn_clean_ty = TypeId(38);

    let ref_dyn_drop_ty = TypeId(40);
    let ref_dyn_super_ty = TypeId(41);

    let conc_clean_rec_ty = TypeId(50);
    let conc_clean_leaf_ty = TypeId(51);
    let conc_custom_drop_ty = TypeId(52);
    let conc_count_obs_ty = TypeId(53);

    let s_string = interns.intern_str("String");
    let s_vec = interns.intern_str("Vec");
    let s_rc = interns.intern_str("Rc");
    let s_box = interns.intern_str("Box");
    let s_clean_rec = interns.intern_str("CleanRecursive");
    let s_clean_leaf = interns.intern_str("CleanLeaf");
    let s_custom_drop = interns.intern_str("CustomDrop");
    let s_count_obs = interns.intern_str("CountObsHolder");
    let s_f0 = interns.intern_str("f0");
    let s_f1 = interns.intern_str("f1");
    let s_f2 = interns.intern_str("f2");
    let s_f3 = interns.intern_str("f3");
    let s_boxnew_marker = interns.intern_str("mires.host.boxnew");
    let s_rawfromjs_marker = interns.intern_str("mires.host.rawfromjs");
    let s_rc_sc = interns.intern_str("mires_rc_strong_count_i32");
    let s_use_clean = interns.intern_str("part0$use_clean");
    let s_helper = interns.intern_str("part1$helper");
    let s_vt_clean_rec = interns.intern_str("vt_clean_rec");
    let s_vt_clean_leaf = interns.intern_str("vt_clean_leaf");
    let s_vt_drop_ok = interns.intern_str("vt_drop_ok");
    let s_vt_drop_custom = interns.intern_str("vt_drop_custom");
    let s_vt_super_ok = interns.intern_str("vt_super_ok");
    let s_vt_forged_ok = interns.intern_str("vt_forged_ok");
    let s_vt_count_obs = interns.intern_str("vt_count_obs");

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
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(str_ty),
    });
    let mut d_string = mk_struct_desc(
        5,
        DefinitionId {
            crate_id: alloc_crate,
            local_hash: 1,
        },
        s_string,
        vec![],
        12,
        StructMeta {
            candidate: StructCandidate::String,
            ..StructMeta::default()
        },
    );
    d_string.layout = d_string.layout.with_drop(DropKind::Own);
    interns.types.insert(d_string);

    let mut d_vec = mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 2,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
    );
    d_vec.layout = d_vec.layout.with_drop(DropKind::Own);
    interns.types.insert(d_vec);

    let mk_rc = |id: u128, arg: TypeId| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 3,
                },
                args: vec![arg],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            4,
            true,
        );
        d.layout = d.layout.with_drop(DropKind::Own);
        d
    };
    let mk_box = |id: u128, arg: TypeId| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 4,
                },
                args: vec![arg],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            8,
            true,
        );
        d.layout = d.layout.with_drop(DropKind::Own);
        d
    };
    let mk_dyn = |id: u128, principal: Option<DefinitionId>| TypeDescriptor {
        id: TypeId(id),
        name: None,
        kind: TypeKind::Dynamic {
            principal: principal.map(mires_object::jir::semantic::TraitRefKey::non_generic),
            auto: vec![],
        },
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap())
            .with_drop(DropKind::Own),
        js: JsFacts::plain(TypeId(id)),
    };

    interns.types.insert(mk_rc(7, str_ty));
    interns.types.insert(mk_rc(8, i32_ty));
    let ref_rc_i32_ty = TypeId(10);
    interns
        .types
        .insert(mk_ptr_desc(10, rc_i32_ty, false, false, PointerForm::Thin));

    interns.types.insert(mk_dyn(20, Some(def_clean)));
    interns.types.insert(mk_dyn(21, Some(def_drop)));
    interns.types.insert(mk_dyn(22, Some(def_super)));
    interns.types.insert(mk_dyn(23, Some(def_forged)));
    interns.types.insert(mk_dyn(24, Some(def_count_obs)));
    interns.types.insert(mk_dyn(25, None));

    interns.types.insert(mk_box(30, dyn_clean_ty));
    interns.types.insert(mk_box(31, dyn_drop_ty));
    interns.types.insert(mk_box(32, dyn_super_ty));
    interns.types.insert(mk_box(33, dyn_forged_ty));
    interns.types.insert(mk_box(34, dyn_count_obs_ty));
    interns.types.insert(mk_box(35, dyn_auto_only_ty));
    interns.types.insert(mk_rc(36, dyn_clean_ty));
    interns.types.insert(TypeDescriptor {
        id: slice_box_dyn_clean_ty,
        name: None,
        kind: TypeKind::Slice(box_dyn_clean_ty),
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap())
            .with_drop(DropKind::Structural),
        js: JsFacts::plain(slice_box_dyn_clean_ty),
    });
    interns.types.insert(mk_rc(38, slice_box_dyn_clean_ty));

    interns.types.insert(mk_ptr_desc(
        40,
        dyn_drop_ty,
        false,
        false,
        PointerForm::FatDyn,
    ));
    interns.types.insert(mk_ptr_desc(
        41,
        dyn_super_ty,
        false,
        false,
        PointerForm::FatDyn,
    ));

    // Concrete types for vtables:
    // 1. CleanRecursive { String, Vec<u32>, Rc<str>, Box<dyn CleanConstraint> } -> recursive no-op!
    let mut d_clean_rec = mk_struct_desc(
        50,
        DefinitionId {
            crate_id: user_crate,
            local_hash: 200,
        },
        s_clean_rec,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: string_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f1),
                ty: vec_u32_ty,
                offset: 12,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f2),
                ty: rc_str_ty,
                offset: 24,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f3),
                ty: box_dyn_clean_ty,
                offset: 28,
            },
        ],
        36,
        StructMeta::default(),
    );
    d_clean_rec.layout = d_clean_rec.layout.with_drop(DropKind::Structural);
    interns.types.insert(d_clean_rec);

    // 2. CleanLeaf { u32 } -> trivially no-op.
    interns.types.insert(mk_struct_desc(
        51,
        DefinitionId {
            crate_id: user_crate,
            local_hash: 201,
        },
        s_clean_leaf,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: u32_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    ));

    // 3. CustomDrop { u32 } with `DropKind::Own`.
    let mut d_custom = mk_struct_desc(
        52,
        DefinitionId {
            crate_id: user_crate,
            local_hash: 202,
        },
        s_custom_drop,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: u32_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    );
    d_custom.layout = d_custom.layout.with_drop(DropKind::Own);
    interns.types.insert(d_custom);

    // 4. CountObsHolder { Rc<i32> } where `Rc<i32>` has `strong_count` called.
    let mut d_count_obs = mk_struct_desc(
        53,
        DefinitionId {
            crate_id: user_crate,
            local_hash: 203,
        },
        s_count_obs,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: rc_i32_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    );
    d_count_obs.layout = d_count_obs.layout.with_drop(DropKind::Structural);
    interns.types.insert(d_count_obs);

    let interns = Arc::new(interns);
    let vd = |ty: TypeId| ValueDef {
        ty,
        origin: NO_ORIGIN,
        carrier: Carrier::Baseline,
    };

    let mk_vtable_item =
        |name: &str, hash: u64, trait_ref: Option<DefinitionId>, concrete: TypeId| -> LinkItem {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: user_crate,
                    local_hash: hash,
                },
                instantiation: 0,
            };
            let body = Body::Vtable(VtableBody {
                item: item_id,
                concrete,
                trait_ref: trait_ref.map(mires_object::jir::semantic::TraitRefKey::non_generic),
                size: 4,
                align: NonZeroU64::new(4).unwrap(),
                drop_in_place: None,
                methods: Vec::new(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id))
                .with_kind(ItemKind::Vtable)
                .with_linkage(Linkage::internal());
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Vtable,
                crate_name: "app".to_owned(),
                debug_path: name.to_owned(),
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                synthesized: None,
                map: Default::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: AllocatorProvider::Default,
                jir: LinkJir::from_decoded(
                    summary,
                    body,
                    OriginTable::empty(StrId(0)),
                    interns.clone(),
                ),
            }
        };

    // Partition 0 (`app$entry`, root with empty signature so `CleanConstraint` does not cross the
    // exported/root boundary): calls internal `part0$use_clean` and `part1$helper`.
    let entry_func = mk_func(
        1,
        vec![],
        vec![],
        unit_ty,
        vec![
            Op {
                result: None,
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: user_crate,
                                local_hash: 3,
                            },
                            instantiation: 0,
                        },
                        link_name: s_use_clean,
                    },
                    args: vec![],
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
                                crate_id: user_crate,
                                local_hash: 2,
                            },
                            instantiation: 0,
                        },
                        link_name: s_helper,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
        ],
        vec![],
        RTerm::Return(None),
    );

    // Partition 0 (`part0$use_clean`, internal):
    // - Passes `Box<dyn CleanConstraint>` to `mires.host.boxnew` (repr-opaque, MUST remain clean!).
    // - References `vt_clean_rec` and `vt_clean_leaf` via `ConstTree::Dyn` so both vtables are
    //   reachable in Monolithic and ThinLTO.
    let use_clean_func = mk_func(
        3,
        vec![ValueId(0)],
        vec![box_dyn_clean_ty],
        unit_ty,
        vec![
            Op {
                result: None,
                origin: NO_ORIGIN,
                kind: OpKind::Host {
                    payload: HostPayload::Marker {
                        section: s_boxnew_marker,
                        def: DefinitionId {
                            crate_id: std_crate,
                            local_hash: 1,
                        },
                        helpers: vec![],
                    },
                    args: vec![ValueId(0)],
                },
            },
            Op {
                result: Some(ValueId(1)),
                origin: NO_ORIGIN,
                kind: OpKind::Const(ConstTree::Dyn {
                    data: Box::new(ConstTree::Unit),
                    vtable: s_vt_clean_rec,
                    concrete: conc_clean_rec_ty,
                }),
            },
            Op {
                result: Some(ValueId(2)),
                origin: NO_ORIGIN,
                kind: OpKind::Const(ConstTree::Dyn {
                    data: Box::new(ConstTree::Unit),
                    vtable: s_vt_clean_leaf,
                    concrete: conc_clean_leaf_ty,
                }),
            },
        ],
        vec![
            vd(box_dyn_clean_ty),
            vd(box_dyn_clean_ty),
            vd(box_dyn_clean_ty),
        ],
        RTerm::Return(None),
    );

    // Partition 1 (`part1$helper`):
    // - Upcasts `&dyn DropTrait -> &dyn UpcastSuper` (`DynUpcast { slot: None }`) -> poisons `def_super`.
    // - Forges `Box<dyn HostForged>` via `mires.host.rawfromjs` -> poisons `def_forged`.
    // - Calls `mires_rc_strong_count_i32(&Rc<i32>)` -> poisons `def_count_obs` via count-observed `Rc<i32>`.
    // - References all Partition-1 vtables via `ConstTree::Dyn`.
    let helper_func = mk_func(
        2,
        vec![ValueId(0), ValueId(1)],
        vec![ref_dyn_drop_ty, ref_rc_i32_ty],
        unit_ty,
        vec![
            Op {
                result: Some(ValueId(2)),
                origin: NO_ORIGIN,
                kind: OpKind::Cast {
                    kind: CastKind::DynUpcast { slot: None },
                    v: ValueId(0),
                    from: ref_dyn_drop_ty,
                    to: ref_dyn_super_ty,
                },
            },
            Op {
                result: Some(ValueId(3)),
                origin: NO_ORIGIN,
                kind: OpKind::Host {
                    payload: HostPayload::Marker {
                        section: s_rawfromjs_marker,
                        def: DefinitionId {
                            crate_id: std_crate,
                            local_hash: 2,
                        },
                        helpers: vec![],
                    },
                    args: vec![],
                },
            },
            Op {
                result: Some(ValueId(4)),
                origin: NO_ORIGIN,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: alloc_crate,
                                local_hash: 50,
                            },
                            instantiation: 0,
                        },
                        link_name: s_rc_sc,
                    },
                    args: vec![ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcStrongCount),
                },
            },
            Op {
                result: Some(ValueId(5)),
                origin: NO_ORIGIN,
                kind: OpKind::Const(ConstTree::Dyn {
                    data: Box::new(ConstTree::Unit),
                    vtable: s_vt_drop_ok,
                    concrete: conc_clean_leaf_ty,
                }),
            },
            Op {
                result: Some(ValueId(6)),
                origin: NO_ORIGIN,
                kind: OpKind::Const(ConstTree::Dyn {
                    data: Box::new(ConstTree::Unit),
                    vtable: s_vt_drop_custom,
                    concrete: conc_custom_drop_ty,
                }),
            },
            Op {
                result: Some(ValueId(7)),
                origin: NO_ORIGIN,
                kind: OpKind::Const(ConstTree::Dyn {
                    data: Box::new(ConstTree::Unit),
                    vtable: s_vt_super_ok,
                    concrete: conc_clean_leaf_ty,
                }),
            },
            Op {
                result: Some(ValueId(8)),
                origin: NO_ORIGIN,
                kind: OpKind::Const(ConstTree::Dyn {
                    data: Box::new(ConstTree::Unit),
                    vtable: s_vt_forged_ok,
                    concrete: conc_clean_leaf_ty,
                }),
            },
            Op {
                result: Some(ValueId(9)),
                origin: NO_ORIGIN,
                kind: OpKind::Const(ConstTree::Dyn {
                    data: Box::new(ConstTree::Unit),
                    vtable: s_vt_count_obs,
                    concrete: conc_count_obs_ty,
                }),
            },
        ],
        vec![
            vd(ref_dyn_drop_ty),
            vd(ref_rc_i32_ty),
            vd(ref_dyn_super_ty),
            vd(box_dyn_forged_ty),
            vd(u32_ty),
            vd(box_dyn_drop_ty),
            vd(box_dyn_drop_ty),
            vd(box_dyn_super_ty),
            vd(box_dyn_forged_ty),
            vd(box_dyn_count_obs_ty),
        ],
        RTerm::Return(None),
    );

    let mut sc_func = mk_func(
        50,
        vec![ValueId(0)],
        vec![ref_rc_i32_ty],
        u32_ty,
        vec![],
        vec![vd(ref_rc_i32_ty)],
        RTerm::Return(None),
    );
    sc_func.item.definition.crate_id = alloc_crate;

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
            refs: &["part0$use_clean", "part1$helper"],
            crate_id: user_crate,
            local_hash: 1,
        }),
    );
    table.insert(
        JsName::from("part0$use_clean"),
        mk_fn_item(FnItemSpec {
            name: "part0$use_clean",
            crate_name: "app",
            debug_path: "app::use_clean",
            root: false,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &["vt_clean_rec", "vt_clean_leaf"],
            crate_id: user_crate,
            local_hash: 3,
        }),
    );
    table.insert(
        JsName::from("part1$helper"),
        mk_fn_item(FnItemSpec {
            name: "part1$helper",
            crate_name: "app",
            debug_path: "app::helper",
            root: false,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &[
                "mires_rc_strong_count_i32",
                "vt_drop_ok",
                "vt_drop_custom",
                "vt_super_ok",
                "vt_forged_ok",
                "vt_count_obs",
            ],
            crate_id: user_crate,
            local_hash: 2,
        }),
    );
    let sc_item_id = ItemId {
        definition: DefinitionId {
            crate_id: alloc_crate,
            local_hash: 50,
        },
        instantiation: 0,
    };
    let sc_body = Body::Function(FnBody {
        item: sc_item_id,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Standard(StandardOperation::NativeRcStrongCount),
        signature: Signature {
            arguments: vec![ref_rc_i32_ty],
            result: u32_ty,
            abi: AbiSignature::default(),
        },
    });
    let sc_summary = ItemSummary::synthetic_available(
        JsName::from("mires_rc_strong_count_i32"),
        Some(sc_item_id),
    )
    .with_kind(ItemKind::Fn)
    .with_linkage(Linkage::internal());
    let sc_item = LinkItem {
        name: JsName::from("mires_rc_strong_count_i32"),
        kind: ItemKind::Fn,
        crate_name: "alloc".to_owned(),
        debug_path: "alloc::rc::mires_rc_strong_count".to_owned(),
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Default,
        jir: LinkJir::from_decoded(
            sc_summary,
            sc_body,
            OriginTable::empty(StrId(0)),
            interns.clone(),
        ),
    };
    table.insert(JsName::from("mires_rc_strong_count_i32"), sc_item);
    for (vname, vhash, tr, conc) in [
        ("vt_clean_rec", 300, Some(def_clean), conc_clean_rec_ty),
        ("vt_clean_leaf", 301, Some(def_clean), conc_clean_leaf_ty),
        ("vt_drop_ok", 302, Some(def_drop), conc_clean_leaf_ty),
        ("vt_drop_custom", 303, Some(def_drop), conc_custom_drop_ty),
        ("vt_super_ok", 304, Some(def_super), conc_clean_leaf_ty),
        ("vt_forged_ok", 305, Some(def_forged), conc_clean_leaf_ty),
        ("vt_count_obs", 306, Some(def_count_obs), conc_count_obs_ty),
    ] {
        table.insert(JsName::from(vname), mk_vtable_item(vname, vhash, tr, conc));
    }

    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("app$entry"), Ok(entry_func));
    funcs.insert(JsName::from("part0$use_clean"), Ok(use_clean_func));
    funcs.insert(JsName::from("part1$helper"), Ok(helper_func));
    funcs.insert(JsName::from("mires_rc_strong_count_i32"), Ok(sc_func));

    let partitions = vec![
        vec![
            JsName::from("app$entry"),
            JsName::from("part0$use_clean"),
            JsName::from("vt_clean_rec"),
            JsName::from("vt_clean_leaf"),
        ],
        vec![
            JsName::from("part1$helper"),
            JsName::from("mires_rc_strong_count_i32"),
            JsName::from("vt_drop_ok"),
            JsName::from("vt_drop_custom"),
            JsName::from("vt_super_ok"),
            JsName::from("vt_forged_ok"),
            JsName::from("vt_count_obs"),
        ],
    ];

    let opts = speed_opts();
    let solved = assert_full_parity(&table, &funcs, &partitions, &opts, ParityConfig::default());
    let plan = &solved.analysis.plan;

    // 1. Positive: `CleanConstraint` solved cleanly (including recursive Box<dyn CleanConstraint>,
    //    String, NativeVec, count-unobserved NativeRc<str>, and repr-opaque HostBox).
    assert!(
        plan.is_noop_drop_dyn_principal(def_clean),
        "closed-world no-op dyn CleanConstraint must be proven drop-free"
    );
    let empty_rcfree = BTreeSet::new();
    for (label, ty) in [
        ("dyn CleanConstraint", dyn_clean_ty),
        ("Box<dyn CleanConstraint>", box_dyn_clean_ty),
        ("Rc<dyn CleanConstraint>", rc_dyn_clean_ty),
        ("Rc<[Box<dyn CleanConstraint>]>", rc_slice_box_dyn_clean_ty),
    ] {
        assert!(
            !crate::analysis::heap::containers::ty_effectively_needs_drop_for_heap(
                &interns.types,
                ty,
                plan,
                &empty_rcfree,
            ),
            "{label} must NOT need drop / FinalizationRegistry registration"
        );
    }

    // 2. Fail-closed negatives:
    for (label, def, ty) in [
        ("DropTrait (custom Drop vtable)", def_drop, box_dyn_drop_ty),
        (
            "UpcastSuper (upcast from droppable subtrait)",
            def_super,
            box_dyn_super_ty,
        ),
        (
            "HostForged (RawFromJs hazard)",
            def_forged,
            box_dyn_forged_ty,
        ),
        (
            "CountObsTrait (count-observed Rc<i32>)",
            def_count_obs,
            box_dyn_count_obs_ty,
        ),
    ] {
        assert!(
            !plan.is_noop_drop_dyn_principal(def),
            "{label} MUST fail closed"
        );
        assert!(
            crate::analysis::heap::containers::ty_effectively_needs_drop_for_heap(
                &interns.types,
                ty,
                plan,
                &empty_rcfree,
            ),
            "Box<{label}> MUST retain drop obligation"
        );
    }
    assert!(
        crate::analysis::heap::containers::ty_effectively_needs_drop_for_heap(
            &interns.types,
            box_dyn_auto_ty,
            plan,
            &empty_rcfree,
        ),
        "principal-less auto-trait Box<dyn Send> MUST fail closed"
    );

    // 3. Mode-invalidation soundness:
    assert!(
        !plan
            .clone()
            .without_native_vec()
            .is_noop_drop_dyn_principal(def_clean),
        "without_native_vec must invalidate noop_drop_dyn_principals"
    );
    let mut fat_plan = plan.clone();
    fat_plan.set_fat_str(true);
    assert!(
        !fat_plan.is_noop_drop_dyn_principal(def_clean),
        "set_fat_str(true) must invalidate noop_drop_dyn_principals"
    );

    // 4. Narrow Stage 2 cache slice hashing (Section 16):
    let std_crate_ids = collect_std_crate_ids(&table);
    let part_facts = scan_partitions_isolated(&table, &funcs, &partitions, &std_crate_ids, None);
    let hash_p0 = |p: &HeapPlan| {
        let mut h = Hasher128::new();
        hash_partition_heap_slice(&mut h, &part_facts[0], p, solved.byte_views, false, false);
        h.finish()
    };
    let h_base = hash_p0(plan);
    let mut unrelated_plan = plan.clone();
    Arc::make_mut(unrelated_plan.ext.as_mut().unwrap())
        .noop_drop_dyn_principals
        .insert(def_unrelated);
    assert_eq!(
        hash_p0(&unrelated_plan),
        h_base,
        "unrelated noop_drop_dyn_principals entry must NOT invalidate Partition 0 cache key"
    );
    let mut removed_clean = plan.clone();
    Arc::make_mut(removed_clean.ext.as_mut().unwrap())
        .noop_drop_dyn_principals
        .remove(&def_clean);
    assert_ne!(
        hash_p0(&removed_clean),
        h_base,
        "removing partition-referenced def_clean from noop_drop_dyn_principals MUST invalidate Partition 0 cache key"
    );
}

#[test]
fn per_principal_dyn_unref_thinlto_parity_and_str_slice_field_tracking() {
    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let raw_u8_ty = TypeId(3);
    let str_ty = TypeId(4);
    let arr_u32_ty = TypeId(5);
    let slice_u32_ty = TypeId(6);
    let impl_a_ty = TypeId(10);
    let impl_b_ty = TypeId(11);
    let impl_sub_ty = TypeId(12);
    let ref_a_ty = TypeId(20);
    let ref_b_ty = TypeId(21);
    let ref_sub_ty = TypeId(22);
    let dyn_a_ty = TypeId(30);
    let dyn_b_ty = TypeId(31);
    let dyn_sub_ty = TypeId(32);
    let ref_dyn_a_ty = TypeId(40);
    let ref_dyn_b_ty = TypeId(41);
    let ref_dyn_sub_ty = TypeId(42);
    let raw_dyn_a_ty = TypeId(50);

    let def_a = DefinitionId {
        crate_id: 4,
        local_hash: 1,
    };
    let def_b = DefinitionId {
        crate_id: 4,
        local_hash: 2,
    };
    let def_sub = DefinitionId {
        crate_id: 4,
        local_hash: 3,
    };
    let trait_a = DefinitionId {
        crate_id: 4,
        local_hash: 100,
    };
    let trait_b = DefinitionId {
        crate_id: 4,
        local_hash: 101,
    };
    let trait_sub = DefinitionId {
        crate_id: 4,
        local_hash: 102,
    };

    interns.types.insert(mk_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        u8_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    let mut raw_u8 = mk_desc(
        raw_u8_ty.0,
        TypeKind::RawPointer {
            mutable: true,
            pointee: u8_ty,
        },
        4,
        false,
    );
    raw_u8.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(raw_u8);
    let mut str_d = mk_desc(str_ty.0, TypeKind::Str, 0, true);
    str_d.layout = LayoutFacts {
        shape: mires_object::jir::types::LayoutShape::Unsized {
            prefix_size: 0,
            align: NonZeroU64::new(1).unwrap(),
        },
        drop: mires_object::jir::types::DropKind::None,
    };
    interns.types.insert(str_d);
    interns.types.insert(mk_desc(
        arr_u32_ty.0,
        TypeKind::Array {
            element: u32_ty,
            length: 4,
        },
        16,
        true,
    ));
    let mut sl_d = mk_desc(slice_u32_ty.0, TypeKind::Slice(u32_ty), 0, true);
    sl_d.layout = LayoutFacts {
        shape: mires_object::jir::types::LayoutShape::Unsized {
            prefix_size: 0,
            align: NonZeroU64::new(4).unwrap(),
        },
        drop: mires_object::jir::types::DropKind::None,
    };
    interns.types.insert(sl_d);

    for (tid, def, name_str) in [
        (impl_a_ty, def_a, "ImplA"),
        (impl_b_ty, def_b, "ImplB"),
        (impl_sub_ty, def_sub, "ImplSub"),
    ] {
        let s = interns.intern_str(name_str);
        let mut d = mk_desc(
            tid.0,
            TypeKind::Adt {
                def,
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(interns.intern_str("x")),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
            },
            4,
            true,
        );
        d.name = Some(s);
        interns.types.insert(d);
    }
    for (rty, pt) in [
        (ref_a_ty, impl_a_ty),
        (ref_b_ty, impl_b_ty),
        (ref_sub_ty, impl_sub_ty),
    ] {
        let mut d = mk_desc(
            rty.0,
            TypeKind::Reference {
                mutable: false,
                pointee: pt,
            },
            4,
            false,
        );
        d.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(d);
    }
    for (dty, principal) in [
        (dyn_a_ty, Some(trait_a)),
        (dyn_b_ty, Some(trait_b)),
        (dyn_sub_ty, Some(trait_sub)),
    ] {
        let mut d = mk_desc(
            dty.0,
            TypeKind::Dynamic {
                principal: principal.map(mires_object::jir::semantic::TraitRefKey::non_generic),
                auto: Vec::new(),
            },
            0,
            true,
        );
        d.layout = LayoutFacts {
            shape: mires_object::jir::types::LayoutShape::Unsized {
                prefix_size: 0,
                align: NonZeroU64::new(1).unwrap(),
            },
            drop: mires_object::jir::types::DropKind::None,
        };
        interns.types.insert(d);
    }
    for (rty, dty) in [
        (ref_dyn_a_ty, dyn_a_ty),
        (ref_dyn_b_ty, dyn_b_ty),
        (ref_dyn_sub_ty, dyn_sub_ty),
    ] {
        let mut d = mk_desc(
            rty.0,
            TypeKind::Reference {
                mutable: false,
                pointee: dty,
            },
            8,
            false,
        );
        d.js.shape = JsShape::Pointer(PointerForm::FatDyn);
        interns.types.insert(d);
    }
    let mut raw_da = mk_desc(
        raw_dyn_a_ty.0,
        TypeKind::RawPointer {
            mutable: false,
            pointee: dyn_a_ty,
        },
        8,
        false,
    );
    raw_da.js.shape = JsShape::Pointer(PointerForm::FatDyn);
    interns.types.insert(raw_da);

    let interns = Arc::new(interns);

    // Partition 0: unsizes ImplA -> dyn A, ImplB -> dyn B, ImplSub -> dyn Sub.
    let f0 = {
        let mut fb = mires_jir_ssa::repr::FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 4,
                    local_hash: 201,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ref_a_ty, ref_b_ty, ref_sub_ty],
                result: u32_ty,
                abi: AbiSignature::default(),
            },
        );
        let e = mires_jir_ssa::repr::FuncBuilder::ENTRY;
        let pa = fb.param(ref_a_ty, NO_ORIGIN);
        let pb = fb.param(ref_b_ty, NO_ORIGIN);
        let ps = fb.param(ref_sub_ty, NO_ORIGIN);
        let _ = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: pa,
                from: ref_a_ty,
                to: ref_dyn_a_ty,
            },
            ref_dyn_a_ty,
            NO_ORIGIN,
        );
        let _ = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: pb,
                from: ref_b_ty,
                to: ref_dyn_b_ty,
            },
            ref_dyn_b_ty,
            NO_ORIGIN,
        );
        let _ = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: ps,
                from: ref_sub_ty,
                to: ref_dyn_sub_ty,
            },
            ref_dyn_sub_ty,
            NO_ORIGIN,
        );
        fb.terminate(e, RTerm::Return(None));
        fb.finish()
    };

    // Partition 1: upcasts dyn Sub -> dyn A and unrefs dyn A -> *mut u8.
    let f1 = {
        let mut fb = mires_jir_ssa::repr::FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 4,
                    local_hash: 202,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ref_dyn_sub_ty, ref_dyn_a_ty],
                result: u32_ty,
                abi: AbiSignature::default(),
            },
        );
        let e = mires_jir_ssa::repr::FuncBuilder::ENTRY;
        let p_sub = fb.param(ref_dyn_sub_ty, NO_ORIGIN);
        let p_a = fb.param(ref_dyn_a_ty, NO_ORIGIN);
        let _ = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::DynUpcast { slot: Some(3) },
                v: p_sub,
                from: ref_dyn_sub_ty,
                to: ref_dyn_a_ty,
            },
            ref_dyn_a_ty,
            NO_ORIGIN,
        );
        let raw_a = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_a,
                from: ref_dyn_a_ty,
                to: raw_dyn_a_ty,
            },
            raw_dyn_a_ty,
            NO_ORIGIN,
        );
        let _ = fb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_a,
                from: raw_dyn_a_ty,
                to: raw_u8_ty,
            },
            raw_u8_ty,
            NO_ORIGIN,
        );
        fb.terminate(e, RTerm::Return(None));
        fb.finish()
    };

    let n0 = JsName::from("p0_unsize");
    let n1 = JsName::from("p1_unref");
    let mut table = BTreeMap::new();
    table.insert(
        n0.clone(),
        mk_fn_item(FnItemSpec {
            name: "p0_unsize",
            crate_name: "app",
            debug_path: "app::p0_unsize",
            root: true,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &[],
            crate_id: 4,
            local_hash: 201,
        }),
    );
    table.insert(
        n1.clone(),
        mk_fn_item(FnItemSpec {
            name: "p1_unref",
            crate_name: "app",
            debug_path: "app::p1_unref",
            root: true,
            provider: AllocatorProvider::Default,
            interns: interns.clone(),
            semantic: BodySemantic::Ordinary,
            refs: &[],
            crate_id: 4,
            local_hash: 202,
        }),
    );
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(n0.clone(), Ok(f0));
    funcs.insert(n1.clone(), Ok(f1));

    let partitions = vec![vec![n0], vec![n1]];
    let opts = speed_opts();
    let solved = assert_full_parity(&table, &funcs, &partitions, &opts, ParityConfig::default());
    let plan = &solved.analysis.plan;

    assert!(plan.ty_needs_field_box_tracking(&interns.types, impl_a_ty));
    assert!(plan.ty_needs_field_box_tracking(&interns.types, impl_sub_ty));
    assert!(
        !plan.ty_needs_field_box_tracking(&interns.types, impl_b_ty),
        "unrelated ImplB must stay unboxed across partitions"
    );

    // Check strengthened `ty_needs_field_box_tracking` for `Str`, `Array`, `Slice`.
    assert!(
        !plan.ty_needs_field_box_tracking(&interns.types, str_ty),
        "non-fat Str should not require field box tracking"
    );
    let fat_heap = plan.clone().with_fat_str(true);
    assert!(
        fat_heap.ty_needs_field_box_tracking(&interns.types, str_ty),
        "fat Str MUST require field box tracking"
    );
    assert!(
        !plan.ty_needs_field_box_tracking(&interns.types, arr_u32_ty),
        "unboxed [u32; 4] must not require field box tracking"
    );
    assert!(
        !plan.ty_needs_field_box_tracking(&interns.types, slice_u32_ty),
        "unboxed [u32] must not require field box tracking"
    );
}

#[test]
fn parity_field_slot_ptr_split_and_narrowed_sole_adt_embeds() {
    use mires_object::jir::semantic::ConstTree;

    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let a_ty = TypeId(4);
    let b_ty = TypeId(5);
    let ref_a_ty = TypeId(6);
    let raw_a_ty = TypeId(7);
    let ref_b_ty = TypeId(8);
    let box_a_ty = TypeId(9);
    let box_b_ty = TypeId(10);
    let ref_box_a_ty = TypeId(11);
    let ref_box_b_ty = TypeId(12);
    let schema_ty = TypeId(13);
    let ref_schema_ty = TypeId(14);
    let raw_schema_ty = TypeId(15);
    let map_ty = TypeId(16);
    let ref_map_ty = TypeId(17);
    let other_ty = TypeId(18);
    let ref_other_ty = TypeId(19);
    let raw_other_ty = TypeId(20);
    let wrap_ty = TypeId(21);
    let ref_wrap_ty = TypeId(22);
    let raw_wrap_ty = TypeId(23);

    let def_a = DefinitionId {
        crate_id: 21,
        local_hash: 1,
    };
    let def_b = DefinitionId {
        crate_id: 21,
        local_hash: 2,
    };
    let def_box_a = DefinitionId {
        crate_id: 21,
        local_hash: 3,
    };
    let def_box_b = DefinitionId {
        crate_id: 21,
        local_hash: 4,
    };
    let def_schema = DefinitionId {
        crate_id: 21,
        local_hash: 5,
    };
    let def_map = DefinitionId {
        crate_id: 21,
        local_hash: 6,
    };
    let def_other = DefinitionId {
        crate_id: 21,
        local_hash: 7,
    };
    let def_wrap = DefinitionId {
        crate_id: 21,
        local_hash: 8,
    };

    let s_a = interns.intern_str("A");
    let s_b = interns.intern_str("B");
    let s_ba = interns.intern_str("BoxA");
    let s_bb = interns.intern_str("BoxB");
    let s_schema = interns.intern_str("Schema");
    let s_map = interns.intern_str("HashMap");
    let s_other = interns.intern_str("Other");
    let s_wrap = interns.intern_str("Wrap");
    let s_f = interns.intern_str("f");
    let s_entry_map = interns.intern_str("hashmap_entry");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(3, TypeKind::Bool, 1, false));
    interns.types.insert(mk_struct_desc(
        4,
        def_a,
        s_a,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: u32_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    ));
    interns.types.insert(mk_struct_desc(
        5,
        def_b,
        s_b,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: u32_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    ));
    interns
        .types
        .insert(mk_ptr_desc(6, a_ty, false, false, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(7, a_ty, true, false, PointerForm::Slot));
    interns
        .types
        .insert(mk_ptr_desc(8, b_ty, false, false, PointerForm::Thin));
    interns.types.insert(mk_struct_desc(
        9,
        def_box_a,
        s_ba,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: ref_a_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    ));
    interns.types.insert(mk_struct_desc(
        10,
        def_box_b,
        s_bb,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: ref_b_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    ));
    interns
        .types
        .insert(mk_ptr_desc(11, box_a_ty, false, false, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(12, box_b_ty, false, false, PointerForm::Thin));
    interns.types.insert(mk_struct_desc(
        13,
        def_schema,
        s_schema,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: u32_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    ));
    interns
        .types
        .insert(mk_ptr_desc(14, schema_ty, false, false, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(15, schema_ty, true, false, PointerForm::Slot));
    interns.types.insert(mk_desc(
        16,
        TypeKind::Adt {
            def: def_map,
            args: vec![raw_schema_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_map,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: mires_object::jir::types::StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
    ));
    interns
        .types
        .insert(mk_ptr_desc(17, map_ty, false, false, PointerForm::Thin));
    interns.types.insert(mk_struct_desc(
        18,
        def_other,
        s_other,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: u32_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    ));
    interns
        .types
        .insert(mk_ptr_desc(19, other_ty, false, false, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(20, other_ty, true, false, PointerForm::Slot));
    interns.types.insert(mk_struct_desc(
        21,
        def_wrap,
        s_wrap,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: schema_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    ));
    interns
        .types
        .insert(mk_ptr_desc(22, wrap_ty, false, false, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr_desc(23, wrap_ty, true, false, PointerForm::Slot));

    let interns = Arc::new(interns);

    let run_case = |box_wrapper_in_p1: bool| {
        // Partition 0: holds `BoxA(&A)`, `BoxB(&B)`, and `Schema` identity-only `RawParts` map key.
        let f0 = {
            let mut fb = mires_jir_ssa::repr::FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 21,
                        local_hash: 101,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![ref_box_a_ty, ref_box_b_ty, ref_schema_ty, ref_map_ty],
                    result: unit_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = mires_jir_ssa::repr::FuncBuilder::ENTRY;
            let p_ba = fb.param(ref_box_a_ty, NO_ORIGIN);
            let p_bb = fb.param(ref_box_b_ty, NO_ORIGIN);
            let p_sc = fb.param(ref_schema_ty, NO_ORIGIN);
            let p_mp = fb.param(ref_map_ty, NO_ORIGIN);
            let _ = fb.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_ba),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: ref_a_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_a_ty,
                NO_ORIGIN,
            );
            let _ = fb.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(p_bb),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: ref_b_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_b_ty,
                NO_ORIGIN,
            );
            let raw_sc = fb.op(
                e,
                OpKind::RawView {
                    root: Root::Value(p_sc),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                raw_schema_ty,
                NO_ORIGIN,
            );
            let _ = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 21,
                                local_hash: 103,
                            },
                            instantiation: 0,
                        },
                        link_name: s_entry_map,
                    },
                    args: vec![p_mp, raw_sc],
                    semantic: CallSemantic::RawParts,
                    track_caller: CallerLocation::None,
                },
                bool_ty,
                NO_ORIGIN,
            );
            fb.terminate(e, RTerm::Return(None));
            fb.finish()
        };

        // Partition 1: exposes raw ptr to `BoxA.f` (`PtrAdt(def_a)`) and boxes either unrelated
        // `Other` or `Wrap { f: Schema }` (which inline-embeds `Schema`).
        let (box_ref_ty, box_raw_ty) = if box_wrapper_in_p1 {
            (ref_wrap_ty, raw_wrap_ty)
        } else {
            (ref_other_ty, raw_other_ty)
        };
        let f1 = {
            let mut fb = mires_jir_ssa::repr::FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 21,
                        local_hash: 102,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![ref_box_a_ty, box_ref_ty],
                    result: unit_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = mires_jir_ssa::repr::FuncBuilder::ENTRY;
            let p_ba = fb.param(ref_box_a_ty, NO_ORIGIN);
            let p_bx = fb.param(box_ref_ty, NO_ORIGIN);
            let raw_fa = fb.op(
                e,
                OpKind::RawView {
                    root: Root::Value(p_ba),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: ref_a_ty,
                        },
                    ],
                    mutable: false,
                },
                raw_a_ty,
                NO_ORIGIN,
            );
            let _ = fb.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: raw_fa,
                    from: raw_a_ty,
                    to: u32_ty,
                },
                u32_ty,
                NO_ORIGIN,
            );
            let raw_bx = fb.op(
                e,
                OpKind::RawView {
                    root: Root::Value(p_bx),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                box_raw_ty,
                NO_ORIGIN,
            );
            let _ = fb.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: raw_bx,
                    from: box_raw_ty,
                    to: u32_ty,
                },
                u32_ty,
                NO_ORIGIN,
            );
            let _c0 = fb.op(e, OpKind::Const(ConstTree::Unit), unit_ty, NO_ORIGIN);
            fb.terminate(e, RTerm::Return(None));
            fb.finish()
        };

        let n0 = JsName::from("p0_slots_and_schema");
        let n1 = JsName::from("p1_observe_a_and_other");
        let mut table = BTreeMap::new();
        table.insert(
            n0.clone(),
            mk_fn_item(FnItemSpec {
                name: "p0_slots_and_schema",
                crate_name: "app",
                debug_path: "app::p0_slots_and_schema",
                root: true,
                provider: AllocatorProvider::Default,
                interns: interns.clone(),
                semantic: BodySemantic::Ordinary,
                refs: &[],
                crate_id: 21,
                local_hash: 101,
            }),
        );
        table.insert(
            n1.clone(),
            mk_fn_item(FnItemSpec {
                name: "p1_observe_a_and_other",
                crate_name: "app",
                debug_path: "app::p1_observe_a_and_other",
                root: true,
                provider: AllocatorProvider::Default,
                interns: interns.clone(),
                semantic: BodySemantic::Ordinary,
                refs: &[],
                crate_id: 21,
                local_hash: 102,
            }),
        );
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(n0.clone(), Ok(f0));
        funcs.insert(n1.clone(), Ok(f1));
        let partitions = vec![vec![n0], vec![n1]];
        assert_full_parity(
            &table,
            &funcs,
            &partitions,
            &speed_opts(),
            ParityConfig::default(),
        )
    };

    let solved_clean = run_case(false);
    let plan_clean = &solved_clean.analysis.plan;
    assert!(plan_clean.ty_needs_field_box_tracking(&interns.types, box_a_ty));
    assert!(
        !plan_clean.ty_needs_field_box_tracking(&interns.types, box_b_ty),
        "PtrAdt(def_a) in P1 must NOT poison BoxB(&B) in P0 across ThinLTO partitions"
    );
    assert!(
        !plan_clean.ty_needs_field_box_tracking(&interns.types, schema_ty),
        "unrelated boxed Other in P1 must NOT force Schema identity-only map key in P0 into boxed_defs"
    );
    assert!(
        !solved_clean.analysis.plain_box_only,
        "elided identity_map_key_ptrs MUST keep plain_box_only = false across ThinLTO"
    );

    let solved_embed = run_case(true);
    let plan_embed = &solved_embed.analysis.plan;
    assert!(
        plan_embed.ty_needs_field_box_tracking(&interns.types, schema_ty),
        "boxed Wrap{{Schema}} in P1 MUST propagate AdtInlineEmbeds across ThinLTO and box Schema"
    );
}

#[test]
fn parity_per_monomorphized_noop_drop_dyn_tys_and_narrow_hash() {
    use mires_object::item::ItemKind;
    use mires_object::jir::types::DropKind;

    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let clos_clean_ty = TypeId(3);
    let clos_drop_ty = TypeId(4);
    let dyn_clean_ty = TypeId(5);
    let dyn_drop_ty = TypeId(6);
    let ref_clos_clean_ty = TypeId(7);
    let ref_clos_drop_ty = TypeId(8);
    let ref_dyn_clean_ty = TypeId(9);
    let ref_dyn_drop_ty = TypeId(10);
    let rc_dyn_clean_ty = TypeId(11);
    let rc_dyn_drop_ty = TypeId(12);
    let dyn_other_ty = TypeId(13);
    let clos_unacc_ty = TypeId(14);

    let def_fn = DefinitionId {
        crate_id: 1,
        local_hash: 500,
    };
    let def_clean = DefinitionId {
        crate_id: 22,
        local_hash: 1,
    };
    let def_drop = DefinitionId {
        crate_id: 22,
        local_hash: 2,
    };
    let def_unacc = DefinitionId {
        crate_id: 22,
        local_hash: 3,
    };
    let def_rc = DefinitionId {
        crate_id: 1,
        local_hash: 501,
    };

    let s_clean = interns.intern_str("ClosClean");
    let s_drop = interns.intern_str("ClosDrop");
    let s_unacc = interns.intern_str("ClosUnacc");
    let s_rc = interns.intern_str("Rc");
    let s_f = interns.intern_str("f");
    let s_drop_fn = interns.intern_str("clos_drop_glue");
    let s_user_drop = interns.intern_str("user_drop_effect");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_struct_desc(
        3,
        def_clean,
        s_clean,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: u32_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    ));
    let mut drop_desc = mk_struct_desc(
        4,
        def_drop,
        s_drop,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: u32_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    );
    drop_desc.layout = drop_desc.layout.with_drop(DropKind::Own);
    interns.types.insert(drop_desc);
    let mut unacc_desc = mk_struct_desc(
        14,
        def_unacc,
        s_unacc,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f),
            ty: u32_ty,
            offset: 0,
        }],
        4,
        StructMeta::default(),
    );
    unacc_desc.layout = unacc_desc.layout.with_drop(DropKind::Own);
    interns.types.insert(unacc_desc);

    let mk_dyn = |id: u128| TypeDescriptor {
        id: TypeId(id),
        name: None,
        kind: TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                def_fn,
            )),
            auto: Vec::new(),
        },
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap())
            .with_drop(DropKind::Structural),
        js: JsFacts::plain(TypeId(id)),
    };
    interns.types.insert(mk_dyn(5));
    interns.types.insert(mk_dyn(6));
    interns.types.insert(mk_dyn(13));
    interns.types.insert(mk_ptr_desc(
        7,
        clos_clean_ty,
        false,
        false,
        PointerForm::Thin,
    ));
    interns.types.insert(mk_ptr_desc(
        8,
        clos_drop_ty,
        false,
        false,
        PointerForm::Thin,
    ));
    interns.types.insert(mk_ptr_desc(
        9,
        dyn_clean_ty,
        false,
        false,
        PointerForm::FatDyn,
    ));
    interns.types.insert(mk_ptr_desc(
        10,
        dyn_drop_ty,
        false,
        false,
        PointerForm::FatDyn,
    ));
    let mk_rc = |id: u128, payload: TypeId| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: def_rc,
                args: vec![payload],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            8,
            true,
        );
        d.layout = d.layout.with_drop(DropKind::Own);
        d
    };
    interns.types.insert(mk_rc(11, dyn_clean_ty));
    interns.types.insert(mk_rc(12, dyn_drop_ty));
    let interns = Arc::new(interns);

    let mk_vt = |name: &str, hash: u64, concrete: TypeId, drop_link: Option<StrId>| {
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 22,
                local_hash: hash,
            },
            instantiation: 0,
        };
        let drop_in_place = drop_link.map(|link_name| DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 22,
                    local_hash: 88,
                },
                instantiation: 0,
            },
            link_name,
        });
        let body = Body::Vtable(VtableBody {
            item: item_id,
            concrete,
            trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                def_fn,
            )),
            size: 4,
            align: NonZeroU64::new(4).unwrap(),
            drop_in_place,
            methods: Vec::new(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id))
            .with_kind(ItemKind::Vtable)
            .with_linkage(Linkage::internal());
        LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Vtable,
            crate_name: "app".to_owned(),
            debug_path: name.to_owned(),
            js: String::new(),
            refs: drop_link
                .and_then(|l| interns.str(l))
                .map(|s| BTreeSet::from([JsName::from(s)]))
                .unwrap_or_default(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: LinkJir::from_decoded(
                summary,
                body,
                OriginTable::empty(StrId(0)),
                interns.clone(),
            ),
        }
    };

    let build_scenario = |add_unaccounted_drop_vtable: bool| {
        // Partition 0: unsizes `&ClosClean -> &dyn Fn(usize)` (`dyn_clean_ty`) internally without
        // crossing the root/exported signature boundary.
        let f0 = {
            let mut fb = mires_jir_ssa::repr::FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 22,
                        local_hash: 10,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![ref_clos_clean_ty],
                    result: unit_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = mires_jir_ssa::repr::FuncBuilder::ENTRY;
            let p0 = fb.param(ref_clos_clean_ty, NO_ORIGIN);
            let _d = fb.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: p0,
                    from: ref_clos_clean_ty,
                    to: ref_dyn_clean_ty,
                },
                ref_dyn_clean_ty,
                NO_ORIGIN,
            );
            fb.terminate(e, RTerm::Return(None));
            fb.finish()
        };
        // Partition 1: unsizes `&ClosDrop -> &dyn Fn(Droppable)` (`dyn_drop_ty`) internally.
        let f1 = {
            let mut fb = mires_jir_ssa::repr::FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 22,
                        local_hash: 11,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![ref_clos_drop_ty],
                    result: unit_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = mires_jir_ssa::repr::FuncBuilder::ENTRY;
            let p0 = fb.param(ref_clos_drop_ty, NO_ORIGIN);
            let _d = fb.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: p0,
                    from: ref_clos_drop_ty,
                    to: ref_dyn_drop_ty,
                },
                ref_dyn_drop_ty,
                NO_ORIGIN,
            );
            fb.terminate(e, RTerm::Return(None));
            fb.finish()
        };
        // Drop glue for `ClosDrop` calling an observable user drop function.
        let f_drop = {
            let mut fb = mires_jir_ssa::repr::FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 22,
                        local_hash: 88,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![ref_clos_drop_ty],
                    result: unit_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = mires_jir_ssa::repr::FuncBuilder::ENTRY;
            let _ = fb.param(ref_clos_drop_ty, NO_ORIGIN);
            fb.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 22,
                                local_hash: 89,
                            },
                            instantiation: 0,
                        },
                        link_name: s_user_drop,
                    },
                    args: vec![],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
            fb.terminate(e, RTerm::Return(None));
            fb.finish()
        };
        let f_user_drop = {
            let mut fb = mires_jir_ssa::repr::FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 22,
                        local_hash: 89,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![],
                    result: unit_ty,
                    abi: AbiSignature::default(),
                },
            );
            fb.terminate(mires_jir_ssa::repr::FuncBuilder::ENTRY, RTerm::Return(None));
            fb.finish()
        };

        let n0 = JsName::from("p0_unsize_clean");
        let n1 = JsName::from("p1_unsize_drop");
        let n_vt_clean = JsName::from("vt_clean");
        let n_vt_drop = JsName::from("vt_drop");
        let n_dg = JsName::from("clos_drop_glue");
        let n_ud = JsName::from("user_drop_effect");

        let mut table = BTreeMap::new();
        table.insert(
            n0.clone(),
            mk_fn_item(FnItemSpec {
                name: "p0_unsize_clean",
                crate_name: "app",
                debug_path: "app::p0_unsize_clean",
                root: true,
                provider: AllocatorProvider::Default,
                interns: interns.clone(),
                semantic: BodySemantic::Ordinary,
                refs: &["vt_clean"],
                crate_id: 22,
                local_hash: 10,
            }),
        );
        table.insert(
            n1.clone(),
            mk_fn_item(FnItemSpec {
                name: "p1_unsize_drop",
                crate_name: "app",
                debug_path: "app::p1_unsize_drop",
                root: true,
                provider: AllocatorProvider::Default,
                interns: interns.clone(),
                semantic: BodySemantic::Ordinary,
                refs: if add_unaccounted_drop_vtable {
                    &["vt_drop", "vt_unaccounted"]
                } else {
                    &["vt_drop"]
                },
                crate_id: 22,
                local_hash: 11,
            }),
        );
        table.insert(
            n_vt_clean.clone(),
            mk_vt("vt_clean", 50, clos_clean_ty, None),
        );
        table.insert(
            n_vt_drop.clone(),
            mk_vt("vt_drop", 51, clos_drop_ty, Some(s_drop_fn)),
        );
        table.insert(
            n_dg.clone(),
            mk_fn_item(FnItemSpec {
                name: "clos_drop_glue",
                crate_name: "app",
                debug_path: "app::clos_drop_glue",
                root: false,
                provider: AllocatorProvider::Default,
                interns: interns.clone(),
                semantic: BodySemantic::drop_glue(clos_drop_ty),
                refs: &["user_drop_effect"],
                crate_id: 22,
                local_hash: 88,
            }),
        );
        table.insert(
            n_ud.clone(),
            mk_fn_item(FnItemSpec {
                name: "user_drop_effect",
                crate_name: "app",
                debug_path: "app::user_drop_effect",
                root: false,
                provider: AllocatorProvider::Default,
                interns: interns.clone(),
                semantic: BodySemantic::Ordinary,
                refs: &[],
                crate_id: 22,
                local_hash: 89,
            }),
        );

        let mut p1_members = vec![n1, n_vt_drop, n_dg.clone(), n_ud.clone()];
        if add_unaccounted_drop_vtable {
            // An unaccounted droppable vtable (concrete = `clos_unacc_ty` with `DropKind::Own`,
            // never matched by any unsize edge in `dyn_drop_facts.unsize_edges`) MUST fail closed
            // for the entire `def_fn`!
            let n_vt_un = JsName::from("vt_unaccounted");
            table.insert(
                n_vt_un.clone(),
                mk_vt("vt_unaccounted", 52, clos_unacc_ty, Some(s_drop_fn)),
            );
            p1_members.push(n_vt_un);
        }

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(n0.clone(), Ok(f0));
        funcs.insert(JsName::from("p1_unsize_drop"), Ok(f1));
        funcs.insert(n_dg, Ok(f_drop));
        funcs.insert(n_ud, Ok(f_user_drop));
        let partitions = vec![vec![n0, n_vt_clean], p1_members];
        assert_full_parity(
            &table,
            &funcs,
            &partitions,
            &speed_opts(),
            ParityConfig::default(),
        )
    };

    // 1. Positive cross-partition parity: `dyn_clean_ty` is drop-free while `dyn_drop_ty` (same
    //    trait principal `def_fn`!) is droppable.
    let solved = build_scenario(false);
    let plan = &solved.analysis.plan;
    assert!(
        !plan.is_noop_drop_dyn_principal(def_fn),
        "bare trait principal def_fn must remain false because dyn_drop_ty has real drop glue"
    );
    assert!(
        plan.is_noop_drop_dyn_ty(&interns.types, dyn_clean_ty),
        "monomorphized dyn_clean_ty MUST be proved drop-free in both Monolithic and ThinLTO"
    );
    assert!(
        !plan.is_noop_drop_dyn_ty(&interns.types, dyn_drop_ty),
        "monomorphized dyn_drop_ty MUST remain droppable"
    );
    let empty_rcfree = BTreeSet::new();
    assert!(
        !crate::analysis::heap::ty_effectively_needs_drop_for_heap(
            &interns.types,
            rc_dyn_clean_ty,
            plan,
            &empty_rcfree,
        ),
        "Rc<dyn_clean_ty> must elide drop/FR.register once dyn_clean_ty is proved drop-free"
    );
    assert!(
        crate::analysis::heap::ty_effectively_needs_drop_for_heap(
            &interns.types,
            rc_dyn_drop_ty,
            plan,
            &empty_rcfree,
        ),
        "Rc<dyn_drop_ty> must retain drop because ClosDrop has real drop glue"
    );

    // 2. Fail-closed: an unaccounted droppable vtable for `def_fn` poisons ALL `dyn_fn` types.
    let solved_unacc = build_scenario(true);
    let plan_unacc = &solved_unacc.analysis.plan;
    assert!(
        !plan_unacc.is_noop_drop_dyn_ty(&interns.types, dyn_clean_ty),
        "unaccounted droppable vtable for def_fn MUST fail closed on dyn_clean_ty"
    );
    assert!(
        !plan_unacc.is_noop_drop_dyn_ty(&interns.types, dyn_drop_ty),
        "unaccounted droppable vtable for def_fn MUST fail closed on dyn_drop_ty"
    );

    // 3. Section 16 narrow cache hash: partition referencing ONLY `dyn_clean_ty` ignores
    //    unrelated `dyn_other_ty` flips, and invalidates when `dyn_clean_ty` flips.
    let mut facts_p0 = PartitionHeapFacts::default();
    facts_p0.referenced_dyn_tys.push(dyn_clean_ty);
    facts_p0.referenced_dyn_principals.push(def_fn);

    let hash_for = |dyn_tys: BTreeSet<TypeId>| {
        let mut hp = plan.clone();
        hp.set_ext(crate::analysis::heap::HeapPlanExt {
            noop_drop_dyn_tys: dyn_tys,
            ..Default::default()
        });
        let mut h = Hasher128::new();
        hash_partition_heap_slice(
            &mut h,
            &facts_p0,
            &hp,
            ByteViewPlan::ProxyFreeElideScalar,
            true,
            false,
        );
        h.finish()
    };
    let h_base = hash_for(BTreeSet::from([dyn_clean_ty]));
    let h_unrelated = hash_for(BTreeSet::from([dyn_clean_ty, dyn_other_ty]));
    let h_flipped = hash_for(BTreeSet::new());
    assert_eq!(
        h_base, h_unrelated,
        "unrelated dyn_other_ty in noop_drop_dyn_tys must NOT invalidate P0's narrow cache hash"
    );
    assert_ne!(
        h_base, h_flipped,
        "flipping P0-referenced dyn_clean_ty MUST invalidate P0's narrow cache hash"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies cross-partition identity_free_array_params solving, Monolithic/ThinLTO parity, wire round-trip, and pointer-Eq fail-closed rejection"
)]
fn parity_cross_partition_identity_free_array_params_and_ptr_eq_fail_closed() {
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, Proj, RCallee, RTerm, Root};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::CallerLocation;
    use mires_object::jir::semantic::{BinaryOp, CallSemantic, StandardOperation};
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts, LayoutFacts,
        NominalAbi, PinnedBoundary, StructCandidate, StructMeta, TypeDescriptor, TypeId, TypeKind,
    };

    let mut interns = Interns::new();
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let o0 = OriginId(0);
    let s_discr = interns.intern_str("discriminant_value");
    let s_rc_deref = interns.intern_str("mires_rc_deref");
    let s_dep_eq = interns.intern_str("p1$dep_eq");
    let s_dep_ptr_eq = interns.intern_str("p1$dep_ptr_eq");
    let s_rc = interns.intern_str("Rc");
    let s_dep = interns.intern_str("Dep");
    let s_f0 = interns.intern_str("rc");

    let unit_ty = TypeId(1);
    let bool_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let str_ty = TypeId(4);
    let ref_str_ty = TypeId(5);
    let rc_str_ty = TypeId(6);
    let ref_rc_str_ty = TypeId(7);
    let dep_ty = TypeId(8);
    let ref_dep_ty = TypeId(9);
    let raw_dep_ty = TypeId(10);

    interns.types.insert(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(vec![]),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(unit_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(bool_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(u32_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(str_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: ref_str_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts::plain(ref_str_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: rc_str_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 1,
            },
            args: vec![str_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(rc_str_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: ref_rc_str_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: rc_str_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(ref_rc_str_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: dep_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_dep,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: rc_str_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(dep_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: ref_dep_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: dep_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(ref_dep_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: raw_dep_ty,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: dep_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(raw_dep_ty),
    });

    let mk_sig = |arguments: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: arguments.len() as u16,
            ..AbiSignature::default()
        },
        arguments,
        result,
    };
    let mk_item_id = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: h,
        },
        instantiation: 0,
    };

    // Partition 0 (`p0$cmp_clean`): root calling Partition 1's `p1$dep_eq` and `p1$dep_ptr_eq`.
    let sig_cmp = mk_sig(vec![ref_dep_ty, ref_dep_ty], bool_ty);
    let sig_ptr = mk_sig(vec![raw_dep_ty, raw_dep_ty], bool_ty);

    let f_p0_clean = {
        let mut b = FuncBuilder::new(mk_item_id(1), sig_cmp.clone());
        let p0 = b.param(ref_dep_ty, o0);
        let p1 = b.param(ref_dep_ty, o0);
        let e = FuncBuilder::ENTRY;
        let r = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item_id(2),
                    link_name: s_dep_eq,
                },
                semantic: CallSemantic::Ordinary,
                args: vec![p0, p1],
                track_caller: CallerLocation::None,
            },
            bool_ty,
            o0,
        );
        b.terminate(e, RTerm::Return(Some(r)));
        b.finish()
    };
    let f_p0_bad = {
        let mut b = FuncBuilder::new(mk_item_id(3), sig_ptr.clone());
        let p0 = b.param(raw_dep_ty, o0);
        let p1 = b.param(raw_dep_ty, o0);
        let e = FuncBuilder::ENTRY;
        let r = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item_id(4),
                    link_name: s_dep_ptr_eq,
                },
                semantic: CallSemantic::Ordinary,
                args: vec![p0, p1],
                track_caller: CallerLocation::None,
            },
            bool_ty,
            o0,
        );
        b.terminate(e, RTerm::Return(Some(r)));
        b.finish()
    };

    // Partition 1 (`p1$dep_eq`): uses `discriminant_value` + non-ptr scalar `Eq` + `RcDeref`.
    let f_p1_eq = {
        let mut b = FuncBuilder::new(mk_item_id(2), sig_cmp);
        let p0 = b.param(ref_dep_ty, o0);
        let p1 = b.param(ref_dep_ty, o0);
        let e = FuncBuilder::ENTRY;
        let d0 = b.op(
            e,
            OpKind::Intrinsic {
                name: s_discr,
                types: vec![dep_ty],
                args: vec![p0],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            u32_ty,
            o0,
        );
        let d1 = b.op(
            e,
            OpKind::Intrinsic {
                name: s_discr,
                types: vec![dep_ty],
                args: vec![p1],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            u32_ty,
            o0,
        );
        let eq = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: d0,
                r: d1,
                ty: u32_ty,
            },
            bool_ty,
            o0,
        );
        let r0 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p0),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: rc_str_ty,
                    },
                ],
                mutable: false,
            },
            ref_rc_str_ty,
            o0,
        );
        let _s0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_item_id(5),
                    link_name: s_rc_deref,
                },
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                args: vec![r0],
                track_caller: CallerLocation::None,
            },
            ref_str_ty,
            o0,
        );
        b.terminate(e, RTerm::Return(Some(eq)));
        b.finish()
    };

    // Partition 1 (`p1$dep_ptr_eq`): pointer `BinaryOp::Eq` -> MUST fail closed across partitions!
    let f_p1_ptr_eq = {
        let mut b = FuncBuilder::new(mk_item_id(4), sig_ptr);
        let p0 = b.param(raw_dep_ty, o0);
        let p1 = b.param(raw_dep_ty, o0);
        let e = FuncBuilder::ENTRY;
        let eq = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: p0,
                r: p1,
                ty: raw_dep_ty,
            },
            bool_ty,
            o0,
        );
        b.terminate(e, RTerm::Return(Some(eq)));
        b.finish()
    };

    let f_p1_rc_deref = {
        let sig_deref = mk_sig(vec![ref_rc_str_ty], ref_str_ty);
        let mut b = FuncBuilder::new(mk_item_id(5), sig_deref);
        let _p0 = b.param(ref_rc_str_ty, o0);
        let e = FuncBuilder::ENTRY;
        b.terminate(e, RTerm::Unreachable);
        b.finish()
    };

    let interns_arc = Arc::new(interns);
    let mut table = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    let add_item = |table: &mut BTreeMap<JsName, LinkItem>,
                    name: &str,
                    hash: u64,
                    semantic: BodySemantic,
                    refs: &[&str],
                    root: bool| {
        table.insert(
            JsName::from(name),
            mk_fn_item(FnItemSpec {
                name,
                crate_name: "test",
                debug_path: name,
                root,
                provider: AllocatorProvider::Default,
                interns: Arc::clone(&interns_arc),
                semantic,
                refs,
                crate_id: 1,
                local_hash: hash,
            }),
        );
    };
    add_item(
        &mut table,
        "p0$cmp_clean",
        1,
        BodySemantic::Ordinary,
        &["p1$dep_eq"],
        true,
    );
    add_item(
        &mut table,
        "p0$cmp_ptr_eq",
        3,
        BodySemantic::Ordinary,
        &["p1$dep_ptr_eq"],
        true,
    );
    add_item(
        &mut table,
        "p1$dep_eq",
        2,
        BodySemantic::Ordinary,
        &["mires_rc_deref"],
        false,
    );
    add_item(
        &mut table,
        "p1$dep_ptr_eq",
        4,
        BodySemantic::Ordinary,
        &[],
        false,
    );
    add_item(
        &mut table,
        "mires_rc_deref",
        5,
        BodySemantic::Standard(StandardOperation::RcDeref),
        &[],
        false,
    );
    funcs.insert(JsName::from("p0$cmp_clean"), Ok(f_p0_clean));
    funcs.insert(JsName::from("p0$cmp_ptr_eq"), Ok(f_p0_bad));
    funcs.insert(JsName::from("p1$dep_eq"), Ok(f_p1_eq));
    funcs.insert(JsName::from("p1$dep_ptr_eq"), Ok(f_p1_ptr_eq));
    funcs.insert(JsName::from("mires_rc_deref"), Ok(f_p1_rc_deref));

    let part0 = vec![JsName::from("p0$cmp_clean"), JsName::from("p0$cmp_ptr_eq")];
    let part1 = vec![
        JsName::from("p1$dep_eq"),
        JsName::from("p1$dep_ptr_eq"),
        JsName::from("mires_rc_deref"),
    ];
    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let solved = assert_full_parity(
        &table,
        &funcs,
        &[part0, part1],
        &opts,
        ParityConfig::default(),
    );

    let id_free = solved.analysis.plan.identity_free_array_params();
    assert_eq!(
        id_free.get(&JsName::from("p0$cmp_clean")).copied(),
        Some(0b11),
        "ThinLTO cross-partition solver MUST preserve identity_free_array_params for p0$cmp_clean"
    );
    assert_eq!(
        id_free.get(&JsName::from("p1$dep_eq")).copied(),
        Some(0b11),
        "ThinLTO cross-partition solver MUST preserve identity_free_array_params for p1$dep_eq"
    );
    assert!(
        !id_free.contains_key(&JsName::from("p0$cmp_ptr_eq")),
        "SOUNDNESS: cross-partition caller of pointer-Eq helper MUST fail closed"
    );
    assert!(
        !id_free.contains_key(&JsName::from("p1$dep_ptr_eq")),
        "SOUNDNESS: pointer-Eq callee MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "2-partition ThinLTO parity, wire round-trip, and narrow cache-slice hash test for intrusive NativeRc"
)]
fn intrusive_native_rc_thin_lto_parity_wire_and_hash_slice() {
    use mires_jir_ssa::repr::FuncBuilder;
    use mires_object::jir::types::{
        AdtKind, DropKind, FieldDescriptor, FieldKey, HeapAllocator, NominalAbi, PinnedBoundary,
        StructCandidate, StructMeta,
    };
    let nz = |n: u64| NonZeroU64::new(n).unwrap();

    let mut interns = Interns::new();
    let s_global = interns.intern_str("Global");
    let s_inner = interns.intern_str("RcInner");
    let s_rc = interns.intern_str("Rc");
    let s_weak = interns.intern_str("Weak");
    let s_strong = interns.intern_str("strong");
    let s_weak_f = interns.intern_str("weak");
    let s_val = interns.intern_str("value");
    let s_ptr = interns.intern_str("ptr");
    let s_alloc = interns.intern_str("alloc");
    let s_kind = interns.intern_str("kind");
    let s_dom = interns.intern_str("dom");
    let s_node = interns.intern_str("Node");
    let s_get_mut = interns.intern_str("mires_rc_get_mut_unchecked");
    let s_p1_mut = interns.intern_str("p1$mut_rc");
    let s_p1_unsize = interns.intern_str("p1$unsize_rc");

    let alloc_crate = 2u64;
    let app_crate = 9u64;
    let unit_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let global_ty = TypeId(3);
    let dyn_ty = TypeId(4);
    let s_good = TypeId(10);
    let s_mut = TypeId(11);
    let s_dyn_src = TypeId(12);

    interns.types.insert(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, nz(1)),
        js: JsFacts::plain(unit_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz(4)),
        js: JsFacts::plain(u32_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: global_ty,
        name: Some(s_global),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_global,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(0, nz(1)),
        js: JsFacts::plain(global_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: dyn_ty,
        name: None,
        kind: TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                DefinitionId {
                    crate_id: app_crate,
                    local_hash: 99,
                },
            )),
            auto: Vec::new(),
        },
        layout: LayoutFacts::unsized_layout(0, nz(1)),
        js: JsFacts::plain(dyn_ty),
    });
    for (ty, hash) in [(s_good, 10u64), (s_mut, 11), (s_dyn_src, 12)] {
        interns.types.insert(TypeDescriptor {
            id: ty,
            name: Some(s_node),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: app_crate,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_kind),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_dom),
                            ty: u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz(4)),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(ty)
            },
        });
    }

    let mut next_id = 20u128;
    let mut add_rc_family = |pointee: TypeId, base_hash: u64| -> (TypeId, TypeId) {
        let inner = TypeId(next_id);
        let ptr_inner = TypeId(next_id + 1);
        let rc = TypeId(next_id + 2);
        let wk = TypeId(next_id + 3);
        next_id += 4;
        let sized = interns
            .types
            .get(pointee)
            .is_some_and(|d| d.layout.is_sized());
        interns.types.insert(TypeDescriptor {
            id: inner,
            name: Some(s_inner),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: base_hash,
                },
                args: vec![pointee],
                abi: NominalAbi::C,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_weak_f),
                            ty: u32_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: pointee,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: if sized {
                LayoutFacts::sized(16, nz(4))
            } else {
                LayoutFacts::unsized_layout(8, nz(4))
            },
            js: JsFacts::plain(inner),
        });
        interns.types.insert(TypeDescriptor {
            id: ptr_inner,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: inner,
                mutable: false,
            },
            layout: LayoutFacts::sized(if sized { 4 } else { 8 }, nz(4)),
            js: JsFacts::plain(ptr_inner),
        });
        interns.types.insert(TypeDescriptor {
            id: rc,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: base_hash + 1,
                },
                args: vec![pointee, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: global_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(if sized { 4 } else { 8 }, nz(4)).with_drop(DropKind::Own),
            js: JsFacts::plain(rc),
        });
        interns.types.insert(TypeDescriptor {
            id: wk,
            name: Some(s_weak),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: base_hash + 2,
                },
                args: vec![pointee, global_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_weak,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: global_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(if sized { 4 } else { 8 }, nz(4)).with_drop(DropKind::Own),
            js: JsFacts::plain(wk),
        });
        (rc, wk)
    };

    let (rc_good, wk_good) = add_rc_family(s_good, 100);
    let (rc_mut, wk_mut) = add_rc_family(s_mut, 110);
    let (rc_dyn_src, wk_dyn_src) = add_rc_family(s_dyn_src, 120);
    let (rc_dyn, _) = add_rc_family(dyn_ty, 130);
    let mut_rc_mut = TypeId(next_id);
    interns.types.insert(TypeDescriptor {
        id: mut_rc_mut,
        name: None,
        kind: TypeKind::Reference {
            pointee: rc_mut,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, nz(4)),
        js: JsFacts::plain(mut_rc_mut),
    });

    let o0 = OriginId(0);
    let mk_id = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: app_crate,
            local_hash: h,
        },
        instantiation: 0,
    };
    let mk_sig = |arguments: Vec<TypeId>, result: TypeId| Signature {
        arguments,
        result,
        abi: AbiSignature::default(),
    };

    // p0$root calls p1$mut_rc and p1$unsize_rc across partitions while keeping rc_good clean.
    let f_p0_root = {
        let mut b = FuncBuilder::new(
            mk_id(1),
            mk_sig(vec![rc_good, wk_good, mut_rc_mut, rc_dyn_src], unit_ty),
        );
        let e = FuncBuilder::ENTRY;
        let _ = b.param(rc_good, o0);
        let _ = b.param(wk_good, o0);
        let p_mut = b.param(mut_rc_mut, o0);
        let p_dyn = b.param(rc_dyn_src, o0);
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(2),
                    link_name: s_p1_mut,
                },
                args: vec![p_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            o0,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(3),
                    link_name: s_p1_unsize,
                },
                args: vec![p_dyn],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            o0,
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };

    let f_p1_mut = {
        let mut b = FuncBuilder::new(mk_id(2), mk_sig(vec![mut_rc_mut], unit_ty));
        let e = FuncBuilder::ENTRY;
        let p0 = b.param(mut_rc_mut, o0);
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: alloc_crate,
                            local_hash: 500,
                        },
                        instantiation: 0,
                    },
                    link_name: s_get_mut,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeRcGetMutUnchecked),
            },
            o0,
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };

    let f_p1_unsize = {
        let mut b = FuncBuilder::new(mk_id(3), mk_sig(vec![rc_dyn_src], rc_dyn));
        let e = FuncBuilder::ENTRY;
        let p0 = b.param(rc_dyn_src, o0);
        let u = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p0,
                from: rc_dyn_src,
                to: rc_dyn,
            },
            rc_dyn,
            o0,
        );
        b.terminate(e, RTerm::Return(Some(u)));
        b.finish()
    };

    let f_p1_get_mut_hook = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 500,
                },
                instantiation: 0,
            },
            mk_sig(vec![mut_rc_mut], unit_ty),
        );
        let _ = b.param(mut_rc_mut, o0);
        b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        b.finish()
    };

    let interns_arc = Arc::new(interns);
    let mut table = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    let mk_sig_fn_item = |name: &str,
                          crate_id: u64,
                          local_hash: u64,
                          semantic: BodySemantic,
                          refs: &[&str],
                          root: bool,
                          sig: Signature|
     -> LinkItem {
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
            signature: sig,
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(linkage.clone());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            OriginTable::empty(StrId(0)),
            Arc::clone(&interns_arc),
        );
        LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Fn,
            crate_name: if crate_id == alloc_crate {
                "alloc".to_owned()
            } else {
                "app".to_owned()
            },
            debug_path: name.to_owned(),
            js: String::new(),
            refs: refs.iter().map(|s| JsName::from(*s)).collect(),
            zombies: Vec::new(),
            linkage,
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir,
        }
    };
    for (name, crate_id, hash, semantic, refs, root, sig) in [
        (
            "p0$root",
            app_crate,
            1u64,
            BodySemantic::Ordinary,
            &["p1$mut_rc", "p1$unsize_rc"][..],
            true,
            f_p0_root.sig.clone(),
        ),
        (
            "p1$mut_rc",
            app_crate,
            2,
            BodySemantic::Ordinary,
            &["mires_rc_get_mut_unchecked"][..],
            false,
            f_p1_mut.sig.clone(),
        ),
        (
            "p1$unsize_rc",
            app_crate,
            3,
            BodySemantic::Ordinary,
            &[][..],
            false,
            f_p1_unsize.sig.clone(),
        ),
        (
            "mires_rc_get_mut_unchecked",
            alloc_crate,
            500,
            BodySemantic::Standard(StandardOperation::NativeRcGetMutUnchecked),
            &[][..],
            false,
            f_p1_get_mut_hook.sig.clone(),
        ),
    ] {
        table.insert(
            JsName::from(name),
            mk_sig_fn_item(name, crate_id, hash, semantic, refs, root, sig),
        );
    }
    funcs.insert(JsName::from("p0$root"), Ok(f_p0_root));
    funcs.insert(JsName::from("p1$mut_rc"), Ok(f_p1_mut));
    funcs.insert(JsName::from("p1$unsize_rc"), Ok(f_p1_unsize));
    funcs.insert(
        JsName::from("mires_rc_get_mut_unchecked"),
        Ok(f_p1_get_mut_hook),
    );

    let part0 = vec![JsName::from("p0$root")];
    let part1 = vec![
        JsName::from("p1$mut_rc"),
        JsName::from("p1$unsize_rc"),
        JsName::from("mires_rc_get_mut_unchecked"),
    ];
    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let solved = assert_full_parity(
        &table,
        &funcs,
        &[part0.clone(), part1],
        &opts,
        ParityConfig::default(),
    );

    let plan = &solved.analysis.plan;
    assert!(
        plan.is_intrusive_native_rc(&interns_arc.types, rc_good)
            && plan.is_intrusive_native_rc(&interns_arc.types, wk_good),
        "clean Rc<Good>/Weak<Good> must be intrusive in BOTH monolithic and ThinLTO"
    );
    assert!(
        !plan.is_intrusive_native_rc(&interns_arc.types, rc_mut)
            && !plan.is_intrusive_native_rc(&interns_arc.types, wk_mut),
        "cross-partition get_mut MUST disqualify Rc<Mut>/Weak<Mut>"
    );
    assert!(
        !plan.is_intrusive_native_rc(&interns_arc.types, rc_dyn_src)
            && !plan.is_intrusive_native_rc(&interns_arc.types, wk_dyn_src),
        "cross-partition Rc<T> -> Rc<dyn Trait> MUST disqualify Rc<DynSrc>/Weak<DynSrc>"
    );

    // Narrow cache-slice hash sensitivity test for Section 17:
    let std_crates = BTreeSet::from([alloc_crate]);
    let facts_p0 = scan_partition_heap_facts(&table, &funcs, &part0, &std_crates, None);
    let hash_for = |handles: BTreeSet<TypeId>, pointees: BTreeSet<TypeId>| {
        let mut hp = plan.clone();
        hp.set_ext(crate::analysis::heap::HeapPlanExt {
            intrusive_native_rc_types: handles,
            intrusive_native_rc_pointees: pointees,
            ..Default::default()
        });
        let mut h = Hasher128::new();
        hash_partition_heap_slice(
            &mut h,
            &facts_p0,
            &hp,
            ByteViewPlan::ProxyFreeElideScalar,
            true,
            false,
        );
        h.finish()
    };
    let h_with = hash_for(BTreeSet::from([rc_good]), BTreeSet::from([s_good]));
    let h_without = hash_for(BTreeSet::new(), BTreeSet::new());
    let h_unrelated = hash_for(
        BTreeSet::from([rc_good, TypeId(99_991)]),
        BTreeSet::from([s_good, TypeId(99_992)]),
    );
    assert_ne!(
        h_with, h_without,
        "partition-referenced intrusive NativeRc decision MUST affect Stage 2 cache slice hash"
    );
    assert_eq!(
        h_with, h_unrelated,
        "unrelated crate's intrusive NativeRc TypeId MUST NOT invalidate this partition's cache key"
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

#[test]
fn box_scan_acc_has_prefix_or_field_raw_ptrs_survives_compact_wire_and_fast_merge() {
    let acc = BoxScanAcc {
        has_prefix_or_field_raw_ptrs: true,
        ..BoxScanAcc::default()
    };
    assert!(!acc.is_empty());

    let compact = CompactBoxScanAcc::from_box_acc(&acc);
    assert!(compact.has_prefix_or_field_raw_ptrs);
    let roundtrip = compact.to_box_acc();
    assert!(roundtrip.has_prefix_or_field_raw_ptrs);

    let facts = PartitionHeapFacts {
        allocator_provider: AllocatorProvider::Default,
        has_native_type_candidate: false,
        str_pool: vec![JsName::from("prefix_cast_fn")],
        items: vec![ItemHeapFact {
            name: 0,
            kind: ItemKind::Fn,
            flags: FLAG_IS_ROOT | FLAG_HAS_FUNC_ENTRY | FLAG_IS_JIR_FUNC,
            std_op: None,
            item_refs: Vec::new(),
            dead_intrinsic_fallbacks: Vec::new(),
            bv_direct_refs: Vec::new(),
            unsize_vtable_queries: Vec::new(),
            jir_callees: Vec::new(),
            packed_arr_candidates: Vec::new(),
            packed_arr_disqualified: Vec::new(),
            box_acc: Some(Box::new(compact)),
            field_ref_params: Vec::new(),
            addr_free_ref_params: Vec::new(),
            pending_field_slot_borrows: Vec::new(),
            raw_alloc: None,
        }],
        ..PartitionHeapFacts::default()
    };
    let wire = facts.to_wire_bytes();
    let decoded = PartitionHeapFacts::from_wire_bytes(&wire).expect("valid v28 wire");
    assert_eq!(decoded, facts);
    let solved = solve_heap_and_byte_views_from_partition_facts(
        &[&decoded],
        &Opts::default(),
        false,
        false,
        &BTreeMap::new(),
        None,
    );
    assert!(
        solved.analysis.plan.has_escaping_field_slot_ptrs(),
        "ThinLTO solve must propagate has_prefix_or_field_raw_ptrs into HeapPlan::has_escaping_field_slot_ptrs"
    );
}
