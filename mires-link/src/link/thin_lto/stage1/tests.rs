//! Unit tests for Stage 1 ThinLTO summary solving, slicing, caching, and probes.

use super::buckets::*;
use super::keys::*;
use super::str_prov::*;
use super::summary::*;
use super::*;

use crate::analysis::heap::TypedHeapMode;
use crate::item::LinkJir;
use crate::jir::summary::ItemSummary;
use mires_object::item::{AllocShimBody, AllocatorProvider, SynthesizedItem};
use mires_object::jir::summary::{
    ThinFlags, ThinFnSummary, ThinSummary, ThinSummaryKind, THIN_SUMMARY_FORMAT,
};
use mires_object::object::{ItemKind, Object, SectionId};

use crate::item::{read_object, ItemMap, Linkage};
use crate::jir::interns::Interns;
use crate::jir::origin::OriginTable;
use crate::jir::semantic::{
    AbiSignature, BasicBlock, Body, BodySemantic, FnBody, InlineHint, ItemId, Local, LocalRole,
    Signature, Terminator,
};
use crate::jir::summary::{ItemClass, ThinCallEdge, ThinVtableFact};
use crate::opts::{OptimizerConfig, Profile, ThinLtoMode};

fn base_thin(est_bytes: u32) -> ThinSummary {
    ThinSummary::new(
        ThinFlags::empty(),
        est_bytes,
        ThinSummaryKind::Function(ThinFnSummary {
            inline_hint: InlineHint::None,
            block_count: 1,
            op_count: 4,
            param_count: 1,
            call_edges: Vec::new(),
            dyn_disqualified_traits: Vec::new(),
            enum_escape_types: Vec::new(),
            drop_glue_ty: None,
        }),
    )
}

fn fn_thin_mut(thin: &mut ThinSummary) -> &mut ThinFnSummary {
    thin.as_fn_mut().expect("function thin summary")
}

fn fn_item(
    name: &str,
    crate_name: &str,
    debug_path: &str,
    refs: &[&str],
    sem_tag: &[u8],
    thin: Option<ThinSummary>,
) -> LinkItem {
    let js_name = JsName::new(name.to_owned());
    let h = Hash128::of(sem_tag);
    let inline_hint = thin
        .as_ref()
        .map_or(InlineHint::None, ThinSummary::inline_hint);
    let abi = AbiSignature {
        parameters: thin.as_ref().map_or(0, |t| u16::from(t.param_count())),
        spread: None,
        caller_location: false,
        inline: inline_hint,
    };
    let summary = ItemSummary::synthetic_available(js_name.clone(), None)
        .with_hashes(h, h)
        .with_abi(Some(abi))
        .with_class(ItemClass::SCALAR_LEAF)
        .with_thin(thin);
    LinkItem {
        name: js_name,
        kind: ItemKind::Fn,
        js: String::new(),
        refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: debug_path.to_owned(),
        crate_name: crate_name.to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Unknown,
        jir: LinkJir::from_summary(summary),
    }
}

fn vtable_item(
    name: &str,
    crate_name: &str,
    debug_path: &str,
    concrete: TypeId,
    trait_ref: Option<DefinitionId>,
    methods: &[&str],
    extra_refs: &[&str],
) -> LinkItem {
    let js_name = JsName::new(name.to_owned());
    let h = Hash128::of(name.as_bytes());
    let thin = ThinSummary::new(
        ThinFlags::HAS_BOX_OR_UNSIZE,
        32,
        ThinSummaryKind::Vtable(ThinVtableFact {
            concrete,
            trait_ref: trait_ref.map(mires_object::jir::semantic::TraitRefKey::non_generic),
            methods: methods
                .iter()
                .map(|m| Some(JsName::new((*m).to_owned())))
                .collect(),
        }),
    );
    let summary = ItemSummary::synthetic_available(js_name.clone(), None)
        .with_kind(ItemKind::Vtable)
        .with_hashes(h, h)
        .with_class(ItemClass::VTABLE)
        .with_thin(Some(thin));
    let mut refs: BTreeSet<JsName> = methods
        .iter()
        .chain(extra_refs.iter())
        .map(|r| JsName::new((*r).to_owned()))
        .collect();
    refs.remove(&js_name);
    LinkItem {
        name: js_name,
        kind: ItemKind::Vtable,
        js: String::new(),
        refs,
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: debug_path.to_owned(),
        crate_name: crate_name.to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Unknown,
        jir: LinkJir::from_summary(summary),
    }
}

fn same_bucket_name_in_crate(
    crate_name: &str,
    existing_name: &str,
    prefix: &str,
    opts: &Opts,
) -> String {
    let probe = fn_item(
        existing_name,
        crate_name,
        &format!("{crate_name}::m::{existing_name}"),
        &[],
        b"a",
        Some(base_thin(32)),
    );
    let existing_pid = stage1_partition_id_for(&probe, opts);
    (0..512)
        .map(|i| format!("{prefix}_{i}"))
        .find(|cand| {
            let other = fn_item(
                cand,
                crate_name,
                &format!("{crate_name}::m::{cand}"),
                &[],
                b"b",
                Some(base_thin(32)),
            );
            stage1_partition_id_for(&other, opts) == existing_pid
        })
        .expect("matching bucket exists within 512 candidates")
}

#[test]
fn stage1_solves_without_decoding_any_jir_body() {
    // Build a real encoded JIR-S object so items start in `LinkJir::Encoded`.
    let mut interns = Interns::default();
    let unit_ty = TypeId(1);
    let main_path = interns.strings.intern("app::main".to_owned());
    let helper_path = interns.strings.intern("app::helper".to_owned());
    interns
        .types
        .insert(mires_object::jir::types::TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: mires_object::jir::types::TypeKind::Tuple(Vec::new()),
            layout: mires_object::jir::types::LayoutFacts::zst(),
            js: mires_object::jir::types::JsFacts::plain(unit_ty),
        });
    let make_fn_body = |local_hash: u64| {
        let mut locals = mires_object::index_vec::IndexVec::new();
        locals.push(Local {
            ty: unit_ty,
            role: LocalRole::Return,
        });
        let mut blocks = mires_object::index_vec::IndexVec::new();
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return,
            cleanup: false,
        });
        Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash,
                },
                instantiation: u128::from(local_hash),
            },
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: unit_ty,
                abi: AbiSignature::default(),
            },
            locals,
            blocks,
        })
    };

    let main_name = JsName::new("main".to_owned());
    let helper_name = JsName::new("helper$h1".to_owned());
    let js_main = mires_object::item::JsItem::new_jir(
        main_name.clone(),
        ItemKind::Fn,
        BTreeSet::from([helper_name.clone()]),
        Vec::new(),
        Linkage::exported(main_name),
        "app::main".to_owned(),
        mires_object::item::JsItemPayload::encoded(mires_object::item::JirItem {
            body: make_fn_body(1),
            origins: OriginTable::empty(main_path),
        }),
    );
    let js_helper = mires_object::item::JsItem::new_jir(
        helper_name,
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::internal(),
        "app::helper".to_owned(),
        mires_object::item::JsItemPayload::encoded(mires_object::item::JirItem {
            body: make_fn_body(2),
            origins: OriginTable::empty(helper_path),
        }),
    );
    let identity = mires_object::item::ObjectIdentity::default();
    let bytes = mires_object::item::write_object(
        &[js_main, js_helper],
        "app",
        &identity,
        interns,
        &BTreeMap::new(),
    );
    let read = read_object(&bytes)
        .expect("valid object")
        .expect("contains mires object");

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    for item in read.items {
        assert!(
            matches!(item.jir, LinkJir::Encoded { .. }),
            "fixture item must start in LinkJir::Encoded"
        );
        assert!(item.jir.body().is_none());
        table.insert(item.name.clone(), item);
    }
    let reachable: Vec<JsName> = table.keys().cloned().collect();
    let opts = Opts::for_profile(Profile::ReleaseFast);

    let plan =
        solve_stage1_with_str_prov_mode(&table, &reachable, &opts, None, StrProvenanceMode::Auto);

    assert!(!plan.any_missing_summary());
    assert_eq!(plan.partitions.len(), plan.slices.len());
    assert!(!plan.fat_str());
    assert!(!plan.track_panic_unwind());
    assert_eq!(plan.byte_views, ByteViewPlan::DirectInline);
    assert!(!plan.heap.any_boxed());
    assert!(!plan.heap.boxed_defs().is_all());
    assert!(!plan.heap.boxed_non_adt_keys().is_all());

    // Also exercise the top-level `solve_stage1` entry point and confirm zero body decoding.
    let plan_env = solve_stage1(&table, &reachable, &opts, None);
    assert!(!plan_env.any_missing_summary());
    assert_eq!(plan_env.partitions, plan.partitions);

    for item in table.values() {
        assert!(
            item.jir.body().is_none(),
            "Stage 1 must NEVER decode S3 body for `{}`",
            item.name.as_str()
        );
    }
}

#[test]
fn cross_partition_inline_import_selection_criteria_skips_and_cap() {
    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();

    // Caller in crate_a with edges to a matrix of callees in crate_b.
    let mut caller_thin = base_thin(200);
    let mut caller_refs: Vec<&str> = Vec::new();

    let add_edge = |thin: &mut ThinSummary,
                    refs: &mut Vec<&'static str>,
                    callee: &'static str,
                    in_loop: bool,
                    const_arg_mask: u16| {
        refs.push(callee);
        fn_thin_mut(thin).call_edges.push(ThinCallEdge {
            callee: JsName::new(callee.to_owned()),
            in_loop,
            const_arg_mask,
            call_count: 1,
        });
    };

    // 1. Always-inline <= 512 (compact) / <= 2048 (speed).
    add_edge(&mut caller_thin, &mut caller_refs, "always_ok", false, 0);
    add_edge(&mut caller_thin, &mut caller_refs, "always_big", false, 0);
    // 1b. Inline-hint (`#[inline]`) <= 256 (compact) / <= 768 (speed).
    add_edge(&mut caller_thin, &mut caller_refs, "hint_ok", false, 0);
    add_edge(&mut caller_thin, &mut caller_refs, "hint_big", false, 0);
    add_edge(&mut caller_thin, &mut caller_refs, "hint_huge", false, 0);
    // 2. Pure leaf <= 256 (compact) / <= 512 (speed).
    add_edge(&mut caller_thin, &mut caller_refs, "leaf_ok", false, 0);
    add_edge(&mut caller_thin, &mut caller_refs, "leaf_big", false, 0);
    // 3. In-loop <= 384 (compact) / <= 2048 (speed).
    add_edge(&mut caller_thin, &mut caller_refs, "loop_ok", true, 0);
    add_edge(&mut caller_thin, &mut caller_refs, "loop_big", true, 0);
    // 4. Const-arg <= 256 (compact) / <= 768 (speed).
    add_edge(&mut caller_thin, &mut caller_refs, "const_ok", false, 0b10);
    add_edge(&mut caller_thin, &mut caller_refs, "const_big", false, 0b01);
    // 5. Sole-caller <= 2048 (compact) / <= 4096 (speed).
    add_edge(&mut caller_thin, &mut caller_refs, "sole_ok", false, 0);
    add_edge(&mut caller_thin, &mut caller_refs, "sole_big", false, 0);
    // 6. Small general helper <= 160 (compact) / <= 256 (speed).
    add_edge(&mut caller_thin, &mut caller_refs, "small_ok", false, 0);
    add_edge(&mut caller_thin, &mut caller_refs, "medium_skip", false, 0);
    add_edge(&mut caller_thin, &mut caller_refs, "medium_big", false, 0);
    // 7. Skips: Never, Host, Cleanup (>128 compact), Diverging, Self-recursive, Same-partition.
    add_edge(&mut caller_thin, &mut caller_refs, "never_tiny", true, 1);
    add_edge(&mut caller_thin, &mut caller_refs, "host_tiny", true, 1);
    add_edge(&mut caller_thin, &mut caller_refs, "cleanup_big", true, 1);
    add_edge(
        &mut caller_thin,
        &mut caller_refs,
        "diverging_tiny",
        false,
        0,
    );
    add_edge(
        &mut caller_thin,
        &mut caller_refs,
        "self_rec_tiny",
        false,
        0,
    );
    let opts = Opts::for_profile(Profile::ReleaseFast);
    let same_part_name = same_bucket_name_in_crate("crate_a", "caller_a", "same_part_fn", &opts);
    fn_thin_mut(&mut caller_thin).call_edges.push(ThinCallEdge {
        callee: JsName::new(same_part_name.clone()),
        in_loop: false,
        const_arg_mask: 0,
        call_count: 1,
    });
    let mut caller_refs_owned: Vec<&str> = caller_refs.clone();
    caller_refs_owned.push(&same_part_name);

    let mut caller = fn_item(
        "caller_a",
        "crate_a",
        "crate_a::entry::run",
        &caller_refs_owned,
        b"caller_a",
        Some(caller_thin),
    );
    caller.linkage = Linkage::exported(caller.name.clone());
    let pid_a_fast = stage1_partition_id_for(&caller, &opts);
    let speed_opts = Opts::for_profile(Profile::ReleaseSpeed);
    let pid_a_speed = stage1_partition_id_for(&caller, &speed_opts);
    table.insert(caller.name.clone(), caller);

    // Second caller in crate_c so non-sole callees have 2 referrers.
    let shared_names = [
        "always_ok",
        "always_big",
        "hint_ok",
        "hint_big",
        "hint_huge",
        "leaf_ok",
        "leaf_big",
        "loop_ok",
        "loop_big",
        "const_ok",
        "const_big",
        "small_ok",
        "medium_skip",
        "medium_big",
    ];
    let mut other_caller_thin = base_thin(200);
    for &n in &shared_names {
        fn_thin_mut(&mut other_caller_thin)
            .call_edges
            .push(ThinCallEdge {
                callee: JsName::new(n.to_owned()),
                in_loop: false,
                const_arg_mask: 0,
                call_count: 1,
            });
    }
    let mut other_caller = fn_item(
        "caller_c",
        "crate_c",
        "crate_c::other::run",
        &shared_names,
        b"caller_c",
        Some(other_caller_thin),
    );
    other_caller.linkage = Linkage::exported(other_caller.name.clone());
    table.insert(other_caller.name.clone(), other_caller);

    // Install crate_b callees.
    let mut insert_b = |name: &str, mut thin: ThinSummary, extra_refs: &[&str]| {
        if name == "self_rec_tiny" {
            fn_thin_mut(&mut thin).call_edges.push(ThinCallEdge {
                callee: JsName::new(name.to_owned()),
                in_loop: false,
                const_arg_mask: 0,
                call_count: 1,
            });
        }
        let item = fn_item(
            name,
            "crate_b",
            &format!("crate_b::lib::{name}"),
            extra_refs,
            name.as_bytes(),
            Some(thin),
        );
        table.insert(item.name.clone(), item);
    };

    let mut t = base_thin(512);
    fn_thin_mut(&mut t).inline_hint = InlineHint::Always;
    insert_b("always_ok", t, &[]);

    let mut t = base_thin(513);
    fn_thin_mut(&mut t).inline_hint = InlineHint::Always;
    insert_b("always_big", t, &[]);

    let mut t = base_thin(256);
    fn_thin_mut(&mut t).inline_hint = InlineHint::Hint;
    insert_b("hint_ok", t, &[]);

    let mut t = base_thin(500);
    fn_thin_mut(&mut t).inline_hint = InlineHint::Hint;
    insert_b("hint_big", t, &[]);

    let mut t = base_thin(769);
    fn_thin_mut(&mut t).inline_hint = InlineHint::Hint;
    insert_b("hint_huge", t, &[]);

    let mut t = base_thin(256);
    t.flags = ThinFlags::IS_PURE_LEAF;
    insert_b("leaf_ok", t, &[]);

    let mut t = base_thin(257);
    t.flags = ThinFlags::IS_PURE_LEAF;
    insert_b("leaf_big", t, &[]);

    insert_b("loop_ok", base_thin(384), &[]);
    insert_b("loop_big", base_thin(385), &[]);
    insert_b("const_ok", base_thin(256), &[]);
    insert_b("const_big", base_thin(257), &[]);
    insert_b("sole_ok", base_thin(2_048), &[]);
    insert_b("sole_big", base_thin(2_049), &[]);
    insert_b("small_ok", base_thin(160), &[]);
    insert_b("medium_skip", base_thin(250), &[]);
    insert_b("medium_big", base_thin(257), &[]);

    let mut t = base_thin(40);
    fn_thin_mut(&mut t).inline_hint = InlineHint::Never;
    insert_b("never_tiny", t, &[]);

    let mut t = base_thin(40);
    t.flags = ThinFlags::HAS_HOST_OR_ZOMBIE;
    insert_b("host_tiny", t, &[]);

    let mut t = base_thin(200);
    t.flags = ThinFlags::HAS_CLEANUP;
    insert_b("cleanup_big", t, &[]);

    let mut t = base_thin(40);
    t.flags = ThinFlags::IS_DIVERGING;
    insert_b("diverging_tiny", t, &[]);

    insert_b("self_rec_tiny", base_thin(40), &[]);

    // Same-partition callee in crate_a::entry.
    let local_fn = fn_item(
        &same_part_name,
        "crate_a",
        "crate_a::entry::helper",
        &[],
        b"same_part_fn",
        Some(base_thin(40)),
    );
    assert_eq!(stage1_partition_id_for(&local_fn, &opts), pid_a_fast);
    table.insert(local_fn.name.clone(), local_fn);

    let reachable: Vec<JsName> = table.keys().cloned().collect();
    let plan =
        solve_stage1_with_str_prov_mode(&table, &reachable, &opts, None, StrProvenanceMode::Auto);

    let slice_a = &plan.slices[&pid_a_fast];
    let expected_imports: BTreeSet<JsName> = [
        "always_ok",
        "hint_ok",
        "leaf_ok",
        "loop_ok",
        "const_ok",
        "sole_ok",
        "small_ok",
    ]
    .into_iter()
    .map(|s| JsName::new(s.to_owned()))
    .collect();
    assert_eq!(slice_a.inline_imports, expected_imports);
    assert!(slice_a
        .local_only_callees
        .contains(&JsName::new(same_part_name)));
    assert_eq!(
        plan.sole_callers.get(&JsName::new("sole_ok".to_owned())),
        Some(&JsName::new("caller_a".to_owned()))
    );
    assert!(!plan
        .sole_callers
        .contains_key(&JsName::new("small_ok".to_owned())));
    assert!(!plan
        .sole_callers
        .contains_key(&JsName::new("self_rec_tiny".to_owned())));

    // ReleaseSpeed lifts import budgets so the `*_big`, `medium_skip`, and in-loop/sole-caller
    // `cleanup_big` callees qualify, while never/host/cold-cleanup/diverging/self-recursive/
    // same-partition callees stay excluded.
    let size_opts = Opts::for_profile(Profile::ReleaseSize);
    assert_ne!(
        thin_lto_opts_hash(&speed_opts),
        thin_lto_opts_hash(&size_opts),
        "thin_lto_opts_hash must distinguish ReleaseSpeed vs ReleaseSize"
    );
    let speed_plan = solve_stage1_with_str_prov_mode(
        &table,
        &reachable,
        &speed_opts,
        None,
        StrProvenanceMode::Auto,
    );
    let expected_speed_imports: BTreeSet<JsName> = [
        "always_ok",
        "always_big",
        "hint_ok",
        "hint_big",
        "leaf_ok",
        "leaf_big",
        "loop_ok",
        "loop_big",
        "const_ok",
        "const_big",
        "sole_ok",
        "sole_big",
        "small_ok",
        "medium_skip",
        "cleanup_big",
    ]
    .into_iter()
    .map(|s| JsName::new(s.to_owned()))
    .collect();
    assert_eq!(
        speed_plan.slices[&pid_a_speed].inline_imports,
        expected_speed_imports
    );
}

#[test]
fn cross_partition_cleanup_import_policy_by_profile() {
    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut caller_thin = base_thin(200);
    let mut caller_refs: Vec<&str> = Vec::new();
    let mut add_edge = |callee: &'static str, in_loop: bool| {
        caller_refs.push(callee);
        fn_thin_mut(&mut caller_thin).call_edges.push(ThinCallEdge {
            callee: JsName::new(callee.to_owned()),
            in_loop,
            const_arg_mask: 0,
            call_count: 1,
        });
    };

    add_edge("cleanup_tiny", false);
    add_edge("cleanup_cold_200", false);
    add_edge("cleanup_cold_300", false);
    add_edge("cleanup_loop_500", true);
    add_edge("cleanup_always_500", false);
    add_edge("cleanup_sole_1500", false);
    add_edge("cleanup_sole_2500", false);

    let mut caller_a = fn_item(
        "caller_a",
        "crate_a",
        "crate_a::entry::run",
        &caller_refs,
        b"caller_a",
        Some(caller_thin),
    );
    caller_a.linkage = Linkage::exported(caller_a.name.clone());
    let caller_a_key = caller_a.name.clone();
    table.insert(caller_a_key.clone(), caller_a);

    // Second caller in crate_c so non-sole cleanup callees have 2 referrers.
    let shared = [
        "cleanup_tiny",
        "cleanup_cold_200",
        "cleanup_cold_300",
        "cleanup_loop_500",
        "cleanup_always_500",
    ];
    let mut other_thin = base_thin(200);
    for &name in &shared {
        fn_thin_mut(&mut other_thin).call_edges.push(ThinCallEdge {
            callee: JsName::new(name.to_owned()),
            in_loop: false,
            const_arg_mask: 0,
            call_count: 1,
        });
    }
    let mut caller_c = fn_item(
        "caller_c",
        "crate_c",
        "crate_c::other::run",
        &shared,
        b"caller_c",
        Some(other_thin),
    );
    caller_c.linkage = Linkage::exported(caller_c.name.clone());
    table.insert(caller_c.name.clone(), caller_c);

    let mut insert_cleanup = |name: &str, est_bytes: u32, hint: InlineHint| {
        let mut thin = base_thin(est_bytes);
        thin.flags = ThinFlags::HAS_CLEANUP;
        fn_thin_mut(&mut thin).inline_hint = hint;
        let item = fn_item(
            name,
            "crate_b",
            &format!("crate_b::lib::{name}"),
            &[],
            name.as_bytes(),
            Some(thin),
        );
        table.insert(item.name.clone(), item);
    };
    insert_cleanup("cleanup_tiny", 100, InlineHint::None);
    insert_cleanup("cleanup_cold_200", 200, InlineHint::None);
    insert_cleanup("cleanup_cold_300", 300, InlineHint::None);
    insert_cleanup("cleanup_loop_500", 500, InlineHint::None);
    insert_cleanup("cleanup_always_500", 500, InlineHint::Always);
    insert_cleanup("cleanup_sole_1500", 1_500, InlineHint::None);
    insert_cleanup("cleanup_sole_2500", 2_500, InlineHint::None);

    let reachable: Vec<JsName> = table.keys().cloned().collect();
    let imports_for = |profile: Profile| {
        let opts = Opts::for_profile(profile);
        let pid_a = stage1_partition_id_for(&table[&caller_a_key], &opts);
        solve_stage1_with_str_prov_mode(&table, &reachable, &opts, None, StrProvenanceMode::Auto)
            .slices[&pid_a]
            .inline_imports
            .clone()
    };
    let to_set = |names: &[&str]| -> BTreeSet<JsName> {
        names.iter().map(|s| JsName::new((*s).to_owned())).collect()
    };

    // ReleaseFast (`ImportThresholds::COMPACT`) strictly enforces
    // IMPORT_CLEANUP_SMALL_MAX_BYTES = 128.
    assert_eq!(imports_for(Profile::ReleaseFast), to_set(&["cleanup_tiny"]));

    // ReleaseSize (`ImportThresholds::SIZE`) admits `#[inline(always)]` (<= 512 B) and
    // sole-caller (<= 2048 B) cleanup callees so strictly-shrinking cross-partition wrappers
    // collapse under `SizeFirst`'s `net <= 0` gate, while rejecting cold shared and in-loop
    // shared cleanup callees as well as >2048 B sole callers.
    assert_eq!(
        imports_for(Profile::ReleaseSize),
        to_set(&["cleanup_tiny", "cleanup_always_500", "cleanup_sole_1500"])
    );

    // ReleaseSpeed admits in_loop / inline(always) / sole-caller (<= 2048 B) and small
    // general (<= 256 B) cleanup callees while rejecting >256 B cold shared and >2048 B sole.
    assert_eq!(
        imports_for(Profile::ReleaseSpeed),
        to_set(&[
            "cleanup_tiny",
            "cleanup_cold_200",
            "cleanup_loop_500",
            "cleanup_always_500",
            "cleanup_sole_1500",
        ])
    );
}

#[test]
fn cross_partition_inline_imports_respects_cap_and_priority() {
    let size_opts = Opts::for_profile(Profile::ReleaseSize);
    let fast_opts = Opts::for_profile(Profile::ReleaseFast);
    let speed_opts = Opts::for_profile(Profile::ReleaseSpeed);
    let mut cap_table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut cap_caller_thin = base_thin(200);
    let mut cap_refs = BTreeSet::new();
    for i in 0..2_200u32 {
        let callee_name = JsName::new(format!("h_{i:04}"));
        cap_refs.insert(callee_name.clone());
        let in_loop = i == 2_199;
        fn_thin_mut(&mut cap_caller_thin)
            .call_edges
            .push(ThinCallEdge {
                callee: callee_name.clone(),
                in_loop,
                const_arg_mask: 0,
                call_count: 1,
            });
        let mut c_thin = base_thin(100 + (i % 50));
        if i == 2_198 {
            fn_thin_mut(&mut c_thin).inline_hint = InlineHint::Always;
        }
        let item = fn_item(
            callee_name.as_str(),
            "crate_b",
            &format!("crate_b::m::h_{i:04}"),
            &[],
            callee_name.as_str().as_bytes(),
            Some(c_thin),
        );
        cap_table.insert(callee_name, item);
    }
    let mut cap_caller = fn_item(
        "cap_root",
        "crate_a",
        "crate_a::m::root",
        &[],
        b"cap_root",
        Some(cap_caller_thin),
    );
    cap_caller.refs = cap_refs;
    cap_caller.linkage = Linkage::exported(cap_caller.name.clone());
    let cap_caller_key = cap_caller.name.clone();
    cap_table.insert(cap_caller_key.clone(), cap_caller);

    let cap_reach: Vec<JsName> = cap_table.keys().cloned().collect();
    for (opts, expected_cap, label) in [
        (
            &size_opts,
            ImportThresholds::SIZE.max_imports_per_partition,
            "size",
        ),
        (
            &fast_opts,
            ImportThresholds::FAST.max_imports_per_partition,
            "fast",
        ),
        (
            &speed_opts,
            ImportThresholds::SPEED.max_imports_per_partition,
            "speed",
        ),
    ] {
        let cap_pid = stage1_partition_id_for(&cap_table[&cap_caller_key], opts);
        let plan = solve_stage1_with_str_prov_mode(
            &cap_table,
            &cap_reach,
            opts,
            None,
            StrProvenanceMode::Auto,
        );
        let imports = &plan.slices[&cap_pid].inline_imports;
        assert_eq!(imports.len(), expected_cap, "{label} profile cap mismatch");
        assert!(
            imports.contains(&JsName::new("h_2199".to_owned())),
            "in_loop callee must outrank non-loop callees under {label} cap"
        );
        assert!(
            imports.contains(&JsName::new("h_2198".to_owned())),
            "inline(always) callee must outrank plain callees under {label} cap"
        );
    }
}

#[test]
fn narrow_cache_key_ignores_unrelated_partitions_and_invalidates_on_relevant_edits() {
    let opts = Opts::for_profile(Profile::ReleaseFast);
    let mod_p = "app_p::alpha";
    let mod_q = "app_q::beta";
    let q_name = "q_entry".to_owned();
    let q_extra_name = same_bucket_name_in_crate("app_q", &q_name, "q_extra", &opts);

    let mut p_thin = base_thin(120);
    fn_thin_mut(&mut p_thin).call_edges.push(ThinCallEdge {
        callee: JsName::new("shared_big".to_owned()),
        in_loop: false,
        const_arg_mask: 0,
        call_count: 1,
    });
    let mut p_item = fn_item(
        "p_entry",
        "app_p",
        &format!("{mod_p}::run"),
        &["shared_big"],
        b"p-v1",
        Some(p_thin),
    );
    p_item.linkage = Linkage::exported(p_item.name.clone());

    let mut q_item = fn_item(
        &q_name,
        "app_q",
        &format!("{mod_q}::run"),
        &["shared_big"],
        b"q-v1",
        Some(base_thin(120)),
    );
    q_item.linkage = Linkage::exported(q_item.name.clone());

    // Large external dependency (> 192 bytes, 2 callers -> not imported, only external_dep).
    let dep_item = fn_item(
        "shared_big",
        "lib_dep",
        "lib_dep::util::big",
        &[],
        b"dep-v1",
        Some(base_thin(900)),
    );

    let pid_p = stage1_partition_id_for(&p_item, &opts);
    let pid_q = stage1_partition_id_for(&q_item, &opts);
    assert_ne!(pid_p, pid_q);

    let mut table_before = BTreeMap::new();
    for it in [p_item, q_item, dep_item] {
        table_before.insert(it.name.clone(), it);
    }
    let reach_before: Vec<JsName> = table_before.keys().cloned().collect();

    let plan_before = solve_stage1_with_str_prov_mode(
        &table_before,
        &reach_before,
        &opts,
        None,
        StrProvenanceMode::Auto,
    );
    let key_p_before = plan_before.slices[&pid_p].full_key;
    let key_q_before = plan_before.slices[&pid_q].full_key;

    // 1. Edit unrelated partition Q AND add a brand-new item in Q: P's full_key MUST NOT move!
    let mut table_edit_q = table_before.clone();
    let mut q_edited = fn_item(
        &q_name,
        "app_q",
        &format!("{mod_q}::run"),
        &["shared_big", &q_extra_name],
        b"q-v2-edited",
        Some(base_thin(340)),
    );
    q_edited.linkage = Linkage::exported(q_edited.name.clone());
    let q_extra = fn_item(
        &q_extra_name,
        "app_q",
        &format!("{mod_q}::extra"),
        &[],
        b"q-extra",
        Some(base_thin(80)),
    );
    table_edit_q.insert(q_edited.name.clone(), q_edited);
    table_edit_q.insert(q_extra.name.clone(), q_extra);
    let reach_edit_q: Vec<JsName> = table_edit_q.keys().cloned().collect();
    let plan_edit_q = solve_stage1_with_str_prov_mode(
        &table_edit_q,
        &reach_edit_q,
        &opts,
        None,
        StrProvenanceMode::Auto,
    );
    assert_eq!(
        plan_edit_q.slices[&pid_p].full_key, key_p_before,
        "editing unrelated partition Q must leave partition P's full_key unchanged"
    );
    assert_ne!(
        plan_edit_q.slices[&pid_q].full_key, key_q_before,
        "editing partition Q must invalidate Q's own full_key"
    );

    // 2. Editing P's external_dep (`shared_big`) MUST invalidate P's full_key.
    let mut table_edit_dep = table_before.clone();
    table_edit_dep.insert(
        JsName::new("shared_big".to_owned()),
        fn_item(
            "shared_big",
            "lib_dep",
            "lib_dep::util::big",
            &[],
            b"dep-v2",
            Some(base_thin(900)),
        ),
    );
    let plan_edit_dep = solve_stage1_with_str_prov_mode(
        &table_edit_dep,
        &reach_before,
        &opts,
        None,
        StrProvenanceMode::Auto,
    );
    assert_ne!(plan_edit_dep.slices[&pid_p].full_key, key_p_before);

    // 3. Changing ThinLtoMode or global flags invalidates P's full_key.
    let opts_explicit = opts.clone().with_thin_lto(ThinLtoMode::On);
    let plan_opts = solve_stage1_with_str_prov_mode(
        &table_before,
        &reach_before,
        &opts_explicit,
        None,
        StrProvenanceMode::Auto,
    );
    assert_ne!(plan_opts.slices[&pid_p].full_key, key_p_before);

    let plan_fat = solve_stage1_with_str_prov_mode(
        &table_before,
        &reach_before,
        &opts,
        None,
        StrProvenanceMode::Fat,
    );
    assert_ne!(plan_fat.slices[&pid_p].full_key, key_p_before);
}

#[test]
fn fail_closed_when_any_reachable_item_lacks_valid_thin_summary() {
    let trait_def = DefinitionId {
        crate_id: 1,
        local_hash: 42,
    };
    let mut root_thin = base_thin(100);
    root_thin.flags = ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL;
    let mut root = fn_item(
        "root",
        "app",
        "app::main",
        &["vt_1", "missing_fn"],
        b"root",
        Some(root_thin),
    );
    root.linkage = Linkage::exported(root.name.clone());
    root.allocator_provider = AllocatorProvider::Default;

    let vt = vtable_item(
        "vt_1",
        "app",
        "app::vt_1",
        TypeId(99),
        Some(trait_def),
        &[],
        &[],
    );

    // Missing ThinSummary on a reachable JIR-body Fn.
    let missing = fn_item("missing_fn", "dep", "dep::missing", &[], b"missing", None);

    let mut table = BTreeMap::new();
    for it in [root, vt, missing] {
        table.insert(it.name.clone(), it);
    }
    let reachable: Vec<JsName> = table.keys().cloned().collect();
    let opts = Opts::for_profile(Profile::ReleaseFast).with_optimizer(OptimizerConfig::on());

    let plan =
        solve_stage1_with_str_prov_mode(&table, &reachable, &opts, None, StrProvenanceMode::Auto);
    assert!(plan.any_missing_summary());
    assert!(plan.fat_str());
    assert!(plan.track_panic_unwind());
    assert_eq!(plan.byte_views, ByteViewPlan::RawByteDerefs);
    assert!(!plan.heap.typed_heap_enabled());
    assert_eq!(plan.heap.typed_heap_mode(), TypedHeapMode::Off);
    assert!(!plan.heap.native_vec_enabled());
    assert!(!plan.heap.native_string_enabled());
    assert!(plan.heap.raw_alloc_reachable());
    assert!(plan.heap.non_rc_raw_alloc_reachable());
    assert!(plan.heap.any_boxed());
    assert!(plan.heap.boxed_defs().is_all());
    assert!(plan.heap.boxed_non_adt_keys().is_all());
    assert!(plan.heap.observed_zst_fields().is_all());
    assert!(plan.cha_targets.is_empty());

    // Explicit `StrProvenanceMode::Off` still wins for `fat_str` while everything else stays fail-closed.
    let plan_off =
        solve_stage1_with_str_prov_mode(&table, &reachable, &opts, None, StrProvenanceMode::Off);
    assert!(plan_off.any_missing_summary());
    assert!(!plan_off.fat_str());
    assert!(plan_off.track_panic_unwind());
    assert_eq!(plan_off.byte_views, ByteViewPlan::RawByteDerefs);

    // Stale format version also triggers fail-closed fallback.
    let bad_format_thin = base_thin(50).with_format(THIN_SUMMARY_FORMAT.wrapping_add(1));
    table.insert(
        JsName::new("missing_fn".to_owned()),
        fn_item(
            "missing_fn",
            "dep",
            "dep::missing",
            &[],
            b"missing-bad-fmt",
            Some(bad_format_thin),
        ),
    );
    let plan_bad_fmt =
        solve_stage1_with_str_prov_mode(&table, &reachable, &opts, None, StrProvenanceMode::Auto);
    assert!(plan_bad_fmt.any_missing_summary());
    assert_eq!(plan_bad_fmt.byte_views, ByteViewPlan::RawByteDerefs);
    assert!(plan_bad_fmt.cha_targets.is_empty());
}

#[test]
fn cha_relevant_slice_vtable_and_drop_glue_indexes_and_heap_fast_paths() {
    let trait_unique = DefinitionId {
        crate_id: 2,
        local_hash: 10,
    };
    let trait_multi = DefinitionId {
        crate_id: 2,
        local_hash: 20,
    };
    let trait_super = DefinitionId {
        crate_id: 2,
        local_hash: 30,
    };
    let trait_disq = DefinitionId {
        crate_id: 2,
        local_hash: 40,
    };

    let mut virtual_caller_thin = base_thin(80);
    virtual_caller_thin.flags = ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL;
    fn_thin_mut(&mut virtual_caller_thin)
        .dyn_disqualified_traits
        .push(trait_disq);
    let mut virtual_caller = fn_item(
        "virt_caller",
        "crate_v",
        "crate_v::dispatch::call",
        &[
            "vt_unique",
            "vt_multi_1",
            "vt_multi_2",
            "vt_super",
            "vt_disq",
            "dg_foo",
        ],
        b"virt_caller",
        Some(virtual_caller_thin),
    );
    let opts = Opts::for_profile(Profile::ReleaseFast);
    virtual_caller.linkage = Linkage::exported(virtual_caller.name.clone());
    virtual_caller.allocator_provider = AllocatorProvider::Default;
    let pid_v = stage1_partition_id_for(&virtual_caller, &opts);

    let mut plain_caller = fn_item(
        "plain_caller",
        "crate_p",
        "crate_p::plain::run",
        &[],
        b"plain_caller",
        Some(base_thin(80)),
    );
    plain_caller.linkage = Linkage::exported(plain_caller.name.clone());
    let pid_p = stage1_partition_id_for(&plain_caller, &opts);

    let vt_unique = vtable_item(
        "vt_unique",
        "crate_t",
        "crate_t::vt_unique",
        TypeId(101),
        Some(trait_unique),
        &[],
        &["vt_super"],
    );
    let vt_multi_1 = vtable_item(
        "vt_multi_1",
        "crate_t",
        "crate_t::vt_multi_1",
        TypeId(102),
        Some(trait_multi),
        &[],
        &[],
    );
    let vt_multi_2 = vtable_item(
        "vt_multi_2",
        "crate_t",
        "crate_t::vt_multi_2",
        TypeId(103),
        Some(trait_multi),
        &[],
        &[],
    );
    let vt_super = vtable_item(
        "vt_super",
        "crate_t",
        "crate_t::vt_super",
        TypeId(101),
        Some(trait_super),
        &[],
        &[],
    );
    let vt_disq = vtable_item(
        "vt_disq",
        "crate_t",
        "crate_t::vt_disq",
        TypeId(104),
        Some(trait_disq),
        &[],
        &[],
    );

    let mut dg_thin = base_thin(40);
    fn_thin_mut(&mut dg_thin).drop_glue_ty = Some(TypeId(555));
    let dg_item = fn_item(
        "dg_foo",
        "crate_t",
        "core::ptr::drop_in_place::<Foo>",
        &[],
        b"dg_foo",
        Some(dg_thin),
    );

    let mut table = BTreeMap::new();
    for it in [
        virtual_caller,
        plain_caller,
        vt_unique,
        vt_multi_1,
        vt_multi_2,
        vt_super,
        vt_disq,
        dg_item,
    ] {
        table.insert(it.name.clone(), it);
    }
    let reachable: Vec<JsName> = table.keys().cloned().collect();
    let opts = Opts::for_profile(Profile::ReleaseFast);

    let plan =
        solve_stage1_with_str_prov_mode(&table, &reachable, &opts, None, StrProvenanceMode::Auto);

    assert!(!plan.any_missing_summary());
    // Under ReleaseFast without any `DynUpcast` targeting `trait_super`, both `trait_unique` and
    // `trait_super` survive CHA; multi-impl and explicitly disqualified traits are excluded.
    assert_eq!(plan.cha_targets.len(), 2);
    assert_eq!(
        plan.cha_targets.get(&trait_unique),
        Some(&ChaTargets::Small {
            vtables: vec![JsName::new("vt_unique".to_owned())],
            complete: true,
        })
    );
    assert_eq!(
        plan.cha_targets.get(&trait_super),
        Some(&ChaTargets::Small {
            vtables: vec![JsName::new("vt_super".to_owned())],
            complete: true,
        })
    );
    // Virtual partition gets `relevant_cha`, plain partition gets empty `relevant_cha`.
    assert_eq!(plan.slices[&pid_v].relevant_cha, plan.cha_targets);
    assert!(plan.slices[&pid_p].relevant_cha.is_empty());

    // Summary indexes populated directly from S2.
    assert_eq!(
        plan.vtables_from_summary.get(&(
            TypeId(101),
            Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                trait_unique
            ))
        )),
        Some(&JsName::new("vt_unique".to_owned()))
    );
    assert_eq!(
        plan.drop_glue_from_summary.get(&TypeId(555)),
        Some(&JsName::new("dg_foo".to_owned()))
    );

    // Default allocator + optimized + clean summaries enables Tier-A / native Vec / native String.
    assert!(plan.heap.typed_heap_enabled());
    assert_eq!(plan.heap.typed_heap_mode(), TypedHeapMode::Unregistered);
    assert!(plan.heap.native_vec_enabled());
    assert!(plan.heap.native_string_enabled());
    assert!(plan.heap.any_boxed(), "vtables set HAS_BOX_OR_UNSIZE");
}

#[test]
fn defining_crate_id_ignores_core_alloc_monomorphizations_emitted_in_downstream_crates() {
    const CORE_CRATE_ID: u64 = 0x1111_2222_3333_4444;
    const ALLOC_CRATE_ID: u64 = 0x5555_6666_7777_8888;
    const SQLPARSER_CRATE_ID: u64 = 0x9999_aaaa_bbbb_cccc;

    let fn_with_crate_id = |name: &str,
                            emitting_crate: &str,
                            defining_crate_id: u64,
                            local_hash: u64,
                            debug_path: &str,
                            refs: &[&str],
                            flags: ThinFlags| {
        let mut item = fn_item(name, emitting_crate, debug_path, refs, name.as_bytes(), {
            let mut t = base_thin(80);
            t.flags = flags;
            Some(t)
        });
        let mut summary = item.jir.summary().expect("summary").clone();
        summary.key.item = Some(ItemId {
            definition: DefinitionId {
                crate_id: defining_crate_id,
                local_hash,
            },
            instantiation: u128::from(local_hash),
        });
        item.jir = LinkJir::from_summary(summary);
        item
    };

    let opts = Opts::for_profile(Profile::ReleaseFast);

    // 1. `core::str` & `alloc::string` monomorphizations (and a blanket impl) emitted inside
    // `libsqlparser.rlib` carry `HAS_STR_PROV_SINK`, while `sqlparser::parse` itself is clean.
    let mut table = BTreeMap::new();
    let core_anchor = fn_with_crate_id(
        "core_anchor",
        "core",
        CORE_CRATE_ID,
        1,
        "core::panicking::panic",
        &[],
        ThinFlags::EMPTY,
    );
    let alloc_anchor = fn_with_crate_id(
        "alloc_anchor",
        "alloc",
        ALLOC_CRATE_ID,
        2,
        "alloc::raw_vec::capacity_overflow",
        &[],
        ThinFlags::EMPTY,
    );
    let core_mono_in_sqlparser = fn_with_crate_id(
        "core_str_mono",
        "sqlparser",
        CORE_CRATE_ID,
        3,
        "core::str::<impl str>::as_ptr",
        &[],
        ThinFlags::HAS_STR_PROV_SINK,
    );
    let alloc_blanket_in_sqlparser = fn_with_crate_id(
        "alloc_to_string_mono",
        "sqlparser",
        ALLOC_CRATE_ID,
        4,
        "<T as alloc::string::ToString>::to_string",
        &[],
        ThinFlags::HAS_STR_PROV_SINK,
    );
    let mut sqlparser_user = fn_with_crate_id(
        "sqlparser_parse",
        "sqlparser",
        SQLPARSER_CRATE_ID,
        5,
        "sqlparser::parser::Parser::parse_sql",
        &["core_str_mono", "alloc_to_string_mono"],
        ThinFlags::EMPTY,
    );
    sqlparser_user.linkage = Linkage::exported(sqlparser_user.name.clone());

    for it in [
        core_anchor,
        alloc_anchor,
        core_mono_in_sqlparser,
        alloc_blanket_in_sqlparser,
        sqlparser_user,
    ] {
        table.insert(it.name.clone(), it);
    }
    let reachable: Vec<JsName> = table.keys().cloned().collect();
    let clean_plan =
        solve_stage1_with_str_prov_mode(&table, &reachable, &opts, None, StrProvenanceMode::Auto);
    assert!(
        !clean_plan.fat_str(),
        "core/alloc monomorphizations emitted in sqlparser must NOT trigger fat_str"
    );

    // 2. A genuine non-stdlib user function with `HAS_STR_PROV_SINK` MUST trigger `fat_str`.
    let user_sink = fn_with_crate_id(
        "sqlparser_user_sink",
        "sqlparser",
        SQLPARSER_CRATE_ID,
        6,
        "sqlparser::tokenizer::span_offset",
        &[],
        ThinFlags::HAS_STR_PROV_SINK,
    );
    table.insert(user_sink.name.clone(), user_sink);
    let reachable_sink: Vec<JsName> = table.keys().cloned().collect();
    let sink_plan = solve_stage1_with_str_prov_mode(
        &table,
        &reachable_sink,
        &opts,
        None,
        StrProvenanceMode::Auto,
    );
    assert!(
        sink_plan.fat_str(),
        "non-stdlib user function with HAS_STR_PROV_SINK must trigger fat_str"
    );

    // 3. Synthetic tests where `core` and `app` share a colliding fake `crate_id` must still
    // fail closed and treat `app` as non-stdlib.
    let mut colliding_table = BTreeMap::new();
    let fake_core = fn_with_crate_id(
        "fake_core",
        "core",
        1,
        10,
        "core::str::len",
        &[],
        ThinFlags::EMPTY,
    );
    let mut fake_app = fn_with_crate_id(
        "fake_app",
        "app",
        1,
        11,
        "app::main",
        &["fake_core"],
        ThinFlags::HAS_STR_PROV_SINK,
    );
    fake_app.linkage = Linkage::exported(fake_app.name.clone());
    colliding_table.insert(fake_core.name.clone(), fake_core);
    colliding_table.insert(fake_app.name.clone(), fake_app);
    let colliding_reach: Vec<JsName> = colliding_table.keys().cloned().collect();
    let colliding_plan = solve_stage1_with_str_prov_mode(
        &colliding_table,
        &colliding_reach,
        &opts,
        None,
        StrProvenanceMode::Auto,
    );
    assert!(
        colliding_plan.fat_str(),
        "colliding fake crate_id must not misclassify non-stdlib app as core/alloc"
    );
}

fn test_type_unit(id: TypeId) -> mires_object::jir::types::TypeDescriptor {
    mires_object::jir::types::TypeDescriptor {
        id,
        name: None,
        kind: mires_object::jir::types::TypeKind::Tuple(Vec::new()),
        layout: mires_object::jir::types::LayoutFacts::zst(),
        js: mires_object::jir::types::JsFacts::plain(id),
    }
}

fn test_type_int32(id: TypeId, signed: bool) -> mires_object::jir::types::TypeDescriptor {
    use mires_object::jir::types::{IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeKind};
    let align = std::num::NonZeroU64::new(4).expect("non-zero");
    mires_object::jir::types::TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Integer {
            signed,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(id)
        },
    }
}

fn encode_crate_items(
    crate_name: &str,
    items: &[mires_object::item::JsItem],
    interns: Interns,
) -> Vec<LinkItem> {
    let identity = mires_object::item::ObjectIdentity::default();
    let bytes =
        mires_object::item::write_object(items, crate_name, &identity, interns, &BTreeMap::new());
    read_object(&bytes)
        .expect("valid object")
        .expect("contains mires object")
        .items
}

fn encode_direct_caller_item(caller_id: ItemId, helper_id: ItemId, u32_ty: TypeId) -> LinkItem {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{JirItem, JsItem, JsItemPayload};
    use mires_object::jir::origin::CallerLocation;
    use mires_object::jir::semantic::{
        BlockId, Call, CallSemantic, Callee, Constant, DirectItemRef, LocalId, Operand,
        OperandKind, Place, Unwind,
    };

    let mut interns = Interns::default();
    interns.types.insert(test_type_int32(u32_ty, false));
    let caller_path = interns.strings.intern("crate_a::entry::run".to_owned());
    let helper_sym = interns.strings.intern("helper_b".to_owned());

    let mut locals = IndexVec::new();
    locals.push(Local {
        ty: u32_ty,
        role: LocalRole::Return,
    });
    let mut blocks = IndexVec::new();
    blocks.push(BasicBlock {
        cleanup: false,
        statements: Vec::new(),
        terminator: Terminator::Call(Call {
            callee: Callee::Direct(DirectItemRef {
                item: helper_id,
                link_name: helper_sym,
            }),
            semantic: CallSemantic::Ordinary,
            arguments: vec![Operand {
                ty: u32_ty,
                kind: OperandKind::Constant(Constant::Scalar {
                    bits: 7,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
            }],
            destination: Place {
                local: LocalId(0),
                projection: Vec::new(),
                ty: u32_ty,
            },
            target: Some(BlockId(1)),
            unwind: Unwind::Continue,
            track_caller: CallerLocation::None,
        }),
    });
    blocks.push(BasicBlock {
        cleanup: false,
        statements: Vec::new(),
        terminator: Terminator::Return,
    });

    let caller_name = JsName::new("caller_a".to_owned());
    let js_caller = JsItem::new_jir(
        caller_name.clone(),
        ItemKind::Fn,
        BTreeSet::from([JsName::new("helper_b".to_owned())]),
        Vec::new(),
        Linkage::exported(caller_name),
        "crate_a::entry::run".to_owned(),
        JsItemPayload::encoded(JirItem {
            body: Body::Function(FnBody {
                item: caller_id,
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: u32_ty,
                    abi: AbiSignature::default(),
                },
                locals,
                blocks,
            }),
            origins: OriginTable::empty(caller_path),
        }),
    );
    encode_crate_items("crate_a", &[js_caller], interns)
        .into_iter()
        .next()
        .expect("caller item")
}

fn encode_helper_fn_item(
    helper_id: ItemId,
    body_const: u128,
    arg_ty: TypeId,
    res_ty: TypeId,
    caller_loc: bool,
    inline: InlineHint,
) -> LinkItem {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{JirItem, JsItem, JsItemPayload};
    use mires_object::jir::semantic::{
        Constant, LocalId, Operand, OperandKind, Place, Rvalue, Statement, StatementKind,
    };

    let mut interns = Interns::default();
    interns.types.insert(test_type_int32(TypeId(1), false));
    interns.types.insert(test_type_int32(TypeId(2), true));
    let helper_path = interns.strings.intern("crate_b::lib::helper_b".to_owned());

    let mut locals = IndexVec::new();
    locals.push(Local {
        ty: res_ty,
        role: LocalRole::Return,
    });
    locals.push(Local {
        ty: arg_ty,
        role: LocalRole::Argument,
    });
    let mut blocks = IndexVec::new();
    blocks.push(BasicBlock {
        cleanup: false,
        statements: vec![Statement {
            kind: StatementKind::Assign {
                destination: Place {
                    local: LocalId(0),
                    projection: Vec::new(),
                    ty: res_ty,
                },
                value: Rvalue::Use(Operand {
                    ty: res_ty,
                    kind: OperandKind::Constant(Constant::Scalar {
                        bits: body_const,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                }),
            },
        }],
        terminator: Terminator::Return,
    });

    let js_helper = JsItem::new_jir(
        JsName::new("helper_b".to_owned()),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::internal(),
        "crate_b::lib::helper_b".to_owned(),
        JsItemPayload::encoded(JirItem {
            body: Body::Function(FnBody {
                item: helper_id,
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![arg_ty],
                    result: res_ty,
                    abi: AbiSignature {
                        parameters: 1 + u16::from(caller_loc),
                        spread: None,
                        caller_location: caller_loc,
                        inline,
                    },
                },
                locals,
                blocks,
            }),
            origins: OriginTable::empty(helper_path),
        }),
    );
    encode_crate_items("crate_b", &[js_helper], interns)
        .into_iter()
        .next()
        .expect("helper item")
}

fn encode_indirect_caller_item() -> LinkItem {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{JirItem, JsItem, JsItemPayload};
    use mires_object::jir::origin::CallerLocation;
    use mires_object::jir::semantic::{
        BlockId, Call, CallSemantic, Callee, LocalId, Operand, OperandKind, Place, Unwind,
    };
    use mires_object::jir::types::{
        JsFacts, LayoutFacts, SigAbi, SigDescriptor, TypeDescriptor, TypeKind,
    };

    const UNIT_TY: TypeId = TypeId(1);
    const FN_PTR_TY: TypeId = TypeId(3);

    let mut interns = Interns::default();
    interns.types.insert(test_type_unit(UNIT_TY));
    let sig = interns.intern_sig(SigDescriptor {
        inputs: Vec::new(),
        output: UNIT_TY,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: true,
    });
    let align = std::num::NonZeroU64::new(4).expect("non-zero");
    interns.types.insert(TypeDescriptor {
        id: FN_PTR_TY,
        name: None,
        kind: TypeKind::FnPtr { sig },
        layout: LayoutFacts::sized(4, align),
        js: JsFacts::plain(FN_PTR_TY),
    });
    let path = interns.strings.intern("crate_ind::fp::call".to_owned());
    let mut locals = IndexVec::new();
    locals.push(Local {
        ty: UNIT_TY,
        role: LocalRole::Return,
    });
    locals.push(Local {
        ty: FN_PTR_TY,
        role: LocalRole::Argument,
    });
    let mut blocks = IndexVec::new();
    blocks.push(BasicBlock {
        cleanup: false,
        statements: Vec::new(),
        terminator: Terminator::Call(Call {
            callee: Callee::Indirect {
                function: Box::new(Operand {
                    ty: FN_PTR_TY,
                    kind: OperandKind::Copy(Place {
                        local: LocalId(1),
                        projection: Vec::new(),
                        ty: FN_PTR_TY,
                    }),
                }),
                signature: FN_PTR_TY,
            },
            semantic: CallSemantic::Ordinary,
            arguments: Vec::new(),
            destination: Place {
                local: LocalId(0),
                projection: Vec::new(),
                ty: UNIT_TY,
            },
            target: Some(BlockId(1)),
            unwind: Unwind::Continue,
            track_caller: CallerLocation::None,
        }),
    });
    blocks.push(BasicBlock {
        cleanup: false,
        statements: Vec::new(),
        terminator: Terminator::Return,
    });
    let name = JsName::new("ind_caller".to_owned());
    let js_item = JsItem::new_jir(
        name.clone(),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::exported(name),
        "crate_ind::fp::call".to_owned(),
        JsItemPayload::encoded(JirItem {
            body: Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![FN_PTR_TY],
                    result: UNIT_TY,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
                locals,
                blocks,
            }),
            origins: OriginTable::empty(path),
        }),
    );
    encode_crate_items("crate_ind", &[js_item], interns)
        .into_iter()
        .next()
        .expect("ind_caller")
}

fn encode_virtual_caller_item(trait_def: DefinitionId) -> LinkItem {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{JirItem, JsItem, JsItemPayload};
    use mires_object::jir::origin::CallerLocation;
    use mires_object::jir::semantic::{
        BlockId, Call, CallSemantic, Callee, LocalId, Place, Unwind,
    };
    use mires_object::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeKind};

    const UNIT_TY: TypeId = TypeId(1);
    const DYN_TY: TypeId = TypeId(4);

    let mut interns = Interns::default();
    interns.types.insert(test_type_unit(UNIT_TY));
    interns.types.insert(TypeDescriptor {
        id: DYN_TY,
        name: None,
        kind: TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                trait_def,
            )),
            auto: Vec::new(),
        },
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(DYN_TY),
    });
    let path = interns.strings.intern("crate_virt::dyn::call".to_owned());
    let mut locals = IndexVec::new();
    locals.push(Local {
        ty: UNIT_TY,
        role: LocalRole::Return,
    });
    let mut blocks = IndexVec::new();
    blocks.push(BasicBlock {
        cleanup: false,
        statements: Vec::new(),
        terminator: Terminator::Call(Call {
            callee: Callee::Virtual {
                slot: 3,
                receiver: DYN_TY,
            },
            semantic: CallSemantic::Ordinary,
            arguments: Vec::new(),
            destination: Place {
                local: LocalId(0),
                projection: Vec::new(),
                ty: UNIT_TY,
            },
            target: Some(BlockId(1)),
            unwind: Unwind::Continue,
            track_caller: CallerLocation::None,
        }),
    });
    blocks.push(BasicBlock {
        cleanup: false,
        statements: Vec::new(),
        terminator: Terminator::Return,
    });
    let name = JsName::new("virt_caller".to_owned());
    let js_item = JsItem::new_jir(
        name.clone(),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::exported(name),
        "crate_virt::dyn::call".to_owned(),
        JsItemPayload::encoded(JirItem {
            body: Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 2,
                    },
                    instantiation: 2,
                },
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: UNIT_TY,
                    abi: AbiSignature::default(),
                },
                locals,
                blocks,
            }),
            origins: OriginTable::empty(path),
        }),
    );
    encode_crate_items("crate_virt", &[js_item], interns)
        .into_iter()
        .next()
        .expect("virt_caller")
}

fn encode_vtable_item(
    name: &str,
    crate_name: &str,
    trait_def: DefinitionId,
    local_hash: u64,
) -> LinkItem {
    use mires_object::item::{JirItem, JsItem, JsItemPayload};
    use mires_object::jir::semantic::VtableBody;

    const U32_TY: TypeId = TypeId(2);
    let mut interns = Interns::default();
    interns.types.insert(test_type_int32(U32_TY, false));
    let path = interns.strings.intern(format!("{crate_name}::{name}"));
    let align = std::num::NonZeroU64::new(4).expect("non-zero");
    let js_item = JsItem::new_jir(
        JsName::new(name.to_owned()),
        ItemKind::Vtable,
        BTreeSet::new(),
        Vec::new(),
        Linkage::internal(),
        format!("{crate_name}::{name}"),
        JsItemPayload::encoded(JirItem {
            body: Body::Vtable(VtableBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: trait_def.crate_id,
                        local_hash,
                    },
                    instantiation: u128::from(local_hash),
                },
                concrete: U32_TY,
                trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    trait_def,
                )),
                drop_in_place: None,
                size: 4,
                align,
                methods: Vec::new(),
            }),
            origins: OriginTable::empty(path),
        }),
    );
    encode_crate_items(crate_name, &[js_item], interns)
        .into_iter()
        .next()
        .expect("vtable")
}

#[test]
fn non_inlined_external_fn_body_edit_preserves_caller_key_and_abi_edit_invalidates() {
    const U32_TY: TypeId = TypeId(1);
    const I32_TY: TypeId = TypeId(2);
    let helper_id = ItemId {
        definition: DefinitionId {
            crate_id: 20,
            local_hash: 100,
        },
        instantiation: 100,
    };
    let caller_id = ItemId {
        definition: DefinitionId {
            crate_id: 10,
            local_hash: 1,
        },
        instantiation: 1,
    };

    let opts = Opts::for_profile(Profile::ReleaseFast);
    let solve = |caller: &LinkItem, helper: &LinkItem| {
        let mut table = BTreeMap::new();
        table.insert(caller.name.clone(), caller.clone());
        table.insert(helper.name.clone(), helper.clone());
        let reachable: Vec<JsName> = table.keys().cloned().collect();
        solve_stage1_with_str_prov_mode(&table, &reachable, &opts, None, StrProvenanceMode::Auto)
    };

    let caller = encode_direct_caller_item(caller_id, helper_id, U32_TY);
    let pid_a = stage1_partition_id_for(&caller, &opts);

    let helper_v1 = encode_helper_fn_item(helper_id, 11, U32_TY, U32_TY, false, InlineHint::Never);
    let pid_b = stage1_partition_id_for(&helper_v1, &opts);
    assert_ne!(pid_a, pid_b);
    assert!(
        valid_physical(helper_v1.jir.summary().expect("summary")).is_some(),
        "encoded helper must carry a valid matching PhysicalSummary"
    );
    let plan_v1 = solve(&caller, &helper_v1);
    let slice_a_v1 = &plan_v1.slices[&pid_a];
    assert!(!slice_a_v1.inline_imports.contains(&helper_v1.name));
    assert!(slice_a_v1.external_deps.contains(&helper_v1.name));
    let key_a_v1 = slice_a_v1.full_key;
    let key_b_v1 = plan_v1.slices[&pid_b].full_key;

    // 1. Body-only edit inside non-inlined external Fn changes helper's own semantic_hash and
    //    partition key, but MUST leave caller's partition key bit-identical.
    let helper_v2 = encode_helper_fn_item(helper_id, 42, U32_TY, U32_TY, false, InlineHint::Never);
    assert_ne!(
        helper_v1.jir.summary().and_then(ItemSummary::semantic_hash),
        helper_v2.jir.summary().and_then(ItemSummary::semantic_hash)
    );
    let plan_v2 = solve(&caller, &helper_v2);
    assert_ne!(plan_v2.slices[&pid_b].full_key, key_b_v1);
    assert_eq!(
        plan_v2.slices[&pid_a].full_key, key_a_v1,
        "body-only edit to non-inlined external Fn must not invalidate caller partition"
    );

    // 2. ABI edit (`caller_location`) MUST invalidate caller's partition key, and subsequent
    //    body edits to a `#[track_caller]` external dep fail closed.
    let helper_loc_v1 =
        encode_helper_fn_item(helper_id, 11, U32_TY, U32_TY, true, InlineHint::Never);
    let key_loc_v1 = solve(&caller, &helper_loc_v1).slices[&pid_a].full_key;
    assert_ne!(key_loc_v1, key_a_v1);
    let helper_loc_v2 =
        encode_helper_fn_item(helper_id, 42, U32_TY, U32_TY, true, InlineHint::Never);
    assert_ne!(
        solve(&caller, &helper_loc_v2).slices[&pid_a].full_key,
        key_loc_v1,
        "#[track_caller] external dep must fail closed on body edits"
    );

    // 2b. Closure external dep fails closed on body edits.
    let mut closure_v1 =
        encode_helper_fn_item(helper_id, 11, U32_TY, U32_TY, false, InlineHint::Never);
    closure_v1.debug_path = "crate_b::lib::make::{{closure}}".to_owned();
    let mut closure_v2 =
        encode_helper_fn_item(helper_id, 42, U32_TY, U32_TY, false, InlineHint::Never);
    closure_v2.debug_path = "crate_b::lib::make::{{closure}}".to_owned();
    assert_ne!(
        solve(&caller, &closure_v1).slices[&pid_a].full_key,
        solve(&caller, &closure_v2).slices[&pid_a].full_key,
        "closure external dep must fail closed on body edits"
    );

    // 3. Result type edit (`u32 -> i32`) MUST invalidate caller's partition key.
    let helper_res_ty =
        encode_helper_fn_item(helper_id, 11, U32_TY, I32_TY, false, InlineHint::Never);
    assert_ne!(
        solve(&caller, &helper_res_ty).slices[&pid_a].full_key,
        key_a_v1
    );

    // 4. Parameter type edit (`u32 -> i32`) MUST invalidate caller's partition key.
    let helper_arg_ty =
        encode_helper_fn_item(helper_id, 11, I32_TY, U32_TY, false, InlineHint::Never);
    assert_ne!(
        solve(&caller, &helper_arg_ty).slices[&pid_a].full_key,
        key_a_v1
    );

    // 5. Promoting helper to `InlineHint::Always` imports its body into caller's partition,
    //    so both the promotion and subsequent body edits MUST invalidate caller's key.
    let helper_always_v1 =
        encode_helper_fn_item(helper_id, 11, U32_TY, U32_TY, false, InlineHint::Always);
    let plan_always_v1 = solve(&caller, &helper_always_v1);
    assert!(plan_always_v1.slices[&pid_a]
        .inline_imports
        .contains(&helper_always_v1.name));
    let key_a_always_v1 = plan_always_v1.slices[&pid_a].full_key;
    assert_ne!(key_a_always_v1, key_a_v1);

    let helper_always_v2 =
        encode_helper_fn_item(helper_id, 42, U32_TY, U32_TY, false, InlineHint::Always);
    let plan_always_v2 = solve(&caller, &helper_always_v2);
    assert_ne!(
        plan_always_v2.slices[&pid_a].full_key, key_a_always_v1,
        "body edit to an inline-imported callee must invalidate caller partition"
    );
}

#[test]
fn indirect_only_partition_skips_relevant_cha_while_virtual_partition_keeps_it() {
    let trait_a = DefinitionId {
        crate_id: 30,
        local_hash: 10,
    };
    let trait_b = DefinitionId {
        crate_id: 31,
        local_hash: 20,
    };

    let ind_caller = encode_indirect_caller_item();
    let virt_caller = encode_virtual_caller_item(trait_a);

    // Confirm `ind_caller` sets `HAS_INDIRECT_OR_VIRTUAL_CALL` in `ThinSummary` while its
    // `PhysicalSummary` distinguishes `indirect == true && virtual_call == false`.
    assert!(valid_thin(&ind_caller)
        .expect("thin")
        .flags
        .contains(ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL));
    let ind_phys = valid_physical(ind_caller.jir.summary().expect("summary")).expect("phys");
    assert!(ind_phys.boundary.indirect);
    assert!(!ind_phys.boundary.virtual_call);
    let virt_phys = valid_physical(virt_caller.jir.summary().expect("summary")).expect("phys");
    assert!(virt_phys.boundary.virtual_call);

    let opts = Opts::for_profile(Profile::ReleaseFast);
    let vt_a = encode_vtable_item("vt_a", "crate_vt", trait_a, 100);
    let pid_ind = stage1_partition_id_for(&ind_caller, &opts);
    let pid_virt = stage1_partition_id_for(&virt_caller, &opts);

    let mut table = BTreeMap::new();
    for it in [ind_caller, virt_caller, vt_a] {
        table.insert(it.name.clone(), it);
    }
    let reachable: Vec<JsName> = table.keys().cloned().collect();

    let plan1 =
        solve_stage1_with_str_prov_mode(&table, &reachable, &opts, None, StrProvenanceMode::Auto);
    assert_eq!(plan1.cha_targets.len(), 1);
    assert!(
        plan1.slices[&pid_ind].relevant_cha.is_empty(),
        "indirect-only partition must not pull global CHA unique vtables"
    );
    assert_eq!(plan1.slices[&pid_virt].relevant_cha, plan1.cha_targets);
    let key_ind_1 = plan1.slices[&pid_ind].full_key;
    let key_virt_1 = plan1.slices[&pid_virt].full_key;

    // Adding an unrelated unique trait vtable MUST NOT invalidate the indirect-only partition,
    // while the virtual-call partition updates its CHA slice and key.
    let vt_b = encode_vtable_item("vt_b", "crate_vt2", trait_b, 200);
    table.insert(vt_b.name.clone(), vt_b);
    let reachable2: Vec<JsName> = table.keys().cloned().collect();
    let plan2 =
        solve_stage1_with_str_prov_mode(&table, &reachable2, &opts, None, StrProvenanceMode::Auto);
    assert_eq!(plan2.cha_targets.len(), 2);
    assert_eq!(plan2.slices[&pid_ind].full_key, key_ind_1);
    assert_ne!(plan2.slices[&pid_virt].full_key, key_virt_1);
    assert_eq!(plan2.slices[&pid_virt].relevant_cha.len(), 2);
}

#[test]
fn non_offered_item_ignores_unrelated_cgu_interns_and_origins_churn() {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{JirItem, JsItem, JsItemPayload};

    const UNIT_TY: TypeId = TypeId(1);
    let opts = Opts::for_profile(Profile::ReleaseFast);
    let mod_alloc = "crate_x::alloc_mod";
    let mod_fn = "crate_x::fn_mod";
    let sibling_sym = "sibling_fn".to_owned();

    let build_cgu = |extra_intern: &str, alloc_body: AllocShimBody, unit_name: Option<&str>| {
        let mut interns = Interns::default();
        let mut unit_desc = test_type_unit(UNIT_TY);
        unit_desc.name = unit_name.map(|s| interns.strings.intern(s.to_owned()));
        interns.types.insert(unit_desc);
        let fn_path = interns.strings.intern(format!("{mod_fn}::{sibling_sym}"));
        let _ = interns.strings.intern(extra_intern.to_owned());

        let mut locals = IndexVec::new();
        locals.push(Local {
            ty: UNIT_TY,
            role: LocalRole::Return,
        });
        let mut blocks = IndexVec::new();
        blocks.push(BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        });
        let sibling_name = JsName::new(sibling_sym.clone());
        let js_fn = JsItem::new_jir(
            sibling_name.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(sibling_name),
            format!("{mod_fn}::{sibling_sym}"),
            JsItemPayload::encoded(JirItem {
                body: Body::Function(FnBody {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 50,
                            local_hash: 1,
                        },
                        instantiation: 1,
                    },
                    semantic: BodySemantic::Ordinary,
                    signature: Signature {
                        arguments: Vec::new(),
                        result: UNIT_TY,
                        abi: AbiSignature::default(),
                    },
                    locals,
                    blocks,
                }),
                origins: OriginTable::empty(fn_path),
            }),
        );
        let alloc_name = JsName::new("alloc_shim".to_owned());
        let js_alloc = JsItem::new_synthesized(
            alloc_name.clone(),
            ItemKind::Alloc,
            SynthesizedItem::AllocShim {
                params: Vec::new(),
                body: alloc_body,
            },
            BTreeSet::new(),
            Vec::new(),
            Linkage::fixed(alloc_name),
            format!("{mod_alloc}::alloc_shim"),
        );
        let items = encode_crate_items("crate_x", &[js_fn, js_alloc], interns);
        let mut table = BTreeMap::new();
        for mut item in items {
            // Keep both items backed by the same CGU `Object` while placing `alloc_shim` in a
            // separate `CrateCoalesced` partition so we test per-partition key isolation directly.
            if item.name.as_str() == "alloc_shim" {
                item.crate_name = "crate_x_alloc".to_owned();
            }
            table.insert(item.name.clone(), item);
        }
        table
    };

    let table_v1 = build_cgu("cgu_intern_v1", AllocShimBody::Empty, None);
    let table_v2 = build_cgu(
        "cgu_intern_v2_unrelated_string_edit",
        AllocShimBody::Empty,
        None,
    );
    let alloc_name = JsName::new("alloc_shim".to_owned());
    let fn_name = JsName::new(sibling_sym.clone());

    let alloc_v1 = &table_v1[&alloc_name];
    let alloc_v2 = &table_v2[&alloc_name];
    assert!(!alloc_v1.jir.has_body());
    assert_ne!(
        backing_object(&alloc_v1.jir).and_then(|o| section_checksum(o, SectionId::Interns)),
        backing_object(&alloc_v2.jir).and_then(|o| section_checksum(o, SectionId::Interns)),
        "fixture must mutate CGU SectionId::Interns checksum"
    );

    let pid_alloc = stage1_partition_id_for(alloc_v1, &opts);
    let pid_fn = stage1_partition_id_for(&table_v1[&fn_name], &opts);
    assert_ne!(pid_alloc, pid_fn);

    let reach: Vec<JsName> = table_v1.keys().cloned().collect();
    let plan_v1 =
        solve_stage1_with_str_prov_mode(&table_v1, &reach, &opts, None, StrProvenanceMode::Auto);
    let plan_v2 =
        solve_stage1_with_str_prov_mode(&table_v2, &reach, &opts, None, StrProvenanceMode::Auto);
    assert!(!plan_v1.any_missing_summary());
    assert_eq!(
        plan_v1.slices[&pid_alloc].full_key, plan_v2.slices[&pid_alloc].full_key,
        "non-offered synthesized item must ignore unrelated CGU S1/S5 checksum churn"
    );
    assert_eq!(
        plan_v1.slices[&pid_fn].full_key, plan_v2.slices[&pid_fn].full_key,
        "offered JIR-body item with ThinSummary::types_hash must ignore unrelated CGU S1 string churn"
    );

    // Mutating a `TypeDescriptor` actually referenced by `sibling_fn` MUST invalidate its key.
    let table_type_edit = build_cgu("cgu_intern_v1", AllocShimBody::Empty, Some("renamed_unit"));
    let plan_type_edit = solve_stage1_with_str_prov_mode(
        &table_type_edit,
        &reach,
        &opts,
        None,
        StrProvenanceMode::Auto,
    );
    assert_ne!(
        plan_v1.slices[&pid_fn].full_key, plan_type_edit.slices[&pid_fn].full_key,
        "mutating a referenced TypeDescriptor must invalidate sibling_fn via types_hash"
    );

    // Mutating the synthesized descriptor itself MUST invalidate its partition key even before
    // `item.js` is rendered.
    let table_v3 = build_cgu(
        "cgu_intern_v1",
        AllocShimBody::Runtime {
            member: "alloc".to_owned(),
            returns: true,
        },
        None,
    );
    let plan_v3 =
        solve_stage1_with_str_prov_mode(&table_v3, &reach, &opts, None, StrProvenanceMode::Auto);
    assert_ne!(
        plan_v3.slices[&pid_alloc].full_key,
        plan_v1.slices[&pid_alloc].full_key
    );
}

#[test]
fn thin_lto_opts_hash_distinguishes_all_ecma_targets() {
    let o2018 = Opts::default().with_ecma_target(EcmaTarget::Es2018);
    let o2020 = Opts::default().with_ecma_target(EcmaTarget::Es2020);
    let olatest = Opts::default().with_ecma_target(EcmaTarget::Latest);

    let h2018 = thin_lto_opts_hash(&o2018);
    let h2020 = thin_lto_opts_hash(&o2020);
    let hlatest = thin_lto_opts_hash(&olatest);
    assert_ne!(h2018, h2020);
    assert_ne!(h2018, hlatest);
    assert_ne!(h2020, hlatest);

    let base = thin_lto_opts_hash_with_env(&olatest, &crate::env::LinkEnv::default());
    for knob in [
        crate::env::EnvKnob::ThinLto,
        crate::env::EnvKnob::StrProvenance,
        crate::env::EnvKnob::FatStrRegion,
        crate::env::EnvKnob::World2Raw,
        crate::env::EnvKnob::Utf16Str,
        crate::env::EnvKnob::HostStr,
        crate::env::EnvKnob::NativeRc,
        crate::env::EnvKnob::FastDev,
        crate::env::EnvKnob::NativeVec,
        crate::env::EnvKnob::NativeString,
        crate::env::EnvKnob::UnboxedBox,
        crate::env::EnvKnob::DisableRcCell,
        crate::env::EnvKnob::WitnessCheck,
    ] {
        let mut map = BTreeMap::new();
        map.insert(knob, "0".to_owned());
        let env = crate::env::LinkEnv::from_map(map);
        assert_ne!(
            thin_lto_opts_hash_with_env(&olatest, &env),
            base,
            "ThinLTO opts hash must distinguish codegen knob {knob}"
        );
    }

    let env_default = crate::env::LinkEnv::default();
    let chunked_opts = Opts::for_profile(Profile::ReleaseSpeed)
        .try_with_chunks(vec![(
            mires_object::opts::ChunkName::parse("heavy").unwrap(),
            "benchShapes".to_owned(),
        )])
        .unwrap();
    assert_ne!(
        thin_lto_opts_hash_with_env_and_policy(
            &chunked_opts,
            &env_default,
            crate::link::DevirtWorldPolicy::WholeProgram,
        ),
        thin_lto_opts_hash_with_env_and_policy(
            &chunked_opts,
            &env_default,
            crate::link::DevirtWorldPolicy::OpenForRscBoundary,
        ),
        "ThinLTO opts hash must distinguish DevirtWorldPolicy even when opts.chunks() is non-empty"
    );

    // `HostBlockCheck` fails closed on undecoded/non-fn bodies and distinguishes decoded
    // host blocks from host-free decoded functions.
    assert!(HostBlockCheck::DecodedHasHostBlock.may_have_host_block());
    assert!(HostBlockCheck::UndecodedOrNotFn.may_have_host_block());
    assert!(!HostBlockCheck::DecodedNoHostBlock.may_have_host_block());
}

struct CountingStrProvLowerer {
    probe_calls: std::sync::atomic::AtomicUsize,
    analyze_calls: std::sync::atomic::AtomicUsize,
}

impl CountingStrProvLowerer {
    fn new() -> Self {
        Self {
            probe_calls: std::sync::atomic::AtomicUsize::new(0),
            analyze_calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn counts(&self) -> (usize, usize) {
        (
            self.probe_calls.load(std::sync::atomic::Ordering::SeqCst),
            self.analyze_calls.load(std::sync::atomic::Ordering::SeqCst),
        )
    }

    fn build_test_funcs(
        table: &BTreeMap<JsName, LinkItem>,
        names: &[JsName],
        opts: &Opts,
    ) -> BTreeMap<
        JsName,
        Result<
            mires_jir_ssa::repr::VerifiedFunc<mires_jir_ssa::repr::PreAbi>,
            crate::jir::decline::Decline,
        >,
    > {
        let mut out = BTreeMap::new();
        for name in names {
            let Some(item) = table.get(name) else {
                continue;
            };
            let (Some(body), Some(interns), Some(summary)) =
                (item.jir.body(), item.jir.interns(), item.jir.summary())
            else {
                continue;
            };
            if !body.is_function() {
                continue;
            }
            let input = crate::lower::LowerInput {
                name,
                summary,
                body: mires_object::item::BodyRef::Decoded(body),
                interns,
                table: &interns.types,
                origins: item.jir.origins(),
                origin_object: None,
                opts,
                plans: &crate::lower::DEFAULT_WHOLE_PROGRAM_PLANS,
                call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
                str_repr: crate::lower::StrWireRepr::Bytes,
                ascii: None,
            };
            let res = crate::lower::build_func(&input);
            out.insert(name.clone(), res);
        }
        out
    }
}

impl ThinLtoLowerer for CountingStrProvLowerer {
    fn probe_stage1_fat_str(
        &self,
        input: super::super::stage2::ThinLtoStrProvProbeInput<'_>,
    ) -> Option<Vec<BTreeSet<JsName>>> {
        self.probe_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let funcs = Self::build_test_funcs(input.table, input.probe_names, input.opts);
        crate::analysis::str_provenance::probe_fat_str_witness(
            input.table,
            &funcs,
            input.complete_candidates,
            input.opts.roots(),
            input.s2_core_and_alloc_ids,
        )
    }

    fn analyze_stage1_fat_str(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        _live: &BTreeSet<JsName>,
        offered_names: &[JsName],
        _fold_unused_panic_hook: bool,
        opts: &Opts,
        prebuilt_funcs: &mut BTreeMap<
            JsName,
            Result<
                mires_jir_ssa::repr::VerifiedFunc<mires_jir_ssa::repr::PreAbi>,
                crate::jir::decline::Decline,
            >,
        >,
    ) -> super::super::stage2::ThinLtoStrProvAnalysis {
        self.analyze_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let missing: Vec<JsName> = offered_names
            .iter()
            .filter(|name| !prebuilt_funcs.contains_key(*name))
            .cloned()
            .collect();
        if !missing.is_empty() {
            prebuilt_funcs.extend(Self::build_test_funcs(table, &missing, opts));
        }
        let empty_native_bodies = BTreeMap::new();
        if crate::analysis::str_provenance::env_mode() == StrProvenanceMode::Auto {
            let res = crate::analysis::str_provenance::analyze_plan_with_witnesses(
                table,
                prebuilt_funcs,
                &empty_native_bodies,
                opts.roots(),
            );
            super::super::stage2::ThinLtoStrProvAnalysis {
                fat_str: !matches!(
                    res.plan,
                    crate::analysis::str_provenance::StrProvenancePlan::Primitive
                ),
                string_provenance_observed: res.plan.string_provenance_observed(),
                witnesses: res.witnesses,
            }
        } else {
            let plan = crate::analysis::str_provenance::analyze_plan_with_mode(
                table,
                prebuilt_funcs,
                &empty_native_bodies,
                opts.roots(),
                StrProvenanceMode::Auto,
            );
            super::super::stage2::ThinLtoStrProvAnalysis {
                fat_str: !matches!(
                    plan,
                    crate::analysis::str_provenance::StrProvenancePlan::Primitive
                ),
                string_provenance_observed: plan.string_provenance_observed(),
                witnesses: Vec::new(),
            }
        }
    }

    fn build_indexes(
        &self,
        _input: super::super::stage2::ThinLtoIndexInput<'_>,
    ) -> (
        crate::lower::js::host::ItemIndex,
        crate::lower::js::host::DropGlueIndex,
        crate::lower::js::unsize::VtableIndex,
        crate::lower::js::host::VecOobAssertIndex,
    ) {
        unreachable!("stage1 unit test does not invoke build_indexes")
    }

    fn build_funcs(
        &self,
        _table: &BTreeMap<JsName, LinkItem>,
        _names: &[JsName],
        _env: &super::super::stage2::ThinLtoLowerEnv<'_>,
    ) -> BTreeMap<
        JsName,
        Result<
            mires_jir_ssa::repr::VerifiedFunc<mires_jir_ssa::repr::PreAbi>,
            crate::jir::decline::Decline,
        >,
    > {
        unreachable!("stage1 unit test does not invoke build_funcs")
    }

    fn screen_partition_abi(
        &self,
        _table: &BTreeMap<JsName, LinkItem>,
        _funcs: &BTreeMap<
            JsName,
            Result<
                mires_jir_ssa::repr::VerifiedFunc<mires_jir_ssa::repr::PreAbi>,
                crate::jir::decline::Decline,
            >,
        >,
        _env: &super::super::stage2::ThinLtoLowerEnv<'_>,
        _candidate: &AbiPlan,
    ) -> AbiPlan {
        unreachable!("stage1 unit test does not invoke screen_partition_abi")
    }

    fn lower_miss_batch(
        &self,
        _input: super::super::stage2::ThinLtoLowerBatchInput<'_>,
    ) -> super::super::stage2::ThinLtoLowerBatchOutput {
        unreachable!("stage1 unit test does not invoke lower_miss_batch")
    }
}

fn temp_cache_dir(tag: &str) -> std::path::PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "mires-thin-lto-s1-{tag}-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("clean stale temp dir");
    }
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn make_stage1_origins(item_path: mires_object::jir::interns::StrId, body: &Body) -> OriginTable {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::{Origin, OriginId, OriginKind};

    let stmt_count: usize = body
        .function_blocks()
        .iter()
        .map(|b| b.statements.len())
        .sum();
    let mk = |kind| Origin {
        kind,
        source: None,
        local_name: None,
        inline_stack: Vec::new(),
    };
    OriginTable {
        origins: IndexVec::from(vec![
            mk(OriginKind::Statement),
            mk(OriginKind::Terminator),
            mk(OriginKind::Local),
        ]),
        statements: vec![OriginId(0); stmt_count],
        terminators: IndexVec::from(vec![OriginId(1); body.function_blocks().len()]),
        locals: IndexVec::from(vec![OriginId(2); body.function_locals().len()]),
        item_path,
        root: None,
    }
}

fn stage1_int_desc(
    id: TypeId,
    signed: bool,
    width: mires_object::jir::types::IntWidth,
) -> mires_object::jir::types::TypeDescriptor {
    use mires_object::jir::types::{
        IntFacts, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeKind,
    };
    let bytes = u64::from(width.bits() / 8);
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Integer { signed, width },
        layout: LayoutFacts::sized(bytes, std::num::NonZeroU64::new(bytes).expect("non-zero")),
        js: JsFacts {
            shape: JsShape::Int(IntFacts { signed, width }),
            byte_element: !signed && width == mires_object::jir::types::IntWidth::W8,
            ..JsFacts::plain(id)
        },
    }
}

fn stage1_raw_ptr_desc(
    id: TypeId,
    pointee: TypeId,
    form: mires_object::jir::types::PointerForm,
) -> mires_object::jir::types::TypeDescriptor {
    use mires_object::jir::types::{JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeKind};
    TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::RawPointer {
            pointee,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
        js: JsFacts {
            shape: JsShape::Pointer(form),
            ..JsFacts::plain(id)
        },
    }
}

fn load_lazy_table(objects: &[&[u8]]) -> (BTreeMap<JsName, LinkItem>, Vec<JsName>) {
    let mut table = BTreeMap::new();
    let mut reachable = Vec::new();
    for bytes in objects {
        let read = read_object(bytes)
            .expect("read test object")
            .expect("valid mires object");
        for item in read.items {
            assert!(
                item.jir.body().is_none(),
                "freshly loaded test item must stay lazily undecoded"
            );
            reachable.push(item.name.clone());
            table.insert(item.name.clone(), item);
        }
    }
    (table, reachable)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises both non-str false-positive sink and real &str provenance witness caching in Stage 1"
)]
fn stage1_precise_fat_str_proves_false_on_non_str_sink_and_caches_hint() {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::semantic::{
        CastKind, Constant, LocalId, Operand, OperandKind, Place, RawPointerKind, Rvalue,
        Statement, StatementKind,
    };
    use mires_object::jir::types::{
        IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };

    const U8: TypeId = TypeId(1);
    const USIZE: TypeId = TypeId(2);
    const PTR_U8: TypeId = TypeId(3);
    const STR: TypeId = TypeId(4);
    const REF_STR: TypeId = TypeId(5);

    // Object 1: non-std exported fn exposing a raw pointer to a local `u8` (never `&str`).
    // This MUST set `ThinFlags::HAS_STR_PROV_SINK` in S2, yet exact `str_provenance` MUST
    // prove `fat_str = false`.
    let non_str_sink_bytes = {
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(U8, false, IntWidth::W8));
        interns.intern_type(stage1_int_desc(USIZE, false, IntWidth::W32));
        interns.intern_type(stage1_raw_ptr_desc(PTR_U8, U8, PointerForm::Slot));
        let path = interns.intern_str("crate_user::ops::local_byte_addr");
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 41,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: USIZE,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U8,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: PTR_U8,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: U8,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: 7,
                                    width: IntWidth::W8,
                                }),
                                ty: U8,
                            }),
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: PTR_U8,
                            },
                            value: Rvalue::RawPointer {
                                kind: RawPointerKind::Const,
                                place: Place {
                                    local: LocalId(1),
                                    projection: Vec::new(),
                                    ty: U8,
                                },
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: USIZE,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PointerExposeProvenance,
                                value: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(2),
                                        projection: Vec::new(),
                                        ty: PTR_U8,
                                    }),
                                    ty: PTR_U8,
                                },
                                result: USIZE,
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: USIZE,
                abi: AbiSignature::default(),
            },
        });
        let origins = make_stage1_origins(path, &body);
        let sym = JsName::new("local_byte_addr".to_owned());
        let js_item = JsItem::new_jir(
            sym.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(sym),
            "crate_user::ops::local_byte_addr".to_owned(),
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_user",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let cache_dir = temp_cache_dir("strprov");
    let cache = PartitionCache::new(cache_dir.clone());
    let opts = Opts::for_profile(Profile::ReleaseFast);
    let cgu = CguPartitionMap::default();
    let dcx = Sink::new();

    // Cold run: S2 sees `HAS_STR_PROV_SINK`, Stage 1 runs exact analysis and proves `fat_str = false`.
    let (mut cold_table, reach) = load_lazy_table(&[&non_str_sink_bytes]);
    for item in cold_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    assert!(
        cold_table["local_byte_addr"]
            .jir
            .summary()
            .and_then(ItemSummary::thin)
            .is_some_and(|t| t.flags.contains(ThinFlags::HAS_STR_PROV_SINK)),
        "fixture must carry syntactic HAS_STR_PROV_SINK in S2 summary"
    );
    let cold_runner = CountingStrProvLowerer::new();
    let cold_plan = solve_stage1_full_for_test(
        &mut cold_table,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &reach,
            opts: &opts,
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &cold_runner,
    );
    assert!(
        !cold_plan.fat_str(),
        "non-&str pointer cast must resolve to fat_str=false in Stage 1"
    );
    assert!(!cold_plan.heap.fat_str());
    assert!(cold_plan.heap.native_string_enabled());
    assert_eq!(
        cold_runner.counts().1,
        1,
        "cold non-str sink must run exact Stage 1 str_provenance once"
    );

    // Warm run on fresh lazy table: BOTH `repr/` cache and `strprov` hint hit with ZERO decoding!
    let (mut warm_table, warm_reach) = load_lazy_table(&[&non_str_sink_bytes]);
    for item in warm_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let warm_runner = CountingStrProvLowerer::new();
    let warm_plan = solve_stage1_full_for_test(
        &mut warm_table,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &warm_reach,
            opts: &opts,
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &warm_runner,
    );
    assert!(!warm_plan.fat_str());
    assert!(!warm_plan.heap.fat_str());
    assert!(warm_plan.heap.native_string_enabled());
    assert_eq!(
        warm_runner.counts(),
        (0, 0),
        "warm build must hit cached strprov hint without probe or exact analysis"
    );
    assert!(
        warm_table.values().all(|it| it.jir.body().is_none()),
        "warm Stage 1 must decode ZERO bodies when repr and strprov caches hit"
    );

    // Positive case: real `&str` provenance leak proves `fat_str = true` and records a witness
    // that short-circuits on an unrelated sibling partition edit with zero decoding of the witness!
    let str_leak_bytes = {
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(U8, false, IntWidth::W8));
        interns.intern_type(stage1_int_desc(USIZE, false, IntWidth::W32));
        interns.intern_type(stage1_raw_ptr_desc(PTR_U8, U8, PointerForm::Slot));
        interns.intern_type(TypeDescriptor {
            id: STR,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).expect("non-zero")),
            js: JsFacts {
                byte_element: true,
                ..JsFacts::plain(STR)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_STR,
            name: None,
            kind: TypeKind::Reference {
                pointee: STR,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Str),
                ..JsFacts::plain(REF_STR)
            },
        });
        let path = interns.intern_str("crate_leak::ops::leak_str_addr");
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 42,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: USIZE,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: REF_STR,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: PTR_U8,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: PTR_U8,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PtrToPtr,
                                value: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(1),
                                        projection: Vec::new(),
                                        ty: REF_STR,
                                    }),
                                    ty: REF_STR,
                                },
                                result: PTR_U8,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: USIZE,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PointerExposeProvenance,
                                value: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(2),
                                        projection: Vec::new(),
                                        ty: PTR_U8,
                                    }),
                                    ty: PTR_U8,
                                },
                                result: USIZE,
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![REF_STR],
                result: USIZE,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let origins = make_stage1_origins(path, &body);
        let sym = JsName::new("leak_str_addr".to_owned());
        let js_item = JsItem::new_jir(
            sym.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(sym),
            "crate_leak::ops::leak_str_addr".to_owned(),
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_leak",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let make_unrelated = |ret_val: u128| {
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(USIZE, false, IntWidth::W32));
        let path = interns.intern_str("crate_other::ops::const_val");
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 43,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: USIZE,
            }]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: USIZE,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Constant(Constant::Scalar {
                                bits: ret_val,
                                width: IntWidth::W32,
                            }),
                            ty: USIZE,
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: USIZE,
                abi: AbiSignature::default(),
            },
        });
        let origins = make_stage1_origins(path, &body);
        let sym = JsName::new("other_const".to_owned());
        let js_item = JsItem::new_jir(
            sym.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(sym),
            "crate_other::ops::const_val".to_owned(),
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_other",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let other_v1 = make_unrelated(11);
    let other_v2 = make_unrelated(99);
    let (mut leak_v1, leak_reach) = load_lazy_table(&[&str_leak_bytes, &other_v1]);
    for item in leak_v1.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let leak_runner_v1 = CountingStrProvLowerer::new();
    let leak_plan_v1 = solve_stage1_full_for_test(
        &mut leak_v1,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &leak_reach,
            opts: &opts,
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &leak_runner_v1,
    );
    assert!(
        leak_plan_v1.fat_str(),
        "genuine &str provenance exposure must resolve to fat_str=true"
    );
    assert_eq!(
        leak_plan_v1.str_prov,
        StrProvState::FatObserved,
        "absolute &str address exposure (PointerExposeProvenance) must resolve to FatObserved"
    );
    assert!(leak_plan_v1.heap.fat_str());
    assert!(!leak_plan_v1.heap.native_string_enabled());

    // Warm unchanged run hits cached `strprov/*.state` hint with zero decode!
    let (mut leak_v1_warm, leak_reach_warm) = load_lazy_table(&[&str_leak_bytes, &other_v1]);
    for item in leak_v1_warm.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let leak_runner_warm = CountingStrProvLowerer::new();
    let leak_plan_warm = solve_stage1_full_for_test(
        &mut leak_v1_warm,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &leak_reach_warm,
            opts: &opts,
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &leak_runner_warm,
    );
    assert_eq!(leak_plan_warm.str_prov, StrProvState::FatObserved);
    assert!(!leak_plan_warm.heap.native_string_enabled());
    assert_eq!(
        leak_runner_warm.counts(),
        (0, 0),
        "warm rebuild must hit exact strprov state hint without probe or exact analysis"
    );
    assert!(
        leak_v1_warm.values().all(|it| it.jir.body().is_none()),
        "warm rebuild must decode zero items when repr, strprov state, and heap caches hit"
    );

    // Large-program (> cutoff) unrelated crate edit: cached monotonic witness matches without
    // probing or decoding `leak_str_addr`!
    let (mut leak_v2, leak_reach_v2) = load_lazy_table(&[&str_leak_bytes, &other_v2]);
    for item in leak_v2.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let leak_runner_v2 = CountingStrProvLowerer::new();
    let leak_plan_v2 = solve_stage1_full_with_limit_for_test(
        &mut leak_v2,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &leak_reach_v2,
            opts: &opts,
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &leak_runner_v2,
        1,
    );
    assert!(leak_plan_v2.fat_str());
    assert_eq!(leak_plan_v2.str_prov, StrProvState::FatObserved);
    assert!(!leak_plan_v2.heap.native_string_enabled());
    assert_eq!(
        leak_runner_v2.counts(),
        (0, 0),
        "unrelated edit above cutoff must hit cached monotonic strprov witness"
    );
    assert!(
        leak_v2["leak_str_addr"].jir.body().is_none(),
        "witness partition must stay undecoded on unrelated edit"
    );

    std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds a multi-partition JIR-S fixture covering NullNiche, SentinelNiche, IntTag, Newtype, and PodFlat caching"
)]
fn stage1_repr_facts_cache_hits_without_decode_and_isolates_unrelated_partition_edit() {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::semantic::{
        Constant, LocalId, Operand, OperandKind, Place, Rvalue, Statement, StatementKind,
    };
    use mires_object::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, SpecializedEnumRepr, StructMeta, TypeDescriptor,
        TypeKind, VariantDescriptor, WireEnumRepr,
    };

    const UNIT: TypeId = TypeId(1);
    const U8: TypeId = TypeId(2);
    const U32: TypeId = TypeId(3);
    const OPT_U32: TypeId = TypeId(10);
    const OPT_OPT_U32: TypeId = TypeId(11);
    const TWO_ENUM: TypeId = TypeId(12);
    const NEWTYPE_U32: TypeId = TypeId(13);
    const POD_BYTES8: TypeId = TypeId(14);

    let repr_bytes = {
        let mut interns = Interns::new();
        interns.intern_type(test_type_unit(UNIT));
        interns.intern_type(stage1_int_desc(U8, false, IntWidth::W8));
        interns.intern_type(stage1_int_desc(U32, false, IntWidth::W32));

        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_v0 = interns.intern_str("A");
        let s_v1 = interns.intern_str("B");
        let s_f0 = interns.intern_str("0");
        let s_wrap = interns.intern_str("Wrap");
        let s_b8 = interns.intern_str("Bytes8");

        let mk_opt = |id: TypeId, def_hash: u64, payload: TypeId| {
            let js = JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(id)
            };
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 51,
                        local_hash: def_hash,
                    },
                    args: vec![payload],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_none,
                                fields: IndexVec::new(),
                                logical_discr: 0,
                            },
                            VariantDescriptor {
                                name: s_some,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: payload,
                                    offset: 4,
                                }]),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
                js,
            }
        };
        interns.intern_type(mk_opt(OPT_U32, 100, U32));
        interns.intern_type(mk_opt(OPT_OPT_U32, 101, OPT_U32));
        interns.intern_type(TypeDescriptor {
            id: TWO_ENUM,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 51,
                    local_hash: 102,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_v0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: U32,
                                offset: 4,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_v1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: U32,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(TWO_ENUM)
            },
        });

        let wrap_fields = IndexVec::from(vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: U32,
            offset: 0,
        }]);
        interns.intern_type(TypeDescriptor {
            id: NEWTYPE_U32,
            name: Some(s_wrap),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 51,
                    local_hash: 103,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_wrap,
                    fields: wrap_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(NEWTYPE_U32)
            },
        });

        let mut b8_fields = IndexVec::with_capacity(8);
        for i in 0..8u64 {
            let fname = interns.intern_str(&format!("b{i}"));
            b8_fields.push(FieldDescriptor {
                key: FieldKey::Name(fname),
                ty: U8,
                offset: i,
            });
        }
        interns.intern_type(TypeDescriptor {
            id: POD_BYTES8,
            name: Some(s_b8),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 51,
                    local_hash: 104,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_b8,
                    fields: b8_fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(1).expect("non-zero")),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(POD_BYTES8)
            },
        });

        let path = interns.intern_str("crate_repr::ops::repr_worker");
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 51,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: UNIT,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: OPT_U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: OPT_OPT_U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: TWO_ENUM,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: NEWTYPE_U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: POD_BYTES8,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: UNIT,
                abi: AbiSignature::default(),
            },
        });
        let origins = make_stage1_origins(path, &body);
        let sym = JsName::new("repr_worker$h1".to_owned());
        let js_item = JsItem::new_jir(
            sym,
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_repr::ops::repr_worker".to_owned(),
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_repr",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let make_other = |val: u128| {
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(U32, false, IntWidth::W32));
        let path = interns.intern_str("crate_other::api::other_fn");
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 52,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: U32,
            }]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Constant(Constant::Scalar {
                                bits: val,
                                width: IntWidth::W32,
                            }),
                            ty: U32,
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: U32,
                abi: AbiSignature::default(),
            },
        });
        let origins = make_stage1_origins(path, &body);
        let sym = JsName::new("other_fn".to_owned());
        let js_item = JsItem::new_jir(
            sym.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(sym),
            "crate_other::api::other_fn".to_owned(),
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_other",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let other_v1 = make_other(7);
    let other_v2 = make_other(42);
    let cache_dir = temp_cache_dir("repr_cache");
    let cache = PartitionCache::new(cache_dir.clone());
    let opts = Opts::for_profile(Profile::ReleaseFast);
    let cgu = CguPartitionMap::default();
    let dcx = Sink::new();
    let runner = CountingStrProvLowerer::new();

    // Cold Stage 1: decodes both partitions, populates `repr/` cache, solves all 5 repr kinds.
    let (mut cold_table, reach) = load_lazy_table(&[&repr_bytes, &other_v1]);
    let pid_repr = stage1_partition_id_for(&cold_table["repr_worker$h1"], &opts);
    let pid_other = stage1_partition_id_for(&cold_table["other_fn"], &opts);
    let cold_plan = solve_stage1_full_for_test(
        &mut cold_table,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &reach,
            opts: &opts,
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(matches!(
        cold_plan.enum_repr.decisions.get(&OPT_U32),
        Some(SpecializedEnumRepr::NullNiche { .. })
    ));
    assert!(matches!(
        cold_plan.enum_repr.decisions.get(&OPT_OPT_U32),
        Some(SpecializedEnumRepr::SentinelNiche { .. })
    ));
    assert!(matches!(
        cold_plan.enum_repr.decisions.get(&TWO_ENUM),
        Some(SpecializedEnumRepr::TaggedInt(_))
    ));
    assert!(cold_plan.enum_repr.sentinel_none.is_some());
    assert!(cold_plan
        .enum_repr
        .newtype_erasures
        .contains_key(&NEWTYPE_U32));
    assert!(cold_plan.pod_flat.layouts().contains_key(&POD_BYTES8));

    // Warm Stage 1 on fresh lazy table: ZERO items decoded, identical repr plans & full_keys!
    let (mut warm_table, warm_reach) = load_lazy_table(&[&repr_bytes, &other_v1]);
    let warm_plan = solve_stage1_full_for_test(
        &mut warm_table,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &warm_reach,
            opts: &opts,
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(
        warm_table.values().all(|it| it.jir.body().is_none()),
        "warm Stage 1 must hit repr/ cache with zero JIR body decodes"
    );
    assert_eq!(warm_plan.enum_repr.decisions, cold_plan.enum_repr.decisions);
    assert_eq!(
        warm_plan.enum_repr.newtype_erasures,
        cold_plan.enum_repr.newtype_erasures
    );
    assert_eq!(
        warm_plan.enum_repr.sentinel_none,
        cold_plan.enum_repr.sentinel_none
    );
    assert_eq!(warm_plan.pod_flat, cold_plan.pod_flat);
    assert_eq!(
        warm_plan.slices[&pid_repr].full_key,
        cold_plan.slices[&pid_repr].full_key
    );
    assert_eq!(
        warm_plan.slices[&pid_other].full_key,
        cold_plan.slices[&pid_other].full_key
    );

    // Edit unrelated `crate_other` (v2): `crate_repr` stays UNDECODED & keeps its full_key!
    let (mut v2_table, v2_reach) = load_lazy_table(&[&repr_bytes, &other_v2]);
    let v2_plan = solve_stage1_full_for_test(
        &mut v2_table,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &v2_reach,
            opts: &opts,
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(
        v2_table["repr_worker$h1"].jir.body().is_none(),
        "unrelated edit must hit repr/ cache for untouched crate_repr"
    );
    assert!(
        v2_table["other_fn"].jir.body().is_some(),
        "edited crate_other must be decoded to refresh its repr facts"
    );
    assert_eq!(
        v2_plan.slices[&pid_repr].full_key, cold_plan.slices[&pid_repr].full_key,
        "untouched partition full_key must stay identical across unrelated edit"
    );
    assert_ne!(
        v2_plan.slices[&pid_other].full_key,
        cold_plan.slices[&pid_other].full_key
    );

    std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
}

#[test]
fn inline_import_exposes_transitive_callees_out_of_local_only() {
    // Partition A owns `wrapper_a` (small, imported into Partition B) and `inner_a` (only
    // referenced by `wrapper_a` pre-inline) plus `private_a` (only referenced by `inner_a`).
    // Inlining `wrapper_a` into `caller_b` (Partition B) materializes a cross-partition call
    // `caller_b -> inner_a`, so `inner_a` MUST be excluded from Partition A's
    // `local_only_callees` (preventing unsound in-place flat-ABI rewrite), while `private_a`
    // (unreachable from `wrapper_a` directly when `inner_a` is not imported) stays local-only.
    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();

    let private_a = fn_item(
        "private_a",
        "crate_a",
        "crate_a::m::private_a",
        &[],
        b"private_a",
        Some(base_thin(500)),
    );
    let mut inner_thin = base_thin(5_000);
    fn_thin_mut(&mut inner_thin).call_edges.push(ThinCallEdge {
        callee: JsName::new("private_a".to_owned()),
        in_loop: false,
        const_arg_mask: 0,
        call_count: 1,
    });
    let inner_a = fn_item(
        "inner_a",
        "crate_a",
        "crate_a::m::inner_a",
        &["private_a"],
        b"inner_a",
        Some(inner_thin),
    );

    let mut wrapper_thin = base_thin(80);
    fn_thin_mut(&mut wrapper_thin).inline_hint = InlineHint::Always;
    fn_thin_mut(&mut wrapper_thin)
        .call_edges
        .push(ThinCallEdge {
            callee: JsName::new("inner_a".to_owned()),
            in_loop: false,
            const_arg_mask: 0,
            call_count: 1,
        });
    let wrapper_a = fn_item(
        "wrapper_a",
        "crate_a",
        "crate_a::m::wrapper_a",
        &["inner_a"],
        b"wrapper_a",
        Some(wrapper_thin),
    );

    let mut caller_thin = base_thin(200);
    fn_thin_mut(&mut caller_thin).call_edges.push(ThinCallEdge {
        callee: JsName::new("wrapper_a".to_owned()),
        in_loop: false,
        const_arg_mask: 0,
        call_count: 1,
    });
    let mut caller_b = fn_item(
        "caller_b",
        "crate_b",
        "crate_b::m::caller_b",
        &["wrapper_a"],
        b"caller_b",
        Some(caller_thin),
    );
    caller_b.linkage = Linkage::Exported {
        name: JsName::new("caller_b".to_owned()),
        chunk: None,
    };

    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let pid_a = stage1_partition_id_for(&wrapper_a, &opts);
    let pid_b = stage1_partition_id_for(&caller_b, &opts);
    assert_ne!(pid_a, pid_b);

    for item in [private_a, inner_a, wrapper_a, caller_b] {
        table.insert(item.name.clone(), item);
    }
    let reachable: Vec<JsName> = table.keys().cloned().collect();
    let plan =
        solve_stage1_with_str_prov_mode(&table, &reachable, &opts, None, StrProvenanceMode::Auto);

    assert!(
        plan.slices[&pid_b]
            .inline_imports
            .contains(&JsName::new("wrapper_a".to_owned())),
        "Partition B must import `wrapper_a`"
    );
    assert!(
        !plan.slices[&pid_a]
            .local_only_callees
            .contains(&JsName::new("inner_a".to_owned())),
        "`inner_a` is exposed to Partition B via imported `wrapper_a` and must NOT be local_only"
    );
    assert!(
        plan.slices[&pid_a]
            .local_only_callees
            .contains(&JsName::new("private_a".to_owned())),
        "`private_a` is only called by non-imported `inner_a` and remains local_only"
    );
}

#[test]
fn stage1_oversized_partition_sub_splits_deterministically_and_preserves_small_partitions() {
    use std::sync::Arc;

    let make_dummy_object = |crate_name: &str| -> Arc<Object> {
        let mut interns = Interns::new();
        interns.intern_str(crate_name);
        let bytes = mires_object::item::write_object(
            &[],
            crate_name,
            &mires_object::item::ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        Arc::new(
            mires_object::object::read(&bytes)
                .expect("read dummy object")
                .expect("valid dummy object")
                .object,
        )
    };

    let obj_small = make_dummy_object("crate_small");
    let obj_big = make_dummy_object("crate_big");
    let obj_mono = make_dummy_object("crate_mono");

    let mut cgu = CguPartitionMap::default();
    cgu.register_object("crate_small-aaaa.crate_small.1-cgu.00.rcgu.o", &obj_small);
    cgu.register_object("crate_big-bbbb.crate_big.1-cgu.00.rcgu.o", &obj_big);
    cgu.register_object("crate_mono-cccc.crate_mono.1-cgu.00.rcgu.o", &obj_mono);

    let attach_obj = |item: &mut LinkItem, obj: &Arc<Object>| {
        if let LinkJir::SummaryOnly { summary, .. } = &item.jir {
            item.jir = LinkJir::Encoded {
                summary: summary.clone(),
                object: Arc::clone(obj),
                linked_interns: None,
            };
        }
    };

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut reachable: Vec<JsName> = Vec::new();

    // 1. Small CGU partition (10 items <= MAX_PARTITION_ITEMS): must remain untouched.
    for i in 0..10usize {
        let name = format!("small_fn_{i}");
        let path = format!("crate_small::m::fn_{i}");
        let mut item = fn_item(
            &name,
            "crate_small",
            &path,
            &[],
            name.as_bytes(),
            Some(base_thin(64)),
        );
        attach_obj(&mut item, &obj_small);
        reachable.push(JsName::new(name.clone()));
        table.insert(JsName::new(name), item);
    }

    // 2. Oversized CGU partition across 4 modules (> MAX_PARTITION_ITEMS): must sub-split
    //    into bit-30 (`0x4000_0000..`) buckets disjoint from fallback and CGU buckets.
    let mods = ["mod_a", "mod_b", "mod_c", "mod_d"];
    let big_count = MAX_PARTITION_ITEMS + 200;
    for i in 0..big_count {
        let name = format!("big_fn_{i:04}");
        let m = mods[i % mods.len()];
        let path = format!("crate_big::{m}::Type<u32>::fn_{i}");
        let mut item = fn_item(
            &name,
            "crate_big",
            &path,
            &[],
            name.as_bytes(),
            Some(base_thin(64)),
        );
        attach_obj(&mut item, &obj_big);
        reachable.push(JsName::new(name.clone()));
        table.insert(JsName::new(name), item);
    }

    // 3. Single super-hot module (> 2 * MAX_PARTITION_ITEMS all in one 2-segment prefix):
    //    triggers second-level name-hash sub-splitting so no partition exceeds 2 * cap.
    let mono_count = MAX_PARTITION_ITEMS * 2 + 60;
    for i in 0..mono_count {
        let name = format!("mono_fn_{i:04}");
        let path = format!("crate_mono::huge::fn_{i}");
        let mut item = fn_item(
            &name,
            "crate_mono",
            &path,
            &[],
            name.as_bytes(),
            Some(base_thin(64)),
        );
        attach_obj(&mut item, &obj_mono);
        reachable.push(JsName::new(name.clone()));
        table.insert(JsName::new(name), item);
    }

    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let plan_a = solve_stage1_summary_only_with_str_prov_mode_and_cgu(
        &table,
        &reachable,
        &opts,
        None,
        StrProvenanceMode::Auto,
        &cgu,
    );
    let plan_b = solve_stage1_summary_only_with_str_prov_mode_and_cgu(
        &table,
        &reachable,
        &opts,
        None,
        StrProvenanceMode::Auto,
        &cgu,
    );
    assert_eq!(
        plan_a.partitions, plan_b.partitions,
        "oversized sub-splitting must be 100% deterministic"
    );

    let small_parts: Vec<(&PartitionId, &Vec<JsName>)> = plan_a
        .partitions
        .iter()
        .filter(|(pid, _)| pid.crate_name == "crate_small")
        .collect();
    assert_eq!(
        small_parts.len(),
        1,
        "small CGU partition must not be split"
    );
    assert_eq!(small_parts[0].1.len(), 10);
    assert_eq!(
        small_parts[0].0.bucket, 0,
        "small crate partition under ReleaseSpeed must coalesce to bucket 0"
    );

    let big_parts: Vec<(&PartitionId, &Vec<JsName>)> = plan_a
        .partitions
        .iter()
        .filter(|(pid, _)| pid.crate_name == "crate_big")
        .collect();
    assert!(
        big_parts.len() >= 2,
        "oversized CGU partition must sub-split into multiple partitions"
    );
    let big_total: usize = big_parts.iter().map(|(_, items)| items.len()).sum();
    assert_eq!(big_total, big_count);
    for (pid, _) in &big_parts {
        assert_eq!(
            pid.bucket & 0xc000_0000,
            0x4000_0000,
            "sub-split bucket {:#010x} must have bit 30 set and bit 31 clear",
            pid.bucket
        );
    }

    let mono_parts: Vec<(&PartitionId, &Vec<JsName>)> = plan_a
        .partitions
        .iter()
        .filter(|(pid, _)| pid.crate_name == "crate_mono")
        .collect();
    assert!(
        mono_parts.len() >= 3,
        "single hot module > 2*MAX_PARTITION_ITEMS must trigger second-level name-hash split"
    );
    let mono_total: usize = mono_parts.iter().map(|(_, items)| items.len()).sum();
    assert_eq!(mono_total, mono_count);
    for (pid, items) in &mono_parts {
        assert_eq!(pid.bucket & 0xc000_0000, 0x4000_0000);
        assert!(
            items.len() <= MAX_PARTITION_ITEMS * 2,
            "second-level split must keep every sub-partition bounded (got {})",
            items.len()
        );
    }

    // Verify `witness_funcs_to_thin_partitions` resolves items in sub-split partitions via
    // actual `part_ids` + `item_part` + `reach_index` (not pre-split `partition_id_for_with_cgu`).
    let (entries, reach_index, _) = build_reachable_index(&table, &reachable);
    let (part_ids, part_items, item_part) =
        partition_dense_entries(&entries, &opts, &CguPartitionMap::default());
    let part_keys = compute_all_part_strprov_keys(&entries, &part_ids, &part_items, &opts);
    let part_key_map: BTreeMap<(String, u32), ContentKey> = part_ids
        .iter()
        .zip(part_keys.iter())
        .map(|(pid, &key)| ((pid.crate_name.clone(), pid.bucket), key))
        .collect();
    let witness_fn = JsName::new("big_fn_0007".to_owned());
    let expected_pid = part_ids
        [item_part[*reach_index.get(witness_fn.as_str()).unwrap() as usize] as usize]
        .clone();
    assert_eq!(expected_pid.bucket & 0xc000_0000, 0x4000_0000);
    let expected_key = part_key_map[&(expected_pid.crate_name.clone(), expected_pid.bucket)];
    let witness_set = BTreeSet::from([witness_fn]);
    let thin_witness = witness_funcs_to_thin_partitions(
        &witness_set,
        &table,
        &reach_index,
        &part_ids,
        &item_part,
        &part_key_map,
        false,
    )
    .expect("witness inside sub-split partition must resolve via item_part");
    assert_eq!(
        thin_witness,
        vec![(expected_pid.crate_name, expected_pid.bucket, expected_key)]
    );
}

#[test]
fn crate_coalesced_preserves_cgu_partitions_for_single_object_crate_even_with_generated_shim() {
    use std::sync::Arc;

    let make_dummy_object = |tag: &str| -> Arc<Object> {
        let mut interns = Interns::new();
        interns.intern_str(tag);
        let bytes = mires_object::item::write_object(
            &[],
            tag,
            &mires_object::item::ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        Arc::new(
            mires_object::object::read(&bytes)
                .expect("read dummy object")
                .expect("valid dummy object")
                .object,
        )
    };

    let obj_cgu0 = make_dummy_object("solo_cgu0");
    let obj_cgu1 = make_dummy_object("solo_cgu1");
    let obj_dep = make_dummy_object("dep_cgu0");

    let mut cgu = CguPartitionMap::default();
    cgu.register_object("prog.solo.deadbeef-cgu.0.rcgu.o", &obj_cgu0);
    cgu.register_object("prog.solo.deadbeef-cgu.1.rcgu.o", &obj_cgu1);
    cgu.register_object("libdep.rlib(dep.cafebabe-cgu.0.rcgu.o)", &obj_dep);

    let attach_obj = |item: &mut LinkItem, obj: &Arc<Object>| {
        if let LinkJir::SummaryOnly { summary, .. } = &item.jir {
            item.jir = LinkJir::Encoded {
                summary: summary.clone(),
                object: Arc::clone(obj),
                linked_interns: None,
            };
        }
    };

    let mut fn_a = fn_item(
        "fn_a",
        "solo",
        "solo::fn_a",
        &[],
        b"fn_a",
        Some(base_thin(16)),
    );
    attach_obj(&mut fn_a, &obj_cgu0);
    let mut fn_b = fn_item(
        "fn_b",
        "solo",
        "solo::fn_b",
        &[],
        b"fn_b",
        Some(base_thin(16)),
    );
    attach_obj(&mut fn_b, &obj_cgu1);
    // Synthesized ESM shim import (`crate_name = "generated"`, `LinkJir::Synthesized` -> no object).
    let shim_item = LinkItem {
        name: JsName::new("__rt".to_owned()),
        kind: ItemKind::Import,
        js: "import * as __rt from './shim.mjs';".to_owned(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::fixed(JsName::new("__rt".to_owned())),
        debug_path: "./shim.mjs".to_owned(),
        crate_name: "generated".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: LinkJir::Synthesized,
    };

    let opts = Opts::for_profile(Profile::ReleaseSpeed);

    // Case 1: Single object-backed crate (`solo`) + synthetic `"generated"` shim import ->
    // splits `solo` by CGU (2 CGU partitions + 1 `"generated"` partition).
    let mut single_table = BTreeMap::new();
    single_table.insert(fn_a.name.clone(), fn_a);
    single_table.insert(fn_b.name.clone(), fn_b);
    single_table.insert(shim_item.name.clone(), shim_item);
    let single_reach: Vec<JsName> = single_table.keys().cloned().collect();
    let (single_entries, _, _) = build_reachable_index(&single_table, &single_reach);
    let (single_parts, _, _) = partition_dense_entries(&single_entries, &opts, &cgu);
    let solo_parts: Vec<&PartitionId> = single_parts
        .iter()
        .filter(|pid| pid.crate_name == "solo")
        .collect();
    assert_eq!(
        solo_parts.len(),
        2,
        "standalone single-crate program with 2 CGUs must preserve both CGU partitions even alongside synthetic `generated` items: {single_parts:?}"
    );
    assert!(
        solo_parts.iter().all(|pid| (pid.bucket & 0x8000_0000) != 0),
        "single-crate CGU fallback must emit bit-31 CGU buckets: {solo_parts:?}"
    );
    assert!(
        single_parts.iter().any(|pid| pid.crate_name == "generated"),
        "synthetic `generated` partition must be preserved: {single_parts:?}"
    );

    // Case 2: Multi-crate program (`solo` + `dep` object-backed crates) -> stays `CrateCoalesced`
    // (1 coalesced bucket-0 partition per object-backed crate, regardless of CGU count).
    let mut dep_fn = fn_item(
        "dep_fn",
        "dep",
        "dep::dep_fn",
        &[],
        b"dep_fn",
        Some(base_thin(16)),
    );
    attach_obj(&mut dep_fn, &obj_dep);
    let mut multi_table = single_table;
    multi_table.insert(dep_fn.name.clone(), dep_fn);
    let multi_reach: Vec<JsName> = multi_table.keys().cloned().collect();
    let (multi_entries, _, _) = build_reachable_index(&multi_table, &multi_reach);
    let (multi_parts, _, _) = partition_dense_entries(&multi_entries, &opts, &cgu);
    let multi_solo: Vec<&PartitionId> = multi_parts
        .iter()
        .filter(|pid| pid.crate_name == "solo")
        .collect();
    assert_eq!(
        multi_solo.len(),
        1,
        "multi-crate program must stay CrateCoalesced for `solo`: {multi_parts:?}"
    );
    assert_eq!(multi_solo[0].bucket, 0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds two lazy crate objects exercising PartitionHeapFacts Stage 1 solve, warm zero-decode cache hit, and narrow heap-slice isolation across unrelated boxed_defs"
)]
fn stage1_heap_facts_solves_exact_heap_plan_caches_warm_and_isolates_unrelated_boxed_defs() {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::semantic::{
        CastKind, Constant, LocalId, Operand, OperandKind, Place, RawPointerKind, Rvalue,
        Statement, StatementKind,
    };
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, StructMeta, TypeDescriptor, TypeKind,
    };

    const U32: TypeId = TypeId(1);
    const FOO_TY: TypeId = TypeId(2);
    const PTR_FOO: TypeId = TypeId(3);
    const BAR_TY: TypeId = TypeId(4);
    const PTR_BAR: TypeId = TypeId(5);
    const UNIT_TY: TypeId = TypeId(6);
    const PTR_UNIT: TypeId = TypeId(7);
    const FOO_DEF: DefinitionId = DefinitionId {
        crate_id: 71,
        local_hash: 10,
    };
    const BAR_DEF: DefinitionId = DefinitionId {
        crate_id: 72,
        local_hash: 20,
    };

    let make_struct_desc = |interns: &mut Interns, id: TypeId, def: DefinitionId, name: &str| {
        let s_name = interns.intern_str(name);
        let f0 = interns.intern_str("a");
        let f1 = interns.intern_str("b");
        let fields = IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Name(f0),
                ty: U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f1),
                ty: U32,
                offset: 4,
            },
        ]);
        TypeDescriptor {
            id,
            name: Some(s_name),
            kind: TypeKind::Adt {
                def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_name,
                    fields,
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(id)
            },
        }
    };

    // Crate 1 (`crate_clean`): simple scalar function that never mentions `Foo` or `Bar`.
    let clean_bytes = {
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(U32, false, IntWidth::W32));
        let path = interns.intern_str("crate_clean::ops::clean_fn");
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 70,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: U32,
            }]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Constant(Constant::Scalar {
                                bits: 5,
                                width: IntWidth::W32,
                            }),
                            ty: U32,
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: U32,
                abi: AbiSignature::default(),
            },
        });
        let origins = make_stage1_origins(path, &body);
        let sym = JsName::new("clean_fn".to_owned());
        let js_item = JsItem::new_jir(
            sym.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(sym),
            "crate_clean::ops::clean_fn".to_owned(),
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_clean",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    // Crate 2 (`crate_boxed`): takes `&raw const foo` so `FOO_DEF` enters `heap.boxed_defs`
    // (and on v2 also takes `&raw const bar` so `BAR_DEF` enters `heap.boxed_defs`).
    let make_boxed_crate = |crate_name: &str,
                            crate_id: u64,
                            sym_str: &str,
                            struct_ty: TypeId,
                            ptr_ty: TypeId,
                            def: DefinitionId,
                            struct_name: &str,
                            take_raw: bool| {
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(U32, false, IntWidth::W32));
        interns.intern_type(test_type_unit(UNIT_TY));
        let sdesc = make_struct_desc(&mut interns, struct_ty, def, struct_name);
        interns.intern_type(sdesc);
        interns.intern_type(stage1_raw_ptr_desc(ptr_ty, struct_ty, PointerForm::Slot));
        interns.intern_type(stage1_raw_ptr_desc(PTR_UNIT, UNIT_TY, PointerForm::Slot));
        let debug_path = format!("{crate_name}::ops::{sym_str}");
        let path = interns.intern_str(&debug_path);
        let (locals, stmts, ret_ty) = if take_raw {
            (
                vec![
                    Local {
                        role: LocalRole::Return,
                        ty: PTR_UNIT,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: struct_ty,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: ptr_ty,
                    },
                ],
                vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: ptr_ty,
                            },
                            value: Rvalue::RawPointer {
                                kind: RawPointerKind::Const,
                                place: Place {
                                    local: LocalId(1),
                                    projection: Vec::new(),
                                    ty: struct_ty,
                                },
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: PTR_UNIT,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PtrToPtr,
                                value: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(2),
                                        projection: Vec::new(),
                                        ty: ptr_ty,
                                    }),
                                    ty: ptr_ty,
                                },
                                result: PTR_UNIT,
                            },
                        },
                    },
                ],
                PTR_UNIT,
            )
        } else {
            (
                vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: struct_ty,
                    },
                ],
                vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Constant(Constant::Scalar {
                                bits: 0,
                                width: IntWidth::W32,
                            }),
                            ty: U32,
                        }),
                    },
                }],
                U32,
            )
        };
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            locals: IndexVec::from(locals),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: stmts,
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![struct_ty],
                result: ret_ty,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let origins = make_stage1_origins(path, &body);
        let sym = JsName::new(sym_str.to_owned());
        let js_item = JsItem::new_jir(
            sym.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(sym),
            debug_path,
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            crate_name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let boxed_foo = make_boxed_crate(
        "crate_boxed",
        71,
        "box_foo",
        FOO_TY,
        PTR_FOO,
        FOO_DEF,
        "Foo",
        true,
    );
    let other_v1 = make_boxed_crate(
        "crate_other",
        72,
        "other_bar",
        BAR_TY,
        PTR_BAR,
        BAR_DEF,
        "Bar",
        false,
    );
    let other_v2 = make_boxed_crate(
        "crate_other",
        72,
        "other_bar",
        BAR_TY,
        PTR_BAR,
        BAR_DEF,
        "Bar",
        true,
    );

    let cache_dir = temp_cache_dir("heap_facts");
    let cache = PartitionCache::new(cache_dir.clone());
    let opts = Opts::for_profile(Profile::ReleaseFast);
    let cgu = CguPartitionMap::default();
    let dcx = Sink::new();
    let runner = CountingStrProvLowerer::new();

    // Cold build: solves exact `HeapPlan` (`boxed_defs` contains `FOO_DEF`, not `BAR_DEF`)
    // and populates both `heap/` cache and `plan.prebuilt_funcs`.
    let (mut cold_table, cold_reach) = load_lazy_table(&[&clean_bytes, &boxed_foo, &other_v1]);
    for item in cold_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let pid_clean = stage1_partition_id_for(&cold_table["clean_fn"], &opts);
    let pid_other = stage1_partition_id_for(&cold_table["other_bar"], &opts);
    let cold_plan = solve_stage1_full_for_test(
        &mut cold_table,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &cold_reach,
            opts: &opts,
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(cold_plan.heap.typed_heap_enabled());
    assert!(cold_plan.heap.native_vec_enabled());
    assert!(cold_plan.heap.native_string_enabled());
    assert!(
        cold_plan.heap.boxed_defs().contains(&FOO_DEF),
        "raw pointer to Foo must record FOO_DEF in boxed_defs"
    );
    assert!(!cold_plan.heap.boxed_defs().contains(&BAR_DEF));
    assert!(
        !cold_plan.prebuilt_funcs.is_empty(),
        "cold Stage 1c must populate prebuilt_funcs for zero-duplicate Stage 2 reuse"
    );
    assert!(
        !cold_plan.b1_plan.is_whole_program(),
        "plain structs without native_types/fat_str/Vec<Struct> must stay in incremental mode"
    );

    // Warm build on fresh lazy table: ZERO bodies decoded, identical HeapPlan and full_keys!
    let (mut warm_table, warm_reach) = load_lazy_table(&[&clean_bytes, &boxed_foo, &other_v1]);
    for item in warm_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let warm_plan = solve_stage1_full_for_test(
        &mut warm_table,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &warm_reach,
            opts: &opts,
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(
        warm_table.values().all(|it| it.jir.body().is_none()),
        "warm Stage 1 must hit repr/ and heap/ caches with ZERO JIR body decodes"
    );
    assert_eq!(warm_plan.heap.boxed_defs(), cold_plan.heap.boxed_defs());
    assert_eq!(warm_plan.plain_box_only(), cold_plan.plain_box_only());
    assert_eq!(warm_plan.has_int_to_ptr(), cold_plan.has_int_to_ptr());
    assert_eq!(
        warm_plan.slices[&pid_clean].full_key,
        cold_plan.slices[&pid_clean].full_key
    );

    // Unrelated edit in `crate_other` (v1 -> v2) introduces a NEW `boxed_defs` entry `BAR_DEF`.
    // `crate_clean` must stay UNDECODED AND keep the exact same narrow `full_key`!
    let (mut v2_table, v2_reach) = load_lazy_table(&[&clean_bytes, &boxed_foo, &other_v2]);
    for item in v2_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let v2_plan = solve_stage1_full_for_test(
        &mut v2_table,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &v2_reach,
            opts: &opts,
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(
        v2_plan.heap.boxed_defs().contains(&BAR_DEF),
        "edited crate_other v2 must add BAR_DEF to global boxed_defs"
    );
    assert!(
        v2_table["clean_fn"].jir.body().is_none(),
        "untouched crate_clean must hit heap/ cache without decoding"
    );
    assert!(
        v2_table["box_foo"].jir.body().is_none(),
        "untouched crate_boxed must hit heap/ cache without decoding"
    );
    assert!(
        v2_table["other_bar"].jir.body().is_some(),
        "edited crate_other must be decoded to refresh its PartitionHeapFacts"
    );
    assert_eq!(
        v2_plan.slices[&pid_clean].full_key,
        cold_plan.slices[&pid_clean].full_key,
        "narrow heap-slice hashing must keep crate_clean's full_key unchanged when an unrelated crate adds a boxed_def"
    );
    assert_ne!(
        v2_plan.slices[&pid_other].full_key,
        cold_plan.slices[&pid_other].full_key
    );

    std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "constructs a winnow-style relative &str offset fixture verifying FatDecoupled detection, native_string retention, and zero-decode state-hint caching"
)]
fn stage1_fat_decoupled_relative_str_offset_caches_state_hint_and_keeps_native_string() {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::semantic::{
        BinaryOp, CastKind, LocalId, Operand, OperandKind, Place, Rvalue, Statement, StatementKind,
    };
    use mires_object::jir::types::{
        IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };

    const U8: TypeId = TypeId(1);
    const USIZE: TypeId = TypeId(2);
    const PTR_U8: TypeId = TypeId(3);
    const STR: TypeId = TypeId(4);
    const REF_STR: TypeId = TypeId(5);
    const SLICE_U8: TypeId = TypeId(6);
    const REF_SLICE_U8: TypeId = TypeId(7);

    let relative_offset_bytes = {
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(U8, false, IntWidth::W8));
        interns.intern_type(stage1_int_desc(USIZE, false, IntWidth::W32));
        interns.intern_type(stage1_raw_ptr_desc(PTR_U8, U8, PointerForm::Slot));
        interns.intern_type(TypeDescriptor {
            id: STR,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).expect("non-zero")),
            js: JsFacts {
                byte_element: true,
                ..JsFacts::plain(STR)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_STR,
            name: None,
            kind: TypeKind::Reference {
                pointee: STR,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Str),
                ..JsFacts::plain(REF_STR)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE_U8,
            name: None,
            kind: TypeKind::Slice(U8),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).expect("non-zero")),
            js: JsFacts {
                byte_element: true,
                ..JsFacts::plain(SLICE_U8)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(REF_SLICE_U8)
            },
        });

        let path = interns.intern_str("crate_winnow::span::subslice_offset");
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 81,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: USIZE,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: REF_STR,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: REF_STR,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: REF_SLICE_U8,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: REF_SLICE_U8,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: PTR_U8,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: PTR_U8,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: USIZE,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: USIZE,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(3),
                                projection: Vec::new(),
                                ty: REF_SLICE_U8,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::Transmute,
                                value: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(1),
                                        projection: Vec::new(),
                                        ty: REF_STR,
                                    }),
                                    ty: REF_STR,
                                },
                                result: REF_SLICE_U8,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(4),
                                projection: Vec::new(),
                                ty: REF_SLICE_U8,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::Transmute,
                                value: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(2),
                                        projection: Vec::new(),
                                        ty: REF_STR,
                                    }),
                                    ty: REF_STR,
                                },
                                result: REF_SLICE_U8,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(5),
                                projection: Vec::new(),
                                ty: PTR_U8,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PtrToPtr,
                                value: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(3),
                                        projection: Vec::new(),
                                        ty: REF_SLICE_U8,
                                    }),
                                    ty: REF_SLICE_U8,
                                },
                                result: PTR_U8,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(6),
                                projection: Vec::new(),
                                ty: PTR_U8,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PtrToPtr,
                                value: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(4),
                                        projection: Vec::new(),
                                        ty: REF_SLICE_U8,
                                    }),
                                    ty: REF_SLICE_U8,
                                },
                                result: PTR_U8,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(7),
                                projection: Vec::new(),
                                ty: USIZE,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PointerExposeProvenance,
                                value: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(5),
                                        projection: Vec::new(),
                                        ty: PTR_U8,
                                    }),
                                    ty: PTR_U8,
                                },
                                result: USIZE,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(8),
                                projection: Vec::new(),
                                ty: USIZE,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PointerExposeProvenance,
                                value: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(6),
                                        projection: Vec::new(),
                                        ty: PTR_U8,
                                    }),
                                    ty: PTR_U8,
                                },
                                result: USIZE,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: USIZE,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Sub,
                                left: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(8),
                                        projection: Vec::new(),
                                        ty: USIZE,
                                    }),
                                    ty: USIZE,
                                },
                                right: Operand {
                                    kind: OperandKind::Copy(Place {
                                        local: LocalId(7),
                                        projection: Vec::new(),
                                        ty: USIZE,
                                    }),
                                    ty: USIZE,
                                },
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![REF_STR, REF_STR],
                result: USIZE,
                abi: AbiSignature {
                    parameters: 2,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let origins = make_stage1_origins(path, &body);
        let sym = JsName::new("subslice_offset".to_owned());
        let js_item = JsItem::new_jir(
            sym.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(sym),
            "crate_winnow::span::subslice_offset".to_owned(),
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_winnow",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let cache_dir = temp_cache_dir("fat_decoupled");
    let cache = PartitionCache::new(cache_dir.clone());
    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let cgu = CguPartitionMap::default();
    let dcx = Sink::new();

    // Cold build (`ReleaseSpeed`): exact Stage 1 str_provenance proves `ThinStrProv::FatDecoupled`,
    // keeping `native_string_enabled = true` and activating `may_run_fat_region`.
    let (mut cold_table, cold_reach) = load_lazy_table(&[&relative_offset_bytes]);
    for item in cold_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let cold_runner = CountingStrProvLowerer::new();
    let cold_plan = solve_stage1_full_for_test(
        &mut cold_table,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &cold_reach,
            opts: &opts,
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &cold_runner,
    );
    assert_eq!(cold_plan.str_prov, StrProvState::FatDecoupled);
    assert!(cold_plan.fat_str());
    assert!(cold_plan.heap.fat_str());
    assert!(
        cold_plan.heap.native_string_enabled(),
        "FatDecoupled must preserve native_string_enabled=true"
    );
    assert!(cold_plan.b1_plan.may_run_fat_region());
    assert!(cold_plan.b1_plan.is_whole_program());
    assert_eq!(
        cold_runner.counts(),
        (0, 1),
        "<=25k optimized build must run exact analyze_stage1_fat_str directly without imprecise probe"
    );

    // `ReleaseFast` with the exact same `FatDecoupled` program must enter `WholeProgram` B1 with
    // `may_run_fat_region() == true` (full `main` parity with `ReleaseSpeed`), so `NativeString`
    // is never paired with uniform `fat_str = true`.
    let fast_opts = Opts::for_profile(Profile::ReleaseFast);
    let (mut fast_table, fast_reach) = load_lazy_table(&[&relative_offset_bytes]);
    for item in fast_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let fast_runner = CountingStrProvLowerer::new();
    let fast_plan = solve_stage1_full_for_test(
        &mut fast_table,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &fast_reach,
            opts: &fast_opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: None,
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &fast_runner,
    );
    assert_eq!(fast_plan.str_prov, StrProvState::FatDecoupled);
    assert!(fast_plan.heap.native_string_enabled());
    assert!(
        fast_plan.b1_plan.may_run_fat_region() && fast_plan.b1_plan.is_whole_program(),
        "ReleaseFast with FatDecoupled must enter WholeProgram B1 FatRegion"
    );

    // Warm build on fresh lazy table: hits cached `strprov/*.state` + `repr/` + `heap/`
    // with ZERO runner calls and ZERO body decodes, preserving `StrProvState::FatDecoupled`!
    let (mut warm_table, warm_reach) = load_lazy_table(&[&relative_offset_bytes]);
    for item in warm_table.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let warm_runner = CountingStrProvLowerer::new();
    let warm_plan = solve_stage1_full_for_test(
        &mut warm_table,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &warm_reach,
            opts: &opts,
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &warm_runner,
    );
    assert_eq!(warm_plan.str_prov, StrProvState::FatDecoupled);
    assert!(warm_plan.heap.native_string_enabled());
    assert_eq!(warm_runner.counts(), (0, 0));
    assert!(
        warm_table.values().all(|it| it.jir.body().is_none()),
        "warm FatDecoupled build must decode zero JIR bodies"
    );

    std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
}

#[test]
fn transitive_cross_partition_sole_caller_chain_imports_and_hashes_full_key() {
    let edge = |callee: &str| ThinCallEdge {
        callee: JsName::new(callee.to_owned()),
        in_loop: false,
        const_arg_mask: 0,
        call_count: 1,
    };

    // 4-crate chain `fn_a -> fn_b -> fn_c -> fn_d` where each callee is 900 bytes (> general
    // 160B and pure_leaf 256B, <= compact sole_caller 2048B) so every hop qualifies ONLY as a
    // globally unique sole-caller chain!
    let mut a_thin = base_thin(200);
    fn_thin_mut(&mut a_thin).call_edges.push(edge("fn_b"));
    let mut a = fn_item(
        "fn_a",
        "crate_a",
        "crate_a::m::a",
        &["fn_b"],
        b"a",
        Some(a_thin),
    );
    a.linkage = Linkage::exported(a.name.clone());
    let opts = Opts::for_profile(Profile::ReleaseSize);
    let pid_a = stage1_partition_id_for(&a, &opts);

    let mut b_thin = base_thin(900);
    fn_thin_mut(&mut b_thin).call_edges.push(edge("fn_c"));
    let b = fn_item(
        "fn_b",
        "crate_b",
        "crate_b::m::b",
        &["fn_c"],
        b"b",
        Some(b_thin),
    );

    let mut c_thin = base_thin(900);
    fn_thin_mut(&mut c_thin).call_edges.push(edge("fn_d"));
    let c = fn_item(
        "fn_c",
        "crate_c",
        "crate_c::m::c",
        &["fn_d"],
        b"c",
        Some(c_thin),
    );

    let d = fn_item(
        "fn_d",
        "crate_d",
        "crate_d::m::d",
        &[],
        b"d",
        Some(base_thin(900)),
    );

    let mut base_table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    for item in [a, b, c, d] {
        base_table.insert(item.name.clone(), item);
    }
    let base_reach: Vec<JsName> = base_table.keys().cloned().collect();

    let base_plan = solve_stage1_with_str_prov_mode(
        &base_table,
        &base_reach,
        &opts,
        None,
        StrProvenanceMode::Auto,
    );
    let slice_a = &base_plan.slices[&pid_a];
    let name_a = JsName::new("fn_a".to_owned());
    let name_b = JsName::new("fn_b".to_owned());
    let name_c = JsName::new("fn_c".to_owned());
    let name_d = JsName::new("fn_d".to_owned());
    assert_eq!(
        slice_a.inline_imports,
        BTreeSet::from([name_b.clone(), name_c.clone(), name_d.clone()]),
        "3-hop transitive sole-caller chain must import fn_b, fn_c, and fn_d into crate_a"
    );
    assert_eq!(
        slice_a.imported_sole_callers,
        BTreeMap::from([
            (name_b.clone(), name_a.clone()),
            (name_c.clone(), name_a.clone()),
            (name_d, name_a.clone()),
        ]),
        "every hop in a globally unique sole-caller chain must map to owning caller fn_a"
    );
    let base_key = slice_a.full_key;

    // Adding a second caller to `fn_c` removes `fn_c` and `fn_d` from `imported_sole_callers`
    // (and breaks their sole-caller import eligibility) while keeping `fn_b -> fn_a`, and MUST
    // change `pid_a`'s `full_key`.
    let mut table_extra_c = base_table.clone();
    let mut other_c_thin = base_thin(120);
    fn_thin_mut(&mut other_c_thin).call_edges.push(edge("fn_c"));
    let mut other_c = fn_item(
        "other_c",
        "crate_z",
        "crate_z::m::other",
        &["fn_c"],
        b"other_c",
        Some(other_c_thin),
    );
    other_c.linkage = Linkage::exported(other_c.name.clone());
    table_extra_c.insert(other_c.name.clone(), other_c);
    let reach_extra_c: Vec<JsName> = table_extra_c.keys().cloned().collect();
    let plan_extra_c = solve_stage1_with_str_prov_mode(
        &table_extra_c,
        &reach_extra_c,
        &opts,
        None,
        StrProvenanceMode::Auto,
    );
    let slice_extra_c = &plan_extra_c.slices[&pid_a];
    assert_eq!(
        slice_extra_c.imported_sole_callers,
        BTreeMap::from([(name_b.clone(), name_a.clone())]),
        "second caller on fn_c must revoke sole-caller ownership of fn_c and downstream fn_d"
    );
    assert_ne!(
        slice_extra_c.full_key, base_key,
        "losing transitive sole-caller ownership must invalidate full_key"
    );

    // Even if `fn_b` and `fn_c` are tiny (so BOTH stay in `inline_imports` via general size),
    // adding a second caller to `fn_b` MUST still remove `fn_b` AND `fn_c` from
    // `imported_sole_callers` AND change `full_key`!
    let mut tiny_table = BTreeMap::new();
    let mut ta_thin = base_thin(200);
    fn_thin_mut(&mut ta_thin).call_edges.push(edge("fn_b"));
    let mut ta = fn_item(
        "fn_a",
        "crate_a",
        "crate_a::m::a",
        &["fn_b"],
        b"ta",
        Some(ta_thin),
    );
    ta.linkage = Linkage::exported(ta.name.clone());
    let mut tb_thin = base_thin(80);
    fn_thin_mut(&mut tb_thin).call_edges.push(edge("fn_c"));
    let tb = fn_item(
        "fn_b",
        "crate_b",
        "crate_b::m::b",
        &["fn_c"],
        b"tb",
        Some(tb_thin),
    );
    let tc = fn_item(
        "fn_c",
        "crate_c",
        "crate_c::m::c",
        &[],
        b"tc",
        Some(base_thin(80)),
    );
    for item in [ta, tb, tc] {
        tiny_table.insert(item.name.clone(), item);
    }
    let tiny_reach: Vec<JsName> = tiny_table.keys().cloned().collect();
    let tiny_plan1 = solve_stage1_with_str_prov_mode(
        &tiny_table,
        &tiny_reach,
        &opts,
        None,
        StrProvenanceMode::Auto,
    );
    assert_eq!(
        tiny_plan1.slices[&pid_a].inline_imports,
        BTreeSet::from([name_b.clone(), name_c.clone()])
    );
    assert_eq!(
        tiny_plan1.slices[&pid_a].imported_sole_callers,
        BTreeMap::from([(name_b.clone(), name_a.clone()), (name_c.clone(), name_a),])
    );

    let mut tiny_table2 = tiny_table.clone();
    let mut other_b_thin = base_thin(120);
    fn_thin_mut(&mut other_b_thin).call_edges.push(edge("fn_b"));
    let mut other_b = fn_item(
        "other_b",
        "crate_z",
        "crate_z::m::other_b",
        &["fn_b"],
        b"other_b",
        Some(other_b_thin),
    );
    other_b.linkage = Linkage::exported(other_b.name.clone());
    tiny_table2.insert(other_b.name.clone(), other_b);
    let tiny_reach2: Vec<JsName> = tiny_table2.keys().cloned().collect();
    let tiny_plan2 = solve_stage1_with_str_prov_mode(
        &tiny_table2,
        &tiny_reach2,
        &opts,
        None,
        StrProvenanceMode::Auto,
    );
    assert_eq!(
        tiny_plan2.slices[&pid_a].inline_imports,
        BTreeSet::from([name_b, name_c]),
        "tiny fn_b and fn_c remain imported via general threshold even when non-sole"
    );
    assert!(
        tiny_plan2.slices[&pid_a].imported_sole_callers.is_empty(),
        "second caller on fn_b must strip both fn_b and fn_c from imported_sole_callers"
    );
    assert_ne!(
        tiny_plan2.slices[&pid_a].full_key, tiny_plan1.slices[&pid_a].full_key,
        "imported_sole_callers change alone (same inline_imports) must invalidate full_key"
    );
}

#[test]
fn whole_program_b1_active_enables_for_bounded_release_size_and_speed_profiles() {
    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut item = fn_item(
        "pure_fn",
        "crate_crypto",
        "crate_crypto::core::step",
        &[],
        b"pure_fn",
        Some(base_thin(128)),
    );
    item.linkage = Linkage::exported(item.name.clone());
    item.allocator_provider = AllocatorProvider::Default;
    table.insert(item.name.clone(), item);
    let reach: Vec<JsName> = table.keys().cloned().collect();
    let cgu = CguPartitionMap::default();
    let dcx = Sink::new();
    let runner = CountingStrProvLowerer::new();

    let fast_plan = solve_stage1_full_for_test(
        &mut table.clone(),
        Stage1RunInput {
            dcx: &dcx,
            reachable: &reach,
            opts: &Opts::for_profile(Profile::ReleaseFast),
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: None,
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(
        !fast_plan.b1_plan.is_whole_program(),
        "ReleaseFast without React imports must stay in PartitionOnly selective incremental mode"
    );

    // Adding a reachable React runtime import admits `ReleaseFast` to bounded `WholeProgram` B1
    // (with `CrateCoalesced` bucketing) so `opt::react_memo` keeps full memoization parity.
    let mut react_table = table.clone();
    let react_import = LinkItem {
        name: JsName::new("__react_c".to_owned()),
        kind: ItemKind::Import,
        js: "import { c as __react_c } from 'react/compiler-runtime';".to_owned(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::fixed(JsName::new("__react_c".to_owned())),
        debug_path: "react/compiler-runtime".to_owned(),
        crate_name: "crate_crypto".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: LinkJir::Synthesized,
    };
    react_table.insert(react_import.name.clone(), react_import);
    let react_reach: Vec<JsName> = react_table.keys().cloned().collect();
    let fast_react_plan = solve_stage1_full_for_test(
        &mut react_table,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &react_reach,
            opts: &Opts::for_profile(Profile::ReleaseFast),
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: None,
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(
        fast_react_plan.b1_plan.is_whole_program(),
        "ReleaseFast with React runtime imports must enter bounded WholeProgram B1 for react_memo"
    );
    assert_eq!(
        fast_react_plan.partitions.len(),
        1,
        "ReleaseFast React build must coalesce crate partitions under WholeProgram B1"
    );
    assert_ne!(
        thin_lto_opts_hash(&Opts::for_profile(Profile::ReleaseFast)),
        thin_lto_opts_hash(&Opts::for_profile(Profile::ReleaseSpeed)),
        "thin_lto_opts_hash must distinguish ReleaseFast vs ReleaseSpeed"
    );

    let size_plan = solve_stage1_full_for_test(
        &mut table.clone(),
        Stage1RunInput {
            dcx: &dcx,
            reachable: &reach,
            opts: &Opts::for_profile(Profile::ReleaseSize),
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: None,
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(
        size_plan.b1_plan.is_whole_program(),
        "bounded ReleaseSize must activate whole-program B1 for full hoist_consts + post-O passes"
    );
    assert!(!size_plan.b1_plan.may_run_native_types());
    assert!(!size_plan.b1_plan.may_run_fat_region());
    assert!(!size_plan.b1_plan.may_run_soa());

    let speed_plan = solve_stage1_full_for_test(
        &mut table.clone(),
        Stage1RunInput {
            dcx: &dcx,
            reachable: &reach,
            opts: &Opts::for_profile(Profile::ReleaseSpeed),
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: None,
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(
        speed_plan.b1_plan.is_whole_program(),
        "bounded ReleaseSpeed must activate whole-program B1 for full hoist_consts + post-O passes"
    );

    let large_size_plan = solve_stage1_full_with_limit_for_test(
        &mut table,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &reach,
            opts: &Opts::for_profile(Profile::ReleaseSize),
            bigint_prefix: None,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            cgu_map: &cgu,
            cache: None,
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
        0,
    );
    assert!(
        !large_size_plan.b1_plan.is_whole_program(),
        "programs exceeding max_full_strprov_items must NEVER activate whole-program B1"
    );
}

#[test]
fn stage1_cha_preserves_across_esm_import_and_release_speed_propagates_pic_targets_and_imports() {
    let trait_mono = DefinitionId {
        crate_id: 9,
        local_hash: 10,
    };
    let trait_pic = DefinitionId {
        crate_id: 9,
        local_hash: 20,
    };

    let mut virt_caller_thin = base_thin(80);
    virt_caller_thin.flags = ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL;
    let mut virt_caller = fn_item(
        "virt_caller",
        "crate_caller",
        "crate_caller::dispatch::call",
        &["vt_mono", "vt_a", "vt_b", "vt_c", "js_wasm_import"],
        b"virt_caller",
        Some(virt_caller_thin),
    );
    let speed_opts = Opts::for_profile(Profile::ReleaseSpeed);
    virt_caller.linkage = Linkage::exported(virt_caller.name.clone());
    let pid_caller = stage1_partition_id_for(&virt_caller, &speed_opts);

    // Separate partition containing ONLY a dynamic drop glue (no `HAS_INDIRECT_OR_VIRTUAL_CALL`).
    let mut dyn_drop_thin = base_thin(48);
    fn_thin_mut(&mut dyn_drop_thin).drop_glue_ty = Some(TypeId(777));
    let mut dyn_drop_caller = fn_item(
        "drop_dyn_box",
        "crate_dropper",
        "core::ptr::drop_in_place::<Box<dyn PicTrait>>",
        &[],
        b"drop_dyn_box",
        Some(dyn_drop_thin),
    );
    dyn_drop_caller.linkage = Linkage::exported(dyn_drop_caller.name.clone());
    let pid_dropper = stage1_partition_id_for(&dyn_drop_caller, &speed_opts);

    // Unrelated JS ESM `ItemKind::Import` (no ThinSummary): MUST NOT wipe CHA!
    let mut import_item = LinkItem {
        name: JsName::from("js_wasm_import"),
        kind: ItemKind::Import,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: "js_sys::import".to_owned(),
        crate_name: "js_sys".to_owned(),
        synthesized: Some(mires_object::item::SynthesizedItem::ExternImport {
            exported_name: "foo".to_owned(),
            module: "js_sys".to_owned(),
        }),
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Unknown,
        jir: LinkJir::Synthesized,
    };
    import_item.name = JsName::from("js_wasm_import");

    // Small cross-partition PIC target methods + concrete drop glue in `crate_impls`.
    let m_mono = fn_item(
        "m_mono",
        "crate_impls",
        "crate_impls::m_mono",
        &[],
        b"m_mono",
        Some(base_thin(32)),
    );
    let m_a = fn_item(
        "m_a",
        "crate_impls",
        "crate_impls::m_a",
        &[],
        b"m_a",
        Some(base_thin(32)),
    );
    let m_b = fn_item(
        "m_b",
        "crate_impls",
        "crate_impls::m_b",
        &[],
        b"m_b",
        Some(base_thin(32)),
    );
    let m_c = fn_item(
        "m_c",
        "crate_impls",
        "crate_impls::m_c",
        &[],
        b"m_c",
        Some(base_thin(32)),
    );
    let mut dg_a_thin = base_thin(36);
    fn_thin_mut(&mut dg_a_thin).drop_glue_ty = Some(TypeId(201));
    let dg_a = fn_item(
        "dg_a",
        "crate_impls",
        "core::ptr::drop_in_place::<ImplA>",
        &[],
        b"dg_a",
        Some(dg_a_thin),
    );

    let vt_mono = vtable_item(
        "vt_mono",
        "crate_impls",
        "crate_impls::vt_mono",
        TypeId(200),
        Some(trait_mono),
        &["m_mono"],
        &[],
    );
    let vt_a = vtable_item(
        "vt_a",
        "crate_impls",
        "crate_impls::vt_a",
        TypeId(201),
        Some(trait_pic),
        &["m_a"],
        &["dg_a"],
    );
    let vt_b = vtable_item(
        "vt_b",
        "crate_impls",
        "crate_impls::vt_b",
        TypeId(202),
        Some(trait_pic),
        &["m_b"],
        &[],
    );
    let vt_c = vtable_item(
        "vt_c",
        "crate_impls",
        "crate_impls::vt_c",
        TypeId(203),
        Some(trait_pic),
        &["m_c"],
        &[],
    );

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    for item in [
        virt_caller,
        dyn_drop_caller,
        import_item,
        m_mono,
        m_a,
        m_b,
        m_c,
        dg_a,
        vt_mono,
        vt_a,
        vt_b,
        vt_c,
    ] {
        table.insert(item.name.clone(), item);
    }
    let reach: Vec<JsName> = table.keys().cloned().collect();

    // 1. `ReleaseFast`: unrelated `ItemKind::Import` must NOT wipe closed-world `trait_mono` CHA!
    let fast_plan = solve_stage1_with_str_prov_mode(
        &table,
        &reach,
        &Opts::for_profile(Profile::ReleaseFast),
        None,
        StrProvenanceMode::Auto,
    );
    assert_eq!(
        fast_plan.cha_targets.get(&trait_mono),
        Some(&ChaTargets::Small {
            vtables: vec![JsName::from("vt_mono")],
            complete: true,
        }),
        "unrelated ItemKind::Import must NOT disqualify closed-world CHA"
    );
    assert!(
        !fast_plan.cha_targets.contains_key(&trait_pic),
        "ReleaseFast only retains monomorphic complete CHA targets"
    );

    // 2. `ReleaseSpeed`: propagates 3-vtable `ChaTargets::Small` into `slice.relevant_cha`
    //    AND pulls cross-partition PIC target methods + concrete drop glue into `inline_imports`!
    let speed_plan = solve_stage1_with_str_prov_mode(
        &table,
        &reach,
        &Opts::for_profile(Profile::ReleaseSpeed),
        None,
        StrProvenanceMode::Auto,
    );
    let expected_pic = ChaTargets::Small {
        vtables: vec![
            JsName::from("vt_a"),
            JsName::from("vt_b"),
            JsName::from("vt_c"),
        ],
        complete: true,
    };
    assert_eq!(speed_plan.cha_targets.get(&trait_pic), Some(&expected_pic));

    let caller_slice = &speed_plan.slices[&pid_caller];
    assert_eq!(
        caller_slice.relevant_cha.get(&trait_pic),
        Some(&expected_pic),
        "virtual-call partition must receive multi-target ChaTargets under ReleaseSpeed"
    );
    for imported in ["m_mono", "m_a", "m_b", "m_c", "dg_a"] {
        assert!(
            caller_slice
                .inline_imports
                .contains(&JsName::from(imported)),
            "ReleaseSpeed Stage 1 must import small cross-partition PIC target `{imported}`: {:?}",
            caller_slice.inline_imports
        );
    }

    let dropper_slice = &speed_plan.slices[&pid_dropper];
    assert_eq!(
        dropper_slice.relevant_cha.get(&trait_pic),
        Some(&expected_pic),
        "drop-glue partition must receive ChaTargets under ReleaseSpeed"
    );
    assert!(
        dropper_slice.inline_imports.contains(&JsName::from("dg_a")),
        "drop-glue partition must import cross-partition concrete drop glue `dg_a`: {:?}",
        dropper_slice.inline_imports
    );
}

#[test]
fn stage1_imports_small_cross_partition_drop_glues_via_refs_and_transitive_hops() {
    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();

    // Partition A (`crate_a`): caller references cross-partition `dg_guard` (small/cleanup)
    // and `dg_huge` ONLY via `item.refs` (empty `call_edges`, matching `Terminator::Drop`),
    // plus a tiny forwarding drop glue `dg_tiny`.
    let mut caller_a = fn_item(
        "caller_a",
        "crate_a",
        "crate_a::entry::run",
        &["dg_guard", "dg_tiny", "dg_huge"],
        b"caller_a",
        Some(base_thin(80)),
    );
    let speed_opts = Opts::for_profile(Profile::ReleaseSpeed);
    caller_a.linkage = Linkage::exported(caller_a.name.clone());
    let pid_a = stage1_partition_id_for(&caller_a, &speed_opts);
    table.insert(caller_a.name.clone(), caller_a);

    // Vtable living in Partition A referencing `dg_vtable_only` via `refs`: a vtable is not a
    // function body so it must NOT trigger cross-partition `drop_inline` imports.
    let vt_in_a = vtable_item(
        "vt_in_a",
        "crate_a",
        "crate_a::entry::vt",
        TypeId(900),
        None,
        &[],
        &["dg_vtable_only"],
    );
    assert_eq!(stage1_partition_id_for(&vt_in_a, &speed_opts), pid_a);
    table.insert(vt_in_a.name.clone(), vt_in_a);

    // Partition B (`crate_b`): `dg_guard` (400 B, HAS_CLEANUP, drop_glue_ty = Some) references
    // `dg_inner` in Partition C via `refs` and calls `guard_drop_impl` via `call_edges`.
    let mut dg_guard_thin = base_thin(400);
    dg_guard_thin.flags = ThinFlags::HAS_CLEANUP;
    fn_thin_mut(&mut dg_guard_thin).drop_glue_ty = Some(TypeId(501));
    fn_thin_mut(&mut dg_guard_thin)
        .call_edges
        .push(ThinCallEdge {
            callee: JsName::from("guard_drop_impl"),
            in_loop: false,
            const_arg_mask: 0,
            call_count: 1,
        });
    let dg_guard = fn_item(
        "dg_guard",
        "crate_b",
        "core::ptr::drop_in_place::<RwLockReadGuard>",
        &["dg_inner", "guard_drop_impl"],
        b"dg_guard",
        Some(dg_guard_thin),
    );
    table.insert(dg_guard.name.clone(), dg_guard);

    let mut dg_tiny_thin = base_thin(64);
    fn_thin_mut(&mut dg_tiny_thin).drop_glue_ty = Some(TypeId(502));
    let dg_tiny = fn_item(
        "dg_tiny",
        "crate_b",
        "core::ptr::drop_in_place::<SmallWrapper>",
        &[],
        b"dg_tiny",
        Some(dg_tiny_thin),
    );
    table.insert(dg_tiny.name.clone(), dg_tiny);

    let mut dg_huge_thin = base_thin(2_000);
    dg_huge_thin.flags = ThinFlags::HAS_CLEANUP;
    fn_thin_mut(&mut dg_huge_thin).drop_glue_ty = Some(TypeId(503));
    let dg_huge = fn_item(
        "dg_huge",
        "crate_b",
        "core::ptr::drop_in_place::<HugeGraph>",
        &[],
        b"dg_huge",
        Some(dg_huge_thin),
    );
    table.insert(dg_huge.name.clone(), dg_huge);

    let mut dg_vtable_thin = base_thin(32);
    fn_thin_mut(&mut dg_vtable_thin).drop_glue_ty = Some(TypeId(504));
    let dg_vtable_only = fn_item(
        "dg_vtable_only",
        "crate_b",
        "core::ptr::drop_in_place::<VtableOnly>",
        &[],
        b"dg_vtable_only",
        Some(dg_vtable_thin),
    );
    table.insert(dg_vtable_only.name.clone(), dg_vtable_only);

    // Partition C (`crate_c`): transitive hop-1 targets of `dg_guard`.
    let mut dg_inner_thin = base_thin(96);
    fn_thin_mut(&mut dg_inner_thin).drop_glue_ty = Some(TypeId(505));
    let dg_inner = fn_item(
        "dg_inner",
        "crate_c",
        "core::ptr::drop_in_place::<RawTable>",
        &[],
        b"dg_inner",
        Some(dg_inner_thin),
    );
    table.insert(dg_inner.name.clone(), dg_inner);

    let guard_drop_impl = fn_item(
        "guard_drop_impl",
        "crate_c",
        "crate_c::lock::drop",
        &[],
        b"guard_drop_impl",
        Some(base_thin(120)),
    );
    table.insert(guard_drop_impl.name.clone(), guard_drop_impl);

    let reach: Vec<JsName> = table.keys().cloned().collect();

    // 1. ReleaseSpeed: imports `dg_guard` (hop 0 via refs), `dg_tiny` (hop 0 via refs),
    //    `dg_inner` (hop 1 via refs), and `guard_drop_impl` (hop 1 via call_edges); excludes
    //    `dg_huge` (>768 B) and `dg_vtable_only` (referenced only by a vtable).
    let speed_plan = solve_stage1_with_str_prov_mode(
        &table,
        &reach,
        &Opts::for_profile(Profile::ReleaseSpeed),
        None,
        StrProvenanceMode::Auto,
    );
    let speed_slice = &speed_plan.slices[&pid_a];
    let expected_speed: BTreeSet<JsName> = ["dg_guard", "dg_tiny", "dg_inner", "guard_drop_impl"]
        .into_iter()
        .map(JsName::from)
        .collect();
    assert_eq!(speed_slice.inline_imports, expected_speed);
    assert!(
        !speed_slice
            .imported_sole_callers
            .contains_key(&JsName::from("dg_guard")),
        "refs-sourced drop_glue import must not claim sole-caller ownership"
    );
    assert!(
        !speed_plan
            .sole_callers
            .contains_key(&JsName::from("dg_guard")),
        "refs-only drop_glue must not be marked as a sole direct-fn callee"
    );

    // 2. ReleaseFast (`COMPACT`, 128 B cap): keeps tiny forwarding drop glue (`dg_tiny`, 64 B)
    //    while skipping the 400 B cleanup guard drop glue (`dg_guard`).
    let fast_plan = solve_stage1_with_str_prov_mode(
        &table,
        &reach,
        &Opts::for_profile(Profile::ReleaseFast),
        None,
        StrProvenanceMode::Auto,
    );
    assert_eq!(
        fast_plan.slices[&pid_a].inline_imports,
        BTreeSet::from([JsName::from("dg_tiny")])
    );

    // 3. ReleaseSize (`SIZE`, 512 B drop-glue cap): admits the 400 B `dg_guard` and its
    //    transitive helpers so `SizeFirst` can collapse shrinking cross-partition drop glues
    //    (still bounded by `drop_glue_max_bytes = 512` and `net <= 0`).
    let size_plan = solve_stage1_with_str_prov_mode(
        &table,
        &reach,
        &Opts::for_profile(Profile::ReleaseSize),
        None,
        StrProvenanceMode::Auto,
    );
    assert_eq!(size_plan.slices[&pid_a].inline_imports, expected_speed);
}

#[test]
fn stage1_cha_collects_wide_trait_without_overflow_and_skips_blind_pic_imports() {
    let trait_wide = DefinitionId {
        crate_id: 11,
        local_hash: 100,
    };
    let trait_narrow = DefinitionId {
        crate_id: 11,
        local_hash: 200,
    };

    let mut caller_thin = base_thin(80);
    caller_thin.flags = ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL;
    let mut caller = fn_item(
        "virt_caller",
        "crate_caller",
        "crate_caller::dispatch::call",
        &[
            "vt_w0", "vt_w1", "vt_w2", "vt_w3", "vt_w4", "vt_w5", "vt_n0", "vt_n1",
        ],
        b"virt_caller",
        Some(caller_thin),
    );
    caller.linkage = Linkage::exported(caller.name.clone());
    let pid_caller = stage1_partition_id_for(&caller, &Opts::for_profile(Profile::ReleaseSpeed));

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    table.insert(caller.name.clone(), caller);

    for i in 0..6u128 {
        let m_name = format!("m_w{i}");
        let vt_name = format!("vt_w{i}");
        let m = fn_item(
            &m_name,
            "crate_impls",
            &format!("crate_impls::{m_name}"),
            &[],
            m_name.as_bytes(),
            Some(base_thin(32)),
        );
        let vt = vtable_item(
            &vt_name,
            "crate_impls",
            &format!("crate_impls::{vt_name}"),
            TypeId(300 + i),
            Some(trait_wide),
            &[&m_name],
            &[],
        );
        table.insert(m.name.clone(), m);
        table.insert(vt.name.clone(), vt);
    }
    for i in 0..2u128 {
        let m_name = format!("m_n{i}");
        let vt_name = format!("vt_n{i}");
        let m = fn_item(
            &m_name,
            "crate_impls",
            &format!("crate_impls::{m_name}"),
            &[],
            m_name.as_bytes(),
            Some(base_thin(32)),
        );
        let vt = vtable_item(
            &vt_name,
            "crate_impls",
            &format!("crate_impls::{vt_name}"),
            TypeId(400 + i),
            Some(trait_narrow),
            &[&m_name],
            &[],
        );
        table.insert(m.name.clone(), m);
        table.insert(vt.name.clone(), vt);
    }

    let reach: Vec<JsName> = table.keys().cloned().collect();
    let speed_plan = solve_stage1_with_str_prov_mode(
        &table,
        &reach,
        &Opts::for_profile(Profile::ReleaseSpeed),
        None,
        StrProvenanceMode::Auto,
    );

    let (wide_vts, wide_complete) = speed_plan
        .cha_targets
        .get(&trait_wide)
        .and_then(ChaTargets::vtables)
        .expect("6-vtable trait must not overflow CHA collection");
    assert_eq!(wide_vts.len(), 6);
    assert!(wide_complete);

    let caller_slice = &speed_plan.slices[&pid_caller];
    assert_eq!(
        caller_slice.relevant_cha.get(&trait_wide),
        speed_plan.cha_targets.get(&trait_wide),
        "wide trait ChaTargets must propagate to relevant_cha for signature-filtered Stage 2 devirt"
    );
    assert!(
        caller_slice.inline_imports.contains(&JsName::from("m_n0"))
            && caller_slice.inline_imports.contains(&JsName::from("m_n1")),
        "narrow trait (<= MAX_PIC_TARGETS) methods should still be imported: {:?}",
        caller_slice.inline_imports
    );
    for i in 0..6 {
        let m_name = JsName::from(format!("m_w{i}"));
        assert!(
            !caller_slice.inline_imports.contains(&m_name),
            "wide trait (> MAX_PIC_TARGETS) method `{m_name}` must not be imported blindly: {:?}",
            caller_slice.inline_imports
        );
    }
}

#[test]
fn summary_flags_merge_is_monoidal_and_preserves_all_have_abi_conjunction() {
    use super::summary::SummaryBits;

    let mut acc = SummaryFlags::default();
    assert!(acc.all_have_abi());
    assert!(!acc.any_missing_summary());

    let mut chunk_a = SummaryFlags::default();
    chunk_a.total_type_id_fns = 3;
    chunk_a.set(SummaryBits::ANY_TYPE_ID);
    chunk_a.set(SummaryBits::HOOK_INSTALL_REACHABLE);

    let mut chunk_b = SummaryFlags::default();
    chunk_b.total_type_id_fns = 4;
    chunk_b.set(SummaryBits::ANY_MISSING_ABI);
    chunk_b.set(SummaryBits::ANY_TYPE_ID);
    chunk_b.set(SummaryBits::ANY_RAW_BYTE_DEREF);

    acc.merge(chunk_a);
    assert!(acc.all_have_abi());
    assert_eq!(acc.total_type_id_fns, 3);
    acc.merge(chunk_b);
    assert!(!acc.all_have_abi());
    assert!(acc.any_type_id());
    assert_eq!(acc.total_type_id_fns, 7);
    assert!(acc.hook_install_reachable());
    assert!(acc.any_raw_byte_deref());
}

#[test]
fn thin_lto_b1_plan_couples_key_and_passes() {
    assert!(!ThinLtoB1Plan::PartitionOnly.is_whole_program());
    assert_eq!(ThinLtoB1Plan::PartitionOnly.program_key(), None);
    assert_eq!(ThinLtoB1Plan::PartitionOnly.passes(), None);

    let key = Hash128 {
        lo: 0x1234,
        hi: 0x5678,
    };
    let passes = WholeProgramB1Passes {
        native_types: true,
        str_region: B1StrRegionPlan::FatRegion,
        soa: false,
    };
    let plan = ThinLtoB1Plan::WholeProgram { key, passes };
    assert!(plan.is_whole_program());
    assert_eq!(plan.program_key(), Some(key));
    assert!(plan.may_run_native_types());
    assert!(plan.may_run_fat_region());
    assert!(!plan.may_run_soa());
}

#[test]
fn stage1_panic_hook_detection_uses_semantic_flags_not_debug_paths() {
    use mires_object::jir::semantic::StandardOperation;

    // 1. A function named `std::panicking::set_hook` or `std::panicking::has_custom_hook`
    //    WITHOUT semantic flags must NOT be classified as a panic-hook installer or query.
    let fake_set_hook = fn_item(
        "fake_set_hook",
        "std",
        "std::panicking::set_hook",
        &[],
        b"fake_set_hook",
        Some(base_thin(32)),
    );
    let fake_has_hook = fn_item(
        "fake_has_hook",
        "std",
        "std::panicking::has_custom_hook",
        &[],
        b"fake_has_hook",
        Some(base_thin(32)),
    );
    assert!(!repr_probe::is_panic_has_custom_hook(&fake_has_hook));

    let mut table_fake = BTreeMap::new();
    table_fake.insert(fake_set_hook.name.clone(), fake_set_hook);
    table_fake.insert(fake_has_hook.name.clone(), fake_has_hook);
    let reach_fake: Vec<JsName> = table_fake.keys().cloned().collect();
    let opts = Opts::for_profile(Profile::ReleaseFast);
    let plan_fake = solve_stage1_with_str_prov_mode(
        &table_fake,
        &reach_fake,
        &opts,
        None,
        StrProvenanceMode::Auto,
    );
    assert!(
        !plan_fake.hook_install_reachable,
        "debug_path strings alone must not disable unused-panic-hook folding"
    );

    // 2. Any crate/path carrying `ThinFlags::IS_PANIC_HOOK_INSTALL` disables folding, and
    //    `ThinFlags::IS_PANIC_HAS_CUSTOM_HOOK` or `BodySemantic::Standard(PanicHasCustomHook)`
    //    identifies the custom-hook query regardless of crate/path.
    let mut install_thin = base_thin(32);
    install_thin.flags = ThinFlags::IS_PANIC_HOOK_INSTALL;
    let flagged_install = fn_item(
        "custom_install",
        "my_runtime",
        "my_runtime::install_handler",
        &[],
        b"custom_install",
        Some(install_thin),
    );
    let mut query_thin = base_thin(32);
    query_thin.flags = ThinFlags::IS_PANIC_HAS_CUSTOM_HOOK;
    let flagged_query = fn_item(
        "custom_query",
        "my_runtime",
        "my_runtime::query_handler",
        &[],
        b"custom_query",
        Some(query_thin),
    );
    assert!(repr_probe::is_panic_has_custom_hook(&flagged_query));

    let mut sem_query = fn_item(
        "sem_query",
        "my_runtime",
        "my_runtime::sem_query",
        &[],
        b"sem_query",
        Some(base_thin(32)),
    );
    let mut sem_interns = Interns::default();
    let unit_ty = TypeId(1);
    let sem_path = sem_interns
        .strings
        .intern("my_runtime::sem_query".to_owned());
    sem_interns
        .types
        .insert(mires_object::jir::types::TypeDescriptor {
            id: unit_ty,
            name: None,
            kind: mires_object::jir::types::TypeKind::Tuple(Vec::new()),
            layout: mires_object::jir::types::LayoutFacts::zst(),
            js: mires_object::jir::types::JsFacts::plain(unit_ty),
        });
    let mut sem_locals = mires_object::index_vec::IndexVec::new();
    sem_locals.push(Local {
        ty: unit_ty,
        role: LocalRole::Return,
    });
    let mut sem_blocks = mires_object::index_vec::IndexVec::new();
    sem_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return,
        cleanup: false,
    });
    let sem_body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 1,
            },
            instantiation: 1,
        },
        semantic: BodySemantic::Standard(StandardOperation::PanicHasCustomHook),
        signature: Signature {
            arguments: Vec::new(),
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        locals: sem_locals,
        blocks: sem_blocks,
    });
    let sem_summary = sem_query.jir.summary().expect("summary").clone();
    sem_query.jir = LinkJir::from_decoded(
        sem_summary,
        sem_body,
        OriginTable::empty(sem_path),
        std::sync::Arc::new(sem_interns),
    );
    assert!(repr_probe::is_panic_has_custom_hook(&sem_query));

    let mut table_real = BTreeMap::new();
    table_real.insert(flagged_install.name.clone(), flagged_install);
    table_real.insert(flagged_query.name.clone(), flagged_query);
    let reach_real: Vec<JsName> = table_real.keys().cloned().collect();
    let plan_real = solve_stage1_with_str_prov_mode(
        &table_real,
        &reach_real,
        &opts,
        None,
        StrProvenanceMode::Auto,
    );
    assert!(
        plan_real.hook_install_reachable,
        "ThinFlags::IS_PANIC_HOOK_INSTALL must mark panic-hook installation reachable"
    );
}

#[test]
fn weak_getrandom_stub_preserves_thin_summary_and_cha_completeness() {
    let trait_mono = DefinitionId {
        crate_id: 91,
        local_hash: 1,
    };

    let mut virt_thin = base_thin(48);
    virt_thin
        .flags
        .insert(ThinFlags::HAS_INDIRECT_OR_VIRTUAL_CALL);
    let mut virt_caller = fn_item(
        "virt_caller",
        "crate_app",
        "crate_app::virt_caller",
        &["__getrandom_v03_custom"],
        b"virt_caller",
        Some(virt_thin),
    );
    virt_caller.linkage = Linkage::exported(virt_caller.name.clone());

    let m_mono = fn_item(
        "m_mono",
        "crate_impls",
        "crate_impls::m_mono",
        &[],
        b"m_mono",
        Some(base_thin(32)),
    );
    let vt_mono = vtable_item(
        "vt_mono",
        "crate_impls",
        "crate_impls::vt_mono",
        TypeId(300),
        Some(trait_mono),
        &["m_mono"],
        &[],
    );

    let weak_stub = LinkItem {
        name: JsName::from("__getrandom_v03_custom"),
        kind: ItemKind::Fn,
        js: "function __getrandom_v03_custom(a,b){const c=__rt.js_getrandom_bytes(a,b);return c===0?{TAG:\"Ok\",_0:void 0}:{TAG:\"Err\",_0:{_0:c}}}\n".to_owned(),
        refs: BTreeSet::from([JsName::from(crate::link::SHIM_NAMESPACE)]),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: "mires weak fallback for `__getrandom_v03_custom`".to_owned(),
        crate_name: "generated".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Unknown,
        jir: LinkJir::Synthesized,
    };
    assert!(
        !summary::requires_thin_summary(&weak_stub),
        "weak getrandom stub must not require a ThinSummary"
    );

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    for item in [
        virt_caller.clone(),
        m_mono.clone(),
        vt_mono.clone(),
        weak_stub,
    ] {
        table.insert(item.name.clone(), item);
    }
    let reach: Vec<JsName> = table.keys().cloned().collect();
    let plan = solve_stage1_with_str_prov_mode(
        &table,
        &reach,
        &Opts::for_profile(Profile::ReleaseSpeed),
        None,
        StrProvenanceMode::Auto,
    );
    assert!(
        !plan.any_missing_summary(),
        "weak getrandom stub must not trigger ANY_MISSING_SUMMARY"
    );
    assert_eq!(
        plan.cha_targets.get(&trait_mono),
        Some(&ChaTargets::Small {
            vtables: vec![JsName::from("vt_mono")],
            complete: true,
        }),
        "weak getrandom stub must not trigger ANY_CHA_GLOBAL_INCOMPLETE"
    );

    // Negative control: a non-weak bodyless `ItemKind::Fn` (e.g. declined user override) MUST
    // still require a ThinSummary and fail closed on global CHA.
    let bad_override = LinkItem {
        name: JsName::from("__getrandom_v03_custom"),
        kind: ItemKind::Fn,
        js: "function __getrandom_v03_custom(a,b){return 0;}\n".to_owned(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: "user_crate::__getrandom_v03_custom".to_owned(),
        crate_name: "user_crate".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Unknown,
        jir: LinkJir::Synthesized,
    };
    assert!(
        summary::requires_thin_summary(&bad_override),
        "non-weak bodyless fn must still require a ThinSummary"
    );
    let mut bad_table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    for item in [virt_caller, m_mono, vt_mono, bad_override] {
        bad_table.insert(item.name.clone(), item);
    }
    let bad_reach: Vec<JsName> = bad_table.keys().cloned().collect();
    let bad_plan = solve_stage1_with_str_prov_mode(
        &bad_table,
        &bad_reach,
        &Opts::for_profile(Profile::ReleaseSpeed),
        None,
        StrProvenanceMode::Auto,
    );
    assert!(bad_plan.any_missing_summary());
    assert!(bad_plan.cha_targets.is_empty());
}

#[test]
fn deep_iterator_adapter_hops_import_leaf_closures_and_propagate_in_loop_across_local_bridge() {
    let edge = |callee: &str, in_loop: bool| ThinCallEdge {
        callee: JsName::new(callee.to_owned()),
        in_loop,
        const_arg_mask: 0,
        call_count: 1,
    };

    // Scenario A (5-hop iterator adapter chain):
    // `driver` (crate_a) -(loop)-> `adapter_1` (core) -> `adapter_2` -> `adapter_3`
    //   -> `adapter_4` -> `leaf_pred` (crate_b, 300 B, > general 256 B, <= in_loop/deep_hop 512 B).
    let mut driver_thin = base_thin(200);
    fn_thin_mut(&mut driver_thin)
        .call_edges
        .push(edge("adapter_1", true));
    let mut driver = fn_item(
        "driver",
        "crate_a",
        "crate_a::driver",
        &["adapter_1"],
        b"drv",
        Some(driver_thin),
    );
    let speed_opts = Opts::for_profile(Profile::ReleaseSpeed);
    driver.linkage = Linkage::exported(driver.name.clone());
    let pid_a = stage1_partition_id_for(&driver, &speed_opts);

    let mut a1_thin = base_thin(200);
    fn_thin_mut(&mut a1_thin)
        .call_edges
        .push(edge("adapter_2", false));
    let a1 = fn_item(
        "adapter_1",
        "core_iter",
        "core_iter::flatten_next",
        &["adapter_2"],
        b"a1",
        Some(a1_thin),
    );

    let mut a2_thin = base_thin(200);
    fn_thin_mut(&mut a2_thin)
        .call_edges
        .push(edge("adapter_3", false));
    let a2 = fn_item(
        "adapter_2",
        "core_iter",
        "core_iter::filter_next",
        &["adapter_3"],
        b"a2",
        Some(a2_thin),
    );

    let mut a3_thin = base_thin(200);
    fn_thin_mut(&mut a3_thin)
        .call_edges
        .push(edge("adapter_4", false));
    let a3 = fn_item(
        "adapter_3",
        "core_iter",
        "core_iter::take_while_next",
        &["adapter_4"],
        b"a3",
        Some(a3_thin),
    );

    let mut a4_thin = base_thin(200);
    fn_thin_mut(&mut a4_thin)
        .call_edges
        .push(edge("leaf_pred", false));
    let a4 = fn_item(
        "adapter_4",
        "core_iter",
        "core_iter::copied_next",
        &["leaf_pred"],
        b"a4",
        Some(a4_thin),
    );

    let mut leaf_pred_thin = base_thin(300);
    fn_thin_mut(&mut leaf_pred_thin).inline_hint = InlineHint::Hint;
    let leaf_pred = fn_item(
        "leaf_pred",
        "crate_b",
        "crate_b::leaf_pred",
        &[],
        b"lp",
        Some(leaf_pred_thin),
    );

    // Scenario B (transitive `in_loop` propagation across adapter loop -> local closure -> external
    // helper):
    // `finder` (crate_a) -(non-loop)-> `chain_find` (core_iter) -(loop)-> `local_closure` (crate_a,
    //   220 B, non-loop) -> `ext_matcher` (crate_c, 1215 B, > general 256 B, <= in_loop 2048 B).
    // `ext_matcher` also has a second unrelated caller so it cannot qualify via `sole_caller`.
    let mut finder_thin = base_thin(200);
    fn_thin_mut(&mut finder_thin)
        .call_edges
        .push(edge("chain_find", false));
    let mut finder = fn_item(
        "finder",
        "crate_a",
        "crate_a::mod_b::finder",
        &["chain_find"],
        b"fnd",
        Some(finder_thin),
    );
    finder.linkage = Linkage::exported(finder.name.clone());
    let pid_b = stage1_partition_id_for(&finder, &speed_opts);

    let mut chain_find_thin = base_thin(220);
    fn_thin_mut(&mut chain_find_thin)
        .call_edges
        .push(edge("local_closure", true));
    let chain_find = fn_item(
        "chain_find",
        "core_iter",
        "core_iter::chain_find",
        &["local_closure"],
        b"cf",
        Some(chain_find_thin),
    );

    let mut local_closure_thin = base_thin(220);
    fn_thin_mut(&mut local_closure_thin)
        .call_edges
        .push(edge("ext_matcher", false));
    let local_closure = fn_item(
        "local_closure",
        "crate_a",
        "crate_a::mod_b::local_closure",
        &["ext_matcher"],
        b"lc",
        Some(local_closure_thin),
    );

    let ext_matcher = fn_item(
        "ext_matcher",
        "crate_c",
        "crate_c::ext_matcher",
        &[],
        b"em",
        Some(base_thin(1_215)),
    );

    // Cold oversized local bridge (`3000 B > in_loop_max_bytes: 2048 B`) must NOT propagate
    // `in_loop` to `ext_cold_large` (1215 B).
    let mut loop_caller_thin = base_thin(200);
    fn_thin_mut(&mut loop_caller_thin)
        .call_edges
        .push(edge("huge_local_bridge", true));
    let mut loop_caller = fn_item(
        "loop_caller",
        "crate_a",
        "crate_a::mod_c::loop_caller",
        &["huge_local_bridge"],
        b"lcal",
        Some(loop_caller_thin),
    );
    loop_caller.linkage = Linkage::exported(loop_caller.name.clone());
    let pid_c = stage1_partition_id_for(&loop_caller, &speed_opts);

    let mut huge_local_thin = base_thin(3_000);
    fn_thin_mut(&mut huge_local_thin)
        .call_edges
        .push(edge("ext_cold_large", false));
    let huge_local = fn_item(
        "huge_local_bridge",
        "crate_a",
        "crate_a::mod_c::huge_local_bridge",
        &["ext_cold_large"],
        b"hlb",
        Some(huge_local_thin),
    );

    let ext_cold_large = fn_item(
        "ext_cold_large",
        "crate_c",
        "crate_c::ext_cold_large",
        &[],
        b"ecl",
        Some(base_thin(1_215)),
    );

    // Second caller in `crate_d` keeps `ext_matcher`, `ext_cold_large`, and `leaf_pred` non-sole.
    let mut other_thin = base_thin(200);
    fn_thin_mut(&mut other_thin)
        .call_edges
        .push(edge("ext_matcher", false));
    fn_thin_mut(&mut other_thin)
        .call_edges
        .push(edge("ext_cold_large", false));
    fn_thin_mut(&mut other_thin)
        .call_edges
        .push(edge("leaf_pred", false));
    let mut other = fn_item(
        "other_user",
        "crate_d",
        "crate_d::other_user",
        &["ext_matcher", "ext_cold_large", "leaf_pred"],
        b"ou",
        Some(other_thin),
    );
    other.linkage = Linkage::exported(other.name.clone());

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    for item in [
        driver,
        a1,
        a2,
        a3,
        a4,
        leaf_pred,
        finder,
        chain_find,
        local_closure,
        ext_matcher,
        loop_caller,
        huge_local,
        ext_cold_large,
        other,
    ] {
        table.insert(item.name.clone(), item);
    }
    let reach: Vec<JsName> = table.keys().cloned().collect();
    let plan = solve_stage1_with_str_prov_mode(
        &table,
        &reach,
        &Opts::for_profile(Profile::ReleaseSpeed),
        None,
        StrProvenanceMode::Auto,
    );
    let imports_a = &plan.slices[&pid_a].inline_imports;
    let imports_b = &plan.slices[&pid_b].inline_imports;
    let imports_c = &plan.slices[&pid_c].inline_imports;
    assert!(
        imports_a.contains(&JsName::from("adapter_4"))
            && imports_a.contains(&JsName::from("leaf_pred")),
        "5-hop iterator adapter chain must import adapter_4 and leaf_pred into crate_a: {imports_a:?}"
    );
    assert!(
        imports_b.contains(&JsName::from("ext_matcher")),
        "in_loop must propagate through core adapter loop and compact local closure to ext_matcher (1215 B): {imports_b:?}"
    );
    assert!(
        !imports_c.contains(&JsName::from("ext_cold_large")),
        "oversized local bridge (> in_loop_max_bytes) must NOT propagate in_loop to cold 1215 B callees: {imports_c:?}"
    );
}

#[test]
fn all_release_profiles_coalesce_crate_cgus_into_bucket_zero() {
    let opts_fast = Opts::for_profile(Profile::ReleaseFast);
    let opts_speed = Opts::for_profile(Profile::ReleaseSpeed);
    let opts_size = Opts::for_profile(Profile::ReleaseSize);

    let items: Vec<LinkItem> = (0..64)
        .map(|i| {
            let name = format!("leaf_fn_{i}$h{i:x}");
            fn_item(
                &name,
                "leaf_crate",
                &format!("leaf_crate::mod_{}::f{i}", i % 4),
                &[],
                name.as_bytes(),
                Some(base_thin(64)),
            )
        })
        .collect();

    // `ReleaseFast`, `ReleaseSpeed`, and `ReleaseSize` all coalesce items of `leaf_crate` into
    // bucket 0 (`CrateCoalesced`).
    for item in &items {
        let pid_fast = stage1_partition_id_for(item, &opts_fast);
        let pid_speed = stage1_partition_id_for(item, &opts_speed);
        let pid_size = stage1_partition_id_for(item, &opts_size);
        assert_eq!(pid_fast.crate_name, "leaf_crate");
        assert_eq!(pid_fast.bucket, 0);
        assert_eq!(pid_speed.bucket, 0);
        assert_eq!(pid_size.bucket, 0);
    }
}

fn make_plain_i32_obj(crate_name: &str, sym_name: &str, ret_val: u128) -> Vec<u8> {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::semantic::{
        Constant, LocalId, Operand, OperandKind, Place, Rvalue, Statement, StatementKind,
    };
    use mires_object::jir::types::IntWidth;

    const USIZE: TypeId = TypeId(2);
    let mut interns = Interns::new();
    interns.intern_type(stage1_int_desc(USIZE, false, IntWidth::W32));
    let debug_path = format!("{crate_name}::ops::{sym_name}");
    let path = interns.intern_str(&debug_path);
    let body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 91,
                local_hash: 1,
            },
            instantiation: 1,
        },
        locals: IndexVec::from(vec![Local {
            role: LocalRole::Return,
            ty: USIZE,
        }]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![Statement {
                kind: StatementKind::Assign {
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: USIZE,
                    },
                    value: Rvalue::Use(Operand {
                        kind: OperandKind::Constant(Constant::Scalar {
                            bits: ret_val,
                            width: IntWidth::W32,
                        }),
                        ty: USIZE,
                    }),
                },
            }],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: Vec::new(),
            result: USIZE,
            abi: AbiSignature::default(),
        },
    });
    let origins = make_stage1_origins(path, &body);
    let sym = JsName::new(sym_name.to_owned());
    let js_item = JsItem::new_jir(
        sym.clone(),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::exported(sym),
        debug_path,
        JsItemPayload::encoded(JirItem { body, origins }),
    );
    write_object(
        &[js_item],
        crate_name,
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    )
}

fn make_str_expose_obj(crate_name: &str, sym_name: &str) -> Vec<u8> {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::semantic::{
        CastKind, LocalId, Operand, OperandKind, Place, Rvalue, Statement, StatementKind,
    };
    use mires_object::jir::types::{
        IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };

    const U8: TypeId = TypeId(1);
    const USIZE: TypeId = TypeId(2);
    const PTR_U8: TypeId = TypeId(3);
    const STR: TypeId = TypeId(4);
    const REF_STR: TypeId = TypeId(5);

    let mut interns = Interns::new();
    interns.intern_type(stage1_int_desc(U8, false, IntWidth::W8));
    interns.intern_type(stage1_int_desc(USIZE, false, IntWidth::W32));
    interns.intern_type(stage1_raw_ptr_desc(PTR_U8, U8, PointerForm::Slot));
    interns.intern_type(TypeDescriptor {
        id: STR,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: JsFacts {
            byte_element: true,
            ..JsFacts::plain(STR)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: REF_STR,
        name: None,
        kind: TypeKind::Reference {
            pointee: STR,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Str),
            ..JsFacts::plain(REF_STR)
        },
    });
    let debug_path = format!("{crate_name}::ops::{sym_name}");
    let path = interns.intern_str(&debug_path);
    let body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 92,
                local_hash: 1,
            },
            instantiation: 1,
        },
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: USIZE,
            },
            Local {
                role: LocalRole::Argument,
                ty: REF_STR,
            },
            Local {
                role: LocalRole::Temporary,
                ty: PTR_U8,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: PTR_U8,
                        },
                        value: Rvalue::Cast {
                            kind: CastKind::PtrToPtr,
                            value: Operand {
                                kind: OperandKind::Copy(Place {
                                    local: LocalId(1),
                                    projection: Vec::new(),
                                    ty: REF_STR,
                                }),
                                ty: REF_STR,
                            },
                            result: PTR_U8,
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: USIZE,
                        },
                        value: Rvalue::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            value: Operand {
                                kind: OperandKind::Copy(Place {
                                    local: LocalId(2),
                                    projection: Vec::new(),
                                    ty: PTR_U8,
                                }),
                                ty: PTR_U8,
                            },
                            result: USIZE,
                        },
                    },
                },
            ],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![REF_STR],
            result: USIZE,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    });
    let origins = make_stage1_origins(path, &body);
    let sym = JsName::new(sym_name.to_owned());
    let js_item = JsItem::new_jir(
        sym.clone(),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::exported(sym),
        debug_path,
        JsItemPayload::encoded(JirItem { body, origins }),
    );
    write_object(
        &[js_item],
        crate_name,
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    )
}

fn make_fat_decoupled_obj(crate_name: &str, sym_name: &str) -> Vec<u8> {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::semantic::{
        BinaryOp, CastKind, LocalId, Operand, OperandKind, Place, Rvalue, Statement, StatementKind,
    };
    use mires_object::jir::types::{
        IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };

    const U8: TypeId = TypeId(1);
    const USIZE: TypeId = TypeId(2);
    const PTR_U8: TypeId = TypeId(3);
    const STR: TypeId = TypeId(4);
    const REF_STR: TypeId = TypeId(5);
    const SLICE_U8: TypeId = TypeId(6);
    const REF_SLICE_U8: TypeId = TypeId(7);

    let mut interns = Interns::new();
    interns.intern_type(stage1_int_desc(U8, false, IntWidth::W8));
    interns.intern_type(stage1_int_desc(USIZE, false, IntWidth::W32));
    interns.intern_type(stage1_raw_ptr_desc(PTR_U8, U8, PointerForm::Slot));
    interns.intern_type(TypeDescriptor {
        id: STR,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: JsFacts {
            byte_element: true,
            ..JsFacts::plain(STR)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: REF_STR,
        name: None,
        kind: TypeKind::Reference {
            pointee: STR,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Str),
            ..JsFacts::plain(REF_STR)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: SLICE_U8,
        name: None,
        kind: TypeKind::Slice(U8),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: JsFacts {
            byte_element: true,
            ..JsFacts::plain(SLICE_U8)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: REF_SLICE_U8,
        name: None,
        kind: TypeKind::Reference {
            pointee: SLICE_U8,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::FatSlice),
            ..JsFacts::plain(REF_SLICE_U8)
        },
    });
    let debug_path = format!("{crate_name}::span::{sym_name}");
    let path = interns.intern_str(&debug_path);
    let cp = |local: u32, ty: TypeId| Operand {
        kind: OperandKind::Copy(Place {
            local: LocalId(local),
            projection: Vec::new(),
            ty,
        }),
        ty,
    };
    let pl = |local: u32, ty: TypeId| Place {
        local: LocalId(local),
        projection: Vec::new(),
        ty,
    };
    let body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 93,
                local_hash: 1,
            },
            instantiation: 1,
        },
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: USIZE,
            },
            Local {
                role: LocalRole::Argument,
                ty: REF_STR,
            },
            Local {
                role: LocalRole::Argument,
                ty: REF_STR,
            },
            Local {
                role: LocalRole::Temporary,
                ty: REF_SLICE_U8,
            },
            Local {
                role: LocalRole::Temporary,
                ty: REF_SLICE_U8,
            },
            Local {
                role: LocalRole::Temporary,
                ty: PTR_U8,
            },
            Local {
                role: LocalRole::Temporary,
                ty: PTR_U8,
            },
            Local {
                role: LocalRole::Temporary,
                ty: USIZE,
            },
            Local {
                role: LocalRole::Temporary,
                ty: USIZE,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: vec![
                Statement {
                    kind: StatementKind::Assign {
                        destination: pl(3, REF_SLICE_U8),
                        value: Rvalue::Cast {
                            kind: CastKind::Transmute,
                            value: cp(1, REF_STR),
                            result: REF_SLICE_U8,
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: pl(4, REF_SLICE_U8),
                        value: Rvalue::Cast {
                            kind: CastKind::Transmute,
                            value: cp(2, REF_STR),
                            result: REF_SLICE_U8,
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: pl(5, PTR_U8),
                        value: Rvalue::Cast {
                            kind: CastKind::PtrToPtr,
                            value: cp(3, REF_SLICE_U8),
                            result: PTR_U8,
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: pl(6, PTR_U8),
                        value: Rvalue::Cast {
                            kind: CastKind::PtrToPtr,
                            value: cp(4, REF_SLICE_U8),
                            result: PTR_U8,
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: pl(7, USIZE),
                        value: Rvalue::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            value: cp(5, PTR_U8),
                            result: USIZE,
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: pl(8, USIZE),
                        value: Rvalue::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            value: cp(6, PTR_U8),
                            result: USIZE,
                        },
                    },
                },
                Statement {
                    kind: StatementKind::Assign {
                        destination: pl(0, USIZE),
                        value: Rvalue::Binary {
                            op: BinaryOp::Sub,
                            left: cp(8, USIZE),
                            right: cp(7, USIZE),
                        },
                    },
                },
            ],
            terminator: Terminator::Return,
        }]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![REF_STR, REF_STR],
            result: USIZE,
            abi: AbiSignature {
                parameters: 2,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
        },
    });
    let origins = make_stage1_origins(path, &body);
    let sym = JsName::new(sym_name.to_owned());
    let js_item = JsItem::new_jir(
        sym.clone(),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::exported(sym),
        debug_path,
        JsItemPayload::encoded(JirItem { body, origins }),
    );
    write_object(
        &[js_item],
        crate_name,
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    )
}

#[test]
fn narrow_key_excludes_program_b1_key_while_full_key_tracks_it() {
    use mires_object::item::AllocatorProvider;

    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let dcx = Sink::new();
    let cgu = CguPartitionMap::default();
    let runner = CountingStrProvLowerer::new();

    // Two independent crates where `crate_a` has a `NativeString` / `WholeProgramB1` candidate
    // (`relative_offset` -> `FatDecoupled`, which activates `WholeProgramB1` with `program_b1_key`).
    let a_bytes = make_fat_decoupled_obj("crate_a", "entry_a");
    let b_v1 = make_plain_i32_obj("crate_b", "entry_b", 10);
    let b_v2 = make_plain_i32_obj("crate_b", "entry_b", 99);

    let (mut t1, r1) = load_lazy_table(&[&a_bytes, &b_v1]);
    for item in t1.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let p1 = solve_stage1_full_for_test(
        &mut t1,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r1,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: None,
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(
        p1.b1_plan.is_whole_program(),
        "ReleaseSpeed with FatDecoupled must activate WholeProgramB1 (non-None program_b1_key)"
    );

    let (mut t2, r2) = load_lazy_table(&[&a_bytes, &b_v2]);
    for item in t2.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let p2 = solve_stage1_full_for_test(
        &mut t2,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r2,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: None,
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );

    let pid_a = PartitionId {
        crate_name: "crate_a".to_owned(),
        bucket: 0,
    };
    let pid_b = PartitionId {
        crate_name: "crate_b".to_owned(),
        bucket: 0,
    };
    assert_eq!(
        p1.slices[&pid_a].narrow_key, p2.slices[&pid_a].narrow_key,
        "editing unrelated `crate_b` must keep `crate_a`'s narrow_key bit-identical"
    );
    assert_ne!(
        p1.slices[&pid_a].full_key, p2.slices[&pid_a].full_key,
        "editing `crate_b` in WholeProgramB1 must update `crate_a`'s full_key via program_b1_key"
    );
    assert_ne!(
        p1.slices[&pid_b].narrow_key, p2.slices[&pid_b].narrow_key,
        "editing `crate_b`'s own body must invalidate its narrow_key"
    );
}

#[test]
fn hot_deep_hop_adapter_chain_never_starved_by_cold_hop0_imports_above_cap() {
    let edge = |callee: &str, in_loop: bool| ThinCallEdge {
        callee: JsName::from(callee),
        in_loop,
        const_arg_mask: 0,
        call_count: 1,
    };

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut root_thin = base_thin(300);
    let mut root_refs: BTreeSet<JsName> = BTreeSet::new();

    // Saturate hop-0 with 2,500 cold non-loop imports (> SPEED max_imports_per_partition = 2,048).
    for i in 0..2_500u32 {
        let cname = format!("cold_hop0_{i:04}");
        root_refs.insert(JsName::from(cname.as_str()));
        fn_thin_mut(&mut root_thin)
            .call_edges
            .push(edge(&cname, false));
        let mut c_thin = base_thin(240);
        fn_thin_mut(&mut c_thin).inline_hint = InlineHint::None;
        let item = fn_item(
            &cname,
            "crate_cold",
            &format!("crate_cold::m::{cname}"),
            &[],
            cname.as_bytes(),
            Some(c_thin),
        );
        table.insert(item.name.clone(), item);
    }

    // Multi-hop adapter chain starting non-loop from `root` in `crate_a`:
    // `root` -> `iter_find` (core) -> `chain_try_fold` (core) -> `rev_try_fold` (core, loop)
    //   -> `find_check` (core) -> `local_closure_1` (crate_a) -> `local_closure_0` (crate_a)
    //   -> `ext_is_match` (crate_c, 1215 B) + `ext_slice_get` (core, 120 B).
    // Plus `run_end` (crate_a, loop) -> `local_pred` (crate_a) -> `range_contains` (core, 757 B)
    //   -> `impl_64_le` (core, 72 B).
    root_refs.insert(JsName::from("iter_find"));
    root_refs.insert(JsName::from("local_pred"));
    fn_thin_mut(&mut root_thin)
        .call_edges
        .push(edge("iter_find", false));
    fn_thin_mut(&mut root_thin)
        .call_edges
        .push(edge("local_pred", true));
    let mut root = fn_item(
        "root",
        "crate_a",
        "crate_a::mod_a::root",
        &[],
        b"root",
        Some(root_thin),
    );
    let speed_opts = Opts::for_profile(Profile::ReleaseSpeed);
    root.refs = root_refs;
    root.linkage = Linkage::exported(root.name.clone());
    let pid_a = stage1_partition_id_for(&root, &speed_opts);
    table.insert(root.name.clone(), root);

    let mut mk_fn = |name: &str,
                     krate: &str,
                     path: &str,
                     bytes: u32,
                     hint: InlineHint,
                     edges: &[(&str, bool)]| {
        let mut thin = base_thin(bytes);
        fn_thin_mut(&mut thin).inline_hint = hint;
        let refs: Vec<&str> = edges.iter().map(|&(c, _)| c).collect();
        for &(c, in_loop) in edges {
            fn_thin_mut(&mut thin).call_edges.push(edge(c, in_loop));
        }
        let item = fn_item(name, krate, path, &refs, name.as_bytes(), Some(thin));
        table.insert(item.name.clone(), item);
    };

    mk_fn(
        "iter_find",
        "core_iter",
        "core_iter::iter_find",
        220,
        InlineHint::Hint,
        &[("chain_try_fold", false)],
    );
    mk_fn(
        "chain_try_fold",
        "core_iter",
        "core_iter::chain_try_fold",
        240,
        InlineHint::Hint,
        &[("rev_try_fold", false)],
    );
    mk_fn(
        "rev_try_fold",
        "core_iter",
        "core_iter::rev_try_fold",
        260,
        InlineHint::Hint,
        &[("find_check", true)],
    );
    mk_fn(
        "find_check",
        "core_iter",
        "core_iter::find_check",
        180,
        InlineHint::Hint,
        &[("local_closure_1", false)],
    );
    mk_fn(
        "local_closure_1",
        "crate_a",
        "crate_a::mod_a::local_closure_1",
        180,
        InlineHint::None,
        &[("local_closure_0", false), ("ext_is_match", false)],
    );
    mk_fn(
        "local_closure_0",
        "crate_a",
        "crate_a::mod_a::local_closure_0",
        160,
        InlineHint::None,
        &[("ext_slice_get", false)],
    );
    mk_fn(
        "ext_is_match",
        "crate_c",
        "crate_c::ext_is_match",
        1_215,
        InlineHint::None,
        &[],
    );
    mk_fn(
        "ext_slice_get",
        "core_iter",
        "core_iter::ext_slice_get",
        120,
        InlineHint::Hint,
        &[],
    );
    mk_fn(
        "local_pred",
        "crate_a",
        "crate_a::mod_a::local_pred",
        160,
        InlineHint::None,
        &[("range_contains", false)],
    );
    mk_fn(
        "range_contains",
        "core_ops",
        "core_ops::range_contains",
        757,
        InlineHint::Hint,
        &[("impl_64_le", false)],
    );
    mk_fn(
        "impl_64_le",
        "core_cmp",
        "core_cmp::impl_64_le",
        72,
        InlineHint::Hint,
        &[],
    );

    // Second caller keeps all chain targets non-sole.
    let mut other_thin = base_thin(200);
    for callee in [
        "iter_find",
        "chain_try_fold",
        "rev_try_fold",
        "find_check",
        "ext_is_match",
        "ext_slice_get",
        "range_contains",
        "impl_64_le",
    ] {
        fn_thin_mut(&mut other_thin)
            .call_edges
            .push(edge(callee, false));
    }
    let mut other = fn_item(
        "other_caller",
        "crate_d",
        "crate_d::other",
        &[
            "iter_find",
            "chain_try_fold",
            "rev_try_fold",
            "find_check",
            "ext_is_match",
            "ext_slice_get",
            "range_contains",
            "impl_64_le",
        ],
        b"other",
        Some(other_thin),
    );
    other.linkage = Linkage::exported(other.name.clone());
    table.insert(other.name.clone(), other);

    let reach: Vec<JsName> = table.keys().cloned().collect();
    let plan = solve_stage1_with_str_prov_mode(
        &table,
        &reach,
        &Opts::for_profile(Profile::ReleaseSpeed),
        None,
        StrProvenanceMode::Auto,
    );
    let imports = &plan.slices[&pid_a].inline_imports;
    assert_eq!(
        imports.len(),
        ImportThresholds::SPEED.max_imports_per_partition,
        "partition must remain strictly bounded by SPEED max_imports_per_partition"
    );
    for required in [
        "iter_find",
        "chain_try_fold",
        "rev_try_fold",
        "find_check",
        "ext_is_match",
        "ext_slice_get",
        "range_contains",
        "impl_64_le",
    ] {
        assert!(
            imports.contains(&JsName::from(required)),
            "hot chain member `{required}` was starved by cold hop-0 imports"
        );
    }
}

#[test]
fn deep_hop_sole_caller_with_cleanup_preserved_in_release_speed_and_bounded() {
    let edge = |callee: &str| ThinCallEdge {
        callee: JsName::from(callee),
        in_loop: false,
        const_arg_mask: 0,
        call_count: 1,
    };

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let speed_opts = Opts::for_profile(Profile::ReleaseSpeed);
    let size_opts = Opts::for_profile(Profile::ReleaseSize);
    let fast_opts = Opts::for_profile(Profile::ReleaseFast);
    let mut mk_fn =
        |name: &str, krate: &str, path: &str, bytes: u32, flags: ThinFlags, callees: &[&str]| {
            let mut thin = base_thin(bytes);
            thin.flags = flags;
            for &c in callees {
                fn_thin_mut(&mut thin).call_edges.push(edge(c));
            }
            let item = fn_item(name, krate, path, callees, name.as_bytes(), Some(thin));
            let pid = stage1_partition_id_for(&item, &speed_opts);
            table.insert(item.name.clone(), item);
            pid
        };

    // 4-hop (`deep_hop`) globally unique sole-caller chain from `first_dom` (`crate_a`) to:
    //  1) `fuse_try_fold` (1_243 B, HAS_CLEANUP, sole caller) -> MUST import in ReleaseSpeed!
    //  2) `fuse_oversized` (2_100 B > 2_048, HAS_CLEANUP, sole caller) -> MUST NOT import!
    //  3) `fuse_shared` (1_243 B, HAS_CLEANUP, 2 callers) -> MUST NOT import!
    let pid_a = mk_fn(
        "first_dom",
        "crate_a",
        "crate_a::dom::first_dom",
        400,
        ThinFlags::empty(),
        &["step1"],
    );

    mk_fn(
        "step1",
        "core_iter",
        "core_iter::step1",
        220,
        ThinFlags::empty(),
        &["step2"],
    );
    mk_fn(
        "step2",
        "core_iter",
        "core_iter::step2",
        220,
        ThinFlags::empty(),
        &["step3"],
    );
    mk_fn(
        "step3",
        "core_iter",
        "core_iter::step3",
        220,
        ThinFlags::empty(),
        &["fuse_try_fold", "fuse_oversized", "fuse_shared"],
    );
    mk_fn(
        "fuse_try_fold",
        "core_iter",
        "core_iter::fuse_try_fold",
        1_243,
        ThinFlags::HAS_CLEANUP,
        &[],
    );
    mk_fn(
        "fuse_oversized",
        "core_iter",
        "core_iter::fuse_oversized",
        2_100,
        ThinFlags::HAS_CLEANUP,
        &[],
    );
    mk_fn(
        "fuse_shared",
        "core_iter",
        "core_iter::fuse_shared",
        1_243,
        ThinFlags::HAS_CLEANUP,
        &[],
    );

    // Second caller keeps `fuse_shared` non-sole.
    mk_fn(
        "other_user",
        "crate_b",
        "crate_b::other_user",
        200,
        ThinFlags::empty(),
        &["fuse_shared"],
    );
    table
        .get_mut(&JsName::from("first_dom"))
        .expect("root")
        .linkage = Linkage::exported(JsName::from("first_dom"));
    table
        .get_mut(&JsName::from("other_user"))
        .expect("other")
        .linkage = Linkage::exported(JsName::from("other_user"));

    let reach: Vec<JsName> = table.keys().cloned().collect();

    // ReleaseSpeed: imports `fuse_try_fold` and records its transitive sole caller as `first_dom`;
    // rejects oversized (> 2_048) and non-sole `HAS_CLEANUP` deep-hop callees.
    let speed_plan = solve_stage1_with_str_prov_mode(
        &table,
        &reach,
        &Opts::for_profile(Profile::ReleaseSpeed),
        None,
        StrProvenanceMode::Auto,
    );
    let speed_slice = &speed_plan.slices[&pid_a];
    assert!(
        speed_slice
            .inline_imports
            .contains(&JsName::from("fuse_try_fold")),
        "ReleaseSpeed must preserve deep_hop HAS_CLEANUP sole-caller import (1_243 B <= 2_048 B): {:?}",
        speed_slice.inline_imports
    );
    assert_eq!(
        speed_slice
            .imported_sole_callers
            .get(&JsName::from("fuse_try_fold")),
        Some(&JsName::from("first_dom")),
        "deep_hop sole-caller ownership must trace back to first_dom"
    );
    assert!(
        !speed_slice
            .inline_imports
            .contains(&JsName::from("fuse_oversized")),
        "oversized (> 2_048 B) deep_hop HAS_CLEANUP sole-caller must fail closed"
    );
    assert!(
        !speed_slice
            .inline_imports
            .contains(&JsName::from("fuse_shared")),
        "non-sole deep_hop HAS_CLEANUP callee must fail closed"
    );

    // ReleaseSize (`SIZE`, 2_048 B cleanup sole-caller cap): admits 1_243 B `fuse_try_fold`
    // while still failing closed on oversized (> 2_048 B) and non-sole deep-hop callees.
    let size_plan =
        solve_stage1_with_str_prov_mode(&table, &reach, &size_opts, None, StrProvenanceMode::Auto);
    let pid_a_size = stage1_partition_id_for(&table[&JsName::from("first_dom")], &size_opts);
    let size_slice = &size_plan.slices[&pid_a_size];
    assert!(
        size_slice
            .inline_imports
            .contains(&JsName::from("fuse_try_fold")),
        "ReleaseSize must import 1_243 B deep_hop HAS_CLEANUP sole-caller"
    );
    assert!(
        !size_slice
            .inline_imports
            .contains(&JsName::from("fuse_oversized")),
        "ReleaseSize must fail closed on oversized (> 2_048 B) deep_hop HAS_CLEANUP sole-caller"
    );
    assert!(
        !size_slice
            .inline_imports
            .contains(&JsName::from("fuse_shared")),
        "ReleaseSize must fail closed on non-sole deep_hop HAS_CLEANUP callee"
    );

    // ReleaseFast (`COMPACT`, 128 B cap): must NOT import 1_243 B HAS_CLEANUP deep-hop callee.
    let fast_plan =
        solve_stage1_with_str_prov_mode(&table, &reach, &fast_opts, None, StrProvenanceMode::Auto);
    let pid_a_fast = stage1_partition_id_for(&table[&JsName::from("first_dom")], &fast_opts);
    assert!(
        !fast_plan.slices[&pid_a_fast]
            .inline_imports
            .contains(&JsName::from("fuse_try_fold")),
        "ReleaseFast must fail closed on 1_243 B deep_hop HAS_CLEANUP callee"
    );
}

#[test]
fn exact_fat_observed_witness_short_circuits_small_optimized_builds_without_degrading_fat_decoupled(
) {
    use mires_object::item::AllocatorProvider;

    let cache_dir = temp_cache_dir("exact_fat_obs_witness");
    let cache = PartitionCache::new(cache_dir.clone());
    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let dcx = Sink::new();
    let cgu = CguPartitionMap::default();

    // Part A: `FatObserved` program (`<= MAX_FULL_STRPROV_ITEMS`, optimized `ReleaseSpeed`).
    let leak_bytes = make_str_expose_obj("crate_leak", "leak_str_addr");
    let other_v1 = make_plain_i32_obj("crate_other", "other_fn", 1);
    let other_v2 = make_plain_i32_obj("crate_other", "other_fn", 2);

    let (mut t1, r1) = load_lazy_table(&[&leak_bytes, &other_v1]);
    for item in t1.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let cold_runner = CountingStrProvLowerer::new();
    let cold_plan = solve_stage1_full_for_test(
        &mut t1,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r1,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &cold_runner,
    );
    assert_eq!(cold_plan.str_prov, StrProvState::FatObserved);
    assert_eq!(cold_runner.counts(), (0, 1));

    // Edit unrelated `crate_other` at DEFAULT `MAX_FULL_STRPROV_ITEMS` (small program!):
    // exact `FatObserved` witness short-circuits Stage 1b with (0, 0) runner calls and zero
    // body decode of `leak_str_addr`!
    let (mut t2, r2) = load_lazy_table(&[&leak_bytes, &other_v2]);
    for item in t2.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let edit_runner = CountingStrProvLowerer::new();
    let edit_plan = solve_stage1_full_for_test(
        &mut t2,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r2,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &edit_runner,
    );
    assert_eq!(edit_plan.str_prov, StrProvState::FatObserved);
    assert_eq!(
        edit_runner.counts(),
        (0, 0),
        "exact FatObserved witness must short-circuit small optimized builds without running analysis"
    );
    assert!(
        t2["leak_str_addr"].jir.body().is_none(),
        "witness partition must stay undecoded on unrelated edit"
    );

    // Part B: `FatDecoupled` program must NOT record a `FatObserved` witness and must NEVER
    // downgrade to `FatObserved` after an unrelated crate edit!
    let dec_cache_dir = temp_cache_dir("exact_fat_dec_protected");
    let dec_cache = PartitionCache::new(dec_cache_dir.clone());
    let dec_bytes = make_fat_decoupled_obj("crate_dec", "rel_offset");

    let (mut d1, dr1) = load_lazy_table(&[&dec_bytes, &other_v1]);
    for item in d1.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let dec_cold_runner = CountingStrProvLowerer::new();
    let dec_cold = solve_stage1_full_for_test(
        &mut d1,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &dr1,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&dec_cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &dec_cold_runner,
    );
    assert_eq!(dec_cold.str_prov, StrProvState::FatDecoupled);
    assert!(dec_cold.heap.native_string_enabled());

    let (mut d2, dr2) = load_lazy_table(&[&dec_bytes, &other_v2]);
    for item in d2.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let dec_edit_runner = CountingStrProvLowerer::new();
    let dec_edit = solve_stage1_full_for_test(
        &mut d2,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &dr2,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&dec_cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &dec_edit_runner,
    );
    assert_eq!(
        dec_edit.str_prov,
        StrProvState::FatDecoupled,
        "FatDecoupled program must never be downgraded to FatObserved by an imprecise witness"
    );
    assert!(dec_edit.heap.native_string_enabled());

    std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
    std::fs::remove_dir_all(&dec_cache_dir).expect("clean temp cache dir");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "constructs 3-crate lazy JIR fixture verifying cold/warm ptr_world parity and filtered import key stability"
)]
fn stage1_warm_heap_probe_hydrates_undecoded_fn_ptr_target_and_filters_unimported_siblings() {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{
        write_object, AllocatorProvider, JirItem, JsItem, JsItemPayload, ObjectIdentity,
    };
    use mires_object::jir::semantic::{
        Call, CallSemantic, Callee, CastKind, Constant, DirectItemRef, LocalId, Operand,
        OperandKind, Place, Rvalue, Statement, StatementKind, Unwind,
    };
    use mires_object::jir::types::{
        IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm, SigAbi, SigDescriptor,
        TypeDescriptor, TypeKind,
    };

    const U32: TypeId = TypeId(1);
    const FN_DEF_TARGET: TypeId = TypeId(2);
    const FN_PTR_U32: TypeId = TypeId(3);

    let target_item_id = ItemId {
        definition: DefinitionId {
            crate_id: 71,
            local_hash: 1,
        },
        instantiation: 1,
    };
    let untouched_item_id = ItemId {
        definition: DefinitionId {
            crate_id: 72,
            local_hash: 2,
        },
        instantiation: 1,
    };

    // Crate 1 (`crate_target`): defines `coerced_target(u32) -> u32`.
    let target_bytes = {
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(U32, false, IntWidth::W32));
        let path = interns.intern_str("crate_target::coerced_target");
        let body = Body::Function(FnBody {
            item: target_item_id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: U32,
                            }),
                            ty: U32,
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
        });
        let origins = make_stage1_origins(path, &body);
        let sym = JsName::new("coerced_target".to_owned());
        let js_item = JsItem::new_jir(
            sym,
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_target::coerced_target".to_owned(),
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_target",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    // Under `CrateCoalesced`, `caller_fn` and `untouched_helper_0` in `crate_mid` share the
    // exact same partition (`bucket: 0`), exercising un-imported sibling filtering inside one
    // shared `imp_part`.
    let helper_sym_name = "untouched_helper_0".to_owned();

    // Crate 2 (`crate_mid`): holds TWO sibling functions in the same bucket:
    // - `caller_fn` (edited v1 -> v2) coerces `coerced_target` in `crate_target` to a `FnPtr`.
    // - `helper_sym_name` (never edited) is the sole function imported by `crate_consumer`.
    let make_mid_obj = |ret_val: u128| {
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(U32, false, IntWidth::W32));
        let target_sym = interns.intern_str("coerced_target");
        let sig_u32 = interns.intern_sig(SigDescriptor {
            inputs: vec![U32],
            output: U32,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.intern_type(TypeDescriptor {
            id: FN_DEF_TARGET,
            name: None,
            kind: TypeKind::FnDef {
                def: target_item_id.definition,
                sig: sig_u32,
                instance: Some(DirectItemRef {
                    item: target_item_id,
                    link_name: target_sym,
                }),
            },
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).expect("non-zero")),
            js: JsFacts::plain(FN_DEF_TARGET),
        });
        interns.intern_type(TypeDescriptor {
            id: FN_PTR_U32,
            name: None,
            kind: TypeKind::FnPtr { sig: sig_u32 },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(FN_PTR_U32)
            },
        });

        let caller_path = interns.intern_str("crate_mid::caller_fn");
        let caller_body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 72,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: FN_PTR_U32,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(1),
                                projection: Vec::new(),
                                ty: FN_PTR_U32,
                            },
                            value: Rvalue::Cast {
                                kind: CastKind::PointerCoercion,
                                value: Operand {
                                    kind: OperandKind::Constant(Constant::ZeroSized),
                                    ty: FN_DEF_TARGET,
                                },
                                result: FN_PTR_U32,
                            },
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: ret_val,
                                    width: IntWidth::W32,
                                }),
                                ty: U32,
                            }),
                        },
                    },
                ],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: U32,
                abi: AbiSignature::default(),
            },
        });
        let caller_origins = make_stage1_origins(caller_path, &caller_body);
        let caller_sym = JsName::new("caller_fn".to_owned());
        let caller_item = JsItem::new_jir(
            caller_sym.clone(),
            ItemKind::Fn,
            BTreeSet::from([JsName::new("coerced_target".to_owned())]),
            Vec::new(),
            Linkage::exported(caller_sym),
            "crate_mid::caller_fn".to_owned(),
            JsItemPayload::encoded(JirItem {
                body: caller_body,
                origins: caller_origins,
            }),
        );

        let helper_debug = format!("crate_mid::{helper_sym_name}");
        let helper_path = interns.intern_str(&helper_debug);
        let helper_body = Body::Function(FnBody {
            item: untouched_item_id,
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: U32,
            }]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Constant(Constant::Scalar {
                                bits: 42,
                                width: IntWidth::W32,
                            }),
                            ty: U32,
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: U32,
                abi: AbiSignature::default(),
            },
        });
        let helper_origins = make_stage1_origins(helper_path, &helper_body);
        let helper_sym = JsName::new(helper_sym_name.clone());
        let helper_item = JsItem::new_jir(
            helper_sym,
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            helper_debug,
            JsItemPayload::encoded(JirItem {
                body: helper_body,
                origins: helper_origins,
            }),
        );

        write_object(
            &[caller_item, helper_item],
            "crate_mid",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    // Crate 3 (`crate_consumer`): calls ONLY `helper_sym_name` in `crate_mid`.
    let consumer_bytes = {
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(U32, false, IntWidth::W32));
        let helper_sym = interns.intern_str(&helper_sym_name);
        let path = interns.intern_str("crate_consumer::consumer_entry");
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 73,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: U32,
            }]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: untouched_item_id,
                            link_name: helper_sym,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: Vec::new(),
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(mires_object::jir::semantic::BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: mires_object::jir::origin::CallerLocation::None,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: U32,
                abi: AbiSignature::default(),
            },
        });
        let origins = make_stage1_origins(path, &body);
        let sym = JsName::new("consumer_entry".to_owned());
        let js_item = JsItem::new_jir(
            sym.clone(),
            ItemKind::Fn,
            BTreeSet::from([JsName::new(helper_sym_name.clone())]),
            Vec::new(),
            Linkage::exported(sym),
            "crate_consumer::consumer_entry".to_owned(),
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_consumer",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let mid_v1 = make_mid_obj(10);
    let mid_v2 = make_mid_obj(99);
    let cache_dir = temp_cache_dir("warm_fnptr_parity");
    let cache = PartitionCache::new(cache_dir.clone());
    let opts = Opts::for_profile(Profile::ReleaseFast);
    let cgu = CguPartitionMap::default();
    let dcx = Sink::new();
    let runner = CountingStrProvLowerer::new();

    // 1. Cold v1 populates `repr`/`heap`/`ecast` caches for all 3 crates.
    let (mut t_cold_v1, r_cold_v1) = load_lazy_table(&[&target_bytes, &mid_v1, &consumer_bytes]);
    for item in t_cold_v1.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let cold_v1 = solve_stage1_full_for_test(
        &mut t_cold_v1,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r_cold_v1,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );

    // 2. Warm v2: `crate_target` and `crate_consumer` HIT Stage 1 caches (`LinkJir::Encoded`);
    //    `crate_mid` MISSES and MUST hydrate `coerced_target` before `scan_partition_heap_facts`.
    let (mut t_warm_v2, r_warm_v2) = load_lazy_table(&[&target_bytes, &mid_v2, &consumer_bytes]);
    for item in t_warm_v2.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let warm_v2 = solve_stage1_full_for_test(
        &mut t_warm_v2,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r_warm_v2,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );

    // 3. Fresh Cold v2 (no cache): all 3 crates fully decoded.
    let (mut t_cold_v2, r_cold_v2) = load_lazy_table(&[&target_bytes, &mid_v2, &consumer_bytes]);
    for item in t_cold_v2.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let cold_v2 = solve_stage1_full_for_test(
        &mut t_cold_v2,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r_cold_v2,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: None,
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );

    let pid_mid = cold_v1
        .partitions
        .iter()
        .find_map(|(pid, items)| {
            items
                .iter()
                .any(|n| n.as_str() == "caller_fn")
                .then(|| pid.clone())
        })
        .expect("caller_fn partition must exist");
    let pid_consumer = cold_v1
        .partitions
        .iter()
        .find_map(|(pid, items)| {
            items
                .iter()
                .any(|n| n.as_str() == "consumer_entry")
                .then(|| pid.clone())
        })
        .expect("consumer_entry partition must exist");
    assert!(
        cold_v1.partitions[&pid_mid]
            .iter()
            .any(|n| n.as_str() == helper_sym_name.as_str()),
        "caller_fn and untouched_helper must share the same crate_mid partition"
    );
    assert_eq!(
        warm_v2.slices[&pid_mid].full_key, cold_v2.slices[&pid_mid].full_key,
        "warm Stage 1c must hydrate undecoded external fn-ptr targets to match cold full_key bit-for-bit"
    );
    assert_eq!(
        warm_v2.slices[&pid_consumer].full_key, cold_v2.slices[&pid_consumer].full_key,
        "warm and cold consumer full_key must be bit-identical"
    );
    assert_eq!(
        warm_v2.slices[&pid_consumer].full_key, cold_v1.slices[&pid_consumer].full_key,
        "editing an un-imported sibling function in crate_mid must NOT invalidate crate_consumer's full_key"
    );

    std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
}

#[test]
fn stage1_strprov_ram_snapshot_verifies_leaf_edit_and_fails_closed_on_demand_change() {
    use mires_object::item::AllocatorProvider;

    let ram = crate::daemon::LinkCaches::new();
    let opts = Opts::for_profile(Profile::ReleaseFast);
    let dcx = Sink::new();
    let cgu = CguPartitionMap::default();
    let cache_dir = temp_cache_dir("strprov_ram_snap");
    let cache = PartitionCache::new(cache_dir.clone());

    let dec_bytes = make_fat_decoupled_obj("crate_dec", "rel_offset");
    let other_v1 = make_plain_i32_obj("crate_other", "other_fn", 1);
    let other_v2 = make_plain_i32_obj("crate_other", "other_fn", 2);
    let other_leak = make_str_expose_obj("crate_other", "other_fn");

    // 1. Cold run populates `ram.str_prov_snapshots` and disk `repr`/`heap`/`ecast` caches.
    let (mut t1, r1) = load_lazy_table(&[&dec_bytes, &other_v1]);
    for item in t1.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let cold_runner = CountingStrProvLowerer::new();
    let p1 = solve_stage1_full_for_test(
        &mut t1,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r1,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: Some(&ram),
        },
        StrProvenanceMode::Auto,
        &cold_runner,
    );
    assert_eq!(p1.str_prov, StrProvState::FatDecoupled);
    assert!(
        t1["rel_offset"].jir.body().is_some(),
        "cold run must decode rel_offset to prove FatDecoupled"
    );
    assert_eq!(ram.str_prov_snapshots.len(), 1);

    // 2. Warm 1-line edit (`other_v1 -> other_v2`): clear `pre_abi_fns` so only `str_prov_snapshots`
    //    can avoid decoding `rel_offset`; Stage 1b MUST verify ONLY `other_fn` against the RAM
    //    snapshot and leave `rel_offset` completely undecoded!
    ram.pre_abi_fns.clear();
    let (mut t2, r2) = load_lazy_table(&[&dec_bytes, &other_v2]);
    for item in t2.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let inc_runner = CountingStrProvLowerer::new();
    let p2 = solve_stage1_full_for_test(
        &mut t2,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r2,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: Some(&ram),
        },
        StrProvenanceMode::Auto,
        &inc_runner,
    );
    assert_eq!(p2.str_prov, StrProvState::FatDecoupled);
    assert!(p2.heap.native_string_enabled());
    assert!(
        !t2["rel_offset"].jir.has_body_or_header(),
        "incremental StrProvSnapshot verification must leave unchanged rel_offset undecoded"
    );

    // 3. Demand-changing edit (`other_fn` now exposes `&str` provenance): snapshot verification
    //    MUST fail closed, fall back to full decoding & analysis, and upgrade to `FatObserved`!
    ram.pre_abi_fns.clear();
    let (mut t3, r3) = load_lazy_table(&[&dec_bytes, &other_leak]);
    for item in t3.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let fail_closed_runner = CountingStrProvLowerer::new();
    let p3 = solve_stage1_full_for_test(
        &mut t3,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r3,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: Some(&ram),
        },
        StrProvenanceMode::Auto,
        &fail_closed_runner,
    );
    assert_eq!(
        p3.str_prov,
        StrProvState::FatObserved,
        "demand-changing edit must fail closed out of RAM snapshot and upgrade to FatObserved"
    );
    assert!(
        t3["rel_offset"].jir.body().is_some(),
        "fail-closed snapshot fallback must decode full program to re-run exact str_provenance"
    );

    std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
}

#[test]
fn stage1_precomputed_slice_hashes_and_solve_caches_preserve_key_invariance() {
    use mires_object::item::AllocatorProvider;

    let ram = crate::daemon::LinkCaches::new();
    let opts = Opts::for_profile(Profile::ReleaseFast);
    let dcx = Sink::new();
    let cgu = CguPartitionMap::default();
    let cache_dir = temp_cache_dir("stage1_solve_cache_invariance");
    let cache = PartitionCache::new(cache_dir.clone());

    let a_bytes = make_plain_i32_obj("crate_a", "entry_a", 10);
    let b_v1 = make_plain_i32_obj("crate_b", "helper_b", 20);
    let b_v2 = make_plain_i32_obj("crate_b", "helper_b", 21);
    let c_bytes = make_plain_i32_obj("crate_c", "other_c", 30);

    let run = |objs: &[&[u8]], use_caches: bool| {
        let (mut table, reachable) = load_lazy_table(objs);
        for item in table.values_mut() {
            item.allocator_provider = AllocatorProvider::Default;
        }
        let runner = CountingStrProvLowerer::new();
        solve_stage1_full_for_test(
            &mut table,
            Stage1RunInput {
                dcx: &dcx,
                reachable: &reachable,
                opts: &opts,
                devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
                bigint_prefix: None,
                cgu_map: &cgu,
                cache: use_caches.then_some(&cache),
                ram_caches: use_caches.then_some(&ram),
            },
            StrProvenanceMode::Auto,
            &runner,
        )
    };

    // 1. Cold run populates disk caches + Stage 1 RAM solve caches.
    let p_cold_v1 = run(&[&a_bytes, &b_v1, &c_bytes], true);
    // 2. Warm identical re-run hits Stage 1 RAM repr/heap/ecast solve caches & Arc-backed facts.
    let p_warm_v1 = run(&[&a_bytes, &b_v1, &c_bytes], true);
    assert_eq!(p_cold_v1.slices, p_warm_v1.slices);
    assert_eq!(p_cold_v1.byte_views, p_warm_v1.byte_views);
    assert_eq!(p_cold_v1.heap, p_warm_v1.heap);
    assert_eq!(p_cold_v1.enum_repr, p_warm_v1.enum_repr);
    assert_eq!(p_cold_v1.pod_flat, p_warm_v1.pod_flat);
    assert_eq!(p_cold_v1.erased_cast_facts, p_warm_v1.erased_cast_facts);

    // 3. Edit crate_b (v1 -> v2): body-only scalar constant edit (`20 -> 21`) produces
    //    content-identical `PartitionReprFacts`, `PartitionHeapFacts`, and
    //    `PartitionErasedCastFacts`, so ALL THREE content-hash-keyed Stage 1 solve caches MUST
    //    HIT while matching fresh uncached cold v2 bit-for-bit!
    let repr_hits_before = ram.phase_c_analyses.stage1_repr_solve_stats().hits;
    let heap_hits_before = ram.phase_c_analyses.stage1_heap_solve_stats().hits;
    let ecast_hits_before = ram.phase_c_analyses.stage1_ecast_solve_stats().hits;
    let p_warm_v2 = run(&[&a_bytes, &b_v2, &c_bytes], true);
    let p_cold_v2 = run(&[&a_bytes, &b_v2, &c_bytes], false);
    assert_eq!(
        ram.phase_c_analyses.stage1_repr_solve_stats().hits,
        repr_hits_before + 1,
        "content-hash stage1_repr_solve must hit on content-identical body edit"
    );
    assert_eq!(
        ram.phase_c_analyses.stage1_heap_solve_stats().hits,
        heap_hits_before + 1,
        "content-hash stage1_heap_solve must hit on content-identical body edit"
    );
    assert_eq!(
        ram.phase_c_analyses.stage1_ecast_solve_stats().hits,
        ecast_hits_before + 1,
        "content-hash stage1_ecast_solve must hit on content-identical body edit"
    );
    assert_eq!(p_warm_v2.slices, p_cold_v2.slices);
    assert_eq!(p_warm_v2.heap, p_cold_v2.heap);
    assert_eq!(p_warm_v2.enum_repr, p_cold_v2.enum_repr);

    let pid_of = |plan: &ThinLtoPlan, sym: &str| {
        plan.partitions
            .iter()
            .find_map(|(pid, items)| items.iter().any(|n| n.as_str() == sym).then(|| pid.clone()))
            .expect("partition must exist")
    };
    let pid_a = pid_of(&p_cold_v1, "entry_a");
    let pid_b = pid_of(&p_cold_v1, "helper_b");
    let pid_c = pid_of(&p_cold_v1, "other_c");
    assert_eq!(
        p_cold_v1.slices[&pid_a].full_key,
        p_warm_v2.slices[&pid_a].full_key
    );
    assert_eq!(
        p_cold_v1.slices[&pid_c].full_key,
        p_warm_v2.slices[&pid_c].full_key
    );
    assert_ne!(
        p_cold_v1.slices[&pid_b].full_key,
        p_warm_v2.slices[&pid_b].full_key
    );

    std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
}

#[test]
fn stage1_repr_micro_shards_bit_exact_merge_and_partial_decode_on_edit() {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::semantic::{
        Constant, LocalId, Operand, OperandKind, Place, Rvalue, Statement, StatementKind,
    };
    use mires_object::jir::types::IntWidth;

    let build_multi_fn_obj = |edited_val: u128| -> Vec<u8> {
        const U32_TY: TypeId = TypeId(2);
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(U32_TY, false, IntWidth::W32));
        let mut js_items = Vec::new();
        for idx in 0u64..24 {
            let sym = format!("crate_big_fn_{idx:02}");
            let debug_path = format!("crate_big::ops::{sym}");
            let path = interns.intern_str(&debug_path);
            let val = if idx == 0 { edited_val } else { idx as u128 };
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 95,
                        local_hash: idx + 1,
                    },
                    instantiation: 1,
                },
                locals: IndexVec::from(vec![Local {
                    role: LocalRole::Return,
                    ty: U32_TY,
                }]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32_TY,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: val,
                                    width: IntWidth::W32,
                                }),
                                ty: U32_TY,
                            }),
                        },
                    }],
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: U32_TY,
                    abi: AbiSignature::default(),
                },
            });
            let origins = make_stage1_origins(path, &body);
            let name = JsName::new(sym);
            js_items.push(JsItem::new_jir(
                name.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(name),
                debug_path,
                JsItemPayload::encoded(JirItem { body, origins }),
            ));
        }
        write_object(
            &js_items,
            "crate_big",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let obj_v1 = build_multi_fn_obj(100);
    let obj_v2 = build_multi_fn_obj(101);
    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let dcx = Sink::new();
    let ram = crate::daemon::LinkCaches::new();
    let cgu = CguPartitionMap::default();
    let runner = CountingStrProvLowerer::new();

    // 1. Direct bit-exact parity: `merge_partition_repr_facts` over per-item shards matches
    //    whole-partition `scan_partition_repr_facts` byte-for-byte!
    let (mut parity_table, parity_reach) = load_lazy_table(&[&obj_v1]);
    partition::decode_name_set(&dcx, &mut parity_table, &parity_reach, &opts);
    let offered_set: BTreeSet<&str> = parity_reach.iter().map(JsName::as_str).collect();
    let items_by_id = crate::plan::enum_repr::partition_facts::build_items_by_id(&parity_table);
    let drop_glue_by_ty =
        crate::plan::enum_repr::partition_facts::build_drop_glue_by_ty(&parity_table);
    let whole_facts = crate::plan::enum_repr::partition_facts::scan_partition_repr_facts(
        &parity_table,
        &parity_reach,
        &offered_set,
        &items_by_id,
        &drop_glue_by_ty,
        &opts,
    );
    let per_item_shards: Vec<Arc<PartitionReprFacts>> = parity_reach
        .iter()
        .map(|name| {
            Arc::new(
                crate::plan::enum_repr::partition_facts::scan_partition_repr_facts(
                    &parity_table,
                    std::slice::from_ref(name),
                    &offered_set,
                    &items_by_id,
                    &drop_glue_by_ty,
                    &opts,
                ),
            )
        })
        .collect();
    let merged_facts = repr_probe::merge_partition_repr_facts(&per_item_shards);
    assert_eq!(
        whole_facts.to_wire_bytes(),
        merged_facts.to_wire_bytes(),
        "micro-shard merge must produce byte-exact PartitionReprFacts"
    );

    // 2. End-to-end Stage 1: cold v1 populates `repr_micro_shards`; warm 1-fn edit v2 hits all
    //    untouched shards (leaving their items undecoded during Stage 1a!) AND hits
    //    `stage1_repr_solve` via content hash!
    let (mut t1, r1) = load_lazy_table(&[&obj_v1]);
    let _p1 = solve_stage1_full_for_test(
        &mut t1,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r1,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: None,
            ram_caches: Some(&ram),
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(
        ram.phase_c_analyses.repr_micro_shards_stats().entries > 1,
        "24-item partition must populate multiple repr_micro_shards"
    );

    let shard_hits_before = ram.phase_c_analyses.repr_micro_shards_stats().hits;
    let repr_solve_hits_before = ram.phase_c_analyses.stage1_repr_solve_stats().hits;
    let (mut t2, r2) = load_lazy_table(&[&obj_v2]);
    let p2_cached = solve_stage1_full_for_test(
        &mut t2,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r2,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: None,
            ram_caches: Some(&ram),
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(
        ram.phase_c_analyses.repr_micro_shards_stats().hits > shard_hits_before,
        "1-fn edit must hit untouched repr_micro_shards"
    );
    assert_eq!(
        ram.phase_c_analyses.stage1_repr_solve_stats().hits,
        repr_solve_hits_before + 1,
        "content-hash stage1_repr_solve must hit after micro-shard merge"
    );

    let (mut t2_cold, r2_cold) = load_lazy_table(&[&obj_v2]);
    let p2_cold = solve_stage1_full_for_test(
        &mut t2_cold,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r2_cold,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: None,
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert_eq!(p2_cached.enum_repr, p2_cold.enum_repr);
    assert_eq!(p2_cached.pod_flat, p2_cold.pod_flat);
    assert_eq!(p2_cached.slices, p2_cold.slices);
}

#[test]
fn item_heap_fact_key_matches_between_decoded_cold_and_encoded_warm_deps() {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::semantic::{
        Constant, LocalId, Operand, OperandKind, Place, Rvalue, Statement, StatementKind,
    };
    use mires_object::jir::types::IntWidth;

    const U32_TY: TypeId = TypeId(2);
    let make_dep_obj = |crate_name: &str, sym: &str, sem: BodySemantic| -> Vec<u8> {
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(U32_TY, false, IntWidth::W32));
        let debug_path = format!("{crate_name}::{sym}");
        let path = interns.intern_str(&debug_path);
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 97,
                    local_hash: if matches!(sem, BodySemantic::DropGlue { .. }) {
                        2
                    } else {
                        1
                    },
                },
                instantiation: 1,
            },
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: U32_TY,
            }]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32_TY,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Constant(Constant::Scalar {
                                bits: 7,
                                width: IntWidth::W32,
                            }),
                            ty: U32_TY,
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: sem,
            signature: Signature {
                arguments: Vec::new(),
                result: U32_TY,
                abi: AbiSignature::default(),
            },
        });
        let origins = make_stage1_origins(path, &body);
        let name = JsName::new(sym.to_owned());
        let js_item = JsItem::new_jir(
            name.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(name),
            debug_path,
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            crate_name,
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let caller_bytes = make_plain_i32_obj("crate_caller", "caller_fn", 1);
    let ord_dep_bytes = make_dep_obj("crate_dep_a", "ord_dep", BodySemantic::Ordinary);
    let dg_dep_bytes = make_dep_obj(
        "crate_dep_b",
        "dg_dep",
        BodySemantic::DropGlue {
            ty: U32_TY,
            loop_bound: mires_object::jir::semantic::DropGlueLoop::General,
        },
    );

    let (mut cold_table, cold_reach) =
        load_lazy_table(&[&caller_bytes, &ord_dep_bytes, &dg_dep_bytes]);
    let (mut warm_table, _) = load_lazy_table(&[&caller_bytes, &ord_dep_bytes, &dg_dep_bytes]);
    let caller_name = JsName::new("caller_fn".to_owned());
    let ord_name = JsName::new("ord_dep".to_owned());
    let dg_name = JsName::new("dg_dep".to_owned());
    for tbl in [&mut cold_table, &mut warm_table] {
        let caller = tbl.get_mut(&caller_name).expect("caller");
        caller.refs.insert(ord_name.clone());
        caller.refs.insert(dg_name.clone());
    }

    let opts = Opts::for_profile(Profile::ReleaseFast);
    let dcx = Sink::new();
    // Cold: all 3 items decoded (deps have `Some(Ordinary)` / `Some(DropGlue)`).
    partition::decode_name_set(&dcx, &mut cold_table, &cold_reach, &opts);
    // Warm: ONLY caller decoded; external deps stay `LinkJir::Encoded` (`semantic() == None`).
    partition::decode_name_set(
        &dcx,
        &mut warm_table,
        std::slice::from_ref(&caller_name),
        &opts,
    );
    assert!(cold_table[&ord_name].jir.semantic().is_some());
    assert!(cold_table[&dg_name].jir.semantic().is_some());
    assert!(warm_table[&ord_name].jir.semantic().is_none());
    assert!(warm_table[&dg_name].jir.semantic().is_none());

    let std_ids = BTreeSet::new();
    let enum_repr = EnumReprPlan::default();
    let pod_flat = PodFlatPlan::default();
    let tid_scope = BTreeSet::new();
    let prebuilt = BTreeMap::new();
    let miss_parts = vec![heap_probe::HeapMissPartition {
        part_idx: 0,
        heap_key: crate::link::partition::cache::HeapFactsKey::from_hash(Hash128::of(b"heap_test")),
        ecast_key: crate::link::partition::cache::ErasedCastFactsKey::from_hash(Hash128::of(
            b"ecast_test",
        )),
        flags: heap_probe::HeapMissFlags::NEED_HEAP,
        item_names: vec![caller_name.clone()],
    }];

    let cold_env = heap_probe::build_item_heap_key_env(
        &cold_table,
        &miss_parts,
        &std_ids,
        &enum_repr,
        &pod_flat,
        &tid_scope,
        None,
    );
    let warm_env = heap_probe::build_item_heap_key_env(
        &warm_table,
        &miss_parts,
        &std_ids,
        &enum_repr,
        &pod_flat,
        &tid_scope,
        None,
    );
    let cold_key = heap_probe::compute_item_heap_fact_key(
        &caller_name,
        &cold_table[&caller_name],
        &cold_table,
        &prebuilt,
        &cold_env,
    );
    let warm_key = heap_probe::compute_item_heap_fact_key(
        &caller_name,
        &warm_table[&caller_name],
        &warm_table,
        &prebuilt,
        &warm_env,
    );
    assert!(cold_key.is_some());
    assert_eq!(
        cold_key, warm_key,
        "ItemHeapFactKey must match between cold Decoded and warm Encoded Ordinary/DropGlue deps"
    );
}

#[test]
fn stage1_heap_s2_preprobe_skips_unchanged_decode_and_ecast_micro_shards_hit() {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::semantic::{
        Constant, LocalId, Operand, OperandKind, Place, Rvalue, Statement, StatementKind,
        StaticBody,
    };
    use mires_object::jir::types::IntWidth;

    let build_multi_item_obj = |edited_val: u128| -> Vec<u8> {
        const U32_TY: TypeId = TypeId(2);
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(U32_TY, false, IntWidth::W32));
        let mut js_items = Vec::new();
        for idx in 0u64..24 {
            let sym = format!("crate_heap_fn_{idx:02}");
            let debug_path = format!("crate_heap::ops::{sym}");
            let path = interns.intern_str(&debug_path);
            let val = if idx == 0 { edited_val } else { idx as u128 };
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 97,
                        local_hash: idx + 1,
                    },
                    instantiation: 1,
                },
                locals: IndexVec::from(vec![Local {
                    role: LocalRole::Return,
                    ty: U32_TY,
                }]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32_TY,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Constant(Constant::Scalar {
                                    bits: val,
                                    width: IntWidth::W32,
                                }),
                                ty: U32_TY,
                            }),
                        },
                    }],
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: Vec::new(),
                    result: U32_TY,
                    abi: AbiSignature::default(),
                },
            });
            let origins = make_stage1_origins(path, &body);
            let name = JsName::new(sym);
            js_items.push(JsItem::new_jir(
                name.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::exported(name),
                debug_path,
                JsItemPayload::encoded(JirItem { body, origins }),
            ));
        }
        // Include a JIR `Static` item so non-Fn `item_heap_facts` S2 caching is also exercised.
        let static_sym = JsName::new("crate_heap_static_00".to_owned());
        let static_body = Body::Static(StaticBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 97,
                    local_hash: 1_000,
                },
                instantiation: 1,
            },
            ty: U32_TY,
            mutable: false,
            init: mires_object::jir::semantic::ConstTree::Scalar {
                bits: 42,
                width: IntWidth::W32,
            },
        });
        let static_path = interns.intern_str("crate_heap::STATIC_VAL");
        let static_origins = make_stage1_origins(static_path, &static_body);
        js_items.push(JsItem::new_jir(
            static_sym.clone(),
            ItemKind::Static,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(static_sym),
            "crate_heap::STATIC_VAL".to_owned(),
            JsItemPayload::encoded(JirItem {
                body: static_body,
                origins: static_origins,
            }),
        ));

        write_object(
            &js_items,
            "crate_heap",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let obj_v1 = build_multi_item_obj(100);
    let obj_v2 = build_multi_item_obj(101);
    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let dcx = Sink::new();
    let ram = crate::daemon::LinkCaches::new();
    let cgu = CguPartitionMap::default();
    let runner = CountingStrProvLowerer::new();

    // 1. Cold run on v1 populates `item_heap_facts` (including the Static item) and
    //    `ecast_micro_shards`.
    let (mut t1, r1) = load_lazy_table(&[&obj_v1]);
    let _p1 = solve_stage1_full_for_test(
        &mut t1,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r1,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: None,
            ram_caches: Some(&ram),
        },
        StrProvenanceMode::Auto,
        &runner,
    );

    // 2. Warm 1-fn edit v2: untouched items must hit BOTH `item_heap_facts` and
    //    `ecast_micro_shards` purely from S2 before `stage1_heap.decode`, leaving most untouched
    //    items undecoded while matching uncached cold v2 bit-for-bit.
    let ecast_hits_before = ram.phase_c_analyses.ecast_micro_shards_stats().hits;
    let (mut t2_warm, r2) = load_lazy_table(&[&obj_v2]);
    let p2_warm = solve_stage1_full_for_test(
        &mut t2_warm,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r2,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: None,
            ram_caches: Some(&ram),
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    let ecast_hits_after = ram.phase_c_analyses.ecast_micro_shards_stats().hits;
    assert!(
        ecast_hits_after >= ecast_hits_before + 10,
        "1-fn edit in 25-item partition must hit untouched ecast micro-shards (before={ecast_hits_before}, after={ecast_hits_after})"
    );
    let still_encoded_count = t2_warm
        .values()
        .filter(|it| !it.jir.has_body_or_header())
        .count();
    assert!(
        still_encoded_count >= 15,
        "S2 pre-probe must avoid decoding untouched items on 1-fn edit (still_encoded={still_encoded_count})"
    );

    let (mut t2_cold, r2_cold) = load_lazy_table(&[&obj_v2]);
    let p2_cold = solve_stage1_full_for_test(
        &mut t2_cold,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r2_cold,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: None,
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert_eq!(p2_warm.slices, p2_cold.slices);
    assert_eq!(p2_warm.heap, p2_cold.heap);
    assert_eq!(p2_warm.byte_views, p2_cold.byte_views);
    assert_eq!(p2_warm.erased_cast_facts, p2_cold.erased_cast_facts);
    assert_eq!(
        p2_warm.part_heap_facts.as_ref().map(|v| {
            v.iter()
                .map(|f| f.to_wire_bytes())
                .collect::<Vec<Vec<u8>>>()
        }),
        p2_cold.part_heap_facts.as_ref().map(|v| {
            v.iter()
                .map(|f| f.to_wire_bytes())
                .collect::<Vec<Vec<u8>>>()
        }),
        "warm S2-preprobed PartitionHeapFacts must match cold uncached PartitionHeapFacts byte-for-byte"
    );

    // 3. Verify non-Fn items (`Static`) derive valid S2 `ItemHeapFactKey`s identically on cold
    //    `Decoded` and warm `Encoded` items.
    let static_name = JsName::new("crate_heap_static_00".to_owned());
    let miss_parts = vec![heap_probe::HeapMissPartition {
        part_idx: 0,
        heap_key: crate::link::partition::cache::HeapFactsKey::from_hash(Hash128::of(b"st")),
        ecast_key: crate::link::partition::cache::ErasedCastFactsKey::from_hash(Hash128::of(b"st")),
        flags: heap_probe::HeapMissFlags::NEED_HEAP,
        item_names: vec![static_name.clone()],
    }];
    let std_ids = BTreeSet::new();
    let tid_scope = BTreeSet::new();
    let warm_env = heap_probe::build_item_heap_key_env(
        &t2_warm,
        &miss_parts,
        &std_ids,
        &p2_warm.enum_repr,
        &p2_warm.pod_flat,
        &tid_scope,
        None,
    );
    let cold_env = heap_probe::build_item_heap_key_env(
        &t2_cold,
        &miss_parts,
        &std_ids,
        &p2_cold.enum_repr,
        &p2_cold.pod_flat,
        &tid_scope,
        None,
    );
    let warm_static_key = heap_probe::compute_item_heap_fact_key_s2(
        &static_name,
        &t2_warm[&static_name],
        &t2_warm,
        &warm_env,
    );
    let cold_static_key = heap_probe::compute_item_heap_fact_key_s2(
        &static_name,
        &t2_cold[&static_name],
        &t2_cold,
        &cold_env,
    );
    assert!(warm_static_key.is_some());
    assert_eq!(warm_static_key, cold_static_key);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "two-CGU single-partition regression pinning Stage 1b->1c enum specialization for item_heap_facts hits plus deferred heap_facts persistence"
)]
fn stage1_heap_specializes_stage1b_decoded_item_heap_hits_and_defers_unchanged_heap_write() {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::semantic::{
        Constant, LocalId, Operand, OperandKind, Place, Rvalue, Statement, StatementKind,
    };
    use mires_object::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, SpecializedEnumRepr, TypeDescriptor, TypeKind,
        VariantDescriptor, WireEnumRepr,
    };

    const UNIT: TypeId = TypeId(1);
    const U32: TypeId = TypeId(2);
    const OPT_U32: TypeId = TypeId(10);

    // CGU 1 (`obj_enum`): unchanged across v1 -> v2, references `OPT_U32` (specialized to
    // `NullNiche`). Because the partition has < 8 items, Stage 1b decodes BOTH CGUs when CGU 2
    // changes, leaving `enum_user_fn` decoded with unspecialized `Interns` before Stage 1c runs.
    let obj_enum = {
        let mut interns = Interns::new();
        interns.intern_type(test_type_unit(UNIT));
        interns.intern_type(stage1_int_desc(U32, false, IntWidth::W32));
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("0");
        interns.intern_type(TypeDescriptor {
            id: OPT_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 98,
                    local_hash: 100,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: U32,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(OPT_U32)
            },
        });
        let path = interns.intern_str("crate_spec::ops::enum_user_fn");
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 98,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: UNIT,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: OPT_U32,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: UNIT,
                abi: AbiSignature::default(),
            },
        });
        let origins = make_stage1_origins(path, &body);
        let sym = JsName::new("enum_user_fn$h1".to_owned());
        let js_item = JsItem::new_jir(
            sym,
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_spec::ops::enum_user_fn".to_owned(),
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_spec",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    // CGU 2 (`obj_edit`): separate backing `Object` in the SAME partition (`crate_spec::ops`),
    // only using `U32`. Editing its scalar constant misses `item_heap_facts` ONLY for `edited_fn`
    // while `enum_user_fn` hits `item_heap_facts` from RAM!
    let make_obj_edit = |val: u128| {
        let mut interns = Interns::new();
        interns.intern_type(stage1_int_desc(U32, false, IntWidth::W32));
        let path = interns.intern_str("crate_spec::ops::edited_fn");
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 98,
                    local_hash: 2,
                },
                instantiation: 1,
            },
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: U32,
            }]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        value: Rvalue::Use(Operand {
                            kind: OperandKind::Constant(Constant::Scalar {
                                bits: val,
                                width: IntWidth::W32,
                            }),
                            ty: U32,
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: U32,
                abi: AbiSignature::default(),
            },
        });
        let origins = make_stage1_origins(path, &body);
        let sym = JsName::new("edited_fn".to_owned());
        let js_item = JsItem::new_jir(
            sym.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::exported(sym),
            "crate_spec::ops::edited_fn".to_owned(),
            JsItemPayload::encoded(JirItem { body, origins }),
        );
        write_object(
            &[js_item],
            "crate_spec",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        )
    };

    let edit_v1 = make_obj_edit(7);
    let edit_v2 = make_obj_edit(42);
    let cache_dir = temp_cache_dir("stage1_enum_spec_hit");
    let cache = PartitionCache::new(cache_dir.clone());
    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let cgu = CguPartitionMap::default();
    let dcx = Sink::new();
    let ram = crate::daemon::LinkCaches::new();
    let runner = CountingStrProvLowerer::new();

    // 1. Cold v1 populates `repr/`, `heap/`, `item_heap_facts`, `stage1_heap_solve`, and
    //    `stage1_prev_heap_facts`.
    let (mut t1, r1) = load_lazy_table(&[&obj_enum, &edit_v1]);
    assert_eq!(
        stage1_partition_id_for(&t1["enum_user_fn$h1"], &opts),
        stage1_partition_id_for(&t1["edited_fn"], &opts),
        "both CGUs must land in the same Stage 1 partition"
    );
    let p1 = solve_stage1_full_for_test(
        &mut t1,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r1,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: Some(&ram),
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(matches!(
        p1.enum_repr.decisions.get(&OPT_U32),
        Some(SpecializedEnumRepr::NullNiche { .. })
    ));

    // 2. Warm v2 edit (only CGU 2 changes): Stage 1b decodes BOTH CGUs before `enum_repr` is
    //    solved; Stage 1c hits `item_heap_facts` for `enum_user_fn$h1` and misses ONLY
    //    `edited_fn`. `specialize_enum_subset_once` MUST still specialize `enum_user_fn$h1`'s
    //    already-decoded `Interns` so `collect_partition_referenced_types` matches Cold and
    //    `stage1_heap_solve` hits.
    let heap_solve_hits_before = ram.phase_c_analyses.stage1_heap_solve_stats().hits;
    let (mut t2_warm, r2_warm) = load_lazy_table(&[&obj_enum, &edit_v2]);
    let p2_warm = solve_stage1_full_for_test(
        &mut t2_warm,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r2_warm,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: Some(&ram),
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    let heap_solve_hits_after = ram.phase_c_analyses.stage1_heap_solve_stats().hits;
    assert!(
        t2_warm["enum_user_fn$h1"].jir.has_body_or_header(),
        "Stage 1b must have decoded enum_user_fn$h1 before Stage 1c"
    );
    assert_eq!(
        heap_solve_hits_after,
        heap_solve_hits_before + 1,
        "Stage 1c must hit stage1_heap_solve when already-decoded item_heap_facts hits are specialized"
    );

    let (mut t2_cold, r2_cold) = load_lazy_table(&[&obj_enum, &edit_v2]);
    let p2_cold = solve_stage1_full_for_test(
        &mut t2_cold,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r2_cold,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: None,
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );

    let warm_opt = t2_warm["enum_user_fn$h1"]
        .jir
        .interns()
        .expect("warm interns")
        .types
        .get(OPT_U32)
        .expect("warm OPT_U32");
    let cold_opt = t2_cold["enum_user_fn$h1"]
        .jir
        .interns()
        .expect("cold interns")
        .types
        .get(OPT_U32)
        .expect("cold OPT_U32");
    assert!(
        !warm_opt.js.is_indirect,
        "enum_user_fn$h1 Interns MUST have OPT_U32 specialized to NullNiche (is_indirect=false)"
    );
    assert_eq!(
        warm_opt, cold_opt,
        "enum_user_fn$h1 specialized OPT_U32 descriptor must match cold build"
    );
    assert_eq!(p2_warm.slices, p2_cold.slices);
    assert_eq!(p2_warm.heap, p2_cold.heap);
    assert_eq!(
        p2_warm.part_heap_facts.as_ref().map(|v| {
            v.iter()
                .map(|f| f.to_wire_bytes())
                .collect::<Vec<Vec<u8>>>()
        }),
        p2_cold.part_heap_facts.as_ref().map(|v| {
            v.iter()
                .map(|f| f.to_wire_bytes())
                .collect::<Vec<Vec<u8>>>()
        }),
        "warm PartitionHeapFacts wire bytes must match cold build byte-for-byte"
    );

    // 3. Cold RAM + warm disk cache on v2 MUST hit both `repr/` and deferred `heap/` disk entries
    //    with zero JIR body decodes (verifying deferred `stage1_prev_heap_facts` disk write).
    let (mut t2_disk, r2_disk) = load_lazy_table(&[&obj_enum, &edit_v2]);
    let p2_disk = solve_stage1_full_for_test(
        &mut t2_disk,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r2_disk,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner,
    );
    assert!(
        t2_disk.values().all(|it| !it.jir.has_body_or_header()),
        "cold-RAM warm-disk v2 must hit persisted repr/ and heap/ caches without decoding any JIR body"
    );
    assert_eq!(p2_disk.slices, p2_cold.slices);
    assert_eq!(p2_disk.heap, p2_cold.heap);

    std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
}

#[test]
fn opts_hash_and_thin_lto_opts_hash_distinguish_chunking_flags() {
    use mires_object::opts::{ChunkName, DiscoverChunks};

    let base = Opts::for_profile(Profile::ReleaseSpeed);
    let with_discover_off = base.clone().with_discover_chunks(DiscoverChunks::Off);
    let with_discover_on = base.clone().with_discover_chunks(DiscoverChunks::On);
    let with_chunk = base
        .clone()
        .try_with_chunks(vec![(
            ChunkName::parse("admin").expect("valid chunk name"),
            "admin_entry".to_owned(),
        )])
        .expect("valid chunks");
    let with_two_chunks_a = base
        .clone()
        .try_with_chunks(vec![
            (
                ChunkName::parse("alpha").expect("valid chunk name"),
                "a_entry".to_owned(),
            ),
            (
                ChunkName::parse("beta").expect("valid chunk name"),
                "b_entry".to_owned(),
            ),
        ])
        .expect("valid chunks");
    let with_two_chunks_b = base
        .clone()
        .try_with_chunks(vec![
            (
                ChunkName::parse("beta").expect("valid chunk name"),
                "b_entry".to_owned(),
            ),
            (
                ChunkName::parse("alpha").expect("valid chunk name"),
                "a_entry".to_owned(),
            ),
        ])
        .expect("valid chunks");

    let env = crate::env::LinkEnv::capture();
    let p_base = partition::opts_hash_with_env(&base, &env);
    let p_off = partition::opts_hash_with_env(&with_discover_off, &env);
    let p_on = partition::opts_hash_with_env(&with_discover_on, &env);
    let p_chunk = partition::opts_hash_with_env(&with_chunk, &env);
    assert_ne!(
        p_base, p_off,
        "discover_chunks Auto vs Off must change opts_hash"
    );
    assert_ne!(
        p_base, p_on,
        "discover_chunks Auto vs On must change opts_hash"
    );
    assert_ne!(
        p_off, p_on,
        "discover_chunks Off vs On must change opts_hash"
    );
    assert_ne!(p_base, p_chunk, "explicit chunks must change opts_hash");
    assert_eq!(
        partition::opts_hash_with_env(&with_two_chunks_a, &env),
        partition::opts_hash_with_env(&with_two_chunks_b, &env),
        "chunk order must be canonicalized deterministically"
    );

    let t_base = thin_lto_opts_hash_with_env(&base, &env);
    let t_off = thin_lto_opts_hash_with_env(&with_discover_off, &env);
    let t_chunk = thin_lto_opts_hash_with_env(&with_chunk, &env);
    assert_ne!(
        t_base, t_off,
        "discover_chunks must change thin_lto_opts_hash"
    );
    assert_ne!(
        t_base, t_chunk,
        "explicit chunks must change thin_lto_opts_hash"
    );

    // Also verify attribute-discovered chunking (`Linkage::exported(...).with_chunk(...)`)
    // changes Stage 1 slice keys even when `opts` itself is identical (`DiscoverChunks::Auto`).
    let mut table_plain = BTreeMap::new();
    let app_fn = fn_item(
        "app_fn",
        "app",
        "app::app_fn",
        &[],
        b"app",
        Some(base_thin(16)),
    );
    let mut export_plain = fn_item(
        "other_export",
        "other",
        "other::export",
        &[],
        b"other",
        Some(base_thin(16)),
    );
    export_plain.linkage = Linkage::exported(JsName::new("other_export".to_owned()));
    table_plain.insert(app_fn.name.clone(), app_fn.clone());
    table_plain.insert(export_plain.name.clone(), export_plain.clone());

    let mut table_chunked = table_plain.clone();
    table_chunked.get_mut(&export_plain.name).unwrap().linkage =
        Linkage::exported(JsName::new("other_export".to_owned())).with_chunk("admin".to_owned());

    let reach = vec![app_fn.name, export_plain.name];
    let cgu = CguPartitionMap::default();
    let plan_plain = solve_stage1_summary_only_with_str_prov_mode_and_cgu(
        &table_plain,
        &reach,
        &base,
        None,
        StrProvenanceMode::Auto,
        &cgu,
    );
    let plan_chunked = solve_stage1_summary_only_with_str_prov_mode_and_cgu(
        &table_chunked,
        &reach,
        &base,
        None,
        StrProvenanceMode::Auto,
        &cgu,
    );
    let app_pid = PartitionId {
        crate_name: "app".to_owned(),
        bucket: 0,
    };
    assert_ne!(
        plan_plain.slices[&app_pid].full_key, plan_chunked.slices[&app_pid].full_key,
        "attribute-discovered chunking in another partition must invalidate app partition slice key"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "pins P1-11 cache key soundness across heap_probe, repr_probe, and str_prov"
)]
fn stage1_p1_11_heap_repr_strprov_cache_key_soundness_and_zero_skew() {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::semantic::{
        BasicBlock, Body, FnBody, Local, LocalRole, StandardOperation, Terminator,
    };
    use mires_object::jir::types::IntWidth;
    use mires_object::opts::{OptimizerConfig, OptimizerPass, OptimizerPassMask};

    const U32_TY: TypeId = TypeId(2);

    // 1. `heap_probe`:
    //    (a) `compute_item_heap_fact_key_s2` must produce the EXACT same key for an item
    //        referencing a stdlib `BodySemantic::Standard(VecPush)` dep before decoding
    //        (`LinkJir::Encoded`, `semantic() == None`) and after decoding (`LinkJir::Decoded`,
    //        `semantic() == Some(Standard(VecPush))`).
    let mut interns = Interns::new();
    interns.intern_type(stage1_int_desc(U32_TY, false, IntWidth::W32));
    let mk_body = |crate_id: u64, local_hash: u64, semantic: BodySemantic| {
        let id = ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash,
            },
            instantiation: 0,
        };
        Body::Function(FnBody {
            item: id,
            signature: Signature {
                arguments: vec![U32_TY],
                result: U32_TY,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
            },
            semantic,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32_TY,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32_TY,
                },
            ]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
        })
    };

    let push_path = interns.intern_str("alloc::vec::Vec::push");
    let push_body = mk_body(2, 1, BodySemantic::Standard(StandardOperation::VecPush));
    let push_origins = make_stage1_origins(push_path, &push_body);
    let caller_path = interns.intern_str("app::caller");
    let caller_body = mk_body(9, 1, BodySemantic::Ordinary);
    let caller_origins = make_stage1_origins(caller_path, &caller_body);
    let obj_bytes = write_object(
        &[
            JsItem::new_jir(
                JsName::new("alloc_vec_push$h1".to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                "alloc::vec::Vec::push".to_owned(),
                JsItemPayload::encoded(JirItem {
                    body: push_body,
                    origins: push_origins,
                }),
            ),
            JsItem::new_jir(
                JsName::new("app_caller$h1".to_owned()),
                ItemKind::Fn,
                BTreeSet::from([JsName::new("alloc_vec_push$h1".to_owned())]),
                Vec::new(),
                Linkage::internal(),
                "app::caller".to_owned(),
                JsItemPayload::encoded(JirItem {
                    body: caller_body,
                    origins: caller_origins,
                }),
            ),
        ],
        "p1_11_heap_skew",
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    );

    let (warm_table, _) = load_lazy_table(&[&obj_bytes]);
    let mut cold_table = warm_table.clone();
    let dcx = Sink::new();
    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let push_name = JsName::new("alloc_vec_push$h1".to_owned());
    let caller_name = JsName::new("app_caller$h1".to_owned());
    partition::decode_name_set(
        &dcx,
        &mut cold_table,
        std::slice::from_ref(&push_name),
        &opts,
    );
    assert!(warm_table[&push_name].jir.semantic().is_none());
    assert_eq!(
        cold_table[&push_name].jir.semantic(),
        Some(BodySemantic::Standard(StandardOperation::VecPush))
    );

    let std_ids: BTreeSet<u64> = [2u64].into_iter().collect();
    let enum_repr = EnumReprPlan::default();
    let pod_flat = PodFlatPlan::default();
    let tid_scope = BTreeSet::new();
    let miss_parts = vec![heap_probe::HeapMissPartition {
        part_idx: 0,
        heap_key: crate::link::partition::cache::HeapFactsKey::from_hash(Hash128::of(b"h")),
        ecast_key: crate::link::partition::cache::ErasedCastFactsKey::from_hash(Hash128::of(b"e")),
        flags: heap_probe::HeapMissFlags::NEED_HEAP,
        item_names: vec![caller_name.clone()],
    }];
    let warm_env = heap_probe::build_item_heap_key_env(
        &warm_table,
        &miss_parts,
        &std_ids,
        &enum_repr,
        &pod_flat,
        &tid_scope,
        None,
    );
    let cold_env = heap_probe::build_item_heap_key_env(
        &cold_table,
        &miss_parts,
        &std_ids,
        &enum_repr,
        &pod_flat,
        &tid_scope,
        None,
    );
    let k_pre = heap_probe::compute_item_heap_fact_key_s2(
        &caller_name,
        &warm_table[&caller_name],
        &warm_table,
        &warm_env,
    );
    let k_post = heap_probe::compute_item_heap_fact_key_s2(
        &caller_name,
        &cold_table[&caller_name],
        &cold_table,
        &cold_env,
    );
    assert!(k_pre.is_some());
    assert_eq!(
        k_pre, k_post,
        "ItemHeapFactKey must NOT skew between pre_probe (Encoded stdlib dep) and post-decode scan (Decoded StandardOperation dep)"
    );

    //    (b) `compute_heap_facts_key` must fall back to `semantic_hash` when an external dep lacks
    //        a valid `PhysicalSummary` (`valid_physical(summary) == None`), and must pin stdlib
    //        deps via `semantic_hash` even when `PhysicalSummary` is absent/present.
    let build_heap_key = |ext_sem_bytes: &[u8]| {
        let mut t = BTreeMap::new();
        let owner = fn_item(
            "owner_fn",
            "app",
            "app::owner_fn",
            &["ext_dep"],
            b"owner_v1",
            Some(base_thin(16)),
        );
        // `fn_item` constructs a summary with `physical: None` (`valid_physical == None`).
        let ext = fn_item(
            "ext_dep",
            "dep",
            "dep::ext_dep",
            &[],
            ext_sem_bytes,
            Some(base_thin(16)),
        );
        t.insert(owner.name.clone(), owner);
        t.insert(ext.name.clone(), ext);
        let reach: Vec<JsName> = t.keys().cloned().collect();
        let (entries, reach_index, _) = build_reachable_index(&t, &reach);
        let (part_ids, part_items, item_part) =
            partition_dense_entries(&entries, &opts, &CguPartitionMap::default());
        let scan = scan_summaries_dense(&t, &entries, &reach_index, &item_part, &std_ids, false);
        let view = Stage1ProgramView {
            table: &t,
            entries: &entries,
            reach_index: &reach_index,
            part_ids: &part_ids,
            part_items: &part_items,
            item_part: &item_part,
            opts: &opts,
        };
        let app_part = part_ids
            .iter()
            .position(|p| p.crate_name == "app")
            .expect("app partition") as u32;
        let hooks = BTreeSet::new();
        let h_opts = heap_probe::heap_facts_opts_digest(&opts, &std_ids);
        let ctx = HeapFactsProbeCtx {
            scan: &scan,
            all_custom_panic_hook_names: &hooks,
            part_repr_slice_hashes: None,
        };
        heap_probe::compute_heap_facts_key(&view, app_part, &std_ids, h_opts, &ctx).0
    };
    assert_ne!(
        build_heap_key(b"ext_v1"),
        build_heap_key(b"ext_v2"),
        "compute_heap_facts_key must fall back to semantic_hash when external dep has valid_physical == None"
    );

    // 2. `repr_probe`: whole-partition `compute_repr_facts_key` with `!part_has_host` must cover
    //    signature/semantic metadata of non-offered external `Fn` deps (`!is_offered_item`).
    let build_repr_key = |ext_js: &str| {
        let mut t = BTreeMap::new();
        let owner = fn_item(
            "owner_fn",
            "app",
            "app::owner_fn",
            &["ext_non_offered"],
            b"owner_v1",
            Some(base_thin(16)),
        );
        // Non-offered external `ItemKind::Fn` (no JIR body -> `!is_offered_item(dep, opts)`).
        let ext = LinkItem {
            name: JsName::new("ext_non_offered".to_owned()),
            kind: ItemKind::Fn,
            js: ext_js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: "dep::ext_non_offered".to_owned(),
            crate_name: "dep".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::Synthesized,
        };
        assert!(!slices::is_offered_item(&ext, &opts));
        t.insert(owner.name.clone(), owner);
        t.insert(ext.name.clone(), ext);
        let reach: Vec<JsName> = t.keys().cloned().collect();
        let (entries, reach_index, _) = build_reachable_index(&t, &reach);
        let (part_ids, part_items, item_part) =
            partition_dense_entries(&entries, &opts, &CguPartitionMap::default());
        let view = Stage1ProgramView {
            table: &t,
            entries: &entries,
            reach_index: &reach_index,
            part_ids: &part_ids,
            part_items: &part_items,
            item_part: &item_part,
            opts: &opts,
        };
        let app_part = part_ids
            .iter()
            .position(|p| p.crate_name == "app")
            .expect("app partition") as u32;
        let extra_roots = BTreeSet::new();
        let r_opts = repr_probe::repr_facts_opts_digest(&opts);
        repr_probe::compute_repr_facts_key(&view, app_part, r_opts, &extra_roots, false).0
    };
    assert_ne!(
        build_repr_key("function ext_non_offered() { return 1; }"),
        build_repr_key("function ext_non_offered() { return 2; }"),
        "whole-partition compute_repr_facts_key must fail closed on non-offered external Fn changes even when !part_has_host"
    );

    // 3. `str_prov`: `compute_strprov_snapshot_ctx_key` must distinguish `opts.optimizer()` /
    //    `PassConfig` changes (e.g. toggling `ast_dce`).
    let opts_full = Opts::for_profile(Profile::ReleaseSpeed);
    let opts_no_dce = match opts_full.optimizer() {
        OptimizerConfig::On {
            weight_alloc,
            thin_lto,
            ..
        } => opts_full.clone().with_optimizer(OptimizerConfig::On {
            passes: OptimizerPassMask::ALL.without(OptimizerPass::AstDce),
            weight_alloc,
            thin_lto,
        }),
        OptimizerConfig::Off { .. } => panic!("ReleaseSpeed must enable OptimizerConfig::On"),
    };
    assert_ne!(
        str_prov::compute_strprov_snapshot_ctx_key(&opts_full, &std_ids, false, false),
        str_prov::compute_strprov_snapshot_ctx_key(&opts_no_dce, &std_ids, false, false),
        "compute_strprov_snapshot_ctx_key must include opts.optimizer() / PassConfig (e.g. ast_dce)"
    );
}

#[test]
fn stage1_p2_3_react_import_detection_item_cap_and_single_cgu_bucket_count() {
    use mires_object::item::SynthesizedItem;
    use std::sync::Arc;

    let mk_import = |name: &str, debug_path: &str, synthesized: Option<SynthesizedItem>| LinkItem {
        name: JsName::new(name.to_owned()),
        kind: ItemKind::Import,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::fixed(JsName::new(name.to_owned())),
        debug_path: debug_path.to_owned(),
        crate_name: "generated".to_owned(),
        synthesized,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: LinkJir::Synthesized,
    };

    // 1. `is_react_import_item` prefers `SynthesizedItem::ExternImport { module, .. }`,
    //    falling back to `debug_path` ONLY when `synthesized.is_none()`.
    let ext_react = mk_import(
        "imp_react",
        "arbitrary/debug/path",
        Some(SynthesizedItem::ExternImport {
            module: "react/jsx-runtime".to_owned(),
            exported_name: "jsx".to_owned(),
        }),
    );
    let ext_compiler_rt = mk_import(
        "imp_rt",
        "arbitrary/debug/path",
        Some(SynthesizedItem::ExternImport {
            module: "react/compiler-runtime".to_owned(),
            exported_name: "c".to_owned(),
        }),
    );
    let ext_non_react_spoofed_debug = mk_import(
        "imp_other",
        "react",
        Some(SynthesizedItem::ExternImport {
            module: "preact".to_owned(),
            exported_name: "h".to_owned(),
        }),
    );
    let fallback_react = mk_import("imp_fb", "react", None);
    let fallback_other = mk_import("imp_fb_other", "lit-html", None);
    assert!(is_react_import_item(&ext_react));
    assert!(is_react_import_item(&ext_compiler_rt));
    assert!(
        !is_react_import_item(&ext_non_react_spoofed_debug),
        "must inspect ExternImport.module, not debug_path, when synthesized is Some"
    );
    assert!(is_react_import_item(&fallback_react));
    assert!(!is_react_import_item(&fallback_other));

    // 2. `partition_dense_entries_with_limit`: under `ReleaseFast`, all items of `app` coalesce
    //    into `CrateCoalesced` (`bucket: 0`) both within and above `max_full_strprov_items`.
    let mut table = BTreeMap::new();
    table.insert(ext_react.name.clone(), ext_react);
    for idx in 0..8 {
        let n = format!("app_fn_{idx:02}");
        let it = fn_item(
            &n,
            "app",
            &format!("app::{n}"),
            &[],
            n.as_bytes(),
            Some(base_thin(16)),
        );
        table.insert(it.name.clone(), it);
    }
    let reach: Vec<JsName> = table.keys().cloned().collect();
    let (entries, _, _) = build_reachable_index(&table, &reach);
    let rf_opts = Opts::for_profile(Profile::ReleaseFast);
    for limit in [16usize, 4usize] {
        let (pids, _, _) = buckets::partition_dense_entries_with_limit(
            &entries,
            &rf_opts,
            &CguPartitionMap::default(),
            limit,
        );
        let app_pids: Vec<&PartitionId> = pids.iter().filter(|p| p.crate_name == "app").collect();
        assert_eq!(
            app_pids.len(),
            1,
            "ReleaseFast must coalesce `app` into one CrateCoalesced partition (limit={limit})"
        );
        assert_eq!(app_pids[0].bucket, 0);
    }

    // 3. `single_object_crate`: 1 object-backed CGU + 1 fallback (`None`) item in the SAME crate
    //    must NOT split into 2 partitions; >= 2 distinct bit-31 CGU buckets are required.
    let mut interns = Interns::new();
    interns.intern_str("solo_only_cgu");
    let obj_bytes = mires_object::item::write_object(
        &[],
        "solo_only_cgu",
        &mires_object::item::ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    );
    let obj_cgu0 = Arc::new(
        mires_object::object::read(&obj_bytes)
            .expect("read dummy object")
            .expect("valid dummy object")
            .object,
    );
    let mut cgu = CguPartitionMap::default();
    cgu.register_object("prog.solo.deadbeef-cgu.0.rcgu.o", &obj_cgu0);

    let mut fn_with_obj = fn_item(
        "fn_obj",
        "solo",
        "solo::fn_obj",
        &[],
        b"obj",
        Some(base_thin(16)),
    );
    if let LinkJir::SummaryOnly { summary, .. } = &fn_with_obj.jir {
        fn_with_obj.jir = LinkJir::Encoded {
            summary: summary.clone(),
            object: Arc::clone(&obj_cgu0),
            linked_interns: None,
        };
    }
    let fn_no_obj = fn_item(
        "fn_synth",
        "solo",
        "solo::fn_synth",
        &[],
        b"synth",
        Some(base_thin(16)),
    );
    let mut solo_table = BTreeMap::new();
    solo_table.insert(fn_with_obj.name.clone(), fn_with_obj);
    solo_table.insert(fn_no_obj.name.clone(), fn_no_obj);
    let solo_reach: Vec<JsName> = solo_table.keys().cloned().collect();
    let (solo_entries, _, _) = build_reachable_index(&solo_table, &solo_reach);
    let rs_opts = Opts::for_profile(Profile::ReleaseSpeed);
    let (solo_pids, _, _) = partition_dense_entries(&solo_entries, &rs_opts, &cgu);
    assert_eq!(
        solo_pids.len(),
        1,
        "single CGU + None-object fallback item must NOT falsely trigger 2-CGU split: {solo_pids:?}"
    );
    assert_eq!(solo_pids[0].bucket, 0);
}

#[test]
fn partition_only_fat_decoupled_promotes_to_fat_observed_and_disables_native_string() {
    use mires_object::item::AllocatorProvider;

    let cache_dir = temp_cache_dir("part_only_fat_decoupled");
    let cache = PartitionCache::new(cache_dir.clone());
    let dcx = Sink::new();
    let cgu = CguPartitionMap::default();
    let opts = Opts::for_profile(Profile::ReleaseFast);

    let dec_bytes = make_fat_decoupled_obj("crate_dec", "rel_offset");

    // 1. Bounded run (`<= MAX_FULL_STRPROV_ITEMS`): resolves `StrProvState::FatDecoupled`,
    //    caches `strprov/*.state`, activates `WholeProgram` `FatRegion`, and preserves
    //    `NativeString`.
    let (mut t1, r1) = load_lazy_table(&[&dec_bytes]);
    for item in t1.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let runner_b1 = CountingStrProvLowerer::new();
    let plan_b1 = solve_stage1_full_with_mode(
        &mut t1,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r1,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner_b1,
        MAX_FULL_STRPROV_ITEMS,
    );
    assert_eq!(plan_b1.str_prov, StrProvState::FatDecoupled);
    assert!(plan_b1.b1_plan.may_run_fat_region());
    assert!(plan_b1.heap.native_string_enabled());

    // 2. Above `max_full_strprov_items` (`!b1_eligible` -> `ThinLtoB1Plan::PartitionOnly`):
    //    even though `strprov/*.state` hits with `StrProvState::FatDecoupled`, Stage 1 MUST
    //    fail closed by promoting `FatDecoupled -> FatObserved` BEFORE `solve_globals` and
    //    Stage 1c `HeapPlan` so `PartitionOnly` NEVER pairs `NativeString` with uniform
    //    `fat_str = true`.
    let (mut t2, r2) = load_lazy_table(&[&dec_bytes]);
    for item in t2.values_mut() {
        item.allocator_provider = AllocatorProvider::Default;
    }
    let runner_po = CountingStrProvLowerer::new();
    let plan_po = solve_stage1_full_with_mode(
        &mut t2,
        Stage1RunInput {
            dcx: &dcx,
            reachable: &r2,
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            bigint_prefix: None,
            cgu_map: &cgu,
            cache: Some(&cache),
            ram_caches: None,
        },
        StrProvenanceMode::Auto,
        &runner_po,
        0,
    );
    assert_eq!(plan_po.b1_plan, ThinLtoB1Plan::PartitionOnly);
    assert!(!plan_po.b1_plan.may_run_fat_region());
    assert_eq!(
        plan_po.str_prov,
        StrProvState::FatObserved,
        "PartitionOnly must promote FatDecoupled -> FatObserved fail-closed"
    );
    assert!(plan_po.fat_str());
    assert!(
        !plan_po.heap.native_string_enabled(),
        "PartitionOnly with fat_str=true must disable NativeString"
    );

    std::fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
}

#[test]
fn stage1_import_cap_prioritizes_same_crate_siblings_and_scales_for_large_partitions() {
    assert_eq!(MAX_PARTITION_ITEMS, 4_096);
    assert_eq!(ImportThresholds::COMPACT.effective_max_imports(100), 256);
    assert_eq!(ImportThresholds::COMPACT.effective_max_imports(1_024), 256);
    assert_eq!(ImportThresholds::COMPACT.effective_max_imports(1_025), 384);
    assert_eq!(ImportThresholds::SIZE.effective_max_imports(100), 512);
    assert_eq!(ImportThresholds::FAST.effective_max_imports(100), 1_024);
    assert_eq!(ImportThresholds::SPEED.effective_max_imports(100), 2_048);

    let candidates = vec![
        slices::ImportCandidateIdx {
            callee_idx: 1,
            flags: slices::ImportFlags::default(),
            est_bytes: 20,
            sole_root: NO_SOLE_CALLER,
            parent_import: None,
        },
        slices::ImportCandidateIdx {
            callee_idx: 2,
            flags: slices::ImportFlags::from_bits(slices::ImportFlags::SAME_CRATE),
            est_bytes: 120,
            sole_root: NO_SOLE_CALLER,
            parent_import: None,
        },
        slices::ImportCandidateIdx {
            callee_idx: 3,
            flags: slices::ImportFlags::from_bits(slices::ImportFlags::IN_LOOP),
            est_bytes: 200,
            sole_root: NO_SOLE_CALLER,
            parent_import: None,
        },
    ];
    let kept = slices::cap_hop_candidates(candidates, 2);
    let kept_ids: Vec<u32> = kept.into_iter().map(|c| c.callee_idx).collect();
    assert_eq!(
        kept_ids,
        vec![2, 3],
        "in_loop must still rank first, and same-crate sibling must outrank external peer"
    );
}
