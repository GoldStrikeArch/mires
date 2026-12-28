//! Unit tests for baseline partition keys, meta probes, witness hints, and cache splicing.

use super::baseline::{PartitionedSession, Stage1Planned};
use super::cache::CachedPartition;
use super::keys::{compute_content_key, compute_full_key, opts_hash};
use super::lane::accept_cached_partition;
use super::*;
use crate::item::{ItemMap, Linkage};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{Body, BodySemantic, Terminator};
use mires_object::jir::summary::{ItemSummary, ThinFlags};
use mires_object::jir::types::{TypeId, TypeKind};

fn synthetic_summary_item(
    name: &str,
    crate_name: &str,
    debug_path: &str,
    refs: &[&str],
    semantic_hash: Hash128,
) -> LinkItem {
    let js_name = JsName::new(name.to_owned());
    let summary = ItemSummary::synthetic_available(js_name.clone(), None)
        .with_hashes(semantic_hash, semantic_hash);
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
        allocator_provider: Default::default(),
        jir: LinkJir::from_summary(summary),
    }
}

#[test]
fn module_prefix_extracts_first_two_segments() {
    assert_eq!(
        module_prefix("sqlparser::parser::Parser::parse_expr"),
        "sqlparser::parser"
    );
    assert_eq!(module_prefix("sqlparser::parser"), "sqlparser::parser");
    assert_eq!(module_prefix("main"), "main");
    assert_eq!(module_prefix(""), "");
}

#[test]
fn partition_id_and_content_key_are_edit_stable_across_unrelated_modules_and_crates() {
    let opts = Opts::default();
    let opts_digest = opts_hash(&opts);

    // Pick two module names in `crate_a` that land in distinct buckets, plus `crate_b`.
    let mod_x = "crate_a::alpha";
    let mod_y = (0..64)
        .map(|i| format!("crate_a::mod_y_{i}"))
        .find(|candidate| {
            let a = synthetic_summary_item(
                "a",
                "crate_a",
                &format!("{mod_x}::f1"),
                &[],
                Hash128::of(b"a"),
            );
            let b = synthetic_summary_item(
                "b",
                "crate_a",
                &format!("{candidate}::g1"),
                &[],
                Hash128::of(b"b"),
            );
            partition_id_for(&a) != partition_id_for(&b)
        })
        .expect("distinct bucket exists within 64 candidates");

    let mut table_before = BTreeMap::new();
    let x1 = synthetic_summary_item(
        "x1$h1",
        "crate_a",
        &format!("{mod_x}::f1"),
        &["b1$h3"],
        Hash128::of(b"x1"),
    );
    let y1 = synthetic_summary_item(
        "y1$h2",
        "crate_a",
        &format!("{mod_y}::g1"),
        &["b1$h3"],
        Hash128::of(b"y1"),
    );
    let b1 = synthetic_summary_item(
        "b1$h3",
        "crate_b",
        "crate_b::util::helper",
        &[],
        Hash128::of(b"b1"),
    );
    let pid_x = partition_id_for(&x1);
    let pid_y = partition_id_for(&y1);
    let pid_b = partition_id_for(&b1);
    assert_ne!(pid_x, pid_y);
    assert_ne!(pid_x, pid_b);

    for item in [x1, y1, b1] {
        table_before.insert(item.name.clone(), item);
    }
    let no_std = BTreeSet::new();
    let reach_before: Vec<JsName> = table_before.keys().cloned().collect();
    let parts_before = partition_items(&table_before, &reach_before);
    let key_y_before = compute_content_key(
        &pid_y,
        &parts_before[&pid_y],
        &table_before,
        &opts,
        opts_digest,
        &no_std,
    );
    let key_b_before = compute_content_key(
        &pid_b,
        &parts_before[&pid_b],
        &table_before,
        &opts,
        opts_digest,
        &no_std,
    );

    // Add and remove items in crate_a::mod_x; neither crate_a::mod_y nor crate_b may shift.
    let mut table_after = table_before.clone();
    let x2 = synthetic_summary_item(
        "x2$h4",
        "crate_a",
        &format!("{mod_x}::f2"),
        &[],
        Hash128::of(b"x2"),
    );
    table_after.insert(x2.name.clone(), x2);
    let reach_after: Vec<JsName> = table_after.keys().cloned().collect();
    let parts_after = partition_items(&table_after, &reach_after);

    assert_eq!(parts_before[&pid_y], parts_after[&pid_y]);
    assert_eq!(parts_before[&pid_b], parts_after[&pid_b]);
    assert_eq!(
        compute_content_key(
            &pid_y,
            &parts_after[&pid_y],
            &table_after,
            &opts,
            opts_digest,
            &no_std,
        ),
        key_y_before,
        "adding item in crate_a::mod_x must not change crate_a::mod_y content_key"
    );
    assert_eq!(
        compute_content_key(
            &pid_b,
            &parts_after[&pid_b],
            &table_after,
            &opts,
            opts_digest,
            &no_std,
        ),
        key_b_before,
        "adding item in crate_a::mod_x must not change crate_b content_key"
    );
}

#[test]
fn keys_invalidate_on_semantic_hash_opts_and_fat_str_changes() {
    let opts = Opts::default();
    let opts_digest = opts_hash(&opts);
    let no_std = BTreeSet::new();

    let mut table = BTreeMap::new();
    let f1 = synthetic_summary_item(
        "f1$h1",
        "app",
        "app::core::run",
        &[],
        Hash128::of(b"body-v1"),
    );
    let pid = partition_id_for(&f1);
    let names = vec![f1.name.clone()];
    table.insert(f1.name.clone(), f1);

    let key_v1 = compute_content_key(&pid, &names, &table, &opts, opts_digest, &no_std);

    // 1. Semantic hash change invalidates `content_key`.
    let mut table_v2 = table.clone();
    table_v2.insert(
        JsName::new("f1$h1".to_owned()),
        synthetic_summary_item(
            "f1$h1",
            "app",
            "app::core::run",
            &[],
            Hash128::of(b"body-v2"),
        ),
    );
    let key_v2 = compute_content_key(&pid, &names, &table_v2, &opts, opts_digest, &no_std);
    assert_ne!(key_v1, key_v2);

    // 2. Lowering-affecting option change invalidates `content_key` across all ECMA targets.
    let opts_es2018 = opts.clone().with_ecma_target(EcmaTarget::Es2018);
    let key_es2018 = compute_content_key(
        &pid,
        &names,
        &table,
        &opts_es2018,
        opts_hash(&opts_es2018),
        &no_std,
    );
    let opts_es2020 = opts.with_ecma_target(EcmaTarget::Es2020);
    let key_es2020 = compute_content_key(
        &pid,
        &names,
        &table,
        &opts_es2020,
        opts_hash(&opts_es2020),
        &no_std,
    );
    assert_ne!(key_v1, key_es2018);
    assert_ne!(key_v1, key_es2020);
    assert_ne!(key_es2018, key_es2020);

    // 2b. Every `EnvKnob::in_cache_key()` codegen switch invalidates `opts_hash_with_env`,
    // while cache-policy / diagnostic switches leave it unchanged.
    let base_env_hash = opts_hash_with_env(&opts_es2020, &crate::env::LinkEnv::default());
    for &knob in crate::env::EnvKnob::ALL {
        let mut map = BTreeMap::new();
        map.insert(knob, "1".to_owned());
        let env = crate::env::LinkEnv::from_map(map);
        let h = opts_hash_with_env(&opts_es2020, &env);
        if knob.in_cache_key() {
            assert_ne!(
                h, base_env_hash,
                "cache-keyed knob {knob} must invalidate partition opts_hash"
            );
        } else {
            assert_eq!(
                h, base_env_hash,
                "non-cache-keyed knob {knob} must not invalidate partition opts_hash"
            );
        }
    }

    // 3. `fat_str` / `track_panic_unwind` / `ecma_target` change invalidates `full_key`.
    let plan_prim = GlobalPlan::Baseline(BaselinePlan {
        fat_str: false,
        track_panic_unwind: false,
        ecma_target: EcmaTarget::Latest,
        bigint_prefix: None,
        bstr_bytes_enabled: true,
    });
    let plan_es2020 = GlobalPlan::Baseline(BaselinePlan {
        fat_str: false,
        track_panic_unwind: false,
        ecma_target: EcmaTarget::Es2020,
        bigint_prefix: None,
        bstr_bytes_enabled: true,
    });
    let plan_es2018 = GlobalPlan::Baseline(BaselinePlan {
        fat_str: false,
        track_panic_unwind: false,
        ecma_target: EcmaTarget::Es2018,
        bigint_prefix: None,
        bstr_bytes_enabled: true,
    });
    let plan_fat = GlobalPlan::Baseline(BaselinePlan {
        fat_str: true,
        track_panic_unwind: false,
        ecma_target: EcmaTarget::Latest,
        bigint_prefix: None,
        bstr_bytes_enabled: true,
    });
    let plan_unwind = GlobalPlan::Baseline(BaselinePlan {
        fat_str: false,
        track_panic_unwind: true,
        ecma_target: EcmaTarget::Latest,
        bigint_prefix: None,
        bstr_bytes_enabled: true,
    });
    let full_prim = compute_full_key(key_v1, &plan_prim, None);
    let full_es2020 = compute_full_key(key_v1, &plan_es2020, None);
    let full_es2018 = compute_full_key(key_v1, &plan_es2018, None);
    let full_fat = compute_full_key(key_v1, &plan_fat, None);
    let full_unwind = compute_full_key(key_v1, &plan_unwind, None);
    assert_ne!(full_prim, full_es2020);
    assert_ne!(full_prim, full_es2018);
    assert_ne!(full_es2020, full_es2018);
    assert_ne!(full_prim, full_fat);
    assert_ne!(full_prim, full_unwind);
    assert_ne!(full_fat, full_unwind);
}

#[test]
fn stage1_thin_summary_ignores_core_alloc_monos_in_downstream_crate_and_triggers_on_user_sink() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use mires_object::jir::semantic::{DefinitionId, InlineHint, ItemId};
    use mires_object::jir::summary::{ThinFlags, ThinFnSummary, ThinSummary, ThinSummaryKind};

    const CORE_CRATE_ID: u64 = 0x1010_2020_3030_4040;
    const ALLOC_CRATE_ID: u64 = 0x5050_6060_7070_8080;
    const SQLPARSER_CRATE_ID: u64 = 0x9090_a0a0_b0b0_c0c0;

    struct CountingLowerer {
        full_calls: AtomicUsize,
        full_fat_str: bool,
    }

    impl BaselineLowerer for CountingLowerer {
        fn analyze_stage1_full(
            &self,
            _table: &BTreeMap<JsName, LinkItem>,
            _live: &BTreeSet<JsName>,
            _offered_names: &[JsName],
            _opts: &Opts,
        ) -> Stage1FullAnalysis {
            self.full_calls.fetch_add(1, Ordering::Relaxed);
            Stage1FullAnalysis {
                funcs: BTreeMap::new(),
                fat_str: self.full_fat_str,
                trigger_funcs: BTreeSet::new(),
                str_prov_witnesses: Vec::new(),
                track_panic_unwind: false,
            }
        }

        fn probe_item_meta_facts(
            &self,
            _table: &BTreeMap<JsName, LinkItem>,
            _names: &[JsName],
            _opts: &Opts,
        ) -> BTreeMap<JsName, Option<ItemMetaFacts>> {
            BTreeMap::new()
        }

        fn lower_miss_batch(&self, _input: MissBatchInput<'_>) -> MissBatchOutput {
            MissBatchOutput {
                cached_items: BTreeMap::new(),
                outcomes: BTreeMap::new(),
                declined_items: BTreeSet::new(),
                synthesized_names: BTreeSet::new(),
                hoisted_consts_by_item: BTreeMap::new(),
                meta_by_item: BTreeMap::new(),
                added_items: false,
            }
        }
    }

    let mk_thin_item = |name: &str,
                        emitting_crate: &str,
                        defining_crate_id: u64,
                        local_hash: u64,
                        debug_path: &str,
                        flags: ThinFlags| {
        let js_name = JsName::new(name.to_owned());
        let h = Hash128::of(name.as_bytes());
        let thin = ThinSummary::new(
            flags,
            32,
            ThinSummaryKind::Function(ThinFnSummary {
                inline_hint: InlineHint::None,
                block_count: 1,
                op_count: 2,
                param_count: 0,
                call_edges: Vec::new(),
                dyn_disqualified_traits: Vec::new(),
                enum_escape_types: Vec::new(),
                drop_glue_ty: None,
            }),
        );
        let summary = ItemSummary::synthetic_available(
            js_name.clone(),
            Some(ItemId {
                definition: DefinitionId {
                    crate_id: defining_crate_id,
                    local_hash,
                },
                instantiation: u128::from(local_hash),
            }),
        )
        .with_hashes(h, h)
        .with_class(ItemClass::SCALAR_LEAF)
        .with_thin(Some(thin));
        LinkItem {
            name: js_name,
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: debug_path.to_owned(),
            crate_name: emitting_crate.to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_summary(summary),
        }
    };

    let mut table = BTreeMap::new();
    for it in [
        mk_thin_item(
            "core_anchor",
            "core",
            CORE_CRATE_ID,
            1,
            "core::panicking::panic",
            ThinFlags::EMPTY,
        ),
        mk_thin_item(
            "alloc_anchor",
            "alloc",
            ALLOC_CRATE_ID,
            2,
            "alloc::raw_vec::capacity_overflow",
            ThinFlags::EMPTY,
        ),
        mk_thin_item(
            "core_str_mono",
            "sqlparser",
            CORE_CRATE_ID,
            3,
            "core::str::<impl str>::as_ptr",
            ThinFlags::HAS_STR_PROV_SINK,
        ),
        mk_thin_item(
            "alloc_to_string_mono",
            "sqlparser",
            ALLOC_CRATE_ID,
            4,
            "<T as alloc::string::ToString>::to_string",
            ThinFlags::HAS_STR_PROV_SINK,
        ),
        mk_thin_item(
            "sqlparser_parse",
            "sqlparser",
            SQLPARSER_CRATE_ID,
            5,
            "sqlparser::parser::Parser::parse_sql",
            ThinFlags::EMPTY,
        ),
    ] {
        table.insert(it.name.clone(), it);
    }

    let ids = discover_core_and_alloc_crate_ids(&table);
    assert!(ids.contains(&CORE_CRATE_ID));
    assert!(ids.contains(&ALLOC_CRATE_ID));
    assert!(!ids.contains(&SQLPARSER_CRATE_ID));
    assert!(is_core_or_alloc_item(
        &table[&JsName::new("core_str_mono".to_owned())],
        &ids
    ));
    assert!(is_core_or_alloc_item(
        &table[&JsName::new("alloc_to_string_mono".to_owned())],
        &ids
    ));
    assert!(!is_core_or_alloc_item(
        &table[&JsName::new("sqlparser_parse".to_owned())],
        &ids
    ));

    let cache_dir = std::env::temp_dir().join(format!(
        "mires_partition_s2_core_alloc_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let opts = Opts::default();
    let dcx = Sink::new();

    // 1. Clean user code + stdlib monomorphizations in `sqlparser` resolves `fat_str = false`
    // directly from S2 without ever running `stage1_full`.
    let reachable_clean: Vec<JsName> = table.keys().cloned().collect();
    let runner_clean = CountingLowerer {
        full_calls: AtomicUsize::new(0),
        full_fat_str: true,
    };
    let empty_cgu = CguPartitionMap::default();
    let mut table_clean = table.clone();
    let planned_clean = PartitionedSession::new(
        &dcx,
        &mut table_clean,
        &reachable_clean,
        &opts,
        &cache_dir,
        &empty_cgu,
    )
    .plan_stage1(&runner_clean);
    assert!(!planned_clean.plan.fat_str);
    assert_eq!(
        runner_clean.full_calls.load(Ordering::Relaxed),
        0,
        "core/alloc monomorphizations in sqlparser must NOT trigger stage1_full"
    );

    // 2. Non-stdlib user function with `HAS_STR_PROV_SINK` MUST fall through to `stage1_full`.
    let mut table_sink = table;
    let user_sink = mk_thin_item(
        "sqlparser_user_sink",
        "sqlparser",
        SQLPARSER_CRATE_ID,
        6,
        "sqlparser::tokenizer::span_offset",
        ThinFlags::HAS_STR_PROV_SINK,
    );
    table_sink.insert(user_sink.name.clone(), user_sink);
    let reachable_sink: Vec<JsName> = table_sink.keys().cloned().collect();
    let runner_sink = CountingLowerer {
        full_calls: AtomicUsize::new(0),
        full_fat_str: true,
    };
    let planned_sink = PartitionedSession::new(
        &dcx,
        &mut table_sink,
        &reachable_sink,
        &opts,
        &cache_dir,
        &empty_cgu,
    )
    .plan_stage1(&runner_sink);
    assert!(planned_sink.plan.fat_str);
    assert_eq!(
        runner_sink.full_calls.load(Ordering::Relaxed),
        1,
        "non-stdlib user function with HAS_STR_PROV_SINK must trigger stage1_full"
    );

    // 3. Colliding fake crate_id (`0` or shared `1`) must never classify non-stdlib items as std.
    let mut colliding = BTreeMap::new();
    colliding.insert(
        JsName::new("fake_core".to_owned()),
        mk_thin_item(
            "fake_core",
            "core",
            1,
            10,
            "core::str::len",
            ThinFlags::EMPTY,
        ),
    );
    colliding.insert(
        JsName::new("fake_app".to_owned()),
        mk_thin_item(
            "fake_app",
            "app",
            1,
            11,
            "app::core::run",
            ThinFlags::HAS_STR_PROV_SINK,
        ),
    );
    let colliding_ids = discover_core_and_alloc_crate_ids(&colliding);
    assert!(
        !colliding_ids.contains(&1),
        "colliding crate_id claimed by app::core::run must be excluded"
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
}

struct ThinTestFnSpec<'a> {
    name: &'a str,
    crate_name: &'a str,
    crate_id: u64,
    local_hash: u64,
    debug_path: &'a str,
    refs: &'a [&'a str],
    sem_tag: &'a [u8],
    flags: ThinFlags,
    params: u16,
}

fn mk_thin_test_fn(spec: ThinTestFnSpec<'_>) -> LinkItem {
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId};
    use mires_object::jir::summary::{ThinFnSummary, ThinSummary, ThinSummaryKind};

    let js_name = JsName::new(spec.name.to_owned());
    let h = Hash128::of(spec.sem_tag);
    let thin = ThinSummary::new(
        spec.flags,
        32,
        ThinSummaryKind::Function(ThinFnSummary {
            inline_hint: InlineHint::None,
            block_count: 1,
            op_count: 2,
            param_count: spec.params as u8,
            call_edges: Vec::new(),
            dyn_disqualified_traits: Vec::new(),
            enum_escape_types: Vec::new(),
            drop_glue_ty: None,
        }),
    );
    let summary = ItemSummary::synthetic_available(
        js_name.clone(),
        Some(ItemId {
            definition: DefinitionId {
                crate_id: spec.crate_id,
                local_hash: spec.local_hash,
            },
            instantiation: u128::from(spec.local_hash),
        }),
    )
    .with_hashes(h, h)
    .with_abi(Some(AbiSignature {
        parameters: spec.params,
        ..AbiSignature::default()
    }))
    .with_class(ItemClass::SCALAR_LEAF)
    .with_thin(Some(thin));
    LinkItem {
        name: js_name,
        kind: ItemKind::Fn,
        js: String::new(),
        refs: spec
            .refs
            .iter()
            .map(|r| JsName::new((*r).to_owned()))
            .collect(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: spec.debug_path.to_owned(),
        crate_name: spec.crate_name.to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: LinkJir::from_summary(summary),
    }
}

struct StubWitnessLowerer {
    full_calls: std::sync::atomic::AtomicUsize,
    full_fat_str: std::sync::atomic::AtomicBool,
    witness_funcs: Vec<BTreeSet<JsName>>,
}

impl BaselineLowerer for StubWitnessLowerer {
    fn analyze_stage1_full(
        &self,
        _table: &BTreeMap<JsName, LinkItem>,
        _live: &BTreeSet<JsName>,
        _offered_names: &[JsName],
        _opts: &Opts,
    ) -> Stage1FullAnalysis {
        use std::sync::atomic::Ordering;
        self.full_calls.fetch_add(1, Ordering::Relaxed);
        let fat_str = self.full_fat_str.load(Ordering::Relaxed);
        Stage1FullAnalysis {
            funcs: BTreeMap::new(),
            fat_str,
            trigger_funcs: BTreeSet::new(),
            str_prov_witnesses: if fat_str {
                self.witness_funcs.clone()
            } else {
                Vec::new()
            },
            track_panic_unwind: false,
        }
    }

    fn probe_item_meta_facts(
        &self,
        _table: &BTreeMap<JsName, LinkItem>,
        _names: &[JsName],
        _opts: &Opts,
    ) -> BTreeMap<JsName, Option<ItemMetaFacts>> {
        BTreeMap::new()
    }

    fn lower_miss_batch(&self, _input: MissBatchInput<'_>) -> MissBatchOutput {
        MissBatchOutput {
            cached_items: BTreeMap::new(),
            outcomes: BTreeMap::new(),
            declined_items: BTreeSet::new(),
            synthesized_names: BTreeSet::new(),
            hoisted_consts_by_item: BTreeMap::new(),
            meta_by_item: BTreeMap::new(),
            added_items: false,
        }
    }
}

#[test]
fn stage1_monotonic_fat_str_witness_skips_full_on_unrelated_edit_and_invalidates_on_witness_edit() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const CORE_CRATE_ID: u64 = 0x1111_2222_3333_4444;
    const APP_CRATE_ID: u64 = 0x9999_aaaa_bbbb_cccc;

    let trigger_probe = mk_thin_test_fn(ThinTestFnSpec {
        name: "app_trigger",
        crate_name: "app",
        crate_id: APP_CRATE_ID,
        local_hash: 2,
        debug_path: "app::locator::span_offset",
        refs: &["core_as_ptr"],
        sem_tag: b"trigger-v1",
        flags: ThinFlags::HAS_STR_PROV_SINK,
        params: 2,
    });
    let trigger_pid = partition_id_for(&trigger_probe);
    let leaf_mod = (0..64)
        .map(|i| format!("app::leaf_{i}"))
        .find(|cand| {
            let probe = mk_thin_test_fn(ThinTestFnSpec {
                name: "app_leaf",
                crate_name: "app",
                crate_id: APP_CRATE_ID,
                local_hash: 3,
                debug_path: &format!("{cand}::unrelated"),
                refs: &[],
                sem_tag: b"leaf-v1",
                flags: ThinFlags::EMPTY,
                params: 1,
            });
            partition_id_for(&probe) != trigger_pid
        })
        .expect("distinct partition bucket exists within 64 candidates");

    let mut table = BTreeMap::new();
    for it in [
        mk_thin_test_fn(ThinTestFnSpec {
            name: "core_as_ptr",
            crate_name: "core",
            crate_id: CORE_CRATE_ID,
            local_hash: 1,
            debug_path: "core::str::<impl str>::as_ptr",
            refs: &[],
            sem_tag: b"core-v1",
            flags: ThinFlags::HAS_STR_PROV_SINK,
            params: 1,
        }),
        trigger_probe,
        mk_thin_test_fn(ThinTestFnSpec {
            name: "app_leaf",
            crate_name: "app",
            crate_id: APP_CRATE_ID,
            local_hash: 3,
            debug_path: &format!("{leaf_mod}::unrelated"),
            refs: &[],
            sem_tag: b"leaf-v1",
            flags: ThinFlags::EMPTY,
            params: 1,
        }),
    ] {
        table.insert(it.name.clone(), it);
    }
    let reachable: Vec<JsName> = table.keys().cloned().collect();

    let cache_dir = std::env::temp_dir().join(format!(
        "mires_partition_monotonic_witness_test_{}",
        std::process::id()
    ));
    if cache_dir.exists() {
        std::fs::remove_dir_all(&cache_dir).expect("clean stale temp dir");
    }
    let opts = Opts::default();
    let dcx = Sink::new();

    let witness_set: BTreeSet<JsName> = [
        JsName::new("app_trigger".to_owned()),
        JsName::new("core_as_ptr".to_owned()),
    ]
    .into_iter()
    .collect();
    let runner = StubWitnessLowerer {
        full_calls: AtomicUsize::new(0),
        full_fat_str: AtomicBool::new(true),
        witness_funcs: vec![witness_set],
    };

    let empty_cgu = CguPartitionMap::default();

    // 1. Cold run: no cached witness yet -> runs `stage1_full` once and persists witness.
    let mut t1 = table.clone();
    let p1 = PartitionedSession::new(&dcx, &mut t1, &reachable, &opts, &cache_dir, &empty_cgu)
        .plan_stage1(&runner);
    assert!(p1.plan.fat_str);
    assert_eq!(runner.full_calls.load(Ordering::Relaxed), 1);

    // 2. Edit unrelated leaf partition: `prog_key` changes, yet witness partitions match ->
    // skips `stage1_full` completely.
    let mut t2 = table;
    t2.insert(
        JsName::new("app_leaf".to_owned()),
        mk_thin_test_fn(ThinTestFnSpec {
            name: "app_leaf",
            crate_name: "app",
            crate_id: APP_CRATE_ID,
            local_hash: 3,
            debug_path: &format!("{leaf_mod}::unrelated"),
            refs: &[],
            sem_tag: b"leaf-v2-edited",
            flags: ThinFlags::EMPTY,
            params: 1,
        }),
    );
    let p2 = PartitionedSession::new(&dcx, &mut t2, &reachable, &opts, &cache_dir, &empty_cgu)
        .plan_stage1(&runner);
    assert!(p2.plan.fat_str);
    assert_eq!(
        runner.full_calls.load(Ordering::Relaxed),
        1,
        "unrelated leaf edit must hit monotonic fat_str witness and skip stage1_full"
    );

    // 3. Edit the witness partition itself: witness invalidates and `stage1_full` re-runs.
    runner.full_fat_str.store(false, Ordering::Relaxed);
    let mut t3 = t2;
    t3.insert(
        JsName::new("app_trigger".to_owned()),
        mk_thin_test_fn(ThinTestFnSpec {
            name: "app_trigger",
            crate_name: "app",
            crate_id: APP_CRATE_ID,
            local_hash: 2,
            debug_path: "app::locator::span_offset",
            refs: &["core_as_ptr"],
            sem_tag: b"trigger-v2-edited",
            flags: ThinFlags::HAS_STR_PROV_SINK,
            params: 2,
        }),
    );
    let p3 = PartitionedSession::new(&dcx, &mut t3, &reachable, &opts, &cache_dir, &empty_cgu)
        .plan_stage1(&runner);
    assert!(!p3.plan.fat_str);
    assert_eq!(
        runner.full_calls.load(Ordering::Relaxed),
        2,
        "editing a witness partition must invalidate the witness and re-run stage1_full"
    );

    if cache_dir.exists() {
        std::fs::remove_dir_all(&cache_dir).expect("clean temp dir");
    }
}

#[test]
fn per_partition_type_id_epoch_isolates_unrelated_leaf_edits_from_type_id_partitions() {
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    let mut base = BTreeMap::new();
    let dep_check = mk_thin_test_fn(ThinTestFnSpec {
        name: "dep_any_check",
        crate_name: "dep_crate",
        crate_id: 0x2001,
        local_hash: 1,
        debug_path: "dep_crate::any::check",
        refs: &["core_tid_of"],
        sem_tag: b"dep-v1",
        flags: ThinFlags::HAS_TYPE_ID,
        params: 1,
    });
    let dep_pid = partition_id_for(&dep_check);
    let leaf_bench = mk_thin_test_fn(ThinTestFnSpec {
        name: "app_leaf_bench",
        crate_name: "app_crate",
        crate_id: 0x3001,
        local_hash: 2,
        debug_path: "app_crate::bench::run",
        refs: &[],
        sem_tag: b"leaf-v1",
        flags: ThinFlags::EMPTY,
        params: 0,
    });
    let leaf_pid = partition_id_for(&leaf_bench);
    let core_tid = mk_thin_test_fn(ThinTestFnSpec {
        name: "core_tid_of",
        crate_name: "core",
        crate_id: 0x1001,
        local_hash: 3,
        debug_path: "core::any::type_id_of",
        refs: &[],
        sem_tag: b"tid-v1",
        flags: ThinFlags::HAS_TYPE_ID,
        params: 0,
    });
    for it in [dep_check, leaf_bench, core_tid] {
        base.insert(it.name.clone(), it);
    }
    let reachable: Vec<JsName> = base.keys().cloned().collect();
    let cache_dir = std::env::temp_dir().join(format!(
        "mires_partition_typeid_epoch_test_{}",
        std::process::id()
    ));
    if cache_dir.exists() {
        std::fs::remove_dir_all(&cache_dir).expect("clean stale temp dir");
    }
    let opts = Opts::default();
    let dcx = Sink::new();
    let runner = StubWitnessLowerer {
        full_calls: AtomicUsize::new(0),
        full_fat_str: AtomicBool::new(false),
        witness_funcs: Vec::new(),
    };

    let full_key_of = |planned: &Stage1Planned<'_>, pid: &PartitionId| -> FullKey {
        planned
            .partitions
            .iter()
            .find(|r| &r.slice.partition == pid)
            .expect("partition present")
            .slice
            .full_key
    };

    let empty_cgu = CguPartitionMap::default();
    let mut t1 = base.clone();
    let p1 = PartitionedSession::new(&dcx, &mut t1, &reachable, &opts, &cache_dir, &empty_cgu)
        .plan_stage1(&runner);
    let dep_k1 = full_key_of(&p1, &dep_pid);
    let leaf_k1 = full_key_of(&p1, &leaf_pid);

    // Editing an unrelated 0-arg leaf function must NOT invalidate `dep_crate::any::check`.
    let mut t2 = base.clone();
    t2.insert(
        JsName::new("app_leaf_bench".to_owned()),
        mk_thin_test_fn(ThinTestFnSpec {
            name: "app_leaf_bench",
            crate_name: "app_crate",
            crate_id: 0x3001,
            local_hash: 2,
            debug_path: "app_crate::bench::run",
            refs: &[],
            sem_tag: b"leaf-v2-edited",
            flags: ThinFlags::EMPTY,
            params: 0,
        }),
    );
    let p2 = PartitionedSession::new(&dcx, &mut t2, &reachable, &opts, &cache_dir, &empty_cgu)
        .plan_stage1(&runner);
    assert_eq!(
        full_key_of(&p2, &dep_pid),
        dep_k1,
        "unrelated 0-arg leaf edit must not invalidate TypeId-using upstream partitions"
    );
    assert_ne!(full_key_of(&p2, &leaf_pid), leaf_k1);

    // Editing the 0-arg `TypeId` callee actually called by `dep_crate::any::check` MUST
    // invalidate `dep_crate::any::check`.
    let mut t3 = base;
    t3.insert(
        JsName::new("core_tid_of".to_owned()),
        mk_thin_test_fn(ThinTestFnSpec {
            name: "core_tid_of",
            crate_name: "core",
            crate_id: 0x1001,
            local_hash: 3,
            debug_path: "core::any::type_id_of",
            refs: &[],
            sem_tag: b"tid-v2-edited",
            flags: ThinFlags::HAS_TYPE_ID,
            params: 0,
        }),
    );
    let p3 = PartitionedSession::new(&dcx, &mut t3, &reachable, &opts, &cache_dir, &empty_cgu)
        .plan_stage1(&runner);
    assert_ne!(
        full_key_of(&p3, &dep_pid),
        dep_k1,
        "editing an actual 0-arg callee must invalidate dependent TypeId-using partitions"
    );

    if cache_dir.exists() {
        std::fs::remove_dir_all(&cache_dir).expect("clean temp dir");
    }
}

#[test]
fn needs_origins_skips_minified_release_fast_without_source_map_or_report() {
    use crate::opts::{MinifyMode, Profile};

    let rf = Opts::for_profile(Profile::ReleaseFast)
        .with_source_map(false)
        .with_optimization_report(None);
    assert!(rf.minify().is_enabled());
    assert!(rf.is_optimized());
    assert!(!needs_origins(&rf));
    assert_eq!(origin_policy(&rf), OriginPolicy::None);

    let rf_sm = rf.clone().with_source_map(true);
    assert!(needs_origins(&rf_sm));
    assert_eq!(origin_policy(&rf_sm), OriginPolicy::All);

    let rf_unmin = rf.clone().with_minify(MinifyMode::Off);
    assert!(needs_origins(&rf_unmin));
    assert_eq!(origin_policy(&rf_unmin), OriginPolicy::All);

    let rf_report = rf.with_optimization_report(Some("/out/report.json".to_owned()));
    assert!(needs_origins(&rf_report));
    assert_eq!(origin_policy(&rf_report), OriginPolicy::All);

    let dev_min = Opts::for_profile(Profile::Dev)
        .with_minify(MinifyMode::Locals)
        .with_source_map(false);
    assert!(!needs_origins(&dev_min));
    assert_eq!(origin_policy(&dev_min), OriginPolicy::None);
}

#[test]
fn extract_stable_cgu_tag_handles_incremental_non_incremental_windows_and_pseudo_cgus() {
    // Incremental `.rlib(...)` member: strips volatile session tag.
    assert_eq!(
        extract_stable_cgu_tag(
            "/tmp/deps/libmires_object-17eb2c555b0f6a96.rlib(mires_object-17eb2c555b0f6a96.006o3miq28mlefb0cdkgqgggz.0d7h0fy.rcgu.o)"
        ),
        Some("006o3miq28mlefb0cdkgqgggz")
    );
    // Incremental leaf `.o`: same CGU hash across two different volatile session tags.
    assert_eq!(
        extract_stable_cgu_tag(
            "target/debug/deps/app-beabc827.2a2t2u99ssody516nk4hufc0i.1tdp1o3.rcgu.o"
        ),
        Some("2a2t2u99ssody516nk4hufc0i")
    );
    assert_eq!(
        extract_stable_cgu_tag(
            "target/debug/deps/app-beabc827.2a2t2u99ssody516nk4hufc0i.0123456.rcgu.o"
        ),
        Some("2a2t2u99ssody516nk4hufc0i")
    );
    // Windows paths (including parentheses in directory names).
    assert_eq!(
        extract_stable_cgu_tag(
            "C:\\Program Files (x86)\\ws\\target\\debug\\deps\\app-1234.9iv239xzhrsm6mnar4kw00m5m.1li6jb2.rcgu.o"
        ),
        Some("9iv239xzhrsm6mnar4kw00m5m")
    );
    assert_eq!(
        extract_stable_cgu_tag(
            "C:\\ws\\deps\\libfoo-1234.rlib(foo-1234.006o3miq28mlefb0cdkgqgggz.0d7h0fy.rcgu.o)"
        ),
        Some("006o3miq28mlefb0cdkgqgggz")
    );
    // Non-incremental `-cgu.<digits>` format.
    assert_eq!(
        extract_stable_cgu_tag(
            "/tmp/libadler2-b4bff959.rlib(adler2-b4bff959.adler2.3f281c20-cgu.0.rcgu.o)"
        ),
        Some("cgu.0")
    );
    assert_eq!(
        extract_stable_cgu_tag("target/release/deps/app-0123abcd.app.0123abcd-cgu.15.rcgu.o"),
        Some("cgu.15")
    );
    // Pseudo-CGU and non-`.rcgu.o` files return `None`.
    assert_eq!(
        extract_stable_cgu_tag("app-1234.mires-sources.rcgu.o"),
        None
    );
    assert_eq!(
        extract_stable_cgu_tag("app-1234.mires-sources.1abc2de.rcgu.o"),
        None
    );
    assert_eq!(extract_stable_cgu_tag("target/debug/deps/app.o"), None);
    assert_eq!(extract_stable_cgu_tag("a..b.rcgu.o"), None);
    assert_eq!(extract_stable_cgu_tag("single.rcgu.o"), None);
}

#[test]
fn fallback_module_prefix_handles_depth_and_generics() {
    assert_eq!(
        fallback_module_prefix("sqlparser::parser::Parser::parse_expr"),
        "sqlparser::parser::Parser"
    );
    assert_eq!(
        fallback_module_prefix("sqlparser::dialect::postgresql::PostgreSqlDialect::is_start"),
        "sqlparser::dialect::postgresql"
    );
    assert_eq!(
        fallback_module_prefix("crate_a::entry::run"),
        "crate_a::entry"
    );
    assert_eq!(
        fallback_module_prefix("crate_a::entry::helper"),
        "crate_a::entry"
    );
    assert_eq!(fallback_module_prefix("crate_a::main"), "crate_a::main");
    assert_eq!(fallback_module_prefix("main"), "main");
    assert_eq!(
        fallback_module_prefix("<alloc::vec::Vec<T> as core::ops::Drop>::drop"),
        "<alloc::vec::Vec<T> as core::ops::Drop>::drop"
    );
    assert_eq!(
        fallback_module_prefix("<dyn Fn(i32) -> core::option::Option<i32>>::call::<u8>"),
        "<dyn Fn(i32) -> core::option::Option<i32>>::call"
    );
}

struct TestI32FnSpec<'a> {
    crate_name: &'a str,
    crate_id: u64,
    local_hash: u64,
    name: &'a str,
    debug_path: &'a str,
    refs: &'a [&'a str],
    arg_ty: TypeId,
    res_ty: TypeId,
    body_const: u128,
    caller_location: bool,
    extra_intern: &'a str,
}

fn encode_test_i32_fn(spec: TestI32FnSpec<'_>) -> LinkItem {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::origin::OriginTable;
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Constant, DefinitionId, FnBody, InlineHint, ItemId, Local,
        LocalId, LocalRole, Operand, OperandKind, Place, Rvalue, Signature, Statement,
        StatementKind,
    };
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor,
    };

    let mk_int32 = |id: TypeId, signed: bool| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Integer {
            signed,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(id)
        },
    };

    let mut interns = Interns::default();
    interns.types.insert(mk_int32(TypeId(1), false));
    interns.types.insert(mk_int32(TypeId(2), true));
    let path_id = interns.strings.intern(spec.debug_path.to_owned());
    let _ = interns.strings.intern(spec.extra_intern.to_owned());

    let mut locals = IndexVec::new();
    locals.push(Local {
        ty: spec.res_ty,
        role: LocalRole::Return,
    });
    locals.push(Local {
        ty: spec.arg_ty,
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
                    ty: spec.res_ty,
                },
                value: Rvalue::Use(Operand {
                    ty: spec.res_ty,
                    kind: OperandKind::Constant(Constant::Scalar {
                        bits: spec.body_const,
                        width: IntWidth::W32,
                    }),
                }),
            },
        }],
        terminator: Terminator::Return,
    });
    let js_item = JsItem::new_jir(
        JsName::new(spec.name.to_owned()),
        ItemKind::Fn,
        spec.refs
            .iter()
            .map(|r| JsName::new((*r).to_owned()))
            .collect(),
        Vec::new(),
        Linkage::internal(),
        spec.debug_path.to_owned(),
        JsItemPayload::encoded(JirItem {
            body: Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: spec.crate_id,
                        local_hash: spec.local_hash,
                    },
                    instantiation: u128::from(spec.local_hash),
                },
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![spec.arg_ty],
                    result: spec.res_ty,
                    abi: AbiSignature {
                        parameters: 1 + u16::from(spec.caller_location),
                        spread: None,
                        caller_location: spec.caller_location,
                        inline: InlineHint::Never,
                    },
                },
                locals,
                blocks,
            }),
            origins: OriginTable::empty(path_id),
        }),
    );
    let bytes = write_object(
        &[js_item],
        spec.crate_name,
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    );
    crate::item::read_object(&bytes)
        .expect("valid object")
        .expect("contains mires object")
        .items
        .pop()
        .expect("one item")
}

#[test]
fn cgu_partitioning_isolates_siblings_in_different_rcgu_objects() {
    const U32_TY: TypeId = TypeId(1);
    let opts = Opts::default();
    let opts_digest = opts_hash(&opts);
    let no_std = BTreeSet::new();

    // Two items in the SAME crate and SAME module prefix (would collide under fallback
    // partitioning), compiled into two separate incremental `.rcgu.o` CGUs.
    let cgu1_v1 = encode_test_i32_fn(TestI32FnSpec {
        crate_name: "my_crate",
        crate_id: 10,
        local_hash: 1,
        name: "my_crate$m$f1",
        debug_path: "my_crate::m::f1",
        refs: &[],
        arg_ty: U32_TY,
        res_ty: U32_TY,
        body_const: 1,
        caller_location: false,
        extra_intern: "cgu1_intern_v1",
    });
    let cgu2 = encode_test_i32_fn(TestI32FnSpec {
        crate_name: "my_crate",
        crate_id: 10,
        local_hash: 2,
        name: "my_crate$m$f2",
        debug_path: "my_crate::m::f2",
        refs: &[],
        arg_ty: U32_TY,
        res_ty: U32_TY,
        body_const: 2,
        caller_location: false,
        extra_intern: "cgu2_intern",
    });
    assert_eq!(
        fallback_module_prefix(&cgu1_v1.debug_path),
        fallback_module_prefix(&cgu2.debug_path)
    );
    assert_ne!(
        partition_id_for(&cgu1_v1).bucket & 0x8000_0000,
        0x8000_0000,
        "dev stable item-name buckets must keep bit 31 clear"
    );

    let mut map_v1 = CguPartitionMap::default();
    map_v1.register_object(
        "target/debug/deps/my_crate-deadbeef.aaa111bbb.sess1.rcgu.o",
        backing_object(&cgu1_v1.jir).expect("cgu1 object"),
    );
    map_v1.register_object(
        "target/debug/deps/my_crate-deadbeef.ccc222ddd.sess1.rcgu.o",
        backing_object(&cgu2.jir).expect("cgu2 object"),
    );

    let pid1_v1 = partition_id_for_with_cgu(&cgu1_v1, &map_v1);
    let pid2_v1 = partition_id_for_with_cgu(&cgu2, &map_v1);
    assert_ne!(pid1_v1, pid2_v1);
    assert_ne!(pid1_v1.bucket & 0x8000_0000, 0);
    assert_ne!(pid2_v1.bucket & 0x8000_0000, 0);

    let mut table_v1 = BTreeMap::new();
    table_v1.insert(cgu1_v1.name.clone(), cgu1_v1);
    table_v1.insert(cgu2.name.clone(), cgu2.clone());
    let reach: Vec<JsName> = table_v1.keys().cloned().collect();
    let parts_v1 = partition_items_with_cgu(&table_v1, &reach, &map_v1);
    let key1_v1 = compute_content_key(
        &pid1_v1,
        &parts_v1[&pid1_v1],
        &table_v1,
        &opts,
        opts_digest,
        &no_std,
    );
    let key2_v1 = compute_content_key(
        &pid2_v1,
        &parts_v1[&pid2_v1],
        &table_v1,
        &opts,
        opts_digest,
        &no_std,
    );

    // Edit CGU 1's body & interns under a new incremental session tag while CGU 2 stays untouched.
    let cgu1_v2 = encode_test_i32_fn(TestI32FnSpec {
        crate_name: "my_crate",
        crate_id: 10,
        local_hash: 1,
        name: "my_crate$m$f1",
        debug_path: "my_crate::m::f1",
        refs: &[],
        arg_ty: U32_TY,
        res_ty: U32_TY,
        body_const: 99,
        caller_location: false,
        extra_intern: "cgu1_intern_v2_mutated",
    });
    let mut map_v2 = CguPartitionMap::default();
    map_v2.register_object(
        "target/debug/deps/my_crate-deadbeef.aaa111bbb.sess2.rcgu.o",
        backing_object(&cgu1_v2.jir).expect("cgu1 v2 object"),
    );
    map_v2.register_object(
        "target/debug/deps/my_crate-deadbeef.ccc222ddd.sess2.rcgu.o",
        backing_object(&cgu2.jir).expect("cgu2 object"),
    );
    assert_eq!(partition_id_for_with_cgu(&cgu1_v2, &map_v2), pid1_v1);
    assert_eq!(partition_id_for_with_cgu(&cgu2, &map_v2), pid2_v1);

    let mut table_v2 = BTreeMap::new();
    table_v2.insert(cgu1_v2.name.clone(), cgu1_v2);
    table_v2.insert(cgu2.name.clone(), cgu2);
    let parts_v2 = partition_items_with_cgu(&table_v2, &reach, &map_v2);
    let key1_v2 = compute_content_key(
        &pid1_v1,
        &parts_v2[&pid1_v1],
        &table_v2,
        &opts,
        opts_digest,
        &no_std,
    );
    let key2_v2 = compute_content_key(
        &pid2_v1,
        &parts_v2[&pid2_v1],
        &table_v2,
        &opts,
        opts_digest,
        &no_std,
    );
    assert_ne!(key1_v1, key1_v2);
    assert_eq!(
        key2_v1, key2_v2,
        "editing CGU 1 must not invalidate untouched sibling CGU 2"
    );
}

#[test]
fn baseline_content_key_uses_interface_only_hash_for_plain_external_fns_and_fails_closed() {
    const U32_TY: TypeId = TypeId(1);
    const I32_TY: TypeId = TypeId(2);
    let opts = Opts::default();
    let opts_digest = opts_hash(&opts);
    let no_std = BTreeSet::new();

    let caller = encode_test_i32_fn(TestI32FnSpec {
        crate_name: "app",
        crate_id: 10,
        local_hash: 1,
        name: "app$entry$run",
        debug_path: "app::entry::run",
        refs: &["dep$util$helper"],
        arg_ty: U32_TY,
        res_ty: U32_TY,
        body_const: 1,
        caller_location: false,
        extra_intern: "app_intern",
    });
    let pid_caller = partition_id_for(&caller);
    let caller_names = vec![caller.name.clone()];

    let key_with_dep = |dep: LinkItem| -> ContentKey {
        let mut table = BTreeMap::new();
        table.insert(caller.name.clone(), caller.clone());
        table.insert(dep.name.clone(), dep);
        compute_content_key(
            &pid_caller,
            &caller_names,
            &table,
            &opts,
            opts_digest,
            &no_std,
        )
    };

    let dep_spec = |debug_path: &'static str,
                    arg_ty: TypeId,
                    res_ty: TypeId,
                    body_const: u128,
                    caller_location: bool,
                    extra_intern: &'static str| {
        encode_test_i32_fn(TestI32FnSpec {
            crate_name: "dep",
            crate_id: 20,
            local_hash: 2,
            name: "dep$util$helper",
            debug_path,
            refs: &[],
            arg_ty,
            res_ty,
            body_const,
            caller_location,
            extra_intern,
        })
    };

    // 1. Plain external Fn: body + CGU Interns churn keeps caller `content_key` identical.
    let key_v1 = key_with_dep(dep_spec(
        "dep::util::helper",
        U32_TY,
        U32_TY,
        11,
        false,
        "dep_intern_v1",
    ));
    assert_eq!(
        key_with_dep(dep_spec(
            "dep::util::helper",
            U32_TY,
            U32_TY,
            42,
            false,
            "dep_intern_v2_changed",
        )),
        key_v1,
        "body-only edit to plain non-stdlib external Fn must preserve dev caller content_key"
    );

    // 2. Signature (arg/return type) change MUST invalidate.
    assert_ne!(
        key_with_dep(dep_spec(
            "dep::util::helper",
            U32_TY,
            I32_TY,
            11,
            false,
            "dep_intern_v1",
        )),
        key_v1
    );
    assert_ne!(
        key_with_dep(dep_spec(
            "dep::util::helper",
            I32_TY,
            U32_TY,
            11,
            false,
            "dep_intern_v1",
        )),
        key_v1
    );

    // 3. `#[track_caller]` external Fn fails closed on body edits.
    let key_tc_v1 = key_with_dep(dep_spec(
        "dep::util::helper",
        U32_TY,
        U32_TY,
        11,
        true,
        "dep_intern_v1",
    ));
    assert_ne!(key_tc_v1, key_v1);
    assert_ne!(
        key_with_dep(dep_spec(
            "dep::util::helper",
            U32_TY,
            U32_TY,
            42,
            true,
            "dep_intern_v1",
        )),
        key_tc_v1,
        "#[track_caller] external dep must fail closed on body edits"
    );

    // 4. Closure external Fn fails closed on body edits.
    assert_ne!(
        key_with_dep(dep_spec(
            "dep::util::make::{{closure}}",
            U32_TY,
            U32_TY,
            11,
            false,
            "dep_intern_v1",
        )),
        key_with_dep(dep_spec(
            "dep::util::make::{{closure}}",
            U32_TY,
            U32_TY,
            42,
            false,
            "dep_intern_v1",
        )),
        "closure external dep must fail closed on body edits"
    );

    // 5. `Static` external dep fails closed on semantic hash edits.
    let mut static_v1 = synthetic_summary_item(
        "dep$util$helper",
        "dep",
        "dep::util::STATIC_VAL",
        &[],
        Hash128::of(b"static-v1"),
    );
    static_v1.kind = ItemKind::Static;
    let mut static_v2 = synthetic_summary_item(
        "dep$util$helper",
        "dep",
        "dep::util::STATIC_VAL",
        &[],
        Hash128::of(b"static-v2"),
    );
    static_v2.kind = ItemKind::Static;
    assert_ne!(
        key_with_dep(static_v1),
        key_with_dep(static_v2),
        "static external dep must fail closed on semantic hash edits"
    );
}

#[test]
fn accept_cached_partition_rejects_witness_failures_declines_and_mismatches() {
    let item_a = JsName::new("app$m$f1".to_owned());
    let item_b = JsName::new("app$m$f2".to_owned());
    let make_cached = |witnesses_failed: u32, declined_any: bool, name: JsName| CachedPartition {
        schema: cache::PARTITION_CACHE_SCHEMA,
        key: FullKey::from_hash(Hash128::of(b"part-key")),
        items: vec![CachedItem {
            name,
            js: "function f(){}".to_owned(),
            refs: Vec::new(),
            map: ItemMap::default(),
            dts: None,
            zombies: Vec::new(),
            bigints: Vec::new(),
            refs_changed: false,
            needs_box_sym_non_enum: false,
            lex_facts: cache::ItemLexFacts::default(),
        }],
        uses_js_panic_error: false,
        has_non_std_str_prov_sink: false,
        direct_str_prov_demand: false,
        hoisted_consts: Vec::new(),
        declined_any,
        witnesses_recorded: 1,
        witnesses_failed,
        spills_used: 0,
        uses_sentinel_err: false,
    };

    let expected = vec![item_a.clone()];
    assert!(
        accept_cached_partition(make_cached(0, false, item_a.clone()), &expected).is_some(),
        "clean cached partition with matching offered items must be accepted"
    );
    assert!(
        accept_cached_partition(make_cached(1, false, item_a.clone()), &expected).is_none(),
        "cached partition with witnesses_failed > 0 must be rejected"
    );
    assert!(
        accept_cached_partition(make_cached(0, true, item_a.clone()), &expected).is_none(),
        "cached partition with declined_any must be rejected"
    );
    assert!(
        accept_cached_partition(make_cached(0, false, item_b.clone()), &expected).is_none(),
        "cached partition with mismatched item names must be rejected"
    );
    assert!(
        accept_cached_partition(
            make_cached(0, false, item_a),
            &[item_b, JsName::new("x".to_owned())]
        )
        .is_none(),
        "cached partition with mismatched item count must be rejected"
    );
}

struct BoxSymMetaFixture {
    interns: Interns,
    u32_ty: TypeId,
    js_val: TypeId,
    point_ty: TypeId,
    ref_point_ty: TypeId,
    ref_json_ref_ty: TypeId,
    user_ty: TypeId,
    opt_u32: TypeId,
    res_u32_err: TypeId,
    res_point_err: TypeId,
    res_u32_js: TypeId,
}

fn insert_meta_test_option(interns: &mut Interns, id: TypeId, hash: u64, inner: TypeId) {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        AdtKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, JsFacts,
        JsShape, LayoutFacts, NominalAbi, PinnedBoundary, TypeDescriptor, VariantDescriptor,
        WireEnumRepr,
    };
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_0 = interns.intern_str("_0");
    interns.types.insert(TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            args: vec![inner],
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
                            key: FieldKey::Name(s_0),
                            ty: inner,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(id)
        },
    });
}

fn insert_meta_test_result(interns: &mut Interns, id: TypeId, hash: u64, ok: TypeId, err: TypeId) {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        AdtKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, JsFacts,
        JsShape, LayoutFacts, NominalAbi, PinnedBoundary, TypeDescriptor, VariantDescriptor,
        VariantIdx, WireEnumRepr,
    };
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_0 = interns.intern_str("_0");
    interns.types.insert(TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            args: vec![ok, err],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: ok,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_err,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: err,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: Some(VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Result,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(16, nz4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(id)
        },
    });
}

fn build_box_sym_meta_fixture() -> BoxSymMetaFixture {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        NominalAbi, PinnedBoundary, PointerForm, StructBoundaryKind, StructCandidate, StructMeta,
        TypeDescriptor,
    };

    let mut interns = Interns::new();
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let u32_ty = TypeId(1);
    let str_ty = TypeId(2);
    let js_val = TypeId(3);
    let point_ty = TypeId(4);
    let ref_point_ty = TypeId(5);
    let json_ref_ty = TypeId(6);
    let ref_json_ref_ty = TypeId(7);
    let user_ty = TypeId(8);
    let opt_u32 = TypeId(9);
    let js_error = TypeId(10);
    let res_u32_err = TypeId(11);
    let res_point_err = TypeId(12);
    let res_u32_js = TypeId(13);

    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(u32_ty)
        },
    });
    let s_string = interns.intern_str("String");
    interns.types.insert(TypeDescriptor {
        id: str_ty,
        name: Some(s_string),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_string,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    boundary_kind: StructBoundaryKind::String,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, nz4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(str_ty)
        },
    });
    let s_js_val = interns.intern_str("JsValue");
    interns.types.insert(TypeDescriptor {
        id: js_val,
        name: Some(s_js_val),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_js_val,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostAny,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(js_val),
    });
    let mut insert_struct = |id: TypeId, hash: u64, name: &str, fname: &str, fty: TypeId| {
        let s_name = interns.intern_str(name);
        let s_f = interns.intern_str(fname);
        interns.types.insert(TypeDescriptor {
            id,
            name: Some(s_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f),
                        ty: fty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(id)
            },
        });
    };
    insert_struct(point_ty, 3, "Point", "x", u32_ty);
    insert_struct(user_ty, 5, "User", "name", str_ty);
    insert_struct(js_error, 7, "JsError", "message", str_ty);
    insert_struct(json_ref_ty, 4, "__MiresJsonRef", "_0", ref_point_ty);
    for (id, pointee) in [(ref_point_ty, point_ty), (ref_json_ref_ty, json_ref_ty)] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(id)
            },
        });
    }

    insert_meta_test_option(&mut interns, opt_u32, 6, u32_ty);
    insert_meta_test_result(&mut interns, res_u32_err, 8, u32_ty, js_error);
    insert_meta_test_result(&mut interns, res_point_err, 9, point_ty, js_error);
    insert_meta_test_result(&mut interns, res_u32_js, 10, u32_ty, js_val);
    BoxSymMetaFixture {
        interns,
        u32_ty,
        js_val,
        point_ty,
        ref_point_ty,
        ref_json_ref_ty,
        user_ty,
        opt_u32,
        res_u32_err,
        res_point_err,
        res_u32_js,
    }
}

#[test]
fn body_needs_box_sym_non_enum_matches_fresh_marshal_and_host_call_safety() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Call, CallSemantic, Callee, DefinitionId, DirectItemRef, FnBody,
        HostPayload, ItemId, LocalId, Operand, OperandKind, Place, Signature, Unwind,
    };

    let mut fx = build_box_sym_meta_fixture();
    let mk_marshal_body = |semantic, args: Vec<TypeId>, result: TypeId| {
        Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 50,
                },
                instantiation: 0,
            },
            signature: Signature {
                arguments: args,
                result,
                abi: AbiSignature::default(),
            },
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic,
        })
    };

    // Fresh marshaling helpers do NOT force NonEnumerable.
    for (label, semantic, args, ret) in [
        (
            "JsCodecToJs(&Point)",
            BodySemantic::JsCodecToJs,
            vec![fx.ref_point_ty],
            fx.js_val,
        ),
        (
            "JsCodecFromJs -> Result<Point, JsError>",
            BodySemantic::JsCodecFromJs,
            vec![fx.js_val],
            fx.res_point_err,
        ),
        (
            "JsExportOut(Result<u32, JsError>)",
            BodySemantic::JsExportOut,
            vec![fx.res_u32_err],
            fx.js_val,
        ),
        (
            "JsMarshalToJs(&__MiresJsonRef<&Point>)",
            BodySemantic::JsMarshalToJs,
            vec![fx.ref_json_ref_ty],
            fx.js_val,
        ),
        (
            "JsMarshalFromJs -> User",
            BodySemantic::JsMarshalFromJs,
            vec![fx.js_val],
            fx.user_ty,
        ),
    ] {
        assert!(
            !body_needs_box_sym_non_enum(
                Some(&mk_marshal_body(semantic, args, ret)),
                Some(&fx.interns),
            ),
            "`{label}` must allow FastDirect"
        );
    }

    // Identity-escaping marshaling helpers MUST force NonEnumerable.
    for (label, semantic, args, ret) in [
        (
            "JsExportOut(Point)",
            BodySemantic::JsExportOut,
            vec![fx.point_ty],
            fx.js_val,
        ),
        (
            "JsMarshalToJs(&Point)",
            BodySemantic::JsMarshalToJs,
            vec![fx.ref_point_ty],
            fx.js_val,
        ),
        (
            "JsMarshalFromJs -> Point",
            BodySemantic::JsMarshalFromJs,
            vec![fx.js_val],
            fx.point_ty,
        ),
    ] {
        assert!(
            body_needs_box_sym_non_enum(
                Some(&mk_marshal_body(semantic, args, ret)),
                Some(&fx.interns),
            ),
            "`{label}` MUST force NonEnumerable"
        );
    }

    // `#[js(nullable)]` and `#[js(fallible)]` extern calls inside ordinary bodies do NOT force
    // NonEnumerable, while plain extern returning indirect `Option<u32>` DOES.
    let encode_desc = |interns: &mut Interns, return_kind| {
        let s = crate::descriptor::Descriptor {
            op: crate::descriptor::JsOp::Call {
                root: crate::descriptor::BindingRoot::Global,
                return_kind,
                variadic: false,
            },
            name: "hostCall".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        interns.intern_bytes(
            s.strip_prefix(crate::descriptor::PREFIX)
                .expect("prefix")
                .as_bytes(),
        )
    };
    let b_nullable = encode_desc(&mut fx.interns, crate::descriptor::ReturnKind::Nullable);
    let b_fallible = encode_desc(&mut fx.interns, crate::descriptor::ReturnKind::Fallible);
    let b_plain = encode_desc(&mut fx.interns, crate::descriptor::ReturnKind::Plain);
    let link_name = fx.interns.intern_str("hostCall");
    let mk_extern_body = |bytes, ret| {
        Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 60,
                },
                instantiation: 0,
            },
            signature: Signature {
                arguments: vec![fx.u32_ty],
                result: ret,
                abi: AbiSignature::default(),
            },
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(DirectItemRef {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 61,
                            },
                            instantiation: 0,
                        },
                        link_name,
                    }),
                    arguments: vec![Operand {
                        kind: OperandKind::Copy(Place {
                            local: LocalId(1),
                            projection: Vec::new(),
                            ty: fx.u32_ty,
                        }),
                        ty: fx.u32_ty,
                    }],
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: ret,
                    },
                    target: None,
                    unwind: Unwind::Continue,
                    semantic: CallSemantic::Host(HostPayload::Extern(bytes)),
                    track_caller: mires_object::jir::origin::CallerLocation::None,
                }),
            }]),
            semantic: BodySemantic::Ordinary,
        })
    };
    assert!(!body_needs_box_sym_non_enum(
        Some(&mk_extern_body(b_nullable, fx.opt_u32)),
        Some(&fx.interns)
    ));
    assert!(!body_needs_box_sym_non_enum(
        Some(&mk_extern_body(b_fallible, fx.res_u32_js)),
        Some(&fx.interns)
    ));
    assert!(body_needs_box_sym_non_enum(
        Some(&mk_extern_body(b_plain, fx.opt_u32)),
        Some(&fx.interns)
    ));
}

struct DerivedCodecMetaFixture {
    interns: Interns,
    js_val: TypeId,
    vec_pair_f64: TypeId,
    output_clean: TypeId,
    output_with_tuples: TypeId,
    output_with_identity_tuple: TypeId,
    ref_output_with_tuples: TypeId,
    input_with_tuples: TypeId,
    res_input_err: TypeId,
}

fn insert_meta_test_vec(interns: &mut Interns, id: TypeId, hash: u64, elem: TypeId) {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        AdtKind, HeapAllocator, JsFacts, LayoutFacts, NominalAbi, PinnedBoundary,
        StructBoundaryKind, StructCandidate, StructMeta, TypeDescriptor,
    };

    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let s_vec = interns.intern_str("Vec");
    interns.types.insert(TypeDescriptor {
        id,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            args: vec![elem],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, nz4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(id)
        },
    });
}

fn insert_meta_test_struct(
    interns: &mut Interns,
    id: TypeId,
    hash: u64,
    name: &str,
    fields: &[(&str, TypeId)],
) {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, JsFacts, LayoutFacts, NominalAbi, PinnedBoundary,
        StructMeta, TypeDescriptor,
    };

    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let s_name = interns.intern_str(name);
    let fds: Vec<FieldDescriptor> = fields
        .iter()
        .enumerate()
        .map(|(i, (fname, fty))| FieldDescriptor {
            key: FieldKey::Name(interns.intern_str(fname)),
            ty: *fty,
            offset: (i * 4) as u64,
        })
        .collect();
    interns.types.insert(TypeDescriptor {
        id,
        name: Some(s_name),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_name,
                fields: IndexVec::from(fds),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized((fields.len().max(1) * 4) as u64, nz4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(id)
        },
    });
}

fn build_derived_codec_meta_fixture() -> DerivedCodecMetaFixture {
    use mires_object::jir::types::{
        ExportFieldDefault, ExportFieldPolicy, ExportSchema, FieldIdx, FloatWidth, JsFacts,
        JsShape, LayoutFacts, PointerForm, TypeDescriptor, VariantIdx,
    };

    let mut fx = build_box_sym_meta_fixture();
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let nz8 = std::num::NonZeroU64::new(8).unwrap();
    let nz1 = std::num::NonZeroU64::new(1).unwrap();
    let str_ty = TypeId(2);
    let js_error = TypeId(10);

    let bool_ty = TypeId(20);
    fx.interns.types.insert(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, nz1),
        js: JsFacts::plain(bool_ty),
    });
    let f64_ty = TypeId(21);
    fx.interns.types.insert(TypeDescriptor {
        id: f64_ty,
        name: None,
        kind: TypeKind::Float(FloatWidth::F64),
        layout: LayoutFacts::sized(8, nz8),
        js: JsFacts::plain(f64_ty),
    });
    let raw_str_ty = TypeId(22);
    fx.interns.types.insert(TypeDescriptor {
        id: raw_str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::default(),
        js: JsFacts::plain(raw_str_ty),
    });
    let str_ref_ty = TypeId(23);
    fx.interns.types.insert(TypeDescriptor {
        id: str_ref_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: raw_str_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Str),
            ..JsFacts::plain(str_ref_ty)
        },
    });
    let insert_tuple = |interns: &mut Interns, id: TypeId, elems: Vec<TypeId>| {
        let len = elems.len();
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Tuple(elems),
            layout: LayoutFacts::sized((len.max(1) * 4) as u64, nz4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(id)
            },
        });
    };

    let pair_u32 = TypeId(24);
    let pair_f64 = TypeId(25);
    let triple_u32 = TypeId(26);
    let pair_bool = TypeId(27);
    insert_tuple(&mut fx.interns, pair_u32, vec![fx.u32_ty, fx.u32_ty]);
    insert_tuple(&mut fx.interns, pair_f64, vec![f64_ty, f64_ty]);
    insert_tuple(
        &mut fx.interns,
        triple_u32,
        vec![fx.u32_ty, fx.u32_ty, fx.u32_ty],
    );
    insert_tuple(&mut fx.interns, pair_bool, vec![bool_ty, bool_ty]);

    let vec_js_val = TypeId(28);
    let vec_vec_js_val = TypeId(29);
    let vec_pair_f64 = TypeId(30);
    let vec_triple_u32 = TypeId(31);
    let vec_pair_u32 = TypeId(32);
    insert_meta_test_vec(&mut fx.interns, vec_js_val, 20, fx.js_val);
    insert_meta_test_vec(&mut fx.interns, vec_vec_js_val, 21, vec_js_val);
    insert_meta_test_vec(&mut fx.interns, vec_pair_f64, 22, pair_f64);
    insert_meta_test_vec(&mut fx.interns, vec_triple_u32, 23, triple_u32);
    insert_meta_test_vec(&mut fx.interns, vec_pair_u32, 24, pair_u32);

    let elem_clean = TypeId(33);
    insert_meta_test_struct(
        &mut fx.interns,
        elem_clean,
        25,
        "ElementOutputClean",
        &[("id", str_ty), ("kind", str_ref_ty)],
    );
    let renamed_type = fx.interns.intern_str("type");
    fx.interns.intern_export_schema(
        elem_clean,
        ExportSchema::try_new(
            Vec::new(),
            vec![(
                VariantIdx(0),
                FieldIdx(1),
                ExportFieldPolicy::Wire {
                    rename: Some(renamed_type),
                    default: ExportFieldDefault::Required,
                    skip_if_none: false,
                },
            )],
        )
        .expect("valid schema"),
    );
    let vec_elem_clean = TypeId(34);
    let opt_vec_elem_clean = TypeId(35);
    insert_meta_test_vec(&mut fx.interns, vec_elem_clean, 26, elem_clean);
    insert_meta_test_option(&mut fx.interns, opt_vec_elem_clean, 27, vec_elem_clean);

    let output_clean = TypeId(36);
    insert_meta_test_struct(
        &mut fx.interns,
        output_clean,
        28,
        "OutputClean",
        &[
            ("phases", vec_vec_js_val),
            ("elements", opt_vec_elem_clean),
            ("screen", str_ref_ty),
        ],
    );
    fx.interns.intern_export_schema(
        output_clean,
        ExportSchema::try_new(
            Vec::new(),
            vec![(
                VariantIdx(0),
                FieldIdx(1),
                ExportFieldPolicy::Wire {
                    rename: None,
                    default: ExportFieldDefault::Required,
                    skip_if_none: true,
                },
            )],
        )
        .expect("valid schema"),
    );

    let elem_with_points = TypeId(37);
    insert_meta_test_struct(
        &mut fx.interns,
        elem_with_points,
        29,
        "ElementOutputPoints",
        &[("kind", str_ref_ty), ("points", vec_pair_f64)],
    );
    let vec_elem_points = TypeId(38);
    let opt_vec_elem_points = TypeId(39);
    insert_meta_test_vec(&mut fx.interns, vec_elem_points, 30, elem_with_points);
    insert_meta_test_option(&mut fx.interns, opt_vec_elem_points, 31, vec_elem_points);

    let output_with_tuples = TypeId(40);
    insert_meta_test_struct(
        &mut fx.interns,
        output_with_tuples,
        32,
        "OutputWithTuples",
        &[
            ("history", pair_u32),
            ("operations", vec_triple_u32),
            ("restored", pair_bool),
            ("elements", opt_vec_elem_points),
        ],
    );
    let ref_output_with_tuples = TypeId(41);
    fx.interns.types.insert(TypeDescriptor {
        id: ref_output_with_tuples,
        name: None,
        kind: TypeKind::Reference {
            pointee: output_with_tuples,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(ref_output_with_tuples)
        },
    });

    let input_with_tuples = TypeId(42);
    insert_meta_test_struct(
        &mut fx.interns,
        input_with_tuples,
        33,
        "InputWithTuples",
        &[("prefix", str_ty), ("sizes", vec_pair_u32)],
    );
    let res_input_err = TypeId(43);
    insert_meta_test_result(
        &mut fx.interns,
        res_input_err,
        34,
        input_with_tuples,
        js_error,
    );

    let pair_point_u32 = TypeId(44);
    insert_tuple(
        &mut fx.interns,
        pair_point_u32,
        vec![fx.point_ty, fx.u32_ty],
    );
    let output_with_identity_tuple = TypeId(45);
    insert_meta_test_struct(
        &mut fx.interns,
        output_with_identity_tuple,
        35,
        "OutputWithIdentityTuple",
        &[("prefix", str_ty), ("pair", pair_point_u32)],
    );

    DerivedCodecMetaFixture {
        interns: fx.interns,
        js_val: fx.js_val,
        vec_pair_f64,
        output_clean,
        output_with_tuples,
        output_with_identity_tuple,
        ref_output_with_tuples,
        input_with_tuples,
        res_input_err,
    }
}

#[test]
fn body_needs_box_sym_non_enum_models_derived_codec_nested_tuples_and_export_out_soundness() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, FnBody, ItemId, Signature};

    let fx = build_derived_codec_meta_fixture();
    let mk_body = |semantic, args: Vec<TypeId>, result: TypeId| {
        Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 70,
                },
                instantiation: 0,
            },
            signature: Signature {
                arguments: args,
                result,
                abi: AbiSignature::default(),
            },
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic,
        })
    };

    // Derived codecs (`JsCodecToJs` / `JsCodecFromJs`) and `JsExportOut` (including detached
    // primitive tuples `(usize, usize)`, `Vec<(f64, f64)>`, `Vec<(u32, u32, u32)>`, `(bool, bool)`,
    // nested `Option<Vec<ElementOutput>>`, `&'static str`, and `Vec<Vec<JsValue>>`) always
    // allocate fresh JS containers -> safe for `FastDirect`.
    for (label, semantic, args, ret) in [
        (
            "JsCodecToJs(&OutputWithTuples)",
            BodySemantic::JsCodecToJs,
            vec![fx.ref_output_with_tuples],
            fx.js_val,
        ),
        (
            "JsCodecFromJs -> Result<InputWithTuples, JsError>",
            BodySemantic::JsCodecFromJs,
            vec![fx.js_val],
            fx.res_input_err,
        ),
        (
            "JsExportOut(OutputClean)",
            BodySemantic::JsExportOut,
            vec![fx.output_clean],
            fx.js_val,
        ),
        (
            "JsExportOut(OutputWithTuples)",
            BodySemantic::JsExportOut,
            vec![fx.output_with_tuples],
            fx.js_val,
        ),
        (
            "JsExportOut(Vec<(f64, f64)>)",
            BodySemantic::JsExportOut,
            vec![fx.vec_pair_f64],
            fx.js_val,
        ),
    ] {
        assert!(
            !body_needs_box_sym_non_enum(Some(&mk_body(semantic, args, ret)), Some(&fx.interns)),
            "`{label}` must allow FastDirect"
        );
    }

    // Unchecked `JsMarshalFromJs` on primitive tuples (passed by identity under unchecked
    // `InputStyle::Export`) and `JsExportOut` on tuples containing an identity struct (`Point`)
    // MUST fail closed to `NonEnumerable`.
    for (label, semantic, args, ret) in [
        (
            "JsExportOut(OutputWithIdentityTuple)",
            BodySemantic::JsExportOut,
            vec![fx.output_with_identity_tuple],
            fx.js_val,
        ),
        (
            "unchecked JsMarshalFromJs -> InputWithTuples",
            BodySemantic::JsMarshalFromJs,
            vec![fx.js_val],
            fx.input_with_tuples,
        ),
    ] {
        assert!(
            body_needs_box_sym_non_enum(Some(&mk_body(semantic, args, ret)), Some(&fx.interns)),
            "`{label}` MUST fail closed to NonEnumerable"
        );
    }
}

#[test]
fn body_needs_box_sym_non_enum_handles_zero_field_ok_result_variant() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, FnBody, ItemId, Signature};
    use mires_object::jir::types::{
        AdtKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, JsFacts,
        JsShape, LayoutFacts, NominalAbi, PinnedBoundary, TypeDescriptor, VariantDescriptor,
        WireEnumRepr,
    };

    let mut fx = build_derived_codec_meta_fixture();
    let res_zero_ok = TypeId(9901);
    let res_name = fx.interns.intern_str("Result");
    let ok_name = fx.interns.intern_str("Ok");
    let err_name = fx.interns.intern_str("Err");
    let mut err_fields = IndexVec::new();
    err_fields.push(FieldDescriptor {
        key: FieldKey::Index(0),
        ty: fx.js_val,
        offset: 0,
    });
    let mut variants = IndexVec::new();
    variants.push(VariantDescriptor {
        name: ok_name,
        logical_discr: 0,
        fields: IndexVec::new(),
    });
    variants.push(VariantDescriptor {
        name: err_name,
        logical_discr: 1,
        fields: err_fields,
    });
    fx.interns.types.insert(TypeDescriptor {
        id: res_zero_ok,
        name: Some(res_name),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 9901,
            },
            args: vec![fx.js_val],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants,
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Result,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(res_zero_ok)
        },
    });

    let body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 71,
            },
            instantiation: 0,
        },
        signature: Signature {
            arguments: vec![res_zero_ok],
            result: fx.js_val,
            abi: AbiSignature::default(),
        },
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::JsExportOut,
    });
    assert!(
        !body_needs_box_sym_non_enum(Some(&body), Some(&fx.interns)),
        "JsExportOut on Result with 0-field ZST Ok variant and JsValue Err must allow FastDirect"
    );
}

fn insert_meta_transparent_host(
    interns: &mut Interns,
    id: TypeId,
    name: &str,
    inner_ty: TypeId,
    peeled_ty: TypeId,
    args: Vec<TypeId>,
    boundary_kind: mires_object::jir::types::StructBoundaryKind,
) {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldIdx, FieldKey, JsFacts, LayoutFacts, NominalAbi,
        PinnedBoundary, StructMeta, TransparentField, TypeDescriptor,
    };

    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let s_name = interns.intern_str(name);
    let s_handle = interns.intern_str("handle");
    interns.types.insert(TypeDescriptor {
        id,
        name: Some(s_name),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: id.0 as u64,
            },
            args,
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_handle),
                    ty: inner_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    boundary_kind,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: inner_ty,
            }),
            peeled: peeled_ty,
            ..JsFacts::plain(id)
        },
    });
}

#[test]
fn body_needs_box_sym_non_enum_handles_transparent_host_wrappers_and_rejects_peeled_host_box() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, FnBody, ItemId, Signature};
    use mires_object::jir::types::{
        JsFacts, JsShape, LayoutFacts, PointerForm, StructBoundaryKind, TypeDescriptor,
    };

    let mut fx = build_box_sym_meta_fixture();
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let str_ty = TypeId(2);

    // `#[repr(transparent)] struct MyHandle(JsValue)` -> `PinnedBoundary::Host` + `BoundaryKind::None`
    // with `transparent = Some(js_val)` and `peeled = js_val`.
    let my_handle = TypeId(9910);
    insert_meta_transparent_host(
        &mut fx.interns,
        my_handle,
        "MyHandle",
        fx.js_val,
        fx.js_val,
        Vec::new(),
        StructBoundaryKind::None,
    );

    let struct_with_handle = TypeId(9911);
    insert_meta_test_struct(
        &mut fx.interns,
        struct_with_handle,
        9911,
        "WithMyHandle",
        &[("label", str_ty), ("node", my_handle)],
    );
    let ref_struct_with_handle = TypeId(9912);
    fx.interns.types.insert(TypeDescriptor {
        id: ref_struct_with_handle,
        name: None,
        kind: TypeKind::Reference {
            pointee: struct_with_handle,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(ref_struct_with_handle)
        },
    });

    // `HostBox<Point>` peels transparently to `HostHandle`/`JsValue` in real rustc JIR metadata,
    // yet carries internal Rust state and MUST fail closed — both directly and under another
    // `#[repr(transparent)]` wrapper (`WrappedHostBox(HostBox<Point>)`).
    let host_box_point = TypeId(9913);
    insert_meta_transparent_host(
        &mut fx.interns,
        host_box_point,
        "HostBox",
        fx.js_val,
        fx.js_val,
        vec![fx.point_ty],
        StructBoundaryKind::HostBox,
    );
    let wrapped_host_box = TypeId(9914);
    insert_meta_transparent_host(
        &mut fx.interns,
        wrapped_host_box,
        "WrappedHostBox",
        host_box_point,
        fx.js_val,
        Vec::new(),
        StructBoundaryKind::None,
    );
    let ref_wrapped_host_box = TypeId(9915);
    fx.interns.types.insert(TypeDescriptor {
        id: ref_wrapped_host_box,
        name: None,
        kind: TypeKind::Reference {
            pointee: wrapped_host_box,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(ref_wrapped_host_box)
        },
    });

    let mk_body = |semantic, args: Vec<TypeId>, result: TypeId| {
        Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 72,
                },
                instantiation: 0,
            },
            signature: Signature {
                arguments: args,
                result,
                abi: AbiSignature::default(),
            },
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic,
        })
    };

    for (label, semantic, args, ret) in [
        (
            "JsExportOut(MyHandle)",
            BodySemantic::JsExportOut,
            vec![my_handle],
            fx.js_val,
        ),
        (
            "JsExportOut(WithMyHandle)",
            BodySemantic::JsExportOut,
            vec![struct_with_handle],
            fx.js_val,
        ),
        (
            "JsCodecToJs(&WithMyHandle)",
            BodySemantic::JsCodecToJs,
            vec![ref_struct_with_handle],
            fx.js_val,
        ),
        (
            "JsMarshalFromJs -> MyHandle",
            BodySemantic::JsMarshalFromJs,
            vec![fx.js_val],
            my_handle,
        ),
    ] {
        assert!(
            !body_needs_box_sym_non_enum(Some(&mk_body(semantic, args, ret)), Some(&fx.interns)),
            "`{label}` must allow FastDirect"
        );
    }

    for (label, semantic, args, ret) in [
        (
            "JsExportOut(HostBox<Point>)",
            BodySemantic::JsExportOut,
            vec![host_box_point],
            fx.js_val,
        ),
        (
            "JsExportOut(WrappedHostBox)",
            BodySemantic::JsExportOut,
            vec![wrapped_host_box],
            fx.js_val,
        ),
        (
            "JsCodecToJs(&WrappedHostBox)",
            BodySemantic::JsCodecToJs,
            vec![ref_wrapped_host_box],
            fx.js_val,
        ),
        (
            "JsMarshalFromJs -> WrappedHostBox",
            BodySemantic::JsMarshalFromJs,
            vec![fx.js_val],
            wrapped_host_box,
        ),
    ] {
        assert!(
            body_needs_box_sym_non_enum(Some(&mk_body(semantic, args, ret)), Some(&fx.interns)),
            "`{label}` MUST fail closed to NonEnumerable"
        );
    }
}

#[test]
fn stable_item_bucket_is_deterministic_bounded_and_edit_stable() {
    for num_buckets in [1u32, 32, 64] {
        for i in 0..200 {
            let name = format!("item_{i}$h{i:x}");
            let b1 = stable_item_bucket("demo_crate", &name, num_buckets);
            let b2 = stable_item_bucket("demo_crate", &name, num_buckets);
            assert_eq!(b1, b2);
            assert!(b1 < num_buckets);
            assert_eq!(b1 & 0x8000_0000, 0, "bit 31 must stay clear");
        }
    }

    // Adding unrelated items to the same crate never moves any existing item across buckets.
    let base_names = ["alpha$h1", "beta$h2", "gamma$h3", "delta$h4"];
    let mut table_before = BTreeMap::new();
    for name in base_names {
        let item = synthetic_summary_item(
            name,
            "leaf",
            &format!("leaf::m::{name}"),
            &[],
            Hash128::of(name.as_bytes()),
        );
        table_before.insert(item.name.clone(), item);
    }
    let reach_before: Vec<JsName> = table_before.keys().cloned().collect();
    let parts_before = partition_items(&table_before, &reach_before);

    let mut table_after = table_before.clone();
    for extra in 0..100 {
        let name = format!("added_{extra}$h{extra}");
        let item = synthetic_summary_item(
            &name,
            "leaf",
            &format!("leaf::m::{name}"),
            &[],
            Hash128::of(name.as_bytes()),
        );
        table_after.insert(item.name.clone(), item);
    }
    let reach_after: Vec<JsName> = table_after.keys().cloned().collect();
    let parts_after = partition_items(&table_after, &reach_after);

    for name in base_names {
        let js = JsName::new(name.to_owned());
        let pid_before = parts_before
            .iter()
            .find(|(_, items)| items.contains(&js))
            .map(|(pid, _)| pid)
            .expect("present before");
        let pid_after = parts_after
            .iter()
            .find(|(_, items)| items.contains(&js))
            .map(|(pid, _)| pid)
            .expect("present after");
        assert_eq!(
            pid_before, pid_after,
            "adding unrelated items must not move `{name}` across dev buckets"
        );
    }
}

fn build_per_item_origin_test_fn(
    extra_cgu_noise: bool,
    local_name: &str,
    line: u32,
    with_ptr_cast: bool,
) -> LinkItem {
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{write_object, JirItem, JsItem, JsItemPayload, ObjectIdentity};
    use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable, SourceFact};
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, CastKind, Constant, DefinitionId, FnBody, InlineHint, ItemId,
        Local, LocalId, LocalRole, Operand, OperandKind, Place, Rvalue, Signature, Statement,
        StatementKind,
    };
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor,
    };
    use std::num::NonZeroU64;

    const U32_TY: TypeId = TypeId(1);
    const PTR_TY: TypeId = TypeId(2);

    let mut interns = Interns::new();
    if extra_cgu_noise {
        interns.intern_str("unrelated_cgu_str_noise");
        interns.intern_type(TypeDescriptor {
            id: TypeId(777),
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: JsFacts::plain(TypeId(777)),
        });
    }
    interns.intern_type(TypeDescriptor {
        id: U32_TY,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(U32_TY)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: PTR_TY,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: U32_TY,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
        js: JsFacts::plain(PTR_TY),
    });
    let file = interns.intern_str("src/a.rs");
    let fact = interns.intern_source_fact(SourceFact { file, line, col: 1 });
    let lname = interns.intern_str(local_name);
    let path_id = interns.intern_str("crate_x::f");

    let mut stmts = vec![Statement {
        kind: StatementKind::Assign {
            destination: Place {
                local: LocalId(0),
                projection: Vec::new(),
                ty: U32_TY,
            },
            value: Rvalue::Use(Operand {
                ty: U32_TY,
                kind: OperandKind::Constant(Constant::Scalar {
                    bits: 7,
                    width: IntWidth::W32,
                }),
            }),
        },
    }];
    if with_ptr_cast {
        stmts.push(Statement {
            kind: StatementKind::Assign {
                destination: Place {
                    local: LocalId(2),
                    projection: Vec::new(),
                    ty: PTR_TY,
                },
                value: Rvalue::Cast {
                    kind: CastKind::PtrToPtr,
                    value: Operand {
                        ty: PTR_TY,
                        kind: OperandKind::Copy(Place {
                            local: LocalId(2),
                            projection: Vec::new(),
                            ty: PTR_TY,
                        }),
                    },
                    result: PTR_TY,
                },
            },
        });
    }
    let body = Body::Function(FnBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            instantiation: 1,
        },
        semantic: BodySemantic::Ordinary,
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
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty: U32_TY,
            },
            Local {
                role: LocalRole::Argument,
                ty: U32_TY,
            },
            Local {
                role: LocalRole::Temporary,
                ty: PTR_TY,
            },
        ]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: stmts,
            terminator: Terminator::Return,
        }]),
    });
    let origins = OriginTable {
        origins: IndexVec::from(vec![
            Origin {
                kind: OriginKind::Local,
                source: Some(fact),
                local_name: None,
                inline_stack: Vec::new(),
            },
            Origin {
                kind: OriginKind::Argument,
                source: Some(fact),
                local_name: Some(lname),
                inline_stack: Vec::new(),
            },
        ]),
        statements: vec![OriginId(0); body.function_blocks()[0].statements.len()],
        terminators: IndexVec::from(vec![OriginId(0)]),
        locals: IndexVec::from(vec![OriginId(0), OriginId(1), OriginId(0)]),
        item_path: path_id,
        root: Some(fact),
    };
    let mut items = Vec::new();
    if extra_cgu_noise {
        let p = interns.intern_str("crate_x::pad");
        items.push(JsItem::new_jir(
            JsName::new("pad_fn".to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_x::pad".to_owned(),
            JsItemPayload::encoded(JirItem {
                body: body.clone(),
                origins: OriginTable::empty(p),
            }),
        ));
    }
    items.push(JsItem::new_jir(
        JsName::new("target_fn".to_owned()),
        ItemKind::Fn,
        BTreeSet::new(),
        Vec::new(),
        Linkage::internal(),
        "crate_x::f".to_owned(),
        JsItemPayload::encoded(JirItem { body, origins }),
    ));
    let bytes = write_object(
        &items,
        "crate_x",
        &ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    );
    crate::item::read_object(&bytes)
        .expect("valid object")
        .expect("mires object")
        .items
        .into_iter()
        .find(|it| it.name.as_str() == "target_fn")
        .expect("target item")
}

#[test]
fn content_key_uses_per_item_type_and_origin_hashes_and_fails_closed() {
    use mires_object::opts::{MinifyMode, RawOpts};

    let build_item = build_per_item_origin_test_fn;

    let key_for = |item: LinkItem, opts: &Opts| {
        let pid = partition_id_for(&item);
        let name = item.name.clone();
        let mut table = BTreeMap::new();
        table.insert(name.clone(), item);
        compute_content_key(
            &pid,
            &[name],
            &table,
            opts,
            opts_hash(opts),
            &BTreeSet::new(),
        )
    };

    let dev_no_sm = Opts::default();
    let dev_sm = RawOpts {
        source_map: true,
        ..Default::default()
    }
    .validate()
    .expect("valid dev+sm");
    let min_no_sm = RawOpts {
        minify: MinifyMode::All,
        ..Default::default()
    }
    .validate()
    .expect("valid min");

    // 1. Unrelated CGU Interns/Origins/S4-offset churn leaves ContentKey bit-identical.
    assert_eq!(
        key_for(build_item(false, "x", 10, false), &dev_no_sm),
        key_for(build_item(true, "x", 10, false), &dev_no_sm)
    );
    assert_eq!(
        key_for(build_item(false, "x", 10, false), &dev_sm),
        key_for(build_item(true, "x", 10, false), &dev_sm)
    );
    assert_eq!(
        key_for(build_item(false, "x", 10, false), &min_no_sm),
        key_for(build_item(true, "x", 10, false), &min_no_sm)
    );

    // 2. Line-only shift without MAY_READ_ORIGIN_SPANS: invariant in dev/min, invalidates source_map.
    assert_eq!(
        key_for(build_item(false, "x", 10, false), &dev_no_sm),
        key_for(build_item(false, "x", 99, false), &dev_no_sm)
    );
    assert_eq!(
        key_for(build_item(false, "x", 10, false), &min_no_sm),
        key_for(build_item(false, "x", 99, false), &min_no_sm)
    );
    assert_ne!(
        key_for(build_item(false, "x", 10, false), &dev_sm),
        key_for(build_item(false, "x", 99, false), &dev_sm)
    );

    // 3. Line-only shift WITH MAY_READ_ORIGIN_SPANS (`PtrToPtr`): invalidates both dev and min.
    assert_ne!(
        key_for(build_item(false, "x", 10, true), &dev_no_sm),
        key_for(build_item(false, "x", 99, true), &dev_no_sm)
    );
    assert_ne!(
        key_for(build_item(false, "x", 10, true), &min_no_sm),
        key_for(build_item(false, "x", 99, true), &min_no_sm)
    );

    // 4. Local rename: invalidates unminified dev, invariant when minified without source_map.
    assert_ne!(
        key_for(build_item(false, "x", 10, false), &dev_no_sm),
        key_for(build_item(false, "y", 10, false), &dev_no_sm)
    );
    assert_eq!(
        key_for(build_item(false, "x", 10, false), &min_no_sm),
        key_for(build_item(false, "y", 10, false), &min_no_sm)
    );

    // 5. Fail-closed fallback when `ThinSummary` is missing: unrelated CGU Interns/Origins noise
    //    changes `ContentKey` even in minified mode.
    let strip_thin = |mut item: LinkItem| {
        if let LinkJir::Encoded {
            summary,
            object,
            linked_interns,
        } = item.jir
        {
            let mut stripped = (*summary).clone();
            stripped.set_thin(None);
            item.jir = LinkJir::Encoded {
                summary: std::sync::Arc::new(stripped),
                object,
                linked_interns,
            };
        }
        item
    };
    assert_ne!(
        key_for(strip_thin(build_item(false, "x", 10, false)), &min_no_sm),
        key_for(strip_thin(build_item(true, "x", 10, false)), &min_no_sm),
        "missing ThinSummary must fail closed to CGU Interns/Origins checksums"
    );
}
