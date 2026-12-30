//! Unit tests covering lane typestate transitions, ABI screening, scoped indexes,
//! partitioned baseline caching, and streaming vs batch Phase C equivalence.

use super::*;

#[cfg(test)]
mod phase_state_tests {
    use super::{
        ActiveSoaHelpers, Decl, EffectsState, HeapSnapshot, InstalledStrRegion, JirShellSnapshot,
        LaneCore, LaneIndexes, LinkWorld, NativeContainerModes, OptPristine, PruneDropsAssumptions,
        ReprState, Speculation, SpeculativeTier, StrProvState,
    };
    use crate::analysis::effects::Summaries as EffectsSummaries;
    use crate::analysis::func_table::{AtEpoch, IrEpoch};
    use crate::analysis::heap::HeapPlan;
    use crate::diag::Sink;
    use crate::item::{ItemKind, JsName};
    use crate::jsast;
    use crate::link::compile::fat_region::ActiveFatRegion;
    use crate::link::compile::report::OGroup;
    use crate::lower::bstr::FatStrOptCtx;
    use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
    use crate::lower::js::unsize::VtableIndex;
    use crate::opts::Opts;
    use crate::plan::abi_flat::{AbiPlan, FlatSig};
    use crate::plan::flat_fields::FlatFieldsPlan;
    use crate::plan::flat_i64_array::FlatI64ArrayPlan;
    use crate::plan::native_types::{NativeBody, ReprOutcome};
    use crate::plan::pod_flat::PodFlatPlan;
    use mires_object::jir::semantic::{DefinitionId, ItemId};
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn effects_state_hides_stale_summaries_when_ir_epoch_advances() {
        let e0 = IrEpoch::INITIAL;
        let e1 = e0.next();

        let absent = EffectsState::absent();
        assert!(absent.fresh(e0).is_none());
        assert!(absent.latest().is_none());

        let stamped = EffectsState(Some(AtEpoch::new(e0, EffectsSummaries::default())));
        assert!(stamped.fresh(e0).is_some());
        assert!(stamped.latest().is_some());

        // Advancing the IR epoch hides stale summaries from `fresh` while keeping `latest`.
        assert!(stamped.fresh(e1).is_none());
        assert!(stamped.latest().is_some());
    }

    #[test]
    fn decl_auto_demotes_from_verified_on_mutation() {
        let fn_name = JsName::new("f".to_owned());
        let valid_fn = jsast::function(
            "f".to_owned(),
            Vec::new(),
            vec![jsast::ret(jsast::Expr::Num(1.0))],
        );
        let invalid_fn =
            jsast::function("f".to_owned(), Vec::new(), vec![jsast::Stmt::Break(None)]);
        let cfg = crate::lower::js::verify_ast::VerifyConfig {
            spills: &[],
            spills_exact: true,
            sentinel_err: None,
            known_globals: BTreeSet::from(["f"]),
        };

        let mut decl = Decl::from_stmt(valid_fn.clone(), true);
        assert!(decl.is_verified());

        // No-op `edit_if_changed` preserves `Verified`.
        assert!(!decl.edit_if_changed(|_| false));
        assert!(decl.is_verified());

        // Mutating `edit_if_changed` demotes to `Unverified`.
        assert!(decl.edit_if_changed(|stmt| {
            *stmt = invalid_fn;
            true
        }));
        assert!(!decl.is_verified());

        // Failing `ensure_verified` keeps `Unverified`.
        assert!(decl.ensure_verified(&fn_name, "test", &cfg).is_err());
        assert!(!decl.is_verified());

        // Repairing the AST and re-running `ensure_verified` promotes back to `Verified`.
        *decl.edit_mut() = valid_fn;
        assert!(decl.ensure_verified(&fn_name, "test", &cfg).is_ok());
        assert!(decl.is_verified());

        // `edit_mut` always demotes to `Unverified`.
        let _ = decl.edit_mut();
        assert!(!decl.is_verified());
    }

    #[test]
    fn repr_state_preserves_applied_vs_skipped_across_retry_clear() {
        let mut skipped = ReprState::Skipped(ReprOutcome::default());
        assert!(!skipped.is_applied());
        assert!(!skipped.allows_native_repr());
        assert!(!skipped.is_rolled_back());
        assert!(skipped.report_block().is_none());
        skipped
            .outcome_mut()
            .touched
            .insert(JsName::new("fmt_site".to_owned()));
        assert_eq!(skipped.outcome().touched.len(), 1);
        skipped.clear_for_retry();
        assert!(!skipped.is_applied());
        assert!(!skipped.allows_native_repr());
        assert!(skipped.is_rolled_back());
        assert!(skipped.report_block().is_none());
        assert!(skipped.outcome().touched.is_empty());

        let mut outcome = ReprOutcome::default();
        outcome.block.committed = 2;
        outcome.touched.insert(JsName::new("map_fn".to_owned()));
        outcome.bodies.insert(
            JsName::new("map_fn".to_owned()),
            NativeBody {
                parameters: Vec::new(),
                statements: Vec::new(),
            },
        );
        let mut applied = ReprState::Applied {
            outcome,
            locked_modes: NativeContainerModes {
                native_string: false,
                native_vec: true,
            },
        };
        assert!(applied.is_applied());
        assert!(applied.allows_native_repr());
        assert!(!applied.is_rolled_back());
        assert_eq!(applied.report_block().map(|b| b.committed), Some(2));
        let mut heap = HeapPlan::default()
            .with_native_string(true)
            .with_native_vec(true);
        applied.clamp_heap_if_locked(&mut heap);
        assert!(!heap.native_string_enabled());
        assert!(heap.native_vec_enabled());

        applied.clear_for_retry();
        assert!(!applied.is_applied());
        assert!(!applied.allows_native_repr());
        assert!(applied.is_rolled_back());
        assert_eq!(applied.report_block().map(|b| b.committed), Some(0));
        assert!(applied.outcome().touched.is_empty());
        // Calling `clear_for_retry` a second time preserves `was_applied` report accounting.
        applied.clear_for_retry();
        assert!(applied.is_rolled_back());
        assert!(!applied.allows_native_repr());
        assert_eq!(applied.report_block().map(|b| b.committed), Some(0));
        // After retry clears `bodies`, clamping is a no-op.
        let mut retry_heap = HeapPlan::default()
            .with_native_string(true)
            .with_native_vec(true);
        applied.clamp_heap_if_locked(&mut retry_heap);
        assert!(retry_heap.native_string_enabled());
        assert!(retry_heap.native_vec_enabled());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end rollback verification across all speculative compile artifacts"
    )]
    fn speculation_roll_back_clears_str_prov_clones_spills_sentinel_react_report_and_fat_items() {
        let dcx = Sink::default();
        let opts = Opts::default().with_optimized();
        let orig_name = JsName::new("app$main$h1".to_owned());
        let clone_name = JsName::new("app$main$h1$abi0".to_owned());
        let fat_clone_name = JsName::new("app$main$h1$fstr".to_owned());
        let sentinel_name = JsName::new("$err".to_owned());
        let spill_r1 = JsName::new("$r1".to_owned());
        let spill_r2 = JsName::new("$r2".to_owned());
        let fat_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 7,
            },
            instantiation: 0,
        };

        let mut table = BTreeMap::new();
        table.insert(
            orig_name.clone(),
            super::make_generated_link_item(orig_name.clone(), ItemKind::Fn, BTreeSet::new(), "f"),
        );
        table.insert(
            clone_name.clone(),
            super::make_generated_link_item(
                clone_name.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                "abi clone",
            ),
        );
        table.insert(
            fat_clone_name.clone(),
            super::make_generated_link_item(
                fat_clone_name.clone(),
                ItemKind::Fn,
                BTreeSet::new(),
                "fat clone",
            ),
        );

        let mut items = ItemIndex::new();
        items.insert(
            fat_item_id,
            ItemEntry {
                name: fat_clone_name.as_str().to_owned(),
                params: Some(0),
                result: None,
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );

        let reachable = vec![orig_name.clone()];
        let defined: BTreeSet<JsName> = table.keys().cloned().collect();
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let pristine_shells = JirShellSnapshot::capture(&table);
        let mut world = LinkWorld::from_parts(&mut table, defined, live).begin_txn();

        let mut heap_state = HeapSnapshot::default();
        heap_state.heap.set_utf16_str_enabled(true);

        let mut core = LaneCore {
            dcx: &dcx,
            reachable: &reachable,
            opts: &opts,
            fault: None,
            indexes: LaneIndexes {
                opts: &opts,
                devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
                items,
                drop_glue: DropGlueIndex::new(),
                vec_oob_asserts: crate::lower::js::host::VecOobAssertIndex::new(),
                vtables: VtableIndex::new(),
                heap_state,
                pod_flat: AtEpoch::new(IrEpoch::INITIAL, PodFlatPlan::default()),
                flat_i64_array: FlatI64ArrayPlan::default(),
                flat_fields: FlatFieldsPlan::from_entries(BTreeMap::from([(
                    mires_object::jir::TypeId(999),
                    crate::plan::flat_fields::FlatFieldsEntry::StandaloneArray(
                        crate::plan::flat_fields::FlatArrayLayout {
                            len: 2,
                            elem_ty: mires_object::jir::TypeId(1),
                            elem_kind: crate::plan::flat_fields::FlatLeafKind::DirectScalar,
                            keys: vec!["_0".into(), "_1".into()],
                        },
                    ),
                )])),
                // Simulate Phase B1 having promoted `FatDecoupled` -> `FatObserved`.
                str_prov: StrProvState::FatObserved,
                track_panic_unwind: false,
            },
            original_names: vec![orig_name.clone()],
            names: vec![
                orig_name.clone(),
                clone_name.clone(),
                fat_clone_name.clone(),
            ],
        };

        let plan = AbiPlan::for_target_test(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            orig_name.clone(),
            FlatSig {
                spill: 2,
                ..FlatSig::default()
            },
        )
        .with_sentinel_err_test(sentinel_name.clone());
        let _synth = core.prepare_synthetic_names_txn(&mut world, &plan);
        assert!(world.defined().contains(&spill_r1));
        assert!(world.defined().contains(&spill_r2));
        assert!(world.defined().contains(&sentinel_name));
        assert!(world.live().contains(&spill_r1));
        assert!(world.live().contains(&spill_r2));
        assert!(world.live().contains(&sentinel_name));

        let pristine = OptPristine {
            enum_plan: None,
            pristine_shells,
            initial_str_prov: StrProvState::FatDecoupled,
        };
        let mut outcome = ReprOutcome::default();
        outcome.block.committed = 1;
        outcome.touched.insert(orig_name.clone());
        let tracked_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 77,
            },
            instantiation: 0,
        };
        let loc_def = DefinitionId {
            crate_id: 0,
            local_hash: 99,
        };
        core.indexes.items.insert(
            tracked_item_id,
            crate::lower::js::host::ItemEntry {
                name: "tracked_callee".to_owned(),
                params: Some(1),
                result: None,
                arguments: Vec::new(),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let pre_abi_loc_undo = vec![crate::link::compile::pre_abi_loc::PreAbiLocUndo {
            item: tracked_item_id,
            caller_location: true,
            caller_location_def: Some(loc_def),
            params: Some(2),
        }];
        let spec = Speculation {
            world,
            tier: SpeculativeTier::Full,
            o_stats: OGroup::default(),
            effects: EffectsState(Some(AtEpoch::new(
                IrEpoch::INITIAL,
                EffectsSummaries::default(),
            ))),
            o_range_asserts: 3,
            o_range_comparisons: 5,
            repr: ReprState::Applied {
                outcome,
                locked_modes: NativeContainerModes {
                    native_string: true,
                    native_vec: true,
                },
            },
            fat_str_opt: FatStrOptCtx::default(),
            str_region: InstalledStrRegion::PartitionedFat(Box::new(ActiveFatRegion {
                added_items: BTreeSet::from([fat_clone_name.clone()]),
                added_item_ids: vec![fat_item_id],
                ..ActiveFatRegion::default()
            })),
            react_report: Some(AtEpoch::new(
                IrEpoch::INITIAL,
                mires_jsast::artifact::ReactArtifactReport {
                    schema: 1,
                    browser_dom_only: true,
                    templates_synthesized: 2,
                    custom_hooks_memoized: 1,
                    callbacks_stabilized: 0,
                    zero_copy_slots: 0,
                    scalar_states_unboxed: 0,
                    plugins: mires_jsast::artifact::ReactPluginUsage::default(),
                    components: Vec::new(),
                },
            )),
            abi_plan: plan,
            abi_clone_names: BTreeSet::from([clone_name.clone()]),
            pre_abi_loc_undo,
            soa_allowed: true,
            active_soa_helpers: ActiveSoaHelpers::default(),
        };

        let (restored_world, carry) = spec.roll_back(&mut core, &pristine);

        let restored_tracked = core
            .indexes
            .items
            .get(&tracked_item_id)
            .expect("tracked_callee entry must remain present after rollback");
        assert!(
            restored_tracked.caller_location
                && restored_tracked.caller_location_def == Some(loc_def)
                && restored_tracked.params == Some(2),
            "Speculation::roll_back must restore pre-B2 stripped caller_location metadata"
        );

        assert_eq!(
            core.indexes.str_prov,
            StrProvState::FatDecoupled,
            "Speculation::roll_back must restore Phase A initial_str_prov"
        );
        assert!(!restored_world.table().contains_key(&clone_name));
        assert!(!restored_world.defined().contains(&clone_name));
        assert!(!restored_world.live().contains(&clone_name));
        assert!(
            !restored_world.defined().contains(&spill_r1)
                && !restored_world.live().contains(&spill_r1),
            "stale spill register $r1 must be pruned from defined/live"
        );
        assert!(
            !restored_world.defined().contains(&spill_r2)
                && !restored_world.live().contains(&spill_r2),
            "stale spill register $r2 must be pruned from defined/live"
        );
        assert!(
            !restored_world.defined().contains(&sentinel_name)
                && !restored_world.live().contains(&sentinel_name),
            "stale sentinel $err must be pruned from defined/live"
        );
        assert!(
            carry.rolled_back_repr.is_rolled_back() && !carry.rolled_back_repr.allows_native_repr(),
            "Speculation::roll_back must transition repr to RolledBack so native_types cannot re-commit"
        );
        assert_eq!(
            carry.rolled_back_repr.report_block().map(|b| b.committed),
            Some(0),
            "rolled-back Applied repr must keep empty report_block accounting"
        );
        assert!(!restored_world.table().contains_key(&fat_clone_name));
        assert!(!restored_world.defined().contains(&fat_clone_name));
        assert!(!restored_world.live().contains(&fat_clone_name));
        assert!(!core.indexes.items.contains_key(&fat_item_id));
        assert!(!core.indexes.heap().utf16_str_enabled());
        assert!(
            core.indexes.flat_fields.is_empty(),
            "Speculation::roll_back must clear flat_fields"
        );
        assert_eq!(core.names, vec![orig_name]);
        assert!(carry.emptied_abi.is_empty());
    }

    #[test]
    fn prune_drops_assumptions_detects_every_post_repr_downgrade_and_allows_upgrades() {
        let unreg = HeapPlan::test_unregistered();
        let blk = HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::BlkRegistered)
            .with_native_string(true)
            .with_native_vec(false)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);
        let off = HeapPlan::default();
        let rc_raw_only = unreg
            .clone()
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::RcSyncOnly);
        let no_nstr = unreg.clone().with_native_string(false);

        let a_unreg = PruneDropsAssumptions::from_heap(&unreg);
        let a_blk = PruneDropsAssumptions::from_heap(&blk);
        let a_off = PruneDropsAssumptions::from_heap(&off);
        let a_rc_raw = PruneDropsAssumptions::from_heap(&rc_raw_only);
        let a_no_nstr = PruneDropsAssumptions::from_heap(&no_nstr);

        assert!(a_unreg.downgraded_by(&a_blk));
        assert!(a_unreg.downgraded_by(&a_off));
        assert!(a_unreg.downgraded_by(&a_rc_raw));
        assert!(a_unreg.downgraded_by(&a_no_nstr));
        assert!(a_blk.downgraded_by(&a_off));

        assert!(!a_unreg.downgraded_by(&a_unreg));
        assert!(!a_off.downgraded_by(&a_blk));
        assert!(!a_blk.downgraded_by(&a_unreg));
        assert!(!a_off.downgraded_by(&a_unreg));

        // Newly disqualifying a `Vec` TypeId post-O must count as a downgrade, while retaining or
        // shrinking the disqualified set must not.
        let mut one_disq = unreg.clone();
        let mut ext1 = crate::analysis::heap::HeapPlanExt::default();
        ext1.vec_internally_accessed
            .insert(mires_object::jir::TypeId(101));
        one_disq.set_ext(ext1);
        let mut two_disq = unreg;
        let mut ext2 = crate::analysis::heap::HeapPlanExt::default();
        ext2.vec_internally_accessed
            .insert(mires_object::jir::TypeId(101));
        ext2.vec_internally_accessed
            .insert(mires_object::jir::TypeId(102));
        two_disq.set_ext(ext2);
        let a_one_disq = PruneDropsAssumptions::from_heap(&one_disq);
        let a_two_disq = PruneDropsAssumptions::from_heap(&two_disq);
        assert!(a_unreg.downgraded_by(&a_one_disq));
        assert!(a_one_disq.downgraded_by(&a_two_disq));
        assert!(!a_two_disq.downgraded_by(&a_one_disq));
        assert!(!a_one_disq.downgraded_by(&a_one_disq));
    }

    #[test]
    fn conservative_dev_heap_snapshot_keeps_sound_defaults() {
        for fat_str in [false, true] {
            let snap = super::HeapSnapshot::conservative_dev(fat_str);
            assert_eq!(
                snap.byte_views,
                crate::analysis::byte_views::ByteViewPlan::RawByteDerefs
            );
            assert!(!snap.heap.typed_heap_enabled());
            assert!(!snap.heap.native_string_enabled());
            assert!(!snap.heap.native_vec_enabled());
            assert!(snap.heap.raw_alloc_reachable());
            assert!(snap.heap.non_rc_raw_alloc_reachable());
            assert!(snap.heap.any_boxed());
            assert!(snap.heap.boxed_defs().is_all());
            assert!(snap.heap.boxed_non_adt_keys().is_all());
            assert!(snap.heap.observed_zst_fields().is_all());
            assert_eq!(snap.heap.fat_str(), fat_str);
            assert!(!snap.plain_box_only);
            assert!(snap.windowed_chunk_slice_params.is_empty());
            assert!(snap.has_int_to_ptr);
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end partition cache test builds two real JIR objects and checks cold/warm/corrupt/edit/opts invariants"
    )]
    fn partitioned_baseline_cold_warm_corrupt_and_invalidation_are_bit_identical() {
        use std::collections::BTreeMap;
        use std::fs;
        use std::sync::atomic::{AtomicU64, Ordering};

        use mires_object::index_vec::IndexVec;
        use mires_object::item::{
            read_object, write_object, ItemKind, JirItem, LinkItem, Linkage, ObjectIdentity,
        };
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
        use mires_object::jir::semantic::*;
        use mires_object::jir::types::*;
        use mires_object::jir::CallerLocation;

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let cache_dir = std::env::temp_dir().join(format!(
            "mires-driver-part-test-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        if cache_dir.exists() {
            fs::remove_dir_all(&cache_dir).expect("clean stale temp dir");
        }
        fs::create_dir_all(&cache_dir).expect("create temp dir");

        const U32: TypeId = TypeId(10);
        let u32_desc = || TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(U32)
            },
        };
        let make_origins = |item_path, body: &Body| {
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
        };
        let u32_const = |v: u128| Operand {
            kind: OperandKind::Constant(Constant::Scalar {
                bits: v,
                width: IntWidth::W32,
            }),
            ty: U32,
        };
        let copy_u32 = |local: u32| Operand {
            kind: OperandKind::Copy(Place {
                local: LocalId(local),
                projection: Vec::new(),
                ty: U32,
            }),
            ty: U32,
        };
        let helper_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 20,
            },
            instantiation: 0,
        };
        let entry_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            instantiation: 0,
        };

        let build_helper_bytes = || -> Vec<u8> {
            let mut interns = Interns::new();
            interns.intern_type(u32_desc());
            let path = interns.intern_str("crate_lib::math::helper");
            let body = Body::Function(FnBody {
                item: helper_id,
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
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy_u32(1),
                                right: u32_const(7),
                            },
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
            let origins = make_origins(path, &body);
            let item = mires_object::item::JsItem::new_jir(
                JsName::new("helper$h2".to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                "crate_lib::math::helper".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[item],
                "crate_lib",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let build_entry_bytes = |add_const: u128| -> Vec<u8> {
            let mut interns = Interns::new();
            interns.intern_type(u32_desc());
            let path = interns.intern_str("crate_app::main::entry");
            let helper_link = interns.intern_str("helper$h2");
            let body = Body::Function(FnBody {
                item: entry_id,
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    },
                ]),
                blocks: IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(DirectItemRef {
                                item: helper_id,
                                link_name: helper_link,
                            }),
                            semantic: CallSemantic::Ordinary,
                            arguments: vec![copy_u32(1)],
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            target: Some(BlockId(1)),
                            unwind: Unwind::Continue,
                            track_caller: CallerLocation::None,
                        }),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(0),
                                    projection: Vec::new(),
                                    ty: U32,
                                },
                                value: Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy_u32(2),
                                    right: u32_const(add_const),
                                },
                            },
                        }],
                        terminator: Terminator::Return,
                    },
                ]),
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
            let origins = make_origins(path, &body);
            let item = mires_object::item::JsItem::new_jir(
                JsName::new("entry$h1".to_owned()),
                ItemKind::Fn,
                BTreeSet::from([JsName::new("helper$h2".to_owned())]),
                Vec::new(),
                Linkage::exported("entry$h1".into()),
                "crate_app::main::entry".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[item],
                "crate_app",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let helper_bytes = build_helper_bytes();
        let entry_v1_bytes = build_entry_bytes(42);
        let entry_v2_bytes = build_entry_bytes(99);

        let load_fresh = |entry_bytes: &[u8]| -> BTreeMap<JsName, LinkItem> {
            let mut table = BTreeMap::new();
            for bytes in [entry_bytes, helper_bytes.as_slice()] {
                let read = read_object(bytes)
                    .expect("valid object")
                    .expect("mires object");
                for item in read.items {
                    table.insert(item.name.clone(), item);
                }
            }
            table
        };

        let reachable = vec![
            JsName::new("entry$h1".to_owned()),
            JsName::new("helper$h2".to_owned()),
        ];
        let opts = crate::opts::Opts::default();

        let render_table = |table: &BTreeMap<JsName, LinkItem>| -> String {
            let mut out = String::new();
            for name in &reachable {
                out.push_str(&table[name].js);
            }
            out
        };

        // 1. Uncached dev baseline reference.
        let mut uncached_table = load_fresh(&entry_v1_bytes);
        for item in uncached_table.values_mut() {
            assert!(item.jir.decode().expect("decode"));
        }
        let dcx_uncached = crate::diag::Sink::new();
        let uncached_run =
            super::run_with_opts(&dcx_uncached, &mut uncached_table, &reachable, &opts, None);
        assert_eq!(dcx_uncached.errors(), 0);
        let uncached_js = render_table(&uncached_table);

        // 2. Cold partitioned baseline cache run.
        let mut cold_table = load_fresh(&entry_v1_bytes);
        let dcx_cold = crate::diag::Sink::new();
        let cold_run = super::run_partitioned_baseline(
            &dcx_cold,
            &mut cold_table,
            &reachable,
            &opts,
            &cache_dir,
        );
        assert_eq!(dcx_cold.errors(), 0);
        assert_eq!(render_table(&cold_table), uncached_js);
        assert_eq!(cold_run.wide_byte_views(), uncached_run.wide_byte_views());
        assert_eq!(cold_run.fat_str(), uncached_run.fat_str());
        for name in &reachable {
            assert_eq!(cold_table[name].refs, uncached_table[name].refs);
            assert_eq!(cold_table[name].map, uncached_table[name].map);
        }

        // 3. Warm partitioned baseline cache run: bit-identical AND skips decoding non-exported helper!
        let mut warm_table = load_fresh(&entry_v1_bytes);
        assert!(warm_table["helper$h2"].jir.body().is_none());
        let dcx_warm = crate::diag::Sink::new();
        let warm_run = super::run_partitioned_baseline(
            &dcx_warm,
            &mut warm_table,
            &reachable,
            &opts,
            &cache_dir,
        );
        assert_eq!(dcx_warm.errors(), 0);
        assert_eq!(render_table(&warm_table), uncached_js);
        assert_eq!(warm_run.wide_byte_views(), uncached_run.wide_byte_views());
        assert_eq!(warm_run.fat_str(), uncached_run.fat_str());
        assert!(
            warm_table["helper$h2"].jir.body().is_none(),
            "cache-HIT non-exported partition item must not decode its JIR body"
        );

        // 4. Truncate/corrupt every `.part` file -> fail closed, recover bit-identically, and overwrite cache.
        let parts_dir = cache_dir.join("parts");
        let mut corrupted = 0usize;
        for entry in fs::read_dir(&parts_dir).expect("read parts dir") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|e| e.to_str()) == Some("part") {
                let bytes = fs::read(&path).expect("read part");
                fs::write(&path, &bytes[..bytes.len() / 2]).expect("truncate part");
                corrupted += 1;
            }
        }
        assert!(corrupted >= 2, "expected at least 2 cached partition files");

        let mut recovered_table = load_fresh(&entry_v1_bytes);
        let dcx_rec = crate::diag::Sink::new();
        let _rec_run = super::run_partitioned_baseline(
            &dcx_rec,
            &mut recovered_table,
            &reachable,
            &opts,
            &cache_dir,
        );
        assert_eq!(dcx_rec.errors(), 0);
        assert_eq!(render_table(&recovered_table), uncached_js);

        // Confirm overwritten cache heals cleanly into a zero-decode warm hit again.
        let mut healed_table = load_fresh(&entry_v1_bytes);
        let dcx_healed = crate::diag::Sink::new();
        let _healed_run = super::run_partitioned_baseline(
            &dcx_healed,
            &mut healed_table,
            &reachable,
            &opts,
            &cache_dir,
        );
        assert_eq!(dcx_healed.errors(), 0);
        assert_eq!(render_table(&healed_table), uncached_js);
        assert!(healed_table["helper$h2"].jir.body().is_none());

        // 5. Semantic edit in `crate_app::entry$h1` invalidates only entry and matches uncached v2.
        let mut uncached_v2 = load_fresh(&entry_v2_bytes);
        for item in uncached_v2.values_mut() {
            assert!(item.jir.decode().expect("decode v2"));
        }
        let dcx_u2 = crate::diag::Sink::new();
        let _u2_run = super::run_with_opts(&dcx_u2, &mut uncached_v2, &reachable, &opts, None);
        assert_eq!(dcx_u2.errors(), 0);
        let uncached_v2_js = render_table(&uncached_v2);
        assert_ne!(uncached_v2_js, uncached_js);

        let mut edited_table = load_fresh(&entry_v2_bytes);
        let dcx_edit = crate::diag::Sink::new();
        let _edit_run = super::run_partitioned_baseline(
            &dcx_edit,
            &mut edited_table,
            &reachable,
            &opts,
            &cache_dir,
        );
        assert_eq!(dcx_edit.errors(), 0);
        assert_eq!(render_table(&edited_table), uncached_v2_js);

        // 6. Option change (`minify = Locals`) invalidates cache and matches uncached minified JS.
        let min_opts = opts.clone().with_minify(crate::opts::MinifyMode::Locals);
        let mut uncached_min = load_fresh(&entry_v2_bytes);
        for item in uncached_min.values_mut() {
            assert!(item.jir.decode().expect("decode min"));
        }
        let dcx_umin = crate::diag::Sink::new();
        let _umin = super::run_with_opts(&dcx_umin, &mut uncached_min, &reachable, &min_opts, None);
        assert_eq!(dcx_umin.errors(), 0);

        let mut cached_min = load_fresh(&entry_v2_bytes);
        let dcx_cmin = crate::diag::Sink::new();
        let _cmin = super::run_partitioned_baseline(
            &dcx_cmin,
            &mut cached_min,
            &reachable,
            &min_opts,
            &cache_dir,
        );
        assert_eq!(dcx_cmin.errors(), 0);
        assert_eq!(render_table(&cached_min), render_table(&uncached_min));

        fs::remove_dir_all(&cache_dir).expect("clean temp cache dir");
    }

    #[test]
    fn local_lowering_from_ir_estimate_preserves_fields() {
        use std::collections::BTreeSet;

        let direct_calls: BTreeSet<JsName> = [
            JsName::new("callee_a$h1".to_owned()),
            JsName::new("callee_b$h2".to_owned()),
        ]
        .into_iter()
        .collect();
        let loop_calls: BTreeSet<JsName> = [JsName::new("callee_b$h2".to_owned())]
            .into_iter()
            .collect();
        let estimate = crate::plan::ir_cost::AbiIrEstimate {
            bytes: 384,
            alloc: (5, 2, 144),
            direct_calls: direct_calls.clone(),
            loop_calls: loop_calls.clone(),
        };

        let lowering = super::LocalLowering::from_ir_estimate(estimate);
        assert_eq!(lowering.bytes, 384);
        assert_eq!(lowering.alloc, (5, 2, 144));
        assert_eq!(lowering.direct_calls, direct_calls);
        assert_eq!(lowering.loop_calls, loop_calls);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds a real two-function JIR object to verify LocalAbiScreener under both Analytical and Exact cost modes plus fail-closed handling"
    )]
    fn local_abi_screener_supports_analytical_and_exact_modes_and_fails_closed() {
        use std::collections::BTreeMap;

        use mires_object::index_vec::IndexVec;
        use mires_object::item::{
            read_object, write_object, ItemKind, JirItem, Linkage, ObjectIdentity,
        };
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
        use mires_object::jir::semantic::*;
        use mires_object::jir::types::*;
        use mires_object::jir::CallerLocation;

        const U32: TypeId = TypeId(10);
        const PAIR: TypeId = TypeId(11);

        let u32_desc = TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(U32)
            },
        };
        let pair_desc = TypeDescriptor {
            id: PAIR,
            name: None,
            kind: TypeKind::Tuple(vec![U32, U32]),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::PositionalFields(IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 4,
                    },
                ])),
                ..JsFacts::plain(PAIR)
            },
        };

        let mut interns = Interns::new();
        interns.intern_type(u32_desc);
        interns.intern_type(pair_desc);
        let caller_path = interns.intern_str("crate_app::caller");
        let callee_path = interns.intern_str("crate_app::callee");
        let callee_link = interns.intern_str("callee$h2");

        let make_origins = |item_path, body: &Body| {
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
        };
        let copy = |local: u32, ty: TypeId| Operand {
            kind: OperandKind::Copy(Place {
                local: LocalId(local),
                projection: Vec::new(),
                ty,
            }),
            ty,
        };
        let callee_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            instantiation: 0,
        };
        let caller_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 0,
        };

        let callee_body = Body::Function(FnBody {
            item: callee_id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: PAIR,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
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
                                ty: U32,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Copy(Place {
                                    local: LocalId(1),
                                    projection: vec![Projection::Field {
                                        field: FieldIdx(0),
                                        ty: U32,
                                    }],
                                    ty: U32,
                                }),
                                ty: U32,
                            }),
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(3),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Use(Operand {
                                kind: OperandKind::Copy(Place {
                                    local: LocalId(1),
                                    projection: vec![Projection::Field {
                                        field: FieldIdx(1),
                                        ty: U32,
                                    }],
                                    ty: U32,
                                }),
                                ty: U32,
                            }),
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            value: Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy(2, U32),
                                right: copy(3, U32),
                            },
                        },
                    },
                ],
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![PAIR],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });
        let caller_body = Body::Function(FnBody {
            item: caller_id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: PAIR,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![Statement {
                        kind: StatementKind::Assign {
                            destination: Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: PAIR,
                            },
                            value: Rvalue::Aggregate {
                                kind: AggregateKind::Tuple,
                                result: PAIR,
                                operands: vec![
                                    copy(1, U32),
                                    Operand {
                                        kind: OperandKind::Constant(Constant::Scalar {
                                            bits: 9,
                                            width: IntWidth::W32,
                                        }),
                                        ty: U32,
                                    },
                                ],
                            },
                        },
                    }],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: callee_id,
                            link_name: callee_link,
                        }),
                        semantic: CallSemantic::Ordinary,
                        arguments: vec![Operand {
                            kind: OperandKind::Move(Place {
                                local: LocalId(2),
                                projection: Vec::new(),
                                ty: PAIR,
                            }),
                            ty: PAIR,
                        }],
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: U32,
                        },
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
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

        let caller_name = JsName::new("caller$h1".to_owned());
        let callee_name = JsName::new("callee$h2".to_owned());
        let caller_origins = make_origins(caller_path, &caller_body);
        let callee_origins = make_origins(callee_path, &callee_body);
        let caller_item = mires_object::item::JsItem::new_jir(
            caller_name.clone(),
            ItemKind::Fn,
            BTreeSet::from([callee_name.clone()]),
            Vec::new(),
            Linkage::exported("caller$h1".into()),
            "crate_app::caller".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: caller_body,
                origins: caller_origins,
            }),
        );
        let callee_item = mires_object::item::JsItem::new_jir(
            callee_name.clone(),
            ItemKind::Fn,
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            "crate_app::callee".to_owned(),
            mires_object::item::JsItemPayload::encoded(JirItem {
                body: callee_body,
                origins: callee_origins,
            }),
        );
        let bytes = write_object(
            &[caller_item, callee_item],
            "crate_app",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        let read = read_object(&bytes)
            .expect("valid object")
            .expect("mires object");
        let mut table = BTreeMap::new();
        for mut item in read.items {
            assert!(item.jir.decode().expect("decode"));
            table.insert(item.name.clone(), item);
        }

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_flat_abi(true);
        let (items, drop_glue) = super::item_index(&table);
        let vtables = crate::lower::js::unsize::VtableIndex::new();
        let heap = HeapPlan::default();
        let ctx = super::Ctx {
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            items: &items,
            drop_glue: &drop_glue,
            vec_oob_asserts: crate::lower::js::host::EMPTY_VEC_OOB_ASSERTS,
            vtables: &vtables,
            byte_views: crate::analysis::byte_views::ByteViewPlan::RawByteDerefs,
            heap: &heap,
            fat_str: false,
            track_panic_unwind: false,
        };
        let names = vec![caller_name.clone(), callee_name.clone()];
        let funcs = super::build_funcs(&table, &names, &ctx);

        let mut candidate = crate::plan::abi_flat::AbiPlan::for_target_test(
            callee_id,
            callee_name.clone(),
            crate::plan::abi_flat::FlatSig {
                params: vec![Some(crate::plan::abi_flat::FlatParam::aggregate(
                    PAIR,
                    vec![U32, U32],
                    vec![0, 1],
                    crate::plan::abi_flat::ParamAccess::ByValue,
                ))],
                ..crate::plan::abi_flat::FlatSig::default()
            },
        );
        candidate.add_test_callers(callee_id, [caller_name.clone()]);

        let screener = super::LocalAbiScreener::new(&table, &funcs, &opts, &candidate);
        assert!(screener.baseline_lowering(&caller_name).is_some());
        assert!(screener.baseline_lowering(&callee_name).is_some());
        assert_eq!(
            screener.screen_local(&crate::plan::abi_flat::AbiPlan::default()),
            Some(crate::plan::physical_cost::LocalDelta::default())
        );
        let delta = screener
            .screen_local(&candidate)
            .expect("valid flat aggregate rewrite should measure cleanly");
        assert!(delta.before_min > 0);
        assert!(
            delta.delta_alloc < 0,
            "flattening freshly constructed (u32, u32) pair must eliminate its allocation: {delta:?}"
        );

        let mut declined_funcs = funcs;
        declined_funcs.insert(
            caller_name,
            Err(crate::jir::decline::Decline::Lower(
                crate::jir::decline::LowerDecline::Other {
                    op: crate::jir::decline::OpClass::Region,
                    detail: "injected decline".to_owned(),
                },
            )),
        );
        let screener = super::LocalAbiScreener::new(&table, &declined_funcs, &opts, &candidate);
        assert_eq!(
            screener.screen_local(&candidate),
            None,
            "touched declined function must fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "fixture constructs core, referenced, unreferenced, vtable, and drop-glue items to compare scoped vs full index lookups"
    )]
    fn scoped_build_indexes_matches_full_including_unrefd_item_id_fallback() {
        use std::collections::BTreeMap;

        use mires_object::index_vec::IndexVec;
        use mires_object::item::{
            read_object, write_object, ItemKind, JirItem, LinkItem, Linkage, ObjectIdentity,
        };
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
        use mires_object::jir::semantic::*;
        use mires_object::jir::types::*;
        use mires_object::jir::CallerLocation;

        const U32: TypeId = TypeId(10);
        const REF_U32: TypeId = TypeId(11);
        const DYN_TRAIT: TypeId = TypeId(12);
        const REF_DYN: TypeId = TypeId(13);

        let trait_def = DefinitionId {
            crate_id: 1,
            local_hash: 500,
        };
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let add_types = |interns: &mut Interns| {
            interns.intern_type(TypeDescriptor {
                id: U32,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts {
                    shape: JsShape::Int(IntFacts {
                        signed: false,
                        width: IntWidth::W32,
                    }),
                    ..JsFacts::plain(U32)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: REF_U32,
                name: None,
                kind: TypeKind::Reference {
                    pointee: U32,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(REF_U32)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: DYN_TRAIT,
                name: None,
                kind: TypeKind::Dynamic {
                    principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        trait_def,
                    )),
                    auto: Vec::new(),
                },
                layout: LayoutFacts::unsized_layout(0, align4),
                js: JsFacts {
                    is_indirect: true,
                    ..JsFacts::plain(DYN_TRAIT)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: REF_DYN,
                name: None,
                kind: TypeKind::Reference {
                    pointee: DYN_TRAIT,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align4),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::FatDyn),
                    ..JsFacts::plain(REF_DYN)
                },
            });
        };

        let make_origins = |item_path, body: &Body| {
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
        };

        let mk_id = |crate_id: u64, local_hash: u64| ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash,
            },
            instantiation: u128::from(local_hash),
        };
        let leaf_fn = |item: ItemId, semantic: BodySemantic| {
            Body::Function(FnBody {
                item,
                locals: IndexVec::from(vec![Local {
                    role: LocalRole::Return,
                    ty: U32,
                }]),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
                semantic,
                signature: Signature {
                    arguments: Vec::new(),
                    result: U32,
                    abi: AbiSignature {
                        parameters: 0,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
            })
        };

        let core_id = mk_id(99, 1);
        let refd_id = mk_id(1, 2);
        let unrefd_id = mk_id(1, 3);
        let unrelated_id = mk_id(2, 4);
        let vt_id = mk_id(1, 5);
        let vt_method_id = mk_id(1, 6);
        let drop_glue_id = mk_id(1, 7);
        let caller_plain_id = mk_id(1, 8);
        let caller_rich_id = mk_id(1, 9);

        let core_name = JsName::new("core$str$len$h1".to_owned());
        let refd_name = JsName::new("app$refd$h2".to_owned());
        let unrefd_name = JsName::new("app$unrefd$h3".to_owned());
        let unrelated_name = JsName::new("other$unused$h4".to_owned());
        let vt_name = JsName::new("app$vtable$h5".to_owned());
        let vt_method_name = JsName::new("app$vt_method$h6".to_owned());
        let drop_glue_name = JsName::new("app$drop_u32$h7".to_owned());
        let caller_plain_name = JsName::new("app$caller_plain$h8".to_owned());
        let caller_rich_name = JsName::new("app$caller_rich$h9".to_owned());

        // Core object with an authenticated `StandardOperation::StrLen` body.
        let core_bytes = {
            let mut interns = Interns::new();
            add_types(&mut interns);
            let path = interns.intern_str("core::str::len");
            let body = leaf_fn(core_id, BodySemantic::Standard(StandardOperation::StrLen));
            let origins = make_origins(path, &body);
            let item = mires_object::item::JsItem::new_jir(
                core_name,
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                "core::str::len".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
            );
            write_object(
                &[item],
                "core",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        // App object with referenced, unreferenced (with missing alias link_name), unrelated,
        // vtable, drop glue, and two callers (plain vs pointer-coercion + host).
        let app_bytes = {
            let mut interns = Interns::new();
            add_types(&mut interns);
            let refd_link = interns.intern_str(refd_name.as_str());
            let missing_alias_link = interns.intern_str("app$missing_alias$h999");
            let vt_method_link = interns.intern_str(vt_method_name.as_str());
            let host_marker = interns.intern_str("new");

            let mk_js = |interns: &mut Interns,
                         name: &JsName,
                         kind: ItemKind,
                         refs: BTreeSet<JsName>,
                         debug_path: &str,
                         body: Body| {
                let p = interns.intern_str(debug_path);
                let origins = make_origins(p, &body);
                mires_object::item::JsItem::new_jir(
                    name.clone(),
                    kind,
                    refs,
                    Vec::new(),
                    Linkage::internal(),
                    debug_path.to_owned(),
                    mires_object::item::JsItemPayload::encoded(JirItem { body, origins }),
                )
            };

            let caller_plain_body = Body::Function(FnBody {
                item: caller_plain_id,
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
                                item: refd_id,
                                link_name: refd_link,
                            }),
                            semantic: CallSemantic::Ordinary,
                            arguments: Vec::new(),
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            target: Some(BlockId(1)),
                            unwind: Unwind::Continue,
                            track_caller: CallerLocation::None,
                        }),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(DirectItemRef {
                                item: unrefd_id,
                                link_name: missing_alias_link,
                            }),
                            semantic: CallSemantic::Ordinary,
                            arguments: Vec::new(),
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            target: Some(BlockId(2)),
                            unwind: Unwind::Continue,
                            track_caller: CallerLocation::None,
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

            let caller_rich_body = Body::Function(FnBody {
                item: caller_rich_id,
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: REF_U32,
                    },
                    Local {
                        role: LocalRole::Temporary,
                        ty: REF_DYN,
                    },
                ]),
                blocks: IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: vec![Statement {
                            kind: StatementKind::Assign {
                                destination: Place {
                                    local: LocalId(2),
                                    projection: Vec::new(),
                                    ty: REF_DYN,
                                },
                                value: Rvalue::Cast {
                                    kind: CastKind::PointerCoercion,
                                    value: Operand {
                                        kind: OperandKind::Copy(Place {
                                            local: LocalId(1),
                                            projection: Vec::new(),
                                            ty: REF_U32,
                                        }),
                                        ty: REF_U32,
                                    },
                                    result: REF_DYN,
                                },
                            },
                        }],
                        terminator: Terminator::Call(Call {
                            callee: Callee::Direct(DirectItemRef {
                                item: refd_id,
                                link_name: refd_link,
                            }),
                            semantic: CallSemantic::Host(HostPayload::Map {
                                marker: host_marker,
                            }),
                            arguments: Vec::new(),
                            destination: Place {
                                local: LocalId(0),
                                projection: Vec::new(),
                                ty: U32,
                            },
                            target: Some(BlockId(1)),
                            unwind: Unwind::Continue,
                            track_caller: CallerLocation::None,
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
                    arguments: vec![REF_U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                },
            });

            let vt_body = Body::Vtable(VtableBody {
                item: vt_id,
                concrete: U32,
                trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    trait_def,
                )),
                drop_in_place: None,
                size: 4,
                align: align4,
                methods: vec![VtableMethod::Method(DirectItemRef {
                    item: vt_method_id,
                    link_name: vt_method_link,
                })],
            });

            let items = vec![
                mk_js(
                    &mut interns,
                    &refd_name,
                    ItemKind::Fn,
                    BTreeSet::new(),
                    "app::refd",
                    leaf_fn(refd_id, BodySemantic::Ordinary),
                ),
                mk_js(
                    &mut interns,
                    &unrefd_name,
                    ItemKind::Fn,
                    BTreeSet::new(),
                    "app::unrefd",
                    leaf_fn(unrefd_id, BodySemantic::Ordinary),
                ),
                mk_js(
                    &mut interns,
                    &unrelated_name,
                    ItemKind::Fn,
                    BTreeSet::new(),
                    "other::unused",
                    leaf_fn(unrelated_id, BodySemantic::Ordinary),
                ),
                mk_js(
                    &mut interns,
                    &vt_method_name,
                    ItemKind::Fn,
                    BTreeSet::new(),
                    "app::vt_method",
                    leaf_fn(vt_method_id, BodySemantic::Ordinary),
                ),
                mk_js(
                    &mut interns,
                    &vt_name,
                    ItemKind::Vtable,
                    BTreeSet::from([vt_method_name]),
                    "app::vtable",
                    vt_body,
                ),
                mk_js(
                    &mut interns,
                    &drop_glue_name,
                    ItemKind::Fn,
                    BTreeSet::new(),
                    "app::drop_u32",
                    leaf_fn(drop_glue_id, BodySemantic::drop_glue(U32)),
                ),
                // Deliberately omit `unrefd_name` from `refs` to exercise the fail-closed fallback.
                mk_js(
                    &mut interns,
                    &caller_plain_name,
                    ItemKind::Fn,
                    BTreeSet::from([refd_name.clone()]),
                    "app::caller_plain",
                    caller_plain_body,
                ),
                mk_js(
                    &mut interns,
                    &caller_rich_name,
                    ItemKind::Fn,
                    BTreeSet::from([refd_name.clone()]),
                    "app::caller_rich",
                    caller_rich_body,
                ),
            ];
            write_object(
                &items,
                "app",
                &ObjectIdentity::default(),
                interns,
                &BTreeMap::new(),
            )
        };

        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for bytes in [&core_bytes, &app_bytes] {
            let read = read_object(bytes)
                .expect("valid object")
                .expect("mires object");
            for mut item in read.items {
                assert!(item.jir.decode().expect("decode"));
                table.insert(item.name.clone(), item);
            }
        }
        // Keep `unrefd_name` absent from `caller_plain.refs` after object decode.
        table
            .get_mut(&caller_plain_name)
            .expect("caller_plain present")
            .refs = BTreeSet::from([refd_name]);

        let (full_items, full_drop_glue) = super::item_index(&table);
        let full_vtables = super::vtable_index(&table);

        let assert_entry_eq = |scoped: &super::ItemIndex, id: ItemId| {
            let a = scoped.get(&id).expect("scoped index must contain item");
            let e = full_items.get(&id).expect("full index must contain item");
            assert_eq!(a.name, e.name);
            assert_eq!(a.params, e.params);
            assert_eq!(a.result, e.result);
            assert_eq!(a.arguments, e.arguments);
            assert_eq!(a.caller_location, e.caller_location);
            assert_eq!(a.caller_location_def, e.caller_location_def);
            assert_eq!(a.is_core, e.is_core);
            assert_eq!(a.is_zst_closure_receiver, e.is_zst_closure_receiver);
            assert_eq!(a.standard, e.standard);
        };

        // 1. Plain caller: finds referenced item, fail-closed unreferenced item, and core crate,
        //    skips unrelated item, and reports no vtable / drop-glue demand.
        let scoped_plain = super::build_scoped_indexes_inner(&table, &[caller_plain_name], None);
        assert!(!scoped_plain.needs_vtable);
        assert!(!scoped_plain.needs_drop_glue);
        assert_entry_eq(&scoped_plain.items, caller_plain_id);
        assert_entry_eq(&scoped_plain.items, refd_id);
        assert_entry_eq(&scoped_plain.items, unrefd_id);
        assert_entry_eq(&scoped_plain.items, core_id);
        assert!(scoped_plain.items[&core_id].is_core);
        assert!(!scoped_plain.items[&refd_id].is_core);
        assert!(!scoped_plain.items.contains_key(&unrelated_id));

        // 2. Pointer-coercion + host caller: detects vtable & drop-glue demand and matches full
        //    vtable / drop-glue lookups once populated.
        let mut scoped_rich = super::build_scoped_indexes_inner(&table, &[caller_rich_name], None);
        assert!(scoped_rich.needs_vtable);
        assert!(scoped_rich.needs_drop_glue);
        assert_entry_eq(&scoped_rich.items, caller_rich_id);
        assert_entry_eq(&scoped_rich.items, refd_id);
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        super::populate_dev_vtables_and_drop_glues(
            &table,
            &live,
            scoped_rich.needs_vtable,
            scoped_rich.needs_drop_glue,
            &mut scoped_rich.vtables,
            &mut scoped_rich.drop_glue,
        );
        assert_eq!(
            scoped_rich.vtables.get(&(
                U32,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    trait_def
                ))
            )),
            full_vtables.get(&(
                U32,
                Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    trait_def
                ))
            ))
        );
        assert_eq!(scoped_rich.drop_glue.get(&U32), full_drop_glue.get(&U32));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds a multi-item JIR fixture mixing hoist-free loops, shared constant arrays, and statics to prove streaming == batch hoisting bit-for-bit"
    )]
    fn pipelined_streaming_lower_matches_batch_hoist_bit_for_bit() {
        use std::collections::{BTreeMap, BTreeSet};

        use mires_object::index_vec::IndexVec;
        use mires_object::item::{
            read_object, write_object, ItemKind, JirItem, LinkItem, Linkage, ObjectIdentity,
        };
        use mires_object::jir::interns::Interns;
        use mires_object::jir::origin::{Origin, OriginId, OriginKind, OriginTable};
        use mires_object::jir::semantic::*;
        use mires_object::jir::types::*;
        use mires_object::jir::CallerLocation;

        use crate::link::hoist_consts::HoistSkippedSummary;
        use crate::opts::Opts;
        use crate::plan::abi_flat::AbiPlan;
        use crate::plan::flat_fields::FlatFieldsPlan;
        use crate::plan::flat_i64_array::FlatI64ArrayPlan;
        use crate::plan::pod_flat::PodFlatPlan;
        use crate::plan::soa_vec::SoaPlan;

        const U32: TypeId = TypeId(1);
        const BOOL: TypeId = TypeId(2);
        const USIZE: TypeId = TypeId(3);
        const ARR4_U32: TypeId = TypeId(4);
        const REF_ARR4_U32: TypeId = TypeId(5);
        const FN_PURE: TypeId = TypeId(6);
        const FN_HOIST_A: TypeId = TypeId(7);
        const FN_HOIST_B: TypeId = TypeId(8);

        let mk_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let entry_id = mk_id(10);
        let pure_id = mk_id(11);
        let hoist_a_id = mk_id(12);
        let hoist_b_id = mk_id(13);
        let static_id = mk_id(14);

        let mut interns = Interns::new();
        let entry_s = interns.intern_str("entry$h0");
        let pure_s = interns.intern_str("pure_loop$h1");
        let hoist_a_s = interns.intern_str("hoist_a$h2");
        let hoist_b_s = interns.intern_str("hoist_b$h3");
        let static_s = interns.intern_str("STATIC_ARR$h4");

        let empty_js = JsFacts::plain;
        let int_desc = |id: TypeId, width: IntWidth, size: u64| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width,
            },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::MIN),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width,
                }),
                ..empty_js(id)
            },
        };
        let bool_desc = TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: empty_js(BOOL),
        };
        let arr_desc = TypeDescriptor {
            id: ARR4_U32,
            name: None,
            kind: TypeKind::Array {
                element: U32,
                length: 8,
            },
            layout: LayoutFacts::sized(32, std::num::NonZeroU64::MIN),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..empty_js(ARR4_U32)
            },
        };
        let ref_arr_desc = TypeDescriptor {
            id: REF_ARR4_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: ARR4_U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..empty_js(REF_ARR4_U32)
            },
        };
        let fn_desc = |id: TypeId, h: u64, item: ItemId, link_name| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::FnDef {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: h,
                },
                sig: mires_object::jir::interns::SigId(0),
                instance: Some(DirectItemRef { item, link_name }),
            },
            layout: LayoutFacts::zst(),
            js: empty_js(id),
        };
        for desc in [
            int_desc(U32, IntWidth::W32, 4),
            bool_desc,
            int_desc(USIZE, IntWidth::W32, 4),
            arr_desc,
            ref_arr_desc,
            fn_desc(FN_PURE, 11, pure_id, pure_s),
            fn_desc(FN_HOIST_A, 12, hoist_a_id, hoist_a_s),
            fn_desc(FN_HOIST_B, 13, hoist_b_id, hoist_b_s),
        ] {
            interns.types.insert(desc);
        }

        let place = |local: u32, ty: TypeId, proj: Vec<Projection>| Place {
            local: LocalId(local),
            projection: proj,
            ty,
        };
        let copy = |local: u32, ty: TypeId| Operand {
            ty,
            kind: OperandKind::Copy(place(local, ty, Vec::new())),
        };
        let u32_c = |v: u128| Operand {
            ty: U32,
            kind: OperandKind::Constant(Constant::Scalar {
                bits: v,
                width: IntWidth::W32,
            }),
        };
        let usize_c = |v: u128| Operand {
            ty: USIZE,
            kind: OperandKind::Constant(Constant::Scalar {
                bits: v,
                width: IntWidth::W32,
            }),
        };
        let assign = |dest: u32, ty: TypeId, value: Rvalue| Statement {
            kind: StatementKind::Assign {
                destination: place(dest, ty, Vec::new()),
                value,
            },
        };

        // 1. `STATIC_ARR$h4: [u32; 8] = [100, ..., 800]` (lowered in pre-wave).
        let static_body = Body::Static(StaticBody {
            item: static_id,
            ty: ARR4_U32,
            init: ConstTree::Aggregate(
                (1u128..=8)
                    .map(|i| ConstTree::Scalar {
                        bits: i * 100,
                        width: IntWidth::W32,
                    })
                    .collect(),
            ),
            mutable: false,
        });

        // 2. `pure_loop$h1(n: u32) -> u32`: pure arithmetic loop with ZERO constants/statics/tags
        //    (must be classified `HoistPreScan::Skip` and streamed/dropped in Stage 5).
        let pure_body = Body::Function(FnBody {
            item: pure_id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                }, // acc
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                }, // i
                Local {
                    role: LocalRole::Temporary,
                    ty: BOOL,
                }, // cond
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                }, // tmp
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        assign(2, U32, Rvalue::Use(u32_c(0))),
                        assign(3, U32, Rvalue::Use(u32_c(0))),
                    ],
                    terminator: Terminator::Goto(BlockId(1)),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![assign(
                        4,
                        BOOL,
                        Rvalue::Binary {
                            op: BinaryOp::Lt,
                            left: copy(3, U32),
                            right: copy(1, U32),
                        },
                    )],
                    terminator: Terminator::Switch {
                        discriminant: copy(4, BOOL),
                        targets: vec![(0, BlockId(3))],
                        otherwise: BlockId(2),
                    },
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        assign(
                            5,
                            U32,
                            Rvalue::Binary {
                                op: BinaryOp::Mul,
                                left: copy(3, U32),
                                right: u32_c(3),
                            },
                        ),
                        assign(
                            2,
                            U32,
                            Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy(2, U32),
                                right: copy(5, U32),
                            },
                        ),
                        assign(
                            3,
                            U32,
                            Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy(3, U32),
                                right: u32_c(1),
                            },
                        ),
                    ],
                    terminator: Terminator::Goto(BlockId(1)),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![assign(0, U32, Rvalue::Use(copy(2, U32)))],
                    terminator: Terminator::Return,
                },
            ]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::Never,
                },
            },
        });

        // 3. `hoist_a$h2` & `hoist_b$h3`: loop indexing shared constant array `[10..80]` (length 8 >
        //    `array_sroa`'s 4-element cutoff) plus reading `STATIC_ARR$h4[0]`, triggering `hoist_consts::run_sparse`.
        let shared_arr_const = || Operand {
            ty: ARR4_U32,
            kind: OperandKind::Constant(Constant::Memory(ConstTree::Aggregate(
                (1u128..=8)
                    .map(|i| ConstTree::Scalar {
                        bits: i * 10,
                        width: IntWidth::W32,
                    })
                    .collect(),
            ))),
        };
        let static_ref_op = || Operand {
            ty: REF_ARR4_U32,
            kind: OperandKind::Constant(Constant::Pointer {
                target: GlobalReference::Static(StaticRef {
                    definition: static_id.definition,
                    link_name: static_s,
                }),
                offset: 0,
            }),
        };
        let mk_hoist_fn = |id: ItemId, xor_mask: u128| {
            Body::Function(FnBody {
                item: id,
                locals: IndexVec::from(vec![
                    Local {
                        role: LocalRole::Return,
                        ty: U32,
                    },
                    Local {
                        role: LocalRole::Argument,
                        ty: USIZE,
                    }, // n
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    }, // acc
                    Local {
                        role: LocalRole::Temporary,
                        ty: USIZE,
                    }, // i
                    Local {
                        role: LocalRole::Temporary,
                        ty: BOOL,
                    }, // cond
                    Local {
                        role: LocalRole::Temporary,
                        ty: ARR4_U32,
                    }, // table
                    Local {
                        role: LocalRole::Temporary,
                        ty: USIZE,
                    }, // idx
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    }, // elem
                    Local {
                        role: LocalRole::Temporary,
                        ty: REF_ARR4_U32,
                    }, // static_ref
                    Local {
                        role: LocalRole::Temporary,
                        ty: U32,
                    }, // static_elem
                ]),
                blocks: IndexVec::from(vec![
                    BasicBlock {
                        cleanup: false,
                        statements: vec![
                            assign(2, U32, Rvalue::Use(u32_c(0))),
                            assign(3, USIZE, Rvalue::Use(usize_c(0))),
                            assign(8, REF_ARR4_U32, Rvalue::Use(static_ref_op())),
                            assign(
                                9,
                                U32,
                                Rvalue::Use(Operand {
                                    ty: U32,
                                    kind: OperandKind::Copy(place(
                                        8,
                                        U32,
                                        vec![
                                            Projection::Deref,
                                            Projection::ConstantIndex {
                                                offset: 0,
                                                min_length: 8,
                                                from_end: false,
                                            },
                                        ],
                                    )),
                                }),
                            ),
                        ],
                        terminator: Terminator::Goto(BlockId(1)),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: vec![assign(
                            4,
                            BOOL,
                            Rvalue::Binary {
                                op: BinaryOp::Lt,
                                left: copy(3, USIZE),
                                right: copy(1, USIZE),
                            },
                        )],
                        terminator: Terminator::Switch {
                            discriminant: copy(4, BOOL),
                            targets: vec![(0, BlockId(3))],
                            otherwise: BlockId(2),
                        },
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: vec![
                            assign(5, ARR4_U32, Rvalue::Use(shared_arr_const())),
                            assign(
                                6,
                                USIZE,
                                Rvalue::Binary {
                                    op: BinaryOp::BitAnd,
                                    left: copy(3, USIZE),
                                    right: usize_c(7),
                                },
                            ),
                            assign(
                                7,
                                U32,
                                Rvalue::Use(Operand {
                                    ty: U32,
                                    kind: OperandKind::Copy(place(
                                        5,
                                        U32,
                                        vec![Projection::Index(LocalId(6))],
                                    )),
                                }),
                            ),
                            assign(
                                7,
                                U32,
                                Rvalue::Binary {
                                    op: BinaryOp::BitXor,
                                    left: copy(7, U32),
                                    right: u32_c(xor_mask),
                                },
                            ),
                            assign(
                                2,
                                U32,
                                Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy(2, U32),
                                    right: copy(7, U32),
                                },
                            ),
                            assign(
                                3,
                                USIZE,
                                Rvalue::Binary {
                                    op: BinaryOp::Add,
                                    left: copy(3, USIZE),
                                    right: usize_c(1),
                                },
                            ),
                        ],
                        terminator: Terminator::Goto(BlockId(1)),
                    },
                    BasicBlock {
                        cleanup: false,
                        statements: vec![assign(
                            0,
                            U32,
                            Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy(2, U32),
                                right: copy(9, U32),
                            },
                        )],
                        terminator: Terminator::Return,
                    },
                ]),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![USIZE],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::Never,
                    },
                },
            })
        };
        let hoist_a_body = mk_hoist_fn(hoist_a_id, 1);
        let hoist_b_body = mk_hoist_fn(hoist_b_id, 2);

        // 4. `entry$h0(n: u32) -> u32`: calls `pure_loop$h1`, `hoist_a$h2`, and `hoist_b$h3`.
        let entry_body = Body::Function(FnBody {
            item: entry_id,
            locals: IndexVec::from(vec![
                Local {
                    role: LocalRole::Return,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Argument,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: USIZE,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
                Local {
                    role: LocalRole::Temporary,
                    ty: U32,
                },
            ]),
            blocks: IndexVec::from(vec![
                BasicBlock {
                    cleanup: false,
                    statements: vec![assign(
                        2,
                        USIZE,
                        Rvalue::Cast {
                            kind: CastKind::IntToInt,
                            value: copy(1, U32),
                            result: USIZE,
                        },
                    )],
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: pure_id,
                            link_name: pure_s,
                        }),
                        arguments: vec![copy(1, U32)],
                        destination: place(3, U32, Vec::new()),
                        target: Some(BlockId(1)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: hoist_a_id,
                            link_name: hoist_a_s,
                        }),
                        arguments: vec![copy(2, USIZE)],
                        destination: place(4, U32, Vec::new()),
                        target: Some(BlockId(2)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Call(Call {
                        callee: Callee::Direct(DirectItemRef {
                            item: hoist_b_id,
                            link_name: hoist_b_s,
                        }),
                        arguments: vec![copy(2, USIZE)],
                        destination: place(5, U32, Vec::new()),
                        target: Some(BlockId(3)),
                        unwind: Unwind::Continue,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    }),
                },
                BasicBlock {
                    cleanup: false,
                    statements: vec![
                        assign(
                            6,
                            U32,
                            Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy(3, U32),
                                right: copy(4, U32),
                            },
                        ),
                        assign(
                            0,
                            U32,
                            Rvalue::Binary {
                                op: BinaryOp::Add,
                                left: copy(6, U32),
                                right: copy(5, U32),
                            },
                        ),
                    ],
                    terminator: Terminator::Return,
                },
            ]),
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

        let body_origins = |item_path, body: &Body| {
            let stmt_count: usize = body
                .function_blocks()
                .iter()
                .map(|b| b.statements.len())
                .sum();
            let make_origin = |kind| Origin {
                kind,
                source: None,
                local_name: None,
                inline_stack: Vec::new(),
            };
            OriginTable {
                origins: IndexVec::from(vec![
                    make_origin(OriginKind::Statement),
                    make_origin(OriginKind::Terminator),
                    make_origin(OriginKind::Local),
                ]),
                statements: vec![OriginId(0); stmt_count],
                terminators: IndexVec::from(vec![OriginId(1); body.function_blocks().len()]),
                locals: IndexVec::from(vec![OriginId(2); body.function_locals().len()]),
                item_path,
                root: None,
            }
        };

        let js_items = vec![
            mires_object::item::JsItem::new_jir(
                JsName::new("entry$h0".to_owned()),
                ItemKind::Fn,
                BTreeSet::from([
                    JsName::new("pure_loop$h1".to_owned()),
                    JsName::new("hoist_a$h2".to_owned()),
                    JsName::new("hoist_b$h3".to_owned()),
                ]),
                Vec::new(),
                Linkage::exported("entry$h0".into()),
                "test::entry$h0".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem {
                    origins: body_origins(entry_s, &entry_body),
                    body: entry_body,
                }),
            ),
            mires_object::item::JsItem::new_jir(
                JsName::new("pure_loop$h1".to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                "test::pure_loop$h1".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem {
                    origins: body_origins(pure_s, &pure_body),
                    body: pure_body,
                }),
            ),
            mires_object::item::JsItem::new_jir(
                JsName::new("hoist_a$h2".to_owned()),
                ItemKind::Fn,
                BTreeSet::from([JsName::new("STATIC_ARR$h4".to_owned())]),
                Vec::new(),
                Linkage::internal(),
                "test::hoist_a$h2".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem {
                    origins: body_origins(hoist_a_s, &hoist_a_body),
                    body: hoist_a_body,
                }),
            ),
            mires_object::item::JsItem::new_jir(
                JsName::new("hoist_b$h3".to_owned()),
                ItemKind::Fn,
                BTreeSet::from([JsName::new("STATIC_ARR$h4".to_owned())]),
                Vec::new(),
                Linkage::internal(),
                "test::hoist_b$h3".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem {
                    origins: body_origins(hoist_b_s, &hoist_b_body),
                    body: hoist_b_body,
                }),
            ),
            mires_object::item::JsItem::new_jir(
                JsName::new("STATIC_ARR$h4".to_owned()),
                ItemKind::Static,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                "test::STATIC_ARR$h4".to_owned(),
                mires_object::item::JsItemPayload::encoded(JirItem {
                    origins: body_origins(static_s, &static_body),
                    body: static_body,
                }),
            ),
        ];

        let obj_bytes = write_object(
            &js_items,
            "test",
            &ObjectIdentity::default(),
            interns,
            &BTreeMap::new(),
        );
        let read = read_object(&obj_bytes)
            .expect("valid object")
            .expect("mires object");
        let mut pristine: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        for mut item in read.items {
            assert!(item.jir.decode_with_origins(true).expect("decode"));
            pristine.insert(item.name.clone(), item);
        }

        let names: Vec<JsName> = vec![
            JsName::new("entry$h0".to_owned()),
            JsName::new("pure_loop$h1".to_owned()),
            JsName::new("hoist_a$h2".to_owned()),
            JsName::new("hoist_b$h3".to_owned()),
            JsName::new("STATIC_ARR$h4".to_owned()),
        ];
        let opts = Opts::default().with_optimized();

        let (items_idx, drop_glue_idx, vtables_idx, vec_oob_asserts) =
            super::item_and_vtable_index_full(&pristine);
        let heap = crate::analysis::heap::HeapPlan::default();
        let ctx = super::Ctx {
            opts: &opts,
            devirt_policy: crate::link::DevirtWorldPolicy::WholeProgram,
            items: &items_idx,
            drop_glue: &drop_glue_idx,
            vec_oob_asserts: &vec_oob_asserts,
            vtables: &vtables_idx,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            heap: &heap,
            fat_str: false,
            track_panic_unwind: false,
        };
        let pre_funcs = super::build_funcs(&pristine, &names, &ctx);
        let plan = AbiPlan::default();
        let rewritten_batch = plan.rewrite_verified(pre_funcs.clone(), &pristine);
        let rewritten_stream = plan.rewrite_verified(pre_funcs, &pristine);

        let repr = super::ReprOutcome::default();
        let soa = SoaPlan::default();
        let pod_flat = PodFlatPlan::default();
        let flat_i64_array = FlatI64ArrayPlan::default();
        let flat_fields = FlatFieldsPlan::default();
        let str_region = super::InstalledStrRegion::UniformBytes;
        let fat_str_opt = crate::lower::bstr::FatStrOptCtx::default();
        let windowed = BTreeMap::new();
        let defined_init: BTreeSet<JsName> = pristine.keys().cloned().collect();
        let live_init: BTreeSet<JsName> = names.iter().cloned().collect();

        // 1. Batch reference path: `lower_all` + `hoist_consts::run` + `prepare_commits`.
        let mut batch_table = pristine.clone();
        let mut batch_defined = defined_init.clone();
        let mut batch_live = live_init.clone();
        let (batch_lowered, batch_retry) = {
            let lcx = super::LowerAllCx {
                table: &batch_table,
                names: &names,
                ctx: &ctx,
                plan: &plan,
                repr: &repr,
                repr_body_overrides: None,
                soa: &soa,
                pod_flat: &pod_flat,
                flat_i64_array: &flat_i64_array,
                flat_fields: &flat_fields,
                str_region: &str_region,
                effects: None,
                windowed_chunk_slice_params: &windowed,
                has_int_to_ptr: false,
                defined: &batch_defined,
                live: &batch_live,
                fault: None,
                bigints: None,
                vtable_pics: None,
            };
            super::lower_all(&lcx, rewritten_batch)
        };
        assert!(!batch_retry);
        let (mut hoist_rows, prev_verified) = super::to_hoist_rows(batch_lowered);
        let batch_added = crate::link::hoist_consts::run(
            &mut batch_table,
            &mut hoist_rows,
            &mut batch_defined,
            &mut batch_live,
            &opts,
            false,
        );
        assert!(
            batch_added,
            "shared constant array in hoist_a$h2 and hoist_b$h3 must trigger hoist_consts"
        );
        let batch_lowered = super::from_hoist_rows(hoist_rows, &prev_verified, true);
        let batch_commits = super::prepare_commits(
            &super::PrepareCommitsCx {
                table: &batch_table,
                defined: &batch_defined,
                live: &batch_live,
                opts: &opts,
                plain_box_only: false,
                str_region: &str_region,
                plan: &plan,
                fat_str_opt_base: &fat_str_opt,
            },
            batch_lowered,
        );
        for commit in batch_commits {
            if let super::CommitAction::Applied(ready) = commit.action {
                let item = batch_table.get_mut(&commit.name).expect("batch item");
                item.js = ready.js;
                item.refs = ready.refs;
                item.map = ready.map;
            }
        }

        // 2. Pipelined streaming path: `lower_all_streaming` + `hoist_consts::run_sparse`
        //    + `prepare_commits_sparse`.
        let mut stream_table = pristine.clone();
        let mut stream_defined = defined_init;
        let mut stream_live = live_init;
        let (mut rows, recursive_fns, stream_retry) = {
            let lcx = super::LowerAllCx {
                table: &stream_table,
                names: &names,
                ctx: &ctx,
                plan: &plan,
                repr: &repr,
                repr_body_overrides: None,
                soa: &soa,
                pod_flat: &pod_flat,
                flat_i64_array: &flat_i64_array,
                flat_fields: &flat_fields,
                str_region: &str_region,
                effects: None,
                windowed_chunk_slice_params: &windowed,
                has_int_to_ptr: false,
                defined: &stream_defined,
                live: &stream_live,
                fault: None,
                bigints: None,
                vtable_pics: None,
            };
            super::lower_all_streaming(&lcx, &fat_str_opt, false, rewritten_stream)
        };
        assert!(!stream_retry);

        // Verify `pure_loop$h1` genuinely streamed (AST dropped in Stage 5), while hoist
        // candidates and the static stayed `Retained`.
        let mut saw_streamed_pure = false;
        let mut saw_retained_hoist = 0usize;
        for row in &rows {
            match row {
                super::PhaseCRow::Streamed { name, .. } if name.as_str() == "pure_loop$h1" => {
                    saw_streamed_pure = true;
                }
                super::PhaseCRow::Retained(entry)
                    if matches!(entry.name.as_str(), "hoist_a$h2" | "hoist_b$h3") =>
                {
                    saw_retained_hoist += 1;
                }
                _ => {}
            }
        }
        assert!(
            saw_streamed_pure,
            "hoist-free pure_loop$h1 must be streamed and dropped inside Stage 5"
        );
        assert_eq!(
            saw_retained_hoist, 2,
            "both hoist_a$h2 and hoist_b$h3 must stay Retained for hoist_consts::run_sparse"
        );

        let mut skipped_summary = HoistSkippedSummary::default();
        for row in rows.iter_mut() {
            if let super::PhaseCRow::Streamed { name, facts, .. } = row {
                if let Some(item_facts) = facts.take() {
                    skipped_summary.absorb(item_facts, stream_live.contains(name));
                }
            }
        }
        let sparse_added = crate::link::hoist_consts::run_sparse(
            &mut stream_table,
            &mut rows,
            &skipped_summary,
            &mut stream_defined,
            &mut stream_live,
            &opts,
            false,
        );
        assert_eq!(sparse_added, batch_added);
        let stream_commits = super::prepare_commits_sparse(
            &super::PrepareCommitsCx {
                table: &stream_table,
                defined: &stream_defined,
                live: &stream_live,
                opts: &opts,
                plain_box_only: false,
                str_region: &str_region,
                plan: &plan,
                fat_str_opt_base: &fat_str_opt,
            },
            rows,
            recursive_fns.as_ref(),
        );
        for commit in stream_commits {
            if let super::CommitAction::Applied(ready) = commit.action {
                let item = stream_table.get_mut(&commit.name).expect("stream item");
                item.js = ready.js;
                item.refs = ready.refs;
                item.map = ready.map;
            }
        }

        assert_eq!(
            stream_table.keys().collect::<Vec<_>>(),
            batch_table.keys().collect::<Vec<_>>(),
            "streaming and batch hoisting must synthesize the exact same set of item names"
        );
        assert!(
            stream_table.keys().any(|k| k.as_str().starts_with("$hc")),
            "expected at least one synthesized $hc hoisted constant item"
        );
        for (name, batch_item) in &batch_table {
            let stream_item = &stream_table[name];
            assert_eq!(
                stream_item.js, batch_item.js,
                "streaming JS diverged from batch hoist_consts for {name}"
            );
            assert_eq!(
                stream_item.refs, batch_item.refs,
                "streaming refs diverged from batch hoist_consts for {name}"
            );
            assert_eq!(
                stream_item.map, batch_item.map,
                "streaming source map diverged from batch hoist_consts for {name}"
            );
        }

        // 3. Full driver `run_with_opts` parity across `!source_map` vs `source_map=true`.
        let dcx = crate::diag::Sink::default();
        let mut full_no_map = pristine.clone();
        let _ = super::run_with_opts(&dcx, &mut full_no_map, &names, &opts, None);
        let opts_map = Opts::default().with_optimized().with_source_map(true);
        let mut full_with_map = pristine;
        let _ = super::run_with_opts(&dcx, &mut full_with_map, &names, &opts_map, None);
        assert_eq!(
            full_no_map.keys().collect::<Vec<_>>(),
            full_with_map.keys().collect::<Vec<_>>()
        );
        for (name, map_item) in &full_with_map {
            assert_eq!(
                full_no_map[name].js, map_item.js,
                "full driver !source_map JS diverged from source_map=true for {name}"
            );
            assert_eq!(
                full_no_map[name].refs, map_item.refs,
                "full driver !source_map refs diverged from source_map=true for {name}"
            );
            assert!(
                full_no_map[name].map.segments.is_empty(),
                "full driver !source_map must leave ItemMap empty for {name}"
            );
        }
    }
}
