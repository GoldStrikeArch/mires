//! Phase B2 local ABI cost screening and hot-call allocation accounting.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::item::{ItemMap, JsName, LinkItem, Linkage};
use crate::jir::decline::Decline;
use crate::jir::repr::{AbiRewritten, Func, PreAbi, RCallee, VerifiedFunc};
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;

/// Compact local measurements for one function during Phase B2 ABI screening.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct LocalLowering {
    pub(super) bytes: u64,
    pub(super) alloc: (u64, u64, u64),
    pub(super) direct_calls: BTreeSet<JsName>,
    pub(super) loop_calls: BTreeSet<JsName>,
}

impl LocalLowering {
    pub(super) fn from_ir_estimate(estimate: crate::plan::ir_cost::AbiIrEstimate) -> Self {
        Self {
            bytes: estimate.bytes,
            alloc: estimate.alloc,
            direct_calls: estimate.direct_calls,
            loop_calls: estimate.loop_calls,
        }
    }
}

/// Computes transitively loop-called function names directly from JIR-R CFGs so local ABI
/// screening does not have to lower untouched functions.
pub(super) fn compute_hot_items<F: Borrow<Func>>(
    source_table: &BTreeMap<JsName, LinkItem>,
    source_funcs: &BTreeMap<JsName, Result<F, Decline>>,
) -> BTreeSet<JsName> {
    let mut direct_calls: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();
    let mut hot_work: Vec<JsName> = Vec::new();
    for (name, entry) in source_funcs {
        let Ok(func) = entry else { continue };
        let func = func.borrow();
        let Some(interns) = source_table.get(name).and_then(|item| item.jir.interns()) else {
            continue;
        };
        let looping = crate::opt::cfg::Cfg::of(func).looping_blocks();
        let mut callees = BTreeSet::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            let in_loop = looping.get(block_id.0 as usize).copied().unwrap_or(false);
            for op in block.all_ops() {
                let link_name = match &op.kind {
                    crate::jir::repr::OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } => *link_name,
                    crate::jir::repr::OpKind::Drop {
                        glue: crate::jir::semantic::DropGlue::Direct(target),
                        ..
                    } => target.link_name,
                    _ => continue,
                };
                if let Some(callee_str) = interns.str(link_name) {
                    let callee_name = JsName::new(callee_str.to_owned());
                    if in_loop {
                        hot_work.push(callee_name.clone());
                    }
                    callees.insert(callee_name);
                }
            }
        }
        if !callees.is_empty() {
            direct_calls.insert(name.clone(), callees);
        }
    }
    let mut hot_items = BTreeSet::new();
    while let Some(name) = hot_work.pop() {
        if hot_items.contains(&name) {
            continue;
        }
        if let Some(callees) = direct_calls.get(&name) {
            hot_work.extend(callees.iter().cloned());
        }
        hot_items.insert(name);
    }
    hot_items
}

/// All non-clone function names whose bodies are affected by `abi`.
pub(super) fn affected_non_clone_names(abi: &AbiPlan) -> BTreeSet<JsName> {
    let mut affected: BTreeSet<JsName> = BTreeSet::new();
    affected.extend(abi.touched_names().iter().cloned());
    affected.extend(abi.retargeted_callers().cloned());
    affected.extend(abi.site_retargeted_callers().cloned());
    affected.extend(abi.target_names().cloned());
    for clone in abi.clones().keys() {
        affected.remove(clone);
    }
    affected
}

/// Local-delta physical ABI screener: precomputes untouched baseline analytical estimates and then
/// measures only the functions touched by each economic group after its ABI rewrite.
pub(super) struct LocalAbiScreener<'a> {
    source_table: &'a BTreeMap<JsName, LinkItem>,
    source_funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    opts: &'a Opts,
    hot_items: BTreeSet<JsName>,
    baseline_cache: BTreeMap<JsName, Option<LocalLowering>>,
}

impl<'a> LocalAbiScreener<'a> {
    pub(super) fn new(
        source_table: &'a BTreeMap<JsName, LinkItem>,
        source_funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        opts: &'a Opts,
        candidate: &AbiPlan,
    ) -> Self {
        let hot_items = compute_hot_items(source_table, source_funcs);
        let mut ordered: Vec<JsName> = affected_non_clone_names(candidate).into_iter().collect();
        ordered.sort_by(|a, b| {
            let blocks = |name: &JsName| {
                source_funcs
                    .get(name)
                    .and_then(|entry| entry.as_ref().ok())
                    .map_or(0, |func| func.blocks.len())
            };
            blocks(b).cmp(&blocks(a)).then_with(|| a.cmp(b))
        });
        let weight_alloc = opts.weight_alloc();
        let measure = |name: &JsName| {
            source_funcs
                .get(name)
                .and_then(|entry| entry.as_ref().ok())
                .and_then(|func| {
                    let interns = source_table.get(name)?.jir.interns()?;
                    Some(LocalLowering::from_ir_estimate(
                        crate::plan::ir_cost::estimate_abi_cost(
                            func.as_func(),
                            interns,
                            opts,
                            weight_alloc,
                        ),
                    ))
                })
        };
        let lowered = if ordered.len() >= 64 && crate::par::num_threads() > 1 {
            crate::par::map(&ordered, measure)
        } else {
            ordered.iter().map(measure).collect()
        };
        let baseline_cache = ordered.into_iter().zip(lowered).collect();
        Self {
            source_table,
            source_funcs,
            opts,
            hot_items,
            baseline_cache,
        }
    }

    pub(super) fn baseline_lowering(&self, name: &JsName) -> Option<&LocalLowering> {
        self.baseline_cache.get(name).and_then(Option::as_ref)
    }

    /// Computes the uncompressed local minified-byte and allocation deltas over only the
    /// functions touched by `abi` (plus any private clones and spill registers it adds).
    pub(super) fn screen_local(
        &self,
        abi: &AbiPlan,
    ) -> Option<crate::plan::physical_cost::LocalDelta> {
        crate::profile::bump(crate::profile::Counter::TrialPhysical);
        if abi.is_empty() {
            return Some(crate::plan::physical_cost::LocalDelta::default());
        }

        let affected = affected_non_clone_names(abi);

        let mut clone_items: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        let mut trial_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
            BTreeMap::new();
        for name in &affected {
            if let Some(entry) = self.source_funcs.get(name) {
                trial_funcs.insert(name.clone(), entry.clone());
            }
        }
        if !abi.clones().is_empty() {
            // Screening needs only the intern tables of private clones.
            let mut shell_sources: BTreeMap<JsName, LinkItem> = BTreeMap::new();
            for source in abi.clones().values() {
                if !shell_sources.contains_key(source) {
                    if let Some(item) = self.source_table.get(source) {
                        shell_sources.insert(source.clone(), interns_shell_link_item(item));
                    }
                }
            }
            abi.install_clones_into(
                &shell_sources,
                self.source_funcs,
                &mut clone_items,
                &mut trial_funcs,
            );
        }
        let trial_funcs = abi.rewrite_subset_verified(trial_funcs, self.source_table, &clone_items);

        let weight_alloc = self.opts.weight_alloc();
        let measure_one = |name: &JsName,
                           entry: &Result<VerifiedFunc<AbiRewritten>, Decline>|
         -> Result<Option<LocalLowering>, ()> {
            let Ok(func) = entry else {
                return if abi.touches(name) { Err(()) } else { Ok(None) };
            };
            let Some(item) = clone_items
                .get(name)
                .or_else(|| self.source_table.get(name))
            else {
                return Err(());
            };
            let Some(interns) = item.jir.interns() else {
                return Err(());
            };
            Ok(Some(LocalLowering::from_ir_estimate(
                crate::plan::ir_cost::estimate_abi_cost(
                    func.as_func(),
                    interns,
                    self.opts,
                    weight_alloc,
                ),
            )))
        };

        let mut before_min: u64 = 0;
        let mut delta_min: i64 = abi
            .spill_items()
            .iter()
            .map(|item| item.js.len() as i64)
            .sum();
        let mut delta_alloc: i64 = 0;
        let mut delta_loop_alloc: i64 = 0;
        let mut delta_alloc_term: i64 = 0;
        let mut call_graph_changed = false;
        let mut absorb_lowering =
            |name: &JsName, is_clone: bool, after: LocalLowering| -> Option<()> {
                let hot = self.hot_items.contains(name);
                let (after_alloc, after_lex_loops, after_lex_term) = after.alloc;
                let after_eff_loops = if hot { after_alloc } else { after_lex_loops };
                let after_eff_term =
                    propagated_alloc_term(after_alloc, after_lex_term, hot, weight_alloc);
                delta_min += after.bytes as i64;
                delta_alloc += after_alloc as i64;
                delta_loop_alloc += after_eff_loops as i64;
                delta_alloc_term += after_eff_term as i64;

                if is_clone {
                    call_graph_changed = true;
                } else {
                    let before = self.baseline_lowering(name)?;
                    let (before_alloc, before_lex_loops, before_lex_term) = before.alloc;
                    let before_eff_loops = if hot { before_alloc } else { before_lex_loops };
                    let before_eff_term =
                        propagated_alloc_term(before_alloc, before_lex_term, hot, weight_alloc);
                    before_min = before_min.saturating_add(before.bytes);
                    delta_min -= before.bytes as i64;
                    delta_alloc -= before_alloc as i64;
                    delta_loop_alloc -= before_eff_loops as i64;
                    delta_alloc_term -= before_eff_term as i64;
                    if before.direct_calls != after.direct_calls
                        || before.loop_calls != after.loop_calls
                    {
                        call_graph_changed = true;
                    }
                }
                Some(())
            };

        if trial_funcs.len() >= 64 && crate::par::num_threads() > 1 {
            // Giant ABI-connected parser clusters (hundreds of mutually recursive functions)
            // would otherwise serialize all of `lane.B2.physical` on a single core. Measure them
            // heaviest-first across all cores, consuming and dropping each trial `Func` inside its
            // worker before returning scalar `LocalLowering` metrics.
            let mut work: Vec<(JsName, Result<VerifiedFunc<AbiRewritten>, Decline>)> =
                trial_funcs.into_iter().collect();
            work.sort_by(|(na, ea), (nb, eb)| {
                let blocks = |e: &Result<VerifiedFunc<AbiRewritten>, Decline>| {
                    e.as_ref().map_or(0, |f| f.blocks.len())
                };
                blocks(eb).cmp(&blocks(ea)).then_with(|| na.cmp(nb))
            });
            let aborted = std::sync::atomic::AtomicBool::new(false);
            let results = crate::par::map_owned(work, |(name, entry)| {
                if aborted.load(std::sync::atomic::Ordering::Relaxed) {
                    drop(entry);
                    return Err(());
                }
                let is_clone = clone_items.contains_key(&name);
                let res = measure_one(&name, &entry);
                drop(entry);
                match res {
                    Ok(Some(lowering)) => Ok(Some((name, is_clone, lowering))),
                    Ok(None) => Ok(None),
                    Err(()) => {
                        aborted.store(true, std::sync::atomic::Ordering::Relaxed);
                        Err(())
                    }
                }
            });
            drop(clone_items);
            for res in results {
                match res {
                    Ok(Some((name, is_clone, lowering))) => {
                        absorb_lowering(&name, is_clone, lowering)?;
                    }
                    Ok(None) => {}
                    Err(()) => return None,
                }
            }
        } else {
            for (name, entry) in trial_funcs {
                let is_clone = clone_items.contains_key(&name);
                let res = measure_one(&name, &entry);
                drop(entry);
                match res {
                    Ok(Some(lowering)) => {
                        absorb_lowering(&name, is_clone, lowering)?;
                    }
                    Ok(None) => {}
                    Err(()) => return None,
                }
            }
            drop(clone_items);
        }

        Some(crate::plan::physical_cost::LocalDelta {
            before_min,
            delta_min,
            delta_alloc,
            delta_loop_alloc,
            delta_alloc_term,
            call_graph_changed,
        })
    }
}

/// Builds a lightweight [`LinkItem`] shell carrying only `source`'s `Arc<Interns>` / `Arc<Object>`
/// handle so analytical ABI screening clones never duplicate `ItemSummary`, `OriginTable`,
/// `FnBodyHeader`, `refs`, or baseline `js`.
pub(super) fn interns_shell_link_item(source: &LinkItem) -> LinkItem {
    let summary = Arc::new(
        mires_object::jir::summary::ItemSummary::synthetic_available(
            JsName::new(String::new()),
            None,
        ),
    );
    let jir = match &source.jir {
        crate::item::LinkJir::Synthesized => crate::item::LinkJir::Synthesized,
        crate::item::LinkJir::SummaryOnly { linked_interns, .. } => {
            crate::item::LinkJir::SummaryOnly {
                summary,
                linked_interns: linked_interns.clone(),
            }
        }
        crate::item::LinkJir::Encoded {
            object,
            linked_interns,
            ..
        }
        | crate::item::LinkJir::EvictedFn {
            object,
            linked_interns,
            ..
        } => match linked_interns {
            Some(arc) => crate::item::LinkJir::SummaryOnly {
                summary,
                linked_interns: Some(Arc::clone(arc)),
            },
            None => crate::item::LinkJir::Encoded {
                summary,
                object: Arc::clone(object),
                linked_interns: None,
            },
        },
        crate::item::LinkJir::Decoded {
            object,
            linked_interns,
            ..
        } => match (linked_interns, object) {
            (Some(arc), _) => crate::item::LinkJir::SummaryOnly {
                summary,
                linked_interns: Some(Arc::clone(arc)),
            },
            (None, Some(obj)) => crate::item::LinkJir::Encoded {
                summary,
                object: Arc::clone(obj),
                linked_interns: None,
            },
            (None, None) => crate::item::LinkJir::Synthesized,
        },
    };
    LinkItem {
        name: source.name.clone(),
        kind: source.kind,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: String::new(),
        crate_name: String::new(),
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        synthesized: None,
        jir,
    }
}

/// Charges every allocation in a transitively loop-called item at depth one or deeper.
///
/// The declaration-local term already carries exact higher lexical depths, so propagation is a
/// lower bound rather than a replacement. Keeping this calculation beside the final direct-call
/// closure makes `loop_allocations` and the balanced profile's score describe the same emitted
/// program.
pub(super) fn propagated_alloc_term(
    allocations: u64,
    lexical_term: u64,
    transitively_hot: bool,
    weight_alloc: u64,
) -> u64 {
    if transitively_hot {
        lexical_term.max(allocations.saturating_mul(weight_alloc).saturating_mul(4))
    } else {
        lexical_term
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemKind, LinkJir};
    use mires_object::jir::interns::{Interns, StrId};
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId,
        Signature, Terminator, TypeId,
    };
    use mires_object::jir::summary::{self, ItemClass, ItemSummary};
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor,
        TypeKind,
    };

    use super::*;
    use crate::jir::repr::{FuncBuilder, OpKind, RTerm};
    use crate::plan::abi_flat::{AbiDecision, AbiReason, FlatParam, FlatReturnMode, FlatSig};

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end screening test with shared-caller economic group and partial-group isolation"
    )]
    fn wave9a_abi_screen_with_pruned_plan_preserves_healthy_peer_in_shared_caller_group() {
        const U32: TypeId = TypeId(1);
        const PAIR: TypeId = TypeId(2);
        const NO_ORIGIN: OriginId = OriginId(0);

        let mut interns = Interns::new();
        interns.types.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(U32),
        });
        interns.types.insert(TypeDescriptor {
            id: PAIR,
            name: None,
            kind: TypeKind::Tuple(vec![U32, U32]),
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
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
        });
        let interns = Arc::new(interns);

        let mk_id = |n: u64| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: n,
            },
            instantiation: u128::from(n),
        };
        let mk_sig = |arguments: Vec<TypeId>, result: TypeId| Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                ..AbiSignature::default()
            },
            arguments,
            result,
        };
        let mk_pair_fn = |id: ItemId| -> Func {
            let mut b = FuncBuilder::new(id, mk_sig(vec![PAIR], PAIR));
            let p = b.param(PAIR, NO_ORIGIN);
            let f0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: p,
                    variant: None,
                    field: 0,
                },
                U32,
                NO_ORIGIN,
            );
            let f1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: p,
                    variant: None,
                    field: 1,
                },
                U32,
                NO_ORIGIN,
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: PAIR,
                    variant: 0,
                    active_field: None,
                    fields: vec![f1, f0],
                },
                PAIR,
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        let mk_item = |name: &str, id: ItemId, signature: Signature, refs: &[&str]| -> LinkItem {
            let body = Body::Function(FnBody {
                item: id,
                locals: IndexVec::new(),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
                semantic: BodySemantic::Ordinary,
                signature,
            });
            let hash = summary::semantic_hash(&body, &interns);
            let physical = summary::PhysicalSummary::of(&body, &interns.types, hash);
            let sum = ItemSummary::synthetic_available(JsName::from(name), Some(id))
                .with_hashes(hash, hash)
                .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
                .with_physical(physical)
                .with_class(ItemClass::AGGREGATE);
            LinkItem {
                name: JsName::new(name.to_owned()),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_decoded(
                    sum,
                    body,
                    OriginTable::empty(StrId(0)),
                    Arc::clone(&interns),
                ),
            }
        };

        let good_id = mk_id(901);
        let bad_id = mk_id(902);
        let caller_id = mk_id(903);
        let good_name = JsName::new("screen_good".to_owned());
        let bad_name = JsName::new("screen_bad".to_owned());
        let caller_name = JsName::new("screen_caller".to_owned());

        let good_fn = mk_pair_fn(good_id);
        let bad_fn = mk_pair_fn(bad_id);
        let mut cb = FuncBuilder::new(caller_id, mk_sig(vec![U32, U32], U32));
        let a = cb.param(U32, NO_ORIGIN);
        let b = cb.param(U32, NO_ORIGIN);
        let pv = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                active_field: None,
                fields: vec![a, b],
            },
            PAIR,
            NO_ORIGIN,
        );
        let rg = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: good_id,
                    link_name: StrId(0),
                },
                args: vec![pv],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            PAIR,
            NO_ORIGIN,
        );
        let rb = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: bad_id,
                    link_name: StrId(0),
                },
                args: vec![rg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            PAIR,
            NO_ORIGIN,
        );
        let out = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: rb,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        let caller_fn = cb.finish();

        let table = BTreeMap::from([
            (
                good_name.clone(),
                mk_item("screen_good", good_id, good_fn.sig.clone(), &[]),
            ),
            (
                bad_name.clone(),
                mk_item("screen_bad", bad_id, bad_fn.sig.clone(), &[]),
            ),
            (
                caller_name.clone(),
                mk_item(
                    "screen_caller",
                    caller_id,
                    caller_fn.sig.clone(),
                    &["screen_good", "screen_bad"],
                ),
            ),
        ]);
        let pre_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::from([
            (
                good_name,
                Ok(good_fn
                    .into_verified_with_interns::<PreAbi>(&interns)
                    .expect("good verifies")),
            ),
            (
                bad_name.clone(),
                Ok(bad_fn
                    .into_verified_with_interns::<PreAbi>(&interns)
                    .expect("bad verifies")),
            ),
            (
                caller_name,
                Ok(caller_fn
                    .into_verified_with_interns::<PreAbi>(&interns)
                    .expect("caller verifies")),
            ),
        ]);

        let opts = Opts::default().with_optimized().with_flat_abi(true);
        let mut plan = AbiPlan::plan_with_effects(AbiPlan::input(
            &table,
            &pre_funcs,
            &opts,
            &BTreeSet::new(),
            crate::analysis::reach::InterceptedOpPolicy::baseline(),
        ));
        // Inject a broken ABI signature into `bad_id` while keeping `good_id` valid.
        let broken_sig = FlatSig::from_parts(
            vec![Some(FlatParam::scalar_ref(U32, false, false))],
            FlatReturnMode::Canonical,
        );
        plan.insert_test_target(bad_id, bad_name.clone(), broken_sig);

        // 1. Unpruned screening stays fail-closed (returns None when any touched func declines).
        let unpruned_screener = LocalAbiScreener::new(&table, &pre_funcs, &opts, &plan);
        assert!(
            unpruned_screener.screen_local(&plan).is_none(),
            "LocalAbiScreener must stay fail-closed when an unpruned touched function fails rewrite"
        );

        // 2. Pruning isolates ONLY `bad_id` so `LocalAbiScreener::screen_local` succeeds for `good_id`!
        let pruned = plan.prune_unverifiable_items(&table, &pre_funcs);
        assert!(pruned.call_signature(good_id).is_some());
        assert!(pruned.call_signature(bad_id).is_none());
        assert_eq!(
            pruned.decision(&bad_name).and_then(AbiDecision::reason),
            Some(&AbiReason::PhysicalMeasurement)
        );
        let pruned_screener = LocalAbiScreener::new(&table, &pre_funcs, &opts, &pruned);
        let delta = pruned_screener
            .screen_local(&pruned)
            .expect("pruned plan with healthy peer must screen cleanly with Some(LocalDelta)");
        assert!(
            delta.delta_alloc < 0,
            "healthy PAIR peer should eliminate aggregate allocations: {delta:?}"
        );
    }
}
