//! Fast local-delta economics for a coupled physical ABI plan.
//!
//! Legality only creates a candidate. This module screens each ABI-connected economic group using
//! its uncompressed local minified-byte and allocation deltas, keeping groups that reduce
//! allocations, qualify under speed-preserving ABI shapes, shrink code without regressing
//! allocations, or reshape call-graph edges, subject to a per-group size-growth cap.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::item::JsName;
use crate::jir::semantic::ItemId;
use crate::plan::abi_flat::{AbiPlan, AbiReason};

const SPEED_SMALL_PROGRAM_SLACK_BYTES: u64 = 4_096;
const RELEASE_SPEED_ALLOC_WIN_SLACK_BYTES: u64 = 32_768;
/// Matches `LocalAbiScreener::screen_local`'s inner `par::map` threshold (`trial_funcs.len() >= 64`):
/// groups reaching this size run sequentially at the outer level so inner `screen_local` uses all
/// worker threads cleanly without nested `N × N` thread oversubscription.
const LARGE_GROUP_TRIAL_THRESHOLD: usize = 64;

/// Verdict for one ABI-connected economic group after local measurement screening.
#[derive(Clone, Debug, Eq, PartialEq)]
enum GroupVerdict {
    Keep,
    Drop(AbiReason),
}

enum GroupEval {
    Verdict(usize, GroupVerdict),
    DeferredLarge(usize),
}

/// Fast uncompressed local delta computed over only the functions touched by one economic group.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct LocalDelta {
    pub before_min: u64,
    pub delta_min: i64,
    pub delta_alloc: i64,
    pub delta_loop_alloc: i64,
    pub delta_alloc_term: i64,
    pub call_graph_changed: bool,
}

fn estimated_trial_funcs_len(plan: &AbiPlan) -> usize {
    let mut names: HashSet<&JsName> = HashSet::with_capacity(plan.touched_names().len());
    names.extend(plan.touched_names().iter());
    names.extend(plan.retargeted_callers());
    names.extend(plan.site_retargeted_callers());
    names.extend(plan.target_names());
    names.extend(plan.clones().keys());
    names.len()
}

fn eval_one_group(
    plan: &AbiPlan,
    is_release_speed: bool,
    screen: &(impl Fn(&AbiPlan) -> Option<LocalDelta> + Sync),
) -> GroupVerdict {
    match screen(plan) {
        None => GroupVerdict::Drop(AbiReason::PhysicalMeasurement),
        Some(delta) => decide_local(plan, delta, is_release_speed),
    }
}

/// Evaluates each ABI-connected economic group in `candidate` using `screen` and returns the
/// selected union with terminal rejection reasons recorded for dropped groups.
#[cfg(test)]
pub(crate) fn evaluate_groups_local(
    candidate: &AbiPlan,
    screen: impl Fn(&AbiPlan) -> Option<LocalDelta> + Sync,
) -> AbiPlan {
    evaluate_groups_local_for_profile(candidate, false, screen)
}

/// Profile-aware [`evaluate_groups_local`]: under `ReleaseSpeed`, groups delivering allocation
/// or speed-exempt ABI wins are not rejected by the tight `ReleaseSize` size-growth cap.
pub(crate) fn evaluate_groups_local_for_profile(
    candidate: &AbiPlan,
    is_release_speed: bool,
    screen: impl Fn(&AbiPlan) -> Option<LocalDelta> + Sync,
) -> AbiPlan {
    let groups = candidate.economic_groups();
    let mut verdicts: Vec<Option<GroupVerdict>> = (0..groups.len()).map(|_| None).collect();
    if groups.len() <= 1 {
        for (idx, group) in groups.iter().enumerate() {
            let plan = candidate.subset(group);
            verdicts[idx] = Some(eval_one_group(&plan, is_release_speed, &screen));
        }
    } else {
        // Schedule larger groups first (LPT by item count) and build + screen small group subsets
        // inside `par::map` so `candidate.subset` runs in parallel and each subset is dropped
        // immediately instead of holding multiple cloned `AbiPlan` subsets in RAM simultaneously.
        let mut ordered: Vec<(usize, &BTreeSet<ItemId>)> = groups.iter().enumerate().collect();
        ordered.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));

        let outcomes = crate::par::map(&ordered, |&(idx, group)| {
            let plan = candidate.subset(group);
            if estimated_trial_funcs_len(&plan) >= LARGE_GROUP_TRIAL_THRESHOLD {
                drop(plan);
                GroupEval::DeferredLarge(idx)
            } else {
                let verdict = eval_one_group(&plan, is_release_speed, &screen);
                drop(plan);
                GroupEval::Verdict(idx, verdict)
            }
        });

        let mut deferred_large: Vec<usize> = Vec::new();
        for outcome in outcomes {
            match outcome {
                GroupEval::Verdict(idx, verdict) => verdicts[idx] = Some(verdict),
                GroupEval::DeferredLarge(idx) => deferred_large.push(idx),
            }
        }
        // Large groups invoke inner `par::map` inside `screen_local`; evaluate them sequentially at
        // the outer level in deterministic index order, building and dropping each subset lazily
        // one at a time to avoid both nested `N × N` oversubscription and retained large subsets.
        deferred_large.sort_unstable();
        for idx in deferred_large {
            let plan = candidate.subset(&groups[idx]);
            verdicts[idx] = Some(eval_one_group(&plan, is_release_speed, &screen));
        }
    }

    let mut selected: BTreeSet<ItemId> = BTreeSet::new();
    let mut reasons: BTreeMap<ItemId, AbiReason> = BTreeMap::new();
    for (idx, verdict) in verdicts.into_iter().enumerate() {
        match verdict.expect("every economic group produced a verdict") {
            GroupVerdict::Keep => selected.extend(groups[idx].iter().copied()),
            GroupVerdict::Drop(reason) => {
                for &item in &groups[idx] {
                    reasons.insert(item, reason.clone());
                }
            }
        }
    }

    candidate.with_economic_selection(&selected, &reasons)
}

/// Phase-C-only tagged and recursive-parameter ABI shapes leave JIR-R unchanged during
/// `AbiPlan::rewrite_subset_verified`, so analytical JIR-R screening observes zero allocation
/// delta until Phase C expands their lanes.
fn has_phase_c_tagged_or_recursive_param(plan: &AbiPlan) -> bool {
    plan.flat_map().values().any(|sig| {
        sig.params
            .iter()
            .flatten()
            .any(|p| p.tagged().is_some() || p.recursive().is_some())
            || sig.result.as_ref().is_some_and(|r| r.tagged().is_some())
    })
}

fn decide_local(plan: &AbiPlan, delta: LocalDelta, is_release_speed: bool) -> GroupVerdict {
    let speed_exempt = plan.has_slice_param()
        || plan.has_off_zero_slice()
        || plan.has_i64_pair_abi()
        || plan.has_byte_str_abi()
        || plan.has_sentinel_result()
        || plan.has_niche_product_result()
        || plan.has_slice_result()
        || plan.has_recursive_result()
        || has_phase_c_tagged_or_recursive_param(plan);
    let alloc_win = delta.delta_loop_alloc < 0 || delta.delta_alloc < 0;
    let size_win = delta.delta_min < 0 && delta.delta_alloc <= 0 && delta.delta_loop_alloc <= 0;
    let exempt_ok = speed_exempt
        && (plan.has_byte_str_abi() || (delta.delta_alloc <= 0 && delta.delta_loop_alloc <= 0));
    let growth_cap = if is_release_speed && (alloc_win || exempt_ok) {
        delta
            .before_min
            .saturating_mul(4)
            .max(RELEASE_SPEED_ALLOC_WIN_SLACK_BYTES)
    } else {
        (delta.before_min / 2).max(SPEED_SMALL_PROGRAM_SLACK_BYTES)
    };
    let within_size_cap = delta.delta_min <= 0 || (delta.delta_min as u64) <= growth_cap;

    if !(alloc_win || exempt_ok || size_win || delta.call_graph_changed) {
        return GroupVerdict::Drop(AbiReason::HotnessEvidenceMissing);
    }
    if !within_size_cap {
        return GroupVerdict::Drop(AbiReason::SpeedGrowthBudget);
    }
    GroupVerdict::Keep
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::item::JsName;
    use crate::jir::semantic::{DefinitionId, TypeId};
    use crate::plan::abi_flat::{
        ByteStrParam, FlatParam, FlatResult, FlatSig, SentinelOkPayload, SentinelResultShape,
    };

    fn item(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: n,
            },
            instantiation: 0,
        }
    }

    fn plan_with(entries: Vec<(u64, &str, FlatSig)>) -> AbiPlan {
        let mut plan = AbiPlan::default();
        for (id, name, sig) in entries {
            plan.insert_test_target(item(id), JsName::new(name.to_owned()), sig);
        }
        plan
    }

    fn decision_reason<'a>(plan: &'a AbiPlan, name: &str) -> Option<&'a str> {
        plan.decision(&JsName::new(name.to_owned()))
            .and_then(|d| d.reason())
            .map(AbiReason::as_str)
    }

    #[test]
    fn accepts_alloc_loop_alloc_size_and_call_graph_wins() {
        let candidate = plan_with(vec![
            (1, "alloc_win", FlatSig::default()),
            (2, "loop_alloc_win", FlatSig::default()),
            (3, "size_win", FlatSig::default()),
            (4, "call_graph_win", FlatSig::default()),
            (5, "no_evidence", FlatSig::default()),
        ]);

        let selected = evaluate_groups_local(&candidate, |sub| {
            let (&id, _) = sub.flat_map().iter().next()?;
            Some(match id.definition.local_hash {
                1 => LocalDelta {
                    before_min: 1_000,
                    delta_min: 120,
                    delta_alloc: -1,
                    ..LocalDelta::default()
                },
                2 => LocalDelta {
                    before_min: 1_000,
                    delta_min: 200,
                    delta_loop_alloc: -1,
                    ..LocalDelta::default()
                },
                3 => LocalDelta {
                    before_min: 1_000,
                    delta_min: -16,
                    ..LocalDelta::default()
                },
                4 => LocalDelta {
                    before_min: 1_000,
                    delta_min: 80,
                    call_graph_changed: true,
                    ..LocalDelta::default()
                },
                _ => LocalDelta {
                    before_min: 1_000,
                    delta_min: 20,
                    ..LocalDelta::default()
                },
            })
        });

        for n in 1..=4 {
            assert!(
                selected.flat_map().contains_key(&item(n)),
                "group {n} should be accepted"
            );
        }
        assert!(!selected.flat_map().contains_key(&item(5)));
        assert_eq!(
            decision_reason(&selected, "no_evidence"),
            Some("cost.hotness-evidence-missing")
        );
    }

    #[test]
    fn accepts_speed_exempt_shapes_and_guards_alloc_regressions() {
        let slice_sig = FlatSig {
            params: vec![Some(FlatParam::slice(
                TypeId(1),
                vec![TypeId(1), TypeId(2), TypeId(2)],
            ))],
            ..FlatSig::default()
        };
        let i64_sig = FlatSig {
            params: vec![Some(FlatParam::i64_pair(TypeId(3)))],
            ..FlatSig::default()
        };
        let bstr_sig = FlatSig {
            params: vec![Some(FlatParam::byte_str_param(
                TypeId(4),
                TypeId(2),
                ByteStrParam::Full,
            ))],
            ..FlatSig::default()
        };
        let sentinel_sig = FlatSig {
            result: Some(FlatResult::sentinel_result(
                TypeId(5),
                SentinelResultShape {
                    ty: TypeId(5),
                    ok_variant: 0,
                    ok_payload: SentinelOkPayload::Single {
                        field: 0,
                        ty: TypeId(2),
                    },
                    err_variant: 1,
                    err_field: None,
                },
            )),
            ..FlatSig::default()
        };

        let candidate = plan_with(vec![
            (1, "slice_ok", slice_sig.clone()),
            (2, "slice_regresses_alloc", slice_sig),
            (3, "i64_ok", i64_sig),
            (4, "bstr_allows_alloc_delta", bstr_sig),
            (5, "sentinel_ok", sentinel_sig),
        ]);

        let selected = evaluate_groups_local(&candidate, |sub| {
            let (&id, _) = sub.flat_map().iter().next()?;
            Some(match id.definition.local_hash {
                2 | 4 => LocalDelta {
                    before_min: 1_000,
                    delta_min: 64,
                    delta_alloc: 1,
                    ..LocalDelta::default()
                },
                _ => LocalDelta {
                    before_min: 1_000,
                    delta_min: 64,
                    ..LocalDelta::default()
                },
            })
        });

        for n in [1, 3, 4, 5] {
            assert!(
                selected.flat_map().contains_key(&item(n)),
                "speed-exempt group {n} should be accepted"
            );
        }
        assert!(!selected.flat_map().contains_key(&item(2)));
        assert_eq!(
            decision_reason(&selected, "slice_regresses_alloc"),
            Some("cost.hotness-evidence-missing")
        );
    }

    #[test]
    fn enforces_size_cap_slack_and_relative_budget() {
        let candidate = plan_with(vec![
            (1, "small_at_slack", FlatSig::default()),
            (2, "small_over_slack", FlatSig::default()),
            (3, "large_at_half", FlatSig::default()),
            (4, "large_over_half", FlatSig::default()),
        ]);

        let selected = evaluate_groups_local(&candidate, |sub| {
            let (&id, _) = sub.flat_map().iter().next()?;
            Some(match id.definition.local_hash {
                1 => LocalDelta {
                    before_min: 2_000,
                    delta_min: 4_096,
                    delta_alloc: -1,
                    ..LocalDelta::default()
                },
                2 => LocalDelta {
                    before_min: 2_000,
                    delta_min: 4_097,
                    delta_alloc: -1,
                    ..LocalDelta::default()
                },
                3 => LocalDelta {
                    before_min: 20_000,
                    delta_min: 10_000,
                    delta_alloc: -1,
                    ..LocalDelta::default()
                },
                _ => LocalDelta {
                    before_min: 20_000,
                    delta_min: 10_001,
                    delta_alloc: -1,
                    ..LocalDelta::default()
                },
            })
        });

        assert!(selected.flat_map().contains_key(&item(1)));
        assert!(!selected.flat_map().contains_key(&item(2)));
        assert_eq!(
            decision_reason(&selected, "small_over_slack"),
            Some("cost.speed-growth-budget")
        );
        assert!(selected.flat_map().contains_key(&item(3)));
        assert!(!selected.flat_map().contains_key(&item(4)));
        assert_eq!(
            decision_reason(&selected, "large_over_half"),
            Some("cost.speed-growth-budget")
        );
    }

    #[test]
    fn rejects_measurement_failure_without_dropping_other_groups() {
        let candidate = plan_with(vec![
            (1, "measure_failed", FlatSig::default()),
            (2, "measure_ok", FlatSig::default()),
        ]);

        let selected = evaluate_groups_local(&candidate, |sub| {
            let (&id, _) = sub.flat_map().iter().next()?;
            if id.definition.local_hash == 1 {
                None
            } else {
                Some(LocalDelta {
                    before_min: 1_000,
                    delta_min: 10,
                    delta_loop_alloc: -2,
                    ..LocalDelta::default()
                })
            }
        });

        assert!(!selected.flat_map().contains_key(&item(1)));
        assert_eq!(
            decision_reason(&selected, "measure_failed"),
            Some("validation.physical-measurement")
        );
        assert!(selected.flat_map().contains_key(&item(2)));
    }

    #[test]
    fn parallel_evaluation_preserves_deterministic_selection_and_reasons() {
        let entries: Vec<(u64, String)> = (1..=24).map(|n| (n, format!("group_{n}"))).collect();
        let mut candidate = AbiPlan::default();
        for (id, name) in &entries {
            candidate.insert_test_target(item(*id), JsName::new(name.clone()), FlatSig::default());
        }

        let selected = evaluate_groups_local(&candidate, |sub| {
            let (&id, _) = sub.flat_map().iter().next()?;
            match id.definition.local_hash % 4 {
                0 => None,
                1 => Some(LocalDelta {
                    before_min: 1_000,
                    delta_min: -8,
                    ..LocalDelta::default()
                }),
                2 => Some(LocalDelta {
                    before_min: 1_000,
                    delta_min: 5_000,
                    delta_alloc: -1,
                    ..LocalDelta::default()
                }),
                _ => Some(LocalDelta {
                    before_min: 1_000,
                    delta_min: 12,
                    ..LocalDelta::default()
                }),
            }
        });

        for (n, name) in &entries {
            match n % 4 {
                0 => {
                    assert!(!selected.flat_map().contains_key(&item(*n)));
                    assert_eq!(
                        decision_reason(&selected, name),
                        Some("validation.physical-measurement")
                    );
                }
                1 => {
                    assert!(selected.flat_map().contains_key(&item(*n)));
                    assert_eq!(decision_reason(&selected, name), None);
                }
                2 => {
                    assert!(!selected.flat_map().contains_key(&item(*n)));
                    assert_eq!(
                        decision_reason(&selected, name),
                        Some("cost.speed-growth-budget")
                    );
                }
                _ => {
                    assert!(!selected.flat_map().contains_key(&item(*n)));
                    assert_eq!(
                        decision_reason(&selected, name),
                        Some("cost.hotness-evidence-missing")
                    );
                }
            }
        }
    }

    #[test]
    fn large_groups_run_sequentially_on_outer_thread_and_reassemble_deterministically() {
        let mut candidate = plan_with(vec![
            (1, "small_keep", FlatSig::default()),
            (2, "large_keep", FlatSig::default()),
            (3, "large_drop", FlatSig::default()),
            (4, "small_drop", FlatSig::default()),
        ]);
        for large_id in [2u64, 3] {
            candidate.add_test_callers(
                item(large_id),
                (0..LARGE_GROUP_TRIAL_THRESHOLD)
                    .map(|i| JsName::new(format!("caller_{large_id}_{i}"))),
            );
        }

        let main_thread = std::thread::current().id();
        let selected = evaluate_groups_local(&candidate, |sub| {
            let (&id, _) = sub.flat_map().iter().next()?;
            let est = estimated_trial_funcs_len(sub);
            if matches!(id.definition.local_hash, 2 | 3) {
                assert!(est >= LARGE_GROUP_TRIAL_THRESHOLD);
                assert_eq!(
                    std::thread::current().id(),
                    main_thread,
                    "large groups must run sequentially at outer level to avoid nested par::map"
                );
            } else {
                assert!(est < LARGE_GROUP_TRIAL_THRESHOLD);
            }
            Some(match id.definition.local_hash {
                1 | 2 => LocalDelta {
                    before_min: 1_000,
                    delta_min: -16,
                    ..LocalDelta::default()
                },
                _ => LocalDelta {
                    before_min: 1_000,
                    delta_min: 32,
                    ..LocalDelta::default()
                },
            })
        });

        assert!(selected.flat_map().contains_key(&item(1)));
        assert!(selected.flat_map().contains_key(&item(2)));
        assert!(!selected.flat_map().contains_key(&item(3)));
        assert!(!selected.flat_map().contains_key(&item(4)));
        assert_eq!(
            decision_reason(&selected, "large_drop"),
            Some("cost.hotness-evidence-missing")
        );
        assert_eq!(
            decision_reason(&selected, "small_drop"),
            Some("cost.hotness-evidence-missing")
        );
    }

    #[test]
    fn accepts_phase_c_tagged_and_recursive_param_shapes_without_alloc_regression() {
        use crate::plan::abi_flat::{ProductNode, RecursiveShape, TaggedShape};

        let tagged_shape = TaggedShape {
            ty: TypeId(6),
            lanes: Vec::new(),
            payload_lanes: 1,
            fields: vec![(0, 0)],
        };
        let recursive_shape = RecursiveShape {
            ty: TypeId(7),
            root: ProductNode::Product {
                ty: TypeId(7),
                fields: Vec::new(),
            },
            fields: vec![0],
        };
        let tagged_param_sig = FlatSig {
            params: vec![Some(FlatParam::tagged_param(
                TypeId(6),
                tagged_shape.clone(),
            ))],
            ..FlatSig::default()
        };
        let tagged_result_sig = FlatSig {
            result: Some(FlatResult::tagged_result(TypeId(6), tagged_shape)),
            ..FlatSig::default()
        };
        let recursive_param_sig = FlatSig {
            params: vec![Some(FlatParam::recursive_param(TypeId(7), recursive_shape))],
            ..FlatSig::default()
        };

        let candidate = plan_with(vec![
            (1, "tagged_param_ok", tagged_param_sig),
            (2, "tagged_result_ok", tagged_result_sig.clone()),
            (3, "tagged_result_regresses_alloc", tagged_result_sig),
            (4, "recursive_param_ok", recursive_param_sig),
        ]);

        let selected = evaluate_groups_local(&candidate, |sub| {
            let (&id, _) = sub.flat_map().iter().next()?;
            Some(match id.definition.local_hash {
                3 => LocalDelta {
                    before_min: 1_000,
                    delta_min: 16,
                    delta_alloc: 1,
                    ..LocalDelta::default()
                },
                _ => LocalDelta {
                    before_min: 1_000,
                    delta_min: 16,
                    ..LocalDelta::default()
                },
            })
        });

        for n in [1, 2, 4] {
            assert!(
                selected.flat_map().contains_key(&item(n)),
                "Phase-C-only group {n} should be accepted with zero allocation delta"
            );
        }
        assert!(!selected.flat_map().contains_key(&item(3)));
        assert_eq!(
            decision_reason(&selected, "tagged_result_regresses_alloc"),
            Some("cost.hotness-evidence-missing")
        );
    }

    #[test]
    fn release_speed_lifts_growth_cap_for_alloc_wins_while_release_size_keeps_cap() {
        let candidate = plan_with(vec![
            (1, "alloc_win_moderate_growth", FlatSig::default()),
            (2, "alloc_win_extreme_growth", FlatSig::default()),
        ]);
        let screen = |sub: &AbiPlan| {
            let (&id, _) = sub.flat_map().iter().next()?;
            Some(match id.definition.local_hash {
                1 => LocalDelta {
                    before_min: 4_000,
                    delta_min: 12_000,
                    delta_alloc: -2,
                    ..LocalDelta::default()
                },
                _ => LocalDelta {
                    before_min: 4_000,
                    delta_min: 40_000,
                    delta_alloc: -2,
                    ..LocalDelta::default()
                },
            })
        };

        let size_selected = evaluate_groups_local_for_profile(&candidate, false, screen);
        assert!(!size_selected.flat_map().contains_key(&item(1)));
        assert_eq!(
            decision_reason(&size_selected, "alloc_win_moderate_growth"),
            Some("cost.speed-growth-budget")
        );

        let speed_selected = evaluate_groups_local_for_profile(&candidate, true, screen);
        assert!(
            speed_selected.flat_map().contains_key(&item(1)),
            "ReleaseSpeed should accept alloc wins inside its 4x / 32 KiB growth cap"
        );
        assert!(!speed_selected.flat_map().contains_key(&item(2)));
        assert_eq!(
            decision_reason(&speed_selected, "alloc_win_extreme_growth"),
            Some("cost.speed-growth-budget")
        );
    }
}
