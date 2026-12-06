//! Fast local-delta economics for a coupled physical ABI plan.
//!
//! Legality only creates a candidate. This module screens each ABI-connected economic group using
//! its uncompressed local minified-byte and allocation deltas, keeping groups that reduce
//! allocations, qualify under speed-preserving ABI shapes, shrink code without regressing
//! allocations, or reshape call-graph edges, subject to a per-group size-growth cap.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::semantic::ItemId;
use crate::plan::abi_flat::{AbiPlan, AbiReason};

const SPEED_SMALL_PROGRAM_SLACK_BYTES: u64 = 4_096;

/// Verdict for one ABI-connected economic group after local measurement screening.
#[derive(Clone, Debug, Eq, PartialEq)]
enum GroupVerdict {
    Keep,
    Drop(AbiReason),
}

/// Fast uncompressed local delta computed over only the functions touched by one economic group.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct LocalDelta {
    pub before_min: u64,
    pub delta_min: i64,
    pub delta_alloc: i64,
    pub delta_loop_alloc: i64,
    #[allow(
        dead_code,
        reason = "populated by lane driver's local screener for allocation-weighted diagnostics"
    )]
    pub delta_alloc_term: i64,
    pub call_graph_changed: bool,
}

/// Evaluates each ABI-connected economic group in `candidate` using `screen` and returns the
/// selected union with terminal rejection reasons recorded for dropped groups.
pub(crate) fn evaluate_groups_local(
    candidate: &AbiPlan,
    screen: impl Fn(&AbiPlan) -> Option<LocalDelta> + Sync,
) -> AbiPlan {
    let groups = candidate.economic_groups();
    let mut order: Vec<usize> = (0..groups.len()).collect();
    order.sort_by(|&a, &b| {
        groups[b]
            .len()
            .cmp(&groups[a].len())
            .then_with(|| a.cmp(&b))
    });
    let scheduled = crate::par::map(&order, |&idx| {
        let plan = candidate.subset(&groups[idx]);
        let verdict = match screen(&plan) {
            None => GroupVerdict::Drop(AbiReason::PhysicalMeasurement),
            Some(delta) => decide_local(&plan, delta),
        };
        (idx, verdict)
    });

    let mut selected: BTreeSet<ItemId> = BTreeSet::new();
    let mut reasons: BTreeMap<ItemId, AbiReason> = BTreeMap::new();
    for (idx, verdict) in scheduled {
        match verdict {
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

fn decide_local(plan: &AbiPlan, delta: LocalDelta) -> GroupVerdict {
    let speed_exempt = plan.has_slice_param()
        || plan.has_off_zero_slice()
        || plan.has_i64_pair_abi()
        || plan.has_byte_str_abi()
        || plan.has_sentinel_result()
        || plan.has_niche_product_result()
        || plan.has_slice_result()
        || plan.has_recursive_result();
    let alloc_win = delta.delta_loop_alloc < 0 || delta.delta_alloc < 0;
    let size_win = delta.delta_min < 0 && delta.delta_alloc <= 0 && delta.delta_loop_alloc <= 0;
    let exempt_ok = speed_exempt
        && (plan.has_byte_str_abi() || (delta.delta_alloc <= 0 && delta.delta_loop_alloc <= 0));
    let within_size_cap = delta.delta_min <= 0
        || (delta.delta_min as u64) <= (delta.before_min / 2).max(SPEED_SMALL_PROGRAM_SLACK_BYTES);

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
        ByteStrParam, FlatParam, FlatResult, FlatSig, SentinelResultShape,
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
                    ok_field: Some((0, TypeId(2))),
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
}
