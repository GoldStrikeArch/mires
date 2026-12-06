//! Transactional per-function rewrite helper: clone -> mutate -> verify -> witness check ->
//! commit or rollback.

use crate::jir::repr::{AnyStage, Func, PassResult, VerifiedFunc};
use crate::jir::{TypeTable, VerifyError};

use super::observed_carriers;
use super::witness;

/// Reason a transactional per-function rewrite attempt rolled back.
#[derive(Debug)]
#[allow(
    dead_code,
    reason = "VerifyError payload is preserved for diagnostics and callers inspecting rollback causes"
)]
pub(crate) enum RollbackReason {
    /// Carrier/structural verification rejected the rewritten candidate.
    VerifyFailed(VerifyError),
    /// Independent witness validation rejected the rewritten candidate.
    WitnessFailed,
}

/// Outcome of a transactional per-function rewrite attempt.
#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "Committed is the dominant short-lived return variant; avoiding Box eliminates a heap allocation per rewritten function"
)]
pub(crate) enum TxOutcome<T, S = AnyStage> {
    /// The mutation closure (or read-only planner) made no changes; the original function is
    /// untouched.
    Unchanged,
    /// The rewritten candidate passed carrier verification and witness validation.
    Committed { func: VerifiedFunc<S>, payload: T },
    /// Verification or witness validation failed; the candidate was discarded.
    RolledBack(RollbackReason),
}

/// Clones `func`, applies `mutate`, and validates the candidate through [`VerifiedFunc::try_pass`]
/// (under [`observed_carriers`]) and `check_witnesses` (when [`witness::enabled`] is true),
/// preserving stage `S` without allowing unverified [`Func`]s to forge a stage token.
///
/// `mutate` returns `Some(payload)` when it made changes worth committing, or `None` when the
/// function was unchanged. `check_witnesses` runs only after verification succeeds and only when
/// witness checking is enabled.
pub(crate) fn try_rewrite_func<T, S>(
    func: &VerifiedFunc<S>,
    table: &TypeTable,
    mutate: impl FnOnce(&mut Func) -> Option<T>,
    check_witnesses: impl FnOnce(&Func, &T) -> bool,
) -> TxOutcome<T, S> {
    match func.clone().try_pass(
        table,
        observed_carriers,
        |candidate| match mutate(candidate) {
            Some(payload) => PassResult::Changed(payload),
            None => PassResult::Abort(None),
        },
        Some,
    ) {
        Ok((verified, payload)) => {
            if witness::enabled() && !check_witnesses(&verified, &payload) {
                return TxOutcome::RolledBack(RollbackReason::WitnessFailed);
            }
            TxOutcome::Committed {
                func: verified,
                payload,
            }
        }
        Err(None) => TxOutcome::Unchanged,
        Err(Some(err)) => TxOutcome::RolledBack(RollbackReason::VerifyFailed(err)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{FuncBuilder, OpKind, RBlockId, RTerm, ValueId};
    use crate::jir::semantic::{
        AbiSignature, ConstTree, DefinitionId, InlineHint, ItemId, Signature, TypeId,
    };
    use crate::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};

    const I32: TypeId = TypeId(1);
    const NO_ORIGIN: OriginId = OriginId(0);

    fn i32_table() -> TypeTable {
        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: true,
                    width: rcgjs_object::jir::types::IntWidth::W32,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: I32,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        table
    }

    fn const_func(bits: u128) -> Func {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 0,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: Vec::new(),
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let c = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits, bytes: 4 }),
            I32,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(c)));
        b.finish()
    }

    #[test]
    fn unchanged_when_mutate_returns_none() {
        let table = i32_table();
        let func: VerifiedFunc<AnyStage> = const_func(1).into_verified(&table).expect("valid func");
        let mut witness_called = false;
        let outcome: TxOutcome<u32> = try_rewrite_func(
            &func,
            &table,
            |_| None,
            |_, _| {
                witness_called = true;
                true
            },
        );
        assert!(matches!(outcome, TxOutcome::Unchanged));
        assert!(!witness_called);
    }

    #[test]
    fn commits_valid_rewrite_and_rolls_back_invalid() {
        let table = i32_table();
        let func: VerifiedFunc<AnyStage> = const_func(1).into_verified(&table).expect("valid func");

        let committed: TxOutcome<u128> = try_rewrite_func(
            &func,
            &table,
            |candidate| {
                candidate.blocks[RBlockId(0)].plain_ops[0].kind =
                    OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 4 });
                Some(42u128)
            },
            |_, _| true,
        );
        match committed {
            TxOutcome::Committed { func: out, payload } => {
                assert_eq!(payload, 42);
                assert_eq!(
                    out.carrier_policy(),
                    crate::jir::repr::CarrierPolicy::BASELINE
                );
                assert_eq!(
                    out.blocks[RBlockId(0)].plain_ops[0].kind,
                    OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 4 })
                );
            }
            other => panic!("expected Committed, got {other:?}"),
        }

        // Introduce an undefined ValueId so carrier verification rejects and rolls back.
        let rolled_back: TxOutcome<()> = try_rewrite_func(
            &func,
            &table,
            |candidate| {
                candidate.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(999)));
                Some(())
            },
            |_, _| true,
        );
        assert!(matches!(
            rolled_back,
            TxOutcome::RolledBack(RollbackReason::VerifyFailed(_))
        ));

        // Witness rejection rolls back with `WitnessFailed`.
        let witness_rejected: TxOutcome<()> = try_rewrite_func(
            &func,
            &table,
            |candidate| {
                candidate.blocks[RBlockId(0)].plain_ops[0].kind =
                    OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 });
                Some(())
            },
            |_, _| false,
        );
        if witness::enabled() {
            assert!(matches!(
                witness_rejected,
                TxOutcome::RolledBack(RollbackReason::WitnessFailed)
            ));
        }
    }
}
