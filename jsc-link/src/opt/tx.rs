//! Transactional per-function rewrite helper: clone -> mutate -> verify -> witness check ->
//! commit or rollback.

use crate::jir::repr::{AnyStage, Func, VerifiedFunc};
use crate::jir::TypeTable;

use super::observed_carriers;
use super::witness;

/// Outcome of a transactional per-function rewrite attempt.
#[derive(Debug)]
pub(crate) enum TxOutcome<T, S = AnyStage> {
    /// The mutation closure (or read-only planner) made no changes; the original function is
    /// untouched.
    Unchanged,
    /// The rewritten candidate passed carrier verification and witness validation.
    Committed { func: VerifiedFunc<S>, payload: T },
    /// Verification or witness validation failed; the candidate was discarded.
    RolledBack,
}

/// Clones `func`, applies `mutate`, and validates the candidate with [`Func::into_verified_carriers`]
/// (under [`observed_carriers`]) and `check_witnesses` (when [`witness::enabled`] is true).
///
/// `mutate` returns `Some(payload)` when it made changes worth committing, or `None` when the
/// function was unchanged. `check_witnesses` runs only after verification succeeds and only when
/// witness checking is enabled.
pub(crate) fn try_rewrite_func<T, S>(
    func: &Func,
    table: &TypeTable,
    mutate: impl FnOnce(&mut Func) -> Option<T>,
    check_witnesses: impl FnOnce(&Func, &T) -> bool,
) -> TxOutcome<T, S> {
    let mut candidate = func.clone();
    let Some(payload) = mutate(&mut candidate) else {
        return TxOutcome::Unchanged;
    };
    let carriers = observed_carriers(&candidate);
    let Ok(verified) = candidate.into_verified_carriers::<S>(table, carriers) else {
        return TxOutcome::RolledBack;
    };
    if witness::enabled() && !check_witnesses(&verified, &payload) {
        return TxOutcome::RolledBack;
    }
    TxOutcome::Committed {
        func: verified,
        payload,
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
    use crate::jir::types::{
        IntFacts, IntRepr, JsFacts, LayoutFacts, TypeDescriptor, TypeKind, TypeMeta,
    };

    const I32: TypeId = TypeId(1);
    const NO_ORIGIN: OriginId = OriginId(0);

    fn i32_table() -> TypeTable {
        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                bits: 32,
            },
            layout: LayoutFacts {
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: true,
                    bits: 32,
                    repr: IntRepr::Number,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: I32,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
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
        let func = const_func(1);
        let table = i32_table();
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
        let func = const_func(1);
        let table = i32_table();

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
        assert!(matches!(rolled_back, TxOutcome::RolledBack));
    }
}
