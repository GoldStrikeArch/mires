//! Transactional per-function rewrite helper: clone -> mutate -> verify -> evidence check ->
//! commit or rollback.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::item::{JsName, LinkItem};
use crate::jir::interns::Interns;
use crate::jir::repr::{AnyStage, Func, PassResult, VerifiedFunc};
use crate::jir::{ItemId, NonEmpty, TypeTable, VerifyError};

use super::observed_carriers;
use super::witness::{
    self, AnchoredWitness, ClosedWitness, InvokePruneVerifier, InvokePrunedSite, VtablePicGuard,
    WitnessedPass,
};

/// Process-wide counter of transactional per-function rewrites rejected by IR verification
/// ([`TxOutcome::InvalidIr`]).
static INVALID_IR_ROLLBACKS: AtomicU64 = AtomicU64::new(0);

/// Returns the cumulative count of [`TxOutcome::InvalidIr`] rollbacks observed in this process.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "telemetry reader for invalid-IR rollback tracking and unit tests"
    )
)]
pub(crate) fn invalid_ir_rollback_count() -> u64 {
    INVALID_IR_ROLLBACKS.load(Ordering::Relaxed)
}

#[cfg(test)]
std::thread_local! {
    static ALLOW_INVALID_IR_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Scoped RAII test guard opting into expected [`TxOutcome::InvalidIr`] rollbacks on the current
/// thread without tripping the debug assertion in [`try_rewrite_func`].
#[cfg(test)]
pub(crate) struct AllowInvalidIrGuard {
    _not_send: std::marker::PhantomData<*const ()>,
}

#[cfg(test)]
impl AllowInvalidIrGuard {
    pub(crate) fn new() -> Self {
        ALLOW_INVALID_IR_DEPTH.with(|depth| depth.set(depth.get().saturating_add(1)));
        Self {
            _not_send: std::marker::PhantomData,
        }
    }
}

#[cfg(test)]
impl Drop for AllowInvalidIrGuard {
    fn drop(&mut self) {
        ALLOW_INVALID_IR_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

fn invalid_ir_suppressed() -> bool {
    #[cfg(test)]
    {
        ALLOW_INVALID_IR_DEPTH.with(|depth| depth.get() > 0)
    }
    #[cfg(not(test))]
    {
        false
    }
}

fn record_invalid_ir(item: ItemId, tag: &'static str, err: &VerifyError) {
    INVALID_IR_ROLLBACKS.fetch_add(1, Ordering::Relaxed);
    if !invalid_ir_suppressed() {
        if witness::strict_zero_failures() {
            eprintln!("[tx] invalid IR rolled back ({tag}, item={item:?}): {err}");
        }
        debug_assert!(
            false,
            "transactional rewrite ({tag}, item={item:?}) produced invalid IR: {err}"
        );
    }
}

/// Non-empty proof payload verified independently by [`try_rewrite_func`] before committing.
pub(crate) enum WitnessProof<'a> {
    /// One or more renumber-safe [`ClosedWitness`] entries verified against `table`.
    Closed(NonEmpty<ClosedWitness>),
    /// One or more IR-anchored [`AnchoredWitness`] entries verified against the candidate `Func`
    /// inside a [`WitnessedPass`] epoch before commit.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "anchored proof variant available for transactional passes emitting IR-anchored witnesses"
        )
    )]
    Anchored(NonEmpty<AnchoredWitness>),
    /// One or more program-level [`VtablePicGuard`] entries verified against `items`'s
    /// `Body::Vtable` definitions.
    VtablePic {
        witnesses: NonEmpty<VtablePicGuard>,
        items: &'a BTreeMap<JsName, LinkItem>,
        caller: &'a str,
    },
    /// One or more pruned `RTerm::Invoke` sites (plus optional follow-up DCE [`ClosedWitness`]
    /// entries) verified against the pre-rewrite function and interprocedural throw summary.
    InvokePrune {
        program: &'a dyn InvokePruneVerifier,
        pre_func: &'a Func,
        interns: &'a Interns,
        pruned_sites: NonEmpty<InvokePrunedSite>,
        dce_witnesses: Vec<ClosedWitness>,
    },
}

impl WitnessProof<'_> {
    const fn label(&self) -> &'static str {
        match self {
            Self::Closed(_) => "witnessed:closed",
            Self::Anchored(_) => "witnessed:anchored",
            Self::VtablePic { .. } => "witnessed:vtable-pic",
            Self::InvokePrune { .. } => "witnessed:invoke-prune",
        }
    }
}

/// Proof evidence required for every transactional per-function rewrite in [`try_rewrite_func`].
///
/// Replaces dummy `|_, _| true` and `witness::check_all(&[], ...)` closures with an explicit
/// choice between a non-empty [`WitnessProof`] and a documented structural-only justification.
pub(crate) enum Evidence<'a> {
    /// Non-empty proof evidence checked independently when [`witness::enabled`] is active.
    Witnessed(WitnessProof<'a>),
    /// Explicitly documented structural rewrite with no independent dynamic/proof witness beyond
    /// SSA carrier verification.
    StructuralOnly(&'static str),
}

impl<'a> Evidence<'a> {
    /// Returns [`Evidence::Witnessed`] when `witnesses` is non-empty, or
    /// [`Evidence::StructuralOnly`] with `structural_reason` when cleanup produced no fold
    /// witnesses.
    pub(crate) fn closed_or_structural(
        witnesses: Vec<ClosedWitness>,
        structural_reason: &'static str,
    ) -> Self {
        match NonEmpty::from_vec(witnesses) {
            Some(non_empty) => Self::Witnessed(WitnessProof::Closed(non_empty)),
            None => Self::StructuralOnly(structural_reason),
        }
    }

    /// Returns [`Evidence::Witnessed`] when `witnesses` is non-empty, or
    /// [`Evidence::StructuralOnly`] with `structural_reason` when devirtualization resolved purely
    /// from intra-function origins.
    pub(crate) fn vtable_pic_or_structural(
        witnesses: Vec<VtablePicGuard>,
        items: &'a BTreeMap<JsName, LinkItem>,
        caller: &'a str,
        structural_reason: &'static str,
    ) -> Self {
        match NonEmpty::from_vec(witnesses) {
            Some(non_empty) => Self::Witnessed(WitnessProof::VtablePic {
                witnesses: non_empty,
                items,
                caller,
            }),
            None => Self::StructuralOnly(structural_reason),
        }
    }

    const fn label(&self) -> &'static str {
        match self {
            Self::Witnessed(proof) => proof.label(),
            Self::StructuralOnly(reason) => reason,
        }
    }
}

/// Outcome of a transactional per-function rewrite attempt.
#[derive(Debug)]
#[must_use = "handle transactional rewrite outcome (Committed, Unchanged, InvalidIr, or WitnessRejected)"]
pub(crate) enum TxOutcome<T, S = AnyStage> {
    /// The mutation closure made no changes; the original function is untouched.
    Unchanged,
    /// The rewritten candidate passed carrier verification and evidence validation.
    Committed { func: VerifiedFunc<S>, payload: T },
    /// Carrier/structural IR verification rejected the rewritten candidate. Recorded in
    /// [`invalid_ir_rollback_count`] and asserted loudly in debug/test builds unless opted out via
    /// `AllowInvalidIrGuard`.
    InvalidIr(
        #[expect(
            dead_code,
            reason = "VerifyError payload is preserved for callers and diagnostics inspecting invalid IR"
        )]
        VerifyError,
    ),
    /// The rewritten candidate passed IR verification, but independent witness validation rejected
    /// it and rolled back the rewrite.
    WitnessRejected,
}

/// Clones `func`, applies `mutate`, validates the candidate through [`VerifiedFunc::try_pass`]
/// (under [`observed_carriers`]), and checks the returned [`Evidence`] inside a [`WitnessedPass`]
/// epoch (when [`witness::enabled`] is true), preserving stage `S` without allowing unverified
/// [`Func`]s to forge a stage token.
///
/// `mutate` returns `Some((payload, evidence))` when it made changes worth committing, or `None`
/// when the function was unchanged.
pub(crate) fn try_rewrite_func<'e, T, S>(
    func: &VerifiedFunc<S>,
    table: &TypeTable,
    mutate: impl FnOnce(&mut Func) -> Option<(T, Evidence<'e>)>,
) -> TxOutcome<T, S> {
    let mut rewrite_tag: Option<&'static str> = None;
    match func.clone().try_pass(
        table,
        observed_carriers,
        |candidate| match mutate(candidate) {
            Some((payload, evidence)) => {
                rewrite_tag = Some(evidence.label());
                PassResult::Changed((payload, evidence))
            }
            None => PassResult::Abort(None),
        },
        Some,
    ) {
        Ok((verified, (payload, evidence))) => {
            let mut epoch = WitnessedPass::begin(verified);
            match evidence {
                Evidence::StructuralOnly(reason) => {
                    debug_assert!(
                        !reason.trim().is_empty(),
                        "Evidence::StructuralOnly requires a non-empty justification"
                    );
                    let verified = epoch.finish_unchanged();
                    TxOutcome::Committed {
                        func: verified,
                        payload,
                    }
                }
                Evidence::Witnessed(proof) => {
                    if !witness::enabled() {
                        let verified = epoch.finish_unchanged();
                        return TxOutcome::Committed {
                            func: verified,
                            payload,
                        };
                    }
                    match proof {
                        WitnessProof::Closed(witnesses) => {
                            for w in witnesses {
                                epoch.record_closed(w);
                            }
                            match epoch.finish_and_check(|batch, _| {
                                witness::check_closed(&batch.closed, table)
                            }) {
                                Ok(verified) => TxOutcome::Committed {
                                    func: verified,
                                    payload,
                                },
                                Err(err) => {
                                    if witness::strict_zero_failures() {
                                        eprintln!("[witness] tx closed failure: {err}");
                                    }
                                    TxOutcome::WitnessRejected
                                }
                            }
                        }
                        WitnessProof::Anchored(witnesses) => {
                            for w in witnesses {
                                epoch.record_anchored(w);
                            }
                            match epoch.finish_and_check(|batch, verified| {
                                witness::check_anchored(&batch.anchored, verified, table)
                            }) {
                                Ok(verified) => TxOutcome::Committed {
                                    func: verified,
                                    payload,
                                },
                                Err(err) => {
                                    if witness::strict_zero_failures() {
                                        eprintln!("[witness] tx anchored failure: {err}");
                                    }
                                    TxOutcome::WitnessRejected
                                }
                            }
                        }
                        WitnessProof::VtablePic {
                            witnesses,
                            items,
                            caller,
                        } => {
                            let guards: Vec<VtablePicGuard> = witnesses.into_iter().collect();
                            match epoch.finish_and_check(|_, _| {
                                witness::check_vtable_pic_witnesses(&guards, items)
                            }) {
                                Ok(verified) => TxOutcome::Committed {
                                    func: verified,
                                    payload,
                                },
                                Err(err) => {
                                    if witness::strict_zero_failures() {
                                        eprintln!("[witness] devirt failure ({caller}): {err}");
                                    }
                                    TxOutcome::WitnessRejected
                                }
                            }
                        }
                        WitnessProof::InvokePrune {
                            program,
                            pre_func,
                            interns,
                            pruned_sites,
                            dce_witnesses,
                        } => {
                            for w in dce_witnesses {
                                epoch.record_closed(w);
                            }
                            let sites: Vec<InvokePrunedSite> = pruned_sites.into_iter().collect();
                            match epoch.finish_and_check(|batch, _| {
                                witness::check_closed(&batch.closed, table)
                                    .map_err(|err| err.cause)?;
                                program.verify_pruned(pre_func, interns, &sites)
                            }) {
                                Ok(verified) => TxOutcome::Committed {
                                    func: verified,
                                    payload,
                                },
                                Err(err) => {
                                    if witness::strict_zero_failures() {
                                        eprintln!("[witness] invoke-prune failure: {err}");
                                    }
                                    TxOutcome::WitnessRejected
                                }
                            }
                        }
                    }
                }
            }
        }
        Err(None) => TxOutcome::Unchanged,
        Err(Some(err)) => {
            record_invalid_ir(func.item, rewrite_tag.unwrap_or("unknown"), &err);
            TxOutcome::InvalidIr(err)
        }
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
    use crate::opt::witness::{BoundsFact, CmpOp, IntBytes, NumericBound, ScalarBits};

    const I32: TypeId = TypeId(1);
    const NO_ORIGIN: OriginId = OriginId(0);

    fn i32_table() -> TypeTable {
        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: true,
                    width: mires_object::jir::types::IntWidth::W32,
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
        let outcome: TxOutcome<u32> = try_rewrite_func(&func, &table, |_| None);
        assert!(matches!(outcome, TxOutcome::Unchanged));
    }

    #[test]
    fn commits_valid_rewrite_and_rolls_back_invalid_or_rejected() {
        let table = i32_table();
        let func: VerifiedFunc<AnyStage> = const_func(1).into_verified(&table).expect("valid func");

        let committed: TxOutcome<u128> = try_rewrite_func(&func, &table, |candidate| {
            candidate.blocks[RBlockId(0)].plain_ops[0].kind =
                OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 4 });
            Some((
                42u128,
                Evidence::StructuralOnly("unit test constant replacement"),
            ))
        });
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

        // Valid ClosedWitness proof commits cleanly.
        let closed_ok: TxOutcome<()> = try_rewrite_func(&func, &table, |candidate| {
            candidate.blocks[RBlockId(0)].plain_ops[0].kind =
                OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 });
            let proof = NonEmpty::single(ClosedWitness::ConstFold {
                op: CmpOp::Lt,
                ty: I32,
                l: ScalarBits {
                    bits: 1,
                    bytes: IntBytes::B4,
                },
                r: ScalarBits {
                    bits: 7,
                    bytes: IntBytes::B4,
                },
                result: true,
            });
            Some(((), Evidence::Witnessed(WitnessProof::Closed(proof))))
        });
        assert!(matches!(closed_ok, TxOutcome::Committed { .. }));

        // Deliberate invalid IR: opt in with `AllowInvalidIrGuard`, verify counter increments and
        // `TxOutcome::InvalidIr` is returned.
        let before_invalid = invalid_ir_rollback_count();
        let rolled_back: TxOutcome<()> = {
            let _allow = AllowInvalidIrGuard::new();
            try_rewrite_func(&func, &table, |candidate| {
                candidate.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(999)));
                Some((
                    (),
                    Evidence::StructuralOnly("deliberately broken IR in unit test"),
                ))
            })
        };
        assert!(matches!(rolled_back, TxOutcome::InvalidIr(_)));
        assert!(
            invalid_ir_rollback_count() > before_invalid,
            "InvalidIr rollback must increment telemetry counter"
        );

        // Corrupted ClosedWitness rejects with `WitnessRejected`.
        let witness_rejected: TxOutcome<()> = try_rewrite_func(&func, &table, |candidate| {
            candidate.blocks[RBlockId(0)].plain_ops[0].kind =
                OpKind::Const(ConstTree::Scalar { bits: 99, bytes: 4 });
            let bad = NonEmpty::single(ClosedWitness::ConstFold {
                op: CmpOp::Lt,
                ty: I32,
                l: ScalarBits {
                    bits: 1,
                    bytes: IntBytes::B4,
                },
                r: ScalarBits {
                    bits: 7,
                    bytes: IntBytes::B4,
                },
                result: false,
            });
            Some(((), Evidence::Witnessed(WitnessProof::Closed(bad))))
        });
        if witness::enabled() {
            assert!(matches!(witness_rejected, TxOutcome::WitnessRejected));
        }

        // Corrupted AnchoredWitness rejects with `WitnessRejected`.
        let anchored_rejected: TxOutcome<()> = try_rewrite_func(&func, &table, |candidate| {
            candidate.blocks[RBlockId(0)].plain_ops[0].kind =
                OpKind::Const(ConstTree::Scalar { bits: 11, bytes: 4 });
            let bad = NonEmpty::single(AnchoredWitness::BoundsRemoved {
                block: RBlockId(99),
                index: ValueId(0),
                length: ValueId(0),
                fact: BoundsFact::Numeric(NumericBound::try_new(0, 1).expect("0 < 1")),
            });
            Some(((), Evidence::Witnessed(WitnessProof::Anchored(bad))))
        });
        if witness::enabled() {
            assert!(matches!(anchored_rejected, TxOutcome::WitnessRejected));
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "produced invalid IR")]
    fn invalid_ir_panics_loudly_without_allow_guard() {
        let table = i32_table();
        let func: VerifiedFunc<AnyStage> = const_func(1).into_verified(&table).expect("valid func");
        let _ = try_rewrite_func(&func, &table, |candidate| {
            candidate.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(999)));
            Some(((), Evidence::StructuralOnly("unguarded invalid IR test")))
        });
    }
}
