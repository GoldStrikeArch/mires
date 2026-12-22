//! Whole-program verification for `prune_invoke` (`RTerm::Invoke` -> `RTerm::Goto`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, RBlockId, RTerm};

use super::super::prune_invoke;
use super::{current_witness_fault, WitnessFailure};

/// Reason an `RTerm::Invoke` terminator was lowered to `RTerm::Goto`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum InvokePruneReason {
    NoopUnwindChain,
    ProtectedOpCannotThrow,
}

/// One pre-DCE `RTerm::Invoke` block pruned by `prune_invoke`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct InvokePrunedSite {
    pub block: RBlockId,
    pub reason: InvokePruneReason,
}

fn is_invoke_prune_fault_injected() -> bool {
    current_witness_fault().is_some_and(|fault| fault.prune_invoke)
}

/// Reusable whole-program context for `prune_invoke` witness verification.
///
/// Shares [`prune_invoke::ThrowAnalysis`] and [`prune_invoke::check_noop_unwind_chain`] instead of
/// duplicating a mirror throw solver.
pub(crate) struct InvokeCheckProgram<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    pre_funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    live: &'a BTreeSet<JsName>,
    extra_roots: &'a [String],
    fault_injected: bool,
    solved: OnceLock<(
        prune_invoke::ThrowAnalysis<'a, F>,
        prune_invoke::SolvedMayThrow,
    )>,
}

impl<'a, F: std::borrow::Borrow<Func> + Sync> InvokeCheckProgram<'a, F> {
    pub(crate) fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        pre_funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
        live: &'a BTreeSet<JsName>,
        extra_roots: &'a [String],
    ) -> Self {
        Self {
            table,
            pre_funcs,
            live,
            extra_roots,
            fault_injected: is_invoke_prune_fault_injected(),
            solved: OnceLock::new(),
        }
    }

    pub(crate) fn prepare_for_sites<'b>(
        &self,
        sites: impl IntoIterator<Item = (&'b Func, &'b Interns, &'b [InvokePrunedSite])>,
    ) {
        if self.fault_injected || is_invoke_prune_fault_injected() {
            return;
        }
        if sites.into_iter().any(|(_, _, func_sites)| {
            func_sites
                .iter()
                .any(|s| s.reason == InvokePruneReason::ProtectedOpCannotThrow)
        }) {
            let _ = self.solved();
        }
    }

    fn solved(
        &self,
    ) -> &(
        prune_invoke::ThrowAnalysis<'a, F>,
        prune_invoke::SolvedMayThrow,
    ) {
        self.solved.get_or_init(|| {
            let analysis = prune_invoke::ThrowAnalysis::new(
                self.table,
                self.pre_funcs,
                self.live,
                self.extra_roots,
            );
            let solved = analysis.solve_may_throw();
            (analysis, solved)
        })
    }
}

/// Type-erased verifier interface for [`InvokeCheckProgram`] so [`crate::opt::tx::WitnessProof`]
/// does not need to parameterize over the caller's function container type `F`.
pub(crate) trait InvokePruneVerifier: Sync {
    fn verify_pruned(
        &self,
        pre_func: &Func,
        interns: &Interns,
        pruned_sites: &[InvokePrunedSite],
    ) -> Result<(), WitnessFailure>;
}

impl<F: std::borrow::Borrow<Func> + Sync> InvokePruneVerifier for InvokeCheckProgram<'_, F> {
    fn verify_pruned(
        &self,
        pre_func: &Func,
        interns: &Interns,
        pruned_sites: &[InvokePrunedSite],
    ) -> Result<(), WitnessFailure> {
        check_invoke_pruning_with_program(self, pre_func, interns, pruned_sites)
    }
}

/// Verifies `pruned_sites` against `pre_func` using shared [`InvokeCheckProgram`] facts.
pub(crate) fn check_invoke_pruning_with_program<F: std::borrow::Borrow<Func> + Sync>(
    program: &InvokeCheckProgram<'_, F>,
    pre_func: &Func,
    interns: &Interns,
    pruned_sites: &[InvokePrunedSite],
) -> Result<(), WitnessFailure> {
    if program.fault_injected || is_invoke_prune_fault_injected() {
        return Err(WitnessFailure::InvokePrune(
            "injected prune-invoke witness fault".to_owned(),
        ));
    }
    if pruned_sites.is_empty() {
        return Err(WitnessFailure::InvokePrune(
            "no invoke pruning sites recorded".to_owned(),
        ));
    }
    for site in pruned_sites {
        let block = pre_func.blocks.get(site.block).ok_or_else(|| {
            WitnessFailure::InvokePrune(format!("pruned block bb{} does not exist", site.block.0))
        })?;
        let RTerm::Invoke { unwind, .. } = &block.term else {
            return Err(WitnessFailure::InvokePrune(format!(
                "pruned block bb{} did not terminate in RTerm::Invoke",
                site.block.0
            )));
        };
        match site.reason {
            InvokePruneReason::NoopUnwindChain => {
                prune_invoke::check_noop_unwind_chain(
                    pre_func,
                    interns,
                    unwind.block,
                    |link_name| {
                        let name = interns
                            .str(link_name)
                            .ok_or_else(|| format!("unresolvable callee str#{}", link_name.0))?;
                        let callee = program
                            .pre_funcs
                            .get(name)
                            .and_then(|res| res.as_ref().ok())
                            .map(std::borrow::Borrow::borrow)
                            .ok_or_else(|| {
                                format!("unwind callee `{name}` is missing or declined")
                            })?;
                        if prune_invoke::is_empty_return_func(callee) {
                            Ok(())
                        } else {
                            Err(format!("unwind callee `{name}` is not an empty return"))
                        }
                    },
                )
                .map_err(WitnessFailure::InvokePrune)?;
            }
            InvokePruneReason::ProtectedOpCannotThrow => {
                let (analysis, solved) = program.solved();
                for op in block.all_ops() {
                    if analysis.op_throws_solved(pre_func, op, interns, solved) {
                        return Err(WitnessFailure::InvokePrune(format!(
                            "pruned block bb{} contains an op that may throw",
                            site.block.0
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Convenience wrapper for verifying `prune_invoke` sites in unit tests.
#[cfg(test)]
pub(crate) fn check_invoke_pruning<F: std::borrow::Borrow<Func> + Sync>(
    pre_func: &Func,
    interns: &Interns,
    pruned_sites: &[InvokePrunedSite],
    table: &BTreeMap<JsName, LinkItem>,
    pre_funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    extra_roots: &[String],
) -> Result<(), WitnessFailure> {
    let program = InvokeCheckProgram::new(table, pre_funcs, live, extra_roots);
    check_invoke_pruning_with_program(&program, pre_func, interns, pruned_sites)
}
