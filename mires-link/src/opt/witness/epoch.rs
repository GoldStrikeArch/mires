//! Move-consumed witness verification epoch ([`WitnessedPass`]).

use super::{AnchoredWitness, ClosedWitness, WitnessBatch};

/// Move-consumed owning witness epoch pairing a target `T` (a pipeline target, [`VerifiedFunc`],
/// or `&mut Func`) with the [`WitnessBatch`] recorded while `T` is mutated.
///
/// Owning `T` prevents any subsequent pass — in particular a renumbering pass such as DCE — from
/// accessing `T` until the epoch is explicitly closed by [`Self::finish_and_check`],
/// [`Self::finish_unchanged`], or [`Self::abort`]. Dropping an unclosed epoch trips a
/// `debug_assert!`, even when no witnesses were recorded.
#[must_use = "WitnessedPass must be closed via finish_and_check, finish_unchanged, or abort"]
pub(crate) struct WitnessedPass<T> {
    target: Option<T>,
    witnesses: WitnessBatch,
}

impl<T> WitnessedPass<T> {
    /// Starts a new witness epoch owning `target`.
    pub(crate) fn begin(target: T) -> Self {
        Self {
            target: Some(target),
            witnesses: WitnessBatch::new(),
        }
    }

    /// Records a renumber-safe [`ClosedWitness`] into this epoch.
    pub(crate) fn record_closed(&mut self, witness: ClosedWitness) {
        self.witnesses.record_closed(witness);
    }

    /// Records an IR-anchored [`AnchoredWitness`] into this epoch.
    pub(crate) fn record_anchored(&mut self, witness: AnchoredWitness) {
        self.witnesses.record_anchored(witness);
    }

    /// Runs a value-consuming step over the owned target (such as `PipelineTarget::run_step`) and
    /// transfers ownership into the returned epoch. On `Err`, the epoch is automatically closed so
    /// the error path does not trip the `Drop` invariant.
    pub(crate) fn try_step<U, Out, E>(
        mut self,
        step: impl FnOnce(T, &mut WitnessBatch) -> Result<(U, Out), E>,
    ) -> Result<(WitnessedPass<U>, Out), E> {
        let target = self
            .target
            .take()
            .expect("active WitnessedPass always owns its target");
        let mut witnesses = std::mem::take(&mut self.witnesses);
        let (next, out) = step(target, &mut witnesses)?;
        Ok((
            WitnessedPass {
                target: Some(next),
                witnesses,
            },
            out,
        ))
    }

    /// Consumes the epoch, checks all recorded witnesses against `&T`, and releases `T` only if
    /// verification succeeds.
    pub(crate) fn finish_and_check<E>(
        mut self,
        check: impl FnOnce(&mut WitnessBatch, &T) -> Result<(), E>,
    ) -> Result<T, E> {
        let target = self
            .target
            .take()
            .expect("active WitnessedPass always owns its target");
        check(&mut self.witnesses, &target)?;
        Ok(target)
    }

    /// Closes an epoch where no witnesses were recorded (e.g. unchanged pass or disabled witness
    /// mode) and returns `T`.
    ///
    /// Asserts in debug builds that no unchecked witnesses remain in the batch.
    pub(crate) fn finish_unchanged(mut self) -> T {
        debug_assert!(
            self.witnesses.is_empty(),
            "WitnessedPass::finish_unchanged called with {} closed and {} anchored unchecked witnesses",
            self.witnesses.closed.len(),
            self.witnesses.anchored.len(),
        );
        self.target
            .take()
            .expect("active WitnessedPass always owns its target")
    }

    /// Explicitly aborts and discards an epoch (for rollback/error paths) without releasing `T`.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "explicit abort transition exercised by WitnessedPass lifecycle tests"
        )
    )]
    pub(crate) fn abort(mut self) {
        let _ = self.target.take();
        self.witnesses.clear();
    }
}

impl<T> Drop for WitnessedPass<T> {
    fn drop(&mut self) {
        debug_assert!(
            self.target.is_none() || std::thread::panicking(),
            "WitnessedPass dropped without calling finish_and_check, finish_unchanged, or abort \
             ({} closed, {} anchored witnesses)",
            self.witnesses.closed.len(),
            self.witnesses.anchored.len(),
        );
    }
}
