//! Post-lowering JS-AST loop passes (Step B6): canonical counted-loop normalization,
//! invariant guard unswitching, contiguous `TypedArray` copy-loop lowering, and
//! induction-variable multiplication strength reduction.
//!
//! Loop-invariant property, slice-descriptor, scalar-counter, window, and dyn-PIC hoisting now
//! live in typed SSA (`opt/loop_scalar_promote.rs`, `opt/licm.rs`, `opt/bce_hoist.rs`,
//! `opt/partial_escape/slice_sink.rs`) and Phase C preheader emission (`emit/loop_preheader.rs`).

mod hoist;
mod util;

#[cfg(test)]
pub(super) use hoist::hoist_loop_invariant_props;
pub(super) use hoist::{optimize_loops, ImmutableSliceFacts};
