//! The JIR-R optimizer: the SSA passes `js-opt=on` runs before JavaScript emission.
//!
//! The optimizer maps the five [`crate::opts::OptimizerPass`] names reported by diagnostics as
//! follows:
//!
//! * `sroa` ⇒ [`partial_escape`], partial escape analysis and scalar replacement (including
//!   copy-of-literal and literal-into-`bytes_to_int` folding).
//! * `ast-dce` ⇒ `ssa::build_with`'s `fold_runtime_checks` (wired in `lower/mod.rs`) plus [`dce`]
//!   (constant folds, discriminant jump-threading, dead code and trivial parameter elimination) and
//!   [`range`] (bounds-check elision).
//! * `future-poller` ⇒ `lower/js/host.rs` intercepts the async markers when the pass applies so
//!   the monomorphic poller runs under `js-opt=on`.
//! * `native-representations` ⇒ registered pass name retained for CLI/report compatibility (native
//!   representation planning runs in `plan::native_types` and `plan::enum_repr`).
//! * `link-dedup` ⇒ runs at link time on emitted JavaScript items (`link_dedup.rs`).
//!
//! `js-opt=report` runs no rewrite at all: every `Opts::applies` is false, so [`optimize`] is a
//! no-op and the sidecar reports what the analyses would have found.

pub mod candidates;
pub(crate) mod cfg;
pub(crate) mod copy_elide;
pub mod dce;
pub mod devirtualize;
pub mod gvn;
pub mod host_args;
pub mod inline;
pub mod partial_escape;
pub mod pipeline;
pub mod projection;
pub mod prune_drops;
pub mod prune_invoke;
pub mod range;
pub mod slice_forward;
pub mod slice_iter;
pub(crate) mod tx;
pub(crate) mod type_id_fold;
pub mod witness;

#[expect(unused_imports, reason = "re-exported for optimizer unit tests")]
pub use pipeline::{
    observed_carriers, optimize, optimize_for_inline_probe, optimize_for_probe,
    optimize_verified_for_inline_probe, optimize_verified_for_probe,
    optimize_verified_with_facts_and_effects, optimize_with_facts, OptStats,
};
