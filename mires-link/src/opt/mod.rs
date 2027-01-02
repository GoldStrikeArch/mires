//! The JIR-R optimizer: the SSA passes `js-opt=on` runs before JavaScript emission.
//!
//! All pass-control surfaces (`js-opt-passes`, `js-jir-flat-abi`, `MIRES_JIR_PASSES`, and
//! `MIRES_DISABLE_PASSES`) converge in [`pass_config::PassConfig`].
//!
//! * `sroa` ⇒ [`partial_escape`], partial escape analysis and scalar replacement (including
//!   copy-of-literal and literal-into-`bytes_to_int` folding).
//! * `ast-dce` ⇒ `ssa::build_with`'s `fold_runtime_checks` (wired in `lower/mod.rs`) plus [`dce`]
//!   (constant folds, discriminant jump-threading, dead code and trivial parameter elimination) and
//!   [`range`] (bounds-check elision).
//! * `native-representations` ⇒ whole-type native container lowering in `plan::native_types`.
//! * `link-dedup` ⇒ runs at link time on emitted JavaScript items (`link_dedup.rs`).

pub mod bce_hoist;
pub(crate) mod bisect;
pub mod candidates;
pub(crate) mod cfg;
pub(crate) mod copy_elide;
pub mod dce;
pub(crate) mod dead_static_once;
pub mod devirtualize;
pub(crate) mod drop_inline;
pub mod dynamic_witness;
pub(crate) mod emi;
pub(crate) mod graft;
pub mod gvn;
pub mod host_args;
pub mod inline;
pub mod licm;
pub(crate) mod loop_scalar_promote;
pub(crate) mod memo_slots;
pub(crate) mod native_map_fold;
pub(crate) mod native_rc_lower;
pub(crate) mod native_vec_lower;
pub mod partial_escape;
pub mod pass_config;
pub mod pipeline;
pub(crate) mod post_dce;
pub mod projection;
pub mod prune_drops;
pub mod prune_invoke;
pub mod range;
pub(crate) mod react_memo;
pub mod slice_forward;
pub mod slice_iter;
pub(crate) mod soa_vec_lower;
#[cfg(test)]
mod ssa_fuzz;
pub mod tail_call;
pub(crate) mod tx;
pub(crate) mod type_id_fold;
pub mod witness;

#[expect(unused_imports, reason = "re-exported for optimizer unit tests")]
pub use pipeline::{
    optimize, optimize_for_inline_probe, optimize_for_probe,
    optimize_verified_with_facts_and_effects, optimize_with_facts, OptStats,
};
