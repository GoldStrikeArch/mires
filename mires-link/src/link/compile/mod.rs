//! Lowering can expose new references to prepared items and remove old ones. Recompute
//! reachability from the installed declarations before discarding bodies or reporting zombies.
//!
//! Rejecting a speculative rewrite leaves the original IR available. Declining a shared
//! representation can require a coordinated retry so callers and callees agree. An offered
//! item that still cannot be lowered is a hard link error.

mod driver;
pub(crate) mod fat_region;
mod o_group;
mod report;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use driver::build_vtable_pic_index;
pub(crate) use driver::fold_unused_custom_panic_hook_in_funcs_for;
pub(crate) use driver::refs_of;
#[cfg(test)]
pub(crate) use driver::run;
pub(crate) use driver::run_with_cgu;
pub(crate) use report::{LaneHostStrMode, LaneRun, ReprBlock, ReprDecision};
