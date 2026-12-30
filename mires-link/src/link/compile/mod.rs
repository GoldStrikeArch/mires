//! Lowering can expose new references to prepared items and remove old ones. Recompute
//! reachability from the installed declarations before discarding bodies or reporting zombies.
//!
//! Rejecting a speculative rewrite leaves the original IR available. Declining a shared
//! representation can require a coordinated retry so callers and callees agree. An offered
//! item that still cannot be lowered is a hard link error.

mod abi_screen;
mod baseline_adapter;
mod commit;
mod driver;
pub(crate) mod fat_region;
pub(crate) mod fn_cache;
pub(crate) use super::hoist_consts::HoistSkippedItemFacts;
mod indexes;
mod monolithic;
mod o_group;
mod phase_c;
pub(crate) mod phase_c_cache;
mod pre_abi_loc;
mod report;
mod stage6_synth;
#[cfg(test)]
mod tests;
mod thin_lto_adapter;

pub(crate) use super::emit::is_weak_getrandom_fallback;
pub(crate) use crate::opt::post_dce::fold_unused_custom_panic_hook_in_funcs_for;
pub(crate) use commit::refs_of;
#[cfg(test)]
pub(crate) use driver::run;
pub(crate) use driver::{
    run_monolithic_dev, run_monolithic_opt, run_partitioned_baseline_lane, run_thin_lto_lane,
};
pub(crate) use fat_region::{
    B1Step, HeapSnapshot, InstalledStrRegion, LaneStrategy, NativeContainerModes, StrProvState,
    WithoutReprBodiesMapGuard,
};
#[cfg(test)]
pub(crate) use phase_c::{build_vtable_pic_index, LoweredBody, LoweredRow};
pub(crate) use phase_c::{Decl, PhaseCRow};
pub(crate) use report::{LaneHostStrMode, LaneOutput, LaneRun, ReprBlock, ReprDecision};
