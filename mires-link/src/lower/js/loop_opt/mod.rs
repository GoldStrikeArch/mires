//! Loop-invariant code motion (LICM) and loop-body cleanup on lowered JS ASTs.
//!
//! [`hoist_loop_invariant_props`] hoists loop-invariant object-field reads, slice/vector
//! descriptor properties (`.buf`/`.off`/`.len`/`$b`/`$o`/`$l`), and window-slot pointer
//! unpackings across cold diverging panic calls, simplifies proven-plain byte-slice wrappers,
//! and sinks single-arm loop-local computations into their consuming branch.

mod hoist;
mod util;

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(super) use hoist::hoist_loop_invariant_props;
pub(super) use hoist::{
    hoist_loop_invariant_props_with_facts, prune_redundant_bracketed_counter_spills,
    ImmutableSliceFacts,
};
