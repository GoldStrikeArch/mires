//! Typed SSA `PtrToInt` analysis, address-observation auditing, and address-diff /
//! alignment-mask / zero-equality lowering.
//!
//! Decomposed into cohesive submodules:
//! - [`simplify`]: JS AST simplification of `__rt.addr` comparisons and alignment masks;
//! - [`analysis`]: SSA `PtrToInt` classification (alignment-mask, zero-eq, same-stride diff) and
//!   plan construction;
//! - [`branch_sink`]: branch-guarded tagged-pointer `PtrToInt` sinking and odd-tag-only lowering;
//! - [`audit`]: [`AddrObserveAudit`](audit) over `PtrUseIndex` for `view_may_observe_addr`.

mod analysis;
mod audit;
mod branch_sink;
mod simplify;
#[cfg(test)]
mod tests;

pub(in super::super) use analysis::{
    analyze_ptr_to_int, ptr_addr_stride, AddrDiffLowering, AddrZeroEqLowering, PtrToIntAnalysis,
    PtrToIntInputs, PtrToIntRootPlan, PtrToIntSource,
};
pub(super) use analysis::{
    const_scalar_u32, has_intervening_effect, is_32_num_int, is_non_mutating_between,
};
pub use simplify::{
    simplify_addr_align_mask, simplify_addr_dynamic_align_mask, simplify_addr_zero_eq,
};
