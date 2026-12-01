//! Compute-loop AST optimizations for `ReleaseSpeed`:
//!
//! 1. [`fold_guarded_f2i`]: collapses nested `if (a) { if (b) { ... } }` and replaces guarded
//!    `f2i` `i32`-clamp ternaries inside `[-2147483648, 2147483647]` with `x | 0` (`earcut`).
//! 2. [`elide_dead_fresh_slice_clones`]: deletes redundant `.slice()` clones on single-use fresh
//!    array literals (`compress256` / `Array::into_iter`) and rewrites dead-source
//!    `e = e[h..].to_vec()` on TypedArray `NativeVec`s to in-place `e.buf.copyWithin(...)`
//!    (`big-js` `div`/`normalize`).
//! 3. [`unroll_small_const_loops`]: unrolls pure small constant-trip loops (`2..=10` iters, and
//!    tiny constant-table loops up to `24` iters) so index arithmetic, `%`, `Math.imul`, and
//!    bounds checks constant-fold away (`sha3::permute`).
//! 4. [`eliminate_dominated_guards`]: deletes redundant dominated panic guards (`if (!H)`,
//!    `if (bi)`, `if (!(x < len))`), constant-bounded checks, and multi-slice equal/dominated
//!    length checks (`k.len <= m.len && k.len <= n.len`).
//! 5. [`hoist_loop_invariant_props`]: LICM of invariant `.buf`/`.off`/`.len`/`$b`/`$o`/`$l`
//!    property loads across cold diverging `core$panicking$*` calls (`fflate`, `earcut`).
//! 6. [`version_checked_loops`]: hot/cold loop-versioned BCE emitting a single exact pre-loop
//!    invariant guard (including positive offsets, small constant strides, and multi-slice length
//!    guards) branching to an unchecked fast loop with panic-identical checked fallback.
//! 7. [`smi_ize_counted_loop_steps`]: recognizes tight single-byte `memchr` scan loops into
//!    `indexOf` (`diff/bench-lines`, `diff/bench-patch`) and narrows bounded counted loop
//!    increments from `>>> 0` to `| 0` so V8 keeps induction variables as Smis.
//! 8. [`demote_bitexact_u32_wraps`]: demotes `>>> 0` wraps to `| 0` (or bare Int32) on locals,
//!    copy-aliased local arrays, and integer TypedArray store sinks whose reads transitively feed
//!    only bit-exact 32-bit operations (`compress256`, `sha3::permute`), never demoting indices
//!    or unsigned comparisons.

mod guards;
mod hoist;
mod u32_demote;
mod unroll;
mod util;

#[cfg(test)]
mod tests;

pub(super) use guards::{eliminate_dominated_guards, version_checked_loops};
pub(super) use hoist::hoist_loop_invariant_props;
pub(super) use u32_demote::demote_bitexact_u32_wraps;
pub(super) use unroll::{
    elide_dead_fresh_slice_clones, fold_guarded_f2i, smi_ize_counted_loop_steps,
    unroll_small_const_loops,
};
