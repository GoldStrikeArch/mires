//! The flat direct-call ABI: an aggregate argument passed as its fields.
//!
//! The baseline calling convention gives a Rust argument one JavaScript argument, so
//! `X64::add(&mut h1, h2)` hands the callee two objects — and the callee, which does nothing but
//! read and write `high` and `low`, has to keep them objects because the caller built them that
//! way. Nothing local can fix that: the shape of a call is a fact about *both* ends, so it is a
//! plan over the whole program rather than a pass over one function.
//!
//! [`plan_excluding`] picks the callees whose calling convention this program may change and
//! rewrites both ends of them:
//!
//! * the **callee** takes `k` scalar parameters instead of the aggregate and rebuilds the aggregate
//!   in its entry block, which the partial escape analysis then takes apart again;
//! * the **caller** passes `Field(a, i)` for each field instead of `a`;
//! * a field-only aggregate **result** returns its first field normally and its remaining fields
//!   through the same spill registers used for mutable-reference copy-back, then the caller
//!   rebuilds the semantic result for partial escape analysis to remove.
//!
//! A `&mut T` parameter is copied in the same way and copied *back* at every `Return`: the first
//! out-field rides the callee's return value when the callee returned `()`, and the rest go
//! through **spill registers** — module-scope `let $r1; let $r2; ...` bindings the link step
//! synthesizes as items of their own ([`AbiPlan::spill_items`]), that the callee writes
//! ([`OpKind::SpillWrite`]) right before it returns and the caller reads
//! ([`OpKind::SpillRead`]) right after the call. Flat aggregate results use the same protocol:
//! lane zero is the ordinary return, and lanes one onward precede copy-back fields in the spill
//! bindings.
//!
//! # What makes a callee eligible
//!
//! The rewrite changes what the item's JavaScript declaration accepts. An internal item may change
//! in place only when every reference is a direct call the plan also rewrites. An exported item or
//! one named by a function constant, static, vtable, or function-pointer coercion instead keeps its
//! canonical body and may receive one private flat clone; only proven direct callers retarget to
//! that clone. This is proved, not assumed: candidates still need a plain parameter list (no spread
//! tuple or `#[track_caller]`) and a body the lane lowered. Intrinsic fallbacks, host-marker
//! helpers, drop glue whose names are resolved by type, tracked callers, and other unmodeled
//! boundaries remain refusals. A program split into chunks refuses the plan whole: a spill register
//! is one module-scope binding and may not cross a chunk boundary.
//!
//! Which *parameters* go flat is [`crate::analysis::param_use`]'s question, closed over a fixed
//! point here: a parameter forwarded to another callee's parameter is field-only exactly when that
//! parameter is itself flat.

mod plan;
mod rewrite;
mod shapes;
mod zero_offset;

#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};

const FAST_HASH_K: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Clone, Copy, Default)]
pub(super) struct FastBuildHasher;

pub(super) struct FastHasher(u64);

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0)
    }
}

impl FastHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(FAST_HASH_K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.mix(u64::from_le_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix(tail);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.mix(i as u64);
        self.mix((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

/// Lookup-only deterministic hash map (never iterated for ordered output).
pub(super) type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;
/// Lookup-only deterministic hash set (never iterated for ordered output).
pub(super) type FastSet<K> = HashSet<K, FastBuildHasher>;

pub(crate) use plan::PlannedAbi;
#[cfg(test)]
pub use plan::{plan_excluding, plan_excluding_with_fat_str};
#[expect(unused_imports, reason = "re-exported public flat-ABI planner API")]
pub use plan::{AbiDecision, AbiDecisionRecord, AbiPlan, AbiReason, CrossCrateEvidence};
#[cfg(test)]
pub use rewrite::rewrite_callee;
#[cfg_attr(
    not(test),
    expect(unused_imports, reason = "re-exported for linker and flat-ABI tests")
)]
pub use rewrite::rewrite_calls;
#[cfg(test)]
pub(crate) use rewrite::{rewrite_callee_with_dynamic_witness, rewrite_calls_with_dynamic_witness};
#[cfg(test)]
pub(crate) use shapes::niche_product_result_shape;
#[cfg_attr(
    not(test),
    expect(unused_imports, reason = "re-exported for flat-ABI lowering callers")
)]
pub(crate) use shapes::{niche_payload_needs_clone, sentinel_result_shape};
#[expect(
    unused_imports,
    reason = "re-exported flat-ABI shape types for callers and tests"
)]
pub use shapes::{
    ByValueOptRefResultShape, ByteStrParam, ClosureNode, FlatParam, FlatParamKind, FlatResult,
    FlatResultKind, FlatReturnMode, FlatReturnModeRef, FlatSig, LaneComponent, NichePayloadShape,
    NicheProductResultShape, NonEmptyFields, ParamAccess, ProductNode, RecursiveShape,
    ScalarRefAccess, SentinelResultShape, TaggedLane, TaggedShape, TaggedSubLane,
};
