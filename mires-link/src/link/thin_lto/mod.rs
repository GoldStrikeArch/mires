//! ThinLTO Stage 1 (summary-only whole-program solver) and Stage 2 (partitioned parallel
//! optimization, lowering, and disk cache) pipeline.

pub(crate) mod stage1;
pub(crate) mod stage2;

pub(crate) use stage1::*;
