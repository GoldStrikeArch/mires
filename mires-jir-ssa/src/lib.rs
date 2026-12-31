//! `mires-jir-ssa`: link-time JIR-R SSA representation and duplicate conflict autopsy.
//!
//! Consumer-only companion to [`mires_object`]: the rustc codegen backend never compiles or
//! depends on this crate.

pub mod bitset;
pub mod conflict;
pub mod repr;

pub use bitset::BitSet;
pub use repr::{OpEffects, Purity};
