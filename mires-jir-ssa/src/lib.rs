//! `mires-jir-ssa`: link-time JIR-R SSA representation, duplicate conflict autopsy, and lane
//! coverage reporting.
//!
//! Consumer-only companion to [`rcgjs_object`]: the rustc codegen backend never compiles or
//! depends on this crate.

pub mod bitset;
pub mod conflict;
pub mod lane_report;
pub mod repr;

pub use bitset::BitSet;
