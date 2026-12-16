//! Whole-program plans the lane driver makes once, before it optimizes or prints anything.
//!
//! A pass rewrites one function from what that function says. A plan decides something no single
//! function can decide on its own — here, the calling convention of an item, which is a fact about
//! every reference to it in the program — and then rewrites both ends of it. The lane driver runs
//! the plans between phase A (build every `Func`) and phase C (optimize and print each one); see
//! `link/lane.rs`.

pub mod abi_flat;
pub mod bstr_abi;
pub mod cost;
pub mod enum_repr;
pub mod flat_i64_array;
pub mod ir_cost;
pub(crate) mod names;
pub mod native_types;
pub mod physical_cost;
pub mod pod_flat;
pub mod rc_cell;
pub(crate) mod smi_fields;
pub mod soa_vec;
