//! A representation change must agree across every producer and consumer. A calling
//! convention change must also account for references outside the direct call graph.
//! The linker coordinates these decisions and retries dependent rewrites together.

pub mod abi_flat;
pub mod bstr_abi;
pub mod cost;
pub mod enum_repr;
pub(crate) mod flat_common;
pub mod flat_fields;
pub mod flat_i64_array;
pub mod ir_cost;
pub(crate) mod names;
pub mod native_types;
pub mod physical_cost;
pub mod pod_flat;
pub mod rc_cell;
pub(crate) mod smi_fields;
pub mod soa_vec;
pub mod vec_repr;
