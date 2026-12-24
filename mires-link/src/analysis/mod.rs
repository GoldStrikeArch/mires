//! Whole-function analyses the lane's plans and passes read, over JIR-R.
//!
//! Nothing here rewrites: an analysis answers a question about a [`crate::jir::repr::Func`] and
//! the caller decides what to do with the answer. They live outside `opt/` because a *plan*
//! (`crate::plan`) reads them too, and a plan runs before any pass does.

pub mod alloc_sites;
pub mod arena;
pub mod ascii;
pub mod byte_views;
pub mod callgraph;
pub mod dataflow;
pub mod effects;
pub mod field_effects;
pub mod func_table;
pub mod graph;
pub mod heap;
pub mod host_str_region;
pub mod intrinsic;
pub mod js_alloc;
pub mod param_use;
pub mod program_index;
pub mod ptr_world;
pub(crate) mod reach;
pub mod refs;
pub mod std_index;
pub mod str_provenance;
pub(crate) mod type_escape;
pub mod utf16_str;
pub mod vocab;
