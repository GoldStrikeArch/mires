//! `jsc-link`: the consumer half of `rustc_codegen_js`.
//!
//! Everything from reading object files to writing the finished program lives here — the graph
//! walk, deduplication, chunking, the source map, the `.d.ts`, the optimization report, and the
//! JIR optimizer. None of it needs a compiler: an object file carries baseline JavaScript, a JIR-S
//! body and a summary, and the schema for all three is
//! [`rcgjs_object`], which is rustc-free by construction.
//!
//! That is the whole point of the split. The linker and the optimizer are a normal cargo crate
//! with a normal `cargo test`, and the dylib is only a producer: MIR in, objects out. The seam is
//! the [`rcgjs_object::manifest`], which the dylib writes before it execs the `jsc-link` binary.

pub mod diag;
pub mod plan_api;

/// Bundled runtime vocabulary, shim index, and pure-Rust runtime emitter, shared via `jsc-runtime`.
pub use jsc_runtime::runtime_emit;
pub(crate) use jsc_runtime::{rt_helper, runtime_shim};

/// The `js!{}` block and `#[js_extern]` descriptor formats, shared via `mires-marker-abi`.
pub(crate) use mires_marker_abi::{block, descriptor};

mod analysis;
mod link;
mod link_dedup;
mod lower;
mod opt;
mod par;
mod plan;
mod profile;
mod report;

/// The shared wire and consumer modules, re-exported under canonical internal names.
pub(crate) use mires_jir_ssa::lane_report;
pub(crate) use mires_jsast::{dts, jsast, minify, ptr, sourcemap};
pub(crate) use rcgjs_object::{item, jslex, manifest, opts};
pub(crate) mod jir {
    pub(crate) use mires_jir_ssa::{conflict, repr};
    pub(crate) use rcgjs_object::jir::*;
}

pub use link::run;
pub use opt::witness::StrictZeroFailuresGuard;
pub use plan_api::{link_plan, LinkPlan, LinkResult};
