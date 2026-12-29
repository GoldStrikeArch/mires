//! `mires-link`: the `rustc`-free whole-program linker, SSA optimizer, and JavaScript emitter.
//!
//! Reads JIR-S objects and rlibs ([`mires_object`]), runs reachability/deduplication, whole-program
//! analyses and representation planning, SSA optimization (`mires-jir-ssa`), CFG structurization
//! (`structurizer`), JS AST lowering/minification (`mires-jsast`), runtime shim emission
//! (`mires-runtime`), chunk splitting, source maps, `.d.ts` output, and reports. The sole seam with
//! `rustc_codegen_mires` is [`mires_object::manifest`].

pub mod daemon;
pub mod diag;
pub mod plan_api;

/// Bundled runtime vocabulary, shim index, and pure-Rust runtime emitter, shared via `mires-runtime`.
pub use mires_runtime::runtime_emit;
pub(crate) use mires_runtime::{rt_helper, runtime_shim};

/// The `js!{}` block and `js_bindings!` descriptor formats, shared via `mires-marker-abi`.
pub(crate) use mires_marker_abi::{block, descriptor};

mod analysis;
pub(crate) mod decline;
pub(crate) mod env;
pub(crate) mod fast_hash;
mod link;
mod link_dedup;
mod lower;
mod opt;
mod par;
mod plan;
mod profile;
pub(crate) mod ptr_key;
mod report;

/// The shared wire and consumer modules, re-exported under canonical internal names.
pub(crate) use mires_jsast::{dts, jsast, minify, ptr, sourcemap};
pub(crate) use mires_object::{item, jslex, manifest, opts};
pub(crate) mod jir {
    pub(crate) use crate::decline;
    pub(crate) use mires_jir_ssa::{conflict, repr};
    pub(crate) use mires_object::jir::*;
}

pub use link::{run, run_with_rsc_config, run_with_rsc_split};
pub use opt::witness::{StrictZeroFailuresGuard, WitnessStrictness};
pub use plan_api::{link_plan, LinkPlan, LinkResult};
