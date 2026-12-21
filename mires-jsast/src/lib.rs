//! `mires-jsast`: JavaScript AST, printer, minifier, AST passes (`optimizer`, `sroa`), source
//! maps, host JS lowering, `.d.ts` renderer, and deployment artifact manifests.
//!
//! Consumer-only companion to [`mires_object`]: the rustc codegen backend never compiles or
//! depends on this crate.

pub mod artifact;
pub mod dts;
pub mod evaluation;
pub mod host;
pub mod jsast;
pub mod minify;
pub mod optimizer;
pub mod ptr;
pub mod sourcemap;
pub mod sroa;
pub(crate) mod str_table;
