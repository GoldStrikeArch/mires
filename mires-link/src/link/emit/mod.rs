//! Program and chunk emission: unit printing, item & allocator-shim minification, inline runtime
//! injection, artifact manifests, source maps, `.d.ts` sidecars, export clauses, and stubs.
//!
//! Decomposed into cohesive submodules:
//! - [`emitted`]: [`EmittedItem`], [`Unit`], [`UnitDest`], [`PrintedUnit`], and chunking helpers;
//! - [`print`]: [`print_units`], whole-program item renaming, static `let -> var`, and export
//!   clauses;
//! - [`runtime`]: inline/shared runtime preparation, `BoxSymMode` selection, lexical `__rt.*`
//!   rewriting, and `wasm-bindgen` diagnostics;
//! - [`artifacts`]: deployment manifests, source-map & `.d.ts` sidecars, and dynamic import scans;
//! - [`stubs`]: weak ecosystem fallbacks (`getrandom`), unreachable stubs, and [`is_namer_name`].

mod artifacts;
mod emitted;
mod print;
mod runtime;
mod stubs;
#[cfg(test)]
mod tests;

pub(super) use artifacts::{
    build_deployment_manifest, finalize_deployment_manifest, root_identity,
};
pub(crate) use emitted::EmittedItem;
pub(super) use emitted::{ClientReexport, PrintedUnit, Unit, UnitDest};
#[cfg(test)]
pub(super) use print::print_units_with_opts;
pub(super) use print::{export_name_of, export_name_of_link, print_units};
#[cfg(test)]
pub(crate) use runtime::has_bare_rt_ref;
pub(crate) use runtime::{
    emit_wasm_bindgen_error, host_call_may_expose_box_sym, is_wasm_bindgen_symbol,
    source_may_construct_window_slot, source_may_use_signed_byte_views,
};
pub(super) use runtime::{
    select_local_runtime_specialization_with_prescan, shim_import, InlineRuntime,
    LocalRuntimeSpecialization, SharedRuntime,
};
pub(super) use stubs::{insert_weak_fallbacks, stub_missing_checked_with_live};
pub(crate) use stubs::{is_namer_name, is_weak_getrandom_fallback, stub_missing_checked};
