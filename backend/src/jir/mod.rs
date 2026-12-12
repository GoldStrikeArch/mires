//! JIR-S production: the tcx side of the `mires-object` schema.
//!
//! [`encode`] turns MIR bodies, statics, and vtables into verified [`Body`]s with their
//! [`OriginTable`]s; [`types`] fills the codegen unit's crate-scope type table. The unit's
//! [`mires_object::jir::Interns`] live on [`crate::cgu::CguCx`] and accumulate across items.
//!
//! [`Body`]: mires_object::jir::semantic::Body
//! [`OriginTable`]: mires_object::jir::origin::OriginTable

pub(crate) mod classify;
pub(crate) mod encode;
pub(crate) mod types;

pub(crate) use mires_object::jir::JirItem;
