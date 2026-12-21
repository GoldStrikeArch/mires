//! `mires-runtime`: bundled `runtime/shim.js` vocabulary, helper index, and pure-Rust runtime
//! emitter.
//!
//! Consumer-only runtime crate decoupled from `mires-link`, `mires-jir-ssa`, and `structurizer`:
//!
//! * [`rt_helper`] — single-source typed registry of [`rt_helper::ShimHelper`],
//!   [`rt_helper::MathHelper`], [`rt_helper::RtSymbol`], and [`rt_helper::EffectMask`] metadata.
//! * [`runtime_shim`] — embedded `runtime/shim.js` source, parsed-once [`runtime_shim::ShimIndex`],
//!   typed [`runtime_shim::ShimMemberId`], structural top-level declaration classification
//!   ([`runtime_shim::ShimDeclKind`], [`runtime_shim::TopLevelLetKind`],
//!   [`runtime_shim::ShimLexicalBinding`]), validated transitive closure, and `__rt` member
//!   discovery.
//! * [`runtime_emit`] — pure-Rust runtime shim trimmer, minifier, and manifest-driven emitter
//!   ([`runtime_emit::ShimMode`], [`runtime_emit::LexicalFormat`], [`runtime_emit::RuntimeKnob`],
//!   [`runtime_emit::RuntimeEmitError`]).

pub mod rt_helper;
pub mod runtime_emit;
pub mod runtime_shim;
