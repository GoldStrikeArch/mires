//! `rcgjs-object`: the slim rustc-free wire schema shared by the `rustc_codegen_mires` producer
//! and the `jsc-link` consumer.
//!
//! # JIR-S
//!
//! JIR-S is the **semantic** intermediate representation of `rustc_codegen_js` v2: an owned,
//! versioned, MIR-shaped, representation-neutral body per monomorphic item
//! ([`jir::semantic::Body`]), together with the crate-scope tables it refers into — the
//! [`jir::types::TypeTable`] of type descriptors, the [`jir::interns::Interns`] of strings, byte
//! blobs, signatures and source facts — and, beside it, the per-body [`jir::origin::OriginTable`].
//! The producer (the codegen dylib) encodes it from MIR; the consumer lowers it to JavaScript at
//! link time without rustc.
//!
//! # Semantic versus diagnostic
//!
//! Everything in [`jir::semantic`] and [`jir::types`] is semantic: it decides what the program does
//! and takes part in body equality (`Body: Eq`) and, downstream, in the body hash the linker
//! deduplicates on. It carries stable identities only — definition hashes, type id hashes,
//! interned ids — never paths, spans, or printed text, so two crates that describe one monomorphic
//! item through different paths produce equal bodies.
//!
//! Everything in [`jir::origin`] is diagnostic: source facts, local names, inline stacks, item
//! paths. It feeds source maps, warnings, reports and the debugger, is stored separately, and never
//! influences equality, hashing, or lowering.
//!
//! [`jir::decline`] is the one vocabulary of reasons a body, type, operation, or optimization is
//! not taken further; its `Display` reproduces v1's report strings.
//!
//! # Wire scope
//!
//! This crate intentionally carries only the wire contract shared across producer and consumer:
//! the JIR-S schema ([`jir`]), typed index vectors ([`index_vec`]), the object file item model and
//! reader/writer ([`item`], [`object`]), the link manifest ([`manifest`]), parsed `-Cllvm-args`
//! options ([`opts`]), shared identifier/location helpers ([`ident`]), `.d.ts` wire types
//! ([`dts`]), and deployment entry roles ([`artifact`]). Consumer-only JIR-R SSA, JS AST,
//! minifier, AST passes, and emitters live in `mires-jir-ssa` and `mires-jsast`.
//!
//! # Append-only rule
//!
//! Bodies are serialized with postcard, which writes an enum variant as its index. Every `enum` in
//! this crate is therefore **append-only**: a variant may be added at the end; none may be
//! reordered, removed, or have its payload changed. A change that cannot be expressed that way
//! bumps [`jir::JIR_SCHEMA`], and objects written under another schema are rejected, never
//! reinterpreted. Struct fields are positional too: add new fields at the end of a struct only with
//! a schema bump (postcard has no field names to skip by).

pub mod artifact;
pub mod dts;
pub mod ident;
pub mod index_vec;
pub mod item;
pub mod jir;
pub use mires_marker_abi::jslex;
pub mod manifest;
pub mod object;
pub mod opts;
