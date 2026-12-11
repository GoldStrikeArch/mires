//! `.d.ts` wire representation shared between the producer (`backend/src/dts.rs`) and
//! `mires-jsast::dts` (`module_dts`).
//!
//! Each exported entry point's signature is computed during codegen (where `TyCtxt` is) and
//! serialized as a [`Dts`] inside the object file's S4 baseline section.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// One parameter of an exported entry point's TypeScript signature.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DtsParam {
    /// Raw parameter name (sanitized to a valid JavaScript/TypeScript identifier on render).
    pub name: String,
    /// TypeScript type expression for the parameter.
    pub ty: String,
    /// Whether this trailing `Option<T>` parameter renders with `?` (`name?: ty`).
    pub optional: bool,
}

/// One named TypeScript type alias referenced by a signature.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DtsTypeDecl {
    /// Whether this alias is emitted as `export type` rather than a module-private `type`.
    pub exported: bool,
    /// Right-hand side of `type Name = <body>;`.
    pub body: String,
}

/// One exported entry point's TypeScript signature.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Dts {
    /// Parameters, in the order the function takes them.
    pub params: Vec<DtsParam>,
    /// The TypeScript type the function answers.
    pub ret: String,
    /// Named types this signature refers to, keyed by bare TypeScript alias name. Named rather
    /// than inlined so a type used by two entries is written once and reads as one type.
    pub types: BTreeMap<String, DtsTypeDecl>,
    /// TypeScript `import type <clause>;` clauses required by opaque external types referenced in
    /// this signature (e.g. `* as React from "react"`).
    pub type_imports: BTreeSet<String>,
    /// The Rust signature, for the doc comment. What the TypeScript came from, so a surprising
    /// type can be traced back without recompiling.
    pub rust: String,
    /// TypeScript error type thrown when an exported `Result` rejects, rendered as `@throws`.
    pub throws: Option<String>,
    /// Extracted raw Rust `///` doc comment lines, when present on the exported item.
    pub docs: Vec<String>,
}
