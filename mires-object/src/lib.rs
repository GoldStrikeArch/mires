//! Wire contract between the rustc backend and the standalone linker. Keep both
//! rustc and consumer-only IRs out of this crate.
//!
//! Postcard encodes fields by position and variants by index. Append variants to
//! preserve existing indices. Incompatible changes must bump the affected version
//! ([`jir::JIR_SCHEMA`], [`object::FORMAT_VERSION`], [`jir::summary::PHYSICAL_SUMMARY_FORMAT`],
//! [`jir::summary::THIN_SUMMARY_FORMAT`], [`manifest::MANIFEST_VERSION`] or
//! [`artifact::ARTIFACT_SCHEMA`]) so old data is rejected before it can be misinterpreted.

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
pub mod rlib;

pub use rlib::{
    extract_rlib_mires_members, read_rlib_members, RawRlibMember, RlibMember, RlibReadError,
};
