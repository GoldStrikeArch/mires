//! Deployment entry-kind wire enum and schema version shared across object headers, CLI options,
//! and the link-time artifact manifest writer (`mires-jsast::artifact`).

pub use mires_config::EntryKind;

/// Increment when the deployment contract changes incompatibly.
pub const ARTIFACT_SCHEMA: u32 = 3;
