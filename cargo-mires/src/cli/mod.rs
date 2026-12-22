//! Command-line argument parsing and core configuration types for `cargo-mires`.

mod help;
mod parse;
mod types;

#[cfg(test)]
mod tests;

pub use mires_config::{
    CfgSpec, ChunkSpec, DiscoverChunks, EcmaTarget, Edition, MinifyMode, Modules as OutputFormat,
    PanicFmt, PanicMode, Profile, RuntimeDelivery, RuntimeMode, Sha256Hex,
};

pub use help::{help_text, version_text};
pub use parse::parse_args;
pub use types::*;
