//! The backend hands rustc's resolved inputs to the linker via [`Manifest`].
//! Keeping the wire type here lets the linker change without rebuilding the
//! backend or invalidating its sysroots. Inspect with `mires-link --print-manifest <path>`.

use std::path::PathBuf;

use crate::opts::Opts;
use serde::{Deserialize, Serialize};

/// The current manifest layout. Bumped whenever a field is added, removed, or reordered: postcard
/// is positional, so a mismatched pair would misread rather than fail.
pub const MANIFEST_VERSION: u16 = 16;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub version: u16,
    /// The validated options, exactly as the backend parsed them. Parsed once, in the compiler, so
    /// that a bad option is reported against the command line that carried it.
    pub opts: Opts,
    /// The crate being linked, for diagnostics.
    pub crate_name: String,
    /// The crate type that made this a program (`bin`/`cdylib`/`dylib`), spelled as rustc spells it.
    pub crate_type: String,
    /// Where the finished program is written, or `None` for stdout.
    pub output: Option<PathBuf>,
    /// Every linked rlib, in `each_linked_rlib` order. Their items are demoted to internal
    /// linkage as they are read, which is what keeps a dependency's exports from rooting the
    /// program.
    pub rlibs: Vec<PathBuf>,
    /// This crate's own objects, in the order they were written: the codegen unit modules, then
    /// the allocator module.
    pub objects: Vec<PathBuf>,
    /// The text of every source file this compilation still holds, keyed by the name rustc prints
    /// in a diagnostic. Only filled when `js-source-map=on`; the map embeds it as
    /// `sourcesContent`.
    pub sources: Vec<(String, String)>,
}
