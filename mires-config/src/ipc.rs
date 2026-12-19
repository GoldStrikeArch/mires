//! Shared `--message-format=json` IPC wire schemas exchanged between `cargo-mires` and `mires-build`.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::{Edition, EntryKind, Modules, Profile, RuntimeMode, Sha256Hex};

/// Canonical schema version emitted and expected by `cargo-mires --message-format=json`.
pub const IPC_JSON_SCHEMA: u32 = 2;

fn default_none<T>() -> Option<T> {
    None
}

const fn default_profile() -> Profile {
    Profile::Dev
}

const fn default_format() -> Modules {
    Modules::Esm
}

const fn default_runtime() -> RuntimeMode {
    RuntimeMode::Inline
}

/// Structured chunk metadata emitted in `cargo-mires build --message-format=json`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct JsonChunkInfo {
    /// Chunk name (e.g., `"counter"`, `"shared"`).
    pub name: String,
    /// Chunk kind (`"entry"` or `"shared"`).
    pub kind: EntryKind,
    /// Published JavaScript file path inside `out_dir`.
    pub path: PathBuf,
    /// Source map emitted beside this chunk, if present.
    #[serde(default)]
    pub source_map: Option<PathBuf>,
    /// TypeScript declarations emitted beside this chunk, if present.
    #[serde(default)]
    pub dts: Option<PathBuf>,
    /// Lowercase hexadecimal SHA-256 digest of the chunk bytes.
    pub sha256: Sha256Hex,
    /// Size of the chunk in bytes.
    pub bytes: u64,
}

/// JSON payload emitted by `cargo-mires build --message-format=json` and parsed by `mires-build`.
///
/// Generic over the optional embedded linker manifest payload `M` (typically `serde_json::Value`)
/// so `mires-config` stays free of a `serde_json` dependency.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct BuildJsonOutput<M = ()> {
    /// Wire schema version (currently [`IPC_JSON_SCHEMA`]).
    pub schema: u32,
    /// Cargo package name that was built.
    #[serde(default)]
    pub package: String,
    /// Resolved Mires compiler profile (`"dev"`, `"release-speed"`, or `"release-size"`).
    #[serde(default = "default_profile")]
    pub profile: Profile,
    /// Output JavaScript module format (`"esm"` or `"script"`).
    #[serde(default = "default_format")]
    pub format: Modules,
    /// Runtime delivery mode (`"inline"`, `"external"`, or `"none"`).
    #[serde(default = "default_runtime")]
    pub runtime: RuntimeMode,
    /// Directory containing all published artifacts.
    pub out_dir: PathBuf,
    /// Primary compiled JavaScript program path.
    pub program: PathBuf,
    /// Source map emitted beside `program`, if enabled.
    #[serde(default)]
    pub source_map: Option<PathBuf>,
    /// TypeScript declarations emitted beside `program`, if enabled.
    #[serde(default)]
    pub dts: Option<PathBuf>,
    /// External runtime shim emitted beside `program`, if applicable.
    #[serde(default)]
    pub runtime_file: Option<PathBuf>,
    /// Generated `package.json` path, if npm packaging was enabled.
    #[serde(default)]
    pub package_json: Option<PathBuf>,
    /// Published linker `.artifacts.json` manifest path, if present.
    #[serde(default)]
    pub manifest_path: Option<PathBuf>,
    /// Embedded parsed linker manifest object, if present.
    #[serde(default = "default_none")]
    pub manifest: Option<M>,
    /// Code-split chunk artifacts emitted alongside `program`.
    #[serde(default)]
    pub chunks: Vec<JsonChunkInfo>,
    /// External bare/non-local JavaScript module specifiers imported by the bundle.
    #[serde(default)]
    pub external_imports: Vec<String>,
    /// Additional published asset paths inside `out_dir` (such as crate-local JS assets and
    /// `--dev-esm` `.parts/` module files).
    #[serde(default)]
    pub extra_files: Vec<PathBuf>,
    /// Transitive local dependency and asset file paths for build-script rerun tracking.
    #[serde(default)]
    pub dep_files: Vec<PathBuf>,
    /// Wall-clock build duration in seconds.
    #[serde(default)]
    pub elapsed_secs: f64,
}

/// JSON payload emitted by `cargo-mires compile --message-format=json` and parsed by `mires-build`.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct CompileJsonOutput {
    /// Wire schema version (currently [`IPC_JSON_SCHEMA`]).
    pub schema: u32,
    /// Input `.rs` source file path.
    #[serde(default)]
    pub input: PathBuf,
    /// Resolved Rust crate name.
    #[serde(default)]
    pub crate_name: String,
    /// Resolved Mires compiler profile (`"dev"`, `"release-speed"`, or `"release-size"`).
    #[serde(default = "default_profile")]
    pub profile: Profile,
    /// Output JavaScript module format (`"esm"` or `"script"`).
    #[serde(default = "default_format")]
    pub format: Modules,
    /// Runtime delivery mode (`"inline"`, `"external"`, or `"none"`).
    #[serde(default = "default_runtime")]
    pub runtime: RuntimeMode,
    /// Rust edition used to compile the input file (`"2021"` or `"2024"`).
    #[serde(default)]
    pub edition: Edition,
    /// Directory containing emitted artifacts.
    pub out_dir: PathBuf,
    /// Primary compiled JavaScript program path.
    pub program: PathBuf,
    /// Source map emitted beside `program`, if enabled.
    #[serde(default)]
    pub source_map: Option<PathBuf>,
    /// TypeScript declarations emitted beside `program`, if enabled.
    #[serde(default)]
    pub dts: Option<PathBuf>,
    /// External runtime shim emitted beside `program`, if applicable.
    #[serde(default)]
    pub runtime_file: Option<PathBuf>,
    /// Linker `.artifacts.json` manifest path, if present.
    #[serde(default)]
    pub manifest_path: Option<PathBuf>,
    /// Wall-clock compile duration in seconds.
    #[serde(default)]
    pub elapsed_secs: f64,
}
