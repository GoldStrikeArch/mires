use std::{io, path::PathBuf, process::ExitStatus};

pub type Result<T = ()> = std::result::Result<T, BuildError>;

/// Errors that can occur while compiling a Rust crate or standalone `.rs` file to JavaScript.
#[derive(Debug, thiserror::Error)]
pub enum BuildError {
    #[error("`OUT_DIR` is not set; call from a Cargo build script or set `.out_dir(...)`")]
    NoOutDir,
    #[error(
        "JSC_PANIC={value:?} names no build mode; leave it unset (unwind) or set it to `abort`"
    )]
    PanicMode { value: String },
    #[error("no Cargo manifest at {}", path.display())]
    ManifestMissing { path: PathBuf },
    #[error(
        "could not locate the `cargo-mires` executable (searched: {}); \
         install it with `cargo binstall cargo-mires` or `cargo install cargo-mires`, \
         or build it from a checkout with `cargo build --release -p cargo-mires`",
        searched
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )]
    CargoMiresMissing { searched: Vec<PathBuf> },
    #[error(
        "cargo-mires exited with {status}{}{}",
        if stderr.trim().is_empty() { "" } else { ":\n" },
        stderr.trim()
    )]
    CargoMires { status: ExitStatus, stderr: String },
    #[error("failed to parse `cargo-mires --message-format=json` output: {detail}")]
    InvalidCargoMiresJson { detail: String },
    #[error(
        "invalid Rust module file name `{path}` (expected a non-empty relative path inside out_dir)"
    )]
    InvalidRustModulePath { path: String },
    #[error(
        "invalid output file name `{path}` (expected a non-empty relative path inside out_dir)"
    )]
    InvalidOutputName { path: String },
    #[error("invalid Rust edition `{value}` (expected `2021` or `2024`)")]
    InvalidEdition { value: String },
    #[error("invalid `--cfg` specification `{spec}`: {detail}")]
    InvalidCfg { spec: String, detail: String },
    #[error("invalid mires-build configuration: {detail}")]
    InvalidConfig { detail: String },
    #[error("the compiler produced no {}", path.display())]
    MissingOutput { path: PathBuf },
    #[error("io error at {}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}
