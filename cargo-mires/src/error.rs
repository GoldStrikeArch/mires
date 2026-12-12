//! Structured error type for `cargo-mires`.

use std::fmt;
use std::io;

/// Crate-wide result alias for `cargo-mires`.
pub type Result<T> = std::result::Result<T, MiresError>;

/// Structured error categories returned across `cargo-mires`.
#[derive(Debug)]
pub enum MiresError {
    /// Invalid command-line syntax, unknown option, or conflicting CLI flags.
    Cli(String),
    /// Filesystem or process I/O error with human-readable operation context.
    Io { context: String, source: io::Error },
    /// An external subprocess (`cargo`, `rustc`, `mires-link`, `rustup`, `curl`, `node`, etc.)
    /// exited unsuccessfully or failed to produce expected output.
    CommandFailed { program: String, detail: String },
    /// Invalid configuration (`[package.metadata.mires]`, wrapper env JSON, target/package lookup).
    Config(String),
    /// Toolchain discovery, download, verification, packaging, or sysroot setup failure.
    Toolchain(String),
    /// Compilation, linking, artifact publishing, or test execution failure.
    Build(String),
    /// Pure-Rust `.tar.gz` archiving or extraction error.
    Archive(String),
    /// Pure-Rust unified-diff patch parsing or application error.
    Patch(String),
}

impl fmt::Display for MiresError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cli(msg)
            | Self::Config(msg)
            | Self::Toolchain(msg)
            | Self::Build(msg)
            | Self::Archive(msg)
            | Self::Patch(msg) => f.write_str(msg),
            Self::Io { context, source } => write!(f, "{context}: {source}"),
            Self::CommandFailed { program, detail } => {
                write!(f, "`{program}` failed: {detail}")
            }
        }
    }
}

impl std::error::Error for MiresError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Construct an [`MiresError::Io`] with contextual information.
pub fn io_err(context: impl Into<String>, source: io::Error) -> MiresError {
    MiresError::Io {
        context: context.into(),
        source,
    }
}

/// Construct an [`MiresError::CommandFailed`] for a failing subprocess invocation.
pub fn command_failed(program: impl Into<String>, detail: impl Into<String>) -> MiresError {
    MiresError::CommandFailed {
        program: program.into(),
        detail: detail.into(),
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;

    #[test]
    fn displays_structured_variants_and_preserves_io_source() {
        assert_eq!(
            MiresError::Cli("bad flag".to_owned()).to_string(),
            "bad flag"
        );
        assert_eq!(
            MiresError::Config("bad metadata".to_owned()).to_string(),
            "bad metadata"
        );
        assert_eq!(
            MiresError::Toolchain("missing bundle".to_owned()).to_string(),
            "missing bundle"
        );
        assert_eq!(
            MiresError::Build("compile error".to_owned()).to_string(),
            "compile error"
        );
        assert_eq!(
            MiresError::Archive("bad tar".to_owned()).to_string(),
            "bad tar"
        );
        assert_eq!(
            MiresError::Patch("hunk failed".to_owned()).to_string(),
            "hunk failed"
        );

        let cmd_err = command_failed("rustc", "exited with status 1");
        assert_eq!(cmd_err.to_string(), "`rustc` failed: exited with status 1");
        assert!(cmd_err.source().is_none());

        let raw_io = io::Error::new(io::ErrorKind::NotFound, "file not found");
        let wrapped = io_err("failed to read `foo.rs`", raw_io);
        assert!(wrapped.to_string().contains("failed to read `foo.rs`"));
        assert!(wrapped.to_string().contains("file not found"));
        assert!(wrapped.source().is_some());
    }
}
