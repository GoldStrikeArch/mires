//! Inspection and manipulation of the process's environment (stubs matching
//! upstream `wasm32-unknown-unknown`).

use crate::error::Error;
use crate::ffi::{OsStr, OsString};
use crate::fmt;
use crate::io;
use crate::iter::FusedIterator;
use crate::path::{Path, PathBuf};
use crate::str::Split;
use crate::string::String;

/// Constants describing the target platform.
pub mod consts {
    /// A string describing the architecture (`"wasm32"`).
    pub const ARCH: &str = "wasm32";
    /// A string describing the specific operating system (`"unknown"`).
    pub const OS: &str = "unknown";
    /// A string describing the family of the operating system (`"wasm"`).
    pub const FAMILY: &str = "wasm";
    /// A string describing the ABI environment (`""`).
    pub const ENV: &str = "";
    /// Specifies the filename prefix used for shared libraries.
    pub const DLL_PREFIX: &str = "";
    /// Specifies the filename suffix used for shared libraries.
    pub const DLL_SUFFIX: &str = ".wasm";
    /// Specifies the file extension used for shared libraries.
    pub const DLL_EXTENSION: &str = "wasm";
    /// Specifies the filename suffix used for executable binaries.
    pub const EXE_SUFFIX: &str = ".wasm";
    /// Specifies the file extension used for executable binaries.
    pub const EXE_EXTENSION: &str = "wasm";
}

/// The error type for operations interacting with environment variables.
#[derive(Debug, PartialEq, Eq, Clone)]
pub enum VarError {
    /// The specified environment variable was not present.
    NotPresent,
    /// The specified environment variable was found, but was not valid UTF-8.
    NotUnicode(OsString),
}

impl fmt::Display for VarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VarError::NotPresent => f.write_str("environment variable not found"),
            VarError::NotUnicode(s) => {
                write!(f, "environment variable was not valid unicode: {s:?}")
            }
        }
    }
}

impl Error for VarError {}

/// An iterator over the arguments of a process (empty on JS targets).
#[derive(Debug)]
pub struct Args {
    _private: (),
}

impl Iterator for Args {
    type Item = String;

    #[inline]
    fn next(&mut self) -> Option<String> {
        None
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(0))
    }
}

impl ExactSizeIterator for Args {
    #[inline]
    fn len(&self) -> usize {
        0
    }
}

impl DoubleEndedIterator for Args {
    #[inline]
    fn next_back(&mut self) -> Option<String> {
        None
    }
}

impl FusedIterator for Args {}

/// An iterator over the OS-string arguments of a process (empty on JS targets).
#[derive(Debug)]
pub struct ArgsOs {
    _private: (),
}

impl Iterator for ArgsOs {
    type Item = OsString;

    #[inline]
    fn next(&mut self) -> Option<OsString> {
        None
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(0))
    }
}

impl ExactSizeIterator for ArgsOs {
    #[inline]
    fn len(&self) -> usize {
        0
    }
}

impl DoubleEndedIterator for ArgsOs {
    #[inline]
    fn next_back(&mut self) -> Option<OsString> {
        None
    }
}

impl FusedIterator for ArgsOs {}

/// An iterator over a snapshot of the environment variables (empty on JS targets).
#[derive(Debug)]
pub struct Vars {
    _private: (),
}

impl Iterator for Vars {
    type Item = (String, String);

    #[inline]
    fn next(&mut self) -> Option<(String, String)> {
        None
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(0))
    }
}

impl FusedIterator for Vars {}

/// An iterator over a snapshot of OS-string environment variables (empty on JS targets).
#[derive(Debug)]
pub struct VarsOs {
    _private: (),
}

impl Iterator for VarsOs {
    type Item = (OsString, OsString);

    #[inline]
    fn next(&mut self) -> Option<(OsString, OsString)> {
        None
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(0))
    }
}

impl FusedIterator for VarsOs {}

/// Returns the arguments that this program was started with (empty on JS targets).
#[must_use]
#[inline]
pub fn args() -> Args {
    Args { _private: () }
}

/// Returns the OS-string arguments that this program was started with (empty on JS targets).
#[must_use]
#[inline]
pub fn args_os() -> ArgsOs {
    ArgsOs { _private: () }
}

/// Returns an iterator of `(variable, value)` pairs of strings (empty on JS targets).
#[must_use]
#[inline]
pub fn vars() -> Vars {
    Vars { _private: () }
}

/// Returns an iterator of `(variable, value)` pairs of `OsString`s (empty on JS targets).
#[must_use]
#[inline]
pub fn vars_os() -> VarsOs {
    VarsOs { _private: () }
}

/// Fetches the environment variable `key` from the current process.
#[inline]
pub fn var<K: AsRef<OsStr>>(key: K) -> Result<String, VarError> {
    match var_os(key) {
        Some(val) => match val.into_string() {
            Ok(s) => Ok(s),
            Err(orig) => Err(VarError::NotUnicode(orig)),
        },
        None => Err(VarError::NotPresent),
    }
}

/// Fetches the environment variable `key` as an `OsString`.
#[must_use]
#[inline]
pub fn var_os<K: AsRef<OsStr>>(key: K) -> Option<OsString> {
    let key_str = key.as_ref().to_str()?;
    crate::fs::rofs_env_var(key_str).map(OsString::from)
}

/// Returns the current working directory when a virtual fixture filesystem is
/// mounted, or [`io::ErrorKind::Unsupported`] otherwise.
pub fn current_dir() -> io::Result<PathBuf> {
    crate::fs::rofs_cwd()
}

/// Changes the current working directory (`Unsupported` on JS targets).
pub fn set_current_dir<P: AsRef<Path>>(_path: P) -> io::Result<()> {
    Err(io::const_error!(
        io::ErrorKind::Unsupported,
        "set_current_dir is not supported on JavaScript targets",
    ))
}

/// Returns the full filesystem path of the current running executable (`Unsupported`).
pub fn current_exe() -> io::Result<PathBuf> {
    Err(io::const_error!(
        io::ErrorKind::Unsupported,
        "current_exe is not supported on JavaScript targets",
    ))
}

/// Returns the path of a temporary directory (`"/tmp"`).
#[must_use]
#[inline]
pub fn temp_dir() -> PathBuf {
    PathBuf::from("/tmp")
}

/// Returns the path of the current user's home directory (`None` on JS targets).
#[must_use]
#[inline]
pub fn home_dir() -> Option<PathBuf> {
    None
}

/// An iterator that splits an environment variable into paths (`:`-delimited).
#[must_use = "iterators are lazy and do nothing unless consumed"]
#[derive(Clone)]
pub struct SplitPaths<'a> {
    inner: Split<'a, char>,
}

impl Iterator for SplitPaths<'_> {
    type Item = PathBuf;

    #[inline]
    fn next(&mut self) -> Option<PathBuf> {
        self.inner.next().map(PathBuf::from)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl FusedIterator for SplitPaths<'_> {}

impl fmt::Debug for SplitPaths<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SplitPaths").finish_non_exhaustive()
    }
}

/// Parses input according to POSIX `:` conventions for the `PATH` environment variable.
pub fn split_paths<T: AsRef<OsStr> + ?Sized>(unparsed: &T) -> SplitPaths<'_> {
    let s = unparsed.as_ref().to_str().unwrap_or("");
    SplitPaths {
        inner: s.split(':'),
    }
}

/// The error type returned from [`join_paths`] when an input path contains `:`.
#[derive(Debug)]
pub struct JoinPathsError {
    _private: (),
}

impl fmt::Display for JoinPathsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("path segment contains separator `:`")
    }
}

impl Error for JoinPathsError {}

/// Joins a collection of paths using the POSIX `:` `PATH` separator.
pub fn join_paths<I, T>(paths: I) -> Result<OsString, JoinPathsError>
where
    I: IntoIterator<Item = T>,
    T: AsRef<OsStr>,
{
    let mut joined = OsString::new();
    for (idx, path) in paths.into_iter().enumerate() {
        let s = path.as_ref();
        if s.as_encoded_bytes().contains(&b':') {
            return Err(JoinPathsError { _private: () });
        }
        if idx > 0 {
            joined.push(":");
        }
        joined.push(s);
    }
    Ok(joined)
}
