//! Validated relative path newtype rejecting directory traversal, absolute paths, and prefixes.

use std::borrow::Borrow;
use std::fmt;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;

/// Reason a candidate relative path was rejected by [`SafeRelPath`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SafeRelPathError {
    /// Input path was empty.
    Empty,
    /// File name was not valid UTF-8.
    NonUtf8,
    /// Input path contained a NUL (`'\0'`) byte.
    NulByte,
    /// Input path started with `/` or `\`.
    Absolute,
    /// Input path contained a backslash (`'\'`).
    Backslash,
    /// Input path contained an empty path segment (`//` or trailing `/`).
    EmptySegment,
    /// Input path contained a `.` (current-directory) segment.
    CurDirSegment,
    /// Input path contained a `..` (parent-directory) traversal segment.
    ParentTraversal,
    /// Input path contained a drive/prefix specifier (`:`) or non-normal OS path component.
    PrefixOrUnsafeComponent,
}

impl fmt::Display for SafeRelPathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("empty relative path is forbidden"),
            Self::NonUtf8 => f.write_str("path must be valid UTF-8"),
            Self::NulByte => f.write_str("path contains a NUL byte"),
            Self::Absolute => f.write_str("absolute paths are forbidden"),
            Self::Backslash => f.write_str("backslashes are forbidden"),
            Self::EmptySegment => f.write_str("empty path segments are forbidden"),
            Self::CurDirSegment => f.write_str("current-directory (`.`) segments are forbidden"),
            Self::ParentTraversal => f.write_str("path traversal (`..`) is forbidden"),
            Self::PrefixOrUnsafeComponent => {
                f.write_str("drive/prefix specifiers and unsafe path components are forbidden")
            }
        }
    }
}

impl std::error::Error for SafeRelPathError {}

/// Validated non-empty POSIX-style relative path guaranteed to stay strictly within a base
/// directory (no `..` traversal, no absolute prefix, no drive specifier, no backslashes, no NUL
/// bytes, and no empty or `.` segments).
///
/// ```compile_fail
/// use mires_config::SafeRelPath;
/// // Inner field is private so escaping paths cannot be forged directly.
/// let _forged = SafeRelPath("../escape.js".to_owned());
/// ```
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "String", into = "String"))]
pub struct SafeRelPath(String);

impl SafeRelPath {
    /// Strictly validate `raw` as a non-empty POSIX relative path without empty or `.` segments.
    ///
    /// # Errors
    ///
    /// Returns [`SafeRelPathError`] if `raw` is empty, contains NUL bytes, backslashes, leading
    /// slashes, empty segments, `.`, `..`, `:`, or any non-normal OS path component.
    pub fn parse(raw: &str) -> Result<Self, SafeRelPathError> {
        check_raw_prefix_and_chars(raw)?;
        for segment in raw.split('/') {
            match segment {
                "" => return Err(SafeRelPathError::EmptySegment),
                "." => return Err(SafeRelPathError::CurDirSegment),
                ".." => return Err(SafeRelPathError::ParentTraversal),
                _ if segment.contains(':') => {
                    return Err(SafeRelPathError::PrefixOrUnsafeComponent);
                }
                _ => {}
            }
        }
        verify_normal_components(raw)?;
        Ok(Self(raw.to_owned()))
    }

    /// Validate and normalize a POSIX relative path such as a tar archive member or unified-diff
    /// target, skipping benign `.` and redundant `/` segments.
    ///
    /// Returns `Ok(None)` when `raw` refers to the root directory itself (e.g. `"."` or `"./"`).
    ///
    /// # Errors
    ///
    /// Returns [`SafeRelPathError`] if `raw` is empty, contains NUL bytes, backslashes, leading
    /// slashes, `..` traversal, `:`, or any non-normal OS path component.
    pub fn parse_normalized(raw: &str) -> Result<Option<Self>, SafeRelPathError> {
        check_raw_prefix_and_chars(raw)?;
        let mut segments = Vec::new();
        for segment in raw.split('/') {
            match segment {
                "" | "." => continue,
                ".." => return Err(SafeRelPathError::ParentTraversal),
                _ if segment.contains(':') => {
                    return Err(SafeRelPathError::PrefixOrUnsafeComponent);
                }
                _ => segments.push(segment),
            }
        }
        if segments.is_empty() {
            return Ok(None);
        }
        let clean = segments.join("/");
        verify_normal_components(&clean)?;
        Ok(Some(Self(clean)))
    }

    /// Parse a local `./...` ESM/asset module specifier into a strictly validated relative path.
    ///
    /// Returns `None` for bare external specifiers (e.g. `"react"`, `"@scope/ui"`) or any unsafe
    /// or escaping `./...` specifier.
    #[must_use]
    pub fn parse_dot_slash(specifier: &str) -> Option<Self> {
        let rel = specifier.strip_prefix("./")?;
        Self::parse(rel).ok()
    }

    /// Extracts the UTF-8 file name of `path` and validates it as a [`SafeRelPath`].
    ///
    /// # Errors
    ///
    /// Returns [`SafeRelPathError::Empty`] if `path` has no file name,
    /// [`SafeRelPathError::NonUtf8`] if it is not valid UTF-8, or another
    /// [`SafeRelPathError`] if the file name is not a safe relative path.
    pub fn from_file_name(path: &Path) -> Result<Self, SafeRelPathError> {
        let Some(file_name) = path.file_name() else {
            return Err(SafeRelPathError::Empty);
        };
        let Some(name) = file_name.to_str() else {
            return Err(SafeRelPathError::NonUtf8);
        };
        Self::parse(name)
    }

    /// Borrow the validated POSIX relative path string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Borrow the validated relative path as a [`Path`].
    #[must_use]
    pub fn as_path(&self) -> &Path {
        Path::new(&self.0)
    }

    /// Consume this wrapper and return the owned relative path string.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }

    /// Consume this wrapper and return an owned [`PathBuf`].
    #[must_use]
    pub fn into_path_buf(self) -> PathBuf {
        PathBuf::from(self.0)
    }

    /// Join this validated relative path onto `base`.
    #[must_use]
    pub fn join_onto(&self, base: &Path) -> PathBuf {
        base.join(self.as_path())
    }
}

fn check_raw_prefix_and_chars(raw: &str) -> Result<(), SafeRelPathError> {
    if raw.is_empty() {
        return Err(SafeRelPathError::Empty);
    }
    if raw.contains('\0') {
        return Err(SafeRelPathError::NulByte);
    }
    if raw.starts_with('/') || raw.starts_with('\\') {
        return Err(SafeRelPathError::Absolute);
    }
    if raw.contains('\\') {
        return Err(SafeRelPathError::Backslash);
    }
    Ok(())
}

fn verify_normal_components(clean: &str) -> Result<(), SafeRelPathError> {
    let mut components = Path::new(clean).components();
    let Some(first) = components.next() else {
        return Err(SafeRelPathError::Empty);
    };
    if !matches!(first, Component::Normal(_))
        || !components.all(|component| matches!(component, Component::Normal(_)))
    {
        return Err(SafeRelPathError::PrefixOrUnsafeComponent);
    }
    Ok(())
}

impl AsRef<Path> for SafeRelPath {
    fn as_ref(&self) -> &Path {
        self.as_path()
    }
}

impl AsRef<str> for SafeRelPath {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl Borrow<str> for SafeRelPath {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for SafeRelPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SafeRelPath {
    type Err = SafeRelPathError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl TryFrom<String> for SafeRelPath {
    type Error = SafeRelPathError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<SafeRelPath> for String {
    fn from(path: SafeRelPath) -> Self {
        path.0
    }
}

impl From<SafeRelPath> for PathBuf {
    fn from(path: SafeRelPath) -> Self {
        path.into_path_buf()
    }
}

impl PartialEq<str> for SafeRelPath {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for SafeRelPath {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

impl PartialEq<String> for SafeRelPath {
    fn eq(&self, other: &String) -> bool {
        self.0 == *other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_parse_accepts_clean_relative_paths_and_rejects_unsafe_ones() {
        assert_eq!(
            SafeRelPath::parse("client_assets.rs").unwrap().as_str(),
            "client_assets.rs"
        );
        assert_eq!(
            SafeRelPath::parse("gen/sub/app.mjs").unwrap().as_str(),
            "gen/sub/app.mjs"
        );
        assert_eq!(
            SafeRelPath::parse("sub/file.js")
                .unwrap()
                .join_onto(Path::new("/out")),
            PathBuf::from("/out/sub/file.js")
        );

        assert_eq!(SafeRelPath::parse(""), Err(SafeRelPathError::Empty));
        assert_eq!(
            SafeRelPath::parse("a\0b.js"),
            Err(SafeRelPathError::NulByte)
        );
        assert_eq!(
            SafeRelPath::parse("/abs/path.rs"),
            Err(SafeRelPathError::Absolute)
        );
        assert_eq!(
            SafeRelPath::parse(r"\abs\path.rs"),
            Err(SafeRelPathError::Absolute)
        );
        assert_eq!(
            SafeRelPath::parse(r"a\b.js"),
            Err(SafeRelPathError::Backslash)
        );
        assert_eq!(
            SafeRelPath::parse("a//b.js"),
            Err(SafeRelPathError::EmptySegment)
        );
        assert_eq!(
            SafeRelPath::parse("sub/"),
            Err(SafeRelPathError::EmptySegment)
        );
        assert_eq!(
            SafeRelPath::parse("."),
            Err(SafeRelPathError::CurDirSegment)
        );
        assert_eq!(
            SafeRelPath::parse("./shim.mjs"),
            Err(SafeRelPathError::CurDirSegment)
        );
        assert_eq!(
            SafeRelPath::parse("sub/./shim.mjs"),
            Err(SafeRelPathError::CurDirSegment)
        );
        assert_eq!(
            SafeRelPath::parse("../escape.rs"),
            Err(SafeRelPathError::ParentTraversal)
        );
        assert_eq!(
            SafeRelPath::parse("sub/../escape.rs"),
            Err(SafeRelPathError::ParentTraversal)
        );
        assert_eq!(
            SafeRelPath::parse("C:evil.txt"),
            Err(SafeRelPathError::PrefixOrUnsafeComponent)
        );
    }

    #[test]
    fn normalized_parse_handles_tar_and_diff_paths_and_rejects_escapes() {
        assert_eq!(SafeRelPath::parse_normalized(".").unwrap(), None);
        assert_eq!(SafeRelPath::parse_normalized("./").unwrap(), None);
        assert_eq!(
            SafeRelPath::parse_normalized("./bin/mires-link")
                .unwrap()
                .map(SafeRelPath::into_string),
            Some("bin/mires-link".to_owned())
        );
        assert_eq!(
            SafeRelPath::parse_normalized("empty/sub/")
                .unwrap()
                .map(SafeRelPath::into_string),
            Some("empty/sub".to_owned())
        );
        assert_eq!(
            SafeRelPath::parse_normalized("src//lib.rs")
                .unwrap()
                .map(SafeRelPath::into_string),
            Some("src/lib.rs".to_owned())
        );

        assert!(SafeRelPath::parse_normalized("").is_err());
        assert!(SafeRelPath::parse_normalized("/etc/passwd").is_err());
        assert!(SafeRelPath::parse_normalized("../escape").is_err());
        assert!(SafeRelPath::parse_normalized("a/../escape").is_err());
        assert!(SafeRelPath::parse_normalized(r"a\b").is_err());
        assert!(SafeRelPath::parse_normalized("C:foo").is_err());
        assert!(SafeRelPath::parse_normalized("a\0b").is_err());
    }

    #[test]
    fn parse_dot_slash_validates_local_esm_specifiers() {
        for (specifier, expected) in [
            ("./shim.mjs", Some("shim.mjs")),
            ("./sub/shim.mjs", Some("sub/shim.mjs")),
            ("react", None),
            ("@scope/ui", None),
            ("./../escape.js", None),
            ("./sub/../escape.js", None),
            (r"./a\b.js", None),
            ("./", None),
            ("./.", None),
            ("././shim.mjs", None),
            ("./sub/./shim.mjs", None),
            (".//abs.js", None),
            ("./sub/", None),
        ] {
            let actual = SafeRelPath::parse_dot_slash(specifier);
            assert_eq!(
                actual.as_ref().map(SafeRelPath::as_str),
                expected,
                "specifier `{specifier}`"
            );
        }
    }
}
