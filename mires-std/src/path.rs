//! Cross-platform POSIX-style path manipulation (`Path`, `PathBuf`, `Component`, `Components`).

use crate::borrow::{Borrow, Cow, ToOwned};
use crate::boxed::Box;
use crate::clone::CloneToUninit;
use crate::cmp::Ordering;
use crate::collections::TryReserveError;
use crate::convert::Infallible;
use crate::error::Error;
use crate::ffi::{OsStr, OsString};
use crate::fmt;
use crate::hash::{Hash, Hasher};
use crate::io;
use crate::iter::FusedIterator;
use crate::ops::{Deref, DerefMut};
use crate::rc::Rc;
use crate::str::FromStr;
use crate::string::String;
use crate::sync::Arc;

/// The primary separator of path components (`'/'`).
pub const MAIN_SEPARATOR: char = '/';

/// The primary separator of path components as a string (`"/"`).
pub const MAIN_SEPARATOR_STR: &str = "/";

/// Determines whether the character is one of the permitted path separators.
#[must_use]
#[inline]
pub fn is_separator(c: char) -> bool {
    c == '/'
}

/// Makes the path absolute without accessing the filesystem (returns `Unsupported`
/// for relative paths when `env::current_dir()` is unavailable).
pub fn absolute<P: AsRef<Path>>(path: P) -> io::Result<PathBuf> {
    let path = path.as_ref();
    if path.as_os_str().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "cannot make an empty path absolute",
        ));
    }
    let joined;
    let abs = if path.is_absolute() {
        path
    } else {
        let mut cwd = crate::env::current_dir()?;
        cwd.push(path);
        joined = cwd;
        joined.as_path()
    };
    let mut out = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    Ok(out)
}

/// An error returned from [`Path::strip_prefix`] if the prefix was not found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StripPrefixError(());

impl fmt::Display for StripPrefixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("prefix not found")
    }
}

impl Error for StripPrefixError {}

/// Windows path prefixes, e.g., `C:` or `\\server\share`.
///
/// Provided for cross-platform API compatibility with upstream `std::path`;
/// POSIX/JS paths do not produce prefix components.
#[derive(Copy, Clone, Debug, Hash, PartialOrd, Ord, PartialEq, Eq)]
pub enum Prefix<'a> {
    /// Verbatim prefix, e.g., `\\?\cat_pics`.
    Verbatim(&'a OsStr),
    /// Verbatim prefix using Windows' UNC, e.g., `\\?\UNC\server\share`.
    VerbatimUNC(&'a OsStr, &'a OsStr),
    /// Verbatim disk prefix, e.g., `\\?\C:`.
    VerbatimDisk(u8),
    /// Device namespace prefix, e.g., `\\.\COM42`.
    DeviceNS(&'a OsStr),
    /// UNC prefix, e.g., `\\server\share`.
    UNC(&'a OsStr, &'a OsStr),
    /// Prefix `C:` for the given disk drive.
    Disk(u8),
}

impl<'a> Prefix<'a> {
    /// Determines if the prefix is verbatim, i.e., begins with `\\?\`.
    #[inline]
    #[must_use]
    pub fn is_verbatim(&self) -> bool {
        matches!(
            *self,
            Prefix::Verbatim(_) | Prefix::VerbatimDisk(_) | Prefix::VerbatimUNC(..)
        )
    }
}

/// A structure wrapping a Windows path prefix as well as its unparsed string representation.
///
/// Does not occur on Unix or JavaScript targets.
#[derive(Copy, Clone, Eq, Debug)]
pub struct PrefixComponent<'a> {
    raw: &'a OsStr,
    parsed: Prefix<'a>,
}

impl<'a> PrefixComponent<'a> {
    /// Returns the parsed prefix data.
    #[must_use]
    #[inline]
    pub fn kind(&self) -> Prefix<'a> {
        self.parsed
    }

    /// Returns the raw [`OsStr`] slice for this prefix.
    #[must_use]
    #[inline]
    pub fn as_os_str(&self) -> &'a OsStr {
        self.raw
    }
}

impl<'a> PartialEq for PrefixComponent<'a> {
    #[inline]
    fn eq(&self, other: &PrefixComponent<'a>) -> bool {
        self.parsed == other.parsed
    }
}

impl<'a> PartialOrd for PrefixComponent<'a> {
    #[inline]
    fn partial_cmp(&self, other: &PrefixComponent<'a>) -> Option<Ordering> {
        PartialOrd::partial_cmp(&self.parsed, &other.parsed)
    }
}

impl Ord for PrefixComponent<'_> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        Ord::cmp(&self.parsed, &other.parsed)
    }
}

impl Hash for PrefixComponent<'_> {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.parsed.hash(h);
    }
}

/// A single component of a path.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Component<'a> {
    /// A Windows path prefix, e.g., `C:` or `\\server\share`. Does not occur on JS/POSIX.
    Prefix(PrefixComponent<'a>),
    /// The root directory component (`/`).
    RootDir,
    /// A reference to the current directory (`.`).
    CurDir,
    /// A reference to the parent directory (`..`).
    ParentDir,
    /// A normal path component (file or directory name).
    Normal(&'a OsStr),
}

impl<'a> Component<'a> {
    /// Extracts the underlying [`OsStr`] slice.
    #[must_use]
    pub fn as_os_str(self) -> &'a OsStr {
        match self {
            Component::Prefix(p) => p.as_os_str(),
            Component::RootDir => OsStr::new("/"),
            Component::CurDir => OsStr::new("."),
            Component::ParentDir => OsStr::new(".."),
            Component::Normal(s) => s,
        }
    }
}

impl AsRef<OsStr> for Component<'_> {
    #[inline]
    fn as_ref(&self) -> &OsStr {
        self.as_os_str()
    }
}

impl AsRef<Path> for Component<'_> {
    #[inline]
    fn as_ref(&self) -> &Path {
        Path::new(self.as_os_str())
    }
}

/// Helper struct for safely printing [`Path`] values with [`fmt::Display`].
pub struct Display<'a> {
    path: &'a Path,
}

impl fmt::Debug for Display<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.path.as_str(), f)
    }
}

impl fmt::Display for Display<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self.path.as_str(), f)
    }
}

#[derive(Copy, Clone, PartialEq, PartialOrd, Eq, Ord, Debug)]
enum State {
    StartDir, // Before leading `/` or leading `.`
    Body,     // Inside normal and `..` components
    Done,     // Exhausted
}

/// An iterator over the [`Component`]s of a [`Path`].
#[derive(Clone)]
pub struct Components<'a> {
    path: &'a str,
    has_root: bool,
    front: State,
    back: State,
}

impl<'a> Components<'a> {
    fn new(path: &'a str) -> Self {
        let has_root = path.starts_with('/');
        Components {
            path,
            has_root,
            front: State::StartDir,
            back: State::Body,
        }
    }

    #[inline]
    fn finished(&self) -> bool {
        self.front == State::Done || self.back == State::Done || self.front > self.back
    }

    #[inline]
    fn include_cur_dir(&self) -> bool {
        if self.has_root {
            return false;
        }
        matches!(self.path.as_bytes(), [b'.'] | [b'.', b'/', ..])
    }

    #[inline]
    fn len_before_body(&self) -> usize {
        if self.front == State::StartDir && (self.has_root || self.include_cur_dir()) {
            1
        } else {
            0
        }
    }

    #[inline]
    fn parse_single_component(segment: &'a str) -> Option<Component<'a>> {
        match segment {
            "" | "." => None,
            ".." => Some(Component::ParentDir),
            s => Some(Component::Normal(OsStr::new(s))),
        }
    }

    fn parse_next_component(&self) -> (usize, Option<Component<'a>>) {
        let (extra, comp) = match find_byte(self.path, b'/') {
            None => (0, self.path),
            Some(idx) => (1, &self.path[..idx]),
        };
        (comp.len() + extra, Self::parse_single_component(comp))
    }

    fn parse_next_component_back(&self) -> (usize, Option<Component<'a>>) {
        let start = self.len_before_body();
        let tail = &self.path[start..];
        let (extra, comp) = match rfind_byte(tail, b'/') {
            None => (0, tail),
            Some(idx) => (1, &tail[idx + 1..]),
        };
        (comp.len() + extra, Self::parse_single_component(comp))
    }

    fn trim_left(&mut self) {
        while !self.path.is_empty() {
            let (size, comp) = self.parse_next_component();
            if comp.is_some() {
                return;
            }
            self.path = &self.path[size..];
        }
    }

    fn trim_right(&mut self) {
        while self.path.len() > self.len_before_body() {
            let (size, comp) = self.parse_next_component_back();
            if comp.is_some() {
                return;
            }
            self.path = &self.path[..self.path.len() - size];
        }
    }

    /// Extracts a slice corresponding to the portion of the path remaining for iteration.
    #[must_use]
    pub fn as_path(&self) -> &'a Path {
        let mut comps = self.clone();
        if comps.front == State::Body {
            comps.trim_left();
        }
        if comps.back == State::Body {
            comps.trim_right();
        }
        Path::from_str(comps.path)
    }
}

impl AsRef<Path> for Components<'_> {
    #[inline]
    fn as_ref(&self) -> &Path {
        self.as_path()
    }
}

impl AsRef<OsStr> for Components<'_> {
    #[inline]
    fn as_ref(&self) -> &OsStr {
        self.as_path().as_os_str()
    }
}

#[inline]
fn find_byte(s: &str, needle: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn rfind_byte(s: &str, needle: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        if bytes[i] == needle {
            return Some(i);
        }
    }
    None
}

impl<'a> Iterator for Components<'a> {
    type Item = Component<'a>;

    fn next(&mut self) -> Option<Component<'a>> {
        while !self.finished() {
            match self.front {
                State::Body if !self.path.is_empty() => {
                    let (size, comp) = self.parse_next_component();
                    self.path = &self.path[size..];
                    if comp.is_some() {
                        return comp;
                    }
                }
                State::Body => {
                    self.front = State::Done;
                }
                State::StartDir => {
                    self.front = State::Body;
                    if self.has_root {
                        self.path = &self.path[1..];
                        return Some(Component::RootDir);
                    } else if self.include_cur_dir() {
                        self.path = &self.path[1..];
                        return Some(Component::CurDir);
                    }
                }
                State::Done => unreachable!(),
            }
        }
        None
    }
}

impl<'a> DoubleEndedIterator for Components<'a> {
    fn next_back(&mut self) -> Option<Component<'a>> {
        while !self.finished() {
            match self.back {
                State::Body if self.path.len() > self.len_before_body() => {
                    let (size, comp) = self.parse_next_component_back();
                    self.path = &self.path[..self.path.len() - size];
                    if comp.is_some() {
                        return comp;
                    }
                }
                State::Body => {
                    self.back = State::StartDir;
                }
                State::StartDir => {
                    self.back = State::Done;
                    if self.has_root {
                        self.path = &self.path[..self.path.len() - 1];
                        return Some(Component::RootDir);
                    } else if self.include_cur_dir() {
                        self.path = &self.path[..self.path.len() - 1];
                        return Some(Component::CurDir);
                    }
                }
                State::Done => unreachable!(),
            }
        }
        None
    }
}

impl FusedIterator for Components<'_> {}

impl fmt::Debug for Components<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        struct DebugHelper<'a>(&'a Path);

        impl fmt::Debug for DebugHelper<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_list().entries(self.0.components()).finish()
            }
        }

        f.debug_tuple("Components")
            .field(&DebugHelper(self.as_path()))
            .finish()
    }
}

impl PartialEq for Components<'_> {
    #[inline]
    fn eq(&self, other: &Components<'_>) -> bool {
        self.clone().eq(other.clone())
    }
}

impl Eq for Components<'_> {}

impl PartialOrd for Components<'_> {
    #[inline]
    fn partial_cmp(&self, other: &Components<'_>) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Components<'_> {
    #[inline]
    fn cmp(&self, other: &Components<'_>) -> Ordering {
        self.clone().cmp(other.clone())
    }
}

/// An iterator over the [`OsStr`] components of a [`Path`].
#[derive(Clone, Debug)]
pub struct Iter<'a> {
    inner: Components<'a>,
}

impl<'a> Iter<'a> {
    /// Extracts a slice corresponding to the portion of the path remaining for iteration.
    #[must_use]
    #[inline]
    pub fn as_path(&self) -> &'a Path {
        self.inner.as_path()
    }
}

impl AsRef<Path> for Iter<'_> {
    #[inline]
    fn as_ref(&self) -> &Path {
        self.as_path()
    }
}

impl AsRef<OsStr> for Iter<'_> {
    #[inline]
    fn as_ref(&self) -> &OsStr {
        self.as_path().as_os_str()
    }
}

impl<'a> Iterator for Iter<'a> {
    type Item = &'a OsStr;

    #[inline]
    fn next(&mut self) -> Option<&'a OsStr> {
        self.inner.next().map(Component::as_os_str)
    }
}

impl<'a> DoubleEndedIterator for Iter<'a> {
    #[inline]
    fn next_back(&mut self) -> Option<&'a OsStr> {
        self.inner.next_back().map(Component::as_os_str)
    }
}

impl FusedIterator for Iter<'_> {}

/// An iterator over [`Path`] and its ancestors.
#[derive(Copy, Clone, Debug)]
pub struct Ancestors<'a> {
    next: Option<&'a Path>,
}

impl<'a> Iterator for Ancestors<'a> {
    type Item = &'a Path;

    #[inline]
    fn next(&mut self) -> Option<&'a Path> {
        let next = self.next;
        self.next = next.and_then(Path::parent);
        next
    }
}

impl FusedIterator for Ancestors<'_> {}

/// A slice of a path (akin to [`str`]).
#[repr(transparent)]
pub struct Path {
    inner: OsStr,
}

/// An owned, mutable path (akin to [`String`]).
#[derive(Clone, Default)]
pub struct PathBuf {
    inner: OsString,
}

impl Path {
    /// Directly wraps a string slice as a `Path` slice.
    #[must_use]
    #[inline]
    pub fn new<S: AsRef<OsStr> + ?Sized>(s: &S) -> &Path {
        // SAFETY: `Path` is `#[repr(transparent)]` over `OsStr`.
        unsafe { &*(s.as_ref() as *const OsStr as *const Path) }
    }

    #[inline]
    fn from_mut_os_str(s: &mut OsStr) -> &mut Path {
        // SAFETY: `Path` is `#[repr(transparent)]` over `OsStr`.
        unsafe { &mut *(s as *mut OsStr as *mut Path) }
    }

    /// Yields a mutable reference to the underlying [`OsStr`] slice.
    #[must_use]
    #[inline]
    pub fn as_mut_os_str(&mut self) -> &mut OsStr {
        &mut self.inner
    }

    #[inline]
    fn from_str(s: &str) -> &Path {
        Path::new(OsStr::new(s))
    }

    #[inline]
    fn as_str(&self) -> &str {
        self.inner.to_str().unwrap_or("")
    }

    /// Yields the underlying [`OsStr`] slice.
    #[must_use]
    #[inline]
    pub fn as_os_str(&self) -> &OsStr {
        &self.inner
    }

    /// Yields a `&str` slice if the `Path` is valid Unicode.
    #[must_use]
    #[inline]
    pub fn to_str(&self) -> Option<&str> {
        self.inner.to_str()
    }

    /// Converts a `Path` to a [`Cow<str>`].
    #[must_use]
    #[inline]
    pub fn to_string_lossy(&self) -> Cow<'_, str> {
        self.inner.to_string_lossy()
    }

    /// Converts a `Path` to an owned [`PathBuf`].
    #[must_use]
    #[inline]
    pub fn to_path_buf(&self) -> PathBuf {
        PathBuf {
            inner: self.inner.to_os_string(),
        }
    }

    /// Converts a `Box<Path>` into a [`PathBuf`] without copying or allocating.
    #[must_use]
    #[inline]
    pub fn into_path_buf(self: Box<Path>) -> PathBuf {
        let raw = Box::into_raw(self);
        // SAFETY: `Path` is `#[repr(transparent)]` over `OsStr`.
        let boxed: Box<OsStr> = unsafe { Box::from_raw(raw as *mut OsStr) };
        PathBuf {
            inner: boxed.into_os_string(),
        }
    }

    /// Returns `true` if the `Path` is absolute (starts with `'/'`).
    #[must_use]
    #[inline]
    pub fn is_absolute(&self) -> bool {
        self.has_root()
    }

    /// Returns `true` if the `Path` is relative.
    #[must_use]
    #[inline]
    pub fn is_relative(&self) -> bool {
        !self.is_absolute()
    }

    /// Returns `true` if the `Path` has a root (`'/'`).
    #[must_use]
    #[inline]
    pub fn has_root(&self) -> bool {
        self.as_str().starts_with('/')
    }

    /// Returns the `Path` without its final component, if there is one.
    #[must_use]
    pub fn parent(&self) -> Option<&Path> {
        let mut comps = self.components();
        match comps.next_back()? {
            Component::Normal(_) | Component::CurDir | Component::ParentDir => {
                Some(comps.as_path())
            }
            Component::RootDir | Component::Prefix(_) => None,
        }
    }

    /// Produces an iterator over `Path` and its ancestors.
    #[must_use]
    #[inline]
    pub fn ancestors(&self) -> Ancestors<'_> {
        Ancestors { next: Some(self) }
    }

    /// Returns the final component of the `Path`, if it is a normal file name.
    #[must_use]
    pub fn file_name(&self) -> Option<&OsStr> {
        match self.components().next_back() {
            Some(Component::Normal(name)) => Some(name),
            _ => None,
        }
    }

    /// Returns a path that, when joined onto `base`, yields `self`.
    pub fn strip_prefix<P>(&self, base: P) -> Result<&Path, StripPrefixError>
    where
        P: AsRef<Path>,
    {
        let mut self_comps = self.components();
        for base_comp in base.as_ref().components() {
            match self_comps.next() {
                Some(c) if c == base_comp => {}
                _ => return Err(StripPrefixError(())),
            }
        }
        Ok(self_comps.as_path())
    }

    /// Determines whether `base` is a prefix of `self`.
    #[must_use]
    pub fn starts_with<P: AsRef<Path>>(&self, base: P) -> bool {
        self.strip_prefix(base).is_ok()
    }

    /// Determines whether `child` is a suffix of `self`.
    #[must_use]
    pub fn ends_with<P: AsRef<Path>>(&self, child: P) -> bool {
        let mut self_comps = self.components();
        for child_comp in child.as_ref().components().rev() {
            match self_comps.next_back() {
                Some(c) if c == child_comp => {}
                _ => return false,
            }
        }
        true
    }

    /// Extracts the stem (non-extension) portion of [`Path::file_name`].
    #[must_use]
    pub fn file_stem(&self) -> Option<&OsStr> {
        let name = self.file_name()?.to_str()?;
        let (stem, _) = split_file_at_dot(name);
        Some(OsStr::new(stem))
    }

    /// Extracts the portion of [`Path::file_name`] before the first `.`.
    #[must_use]
    pub fn file_prefix(&self) -> Option<&OsStr> {
        let name = self.file_name()?.to_str()?;
        let (prefix, _) = split_file_at_first_dot(name);
        Some(OsStr::new(prefix))
    }

    /// Extracts the extension of [`Path::file_name`], if possible.
    #[must_use]
    pub fn extension(&self) -> Option<&OsStr> {
        let name = self.file_name()?.to_str()?;
        let (_, ext) = split_file_at_dot(name);
        ext.map(OsStr::new)
    }

    /// Creates an owned [`PathBuf`] with `path` adjoined to `self`.
    #[must_use]
    pub fn join<P: AsRef<Path>>(&self, path: P) -> PathBuf {
        let mut buf = self.to_path_buf();
        buf.push(path);
        buf
    }

    /// Creates an owned [`PathBuf`] like `self` but with the given file name.
    #[must_use]
    pub fn with_file_name<S: AsRef<OsStr>>(&self, file_name: S) -> PathBuf {
        let mut buf = self.to_path_buf();
        buf.set_file_name(file_name);
        buf
    }

    /// Creates an owned [`PathBuf`] like `self` but with the given extension.
    #[must_use]
    pub fn with_extension<S: AsRef<OsStr>>(&self, extension: S) -> PathBuf {
        let mut buf = self.to_path_buf();
        buf.set_extension(extension);
        buf
    }

    /// Creates an owned [`PathBuf`] like `self` but with `extension` appended.
    #[must_use]
    pub fn with_added_extension<S: AsRef<OsStr>>(&self, extension: S) -> PathBuf {
        let mut buf = self.to_path_buf();
        buf.add_extension(extension);
        buf
    }

    /// Produces an iterator over the [`Component`]s of the path.
    #[must_use]
    #[inline]
    pub fn components(&self) -> Components<'_> {
        Components::new(self.as_str())
    }

    /// Produces an iterator over the path's components viewed as [`OsStr`] slices.
    #[must_use]
    #[inline]
    pub fn iter(&self) -> Iter<'_> {
        Iter {
            inner: self.components(),
        }
    }

    /// Returns an object that implements [`fmt::Display`] for safely printing paths.
    #[must_use]
    #[inline]
    pub fn display(&self) -> Display<'_> {
        Display { path: self }
    }

    /// Returns `true` if the path points at an existing entity.
    #[must_use]
    #[inline]
    pub fn exists(&self) -> bool {
        crate::fs::metadata(self).is_ok()
    }

    /// Returns `Ok(true)` if the path points at an existing entity, `Ok(false)` if not found,
    /// or an I/O error if existence cannot be verified.
    #[inline]
    pub fn try_exists(&self) -> io::Result<bool> {
        crate::fs::exists(self)
    }

    /// Returns `true` if the path points at an existing file.
    #[must_use]
    #[inline]
    pub fn is_file(&self) -> bool {
        crate::fs::metadata(self)
            .map(|m| m.is_file())
            .unwrap_or(false)
    }

    /// Returns `true` if the path points at an existing directory.
    #[must_use]
    #[inline]
    pub fn is_dir(&self) -> bool {
        crate::fs::metadata(self)
            .map(|m| m.is_dir())
            .unwrap_or(false)
    }

    /// Returns `true` if the path points at a symbolic link.
    #[must_use]
    #[inline]
    pub fn is_symlink(&self) -> bool {
        crate::fs::symlink_metadata(self)
            .map(|m| m.is_symlink())
            .unwrap_or(false)
    }

    /// Queries the filesystem to get information about a file (`Unsupported` on JS).
    #[inline]
    pub fn metadata(&self) -> crate::io::Result<crate::fs::Metadata> {
        crate::fs::metadata(self)
    }

    /// Queries metadata without following symlinks (`Unsupported` on JS).
    #[inline]
    pub fn symlink_metadata(&self) -> crate::io::Result<crate::fs::Metadata> {
        crate::fs::symlink_metadata(self)
    }

    /// Returns the canonical form of the path (`Unsupported` on JS).
    #[inline]
    pub fn canonicalize(&self) -> crate::io::Result<PathBuf> {
        crate::fs::canonicalize(self)
    }

    /// Reads a symbolic link, returning the file that the link points to (`Unsupported` on JS).
    #[inline]
    pub fn read_link(&self) -> crate::io::Result<PathBuf> {
        crate::fs::read_link(self)
    }

    /// Returns an iterator over directory entries (`Unsupported` on JS).
    #[inline]
    pub fn read_dir(&self) -> crate::io::Result<crate::fs::ReadDir> {
        crate::fs::read_dir(self)
    }
}

fn split_file_at_dot(file: &str) -> (&str, Option<&str>) {
    if file == ".." {
        return (file, None);
    }
    match rfind_byte(file, b'.') {
        None | Some(0) => (file, None),
        Some(idx) => (&file[..idx], Some(&file[idx + 1..])),
    }
}

fn split_file_at_first_dot(file: &str) -> (&str, Option<&str>) {
    if file == ".." {
        return (file, None);
    }
    let bytes = file.as_bytes();
    if bytes.len() <= 1 {
        return (file, None);
    }
    match bytes[1..].iter().position(|&b| b == b'.') {
        None => (file, None),
        Some(rel) => {
            let idx = rel + 1;
            (&file[..idx], Some(&file[idx + 1..]))
        }
    }
}

impl PathBuf {
    /// Allocates an empty `PathBuf`.
    #[must_use]
    #[inline]
    pub const fn new() -> PathBuf {
        PathBuf {
            inner: OsString::new(),
        }
    }

    /// Creates a new `PathBuf` with a given capacity.
    #[must_use]
    #[inline]
    pub fn with_capacity(capacity: usize) -> PathBuf {
        PathBuf {
            inner: OsString::with_capacity(capacity),
        }
    }

    /// Coerces to a [`Path`] slice.
    #[must_use]
    #[inline]
    pub fn as_path(&self) -> &Path {
        Path::new(&self.inner)
    }

    /// Extends `self` with `path`. If `path` is absolute, it replaces the current path.
    pub fn push<P: AsRef<Path>>(&mut self, path: P) {
        let other = path.as_ref();
        if other.is_absolute() {
            self.inner.clear();
            self.inner.push(other.as_os_str());
            return;
        }
        let need_sep = match self.as_str().as_bytes().last() {
            None | Some(b'/') => false,
            Some(_) => true,
        };
        if need_sep {
            self.inner.push("/");
        }
        self.inner.push(other.as_os_str());
    }

    /// Truncates `self` to [`Path::parent`]. Returns `false` if there is no parent.
    pub fn pop(&mut self) -> bool {
        match self.parent().map(|p| p.as_str().len()) {
            Some(new_len) => {
                let mut s = crate::mem::take(&mut self.inner)
                    .into_string()
                    .unwrap_or_default();
                s.truncate(new_len);
                self.inner = OsString::from(s);
                true
            }
            None => false,
        }
    }

    /// Updates [`Path::file_name`] to `file_name`.
    pub fn set_file_name<S: AsRef<OsStr>>(&mut self, file_name: S) {
        if self.file_name().is_some() {
            let _ = self.pop();
        }
        self.push(file_name.as_ref());
    }

    /// Updates [`Path::extension`] to `extension`.
    ///
    /// # Panics
    ///
    /// Panics if `extension` contains a path separator (`'/'`).
    pub fn set_extension<S: AsRef<OsStr>>(&mut self, extension: S) -> bool {
        let ext = extension.as_ref().to_str().unwrap_or("");
        if ext.as_bytes().contains(&b'/') {
            panic!("the extension cannot contain path separators");
        }
        let mut comps = self.components();
        // Trim trailing separators and trailing `/.` so `comps.path` ends at `file_name`.
        comps.trim_right();
        let end_of_name = comps.path.len();
        let Some(Component::Normal(file_name)) = comps.next_back() else {
            return false;
        };
        let file_name_str = file_name.to_str().unwrap_or("");
        let (stem, _) = split_file_at_dot(file_name_str);
        let end_of_stem = end_of_name - file_name_str.len() + stem.len();

        let mut s = crate::mem::take(&mut self.inner)
            .into_string()
            .unwrap_or_default();
        s.truncate(end_of_stem);
        if !ext.is_empty() {
            s.push('.');
            s.push_str(ext);
        }
        self.inner = OsString::from(s);
        true
    }

    /// Appends `extension` to [`Path::file_name`], preserving any existing extension.
    ///
    /// # Panics
    ///
    /// Panics if `extension` contains a path separator (`'/'`).
    pub fn add_extension<S: AsRef<OsStr>>(&mut self, extension: S) -> bool {
        let ext = extension.as_ref().to_str().unwrap_or("");
        if ext.as_bytes().contains(&b'/') {
            panic!("the extension cannot contain path separators");
        }
        let mut comps = self.components();
        comps.trim_right();
        let end_of_name = comps.path.len();
        let Some(Component::Normal(_)) = comps.next_back() else {
            return false;
        };
        if !ext.is_empty() {
            let mut s = crate::mem::take(&mut self.inner)
                .into_string()
                .unwrap_or_default();
            s.truncate(end_of_name);
            s.push('.');
            s.push_str(ext);
            self.inner = OsString::from(s);
        }
        true
    }

    /// Consumes the `PathBuf`, yielding its internal [`OsString`] storage.
    #[must_use]
    #[inline]
    pub fn into_os_string(self) -> OsString {
        self.inner
    }

    /// Yields a mutable reference to the underlying [`OsString`].
    #[must_use]
    #[inline]
    pub fn as_mut_os_string(&mut self) -> &mut OsString {
        &mut self.inner
    }

    /// Returns the capacity of the underlying buffer.
    #[must_use]
    #[inline]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Truncates the path to zero length.
    #[inline]
    pub fn clear(&mut self) {
        self.inner.clear();
    }

    /// Reserves capacity for at least `additional` more bytes.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        self.inner.reserve(additional);
    }

    /// Reserves the minimum capacity for at least `additional` more bytes.
    #[inline]
    pub fn reserve_exact(&mut self, additional: usize) {
        self.inner.reserve_exact(additional);
    }

    /// Tries to reserve capacity for at least `additional` more bytes.
    #[inline]
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), TryReserveError> {
        self.inner.try_reserve(additional)
    }

    /// Tries to reserve the minimum capacity for at least `additional` more bytes.
    #[inline]
    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<(), TryReserveError> {
        self.inner.try_reserve_exact(additional)
    }

    /// Shrinks the capacity of the underlying buffer as much as possible.
    #[inline]
    pub fn shrink_to_fit(&mut self) {
        self.inner.shrink_to_fit();
    }

    /// Shrinks the capacity of the underlying buffer with a lower bound.
    #[inline]
    pub fn shrink_to(&mut self, min_capacity: usize) {
        self.inner.shrink_to(min_capacity);
    }

    /// Converts this `PathBuf` into a boxed [`Path`].
    #[must_use]
    #[inline]
    pub fn into_boxed_path(self) -> Box<Path> {
        let raw = Box::into_raw(self.inner.into_boxed_os_str());
        // SAFETY: `Path` is `#[repr(transparent)]` over `OsStr`.
        unsafe { Box::from_raw(raw as *mut Path) }
    }

    /// Consumes and leaks the `PathBuf`, returning a mutable reference to its contents.
    #[must_use]
    #[inline]
    pub fn leak<'a>(self) -> &'a mut Path {
        Path::from_mut_os_str(self.inner.leak())
    }
}

impl Deref for PathBuf {
    type Target = Path;

    #[inline]
    fn deref(&self) -> &Path {
        self.as_path()
    }
}

impl DerefMut for PathBuf {
    #[inline]
    fn deref_mut(&mut self) -> &mut Path {
        Path::from_mut_os_str(&mut self.inner)
    }
}

impl Borrow<Path> for PathBuf {
    #[inline]
    fn borrow(&self) -> &Path {
        self.as_path()
    }
}

impl ToOwned for Path {
    type Owned = PathBuf;

    #[inline]
    fn to_owned(&self) -> PathBuf {
        self.to_path_buf()
    }

    #[inline]
    fn clone_into(&self, target: &mut PathBuf) {
        self.inner.clone_into(&mut target.inner);
    }
}

// SAFETY: `Path` is `#[repr(transparent)]` over `OsStr`, so layout and initialization match.
unsafe impl CloneToUninit for Path {
    #[inline]
    #[cfg_attr(debug_assertions, track_caller)]
    unsafe fn clone_to_uninit(&self, dst: *mut u8) {
        // SAFETY: Forwarded directly to `OsStr::clone_to_uninit` on the transparent inner slice.
        unsafe { self.inner.clone_to_uninit(dst) }
    }
}

impl AsRef<Path> for Path {
    #[inline]
    fn as_ref(&self) -> &Path {
        self
    }
}

impl AsRef<Path> for PathBuf {
    #[inline]
    fn as_ref(&self) -> &Path {
        self.as_path()
    }
}

impl AsRef<Path> for str {
    #[inline]
    fn as_ref(&self) -> &Path {
        Path::new(self)
    }
}

impl AsRef<Path> for String {
    #[inline]
    fn as_ref(&self) -> &Path {
        Path::new(self)
    }
}

impl AsRef<Path> for OsStr {
    #[inline]
    fn as_ref(&self) -> &Path {
        Path::new(self)
    }
}

impl AsRef<Path> for OsString {
    #[inline]
    fn as_ref(&self) -> &Path {
        Path::new(self)
    }
}

impl AsRef<Path> for Cow<'_, OsStr> {
    #[inline]
    fn as_ref(&self) -> &Path {
        Path::new(&**self)
    }
}

impl AsRef<OsStr> for Path {
    #[inline]
    fn as_ref(&self) -> &OsStr {
        self.as_os_str()
    }
}

impl AsRef<OsStr> for PathBuf {
    #[inline]
    fn as_ref(&self) -> &OsStr {
        self.as_os_str()
    }
}

impl<T: ?Sized + AsRef<OsStr>> From<&T> for PathBuf {
    #[inline]
    fn from(s: &T) -> PathBuf {
        PathBuf {
            inner: s.as_ref().to_os_string(),
        }
    }
}

impl From<OsString> for PathBuf {
    #[inline]
    fn from(s: OsString) -> PathBuf {
        PathBuf { inner: s }
    }
}

impl From<String> for PathBuf {
    #[inline]
    fn from(s: String) -> PathBuf {
        PathBuf {
            inner: OsString::from(s),
        }
    }
}

impl From<PathBuf> for OsString {
    #[inline]
    fn from(p: PathBuf) -> OsString {
        p.inner
    }
}

impl FromStr for PathBuf {
    type Err = Infallible;

    #[inline]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(PathBuf::from(s))
    }
}

impl<P: AsRef<Path>> FromIterator<P> for PathBuf {
    fn from_iter<I: IntoIterator<Item = P>>(iter: I) -> PathBuf {
        let mut buf = PathBuf::new();
        buf.extend(iter);
        buf
    }
}

impl<P: AsRef<Path>> Extend<P> for PathBuf {
    fn extend<I: IntoIterator<Item = P>>(&mut self, iter: I) {
        for p in iter {
            self.push(p);
        }
    }
}

impl fmt::Debug for Path {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.inner, f)
    }
}

impl fmt::Debug for PathBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.inner, f)
    }
}

impl PartialEq for Path {
    #[inline]
    fn eq(&self, other: &Path) -> bool {
        self.components() == other.components()
    }
}

impl Eq for Path {}

impl PartialOrd for Path {
    #[inline]
    fn partial_cmp(&self, other: &Path) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Path {
    #[inline]
    fn cmp(&self, other: &Path) -> Ordering {
        self.components().cmp(other.components())
    }
}

impl Hash for Path {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for component in self.components() {
            component.hash(state);
        }
    }
}

impl PartialEq for PathBuf {
    #[inline]
    fn eq(&self, other: &PathBuf) -> bool {
        self.as_path() == other.as_path()
    }
}

impl Eq for PathBuf {}

impl PartialOrd for PathBuf {
    #[inline]
    fn partial_cmp(&self, other: &PathBuf) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PathBuf {
    #[inline]
    fn cmp(&self, other: &PathBuf) -> Ordering {
        self.as_path().cmp(other.as_path())
    }
}

impl Hash for PathBuf {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_path().hash(state);
    }
}

macro_rules! impl_cmp {
    ($lhs:ty, $rhs:ty) => {
        impl PartialEq<$rhs> for $lhs {
            #[inline]
            fn eq(&self, other: &$rhs) -> bool {
                <Path as PartialEq>::eq(self, other)
            }
        }

        impl PartialEq<$lhs> for $rhs {
            #[inline]
            fn eq(&self, other: &$lhs) -> bool {
                <Path as PartialEq>::eq(self, other)
            }
        }

        impl PartialOrd<$rhs> for $lhs {
            #[inline]
            fn partial_cmp(&self, other: &$rhs) -> Option<Ordering> {
                <Path as PartialOrd>::partial_cmp(self, other)
            }
        }

        impl PartialOrd<$lhs> for $rhs {
            #[inline]
            fn partial_cmp(&self, other: &$lhs) -> Option<Ordering> {
                <Path as PartialOrd>::partial_cmp(self, other)
            }
        }
    };
}

impl_cmp!(PathBuf, Path);
impl_cmp!(PathBuf, &Path);
impl_cmp!(Cow<'_, Path>, Path);
impl_cmp!(Cow<'_, Path>, &Path);
impl_cmp!(Cow<'_, Path>, PathBuf);

macro_rules! impl_cmp_os_str {
    ($lhs:ty, $rhs:ty) => {
        impl PartialEq<$rhs> for $lhs {
            #[inline]
            fn eq(&self, other: &$rhs) -> bool {
                <Path as PartialEq>::eq(self, other.as_ref())
            }
        }

        impl PartialEq<$lhs> for $rhs {
            #[inline]
            fn eq(&self, other: &$lhs) -> bool {
                <Path as PartialEq>::eq(self.as_ref(), other)
            }
        }

        impl PartialOrd<$rhs> for $lhs {
            #[inline]
            fn partial_cmp(&self, other: &$rhs) -> Option<Ordering> {
                <Path as PartialOrd>::partial_cmp(self, other.as_ref())
            }
        }

        impl PartialOrd<$lhs> for $rhs {
            #[inline]
            fn partial_cmp(&self, other: &$lhs) -> Option<Ordering> {
                <Path as PartialOrd>::partial_cmp(self.as_ref(), other)
            }
        }
    };
}

impl_cmp_os_str!(PathBuf, OsStr);
impl_cmp_os_str!(PathBuf, &OsStr);
impl_cmp_os_str!(PathBuf, Cow<'_, OsStr>);
impl_cmp_os_str!(PathBuf, OsString);
impl_cmp_os_str!(Path, OsStr);
impl_cmp_os_str!(Path, &OsStr);
impl_cmp_os_str!(Path, Cow<'_, OsStr>);
impl_cmp_os_str!(Path, OsString);
impl_cmp_os_str!(&Path, OsStr);
impl_cmp_os_str!(&Path, Cow<'_, OsStr>);
impl_cmp_os_str!(&Path, OsString);
impl_cmp_os_str!(Cow<'_, Path>, OsStr);
impl_cmp_os_str!(Cow<'_, Path>, &OsStr);
impl_cmp_os_str!(Cow<'_, Path>, OsString);

impl PartialEq<str> for Path {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self == Path::new(other)
    }
}

impl PartialEq<Path> for str {
    #[inline]
    fn eq(&self, other: &Path) -> bool {
        other == self
    }
}

impl PartialEq<String> for Path {
    #[inline]
    fn eq(&self, other: &String) -> bool {
        self == other.as_str()
    }
}

impl PartialEq<Path> for String {
    #[inline]
    fn eq(&self, other: &Path) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<str> for PathBuf {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.as_path() == other
    }
}

impl PartialEq<PathBuf> for str {
    #[inline]
    fn eq(&self, other: &PathBuf) -> bool {
        self == other.as_path()
    }
}

impl PartialEq<String> for PathBuf {
    #[inline]
    fn eq(&self, other: &String) -> bool {
        self.as_path() == other.as_str()
    }
}

impl PartialEq<PathBuf> for String {
    #[inline]
    fn eq(&self, other: &PathBuf) -> bool {
        self.as_str() == other.as_path()
    }
}

impl PartialEq<&str> for PathBuf {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.as_path() == Path::new(*other)
    }
}

impl From<&Path> for Box<Path> {
    /// Copies the path into a newly allocated `Box<Path>`.
    #[inline]
    fn from(p: &Path) -> Box<Path> {
        p.to_path_buf().into_boxed_path()
    }
}

impl From<&mut Path> for Box<Path> {
    /// Copies the path into a newly allocated `Box<Path>`.
    #[inline]
    fn from(p: &mut Path) -> Box<Path> {
        Self::from(&*p)
    }
}

impl From<Cow<'_, Path>> for Box<Path> {
    /// Converts a `Cow<'_, Path>` into a `Box<Path>`, copying if borrowed.
    #[inline]
    fn from(cow: Cow<'_, Path>) -> Box<Path> {
        match cow {
            Cow::Borrowed(p) => Box::from(p),
            Cow::Owned(p) => Box::from(p),
        }
    }
}

impl From<PathBuf> for Box<Path> {
    /// Converts a [`PathBuf`] into a `Box<Path>` without copying or allocating.
    #[inline]
    fn from(p: PathBuf) -> Box<Path> {
        p.into_boxed_path()
    }
}

impl From<Box<Path>> for PathBuf {
    /// Converts a `Box<Path>` into a [`PathBuf`] without copying or allocating.
    #[inline]
    fn from(boxed: Box<Path>) -> PathBuf {
        boxed.into_path_buf()
    }
}

impl Clone for Box<Path> {
    #[inline]
    fn clone(&self) -> Self {
        self.to_path_buf().into_boxed_path()
    }
}

impl Default for Box<Path> {
    #[inline]
    fn default() -> Box<Path> {
        PathBuf::new().into_boxed_path()
    }
}

impl From<&Path> for Arc<Path> {
    #[inline]
    fn from(s: &Path) -> Arc<Path> {
        let arc: Arc<OsStr> = Arc::from(s.as_os_str());
        // SAFETY: `Path` is `#[repr(transparent)]` over `OsStr`, `ArcInner<T>` is `#[repr(C)]`,
        // and `Arc<T>` holds only `NonNull<ArcInner<T>>` plus ZST marker/allocator fields.
        unsafe { crate::mem::transmute::<Arc<OsStr>, Arc<Path>>(arc) }
    }
}

impl From<&mut Path> for Arc<Path> {
    #[inline]
    fn from(s: &mut Path) -> Arc<Path> {
        Arc::from(&*s)
    }
}

impl From<PathBuf> for Arc<Path> {
    #[inline]
    fn from(s: PathBuf) -> Arc<Path> {
        Arc::from(s.as_path())
    }
}

impl From<&Path> for Rc<Path> {
    #[inline]
    fn from(s: &Path) -> Rc<Path> {
        let rc: Rc<OsStr> = Rc::from(s.as_os_str());
        // SAFETY: `Path` is `#[repr(transparent)]` over `OsStr`, `RcInner<T>` is `#[repr(C)]`,
        // and `Rc<T>` holds only `NonNull<RcInner<T>>` plus ZST marker/allocator fields.
        unsafe { crate::mem::transmute::<Rc<OsStr>, Rc<Path>>(rc) }
    }
}

impl From<&mut Path> for Rc<Path> {
    #[inline]
    fn from(s: &mut Path) -> Rc<Path> {
        Rc::from(&*s)
    }
}

impl From<PathBuf> for Rc<Path> {
    #[inline]
    fn from(s: PathBuf) -> Rc<Path> {
        Rc::from(s.as_path())
    }
}

impl<'a> From<&'a Path> for Cow<'a, Path> {
    #[inline]
    fn from(s: &'a Path) -> Cow<'a, Path> {
        Cow::Borrowed(s)
    }
}

impl<'a> From<PathBuf> for Cow<'a, Path> {
    #[inline]
    fn from(s: PathBuf) -> Cow<'a, Path> {
        Cow::Owned(s)
    }
}

impl<'a> From<&'a PathBuf> for Cow<'a, Path> {
    #[inline]
    fn from(s: &'a PathBuf) -> Cow<'a, Path> {
        Cow::Borrowed(s.as_path())
    }
}

impl<'a> From<Cow<'a, Path>> for PathBuf {
    #[inline]
    fn from(s: Cow<'a, Path>) -> PathBuf {
        s.into_owned()
    }
}
