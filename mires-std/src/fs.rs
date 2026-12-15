//! Filesystem operations backed by the optional virtual read-only fixture
//! filesystem (`globalThis.__mires_rofs`) when mounted, or returning
//! [`io::ErrorKind::Unsupported`] when unmounted (matching upstream
//! `wasm32-unknown-unknown`).

use crate::ffi::OsString;
use crate::io::{self, Read, Seek, SeekFrom, Write};
use crate::path::{Path, PathBuf};
use crate::string::String;
use crate::sync::{Arc, Mutex};
use crate::time::SystemTime;
use crate::vec::{IntoIter, Vec};

const OP_READ_FILE: u32 = 0;
const OP_STAT: u32 = 1;
const OP_LSTAT: u32 = 2;
const OP_READ_DIR: u32 = 3;
const OP_CANONICALIZE: u32 = 4;
const OP_CWD: u32 = 5;
const OP_ENV_VAR: u32 = 6;

#[allow(improper_ctypes)]
unsafe extern "C-unwind" {
    fn js_rofs_op(op: u32, path: &str) -> i32;
    fn js_rofs_take(ptr: *mut u8, len: usize) -> i32;
}

fn unsupported<T>() -> io::Result<T> {
    Err(io::Error::unsupported(
        "filesystem operations are not supported on JavaScript targets",
    ))
}

fn error_from_code(code: i32) -> io::Error {
    match code {
        -1 => {
            io::Error::unsupported("filesystem operations are not supported on JavaScript targets")
        }
        -2 => io::Error::from_static_message(io::ErrorKind::NotFound, "entity not found"),
        -3 => io::Error::from_static_message(io::ErrorKind::PermissionDenied, "permission denied"),
        -4 => io::Error::from_static_message(io::ErrorKind::NotADirectory, "not a directory"),
        -5 => io::Error::from_static_message(io::ErrorKind::IsADirectory, "is a directory"),
        -6 => {
            io::Error::from_static_message(io::ErrorKind::InvalidInput, "invalid input parameter")
        }
        -7 => io::Error::from_static_message(io::ErrorKind::AlreadyExists, "entity already exists"),
        -8 => io::Error::from_static_message(
            io::ErrorKind::ReadOnlyFilesystem,
            "read-only filesystem or storage medium",
        ),
        _ => io::Error::from_static_message(io::ErrorKind::Other, "filesystem error"),
    }
}

fn path_as_str(path: &Path) -> io::Result<&str> {
    path.to_str().ok_or_else(|| {
        io::Error::from_static_message(io::ErrorKind::InvalidInput, "path is not valid UTF-8")
    })
}

fn rofs_call_bytes(op: u32, arg: &str) -> io::Result<Vec<u8>> {
    // SAFETY: `__rt.js_rofs_op` is a non-throwing runtime shim that stages
    // response bytes and returns either a non-negative byte length or a
    // negative error code.
    let len = unsafe { js_rofs_op(op, arg) };
    if len < 0 {
        return Err(error_from_code(len));
    }
    let n = len as usize;
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut buf = crate::vec![0u8; n];
    // SAFETY: `buf` is an initialized, uniquely owned byte buffer of length `n`.
    let rc = unsafe { js_rofs_take(buf.as_mut_ptr(), n) };
    if rc < 0 {
        return Err(error_from_code(rc));
    }
    Ok(buf)
}

pub(crate) fn rofs_cwd() -> io::Result<PathBuf> {
    let bytes = rofs_call_bytes(OP_CWD, "").map_err(|err| {
        if err.kind() == io::ErrorKind::Unsupported {
            io::Error::unsupported("current_dir is not supported on JavaScript targets")
        } else {
            err
        }
    })?;
    let s = String::from_utf8(bytes).map_err(|_| {
        io::Error::from_static_message(
            io::ErrorKind::InvalidData,
            "current directory is not valid UTF-8",
        )
    })?;
    Ok(PathBuf::from(s))
}

pub(crate) fn rofs_env_var(key: &str) -> Option<String> {
    let bytes = rofs_call_bytes(OP_ENV_VAR, key).ok()?;
    String::from_utf8(bytes).ok()
}

#[derive(Debug)]
struct FileInner {
    data: Vec<u8>,
    pos: Mutex<u64>,
}

fn read_from_inner(inner: &FileInner, buf: &mut [u8]) -> io::Result<usize> {
    let mut pos_guard = inner.pos.lock().unwrap_or_else(|e| e.into_inner());
    let pos = *pos_guard;
    let len = inner.data.len() as u64;
    if pos >= len {
        return Ok(0);
    }
    let start = pos as usize;
    let avail = inner.data.len() - start;
    let n = avail.min(buf.len());
    buf[..n].copy_from_slice(&inner.data[start..start + n]);
    *pos_guard = pos + n as u64;
    Ok(n)
}

fn seek_inner(inner: &FileInner, pos: SeekFrom) -> io::Result<u64> {
    let mut cur_guard = inner.pos.lock().unwrap_or_else(|e| e.into_inner());
    let (base, delta): (u64, i64) = match pos {
        SeekFrom::Start(n) => {
            *cur_guard = n;
            return Ok(n);
        }
        SeekFrom::End(d) => (inner.data.len() as u64, d),
        SeekFrom::Current(d) => (*cur_guard, d),
    };
    let next = if delta >= 0 {
        base.checked_add(delta as u64)
    } else {
        base.checked_sub(delta.unsigned_abs())
    };
    match next {
        Some(n) => {
            *cur_guard = n;
            Ok(n)
        }
        None => Err(io::Error::from_static_message(
            io::ErrorKind::InvalidInput,
            "invalid seek to a negative or overflowing position",
        )),
    }
}

/// An object providing read-only access to an open fixture file when mounted.
#[derive(Debug)]
pub struct File {
    inner: Arc<FileInner>,
}

impl File {
    /// Attempts to open a file in read-only mode.
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<File> {
        let data = read(path)?;
        Ok(File {
            inner: Arc::new(FileInner {
                data,
                pos: Mutex::new(0),
            }),
        })
    }

    /// Opens a file in write-only mode (`Unsupported`).
    pub fn create<P: AsRef<Path>>(_path: P) -> io::Result<File> {
        unsupported()
    }

    /// Creates a new file in read-write mode; error if the file exists (`Unsupported`).
    pub fn create_new<P: AsRef<Path>>(_path: P) -> io::Result<File> {
        unsupported()
    }

    /// Returns a new [`OpenOptions`] object.
    #[must_use]
    pub fn options() -> OpenOptions {
        OpenOptions::new()
    }

    /// Queries metadata about the underlying file.
    pub fn metadata(&self) -> io::Result<Metadata> {
        Ok(Metadata {
            file_type: FileType {
                kind: FileTypeKind::File,
            },
            len: self.inner.data.len() as u64,
        })
    }

    /// Attempts to sync all OS-internal metadata to disk (`Unsupported`).
    pub fn sync_all(&self) -> io::Result<()> {
        unsupported()
    }

    /// Attempts to sync file data to disk (`Unsupported`).
    pub fn sync_data(&self) -> io::Result<()> {
        unsupported()
    }

    /// Truncates or extends the underlying file (`Unsupported`).
    pub fn set_len(&self, _size: u64) -> io::Result<()> {
        unsupported()
    }

    /// Changes the permissions on the underlying file (`Unsupported`).
    pub fn set_permissions(&self, _perm: Permissions) -> io::Result<()> {
        unsupported()
    }

    /// Changes the timestamps of the underlying file (`Unsupported`).
    pub fn set_times(&self, _times: FileTimes) -> io::Result<()> {
        unsupported()
    }

    /// Changes the modification time of the underlying file (`Unsupported`).
    pub fn set_modified(&self, _time: SystemTime) -> io::Result<()> {
        unsupported()
    }

    /// Creates a new independently owned handle to the underlying file sharing
    /// the current read cursor.
    pub fn try_clone(&self) -> io::Result<File> {
        Ok(File {
            inner: Arc::clone(&self.inner),
        })
    }
}

/// Representation of the various timestamps on a file.
#[derive(Copy, Clone, Debug, Default)]
pub struct FileTimes {
    accessed: Option<SystemTime>,
    modified: Option<SystemTime>,
}

impl FileTimes {
    /// Creates a new `FileTimes` with all timestamps omitted.
    #[must_use]
    pub const fn new() -> FileTimes {
        FileTimes {
            accessed: None,
            modified: None,
        }
    }

    /// Set the last access time of a file.
    #[must_use]
    pub fn set_accessed(mut self, t: SystemTime) -> FileTimes {
        self.accessed = Some(t);
        self
    }

    /// Set the last modification time of a file.
    #[must_use]
    pub fn set_modified(mut self, t: SystemTime) -> FileTimes {
        self.modified = Some(t);
        self
    }
}

impl Read for File {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        read_from_inner(&self.inner, buf)
    }
}

impl Read for &File {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        read_from_inner(&self.inner, buf)
    }
}

impl Write for File {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        unsupported()
    }

    fn flush(&mut self) -> io::Result<()> {
        unsupported()
    }
}

impl Write for &File {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        unsupported()
    }

    fn flush(&mut self) -> io::Result<()> {
        unsupported()
    }
}

impl Seek for File {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        seek_inner(&self.inner, pos)
    }
}

impl Seek for &File {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        seek_inner(&self.inner, pos)
    }
}

/// Options and flags which can be used to configure how a file is opened.
#[derive(Clone, Debug, Default)]
pub struct OpenOptions {
    read: bool,
    write: bool,
    append: bool,
    truncate: bool,
    create: bool,
    create_new: bool,
}

impl OpenOptions {
    /// Creates a blank new set of options ready for configuration.
    #[must_use]
    pub fn new() -> OpenOptions {
        OpenOptions::default()
    }

    /// Sets the option for read access.
    pub fn read(&mut self, read: bool) -> &mut Self {
        self.read = read;
        self
    }

    /// Sets the option for write access.
    pub fn write(&mut self, write: bool) -> &mut Self {
        self.write = write;
        self
    }

    /// Sets the option for the append mode.
    pub fn append(&mut self, append: bool) -> &mut Self {
        self.append = append;
        self
    }

    /// Sets the option for truncating a previous file.
    pub fn truncate(&mut self, truncate: bool) -> &mut Self {
        self.truncate = truncate;
        self
    }

    /// Sets the option to create a new file, or open it if it already exists.
    pub fn create(&mut self, create: bool) -> &mut Self {
        self.create = create;
        self
    }

    /// Sets the option to create a new file, failing if it already exists.
    pub fn create_new(&mut self, create_new: bool) -> &mut Self {
        self.create_new = create_new;
        self
    }

    /// Opens a file at `path` with the options specified by `self`.
    pub fn open<P: AsRef<Path>>(&self, path: P) -> io::Result<File> {
        if self.read
            && !self.write
            && !self.append
            && !self.truncate
            && !self.create
            && !self.create_new
        {
            File::open(path)
        } else {
            unsupported()
        }
    }
}

/// Representation of the various permissions on a file.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Permissions {
    readonly: bool,
}

impl Permissions {
    /// Returns `true` if these permissions describe a readonly file.
    #[must_use]
    pub fn readonly(&self) -> bool {
        self.readonly
    }

    /// Modifies the readonly flag for this set of permissions.
    pub fn set_readonly(&mut self, readonly: bool) {
        self.readonly = readonly;
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum FileTypeKind {
    File,
    Dir,
    Symlink,
    Other,
}

/// A structure representing a type of file with accessors for each file type.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct FileType {
    kind: FileTypeKind,
}

impl FileType {
    fn from_flags(flags: u8) -> FileType {
        let kind = if (flags & 4) != 0 {
            FileTypeKind::Symlink
        } else if (flags & 2) != 0 {
            FileTypeKind::Dir
        } else if (flags & 1) != 0 {
            FileTypeKind::File
        } else {
            FileTypeKind::Other
        };
        FileType { kind }
    }

    /// Tests whether this file type represents a directory.
    #[must_use]
    pub fn is_dir(&self) -> bool {
        self.kind == FileTypeKind::Dir
    }

    /// Tests whether this file type represents a regular file.
    #[must_use]
    pub fn is_file(&self) -> bool {
        self.kind == FileTypeKind::File
    }

    /// Tests whether this file type represents a symbolic link.
    #[must_use]
    pub fn is_symlink(&self) -> bool {
        self.kind == FileTypeKind::Symlink
    }
}

/// Metadata information about a file.
#[derive(Clone, Debug)]
pub struct Metadata {
    file_type: FileType,
    len: u64,
}

impl Metadata {
    fn decode(bytes: &[u8]) -> io::Result<Metadata> {
        if bytes.len() != 12 {
            return Err(io::Error::from_static_message(
                io::ErrorKind::InvalidData,
                "invalid metadata payload from host filesystem",
            ));
        }
        let file_type = FileType::from_flags(bytes[0]);
        let lo = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let hi = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let len = (u64::from(hi) << 32) | u64::from(lo);
        Ok(Metadata { file_type, len })
    }

    /// Returns the file type for this metadata.
    #[must_use]
    pub fn file_type(&self) -> FileType {
        self.file_type
    }

    /// Returns `true` if this metadata is for a directory.
    #[must_use]
    pub fn is_dir(&self) -> bool {
        self.file_type.is_dir()
    }

    /// Returns `true` if this metadata is for a regular file.
    #[must_use]
    pub fn is_file(&self) -> bool {
        self.file_type.is_file()
    }

    /// Returns `true` if this metadata is for a symbolic link.
    #[must_use]
    pub fn is_symlink(&self) -> bool {
        self.file_type.is_symlink()
    }

    /// Returns the size of the file in bytes.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Returns `true` if the file has length zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the permissions of the file.
    #[must_use]
    pub fn permissions(&self) -> Permissions {
        Permissions { readonly: true }
    }

    /// Returns the last modification time (`Unsupported`).
    pub fn modified(&self) -> io::Result<SystemTime> {
        unsupported()
    }

    /// Returns the last access time (`Unsupported`).
    pub fn accessed(&self) -> io::Result<SystemTime> {
        unsupported()
    }

    /// Returns the creation time (`Unsupported`).
    pub fn created(&self) -> io::Result<SystemTime> {
        unsupported()
    }
}

/// Entries returned by the [`ReadDir`] iterator.
#[derive(Debug)]
pub struct DirEntry {
    path: PathBuf,
    file_name: OsString,
    file_type: FileType,
}

impl DirEntry {
    /// Returns the full path to the file that this entry represents.
    #[must_use]
    pub fn path(&self) -> PathBuf {
        self.path.clone()
    }

    /// Returns the metadata for the file that this entry points at.
    pub fn metadata(&self) -> io::Result<Metadata> {
        metadata(&self.path)
    }

    /// Returns the file type for the file that this entry points at.
    pub fn file_type(&self) -> io::Result<FileType> {
        Ok(self.file_type)
    }

    /// Returns the file name of this directory entry without any leading path component(s).
    #[must_use]
    pub fn file_name(&self) -> OsString {
        self.file_name.clone()
    }
}

/// Iterator over the entries in a directory.
#[derive(Debug)]
pub struct ReadDir {
    entries: IntoIter<DirEntry>,
}

impl Iterator for ReadDir {
    type Item = io::Result<DirEntry>;

    fn next(&mut self) -> Option<io::Result<DirEntry>> {
        self.entries.next().map(Ok)
    }
}

/// A builder used to create directories in various manners.
#[derive(Debug, Default)]
pub struct DirBuilder {
    recursive: bool,
}

impl DirBuilder {
    /// Creates a new set of options with default mode/security settings.
    #[must_use]
    pub fn new() -> DirBuilder {
        DirBuilder { recursive: false }
    }

    /// Indicates that directories should be created recursively.
    pub fn recursive(&mut self, recursive: bool) -> &mut Self {
        self.recursive = recursive;
        self
    }

    /// Creates the specified directory with the options configured in this builder (`Unsupported`).
    pub fn create<P: AsRef<Path>>(&self, _path: P) -> io::Result<()> {
        unsupported()
    }
}

/// Reads the entire contents of a file into a bytes vector.
pub fn read<P: AsRef<Path>>(path: P) -> io::Result<Vec<u8>> {
    let s = path_as_str(path.as_ref())?;
    rofs_call_bytes(OP_READ_FILE, s)
}

/// Reads the entire contents of a file into a string.
pub fn read_to_string<P: AsRef<Path>>(path: P) -> io::Result<String> {
    let bytes = read(path)?;
    String::from_utf8(bytes).map_err(|_| {
        io::Error::from_static_message(
            io::ErrorKind::InvalidData,
            "stream did not contain valid UTF-8",
        )
    })
}

/// Writes a slice as the entire contents of a file (`Unsupported`).
pub fn write<P: AsRef<Path>, C: AsRef<[u8]>>(_path: P, _contents: C) -> io::Result<()> {
    unsupported()
}

/// Creates a new, empty directory at the provided path (`Unsupported`).
pub fn create_dir<P: AsRef<Path>>(_path: P) -> io::Result<()> {
    unsupported()
}

/// Recursively creates a directory and all of its missing parent components (`Unsupported`).
pub fn create_dir_all<P: AsRef<Path>>(_path: P) -> io::Result<()> {
    unsupported()
}

/// Removes a file from the filesystem (`Unsupported`).
pub fn remove_file<P: AsRef<Path>>(_path: P) -> io::Result<()> {
    unsupported()
}

/// Removes an empty directory (`Unsupported`).
pub fn remove_dir<P: AsRef<Path>>(_path: P) -> io::Result<()> {
    unsupported()
}

/// Removes a directory and all of its contents (`Unsupported`).
pub fn remove_dir_all<P: AsRef<Path>>(_path: P) -> io::Result<()> {
    unsupported()
}

/// Renames a file or directory to a new name (`Unsupported`).
pub fn rename<P: AsRef<Path>, Q: AsRef<Path>>(_from: P, _to: Q) -> io::Result<()> {
    unsupported()
}

/// Copies the contents of one file to another (`Unsupported`).
pub fn copy<P: AsRef<Path>, Q: AsRef<Path>>(_from: P, _to: Q) -> io::Result<u64> {
    unsupported()
}

/// Queries metadata about a path.
pub fn metadata<P: AsRef<Path>>(path: P) -> io::Result<Metadata> {
    let s = path_as_str(path.as_ref())?;
    let bytes = rofs_call_bytes(OP_STAT, s)?;
    Metadata::decode(&bytes)
}

/// Queries metadata about a path without following symlinks.
pub fn symlink_metadata<P: AsRef<Path>>(path: P) -> io::Result<Metadata> {
    let s = path_as_str(path.as_ref())?;
    let bytes = rofs_call_bytes(OP_LSTAT, s)?;
    Metadata::decode(&bytes)
}

/// Returns an iterator over the entries within a directory.
pub fn read_dir<P: AsRef<Path>>(path: P) -> io::Result<ReadDir> {
    let dir = path.as_ref();
    let s = path_as_str(dir)?;
    let bytes = rofs_call_bytes(OP_READ_DIR, s)?;
    let mut entries = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        if pos + 5 > bytes.len() {
            return Err(io::Error::from_static_message(
                io::ErrorKind::InvalidData,
                "truncated directory entry from host filesystem",
            ));
        }
        let file_type = FileType::from_flags(bytes[pos]);
        let name_len = u32::from_le_bytes([
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
            bytes[pos + 4],
        ]) as usize;
        pos += 5;
        if pos + name_len > bytes.len() {
            return Err(io::Error::from_static_message(
                io::ErrorKind::InvalidData,
                "truncated directory entry name from host filesystem",
            ));
        }
        let name = core_crate::str::from_utf8(&bytes[pos..pos + name_len]).map_err(|_| {
            io::Error::from_static_message(
                io::ErrorKind::InvalidData,
                "directory entry name is not valid UTF-8",
            )
        })?;
        pos += name_len;
        let entry_path = dir.join(name);
        entries.push(DirEntry {
            path: entry_path,
            file_name: OsString::from(name),
            file_type,
        });
    }
    Ok(ReadDir {
        entries: entries.into_iter(),
    })
}

/// Returns the canonical, absolute form of a path.
pub fn canonicalize<P: AsRef<Path>>(path: P) -> io::Result<PathBuf> {
    let s = path_as_str(path.as_ref())?;
    let bytes = rofs_call_bytes(OP_CANONICALIZE, s)?;
    let canon = String::from_utf8(bytes).map_err(|_| {
        io::Error::from_static_message(
            io::ErrorKind::InvalidData,
            "canonical path is not valid UTF-8",
        )
    })?;
    Ok(PathBuf::from(canon))
}

/// Creates a new hard link on the filesystem (`Unsupported`).
pub fn hard_link<P: AsRef<Path>, Q: AsRef<Path>>(_original: P, _link: Q) -> io::Result<()> {
    unsupported()
}

/// Reads a symbolic link (`Unsupported`).
pub fn read_link<P: AsRef<Path>>(_path: P) -> io::Result<PathBuf> {
    unsupported()
}

/// Changes the permissions found on a file or a directory (`Unsupported`).
pub fn set_permissions<P: AsRef<Path>>(_path: P, _perm: Permissions) -> io::Result<()> {
    unsupported()
}

/// Returns `Ok(true)` if the path exists, `Ok(false)` if not found, or an error
/// (including `Unsupported` when no virtual fixture filesystem is mounted).
pub fn exists<P: AsRef<Path>>(path: P) -> io::Result<bool> {
    match metadata(path) {
        Ok(_) => Ok(true),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}
