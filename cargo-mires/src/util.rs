//! Shared pure-Rust utilities used across `build`, `compile`, `link`, `test_cmd`, `toolchain`,
//! and `sysroot_build`.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

use crate::error::{io_err, Result};

/// RAII guard that removes a temporary file on drop unless defused.
#[derive(Debug)]
pub struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    /// Wrap `path` so the file is automatically removed when this guard is dropped.
    #[must_use]
    pub fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    /// Borrow the guarded file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        self.path
            .as_deref()
            .expect("TempFileGuard path is present until defused or dropped")
    }

    /// Disarm automatic cleanup and return the owned file path.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "standard RAII guard defuse helper")
    )]
    #[must_use]
    pub fn defuse(mut self) -> PathBuf {
        self.path
            .take()
            .expect("TempFileGuard path is present until defused")
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

/// RAII guard that recursively removes a temporary directory on drop unless defused.
#[derive(Debug)]
pub struct TempDirGuard {
    path: Option<PathBuf>,
}

impl TempDirGuard {
    /// Wrap an existing or planned directory `path` for automatic removal on drop.
    #[must_use]
    pub fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    /// Create a fresh unique subdirectory under `parent` prefixed with `prefix` and wrap it in an
    /// RAII cleanup guard.
    pub fn create_unique(parent: &Path, prefix: &str) -> Result<Self> {
        static UNIQUE_COUNTER: AtomicU64 = AtomicU64::new(0);
        fs::create_dir_all(parent)
            .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let seq = UNIQUE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = parent.join(format!("{prefix}-{}-{nanos}-{seq}", std::process::id()));
        fs::create_dir_all(&dir)
            .map_err(|err| io_err(format!("failed to create `{}`", dir.display()), err))?;
        Ok(Self::new(dir))
    }

    /// Borrow the guarded directory path.
    #[must_use]
    pub fn path(&self) -> &Path {
        self.path
            .as_deref()
            .expect("TempDirGuard path is present until defused or dropped")
    }

    /// Disarm automatic cleanup (for example after atomically moving the directory into place) and
    /// return the owned directory path.
    #[must_use]
    pub fn defuse(mut self) -> PathBuf {
        self.path
            .take()
            .expect("TempDirGuard path is present until defused")
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_dir_all(path);
        }
    }
}

/// Compute Cargo's `CARGO_TARGET_<UPPER_TRIPLE>_RUSTFLAGS` environment variable name.
pub fn target_rustflags_env_name(target_name: &str) -> String {
    let upper: String = target_name
        .chars()
        .map(|c| match c {
            '-' | '.' => '_',
            other => other.to_ascii_uppercase(),
        })
        .collect();
    format!("CARGO_TARGET_{upper}_RUSTFLAGS")
}

/// Compute a deterministic 16-hex-character SHA-256 fingerprint over NUL-separated string parts.
pub fn fingerprint(parts: &[&str]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part.as_bytes());
        hasher.update([0u8]);
    }
    let hex = format!("{:x}", hasher.finalize());
    hex[..16].to_owned()
}

/// Feed raw OS-native bytes of `s` into a SHA-256 hasher without requiring valid UTF-8.
pub(crate) fn update_hasher_os_str(hasher: &mut Sha256, s: &OsStr) {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bytes = s.as_bytes();
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = s.encode_wide().collect();
        hasher.update((wide.len() as u64).to_le_bytes());
        for unit in wide {
            hasher.update(unit.to_le_bytes());
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let lossy = s.to_string_lossy();
        let bytes = lossy.as_bytes();
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
}

/// Generate a fresh per-invocation 128-bit hex salt for keyed environment digests.
pub(crate) fn generate_env_digest_salt() -> String {
    static SALT_SEQ: AtomicU64 = AtomicU64::new(0);
    let mut hasher = Sha256::new();
    hasher.update(b"mires-env-salt-v1\0");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    hasher.update(nanos.to_le_bytes());
    hasher.update(std::process::id().to_le_bytes());
    let seq = SALT_SEQ.fetch_add(1, Ordering::Relaxed);
    hasher.update(seq.to_le_bytes());
    let stack_addr = (&seq as *const u64) as usize;
    hasher.update(stack_addr.to_le_bytes());
    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut urandom) = fs::File::open("/dev/urandom") {
            let mut buf = [0u8; 16];
            if urandom.read_exact(&mut buf).is_ok() {
                hasher.update(buf);
            }
        }
    }
    let digest = hasher.finalize();
    hex_prefix_128(&digest)
}

/// Compute a keyed 128-bit hex digest over `(salt, key, value)` for environment comparison
/// without persisting plaintext environment values.
pub(crate) fn hash_env_entry(salt: &str, key: &OsStr, value: &OsStr) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"mires-env-entry-v1\0");
    hasher.update((salt.len() as u64).to_le_bytes());
    hasher.update(salt.as_bytes());
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        // Environment variable names are case-insensitive on Windows.
        let wide: Vec<u16> = key
            .encode_wide()
            .map(|u| {
                if u <= u16::from(u8::MAX) {
                    u16::from((u as u8).to_ascii_uppercase())
                } else {
                    u
                }
            })
            .collect();
        hasher.update((wide.len() as u64).to_le_bytes());
        for unit in wide {
            hasher.update(unit.to_le_bytes());
        }
    }
    #[cfg(not(windows))]
    {
        update_hasher_os_str(&mut hasher, key);
    }
    update_hasher_os_str(&mut hasher, value);
    let digest = hasher.finalize();
    hex_prefix_128(&digest)
}

fn hex_prefix_128(digest: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for &b in &digest[..16] {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Append `suffix` verbatim to `path` without replacing an existing extension.
pub fn append_ext(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Derive the preferred TypeScript declaration sidecar path for an emitted JS/MJS program.
pub fn dts_sidecar_path(program_path: &Path) -> PathBuf {
    match program_path.extension().and_then(|e| e.to_str()) {
        Some("mjs") => program_path.with_extension("d.mts"),
        _ => program_path.with_extension("d.ts"),
    }
}

/// Locate an emitted TypeScript declaration sidecar (`.d.mts` or `.d.ts`) beside `program_path`.
pub fn find_dts_sidecar(program_path: &Path) -> Option<PathBuf> {
    let primary = dts_sidecar_path(program_path);
    if primary.is_file() {
        return Some(primary);
    }
    let fallback = program_path.with_extension("d.ts");
    fallback.is_file().then_some(fallback)
}

/// Locate a `.artifacts.json` sidecar beside `program_path`.
pub fn find_artifact_manifest(program_path: &Path) -> Option<PathBuf> {
    let candidate = append_ext(program_path, ".artifacts.json");
    candidate.is_file().then_some(candidate)
}

/// Format a byte count cleanly in KB (always readable at a glance).
pub fn format_size(bytes: u64) -> String {
    let kb = bytes as f64 / 1024.0;
    format!("{kb:.2} KB")
}

/// Print an aligned summary header followed by `path   size` rows for every emitted file.
pub fn print_artifact_summary(header: &str, files: &[(&Path, u64)]) {
    println!("{header}");
    let max_width = files
        .iter()
        .map(|(path, _)| path.display().to_string().len())
        .max()
        .unwrap_or(0);
    for (path, bytes) in files {
        let display = path.display().to_string();
        println!("  {display:<max_width$}  {:>9}", format_size(*bytes));
    }
}

/// Print an aligned summary header and size table for a primary program plus optional sidecars.
pub fn print_program_artifact_summary(
    header: &str,
    program: &Path,
    source_map: Option<&Path>,
    dts: Option<&Path>,
    runtime_file: Option<&Path>,
) {
    let size_of = |p: &Path| fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    let mut files: Vec<(&Path, u64)> = vec![(program, size_of(program))];
    for sidecar in [source_map, dts, runtime_file].into_iter().flatten() {
        files.push((sidecar, size_of(sidecar)));
    }
    print_artifact_summary(header, &files);
}

/// Return every Cargo unit output directory under `profile_dir` (e.g. `target/<triple>/release`).
///
/// Supports both Cargo's legacy flat `deps/` layout and Cargo 1.102+'s per-unit
/// `build/<pkg>/<unit-hash>/out/` layout, returned in deterministic order.
pub(crate) fn collect_cargo_artifact_dirs(profile_dir: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let deps_dir = profile_dir.join("deps");
    if deps_dir.is_dir() {
        dirs.push(deps_dir);
    }
    let build_dir = profile_dir.join("build");
    if let Ok(pkg_entries) = fs::read_dir(&build_dir) {
        let mut pkg_dirs: Vec<PathBuf> = pkg_entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        pkg_dirs.sort();
        for pkg_dir in pkg_dirs {
            let Ok(unit_entries) = fs::read_dir(&pkg_dir) else {
                continue;
            };
            let mut unit_dirs: Vec<PathBuf> = unit_entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            unit_dirs.sort();
            for unit_dir in unit_dirs {
                let out_dir = unit_dir.join("out");
                if out_dir.is_dir() {
                    dirs.push(out_dir);
                }
            }
        }
    }
    dirs
}

#[cfg(any(windows, test))]
fn strip_windows_verbatim_prefix_str(raw: &str) -> Option<String> {
    if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        return Some(format!(r"\\{rest}"));
    }
    if let Some(rest) = raw.strip_prefix(r"\\?\") {
        return Some(rest.to_owned());
    }
    None
}

/// Strip Windows extended-length verbatim prefixes (`\\?\` / `\\?\UNC\`) produced by
/// `fs::canonicalize` so paths remain compatible with Cargo workspace matching and `rustc` flags.
#[must_use]
pub fn strip_windows_verbatim_prefix(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(stripped) = path.to_str().and_then(strip_windows_verbatim_prefix_str) {
            return PathBuf::from(stripped);
        }
        path
    }
    #[cfg(not(windows))]
    {
        path
    }
}

/// Write `bytes` to `path` atomically via a sibling temporary file and `fs::rename`, creating
/// parent directories if needed.
pub(crate) fn write_file_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static ATOMIC_SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("cache");
    let tmp = parent.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));
    if let Err(err) = fs::write(&tmp, bytes) {
        if let Err(rm_err) = fs::remove_file(&tmp) {
            if rm_err.kind() != std::io::ErrorKind::NotFound {
                return Err(err);
            }
        }
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp, path) {
        if let Err(rm_err) = fs::remove_file(&tmp) {
            if rm_err.kind() != std::io::ErrorKind::NotFound {
                return Err(err);
            }
        }
        return Err(err);
    }
    Ok(())
}

/// Canonicalize `path` when possible and strip any Windows `\\?\` verbatim prefix.
#[must_use]
pub fn canonicalize_clean(path: &Path) -> PathBuf {
    let resolved = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    strip_windows_verbatim_prefix(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_target_rustflags_env_name_and_extensions() {
        assert_eq!(
            target_rustflags_env_name("mires32-unwind"),
            "CARGO_TARGET_MIRES32_UNWIND_RUSTFLAGS"
        );
        assert_eq!(
            target_rustflags_env_name("wasm32-unknown-unknown"),
            "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS"
        );
        assert_eq!(
            append_ext(Path::new("dist/app.mjs"), ".map"),
            PathBuf::from("dist/app.mjs.map")
        );
        assert_eq!(
            dts_sidecar_path(Path::new("dist/app.mjs")),
            PathBuf::from("dist/app.d.mts")
        );
        assert_eq!(
            dts_sidecar_path(Path::new("dist/app.js")),
            PathBuf::from("dist/app.d.ts")
        );
    }

    #[test]
    fn fingerprint_is_deterministic_and_separates_boundaries() {
        let a = fingerprint(&["ab", "c"]);
        let b = fingerprint(&["a", "bc"]);
        assert_eq!(a.len(), 16);
        assert_ne!(a, b);
        assert_eq!(a, fingerprint(&["ab", "c"]));
    }

    #[test]
    fn temp_guards_clean_up_on_drop_and_preserve_when_defused() {
        let base = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-guard").unwrap();
        let base_path = base.path().to_path_buf();

        let auto_file = base_path.join("auto.txt");
        fs::write(&auto_file, b"tmp").unwrap();
        {
            let _guard = TempFileGuard::new(auto_file.clone());
            assert!(auto_file.is_file());
        }
        assert!(!auto_file.exists());

        let kept_file = base_path.join("kept.txt");
        fs::write(&kept_file, b"keep").unwrap();
        {
            let guard = TempFileGuard::new(kept_file.clone());
            let path = guard.defuse();
            assert_eq!(path, kept_file);
        }
        assert!(kept_file.is_file());

        let kept_dir = TempDirGuard::create_unique(&base_path, "sub").unwrap();
        let kept_dir_path = kept_dir.defuse();
        assert!(kept_dir_path.is_dir());

        drop(base);
        assert!(!base_path.exists());
    }

    #[test]
    fn write_file_atomic_creates_parents_and_replaces_existing_file() {
        let base =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-atomic").unwrap();
        let target = base.path().join("nested").join("entry.json");
        write_file_atomic(&target, b"{\"v\":1}\n").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"{\"v\":1}\n");

        write_file_atomic(&target, b"{\"v\":2}\n").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"{\"v\":2}\n");

        // No leftover `.tmp` files in target parent dir.
        let entries: Vec<_> = fs::read_dir(target.parent().unwrap())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["entry.json".to_owned()]);
    }

    #[test]
    fn strips_windows_verbatim_drive_and_unc_prefixes() {
        assert_eq!(
            strip_windows_verbatim_prefix_str(r"\\?\D:\a\mires\mires\Cargo.toml").as_deref(),
            Some(r"D:\a\mires\mires\Cargo.toml")
        );
        assert_eq!(
            strip_windows_verbatim_prefix_str(r"\\?\UNC\server\share\mires").as_deref(),
            Some(r"\\server\share\mires")
        );
        assert_eq!(strip_windows_verbatim_prefix_str(r"D:\a\mires\mires"), None);
        assert_eq!(strip_windows_verbatim_prefix_str("/tmp/mires"), None);
    }
}
