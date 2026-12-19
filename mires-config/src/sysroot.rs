//! Sysroot source digests and canonical SHA-256 sysroot cache-key computation.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::{normalized_emit_args_str, PanicFmt, PanicMode, RustOptLevel, Sha256Hex};

/// Target panic strategy paired with its optional custom JSON target specification.
///
/// Makes supplying a custom JSON target spec alongside [`PanicMode::Abort`] unrepresentable.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PanicTarget<'a> {
    /// `-Cpanic=abort` targeting built-in `wasm32-unknown-unknown`.
    Abort,
    /// `-Cpanic=unwind` targeting `mires32-unwind.json` (or an explicit override path).
    Unwind {
        /// Optional explicit path to the unwind JSON target specification.
        target_spec: Option<&'a Path>,
    },
}

impl<'a> PanicTarget<'a> {
    /// Underlying [`PanicMode`] for this target configuration.
    #[must_use]
    pub const fn panic_mode(self) -> PanicMode {
        match self {
            Self::Abort => PanicMode::Abort,
            Self::Unwind { .. } => PanicMode::Unwind,
        }
    }

    /// Rust target name under the sysroot (`"mires32-unwind"` or `"wasm32-unknown-unknown"`).
    #[must_use]
    pub const fn target_name(self) -> &'static str {
        self.panic_mode().target_name()
    }

    /// Explicit unwind JSON target specification override, if any.
    #[must_use]
    pub const fn target_spec(self) -> Option<&'a Path> {
        match self {
            Self::Abort => None,
            Self::Unwind { target_spec } => target_spec,
        }
    }

    /// Whether this target builds with unwind panic support.
    #[must_use]
    pub const fn is_unwind(self) -> bool {
        matches!(self, Self::Unwind { .. })
    }
}

/// Inputs needed to compute a canonical sysroot cache key (matching `scripts/sysroot-cache.sh`).
#[derive(Clone, Debug)]
pub struct SysrootKeyInput<'a> {
    /// Root containing `patches/`, `mires-std/`, `mires-test/`, and `targets/mires32-unwind.json`.
    pub sources_root: &'a Path,
    /// Path to the built `rustc_codegen_mires` backend dylib.
    pub dylib_path: &'a Path,
    /// Pinned Rust nightly channel string (e.g. `"nightly-2026-07-27"`).
    pub channel: &'a str,
    /// Target panic strategy and optional unwind JSON target spec.
    pub panic_target: PanicTarget<'a>,
    /// Panic message formatting mode (`full` or `minimal`).
    pub panic_fmt: PanicFmt,
    /// Raw whitespace-separated backend `-Cllvm-args` options.
    pub emit_args_raw: &'a str,
    /// Optional explicit rustc `-Copt-level` override for sysroot crates.
    pub rust_opt_level: Option<RustOptLevel>,
}

/// Compute the validated 64-character lowercase hex SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_bytes(bytes: &[u8]) -> Sha256Hex {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest: [u8; 32] = hasher.finalize().into();
    Sha256Hex::from_digest_bytes(&digest)
}

/// Compute the validated 64-character lowercase hex SHA-256 digest of a file on disk.
///
/// # Errors
///
/// Returns an error description if the file cannot be opened or read.
pub fn sha256_file(path: &Path) -> Result<Sha256Hex, String> {
    let mut file = File::open(path)
        .map_err(|err| format!("failed to open `{}` for hashing: {err}", path.display()))?;
    let mut hasher = Sha256::new();
    io::copy(&mut file, &mut hasher)
        .map_err(|err| format!("failed to read `{}` for hashing: {err}", path.display()))?;
    let digest: [u8; 32] = hasher.finalize().into();
    Ok(Sha256Hex::from_digest_bytes(&digest))
}

/// Recursively collect every `.rs` regular file under `dir` as `(relative_path, full_path)`
/// pairs prefixed with `prefix` using `/` separators.
///
/// # Errors
///
/// Returns an error description if `dir` (or a subdirectory) cannot be read.
pub fn collect_rs_files(
    prefix: &str,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), String> {
    let entries =
        fs::read_dir(dir).map_err(|err| format!("failed to read `{}`: {err}", dir.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let name = entry.file_name().to_string_lossy().into_owned();
        let rel = format!("{prefix}/{name}");
        if file_type.is_dir() {
            collect_rs_files(&rel, &path, out)?;
        } else if file_type.is_file() && name.ends_with(".rs") {
            out.push((rel, path));
        }
    }
    Ok(())
}

/// Collect every non-hidden `*.patch` regular file directly inside `dir`, sorted
/// lexicographically by filename.
///
/// Returns an empty list if `dir` is not an existing directory.
///
/// # Errors
///
/// Returns an error description if `dir` exists as a directory but cannot be read.
pub fn collect_sorted_patches(dir: &Path) -> Result<Vec<PathBuf>, String> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut patches: Vec<(String, PathBuf)> = Vec::new();
    let entries = fs::read_dir(dir).map_err(|err| {
        format!(
            "failed to read patches directory `{}`: {err}",
            dir.display()
        )
    })?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || !name.ends_with(".patch") {
            continue;
        }
        let path = entry.path();
        if path.is_file() {
            patches.push((name, path));
        }
    }
    patches.sort_by(|(a, _), (b, _)| a.cmp(b));
    Ok(patches.into_iter().map(|(_, p)| p).collect())
}

/// Compute the SHA-256 digest of every non-hidden `*.patch` regular file directly inside
/// `dir`, matching `scripts/sysroot-cache.sh`'s `jsc_patches_digest`.
///
/// # Errors
///
/// Returns an error description if `dir` cannot be read, a patch filename is non-UTF-8, or a
/// patch file cannot be read for hashing.
pub fn patches_digest(dir: &Path) -> Result<Sha256Hex, String> {
    let patches = collect_sorted_patches(dir)?;
    if patches.is_empty() {
        return Ok(sha256_bytes(b"none\n"));
    }
    let mut material = String::new();
    for path in patches {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| format!("non-UTF-8 patch filename `{}`", path.display()))?;
        let digest = sha256_file(&path)?;
        let _ = writeln!(material, "{name} {digest}");
    }
    Ok(sha256_bytes(material.as_bytes()))
}

/// Compute the SHA-256 digest of `<sources_root>/<dir_name>/Cargo.toml` and every `.rs` file
/// under `<sources_root>/<dir_name>/src/`, matching `scripts/sysroot-cache.sh`'s
/// `jsc_mires_std_digest` / `jsc_mires_test_digest`.
///
/// # Errors
///
/// Returns an error description if any manifest, source directory, or `.rs` file cannot be
/// read.
pub fn mires_crate_digest(sources_root: &Path, dir_name: &str) -> Result<Sha256Hex, String> {
    let dir = sources_root.join(dir_name);
    let mut material = String::new();
    let mut found = false;

    let manifest = dir.join("Cargo.toml");
    if manifest.is_file() {
        found = true;
        let digest = sha256_file(&manifest)?;
        let _ = writeln!(material, "Cargo.toml {digest}");
    }

    let src_dir = dir.join("src");
    if src_dir.is_dir() {
        let mut sources = Vec::new();
        collect_rs_files("src", &src_dir, &mut sources)?;
        sources.sort_by(|(a, _), (b, _)| a.cmp(b));
        for (rel, path) in sources {
            found = true;
            let digest = sha256_file(&path)?;
            let _ = writeln!(material, "{rel} {digest}");
        }
    }

    if !found {
        material.push_str("none\n");
    }
    Ok(sha256_bytes(material.as_bytes()))
}

/// Format the canonical newline-delimited sysroot cache-key material hashed by
/// [`compute_sysroot_key`], matching `scripts/sysroot-cache.sh` byte-for-byte.
///
/// `rustc_identity` is the trimmed output of `rustc +<channel> -vV` with `\n` line endings.
///
/// # Errors
///
/// Returns an error description if the backend dylib or required unwind target spec is missing, or
/// if any input file/directory cannot be hashed.
pub fn format_sysroot_key_material(
    input: &SysrootKeyInput<'_>,
    rustc_identity: &str,
) -> Result<String, String> {
    if !input.dylib_path.is_file() {
        return Err(format!(
            "backend dylib not found at `{}`",
            input.dylib_path.display()
        ));
    }
    let backend_hash = sha256_file(input.dylib_path)?;
    format_sysroot_key_material_with_dylib_sha(input, &backend_hash, rustc_identity)
}

/// Same as [`format_sysroot_key_material`], accepting a precomputed backend dylib SHA-256 digest
/// to avoid re-hashing the dylib binary.
///
/// # Errors
///
/// Returns an error description if the required unwind target spec is missing or if any input
/// file/directory cannot be hashed.
pub fn format_sysroot_key_material_with_dylib_sha(
    input: &SysrootKeyInput<'_>,
    backend_hash: &Sha256Hex,
    rustc_identity: &str,
) -> Result<String, String> {
    let spec_path = match input.panic_target {
        PanicTarget::Unwind { target_spec } => {
            let spec = target_spec.map(Path::to_path_buf).unwrap_or_else(|| {
                input
                    .sources_root
                    .join("targets")
                    .join("mires32-unwind.json")
            });
            if !spec.is_file() {
                return Err(format!(
                    "unwind panic mode requires target spec `{}`",
                    spec.display()
                ));
            }
            Some(spec)
        }
        PanicTarget::Abort => None,
    };

    let patches_hash = patches_digest(&input.sources_root.join("patches"))?;
    let mires_std_hash = mires_crate_digest(input.sources_root, "mires-std")?;
    let mires_test_hash = mires_crate_digest(input.sources_root, "mires-test")?;
    let target = input.panic_target.target_name();
    let rust_opt = input.rust_opt_level.map_or("default", RustOptLevel::as_str);
    let args = normalized_emit_args_str(input.emit_args_raw);

    let mut material = String::new();
    let _ = writeln!(material, "cache-format=1");
    let _ = writeln!(material, "backend={backend_hash}");
    let _ = writeln!(material, "patches={patches_hash}");
    let _ = writeln!(material, "mires-std={mires_std_hash}");
    let _ = writeln!(material, "mires-test={mires_test_hash}");
    let _ = writeln!(material, "channel={}", input.channel);
    let _ = writeln!(material, "rustc={rustc_identity}");
    let _ = writeln!(material, "target={target}");
    let _ = writeln!(material, "rust-opt={rust_opt}");
    let _ = writeln!(material, "js-args={args}");

    if let Some(spec) = spec_path {
        let spec_hash = sha256_file(&spec)?;
        let unwind_patches_hash =
            patches_digest(&input.sources_root.join("patches").join("unwind"))?;
        let _ = writeln!(material, "panic=unwind");
        let _ = writeln!(material, "target-spec={spec_hash}");
        let _ = writeln!(material, "unwind-patches={unwind_patches_hash}");
    }

    if input.panic_fmt == PanicFmt::Minimal {
        let _ = writeln!(material, "panic-fmt=minimal");
    }

    Ok(material)
}

/// Compute the validated 64-character hexadecimal SHA-256 sysroot cache key matching
/// `scripts/sysroot-cache.sh` byte-for-byte.
///
/// # Errors
///
/// Propagates any error from [`format_sysroot_key_material`].
pub fn compute_sysroot_key(
    input: &SysrootKeyInput<'_>,
    rustc_identity: &str,
) -> Result<Sha256Hex, String> {
    let material = format_sysroot_key_material(input, rustc_identity)?;
    Ok(sha256_bytes(material.as_bytes()))
}

/// Same as [`compute_sysroot_key`], reusing a precomputed backend dylib SHA-256 digest.
///
/// # Errors
///
/// Propagates any error from [`format_sysroot_key_material_with_dylib_sha`].
pub fn compute_sysroot_key_with_dylib_sha(
    input: &SysrootKeyInput<'_>,
    backend_hash: &Sha256Hex,
    rustc_identity: &str,
) -> Result<Sha256Hex, String> {
    let material = format_sysroot_key_material_with_dylib_sha(input, backend_hash, rustc_identity)?;
    Ok(sha256_bytes(material.as_bytes()))
}
