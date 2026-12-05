//! Shared pure-Rust utilities used across `build`, `compile`, `link`, `test_cmd`, and `sysroot_build`.

use std::fs;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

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

/// Locate a `.artifacts.json` (or legacy `.manifest.json`) sidecar beside `program_path`.
pub fn find_artifact_manifest(program_path: &Path) -> Option<PathBuf> {
    [
        append_ext(program_path, ".artifacts.json"),
        append_ext(program_path, ".manifest.json"),
    ]
    .into_iter()
    .find(|candidate| candidate.is_file())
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
}
