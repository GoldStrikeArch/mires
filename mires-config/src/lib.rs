//! Shared configuration enums and toolchain helpers for Mires crates.
//!
//! Kept free of heavy default dependencies so `rcgjs-object`, `cargo-mires`, and `mires-build`
//! share a single source of truth for compiler profiles, module formats, emit-affecting options,
//! `cfg` validation, environment scrubbing, and (under `feature = "sysroot"`) sysroot digests.

use std::collections::BTreeMap;
use std::env;
use std::fmt;
use std::process::Command;

/// Named bundle of compiler option settings (`js-profile=<name>`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Profile {
    /// Fastest compile with optimizer and minification disabled.
    Dev,
    /// Speed-oriented release policy (default for Cargo release builds).
    ReleaseSpeed,
    /// Size-oriented release policy.
    ReleaseSize,
}

impl Profile {
    /// Canonical CLI spelling of this profile (`"dev"`, `"release-speed"`, or `"release-size"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dev => "dev",
            Self::ReleaseSpeed => "release-speed",
            Self::ReleaseSize => "release-size",
        }
    }

    /// `-Cllvm-args` spelling of this profile (`"js-profile=..."`).
    #[must_use]
    pub const fn backend_arg(self) -> &'static str {
        match self {
            Self::Dev => "js-profile=dev",
            Self::ReleaseSpeed => "js-profile=release-speed",
            Self::ReleaseSize => "js-profile=release-size",
        }
    }

    /// Parse a profile from its CLI or backend spelling.
    ///
    /// Accepts `"release"` and legacy `"release-balanced"` as aliases for [`Profile::ReleaseSpeed`].
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "dev" => Some(Self::Dev),
            "release" | "release-speed" | "release-balanced" => Some(Self::ReleaseSpeed),
            "release-size" => Some(Self::ReleaseSize),
            _ => None,
        }
    }

    /// Whether this profile enables release optimizations and minification.
    #[must_use]
    pub const fn is_release(self) -> bool {
        matches!(self, Self::ReleaseSpeed | Self::ReleaseSize)
    }

    /// Emit-affecting options implied by this profile, in application order.
    ///
    /// All valid profiles expand to empty because JIR-S object files do not depend on link-only
    /// profile flags (optimization, minification, ECMA syntax target, or string representation).
    /// Must stay in lockstep with `scripts/sysroot-cache.sh`'s `jsc_profile_emit_args`.
    #[must_use]
    pub const fn emit_args(self) -> &'static [&'static str] {
        match self {
            Self::Dev | Self::ReleaseSpeed | Self::ReleaseSize => &[],
        }
    }
}

impl fmt::Display for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Output JavaScript module format (`js-modules=<esm|script>`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Modules {
    /// An ES module: imports the runtime (unless inlined) and exports items with `export`.
    Esm,
    /// A plain script: expects global `__rt` (unless inlined) and exposes global bindings.
    Script,
}

impl Modules {
    /// Canonical CLI spelling of this module format (`"esm"` or `"script"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Esm => "esm",
            Self::Script => "script",
        }
    }

    /// Default output file extension without a leading dot (`"mjs"` for ESM, `"js"` for script).
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Esm => "mjs",
            Self::Script => "js",
        }
    }

    /// Parse a module format from its CLI or backend spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "esm" => Some(Self::Esm),
            "script" => Some(Self::Script),
            _ => None,
        }
    }
}

impl fmt::Display for Modules {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How the runtime shim is supplied to the linked JavaScript program (`js-runtime`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RuntimeMode {
    /// Import `__rt` from `js-shim-module` in ESM output, or expect global `__rt` in script output.
    #[default]
    External,
    /// Inline the minimal transitive runtime closure as a lexical prelude inside each emitted unit.
    Inline,
    /// Emit neither a runtime import nor an inline prelude; the host supplies `__rt`.
    None,
}

impl RuntimeMode {
    /// Canonical CLI spelling of this runtime mode (`"external"`, `"inline"`, or `"none"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::External => "external",
            Self::Inline => "inline",
            Self::None => "none",
        }
    }

    /// Parse a runtime mode from its CLI or backend spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "external" => Some(Self::External),
            "inline" => Some(Self::Inline),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

impl fmt::Display for RuntimeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Whether the linker auto-discovers code-split chunks from `#[js_export(chunk = "...")]` items
/// (`js-discover-chunks=<auto|on|off>`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DiscoverChunks {
    /// Discover attribute-declared chunks automatically when `js-modules=esm`; ignore them in
    /// plain script builds.
    #[default]
    Auto,
    /// Require attribute-discovered chunk splitting (requires `js-modules=esm`).
    On,
    /// Disable attribute chunk discovery; split only on explicit `-Cllvm-args=js-chunk=...`.
    Off,
}

impl DiscoverChunks {
    /// Canonical CLI spelling of this chunk discovery mode (`"auto"`, `"on"`, or `"off"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }

    /// Parse a chunk discovery mode from its CLI or backend spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "on" => Some(Self::On),
            "off" => Some(Self::Off),
            _ => None,
        }
    }
}

impl fmt::Display for DiscoverChunks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// File extension used for code-split chunks (`js-chunk-ext=<js|mjs>`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ChunkExt {
    #[default]
    Js,
    Mjs,
}

impl ChunkExt {
    /// Canonical CLI spelling of this chunk extension (`"js"` or `"mjs"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Js => "js",
            Self::Mjs => "mjs",
        }
    }

    /// JavaScript chunk file extension without a leading dot (`"js"` or `"mjs"`).
    #[must_use]
    pub const fn js_ext(self) -> &'static str {
        self.as_str()
    }

    /// Matching TypeScript declaration file extension (`"d.ts"` or `"d.mts"`).
    #[must_use]
    pub const fn dts_ext(self) -> &'static str {
        match self {
            Self::Js => "d.ts",
            Self::Mjs => "d.mts",
        }
    }

    /// Parse a chunk extension from its CLI or backend spelling.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "js" => Some(Self::Js),
            "mjs" => Some(Self::Mjs),
            _ => None,
        }
    }
}

impl fmt::Display for ChunkExt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Target panic strategy (`-Cpanic=unwind` on `mires32-unwind` or `-Cpanic=abort` on `wasm32`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PanicMode {
    /// `-Cpanic=unwind` on `targets/mires32-unwind.json` (default).
    #[default]
    Unwind,
    /// `-Cpanic=abort` on `wasm32-unknown-unknown`.
    Abort,
}

impl PanicMode {
    /// Canonical CLI spelling of this panic mode (`"unwind"` or `"abort"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unwind => "unwind",
            Self::Abort => "abort",
        }
    }

    /// Rust target name under the sysroot (`"mires32-unwind"` or `"wasm32-unknown-unknown"`).
    #[must_use]
    pub const fn target_name(self) -> &'static str {
        match self {
            Self::Unwind => "mires32-unwind",
            Self::Abort => "wasm32-unknown-unknown",
        }
    }

    /// Value to set on `JSC_PANIC` for child processes (`None` removes an inherited variable).
    #[must_use]
    pub const fn env_value(self) -> Option<&'static str> {
        match self {
            Self::Unwind => None,
            Self::Abort => Some("abort"),
        }
    }

    /// Parse an explicit panic mode string (`"unwind"` or `"abort"`).
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "unwind" => Some(Self::Unwind),
            "abort" => Some(Self::Abort),
            _ => None,
        }
    }

    /// Parse an optional `JSC_PANIC` environment variable value (`None` or `""` defaults to
    /// [`PanicMode::Unwind`]).
    #[must_use]
    pub fn parse_env(value: Option<&str>) -> Option<Self> {
        match value {
            None | Some("" | "unwind") => Some(Self::Unwind),
            Some("abort") => Some(Self::Abort),
            Some(_) => None,
        }
    }
}

impl fmt::Display for PanicMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Backend `-Cllvm-args` option keys that can change what an emitted object file contains.
///
/// Must stay in lockstep with `scripts/sysroot-cache.sh`'s `jsc_normalize_emit_args`.
pub const EMIT_AFFECTING: &[&str] = &["js-names"];

/// Normalize emit-affecting backend options into canonical spelling: `key=value` pairs sorted by
/// key, the last value given for a key winning, and link-only options dropped.
///
/// Matches `scripts/sysroot-cache.sh`'s `jsc_normalize_emit_args` and `rcgjs-object`'s object
/// header compatibility check.
#[must_use]
pub fn normalized_emit_args(args: &[String]) -> String {
    normalize_emit_tokens(args.iter().map(String::as_str))
}

/// Whitespace-separated variant of [`normalized_emit_args`] for raw option strings.
#[must_use]
pub fn normalized_emit_args_str(raw: &str) -> String {
    normalize_emit_tokens(raw.split_whitespace())
}

fn normalize_emit_tokens<'a, I>(tokens: I) -> String
where
    I: IntoIterator<Item = &'a str> + Clone,
{
    let mut by_key: BTreeMap<&'a str, &'a str> = BTreeMap::new();

    // Profiles are aliases, not independent emit options. Apply every profile first, matching the
    // option parser, so an explicit option wins wherever it appeared in the argument list.
    // Unknown profiles remain in the key so typos do not silently share the default sysroot.
    for arg in tokens.clone() {
        let Some(value) = arg.strip_prefix("js-profile=") else {
            continue;
        };
        match Profile::parse(value) {
            Some(profile) => {
                for expanded in profile.emit_args() {
                    let (key, val) = expanded
                        .split_once('=')
                        .expect("profile emit arguments are key=value pairs");
                    by_key.insert(key, val);
                }
            }
            None => {
                by_key.insert("js-profile", value);
            }
        }
    }

    for arg in tokens {
        let (key, value) = match arg.split_once('=') {
            Some((key, value)) => (key, value),
            None => (arg, ""),
        };
        if EMIT_AFFECTING.contains(&key) {
            by_key.insert(key, value);
        }
    }

    by_key
        .into_iter()
        .map(|(key, value)| {
            if value.is_empty() {
                key.to_owned()
            } else {
                format!("{key}={value}")
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Returns `true` when `name` is a valid ASCII Rust `cfg` identifier.
#[must_use]
pub fn is_valid_cfg_ident(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Derive a `rustc --check-cfg=<expr>` expression for a cfg specification (either `<ident>` or
/// `<ident>="<value>"`) so crates using `#[cfg(...)]` emit zero `unexpected_cfgs` warnings.
///
/// Returns `None` if the cfg key is not a valid ASCII identifier.
#[must_use]
pub fn check_cfg_expr(spec: &str) -> Option<String> {
    let trimmed = spec.trim();
    if let Some((key, _)) = trimmed.split_once('=') {
        let key = key.trim();
        is_valid_cfg_ident(key).then(|| format!("cfg({key},values(any()))"))
    } else {
        is_valid_cfg_ident(trimmed).then(|| format!("cfg({trimmed})"))
    }
}

fn should_scrub_env_key(name: &str) -> bool {
    name.starts_with("CARGO")
        || name.starts_with("MIRES_WRAPPER_")
        || matches!(
            name,
            "MIRES_RUSTC_WRAPPER"
                | "RUSTC"
                | "RUSTC_WRAPPER"
                | "RUSTC_WORKSPACE_WRAPPER"
                | "RUSTUP_TOOLCHAIN"
                | "RUSTFLAGS"
        )
}

/// Remove Cargo, rustc, rustup, and Mires wrapper environment variables that would interfere with
/// nested toolchain or Cargo invocations.
pub fn scrub_cargo_env(cmd: &mut Command) {
    for (key, _) in env::vars_os() {
        let name = key.to_string_lossy();
        if should_scrub_env_key(&name) {
            cmd.env_remove(&key);
        }
    }
}

/// Platform-appropriate codegen backend dylib filename for a Rust `std::env::consts::OS` name.
#[must_use]
pub fn dylib_filename_for_os(os: &str) -> Option<&'static str> {
    match os {
        "macos" => Some("librustc_codegen_mires.dylib"),
        "linux" => Some("librustc_codegen_mires.so"),
        "windows" => Some("rustc_codegen_mires.dll"),
        _ => None,
    }
}

/// Platform-appropriate codegen backend dylib filename for the current host OS.
#[must_use]
pub fn current_dylib_filename() -> Option<&'static str> {
    dylib_filename_for_os(env::consts::OS)
}

/// Parse the `channel = "..."` entry out of a `rust-toolchain.toml` document.
///
/// Ignores `#` comments, strips surrounding single or double quotes, and returns the first
/// non-empty channel value found.
#[must_use]
pub fn parse_toolchain_channel(toml: &str) -> Option<String> {
    for line in toml.lines() {
        let line = line.split('#').next().unwrap_or_default().trim();
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() == "channel" {
            let trimmed = value.trim().trim_matches('"').trim_matches('\'');
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

#[cfg(feature = "sysroot")]
mod sysroot {
    use std::fmt::Write as _;
    use std::fs::{self, File};
    use std::io;
    use std::path::{Path, PathBuf};

    use sha2::{Digest, Sha256};

    /// Compute the lowercase hexadecimal SHA-256 digest of `bytes`.
    #[must_use]
    pub fn sha256_bytes(bytes: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        format!("{:x}", hasher.finalize())
    }

    /// Compute the lowercase hexadecimal SHA-256 digest of a file on disk.
    ///
    /// # Errors
    ///
    /// Returns an error description if the file cannot be opened or read.
    pub fn sha256_file(path: &Path) -> Result<String, String> {
        let mut file = File::open(path)
            .map_err(|err| format!("failed to open `{}` for hashing: {err}", path.display()))?;
        let mut hasher = Sha256::new();
        io::copy(&mut file, &mut hasher)
            .map_err(|err| format!("failed to read `{}` for hashing: {err}", path.display()))?;
        Ok(format!("{:x}", hasher.finalize()))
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
        let entries = fs::read_dir(dir)
            .map_err(|err| format!("failed to read `{}`: {err}", dir.display()))?;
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
    pub fn patches_digest(dir: &Path) -> Result<String, String> {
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
    pub fn mires_crate_digest(sources_root: &Path, dir_name: &str) -> Result<String, String> {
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
}

#[cfg(feature = "sysroot")]
pub use sysroot::{
    collect_rs_files, collect_sorted_patches, mires_crate_digest, patches_digest, sha256_bytes,
    sha256_file,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_round_trips_and_aliases() {
        for (profile, name, arg, release) in [
            (Profile::Dev, "dev", "js-profile=dev", false),
            (
                Profile::ReleaseSpeed,
                "release-speed",
                "js-profile=release-speed",
                true,
            ),
            (
                Profile::ReleaseSize,
                "release-size",
                "js-profile=release-size",
                true,
            ),
        ] {
            assert_eq!(profile.as_str(), name);
            assert_eq!(profile.to_string(), name);
            assert_eq!(profile.backend_arg(), arg);
            assert_eq!(profile.is_release(), release);
            assert_eq!(profile.emit_args(), &[] as &[&str]);
            assert_eq!(Profile::parse(name), Some(profile));
        }
        assert_eq!(Profile::parse("release"), Some(Profile::ReleaseSpeed));
        assert_eq!(
            Profile::parse("release-balanced"),
            Some(Profile::ReleaseSpeed)
        );
        assert_eq!(Profile::parse("report"), None);
        assert_eq!(Profile::parse(""), None);
    }

    #[test]
    fn modules_runtime_discover_chunk_ext_and_panic_round_trip() {
        for (format, name, ext) in [
            (Modules::Esm, "esm", "mjs"),
            (Modules::Script, "script", "js"),
        ] {
            assert_eq!(format.as_str(), name);
            assert_eq!(format.to_string(), name);
            assert_eq!(format.extension(), ext);
            assert_eq!(Modules::parse(name), Some(format));
        }
        assert_eq!(Modules::parse("cjs"), None);

        assert_eq!(RuntimeMode::default(), RuntimeMode::External);
        for (mode, name) in [
            (RuntimeMode::External, "external"),
            (RuntimeMode::Inline, "inline"),
            (RuntimeMode::None, "none"),
        ] {
            assert_eq!(mode.as_str(), name);
            assert_eq!(mode.to_string(), name);
            assert_eq!(RuntimeMode::parse(name), Some(mode));
        }
        assert_eq!(RuntimeMode::parse("auto"), None);

        assert_eq!(DiscoverChunks::default(), DiscoverChunks::Auto);
        for (mode, name) in [
            (DiscoverChunks::Auto, "auto"),
            (DiscoverChunks::On, "on"),
            (DiscoverChunks::Off, "off"),
        ] {
            assert_eq!(mode.as_str(), name);
            assert_eq!(mode.to_string(), name);
            assert_eq!(DiscoverChunks::parse(name), Some(mode));
        }
        assert_eq!(DiscoverChunks::parse("maybe"), None);

        assert_eq!(ChunkExt::default(), ChunkExt::Js);
        for (ext, name, dts) in [
            (ChunkExt::Js, "js", "d.ts"),
            (ChunkExt::Mjs, "mjs", "d.mts"),
        ] {
            assert_eq!(ext.as_str(), name);
            assert_eq!(ext.js_ext(), name);
            assert_eq!(ext.dts_ext(), dts);
            assert_eq!(ext.to_string(), name);
            assert_eq!(ChunkExt::parse(name), Some(ext));
        }
        assert_eq!(ChunkExt::parse("cjs"), None);

        assert_eq!(PanicMode::default(), PanicMode::Unwind);
        assert_eq!(PanicMode::Unwind.as_str(), "unwind");
        assert_eq!(PanicMode::Unwind.to_string(), "unwind");
        assert_eq!(PanicMode::Unwind.target_name(), "mires32-unwind");
        assert_eq!(PanicMode::Unwind.env_value(), None);
        assert_eq!(PanicMode::Abort.as_str(), "abort");
        assert_eq!(PanicMode::Abort.to_string(), "abort");
        assert_eq!(PanicMode::Abort.target_name(), "wasm32-unknown-unknown");
        assert_eq!(PanicMode::Abort.env_value(), Some("abort"));
        assert_eq!(PanicMode::parse("unwind"), Some(PanicMode::Unwind));
        assert_eq!(PanicMode::parse("abort"), Some(PanicMode::Abort));
        assert_eq!(PanicMode::parse(""), None);
        assert_eq!(PanicMode::parse_env(None), Some(PanicMode::Unwind));
        assert_eq!(PanicMode::parse_env(Some("")), Some(PanicMode::Unwind));
        assert_eq!(
            PanicMode::parse_env(Some("unwind")),
            Some(PanicMode::Unwind)
        );
        assert_eq!(PanicMode::parse_env(Some("abort")), Some(PanicMode::Abort));
        assert_eq!(PanicMode::parse_env(Some("Unwind")), None);
    }

    #[test]
    fn normalized_emit_args_keeps_emit_keys_and_unknown_profiles() {
        assert_eq!(normalized_emit_args(&[]), "");
        for profile in [
            "dev",
            "release",
            "release-speed",
            "release-size",
            "release-balanced",
        ] {
            let args = vec![
                "js-minify=on".to_owned(),
                format!("js-profile={profile}"),
                "js-opt=on".to_owned(),
                "js-str=bytes".to_owned(),
                "js-modules=esm".to_owned(),
            ];
            assert_eq!(normalized_emit_args(&args), "", "{profile}");
            assert_eq!(
                normalized_emit_args_str(&format!("js-profile={profile} js-opt=on")),
                "",
                "{profile}"
            );
        }

        let overridden = vec![
            "js-names=mangled".to_owned(),
            "js-opt=on".to_owned(),
            "js-names=readable".to_owned(),
        ];
        assert_eq!(normalized_emit_args(&overridden), "js-names=readable");
        assert_eq!(
            normalized_emit_args_str("js-profile=release-speed js-names=mangled js-opt=on"),
            "js-names=mangled"
        );
        assert_eq!(
            normalized_emit_args_str("js-profile=unknown js-names=mangled"),
            "js-names=mangled js-profile=unknown"
        );
        assert_eq!(
            normalized_emit_args(&["js-profile=future".to_owned()]),
            "js-profile=future"
        );
    }

    #[test]
    fn cfg_ident_and_check_cfg_expr_validate_specs() {
        assert!(is_valid_cfg_ident("mires"));
        assert!(is_valid_cfg_ident("_private_1"));
        assert!(!is_valid_cfg_ident(""));
        assert!(!is_valid_cfg_ident("1abc"));
        assert!(!is_valid_cfg_ident("foo-bar"));

        assert_eq!(
            check_cfg_expr("topcoat_client").as_deref(),
            Some("cfg(topcoat_client)")
        );
        assert_eq!(
            check_cfg_expr(" mode = \"csr\" ").as_deref(),
            Some("cfg(mode,values(any()))")
        );
        assert_eq!(check_cfg_expr("123bad"), None);
        assert_eq!(check_cfg_expr("bad-key=\"v\""), None);
        assert_eq!(check_cfg_expr(""), None);
    }

    #[test]
    fn scrub_env_matches_cargo_rustc_and_mires_wrapper_vars() {
        for var in [
            "CARGO",
            "CARGO_HOME",
            "CARGO_ENCODED_RUSTFLAGS",
            "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS",
            "MIRES_WRAPPER_ACTIVE",
            "MIRES_WRAPPER_MODE",
            "MIRES_RUSTC_WRAPPER",
            "RUSTC",
            "RUSTC_WRAPPER",
            "RUSTC_WORKSPACE_WRAPPER",
            "RUSTUP_TOOLCHAIN",
            "RUSTFLAGS",
        ] {
            assert!(should_scrub_env_key(var), "expected `{var}` to be scrubbed");
        }
        for var in ["PATH", "HOME", "MIRES_ROOT", "MIRES_HOME", "JSC_PANIC"] {
            assert!(
                !should_scrub_env_key(var),
                "expected `{var}` NOT to be scrubbed"
            );
        }
    }

    #[test]
    fn dylib_filename_maps_supported_oses() {
        assert_eq!(
            dylib_filename_for_os("macos"),
            Some("librustc_codegen_mires.dylib")
        );
        assert_eq!(
            dylib_filename_for_os("linux"),
            Some("librustc_codegen_mires.so")
        );
        assert_eq!(
            dylib_filename_for_os("windows"),
            Some("rustc_codegen_mires.dll")
        );
        assert_eq!(dylib_filename_for_os("plan9"), None);
        assert_eq!(
            current_dylib_filename(),
            dylib_filename_for_os(env::consts::OS)
        );
    }

    #[test]
    fn parse_toolchain_channel_handles_comments_and_quotes() {
        let toml = "\
# channel = \"stable\"
[toolchain]
channel = \"nightly-2026-07-27\" # pinned
profile = \"minimal\"
";
        assert_eq!(
            parse_toolchain_channel(toml).as_deref(),
            Some("nightly-2026-07-27")
        );
        assert_eq!(
            parse_toolchain_channel("channel = 'nightly-2026-01-01'").as_deref(),
            Some("nightly-2026-01-01")
        );
        assert_eq!(parse_toolchain_channel(""), None);
        assert_eq!(parse_toolchain_channel("# channel = \"nightly\"\n"), None);
        assert_eq!(parse_toolchain_channel("channel = \"\"\n"), None);
    }

    #[cfg(feature = "sysroot")]
    #[test]
    fn sysroot_digests_are_deterministic_and_ignore_hidden_files() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = env::temp_dir().join(format!(
            "mires-config-sysroot-test-{}-{nanos}",
            std::process::id()
        ));
        let patches = root.join("patches");
        let crate_src = root.join("mires-std/src/nested");
        fs::create_dir_all(&patches).unwrap();
        fs::create_dir_all(&crate_src).unwrap();

        // Missing or empty patches directory hashes `none\n`.
        assert_eq!(
            patches_digest(&root.join("missing")).unwrap(),
            sha256_bytes(b"none\n")
        );
        assert_eq!(patches_digest(&patches).unwrap(), sha256_bytes(b"none\n"));

        fs::write(patches.join("02-b.patch"), b"patch-b\n").unwrap();
        fs::write(patches.join("01-a.patch"), b"patch-a\n").unwrap();
        fs::write(patches.join(".hidden.patch"), b"ignored\n").unwrap();
        fs::write(patches.join("README.md"), b"ignored\n").unwrap();

        let h_a = sha256_file(&patches.join("01-a.patch")).unwrap();
        let h_b = sha256_file(&patches.join("02-b.patch")).unwrap();
        assert_eq!(h_a, sha256_bytes(b"patch-a\n"));
        let expected_patches =
            sha256_bytes(format!("01-a.patch {h_a}\n02-b.patch {h_b}\n").as_bytes());
        assert_eq!(patches_digest(&patches).unwrap(), expected_patches);

        let manifest = root.join("mires-std/Cargo.toml");
        let lib_rs = root.join("mires-std/src/lib.rs");
        let mod_rs = crate_src.join("mod.rs");
        fs::write(&manifest, b"[package]\nname = \"std\"\n").unwrap();
        fs::write(&lib_rs, b"pub fn a() {}\n").unwrap();
        fs::write(&mod_rs, b"pub fn b() {}\n").unwrap();
        fs::write(crate_src.join("notes.txt"), b"ignored\n").unwrap();

        let expected_crate = sha256_bytes(
            format!(
                "Cargo.toml {}\nsrc/lib.rs {}\nsrc/nested/mod.rs {}\n",
                sha256_file(&manifest).unwrap(),
                sha256_file(&lib_rs).unwrap(),
                sha256_file(&mod_rs).unwrap(),
            )
            .as_bytes(),
        );
        assert_eq!(
            mires_crate_digest(&root, "mires-std").unwrap(),
            expected_crate
        );
        assert_eq!(
            mires_crate_digest(&root, "nonexistent").unwrap(),
            sha256_bytes(b"none\n")
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn config_enums_implement_serde_traits() {
        fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}

        assert_serde::<Profile>();
        assert_serde::<Modules>();
        assert_serde::<RuntimeMode>();
        assert_serde::<DiscoverChunks>();
        assert_serde::<ChunkExt>();
        assert_serde::<PanicMode>();
    }
}
