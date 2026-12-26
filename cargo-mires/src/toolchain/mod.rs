//! Managed Mires toolchain bundles, OS cache layout, installer (`setup`), and packager (`toolchain`).

mod manage;
mod setup;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use mires_config::{SafeRelPath, Sha256Hex};
use serde::{Deserialize, Serialize};

use crate::cli::SetupCliOptions;
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::sysroot::scrub_cargo_env;

pub use manage::{ensure_checkout_backend_built, run_toolchain_cmd};
pub use setup::run_setup_cmd;
use setup::setup_toolchain;

/// Default GitHub Releases base URL for downloading prebuilt Mires toolchains.
pub const DEFAULT_RELEASE_URL: &str = "https://github.com/GoldStrikeArch/mires/releases/download";

/// Fallback pinned Rust nightly channel matching the repository's `rust-toolchain.toml`.
pub const DEFAULT_PINNED_CHANNEL: &str = "nightly-2026-12-14";

/// Current `manifest.json` schema version.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Metadata stored in `manifest.json` at the root of an installed Mires toolchain bundle.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ToolchainManifest {
    pub schema: u32,
    pub version: String,
    pub channel: String,
    pub host: String,
    pub dylib: SafeRelPath,
    #[serde(alias = "jsc_link")]
    pub mires_link: SafeRelPath,
    pub dylib_sha256: Sha256Hex,
    pub target_spec: SafeRelPath,
    #[serde(default)]
    pub prebuilt_sysroots: BTreeMap<String, SafeRelPath>,
    #[serde(default)]
    pub has_sysroot_sources: bool,
}

/// Resolved source of a Mires compiler toolchain.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ToolchainSource {
    /// Local compiler git checkout containing `rust-toolchain.toml`, `patches/`, and `mires-std/`.
    SourceCheckout(PathBuf),
    /// Self-contained installed bundle containing `manifest.json` and prebuilt binaries/sysroots.
    InstalledBundle {
        root: PathBuf,
        manifest: ToolchainManifest,
    },
}

impl ToolchainSource {
    pub fn root(&self) -> &Path {
        match self {
            Self::SourceCheckout(path) | Self::InstalledBundle { root: path, .. } => path,
        }
    }
}

/// Platform-appropriate codegen backend dylib filename for the current host OS.
pub fn current_dylib_filename() -> &'static str {
    mires_config::current_dylib_filename().unwrap_or("librustc_codegen_mires.so")
}

/// Platform-appropriate codegen backend dylib filename for a given host target triple.
pub fn dylib_filename_for_host(host: &str) -> &'static str {
    let os = if host.contains("apple-darwin") {
        "macos"
    } else if host.contains("windows") {
        "windows"
    } else {
        "linux"
    };
    mires_config::dylib_filename_for_os(os).unwrap_or("librustc_codegen_mires.so")
}

/// Platform-appropriate `mires-link` executable filename for the current host OS.
pub const fn current_mires_link_filename() -> &'static str {
    if cfg!(target_os = "windows") {
        "mires-link.exe"
    } else {
        "mires-link"
    }
}

/// Platform-appropriate `mires-link` executable filename for a given host target triple.
pub fn mires_link_filename_for_host(host: &str) -> &'static str {
    if host.contains("windows") {
        "mires-link.exe"
    } else {
        "mires-link"
    }
}

/// Platform-appropriate `cargo-mires` executable filename for a given host target triple.
pub fn cargo_mires_filename_for_host(host: &str) -> &'static str {
    if host.contains("windows") {
        "cargo-mires.exe"
    } else {
        "cargo-mires"
    }
}

/// Best-effort Rust target triple for the current host machine.
pub fn current_host_triple() -> String {
    if let Some(known) = compile_time_host_triple() {
        return known.to_owned();
    }
    if let Ok(output) = Command::new("rustc").arg("-vV").output() {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            for line in stdout.lines() {
                if let Some(host) = line.strip_prefix("host:") {
                    let trimmed = host.trim();
                    if !trimmed.is_empty() {
                        return trimmed.to_owned();
                    }
                }
            }
        }
    }
    format!("{}-unknown-{}", env::consts::ARCH, env::consts::OS)
}

const fn compile_time_host_triple() -> Option<&'static str> {
    if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        Some("aarch64-apple-darwin")
    } else if cfg!(all(target_arch = "x86_64", target_os = "macos")) {
        Some("x86_64-apple-darwin")
    } else if cfg!(all(target_arch = "x86_64", target_os = "linux")) {
        Some("x86_64-unknown-linux-gnu")
    } else if cfg!(all(target_arch = "aarch64", target_os = "linux")) {
        Some("aarch64-unknown-linux-gnu")
    } else if cfg!(all(target_arch = "x86_64", target_os = "windows")) {
        Some("x86_64-pc-windows-msvc")
    } else if cfg!(all(target_arch = "aarch64", target_os = "windows")) {
        Some("aarch64-pc-windows-msvc")
    } else {
        None
    }
}

/// Determine the OS-appropriate Mires cache/home directory (`MIRES_HOME` override supported).
pub fn mires_home_dir() -> Result<PathBuf> {
    resolve_mires_home_from(
        env::var_os("MIRES_HOME").map(PathBuf::from),
        env::var_os("XDG_CACHE_HOME").map(PathBuf::from),
        env::var_os("HOME").map(PathBuf::from),
        env::var_os("LOCALAPPDATA").map(PathBuf::from),
        env::var_os("USERPROFILE").map(PathBuf::from),
        env::consts::OS,
    )
}

fn resolve_mires_home_from(
    mires_home: Option<PathBuf>,
    xdg_cache_home: Option<PathBuf>,
    home: Option<PathBuf>,
    local_app_data: Option<PathBuf>,
    user_profile: Option<PathBuf>,
    os: &str,
) -> Result<PathBuf> {
    if let Some(explicit) = mires_home.filter(|p| !p.as_os_str().is_empty()) {
        return Ok(explicit);
    }

    match os {
        "macos" => {
            if let Some(xdg) = xdg_cache_home.filter(|p| !p.as_os_str().is_empty()) {
                return Ok(xdg.join("mires"));
            }
            if let Some(h) = home.filter(|p| !p.as_os_str().is_empty()) {
                return Ok(h.join("Library").join("Caches").join("mires"));
            }
        }
        "windows" => {
            if let Some(local) = local_app_data.filter(|p| !p.as_os_str().is_empty()) {
                return Ok(local.join("mires"));
            }
            if let Some(profile) = user_profile.filter(|p| !p.as_os_str().is_empty()) {
                return Ok(profile.join(".cache").join("mires"));
            }
        }
        _ => {
            if let Some(xdg) = xdg_cache_home.filter(|p| !p.as_os_str().is_empty()) {
                return Ok(xdg.join("mires"));
            }
            if let Some(h) = home.filter(|p| !p.as_os_str().is_empty()) {
                return Ok(h.join(".cache").join("mires"));
            }
        }
    }

    Err(MiresError::Toolchain(
        "could not determine Mires cache directory; set `MIRES_HOME`".to_owned(),
    ))
}

/// Normalize a version string by stripping an optional leading `v`.
pub fn normalize_version(raw: &str) -> String {
    raw.trim()
        .strip_prefix('v')
        .unwrap_or(raw.trim())
        .to_owned()
}

/// Directory name under `<MIRES_HOME>/toolchains/` for a version (e.g. `v0.1.0`).
pub fn version_dir_name(version: &str) -> String {
    format!("v{}", normalize_version(version))
}

/// Active default toolchain version (`MIRES_TOOLCHAIN` env var or `CARGO_PKG_VERSION`).
pub fn default_toolchain_version() -> String {
    env::var("MIRES_TOOLCHAIN")
        .ok()
        .map(|s| normalize_version(&s))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_owned())
}

/// True if `dir` looks like a Mires compiler source checkout.
pub fn is_source_checkout(dir: &Path) -> bool {
    dir.join("rust-toolchain.toml").is_file()
        && dir.join("patches").is_dir()
        && dir.join("mires-std").is_dir()
}

/// Load and validate `manifest.json` inside an installed toolchain bundle directory.
pub fn load_bundle_manifest(bundle_dir: &Path) -> Result<ToolchainManifest> {
    let manifest_path = bundle_dir.join("manifest.json");
    let text = fs::read_to_string(&manifest_path)
        .map_err(|err| io_err(format!("failed to read `{}`", manifest_path.display()), err))?;
    let manifest: ToolchainManifest = serde_json::from_str(&text).map_err(|err| {
        MiresError::Toolchain(format!(
            "failed to parse `{}`: {err}",
            manifest_path.display()
        ))
    })?;
    if manifest.schema != MANIFEST_SCHEMA_VERSION {
        return Err(MiresError::Toolchain(format!(
            "unsupported toolchain manifest schema {} in `{}` (expected {})",
            manifest.schema,
            manifest_path.display(),
            MANIFEST_SCHEMA_VERSION
        )));
    }
    Ok(manifest)
}

/// Resolve the active Mires toolchain source following the documented precedence order:
/// 1. `--mires-root` / `MIRES_ROOT` (accepts source checkout OR installed bundle)
/// 2. Sibling source checkout relative to `current_exe()` (unless `MIRES_NO_DEV_FALLBACK=1`)
/// 3. Sibling installed bundle relative to `current_exe()`
/// 4. Managed cached bundle `<MIRES_HOME>/toolchains/v<version>/`
/// 5. Compile-time `CARGO_MANIFEST_DIR/..` checkout fallback (unless `MIRES_NO_DEV_FALLBACK=1`)
/// 6. Optional auto-install when `MIRES_AUTO_INSTALL=1`
pub fn resolve_toolchain_source(cli_override: Option<&Path>) -> Result<ToolchainSource> {
    let env_root = env::var_os("MIRES_ROOT")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let current_exe = env::current_exe().ok();
    let mires_home = mires_home_dir().ok();
    let version = default_toolchain_version();
    let allow_dev_fallback = env::var("MIRES_NO_DEV_FALLBACK").as_deref() != Ok("1");
    let auto_install = env::var("MIRES_AUTO_INSTALL").as_deref() == Ok("1");

    let resolved = resolve_toolchain_source_with(&ResolutionEnv {
        cli_override,
        env_root: env_root.as_deref(),
        current_exe: current_exe.as_deref(),
        mires_home: mires_home.as_deref(),
        version: &version,
        allow_dev_fallback,
    });

    match resolved {
        Ok(source) => Ok(source),
        Err(_err) if auto_install && cli_override.is_none() && env_root.is_none() => {
            eprintln!("cargo-mires: no toolchain found; auto-installing v{version}...");
            let installed_dir = setup_toolchain(&SetupCliOptions {
                version: Some(version),
                ..Default::default()
            })?;
            let manifest = load_bundle_manifest(&installed_dir)?;
            Ok(ToolchainSource::InstalledBundle {
                root: installed_dir,
                manifest,
            })
        }
        Err(err) => Err(err),
    }
}

struct ResolutionEnv<'a> {
    cli_override: Option<&'a Path>,
    env_root: Option<&'a Path>,
    current_exe: Option<&'a Path>,
    mires_home: Option<&'a Path>,
    version: &'a str,
    allow_dev_fallback: bool,
}

fn resolve_toolchain_source_with(env_ctx: &ResolutionEnv<'_>) -> Result<ToolchainSource> {
    // 1. Explicit `--mires-root` or `MIRES_ROOT`.
    if let Some(path) = env_ctx.cli_override {
        return validate_explicit_root(path, "--mires-root");
    }
    if let Some(path) = env_ctx.env_root {
        return validate_explicit_root(path, "MIRES_ROOT");
    }

    // 2. Sibling source checkout relative to `current_exe()` (for local compiler development).
    if env_ctx.allow_dev_fallback {
        if let Some(exe) = env_ctx.current_exe {
            let mut cursor = exe.parent();
            for _ in 0..4 {
                let Some(dir) = cursor else {
                    break;
                };
                if is_source_checkout(dir) {
                    return Ok(ToolchainSource::SourceCheckout(canonical_or_owned(dir)));
                }
                cursor = dir.parent();
            }
        }
    }

    // 3. Sibling installed bundle relative to `current_exe()` (`<exe_dir>` or `<exe_dir>/..`).
    if let Some(exe) = env_ctx.current_exe {
        if let Some(exe_dir) = exe.parent() {
            for candidate in [Some(exe_dir), exe_dir.parent()].into_iter().flatten() {
                if candidate.join("manifest.json").is_file() {
                    if let Ok(manifest) = load_bundle_manifest(candidate) {
                        return Ok(ToolchainSource::InstalledBundle {
                            root: canonical_or_owned(candidate),
                            manifest,
                        });
                    }
                }
            }
        }
    }

    // 4. Managed cached bundle at `<MIRES_HOME>/toolchains/v<version>/`.
    if let Some(home) = env_ctx.mires_home {
        let managed = home
            .join("toolchains")
            .join(version_dir_name(env_ctx.version));
        if managed.join("manifest.json").is_file() {
            let manifest = load_bundle_manifest(&managed)?;
            return Ok(ToolchainSource::InstalledBundle {
                root: canonical_or_owned(&managed),
                manifest,
            });
        }
    }

    // 5. Compile-time `CARGO_MANIFEST_DIR/..` checkout fallback (development only).
    if env_ctx.allow_dev_fallback {
        if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
            let candidate = Path::new(manifest_dir)
                .parent()
                .unwrap_or_else(|| Path::new(manifest_dir));
            if is_source_checkout(candidate) {
                return Ok(ToolchainSource::SourceCheckout(canonical_or_owned(
                    candidate,
                )));
            }
        }
    }

    let hint_dir = env_ctx.mires_home.map_or_else(
        || "<MIRES_HOME>/toolchains".to_owned(),
        |h| {
            h.join("toolchains")
                .join(version_dir_name(env_ctx.version))
                .display()
                .to_string()
        },
    );
    Err(MiresError::NoToolchain(format!(
        "no Mires toolchain found (checked `{hint_dir}`); \
         run `cargo mires setup` to install v{}, or pass `--mires-root <path>` / set `MIRES_ROOT`",
        normalize_version(env_ctx.version)
    )))
}

fn validate_explicit_root(path: &Path, source: &str) -> Result<ToolchainSource> {
    if path.join("manifest.json").is_file() {
        let manifest = load_bundle_manifest(path)?;
        return Ok(ToolchainSource::InstalledBundle {
            root: canonical_or_owned(path),
            manifest,
        });
    }
    if is_source_checkout(path) {
        return Ok(ToolchainSource::SourceCheckout(canonical_or_owned(path)));
    }
    Err(MiresError::Toolchain(format!(
        "`{}` (from {source}) is neither a valid Mires source checkout \
         (`rust-toolchain.toml`, `patches/`, `mires-std/`) nor an installed toolchain bundle \
         (`manifest.json`)",
        path.display()
    )))
}

/// Ensure `rustup` has the pinned nightly `channel` installed (and `rust-src` when `needs_rust_src`).
pub fn ensure_rustup_channel(channel: &str, needs_rust_src: bool, verbose: bool) -> Result<()> {
    let no_rustup = env::var("MIRES_NO_RUSTUP").as_deref() == Ok("1");

    if !rustc_channel_is_installed(channel) {
        if no_rustup {
            return Err(MiresError::Toolchain(format!(
                "Rust toolchain `{channel}` is not installed (and `MIRES_NO_RUSTUP=1` is set); \
                 run `rustup toolchain install {channel} --profile minimal`"
            )));
        }
        eprintln!("cargo-mires: installing Rust toolchain `{channel}` via rustup...");
        let mut cmd = Command::new("rustup");
        cmd.args([
            "toolchain",
            "install",
            channel,
            "--profile",
            "minimal",
            "--no-self-update",
        ])
        .stdout(if verbose {
            Stdio::inherit()
        } else {
            Stdio::null()
        })
        .stderr(Stdio::inherit());
        scrub_cargo_env(&mut cmd);

        let status = cmd.status().map_err(|err| {
            io_err(
                format!(
                    "failed to run `rustup` to install `{channel}` \
                     (install rustup from https://rustup.rs/)"
                ),
                err,
            )
        })?;
        if !status.success() {
            return Err(command_failed(
                "rustup",
                format!("toolchain install {channel} exited with {status}"),
            ));
        }
    }

    if needs_rust_src && !rust_src_is_installed(channel) {
        if no_rustup {
            return Err(MiresError::Toolchain(format!(
                "`rust-src` component for `{channel}` is not installed (`MIRES_NO_RUSTUP=1`); \
                 run `rustup component add rust-src --toolchain {channel}`"
            )));
        }
        eprintln!("cargo-mires: installing `rust-src` component for `{channel}`...");
        let mut cmd = Command::new("rustup");
        cmd.args(["component", "add", "rust-src", "--toolchain", channel])
            .stdout(if verbose {
                Stdio::inherit()
            } else {
                Stdio::null()
            })
            .stderr(Stdio::inherit());
        scrub_cargo_env(&mut cmd);

        let status = cmd
            .status()
            .map_err(|err| io_err("failed to run `rustup component add rust-src`", err))?;
        if !status.success() {
            return Err(command_failed(
                "rustup",
                format!("component add rust-src --toolchain {channel} exited with {status}"),
            ));
        }
    }

    Ok(())
}

/// Executable filename for `rustc` on the current host platform.
const fn current_rustc_filename() -> &'static str {
    if cfg!(windows) {
        "rustc.exe"
    } else {
        "rustc"
    }
}

/// Executable filename for `cargo` on the current host platform.
const fn current_cargo_filename() -> &'static str {
    if cfg!(windows) {
        "cargo.exe"
    } else {
        "cargo"
    }
}

fn rustup_home_dir() -> Option<PathBuf> {
    resolve_rustup_home_from(
        env::var_os("RUSTUP_HOME").map(PathBuf::from),
        env::var_os("HOME").map(PathBuf::from),
        env::var_os("USERPROFILE").map(PathBuf::from),
        env::consts::OS,
    )
}

fn resolve_rustup_home_from(
    rustup_home: Option<PathBuf>,
    home: Option<PathBuf>,
    user_profile: Option<PathBuf>,
    os: &str,
) -> Option<PathBuf> {
    if let Some(explicit) = rustup_home.filter(|p| !p.as_os_str().is_empty()) {
        return Some(explicit);
    }
    if os == "windows" {
        if let Some(profile) = user_profile.filter(|p| !p.as_os_str().is_empty()) {
            return Some(profile.join(".rustup"));
        }
    }
    home.filter(|p| !p.as_os_str().is_empty())
        .map(|h| h.join(".rustup"))
}

fn looks_like_host_triple(suffix: &str) -> bool {
    let mut parts = suffix.split('-');
    let Some(arch) = parts.next() else {
        return false;
    };
    let Some(vendor) = parts.next() else {
        return false;
    };
    let Some(os) = parts.next() else {
        return false;
    };
    // Reject date suffixes like `2026-12-14-aarch64-apple-darwin` when searching for `nightly`.
    arch.starts_with(|c: char| c.is_ascii_alphabetic())
        && !vendor.is_empty()
        && !os.is_empty()
        && parts.all(|p| !p.is_empty())
}

pub(crate) fn locate_rustup_toolchain_dir(channel: &str) -> Option<PathBuf> {
    let toolchains_dir = rustup_home_dir()?.join("toolchains");
    locate_rustup_toolchain_dir_in(
        &toolchains_dir,
        channel,
        compile_time_host_triple(),
        current_rustc_filename(),
    )
}

pub(crate) fn locate_rustup_rustc_bin(channel: &str) -> Option<PathBuf> {
    let dir = locate_rustup_toolchain_dir(channel)?;
    let rustc = dir.join("bin").join(current_rustc_filename());
    fs::metadata(&rustc)
        .is_ok_and(|m| m.is_file())
        .then_some(rustc)
}

/// Build a `cargo` [`Command`] for `channel`, invoking `<toolchain_dir>/bin/cargo` directly
/// when resolvable (skipping the `rustup` proxy) and falling back cleanly to `cargo +<channel>`.
pub(crate) fn cargo_command_for_channel(channel: &str) -> Command {
    cargo_command_for_channel_in(
        locate_rustup_toolchain_dir(channel).as_deref(),
        channel,
        env::var_os("RUSTC").is_some(),
    )
}

pub(super) fn cargo_command_for_channel_in(
    toolchain_dir: Option<&Path>,
    channel: &str,
    rustc_env_already_set: bool,
) -> Command {
    if let Some(tc_dir) = toolchain_dir {
        let cargo_bin = tc_dir.join("bin").join(current_cargo_filename());
        let rustc_bin = tc_dir.join("bin").join(current_rustc_filename());
        if fs::metadata(&cargo_bin).is_ok_and(|m| m.is_file())
            && fs::metadata(&rustc_bin).is_ok_and(|m| m.is_file())
        {
            let mut cmd = Command::new(cargo_bin);
            if let Some(tc_name) = tc_dir.file_name() {
                cmd.env("RUSTUP_TOOLCHAIN", tc_name);
            } else {
                cmd.env_remove("RUSTUP_TOOLCHAIN");
            }
            if !rustc_env_already_set {
                cmd.env("RUSTC", rustc_bin);
            }
            return cmd;
        }
    }
    let mut cmd = Command::new("cargo");
    cmd.arg(format!("+{channel}"))
        .env_remove("RUSTUP_TOOLCHAIN");
    cmd
}

fn rustup_default_host_triple(toolchains_dir: &Path) -> Option<String> {
    let settings = fs::read_to_string(toolchains_dir.parent()?.join("settings.toml")).ok()?;
    for line in settings.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("default_host_triple") {
            let rest = rest.trim_start();
            if let Some(val) = rest.strip_prefix('=') {
                let val = val.trim().trim_matches('"').trim_matches('\'');
                if !val.is_empty() && looks_like_host_triple(val) {
                    return Some(val.to_owned());
                }
            }
        }
    }
    None
}

fn locate_rustup_toolchain_dir_in(
    toolchains_dir: &Path,
    channel: &str,
    host_triple: Option<&str>,
    rustc_filename: &str,
) -> Option<PathBuf> {
    if channel.is_empty()
        || channel == "."
        || channel == ".."
        || channel.contains('/')
        || channel.contains('\\')
    {
        return None;
    }

    let has_rustc =
        |dir: &Path| fs::metadata(dir.join("bin").join(rustc_filename)).is_ok_and(|m| m.is_file());

    // Prefer rustup's configured `default_host_triple` over the compile-time host triple so
    // dual-host setups (e.g. Rosetta or gnu+musl) match `rustc +{channel}` cleanly.
    let configured_host = rustup_default_host_triple(toolchains_dir);
    let effective_host = configured_host.as_deref().or(host_triple);

    let exact = toolchains_dir.join(channel);
    if has_rustc(&exact) {
        return Some(exact);
    }

    let entries = fs::read_dir(toolchains_dir).ok()?;
    let prefix = format!("{channel}-");
    let mut matches: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if let Some(suffix) = name_str.strip_prefix(&prefix) {
            if looks_like_host_triple(suffix) {
                let path = entry.path();
                if has_rustc(&path) {
                    matches.push((suffix.to_owned(), path));
                }
            }
        }
    }
    if let Some(host) = effective_host {
        if let Some((_, path)) = matches.iter().find(|(suffix, _)| suffix == host) {
            // If rustup's `settings.toml` did not pin a default host and multiple host triples are
            // installed for the exact same channel, fail closed to `rustc +{channel}`.
            if configured_host.is_some() || matches.len() == 1 {
                return Some(path.clone());
            }
            return None;
        }
    }
    if matches.len() == 1 {
        return matches.into_iter().next().map(|(_, p)| p);
    }
    None
}

pub(crate) fn rustc_channel_is_installed(channel: &str) -> bool {
    if locate_rustup_rustc_bin(channel).is_some() {
        return true;
    }
    let mut cmd = Command::new("rustc");
    cmd.arg(format!("+{channel}"))
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    scrub_cargo_env(&mut cmd);
    cmd.env("RUSTUP_AUTO_INSTALL", "0");
    cmd.status().is_ok_and(|s| s.success())
}

fn rust_src_is_installed(channel: &str) -> bool {
    if let Some(tc_dir) = locate_rustup_toolchain_dir(channel) {
        if tc_dir
            .join("lib")
            .join("rustlib")
            .join("src")
            .join("rust")
            .join("library")
            .join("core")
            .is_dir()
        {
            return true;
        }
    }
    let mut cmd = Command::new("rustc");
    cmd.arg(format!("+{channel}"))
        .args(["--print", "sysroot"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    scrub_cargo_env(&mut cmd);
    cmd.env("RUSTUP_AUTO_INSTALL", "0");
    let Ok(output) = cmd.output() else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    let sysroot = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
    sysroot
        .join("lib")
        .join("rustlib")
        .join("src")
        .join("rust")
        .join("library")
        .join("core")
        .is_dir()
}

/// Parse a `SHA256SUMS` or `.sha256` file and return the validated [`Sha256Hex`] matching `filename`.
pub fn parse_sha256sums(content: &str, filename: &str) -> Option<Sha256Hex> {
    let mut bare_single: Option<Sha256Hex> = None;
    let mut non_empty_lines = 0usize;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        non_empty_lines += 1;

        let mut parts = line.splitn(2, char::is_whitespace);
        let hex = parts.next()?.trim();
        let Ok(parsed) = Sha256Hex::parse_normalized(hex) else {
            continue;
        };
        match parts.next().map(str::trim) {
            Some(rest) if !rest.is_empty() => {
                let candidate = rest.trim_start_matches('*');
                let base = candidate.rsplit('/').next().unwrap_or(candidate);
                if candidate == filename || base == filename {
                    return Some(parsed);
                }
            }
            _ => {
                bare_single = Some(parsed);
            }
        }
    }

    if non_empty_lines == 1 {
        return bare_single;
    }
    None
}

pub(super) fn canonical_or_owned(path: &Path) -> PathBuf {
    crate::util::canonicalize_clean(path)
}
