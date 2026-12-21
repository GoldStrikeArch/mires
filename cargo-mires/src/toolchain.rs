//! Managed Mires toolchain bundles, OS cache layout, installer (`setup`), and packager (`toolchain`).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use mires_config::{PanicTarget, SafeRelPath, Sha256Hex};
use serde::{Deserialize, Serialize};

use crate::archive;
use crate::cli::{
    CleanScope, PanicFmt, PanicMode, Profile, SetupCliOptions, SetupSource, ToolchainCleanOptions,
    ToolchainCliCommand, ToolchainPackageOptions, ToolchainPathOptions,
};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::sysroot::{read_pinned_channel, scrub_cargo_env, sha256_file};
use crate::sysroot_build::{self, SysrootBuildRequest};
use crate::util::TempDirGuard;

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

pub(crate) fn rustc_channel_is_installed(channel: &str) -> bool {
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
    sysroot.join("lib/rustlib/src/rust/library/core").is_dir()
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

/// Unverified toolchain staging directory owned by an RAII [`TempDirGuard`].
///
/// Dropping a [`StagedDir`] before installing automatically removes the staging directory.
pub struct StagedDir {
    guard: TempDirGuard,
}

/// Move-consumed proof that a staged toolchain bundle passed manifest, binary, and SHA-256
/// verification and is safe to atomically install into its final location.
pub struct VerifiedBundle {
    guard: TempDirGuard,
    manifest: ToolchainManifest,
}

impl StagedDir {
    /// Extract `archive_path` into a fresh RAII-guarded staging directory under `parent`.
    pub fn extract_archive(parent: &Path, prefix: &str, archive_path: &Path) -> Result<Self> {
        let guard = TempDirGuard::create_unique(parent, prefix)?;
        archive::extract_tar_gz(archive_path, guard.path())?;
        Ok(Self { guard })
    }

    /// Verify the staged bundle's `manifest.json`, binaries, target spec, and backend dylib
    /// SHA-256 digest, advancing to a [`VerifiedBundle`].
    pub fn verify(self) -> Result<VerifiedBundle> {
        let manifest = verify_staged_bundle(self.guard.path())?;
        Ok(VerifiedBundle {
            guard: self.guard,
            manifest,
        })
    }
}

impl VerifiedBundle {
    /// Borrow the verified bundle manifest.
    #[must_use]
    pub fn manifest(&self) -> &ToolchainManifest {
        &self.manifest
    }

    /// Atomically install the verified bundle into `final_dir`, disarming RAII staging cleanup
    /// only after the rename succeeds.
    pub fn install_into(self, final_dir: &Path) -> Result<PathBuf> {
        atomic_swap_dir(self.guard.path(), final_dir)?;
        let _ = self.guard.defuse();
        Ok(final_dir.to_path_buf())
    }
}

/// Execute `cargo mires setup`.
pub fn run_setup_cmd(opts: &SetupCliOptions) -> Result<()> {
    let installed_dir = setup_toolchain(opts)?;
    let manifest = load_bundle_manifest(&installed_dir)?;
    println!("Installed Mires toolchain v{}", manifest.version);
    println!("  path:    {}", installed_dir.display());
    println!("  host:    {}", manifest.host);
    println!("  channel: {}", manifest.channel);
    if !manifest.prebuilt_sysroots.is_empty() {
        let profiles: Vec<&str> = manifest
            .prebuilt_sysroots
            .keys()
            .map(String::as_str)
            .collect();
        println!("  sysroots: {}", profiles.join(", "));
    }
    Ok(())
}

/// Install a Mires toolchain bundle into `<MIRES_HOME>/toolchains/v<version>/`.
pub fn setup_toolchain(opts: &SetupCliOptions) -> Result<PathBuf> {
    let home = mires_home_dir()?;
    setup_toolchain_into(opts, &home)
}

/// Install a Mires toolchain bundle into an explicit `mires_home` cache root.
pub fn setup_toolchain_into(opts: &SetupCliOptions, mires_home: &Path) -> Result<PathBuf> {
    let requested_version = opts
        .version
        .as_deref()
        .map(normalize_version)
        .unwrap_or_else(default_toolchain_version);
    let toolchains_dir = mires_home.join("toolchains");
    let default_target_dir = toolchains_dir.join(version_dir_name(&requested_version));

    if matches!(opts.source, SetupSource::Download { .. })
        && !opts.force
        && default_target_dir.join("manifest.json").is_file()
    {
        let manifest = load_bundle_manifest(&default_target_dir)?;
        if !opts.no_rustup {
            ensure_rustup_channel(&manifest.channel, false, opts.verbose)?;
        }
        if opts.verbose {
            eprintln!(
                "cargo-mires: toolchain v{} already installed at {} (pass `--force` to reinstall)",
                manifest.version,
                default_target_dir.display()
            );
        }
        return Ok(default_target_dir);
    }

    let tmp_guard = TempDirGuard::create_unique(&mires_home.join("tmp"), "setup")?;

    let archive_path = match &opts.source {
        SetupSource::LocalArchive(local_archive) => {
            prepare_local_archive(local_archive, opts.sha256.as_ref())?
        }
        SetupSource::Download { url } => download_verified_archive(
            url.as_deref(),
            opts.sha256.as_ref(),
            opts.verbose,
            &requested_version,
            tmp_guard.path(),
        )?,
    };

    let staged = StagedDir::extract_archive(
        &toolchains_dir,
        &format!(".staging-v{requested_version}"),
        &archive_path,
    )?;
    let verified = staged.verify()?;

    let final_version = if opts.version.is_some() {
        requested_version
    } else {
        normalize_version(&verified.manifest().version)
    };
    let channel = verified.manifest().channel.clone();
    let final_dir = toolchains_dir.join(version_dir_name(&final_version));
    let installed_dir = verified.install_into(&final_dir)?;

    if !opts.no_rustup {
        ensure_rustup_channel(&channel, false, opts.verbose)?;
    }

    Ok(installed_dir)
}

fn prepare_local_archive(
    archive_path: &Path,
    explicit_sha256: Option<&Sha256Hex>,
) -> Result<PathBuf> {
    if !archive_path.is_file() {
        return Err(MiresError::Toolchain(format!(
            "archive `{}` does not exist",
            archive_path.display()
        )));
    }

    let expected = if let Some(sha) = explicit_sha256 {
        Some(sha.clone())
    } else {
        let sibling_sha = append_suffix(archive_path, ".sha256");
        if sibling_sha.is_file() {
            let content = fs::read_to_string(&sibling_sha).map_err(|err| {
                io_err(format!("failed to read `{}`", sibling_sha.display()), err)
            })?;
            let archive_name = archive_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            parse_sha256sums(&content, archive_name)
        } else {
            None
        }
    };

    if let Some(expected_sha) = expected {
        verify_archive_sha256(archive_path, &expected_sha)?;
    }

    Ok(archive_path.to_path_buf())
}

fn download_verified_archive(
    url_override: Option<&str>,
    explicit_sha256: Option<&Sha256Hex>,
    verbose: bool,
    version: &str,
    tmp_dir: &Path,
) -> Result<PathBuf> {
    let host = current_host_triple();
    let archive_name = format!("mires-toolchain-v{version}-{host}.tar.gz");
    let base_url = url_override
        .map(str::to_owned)
        .or_else(|| env::var("MIRES_RELEASE_URL").ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| DEFAULT_RELEASE_URL.to_owned());
    let base_trimmed = base_url.trim_end_matches('/');
    let tag_suffix = format!("/v{version}");
    let tag_url = if base_trimmed.ends_with(&tag_suffix) {
        base_trimmed.to_owned()
    } else {
        format!("{base_trimmed}{tag_suffix}")
    };
    let archive_url = format!("{tag_url}/{archive_name}");

    let expected_sha = if let Some(explicit) = explicit_sha256 {
        explicit.clone()
    } else {
        let sums_path = tmp_dir.join("SHA256SUMS");
        let sums_url = format!("{tag_url}/SHA256SUMS");
        let sums_downloaded = run_curl_download(&sums_url, &sums_path, verbose);
        let sums_text = match sums_downloaded {
            Ok(()) => fs::read_to_string(&sums_path)
                .map_err(|err| io_err("failed to read downloaded `SHA256SUMS`", err))?,
            Err(primary_err) => {
                let single_url = format!("{archive_url}.sha256");
                run_curl_download(&single_url, &sums_path, verbose).map_err(|_| {
                    MiresError::Toolchain(format!(
                        "failed to download checksums from `{sums_url}` ({primary_err}); \
                         pass `--sha256 <hex>` or `--from-archive <path>`"
                    ))
                })?;
                fs::read_to_string(&sums_path)
                    .map_err(|err| io_err("failed to read downloaded `.sha256`", err))?
            }
        };
        parse_sha256sums(&sums_text, &archive_name).ok_or_else(|| {
            MiresError::Toolchain(format!(
                "checksum for `{archive_name}` not found in downloaded `SHA256SUMS`"
            ))
        })?
    };

    let archive_path = tmp_dir.join(&archive_name);
    eprintln!("cargo-mires: downloading {archive_url}...");
    run_curl_download(&archive_url, &archive_path, verbose)?;
    verify_archive_sha256(&archive_path, &expected_sha)?;
    Ok(archive_path)
}

fn resolve_proxy_for_url(
    url: &str,
    https_proxy: Option<&str>,
    http_proxy: Option<&str>,
    cargo_http_proxy: Option<&str>,
) -> Option<String> {
    let pick = |val: Option<&str>| {
        val.map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    if url.starts_with("https://") {
        pick(https_proxy).or_else(|| pick(cargo_http_proxy))
    } else if url.starts_with("http://") {
        pick(http_proxy).or_else(|| pick(cargo_http_proxy))
    } else {
        None
    }
}

fn env_non_empty(keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|k| env::var(k).ok().filter(|v| !v.trim().is_empty()))
}

fn run_curl_download(url: &str, dest: &Path, verbose: bool) -> Result<()> {
    let https_proxy = env_non_empty(&["HTTPS_PROXY", "https_proxy"]);
    let http_proxy = env_non_empty(&["HTTP_PROXY", "http_proxy"]);
    let cargo_http_proxy = env_non_empty(&["CARGO_HTTP_PROXY"]);
    let proxy = resolve_proxy_for_url(
        url,
        https_proxy.as_deref(),
        http_proxy.as_deref(),
        cargo_http_proxy.as_deref(),
    );

    let mut cmd = Command::new("curl");
    cmd.args(["-f", "-s", "-S", "-L"]);
    if let Some(proxy_url) = proxy {
        cmd.arg("--proxy").arg(proxy_url);
    }
    cmd.arg("-o")
        .arg(dest)
        .arg(url)
        .stdout(Stdio::null())
        .stderr(if verbose {
            Stdio::inherit()
        } else {
            Stdio::piped()
        });
    let output = cmd.output().map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            MiresError::Toolchain(format!(
                "`curl` was not found in PATH (required to download `{url}`); \
                 install `curl` or download the toolchain archive manually and run \
                 `cargo mires setup --from-archive <path>`"
            ))
        } else {
            io_err(format!("failed to invoke `curl` to download `{url}`"), err)
        }
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(command_failed(
            "curl",
            if stderr.is_empty() {
                format!("exited with {} downloading `{url}`", output.status)
            } else {
                format!("downloading `{url}`: {stderr}")
            },
        ));
    }
    Ok(())
}

fn verify_archive_sha256(archive_path: &Path, expected: &Sha256Hex) -> Result<()> {
    let actual = sha256_file(archive_path)?;
    if actual != *expected {
        return Err(MiresError::Toolchain(format!(
            "SHA-256 mismatch for `{}`: expected `{expected}`, got `{actual}`",
            archive_path.display()
        )));
    }
    Ok(())
}

fn verify_staged_bundle(staging_dir: &Path) -> Result<ToolchainManifest> {
    let manifest = load_bundle_manifest(staging_dir)?;
    let dylib_path = manifest.dylib.join_onto(staging_dir);
    if !dylib_path.is_file() {
        return Err(MiresError::Toolchain(format!(
            "toolchain bundle is missing backend dylib `{}`",
            manifest.dylib
        )));
    }
    let actual_dylib_sha = sha256_file(&dylib_path)?;
    if actual_dylib_sha != manifest.dylib_sha256 {
        return Err(MiresError::Toolchain(format!(
            "backend dylib SHA-256 mismatch in bundle: manifest says `{}`, actual `{actual_dylib_sha}`",
            manifest.dylib_sha256
        )));
    }

    let mires_link_path = manifest.mires_link.join_onto(staging_dir);
    if !mires_link_path.is_file() {
        return Err(MiresError::Toolchain(format!(
            "toolchain bundle is missing linker `{}`",
            manifest.mires_link
        )));
    }

    let target_spec_path = manifest.target_spec.join_onto(staging_dir);
    if !target_spec_path.is_file() {
        return Err(MiresError::Toolchain(format!(
            "toolchain bundle is missing target spec `{}`",
            manifest.target_spec
        )));
    }

    ensure_executable(&dylib_path)?;
    ensure_executable(&mires_link_path)?;
    Ok(manifest)
}

#[cfg(unix)]
fn ensure_executable(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let meta = fs::metadata(path)
        .map_err(|err| io_err(format!("failed to stat `{}`", path.display()), err))?;
    let mode = meta.permissions().mode();
    if mode & 0o111 == 0 {
        fs::set_permissions(path, fs::Permissions::from_mode((mode & 0o777) | 0o755))
            .map_err(|err| io_err(format!("failed to chmod `{}`", path.display()), err))?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn ensure_executable(_path: &Path) -> Result<()> {
    Ok(())
}

fn atomic_swap_dir(staging_dir: &Path, final_dir: &Path) -> Result<()> {
    let mut backup: Option<PathBuf> = None;
    if final_dir.exists() {
        let parent = final_dir.parent().ok_or_else(|| {
            MiresError::Toolchain(format!("invalid destination `{}`", final_dir.display()))
        })?;
        let name = final_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("toolchain");
        let old = parent.join(format!(".old-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&old);
        fs::rename(final_dir, &old).map_err(|err| {
            io_err(
                format!(
                    "failed to replace existing toolchain `{}`",
                    final_dir.display()
                ),
                err,
            )
        })?;
        backup = Some(old);
    }

    if let Err(err) = fs::rename(staging_dir, final_dir) {
        if let Some(old) = backup {
            let _ = fs::rename(old, final_dir);
        }
        return Err(io_err(
            format!(
                "failed to move staged toolchain into `{}`",
                final_dir.display()
            ),
            err,
        ));
    }

    if let Some(old) = backup {
        let _ = fs::remove_dir_all(old);
    }
    Ok(())
}

/// Dispatch `cargo mires toolchain <list|path|clean|package>`.
pub fn run_toolchain_cmd(cmd: &ToolchainCliCommand) -> Result<()> {
    match cmd {
        ToolchainCliCommand::List => {
            let home = mires_home_dir()?;
            let output = format_toolchain_list(&home, &default_toolchain_version())?;
            print!("{output}");
            Ok(())
        }
        ToolchainCliCommand::Path(opts) => run_toolchain_path(opts),
        ToolchainCliCommand::Clean(opts) => {
            let home = mires_home_dir()?;
            let removed = clean_toolchains_in(&home, opts)?;
            if removed.is_empty() {
                if matches!(opts.scope, CleanScope::TempOnly) {
                    println!(
                        "No temporary files to clean. Pass `--all` or `--version <v>` to remove installed toolchains."
                    );
                } else {
                    println!("Nothing to clean.");
                }
            } else {
                for path in removed {
                    println!("Removed {}", path.display());
                }
            }
            Ok(())
        }
        ToolchainCliCommand::Package(opts) => {
            let archive_path = package_toolchain(opts)?;
            let sha = sha256_file(&archive_path)?;
            let size = fs::metadata(&archive_path).map(|m| m.len()).unwrap_or(0);
            println!("Packaged Mires toolchain:");
            println!("  archive: {}", archive_path.display());
            println!("  size:    {size} bytes");
            println!("  sha256:  {sha}");
            Ok(())
        }
    }
}

fn run_toolchain_path(opts: &ToolchainPathOptions) -> Result<()> {
    let source = resolve_toolchain_source(opts.mires_root.as_deref())?;
    println!("{}", source.root().display());
    Ok(())
}

/// Format installed toolchains under `<mires_home>/toolchains/` for `toolchain list`.
pub fn format_toolchain_list(mires_home: &Path, active_version: &str) -> Result<String> {
    let toolchains_dir = mires_home.join("toolchains");
    if !toolchains_dir.is_dir() {
        return Ok(format!(
            "No managed Mires toolchains installed under `{}`.\nRun `cargo mires setup` to install one.\n",
            toolchains_dir.display()
        ));
    }

    let mut dirs: Vec<PathBuf> = fs::read_dir(&toolchains_dir)
        .map_err(|err| {
            io_err(
                format!("failed to read `{}`", toolchains_dir.display()),
                err,
            )
        })?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| !n.starts_with('.'))
        })
        .collect();
    dirs.sort();

    if dirs.is_empty() {
        return Ok(format!(
            "No managed Mires toolchains installed under `{}`.\nRun `cargo mires setup` to install one.\n",
            toolchains_dir.display()
        ));
    }

    let active_dir_name = version_dir_name(active_version);
    let mut out = String::new();
    for dir in dirs {
        let name = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("<unknown>");
        let marker = if name == active_dir_name { " *" } else { "" };
        match load_bundle_manifest(&dir) {
            Ok(manifest) => {
                let sysroots: Vec<&str> = manifest
                    .prebuilt_sysroots
                    .keys()
                    .map(String::as_str)
                    .collect();
                let sysroot_summary = if sysroots.is_empty() {
                    "none".to_owned()
                } else {
                    sysroots.join(", ")
                };
                out.push_str(&format!(
                    "{name}{marker}  channel={}  host={}  sysroots=[{}]  {}\n",
                    manifest.channel,
                    manifest.host,
                    sysroot_summary,
                    dir.display()
                ));
            }
            Err(_) => {
                out.push_str(&format!(
                    "{name}  (corrupted/incomplete)  {}\n",
                    dir.display()
                ));
            }
        }
    }
    Ok(out)
}

/// Remove cached toolchains / staging artifacts under `mires_home`.
pub fn clean_toolchains_in(
    mires_home: &Path,
    opts: &ToolchainCleanOptions,
) -> Result<Vec<PathBuf>> {
    let mut removed = Vec::new();
    let toolchains_dir = mires_home.join("toolchains");

    match &opts.scope {
        CleanScope::Version(version) => {
            let target = toolchains_dir.join(version_dir_name(version));
            if !target.exists() {
                return Err(MiresError::Toolchain(format!(
                    "toolchain `{}` is not installed under `{}`",
                    version_dir_name(version),
                    toolchains_dir.display()
                )));
            }
            fs::remove_dir_all(&target)
                .map_err(|err| io_err(format!("failed to remove `{}`", target.display()), err))?;
            removed.push(target);
        }
        CleanScope::All => {
            if toolchains_dir.is_dir() {
                for entry in fs::read_dir(&toolchains_dir)
                    .map_err(|err| {
                        io_err(
                            format!("failed to read `{}`", toolchains_dir.display()),
                            err,
                        )
                    })?
                    .flatten()
                {
                    let path = entry.path();
                    remove_path_recursive(&path)?;
                    removed.push(path);
                }
            }
            let tmp_dir = mires_home.join("tmp");
            if tmp_dir.is_dir() {
                fs::remove_dir_all(&tmp_dir).map_err(|err| {
                    io_err(format!("failed to remove `{}`", tmp_dir.display()), err)
                })?;
                removed.push(tmp_dir);
            }
        }
        CleanScope::TempOnly => {
            // Default safe cleanup: remove temporary download/staging dirs only.
            let tmp_dir = mires_home.join("tmp");
            if tmp_dir.is_dir() {
                fs::remove_dir_all(&tmp_dir).map_err(|err| {
                    io_err(format!("failed to remove `{}`", tmp_dir.display()), err)
                })?;
                removed.push(tmp_dir);
            }
            if toolchains_dir.is_dir() {
                for entry in fs::read_dir(&toolchains_dir)
                    .map_err(|err| {
                        io_err(
                            format!("failed to read `{}`", toolchains_dir.display()),
                            err,
                        )
                    })?
                    .flatten()
                {
                    let name = entry.file_name();
                    if name
                        .to_str()
                        .is_some_and(|n| n.starts_with(".staging-") || n.starts_with(".old-"))
                    {
                        let path = entry.path();
                        remove_path_recursive(&path)?;
                        removed.push(path);
                    }
                }
            }
        }
    }
    Ok(removed)
}

/// Package a Mires source checkout into a self-contained `.tar.gz` bundle + `.sha256` file.
pub fn package_toolchain(opts: &ToolchainPackageOptions) -> Result<PathBuf> {
    let source = resolve_toolchain_source(opts.mires_root.as_deref())?;
    let ToolchainSource::SourceCheckout(checkout_root) = source else {
        return Err(MiresError::Toolchain(format!(
            "`{}` is already an installed bundle; `toolchain package` requires a Mires source checkout",
            source.root().display()
        )));
    };

    let version = opts
        .version
        .as_deref()
        .map(normalize_version)
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_owned());
    let host = opts.host.clone().unwrap_or_else(current_host_triple);
    let channel = read_pinned_channel(&checkout_root);

    ensure_rustup_channel(&channel, false, opts.verbose)?;

    let (dylib_src, mires_link_src) =
        ensure_checkout_backend_built(&checkout_root, &channel, opts.verbose)?;

    let dylib_name = dylib_filename_for_host(&host);
    let mires_link_name = mires_link_filename_for_host(&host);
    let target_spec_src = checkout_root.join("targets").join("mires32-unwind.json");
    if !target_spec_src.is_file() {
        return Err(MiresError::Toolchain(format!(
            "missing target spec `{}`",
            target_spec_src.display()
        )));
    }

    let raw_stage_parent = opts
        .out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(env::temp_dir);
    let stage_parent = if raw_stage_parent.is_absolute() {
        raw_stage_parent
    } else {
        env::current_dir()
            .map_err(|err| io_err("failed to determine current directory", err))?
            .join(raw_stage_parent)
    };
    let stage_guard = TempDirGuard::create_unique(&stage_parent, ".mires-package-stage")?;
    let stage_dir = stage_guard.path();

    let bin_dir = stage_dir.join("bin");
    let targets_dir = stage_dir.join("targets");
    fs::create_dir_all(&bin_dir)
        .map_err(|err| io_err(format!("failed to create `{}`", bin_dir.display()), err))?;
    fs::create_dir_all(&targets_dir)
        .map_err(|err| io_err(format!("failed to create `{}`", targets_dir.display()), err))?;

    let staged_dylib = bin_dir.join(dylib_name);
    let staged_mires_link = bin_dir.join(mires_link_name);
    copy_with_permissions(&dylib_src, &staged_dylib)?;
    copy_with_permissions(&mires_link_src, &staged_mires_link)?;

    if cfg!(target_os = "macos") && host.contains("apple-darwin") {
        fixup_macos_dylib_id(&staged_dylib)?;
    }

    // Hash after any macOS install-name fixup so packaged sysroots embed the exact
    // `js-producer` digest of the distributed dylib.
    let final_dylib_sha = sha256_file(&staged_dylib)?;

    if opts.include_cli {
        let cli_name = cargo_mires_filename_for_host(&host);
        let release_cli = checkout_root.join("target").join("release").join(cli_name);
        let cli_src = if release_cli.is_file() {
            release_cli
        } else {
            env::current_exe().map_err(|err| {
                io_err(
                    "failed to locate `cargo-mires` binary for `--include-cli`",
                    err,
                )
            })?
        };
        copy_with_permissions(&cli_src, &bin_dir.join(cli_name))?;
    }

    fs::copy(&target_spec_src, targets_dir.join("mires32-unwind.json")).map_err(|err| {
        io_err(
            format!("failed to copy `{}`", target_spec_src.display()),
            err,
        )
    })?;

    copy_dir_filtered(&checkout_root.join("patches"), &stage_dir.join("patches"))?;
    copy_dir_filtered(
        &checkout_root.join("mires-std"),
        &stage_dir.join("mires-std"),
    )?;
    if checkout_root.join("mires-test").is_dir() {
        copy_dir_filtered(
            &checkout_root.join("mires-test"),
            &stage_dir.join("mires-test"),
        )?;
    }

    let mut prebuilt_sysroots = BTreeMap::new();
    if !opts.no_sysroots {
        let sysroots_out = stage_dir.join("sysroots");
        fs::create_dir_all(&sysroots_out).map_err(|err| {
            io_err(
                format!("failed to create `{}`", sysroots_out.display()),
                err,
            )
        })?;
        for (profile, panic) in [
            (Profile::Dev, PanicMode::Abort),
            (Profile::ReleaseSpeed, PanicMode::Abort),
            (Profile::Dev, PanicMode::Unwind),
            (Profile::ReleaseSpeed, PanicMode::Unwind),
        ] {
            let panic_target = match panic {
                PanicMode::Abort => PanicTarget::Abort,
                PanicMode::Unwind => PanicTarget::Unwind {
                    target_spec: Some(target_spec_src.as_path()),
                },
            };
            let panic_fmt = PanicFmt::default_for_profile(profile);
            let sysroot_dir = sysroot_build::build_sysroot_native(&SysrootBuildRequest {
                sources_root: &checkout_root,
                cache_root: &checkout_root.join("build"),
                sysroots_dir: &checkout_root.join("build/sysroots"),
                dylib_path: &staged_dylib,
                dylib_sha256: &final_dylib_sha,
                channel: &channel,
                panic_target,
                panic_fmt,
                emit_args_raw: &format!("js-profile={}", profile.as_str()),
                rust_opt_level: None,
                clean: false,
                verbose: opts.verbose,
            })?;
            let key = sysroot_dir
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| {
                    MiresError::Toolchain(format!(
                        "invalid sysroot dir `{}`",
                        sysroot_dir.display()
                    ))
                })?;
            let dst_sysroot = sysroots_out.join(key);
            if !dst_sysroot.exists() {
                copy_dir_filtered(&sysroot_dir, &dst_sysroot)?;
            }
            let rel = SafeRelPath::parse(&format!("sysroots/{key}")).map_err(|err| {
                MiresError::Toolchain(format!(
                    "invalid staged sysroot path `sysroots/{key}`: {err}"
                ))
            })?;
            if profile == Profile::ReleaseSpeed {
                for rel_profile in [
                    Profile::ReleaseSpeed,
                    Profile::ReleaseSize,
                    Profile::ReleaseFast,
                ] {
                    prebuilt_sysroots.insert(
                        mires_config::prebuilt_sysroot_key(rel_profile, panic, panic_fmt),
                        rel.clone(),
                    );
                }
            } else {
                prebuilt_sysroots.insert(
                    mires_config::prebuilt_sysroot_key(profile, panic, panic_fmt),
                    rel,
                );
            }
        }
    }

    let dylib_rel = SafeRelPath::parse(&format!("bin/{dylib_name}")).map_err(|err| {
        MiresError::Toolchain(format!(
            "invalid backend dylib path `bin/{dylib_name}`: {err}"
        ))
    })?;
    let mires_link_rel = SafeRelPath::parse(&format!("bin/{mires_link_name}")).map_err(|err| {
        MiresError::Toolchain(format!(
            "invalid linker path `bin/{mires_link_name}`: {err}"
        ))
    })?;
    let target_spec_rel = SafeRelPath::parse("targets/mires32-unwind.json")
        .map_err(|err| MiresError::Toolchain(format!("invalid target spec path: {err}")))?;
    let manifest = ToolchainManifest {
        schema: MANIFEST_SCHEMA_VERSION,
        version,
        channel,
        host,
        dylib: dylib_rel,
        mires_link: mires_link_rel,
        dylib_sha256: final_dylib_sha,
        target_spec: target_spec_rel,
        prebuilt_sysroots,
        has_sysroot_sources: true,
    };

    let mut manifest_json = serde_json::to_string_pretty(&manifest).map_err(|err| {
        MiresError::Toolchain(format!("failed to serialize `manifest.json`: {err}"))
    })?;
    manifest_json.push('\n');
    fs::write(stage_dir.join("manifest.json"), manifest_json.as_bytes())
        .map_err(|err| io_err("failed to write staged `manifest.json`", err))?;

    archive::create_tar_gz(stage_dir, &opts.out)?;

    let archive_sha = sha256_file(&opts.out)?;
    let archive_name = opts
        .out
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("mires-toolchain.tar.gz");
    let sha_file = append_suffix(&opts.out, ".sha256");
    fs::write(
        &sha_file,
        format!("{archive_sha}  {archive_name}\n").as_bytes(),
    )
    .map_err(|err| io_err(format!("failed to write `{}`", sha_file.display()), err))?;

    Ok(opts.out.clone())
}

/// Build the compiler backend dylib and `mires-link` inside a source checkout using Cargo directly.
pub fn ensure_checkout_backend_built(
    checkout_root: &Path,
    channel: &str,
    verbose: bool,
) -> Result<(PathBuf, PathBuf)> {
    let release_dir = checkout_root.join("target/release");
    let dylib_path = release_dir.join(current_dylib_filename());
    let default_linker = release_dir.join(current_mires_link_filename());
    let mires_link_path = env::var_os("MIRES_LINK_BIN")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .unwrap_or(default_linker);

    if dylib_path.is_file() && mires_link_path.is_file() {
        if let Some(warning) =
            check_checkout_binaries_freshness(checkout_root, &dylib_path, &mires_link_path)
        {
            eprintln!("warning: {warning}");
        }
        return Ok((dylib_path, mires_link_path));
    }

    eprintln!("cargo-mires: building compiler backend (`rustc_codegen_mires` + `mires-link`)...");
    let mut cmd = Command::new("cargo");
    cmd.arg(format!("+{channel}"))
        .args([
            "build",
            "--release",
            "-p",
            "rustc_codegen_mires",
            "-p",
            "mires-link",
        ])
        .current_dir(checkout_root)
        .stdout(if verbose {
            Stdio::inherit()
        } else {
            Stdio::null()
        })
        .stderr(Stdio::inherit());
    scrub_cargo_env(&mut cmd);

    let status = cmd
        .status()
        .map_err(|err| io_err("failed to run `cargo build` for backend", err))?;
    if !status.success() {
        return Err(command_failed(
            "cargo build",
            format!("backend build exited with {status}"),
        ));
    }

    let final_linker = if mires_link_path.is_file() {
        mires_link_path
    } else {
        release_dir.join(current_mires_link_filename())
    };
    if !dylib_path.is_file() {
        return Err(MiresError::Toolchain(format!(
            "backend build succeeded but `{}` is missing",
            dylib_path.display()
        )));
    }
    if !final_linker.is_file() {
        return Err(MiresError::Toolchain(format!(
            "backend build succeeded but `{}` is missing",
            final_linker.display()
        )));
    }
    Ok((dylib_path, final_linker))
}

fn check_checkout_binaries_freshness(
    checkout_root: &Path,
    dylib_path: &Path,
    mires_link_path: &Path,
) -> Option<String> {
    let dylib_mtime = fs::metadata(dylib_path).ok()?.modified().ok()?;
    let linker_mtime = fs::metadata(mires_link_path).ok()?.modified().ok()?;

    let backend_newer = has_newer_source_in(
        &[
            checkout_root.join("backend").join("src"),
            checkout_root.join("backend").join("Cargo.toml"),
            checkout_root.join("mires-object").join("src"),
            checkout_root.join("mires-object").join("Cargo.toml"),
        ],
        dylib_mtime,
    );
    let linker_newer = has_newer_source_in(
        &[
            checkout_root.join("mires-link").join("src"),
            checkout_root.join("mires-link").join("Cargo.toml"),
            checkout_root.join("runtime").join("shim"),
        ],
        linker_mtime,
    );

    match (backend_newer, linker_newer) {
        (true, true) => Some(
            "local Mires backend and linker sources are newer than built binaries in `target/release`; \
             run `bash scripts/build.sh --locked` to rebuild"
                .to_owned(),
        ),
        (true, false) => Some(
            "local Mires backend sources (`backend/` / `mires-object/`) are newer than the built dylib; \
             run `bash scripts/build.sh --locked` to rebuild"
                .to_owned(),
        ),
        (false, true) => Some(
            "local Mires linker/runtime sources are newer than the built `mires-link` binary; \
             run `bash scripts/build.sh --locked` to rebuild"
                .to_owned(),
        ),
        (false, false) => None,
    }
}

fn has_newer_source_in(roots: &[PathBuf], bin_mtime: std::time::SystemTime) -> bool {
    let mut stack: Vec<PathBuf> = roots.iter().filter(|p| p.exists()).cloned().collect();
    while let Some(path) = stack.pop() {
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.is_file() {
            if meta.modified().is_ok_and(|m| m > bin_mtime) {
                return true;
            }
        } else if meta.is_dir() {
            let Ok(entries) = fs::read_dir(&path) else {
                continue;
            };
            for entry in entries.flatten() {
                let name = entry.file_name();
                if name
                    .to_str()
                    .is_some_and(|n| n.starts_with('.') || n == "target")
                {
                    continue;
                }
                stack.push(entry.path());
            }
        }
    }
    false
}

fn fixup_macos_dylib_id(staged_dylib: &Path) -> Result<()> {
    let status = Command::new("install_name_tool")
        .args(["-id", "@rpath/librustc_codegen_mires.dylib"])
        .arg(staged_dylib)
        .status()
        .map_err(|err| io_err("failed to run `install_name_tool`", err))?;
    if !status.success() {
        return Err(command_failed(
            "install_name_tool",
            format!("exited with {status}"),
        ));
    }
    // Re-sign ad-hoc so Apple Silicon macOS accepts the modified Mach-O dylib on dlopen.
    let sign = Command::new("codesign")
        .args(["--force", "--sign", "-"])
        .arg(staged_dylib)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    if let Ok(sign_status) = sign {
        if !sign_status.success() {
            return Err(command_failed(
                "codesign",
                format!("--force --sign - exited with {sign_status}"),
            ));
        }
    }
    Ok(())
}

fn copy_with_permissions(src: &Path, dst: &Path) -> Result<()> {
    fs::copy(src, dst).map_err(|err| {
        io_err(
            format!("failed to copy `{}` to `{}`", src.display(), dst.display()),
            err,
        )
    })?;
    if let Ok(meta) = fs::metadata(src) {
        let _ = fs::set_permissions(dst, meta.permissions());
    }
    Ok(())
}

fn copy_dir_filtered(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)
        .map_err(|err| io_err(format!("failed to create `{}`", dst.display()), err))?;
    let entries = fs::read_dir(src)
        .map_err(|err| io_err(format!("failed to read `{}`", src.display()), err))?;
    for entry in entries {
        let entry =
            entry.map_err(|err| io_err(format!("failed to read `{}`", src.display()), err))?;
        let name = entry.file_name();
        if name == "target" || name == ".DS_Store" {
            continue;
        }
        let src_path = entry.path();
        let dst_path = dst.join(&name);
        let file_type = entry
            .file_type()
            .map_err(|err| io_err(format!("failed to stat `{}`", src_path.display()), err))?;
        if file_type.is_dir() {
            copy_dir_filtered(&src_path, &dst_path)?;
        } else if file_type.is_file() {
            copy_with_permissions(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn canonical_or_owned(path: &Path) -> PathBuf {
    crate::util::canonicalize_clean(path)
}

fn remove_path_recursive(path: &Path) -> Result<()> {
    if path.is_dir() {
        fs::remove_dir_all(path)
            .map_err(|err| io_err(format!("failed to remove `{}`", path.display()), err))
    } else {
        fs::remove_file(path)
            .map_err(|err| io_err(format!("failed to remove `{}`", path.display()), err))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(label: &str) -> TempDirGuard {
        TempDirGuard::create_unique(&env::temp_dir(), &format!("cargo-mires-toolchain-{label}"))
            .unwrap()
    }

    fn create_sample_bundle_archive(work_dir: &Path, version: &str) -> (PathBuf, Sha256Hex) {
        let stage = work_dir.join("bundle-src");
        fs::create_dir_all(stage.join("bin")).unwrap();
        fs::create_dir_all(stage.join("targets")).unwrap();
        let sysroot_lib = stage.join("sysroots/deadbeef/lib/rustlib/mires32-unwind/lib");
        fs::create_dir_all(&sysroot_lib).unwrap();

        let dylib_rel = SafeRelPath::parse(&format!("bin/{}", current_dylib_filename())).unwrap();
        let linker_rel =
            SafeRelPath::parse(&format!("bin/{}", current_mires_link_filename())).unwrap();
        fs::write(dylib_rel.join_onto(&stage), b"fake-backend-dylib").unwrap();
        fs::write(linker_rel.join_onto(&stage), b"fake-mires-link").unwrap();
        fs::write(stage.join("targets/mires32-unwind.json"), b"{}").unwrap();
        fs::write(sysroot_lib.join("libcore-1.rlib"), b"core").unwrap();
        fs::write(sysroot_lib.join("libcompiler_builtins-1.rlib"), b"cb").unwrap();
        fs::write(sysroot_lib.join("liballoc-1.rlib"), b"alloc").unwrap();
        fs::write(sysroot_lib.join("libstd-1.rlib"), b"std").unwrap();
        fs::write(sysroot_lib.join("libtest-1.rlib"), b"test").unwrap();

        let dylib_sha256 = sha256_file(&dylib_rel.join_onto(&stage)).unwrap();
        let mut prebuilt = BTreeMap::new();
        prebuilt.insert(
            "dev:unwind".to_owned(),
            SafeRelPath::parse("sysroots/deadbeef").unwrap(),
        );

        let manifest = ToolchainManifest {
            schema: MANIFEST_SCHEMA_VERSION,
            version: version.to_owned(),
            channel: DEFAULT_PINNED_CHANNEL.to_owned(),
            host: current_host_triple(),
            dylib: dylib_rel,
            mires_link: linker_rel,
            dylib_sha256,
            target_spec: SafeRelPath::parse("targets/mires32-unwind.json").unwrap(),
            prebuilt_sysroots: prebuilt,
            has_sysroot_sources: false,
        };
        fs::write(
            stage.join("manifest.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let archive_path = work_dir.join(format!("mires-toolchain-v{version}.tar.gz"));
        archive::create_tar_gz(&stage, &archive_path).unwrap();
        let archive_sha = sha256_file(&archive_path).unwrap();
        (archive_path, archive_sha)
    }

    #[test]
    fn resolves_os_cache_dirs_with_mires_home_and_xdg_precedence() {
        assert_eq!(
            resolve_mires_home_from(
                Some(PathBuf::from("/custom/home")),
                Some(PathBuf::from("/xdg")),
                Some(PathBuf::from("/home/u")),
                None,
                None,
                "linux"
            )
            .unwrap(),
            PathBuf::from("/custom/home")
        );
        assert_eq!(
            resolve_mires_home_from(
                None,
                None,
                Some(PathBuf::from("/Users/alice")),
                None,
                None,
                "macos"
            )
            .unwrap(),
            PathBuf::from("/Users/alice/Library/Caches/mires")
        );
        assert_eq!(
            resolve_mires_home_from(
                None,
                Some(PathBuf::from("/Users/alice/.cache")),
                Some(PathBuf::from("/Users/alice")),
                None,
                None,
                "macos"
            )
            .unwrap(),
            PathBuf::from("/Users/alice/.cache/mires")
        );
        assert_eq!(
            resolve_mires_home_from(
                None,
                None,
                Some(PathBuf::from("/home/bob")),
                None,
                None,
                "linux"
            )
            .unwrap(),
            PathBuf::from("/home/bob/.cache/mires")
        );
        assert_eq!(
            resolve_mires_home_from(
                None,
                None,
                None,
                Some(PathBuf::from(r"C:\Users\Eve\AppData\Local")),
                Some(PathBuf::from(r"C:\Users\Eve")),
                "windows"
            )
            .unwrap(),
            PathBuf::from(r"C:\Users\Eve\AppData\Local").join("mires")
        );
    }

    #[test]
    fn round_trips_toolchain_manifest_and_parses_sha256sums() {
        let mut prebuilt = BTreeMap::new();
        prebuilt.insert(
            "dev:unwind".to_owned(),
            SafeRelPath::parse("sysroots/abc").unwrap(),
        );
        let manifest = ToolchainManifest {
            schema: MANIFEST_SCHEMA_VERSION,
            version: "0.1.0".to_owned(),
            channel: DEFAULT_PINNED_CHANNEL.to_owned(),
            host: "aarch64-apple-darwin".to_owned(),
            dylib: SafeRelPath::parse("bin/librustc_codegen_mires.dylib").unwrap(),
            mires_link: SafeRelPath::parse("bin/mires-link").unwrap(),
            dylib_sha256: Sha256Hex::parse(&"a".repeat(64)).unwrap(),
            target_spec: SafeRelPath::parse("targets/mires32-unwind.json").unwrap(),
            prebuilt_sysroots: prebuilt,
            has_sysroot_sources: true,
        };
        let json = serde_json::to_string_pretty(&manifest).unwrap();
        let parsed: ToolchainManifest = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, manifest);

        // Path traversal in manifest fields is rejected at deserialization.
        let evil_json = json.replace("bin/mires-link", "../escape/mires-link");
        assert!(serde_json::from_str::<ToolchainManifest>(&evil_json).is_err());

        let sha_a = Sha256Hex::parse(&"0123456789abcdef".repeat(4)).unwrap();
        let sha_b = Sha256Hex::parse(&"fedcba9876543210".repeat(4)).unwrap();
        let sums = format!(
            "# checksums\n{sha_a}  mires-toolchain-v0.1.0-aarch64-apple-darwin.tar.gz\n\
             {sha_b} *dist/mires-toolchain-v0.1.0-x86_64-unknown-linux-gnu.tar.gz\n"
        );
        assert_eq!(
            parse_sha256sums(&sums, "mires-toolchain-v0.1.0-aarch64-apple-darwin.tar.gz"),
            Some(sha_a)
        );
        assert_eq!(
            parse_sha256sums(
                &sums,
                "mires-toolchain-v0.1.0-x86_64-unknown-linux-gnu.tar.gz"
            ),
            Some(sha_b)
        );
        assert_eq!(parse_sha256sums(&sums, "missing.tar.gz"), None);
    }

    #[test]
    fn setup_from_archive_installs_lists_resolves_and_cleans_toolchain() {
        let root_guard = unique_temp_dir("lifecycle");
        let root = root_guard.path();
        let mires_home = root.join("mires-home");
        let (archive_path, archive_sha) = create_sample_bundle_archive(root, "0.1.0");

        // Bad checksum is strictly rejected before extraction.
        let bad_res = setup_toolchain_into(
            &SetupCliOptions {
                source: SetupSource::LocalArchive(archive_path.clone()),
                sha256: Some(Sha256Hex::parse(&"0".repeat(64)).unwrap()),
                no_rustup: true,
                ..Default::default()
            },
            &mires_home,
        );
        assert!(bad_res.is_err());
        assert!(!mires_home.join("toolchains/v0.1.0").exists());

        // Valid checksum installs cleanly.
        let installed = setup_toolchain_into(
            &SetupCliOptions {
                source: SetupSource::LocalArchive(archive_path),
                sha256: Some(archive_sha),
                no_rustup: true,
                ..Default::default()
            },
            &mires_home,
        )
        .unwrap();
        assert_eq!(installed, mires_home.join("toolchains/v0.1.0"));
        assert!(installed.join("manifest.json").is_file());

        // Resolution with `allow_dev_fallback: false` finds the managed bundle with zero checkout!
        let resolved = resolve_toolchain_source_with(&ResolutionEnv {
            cli_override: None,
            env_root: None,
            current_exe: None,
            mires_home: Some(&mires_home),
            version: "0.1.0",
            allow_dev_fallback: false,
        })
        .unwrap();
        assert!(matches!(
            resolved,
            ToolchainSource::InstalledBundle { ref manifest, .. } if manifest.version == "0.1.0"
        ));

        // `toolchain list` shows the installed version with active marker.
        let listed = format_toolchain_list(&mires_home, "0.1.0").unwrap();
        assert!(listed.contains("v0.1.0 *"), "unexpected list: {listed}");
        assert!(listed.contains("dev:unwind"), "unexpected list: {listed}");

        // Missing toolchain reports structured `NoToolchain` error code.
        let empty_home = root.join("empty-home");
        let missing_err = resolve_toolchain_source_with(&ResolutionEnv {
            cli_override: None,
            env_root: None,
            current_exe: None,
            mires_home: Some(&empty_home),
            version: "0.1.0",
            allow_dev_fallback: false,
        })
        .unwrap_err();
        assert_eq!(missing_err.code(), Some(crate::error::CODE_NO_TOOLCHAIN));
        assert!(
            missing_err.to_string().contains("no Mires toolchain found"),
            "unexpected missing toolchain message: {missing_err}"
        );

        // `toolchain clean --version 0.1.0` removes it cleanly.
        let removed = clean_toolchains_in(
            &mires_home,
            &ToolchainCleanOptions {
                scope: CleanScope::Version("0.1.0".to_owned()),
            },
        )
        .unwrap();
        assert_eq!(removed, vec![mires_home.join("toolchains/v0.1.0")]);
        assert!(!mires_home.join("toolchains/v0.1.0").exists());
    }

    #[test]
    fn default_pinned_channel_matches_workspace_rust_toolchain_toml() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let toml_path = repo_root.join("rust-toolchain.toml");
        if !toml_path.is_file() {
            return;
        }
        assert_eq!(read_pinned_channel(repo_root), DEFAULT_PINNED_CHANNEL);
    }

    #[test]
    fn resolves_proxy_for_download_urls_and_detects_stale_checkout_backend() {
        assert_eq!(
            resolve_proxy_for_url(
                "https://github.com/org/repo/releases/download/v1/a.tar.gz",
                Some("http://https-proxy:8443"),
                Some("http://http-proxy:8080"),
                Some("http://cargo-proxy:3128"),
            )
            .as_deref(),
            Some("http://https-proxy:8443")
        );
        assert_eq!(
            resolve_proxy_for_url(
                "https://github.com/org/repo/releases/download/v1/a.tar.gz",
                None,
                Some("http://http-proxy:8080"),
                Some("http://cargo-proxy:3128"),
            )
            .as_deref(),
            Some("http://cargo-proxy:3128")
        );
        assert_eq!(
            resolve_proxy_for_url(
                "http://example.invalid/a.tar.gz",
                Some("http://https-proxy:8443"),
                Some("http://http-proxy:8080"),
                None,
            )
            .as_deref(),
            Some("http://http-proxy:8080")
        );

        let root_guard = unique_temp_dir("freshness");
        let root = root_guard.path();
        let backend_src = root.join("backend").join("src");
        let release_dir = root.join("target").join("release");
        fs::create_dir_all(&backend_src).unwrap();
        fs::create_dir_all(&release_dir).unwrap();
        let src_file = backend_src.join("lib.rs");
        fs::write(&src_file, "// v1\n").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(25));
        let dylib = release_dir.join(current_dylib_filename());
        let linker = release_dir.join(current_mires_link_filename());
        fs::write(&dylib, b"bin").unwrap();
        fs::write(&linker, b"bin").unwrap();
        assert_eq!(
            check_checkout_binaries_freshness(root, &dylib, &linker),
            None
        );

        std::thread::sleep(std::time::Duration::from_millis(25));
        fs::write(&src_file, "// v2 newer\n").unwrap();
        let warning = check_checkout_binaries_freshness(root, &dylib, &linker)
            .expect("newer backend source must trigger staleness warning");
        assert!(warning.contains("scripts/build.sh"), "{warning}");
    }
}
