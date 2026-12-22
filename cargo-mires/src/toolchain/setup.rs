//! Prebuilt toolchain download, SHA-256 verification, staging, and atomic installation.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use mires_config::Sha256Hex;

use crate::archive;
use crate::cli::{SetupCliOptions, SetupSource};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::sysroot::sha256_file;
use crate::util::TempDirGuard;

use super::manage::append_suffix;
use super::{
    current_host_triple, default_toolchain_version, ensure_rustup_channel, load_bundle_manifest,
    mires_home_dir, normalize_version, parse_sha256sums, version_dir_name, ToolchainManifest,
    DEFAULT_RELEASE_URL,
};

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

pub(super) fn resolve_proxy_for_url(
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
