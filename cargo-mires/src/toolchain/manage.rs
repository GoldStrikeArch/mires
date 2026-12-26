//! Toolchain listing, cleanup, bundle packaging, and source-checkout backend build management.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mires_config::{PanicTarget, SafeRelPath, Sha256Hex};
use serde::{Deserialize, Serialize};

use crate::archive;
use crate::cli::{
    CleanScope, PanicFmt, PanicMode, Profile, ToolchainCleanOptions, ToolchainCliCommand,
    ToolchainPackageOptions, ToolchainPathOptions,
};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::sysroot::{read_pinned_channel, scrub_cargo_env, sha256_file};
use crate::sysroot_build::{self, SysrootBuildRequest};
use crate::util::TempDirGuard;

use super::{
    cargo_mires_filename_for_host, current_dylib_filename, current_host_triple,
    current_mires_link_filename, default_toolchain_version, dylib_filename_for_host,
    ensure_rustup_channel, load_bundle_manifest, mires_home_dir, mires_link_filename_for_host,
    normalize_version, resolve_toolchain_source, version_dir_name, ToolchainManifest,
    ToolchainSource, MANIFEST_SCHEMA_VERSION,
};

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

struct StagedToolchainContext {
    staged_dylib: PathBuf,
    final_dylib_sha: Sha256Hex,
}

fn resolve_package_stage_parent(out: &Path) -> Result<PathBuf> {
    let raw_stage_parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(env::temp_dir);
    if raw_stage_parent.is_absolute() {
        Ok(raw_stage_parent)
    } else {
        Ok(env::current_dir()
            .map_err(|err| io_err("failed to determine current directory", err))?
            .join(raw_stage_parent))
    }
}

fn stage_toolchain_bundle_files(
    opts: &ToolchainPackageOptions,
    checkout_root: &Path,
    stage_dir: &Path,
    host: &str,
    dylib_src: &Path,
    mires_link_src: &Path,
    target_spec_src: &Path,
) -> Result<StagedToolchainContext> {
    let bin_dir = stage_dir.join("bin");
    let targets_dir = stage_dir.join("targets");
    fs::create_dir_all(&bin_dir)
        .map_err(|err| io_err(format!("failed to create `{}`", bin_dir.display()), err))?;
    fs::create_dir_all(&targets_dir)
        .map_err(|err| io_err(format!("failed to create `{}`", targets_dir.display()), err))?;

    let staged_dylib = bin_dir.join(dylib_filename_for_host(host));
    let staged_mires_link = bin_dir.join(mires_link_filename_for_host(host));
    copy_with_permissions(dylib_src, &staged_dylib)?;
    copy_with_permissions(mires_link_src, &staged_mires_link)?;

    if cfg!(target_os = "macos") && host.contains("apple-darwin") {
        fixup_macos_dylib_id(&staged_dylib)?;
    }

    // Hash after any macOS install-name fixup so packaged sysroots embed the exact
    // `js-producer` digest of the distributed dylib.
    let final_dylib_sha = sha256_file(&staged_dylib)?;

    if opts.include_cli {
        let cli_name = cargo_mires_filename_for_host(host);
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

    fs::copy(target_spec_src, targets_dir.join("mires32-unwind.json")).map_err(|err| {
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

    Ok(StagedToolchainContext {
        staged_dylib,
        final_dylib_sha,
    })
}

fn build_and_stage_prebuilt_sysroots(
    checkout_root: &Path,
    stage_dir: &Path,
    channel: &str,
    target_spec_src: &Path,
    staged: &StagedToolchainContext,
    verbose: bool,
) -> Result<BTreeMap<String, SafeRelPath>> {
    let mut prebuilt_sysroots = BTreeMap::new();
    let sysroots_out = stage_dir.join("sysroots");
    fs::create_dir_all(&sysroots_out).map_err(|err| {
        io_err(
            format!("failed to create `{}`", sysroots_out.display()),
            err,
        )
    })?;
    let cache_root = checkout_root.join("build");
    let sysroots_dir = cache_root.join("sysroots");

    for (profile, panic) in [
        (Profile::Dev, PanicMode::Abort),
        (Profile::ReleaseSpeed, PanicMode::Abort),
        (Profile::Dev, PanicMode::Unwind),
        (Profile::ReleaseSpeed, PanicMode::Unwind),
    ] {
        let panic_target = match panic {
            PanicMode::Abort => PanicTarget::Abort,
            PanicMode::Unwind => PanicTarget::Unwind {
                target_spec: Some(target_spec_src),
            },
        };
        let panic_fmt = PanicFmt::default_for_profile(profile);
        let sysroot_dir = sysroot_build::build_sysroot_native(&SysrootBuildRequest {
            sources_root: checkout_root,
            cache_root: &cache_root,
            sysroots_dir: &sysroots_dir,
            dylib_path: &staged.staged_dylib,
            dylib_sha256: &staged.final_dylib_sha,
            channel,
            panic_target,
            panic_fmt,
            emit_args_raw: &format!("js-profile={}", profile.as_str()),
            rust_opt_level: None,
            clean: false,
            verbose,
        })?;
        let key = sysroot_dir
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| {
                MiresError::Toolchain(format!("invalid sysroot dir `{}`", sysroot_dir.display()))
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
    Ok(prebuilt_sysroots)
}

fn write_manifest_and_package_archive(
    stage_dir: &Path,
    out: &Path,
    manifest: &ToolchainManifest,
) -> Result<PathBuf> {
    let mut manifest_json = serde_json::to_string_pretty(manifest).map_err(|err| {
        MiresError::Toolchain(format!("failed to serialize `manifest.json`: {err}"))
    })?;
    manifest_json.push('\n');
    fs::write(stage_dir.join("manifest.json"), manifest_json.as_bytes())
        .map_err(|err| io_err("failed to write staged `manifest.json`", err))?;

    archive::create_tar_gz(stage_dir, out)?;

    let archive_sha = sha256_file(out)?;
    let archive_name = out
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("mires-toolchain.tar.gz");
    let sha_file = append_suffix(out, ".sha256");
    fs::write(
        &sha_file,
        format!("{archive_sha}  {archive_name}\n").as_bytes(),
    )
    .map_err(|err| io_err(format!("failed to write `{}`", sha_file.display()), err))?;

    Ok(out.to_path_buf())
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

    let target_spec_src = checkout_root.join("targets").join("mires32-unwind.json");
    if !target_spec_src.is_file() {
        return Err(MiresError::Toolchain(format!(
            "missing target spec `{}`",
            target_spec_src.display()
        )));
    }

    let stage_parent = resolve_package_stage_parent(&opts.out)?;
    let stage_guard = TempDirGuard::create_unique(&stage_parent, ".mires-package-stage")?;
    let stage_dir = stage_guard.path();

    let staged = stage_toolchain_bundle_files(
        opts,
        &checkout_root,
        stage_dir,
        &host,
        &dylib_src,
        &mires_link_src,
        &target_spec_src,
    )?;

    let prebuilt_sysroots = if opts.no_sysroots {
        BTreeMap::new()
    } else {
        build_and_stage_prebuilt_sysroots(
            &checkout_root,
            stage_dir,
            &channel,
            &target_spec_src,
            &staged,
            opts.verbose,
        )?
    };

    let dylib_name = dylib_filename_for_host(&host);
    let mires_link_name = mires_link_filename_for_host(&host);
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
        dylib_sha256: staged.final_dylib_sha,
        target_spec: target_spec_rel,
        prebuilt_sysroots,
        has_sysroot_sources: true,
    };

    write_manifest_and_package_archive(stage_dir, &opts.out, &manifest)
}

/// Build the compiler backend dylib and `mires-link` inside a source checkout using Cargo directly.
pub fn ensure_checkout_backend_built(
    checkout_root: &Path,
    channel: &str,
    verbose: bool,
) -> Result<(PathBuf, PathBuf)> {
    let release_dir = checkout_root.join("target").join("release");
    let dylib_path = release_dir.join(current_dylib_filename());
    let default_linker = release_dir.join(current_mires_link_filename());
    let mires_link_path = env::var_os("MIRES_LINK_BIN")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .unwrap_or(default_linker);

    if dylib_path.is_file() && mires_link_path.is_file() {
        if let Some(warning) = check_checkout_binaries_freshness_cached(
            checkout_root,
            &dylib_path,
            &mires_link_path,
            SystemTime::now(),
        ) {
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

const FRESHNESS_CACHE_SCHEMA: u32 = 1;
const FRESHNESS_CACHE_TTL: Duration = Duration::from_secs(30);
const FRESHNESS_STAMP_FILE: &str = ".mires-freshness-stamp";

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct BinaryFileStamp {
    len: u64,
    mtime_secs: u64,
    mtime_nanos: u32,
}

#[derive(Debug, Serialize, Deserialize)]
struct FreshnessStamp {
    schema: u32,
    dylib: BinaryFileStamp,
    linker: BinaryFileStamp,
    checked_at_secs: u64,
    warning: Option<String>,
}

fn stat_binary_stamp(path: &Path) -> Option<BinaryFileStamp> {
    let meta = fs::metadata(path).ok()?;
    let modified = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    Some(BinaryFileStamp {
        len: meta.len(),
        mtime_secs: modified.as_secs(),
        mtime_nanos: modified.subsec_nanos(),
    })
}

/// Cached wrapper around [`check_checkout_binaries_freshness`] that avoids walking ~600 compiler
/// source files on every build when `dylib` and `mires-link` have not changed within a short TTL.
pub(super) fn check_checkout_binaries_freshness_cached(
    checkout_root: &Path,
    dylib_path: &Path,
    mires_link_path: &Path,
    now: SystemTime,
) -> Option<String> {
    let dylib_stamp = stat_binary_stamp(dylib_path)?;
    let linker_stamp = stat_binary_stamp(mires_link_path)?;
    let now_secs = now.duration_since(UNIX_EPOCH).ok()?.as_secs();
    let stamp_path = checkout_root.join("target").join(FRESHNESS_STAMP_FILE);

    if let Ok(raw) = fs::read(&stamp_path) {
        if let Ok(entry) = serde_json::from_slice::<FreshnessStamp>(&raw) {
            if entry.schema == FRESHNESS_CACHE_SCHEMA
                && entry.dylib == dylib_stamp
                && entry.linker == linker_stamp
                && now_secs >= entry.checked_at_secs
                && now_secs.saturating_sub(entry.checked_at_secs) < FRESHNESS_CACHE_TTL.as_secs()
            {
                return entry.warning;
            }
        }
    }

    let warning = check_checkout_binaries_freshness(checkout_root, dylib_path, mires_link_path);
    let entry = FreshnessStamp {
        schema: FRESHNESS_CACHE_SCHEMA,
        dylib: dylib_stamp,
        linker: linker_stamp,
        checked_at_secs: now_secs,
        warning: warning.clone(),
    };
    if let Ok(serialized) = serde_json::to_vec(&entry) {
        if crate::util::write_file_atomic(&stamp_path, &serialized).is_err() {
            // Best-effort cache persistence; ignore read-only target dirs.
        }
    }
    warning
}

pub(super) fn check_checkout_binaries_freshness(
    checkout_root: &Path,
    dylib_path: &Path,
    mires_link_path: &Path,
) -> Option<String> {
    let dylib_mtime = fs::metadata(dylib_path).ok()?.modified().ok()?;
    let linker_mtime = fs::metadata(mires_link_path).ok()?.modified().ok()?;

    let backend_roots = [
        checkout_root.join("backend").join("src"),
        checkout_root.join("backend").join("Cargo.toml"),
        checkout_root.join("mires-object").join("src"),
        checkout_root.join("mires-object").join("Cargo.toml"),
    ];
    let linker_roots = [
        checkout_root.join("mires-link").join("src"),
        checkout_root.join("mires-link").join("Cargo.toml"),
        checkout_root.join("runtime").join("shim"),
    ];

    let (backend_newer, linker_newer) = std::thread::scope(|scope| {
        let linker_handle = scope.spawn(|| has_newer_source_in(&linker_roots, linker_mtime));
        let backend_newer = has_newer_source_in(&backend_roots, dylib_mtime);
        let linker_newer = linker_handle.join().unwrap_or(false);
        (backend_newer, linker_newer)
    });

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

fn is_skipped_source_name(name: &std::ffi::OsStr) -> bool {
    name.to_str()
        .is_some_and(|n| n.starts_with('.') || n == "target")
}

fn has_newer_source_in(roots: &[PathBuf], bin_mtime: std::time::SystemTime) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering};

    let mut subdirs: Vec<PathBuf> = Vec::new();
    for root in roots {
        let Ok(meta) = fs::metadata(root) else {
            continue;
        };
        if meta.is_file() {
            if meta.modified().is_ok_and(|m| m > bin_mtime) {
                return true;
            }
        } else if meta.is_dir() {
            // Expand one level so large trees (e.g. `mires-link/src`) can be fanned out.
            let Ok(entries) = fs::read_dir(root) else {
                continue;
            };
            for entry in entries.flatten() {
                if is_skipped_source_name(&entry.file_name()) {
                    continue;
                }
                let Ok(ft) = entry.file_type() else {
                    continue;
                };
                if ft.is_dir() {
                    subdirs.push(entry.path());
                } else if ft.is_file() {
                    if entry
                        .metadata()
                        .and_then(|m| m.modified())
                        .is_ok_and(|m| m > bin_mtime)
                    {
                        return true;
                    }
                } else if ft.is_symlink() {
                    let path = entry.path();
                    if let Ok(target_meta) = fs::metadata(&path) {
                        if target_meta.is_file() {
                            if target_meta.modified().is_ok_and(|m| m > bin_mtime) {
                                return true;
                            }
                        } else if target_meta.is_dir() {
                            subdirs.push(path);
                        }
                    }
                }
            }
        }
    }

    if subdirs.is_empty() {
        return false;
    }

    let found = AtomicBool::new(false);
    let workers = if subdirs.len() >= 4 {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, 4)
            .min(subdirs.len())
    } else {
        1
    };

    if workers <= 1 {
        return scan_dirs_for_newer(&subdirs, bin_mtime, &found);
    }

    let chunk_size = subdirs.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for chunk in subdirs.chunks(chunk_size) {
            let found_ref = &found;
            scope.spawn(move || {
                scan_dirs_for_newer(chunk, bin_mtime, found_ref);
            });
        }
    });
    found.load(Ordering::Relaxed)
}

fn scan_dirs_for_newer(
    initial_dirs: &[PathBuf],
    bin_mtime: std::time::SystemTime,
    found: &std::sync::atomic::AtomicBool,
) -> bool {
    use std::sync::atomic::Ordering;

    let mut stack: Vec<PathBuf> = initial_dirs.to_vec();
    while let Some(dir) = stack.pop() {
        if found.load(Ordering::Relaxed) {
            return true;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if found.load(Ordering::Relaxed) {
                return true;
            }
            if is_skipped_source_name(&entry.file_name()) {
                continue;
            }
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                stack.push(entry.path());
            } else if ft.is_file() {
                if entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .is_ok_and(|m| m > bin_mtime)
                {
                    found.store(true, Ordering::Relaxed);
                    return true;
                }
            } else if ft.is_symlink() {
                let path = entry.path();
                if let Ok(target_meta) = fs::metadata(&path) {
                    if target_meta.is_file() {
                        if target_meta.modified().is_ok_and(|m| m > bin_mtime) {
                            found.store(true, Ordering::Relaxed);
                            return true;
                        }
                    } else if target_meta.is_dir() {
                        stack.push(path);
                    }
                }
            }
        }
    }
    found.load(Ordering::Relaxed)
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

pub(super) fn append_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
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
