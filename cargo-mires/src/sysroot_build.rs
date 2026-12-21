//! `mires-config` defines cache identity. The CLI serializes competing builds
//! of the same key and stages the sysroot before publishing it to readers.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub use mires_config::{PanicTarget, RustOptLevel, Sha256Hex, SysrootKeyInput};

use crate::cli::{PanicFmt, PanicMode};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::patch;
use crate::sysroot::scrub_cargo_env;
use crate::toolchain;
use crate::util::{collect_cargo_artifact_dirs, target_rustflags_env_name, TempDirGuard};

#[derive(Clone, Debug)]
pub struct SysrootBuildRequest<'a> {
    /// Root of a checkout or installed sysroot source bundle.
    pub sources_root: &'a Path,
    /// Directory under which `sysroot-cache/<key>/` scratch builds are stored.
    pub cache_root: &'a Path,
    /// Directory under which final `<key>/` sysroots are installed.
    pub sysroots_dir: &'a Path,
    pub dylib_path: &'a Path,
    pub dylib_sha256: &'a Sha256Hex,
    pub channel: &'a str,
    pub panic_target: PanicTarget<'a>,
    pub panic_fmt: PanicFmt,
    pub emit_args_raw: &'a str,
    pub rust_opt_level: Option<RustOptLevel>,
    pub clean: bool,
    pub verbose: bool,
}

pub fn normalize_sysroot_emit_args(raw: &str, _panic: PanicMode) -> String {
    mires_config::normalized_emit_args_str(raw)
}

#[cfg(test)]
pub fn compute_sysroot_key(input: &SysrootKeyInput<'_>) -> Result<Sha256Hex> {
    let rustc_identity = query_rustc_identity(input.channel)?;
    mires_config::compute_sysroot_key(input, &rustc_identity).map_err(MiresError::Toolchain)
}

pub fn compute_sysroot_key_with_dylib_sha(
    input: &SysrootKeyInput<'_>,
    dylib_sha256: &Sha256Hex,
) -> Result<Sha256Hex> {
    let rustc_identity = query_rustc_identity(input.channel)?;
    mires_config::compute_sysroot_key_with_dylib_sha(input, dylib_sha256, &rustc_identity)
        .map_err(MiresError::Toolchain)
}

pub fn sysroot_has_core_libs(sysroot: &Path, target_name: &str) -> bool {
    let lib_dir = sysroot
        .join("lib")
        .join("rustlib")
        .join(target_name)
        .join("lib");
    let Ok(entries) = fs::read_dir(&lib_dir) else {
        return false;
    };
    let mut has_core = false;
    let mut has_builtins = false;
    let mut has_alloc = false;
    let mut has_std = false;
    let mut has_test = false;

    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.ends_with(".rlib") {
            continue;
        }
        if name.starts_with("libcore-") {
            has_core = true;
        } else if name.starts_with("libcompiler_builtins-") {
            has_builtins = true;
        } else if name.starts_with("liballoc-") {
            has_alloc = true;
        } else if name.starts_with("libstd-") {
            has_std = true;
        } else if name.starts_with("libtest-") {
            has_test = true;
        }
    }

    has_core && has_builtins && has_alloc && has_std && has_test
}

/// Check whether a keyed sysroot directory is complete and matches its metadata stamps.
pub fn keyed_sysroot_is_ready(
    sysroot: &Path,
    target_name: &str,
    expected_key: &str,
    expected_args: &str,
    expected_opt: &str,
    expected_panic_fmt: PanicFmt,
) -> bool {
    if !sysroot_has_core_libs(sysroot, target_name) {
        return false;
    }
    let Ok(recorded_key) = fs::read_to_string(sysroot.join(".cache-key")) else {
        return false;
    };
    if recorded_key.trim() != expected_key {
        return false;
    }
    let recorded_args = fs::read_to_string(sysroot.join(".js-args")).unwrap_or_default();
    if recorded_args.trim() != expected_args.trim() {
        return false;
    }
    let recorded_opt = fs::read_to_string(sysroot.join(".rust-opt-level")).unwrap_or_default();
    if recorded_opt.trim() != expected_opt.trim() {
        return false;
    }
    if let Ok(recorded_target) = fs::read_to_string(sysroot.join(".target")) {
        if !recorded_target.trim().is_empty() && recorded_target.trim() != target_name {
            return false;
        }
    }
    if let Ok(recorded_panic_fmt) = fs::read_to_string(sysroot.join(".panic-fmt")) {
        if !recorded_panic_fmt.trim().is_empty()
            && recorded_panic_fmt.trim() != expected_panic_fmt.as_str()
        {
            return false;
        }
    }
    true
}

pub fn build_sysroot_native(req: &SysrootBuildRequest<'_>) -> Result<PathBuf> {
    toolchain::ensure_rustup_channel(req.channel, false, req.verbose)?;

    let panic = req.panic_target.panic_mode();
    let target_name = panic.target_name();
    let normalized_args = normalize_sysroot_emit_args(req.emit_args_raw, panic);
    let rust_opt_str = req.rust_opt_level.map_or("", RustOptLevel::as_str);
    let key = compute_sysroot_key_with_dylib_sha(
        &SysrootKeyInput {
            sources_root: req.sources_root,
            dylib_path: req.dylib_path,
            channel: req.channel,
            panic_target: req.panic_target,
            panic_fmt: req.panic_fmt,
            emit_args_raw: req.emit_args_raw,
            rust_opt_level: req.rust_opt_level,
        },
        req.dylib_sha256,
    )?;

    let sysroot_dir = req.sysroots_dir.join(key.as_str());
    let cache_dir = req.cache_root.join("sysroot-cache").join(key.as_str());
    let stdlib_dir = cache_dir.join("stdlib");

    if !req.clean
        && keyed_sysroot_is_ready(
            &sysroot_dir,
            target_name,
            key.as_str(),
            &normalized_args,
            rust_opt_str,
            req.panic_fmt,
        )
    {
        if req.verbose {
            eprintln!(
                "cargo-mires: reusing cached sysroot {}",
                sysroot_dir.display()
            );
        }
        return Ok(sysroot_dir);
    }

    // Need `rust-src` only when we actually have to build the sysroot.
    toolchain::ensure_rustup_channel(req.channel, true, req.verbose)?;

    let lock_parent = req.cache_root.join("sysroot-cache").join(".locks");
    let _lock = KeyLock::acquire(&lock_parent, key.as_str())?;

    if req.clean {
        remove_if_exists(&cache_dir)?;
        remove_if_exists(&sysroot_dir)?;
    }

    // Re-check after acquiring lock in case another process just finished building this key.
    if !req.clean
        && keyed_sysroot_is_ready(
            &sysroot_dir,
            target_name,
            key.as_str(),
            &normalized_args,
            rust_opt_str,
            req.panic_fmt,
        )
    {
        return Ok(sysroot_dir);
    }

    eprintln!(
        "cargo-mires: building sysroot (target={target_name}, panic-fmt={}, key={}...)",
        req.panic_fmt,
        key.prefix(12)
    );
    let started = Instant::now();

    let rust_src_library = locate_rust_src_library(req.channel)?;
    let dst_library = stdlib_dir.join("library");
    sync_library_sources(&rust_src_library, &dst_library)?;

    apply_all_patches(req.sources_root, &stdlib_dir, panic, req.verbose)?;

    let target_arg = resolve_target_arg(req.sources_root, req.panic_target)?;
    compile_stdlib_crates(
        req,
        &stdlib_dir,
        &target_arg,
        target_name,
        &normalized_args,
        &key,
    )?;

    let install_dir = stage_and_install_sysroot(
        req,
        &stdlib_dir,
        &sysroot_dir,
        &target_arg,
        target_name,
        &normalized_args,
        &key,
    )?;

    if req.verbose {
        eprintln!(
            "cargo-mires: sysroot built in {:.1}s at {}",
            started.elapsed().as_secs_f64(),
            install_dir.display()
        );
    }
    Ok(install_dir)
}

fn compile_stdlib_crates(
    req: &SysrootBuildRequest<'_>,
    stdlib_dir: &Path,
    target_arg: &str,
    target_name: &str,
    normalized_args: &str,
    key: &Sha256Hex,
) -> Result<()> {
    let panic = req.panic_target.panic_mode();
    let library_dir = stdlib_dir.join("library");
    let core_manifest = library_dir.join("core").join("Cargo.toml");
    let builtins_manifest = library_dir
        .join("compiler-builtins")
        .join("compiler-builtins")
        .join("Cargo.toml");
    let alloc_manifest = library_dir.join("alloc").join("Cargo.toml");

    // Fetch dependencies while network is allowed (with warm cache this is a no-op).
    for manifest in [&core_manifest, &builtins_manifest, &alloc_manifest] {
        let mut cmd = Command::new("cargo");
        cmd.arg(format!("+{}", req.channel))
            .arg("fetch")
            .arg("--manifest-path")
            .arg(manifest)
            .stdout(stdio_for_verbose(req.verbose))
            .stderr(Stdio::inherit());
        scrub_cargo_env(&mut cmd);
        let status = cmd
            .status()
            .map_err(|err| io_err("failed to run `cargo fetch`", err))?;
        if !status.success() {
            return Err(command_failed(
                "cargo fetch",
                format!(
                    "--manifest-path {} exited with {status}",
                    manifest.display()
                ),
            ));
        }
    }

    let stamp_path = stdlib_dir.join(".backend-stamp");
    let existing_stamp = fs::read_to_string(&stamp_path).unwrap_or_default();
    if existing_stamp.trim() != key.as_str() {
        remove_if_exists(&library_dir.join("target"))?;
    }

    let rustflags_vec = build_sysroot_rustflags(req, normalized_args);
    let target_env_var = target_rustflags_env_name(target_name);
    let has_whitespace_flag = rustflags_vec
        .iter()
        .any(|f| f.chars().any(char::is_whitespace));

    let builds: [(&str, &Path, &[&str]); 3] = [
        ("core", &core_manifest, &[]),
        (
            "compiler_builtins",
            &builtins_manifest,
            &["--features", "compiler-builtins,mem"],
        ),
        ("alloc", &alloc_manifest, &[]),
    ];

    for (label, manifest, extra_args) in builds {
        if req.verbose {
            eprintln!("cargo-mires: building sysroot crate `{label}`...");
        }
        let mut cmd = Command::new("cargo");
        cmd.arg(format!("+{}", req.channel));
        if panic == PanicMode::Unwind {
            cmd.arg("-Zjson-target-spec");
        }
        cmd.arg("build")
            .arg("--release")
            .arg("--target")
            .arg(target_arg)
            .arg("--manifest-path")
            .arg(manifest)
            .args(extra_args);

        scrub_cargo_env(&mut cmd);
        cmd.env("CARGO_NET_OFFLINE", "true")
            .stdout(stdio_for_verbose(req.verbose))
            .stderr(Stdio::inherit());

        if has_whitespace_flag {
            // Use TOML-escaped target rustflags config when dylib path contains whitespace.
            let encoded = serde_json::to_string(&rustflags_vec).map_err(|err| {
                MiresError::Config(format!("failed to encode target rustflags: {err}"))
            })?;
            cmd.arg("--config")
                .arg(format!("target.{target_name}.rustflags={encoded}"));
        } else {
            cmd.env(&target_env_var, rustflags_vec.join(" "));
        }

        let status = cmd
            .status()
            .map_err(|err| io_err(format!("failed to invoke `cargo build` for `{label}`"), err))?;
        if !status.success() {
            return Err(command_failed(
                "cargo build",
                format!("sysroot crate `{label}` exited with {status}"),
            ));
        }
    }

    fs::write(&stamp_path, key.as_str().as_bytes())
        .map_err(|err| io_err(format!("failed to write `{}`", stamp_path.display()), err))?;
    Ok(())
}

fn abs_dylib_path(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    crate::util::strip_windows_verbatim_prefix(abs)
}

fn build_sysroot_rustflags(req: &SysrootBuildRequest<'_>, normalized_args: &str) -> Vec<String> {
    let panic = req.panic_target.panic_mode();
    let mut flags = Vec::new();
    if panic == PanicMode::Unwind {
        flags.push("-Zunstable-options".to_owned());
    }
    let dylib_abs = abs_dylib_path(req.dylib_path);
    flags.push(format!("-Zcodegen-backend={}", dylib_abs.display()));
    flags.push("-Zinline-mir".to_owned());
    flags.push("-Zembed-metadata=yes".to_owned());
    flags.push(format!("-Cpanic={}", panic.as_str()));
    flags.push("-Zforce-unstable-if-unmarked".to_owned());
    flags.push("-Ccodegen-units=1".to_owned());
    flags.push("-Coverflow-checks=off".to_owned());
    flags.push("-Cdebug-assertions=off".to_owned());
    flags.push("-Cdebuginfo=0".to_owned());
    flags.push("--check-cfg=cfg(mires_panic_fmt_minimal)".to_owned());
    if req.panic_fmt == PanicFmt::Minimal {
        flags.push("--cfg".to_owned());
        flags.push("mires_panic_fmt_minimal".to_owned());
    }
    flags.push(format!("-Cllvm-args=js-producer={}", req.dylib_sha256));
    for arg in normalized_args.split_whitespace() {
        flags.push(format!("-Cllvm-args={arg}"));
    }
    if let Some(opt) = req.rust_opt_level {
        flags.push(format!("-Copt-level={}", opt.as_str()));
    }
    flags
}

fn stage_and_install_sysroot(
    req: &SysrootBuildRequest<'_>,
    stdlib_dir: &Path,
    sysroot_dir: &Path,
    target_arg: &str,
    target_name: &str,
    normalized_args: &str,
    key: &Sha256Hex,
) -> Result<PathBuf> {
    fs::create_dir_all(req.sysroots_dir).map_err(|err| {
        io_err(
            format!("failed to create `{}`", req.sysroots_dir.display()),
            err,
        )
    })?;

    let install_dir = req
        .sysroots_dir
        .join(format!(".install-{key}-{}", std::process::id()));
    remove_if_exists(&install_dir)?;
    let staging_guard = TempDirGuard::new(install_dir.clone());

    let install_lib = install_dir
        .join("lib")
        .join("rustlib")
        .join(target_name)
        .join("lib");
    fs::create_dir_all(&install_lib)
        .map_err(|err| io_err(format!("failed to create `{}`", install_lib.display()), err))?;

    let release_dir = stdlib_dir
        .join("library")
        .join("target")
        .join(target_name)
        .join("release");

    for prefix in ["libcore-", "libcompiler_builtins-", "liballoc-"] {
        let newest = find_newest_rlib(&release_dir, prefix).ok_or_else(|| {
            MiresError::Toolchain(format!(
                "expected `{prefix}*.rlib` in `{}` (`deps/` or `build/*/*/out/`) after sysroot build",
                release_dir.display()
            ))
        })?;
        let file_name = newest.file_name().ok_or_else(|| {
            MiresError::Toolchain(format!("missing filename on `{}`", newest.display()))
        })?;
        fs::copy(&newest, install_lib.join(file_name)).map_err(|err| {
            io_err(
                format!("failed to copy `{}` into sysroot", newest.display()),
                err,
            )
        })?;
    }

    let mires_std_lib_rs = req.sources_root.join("mires-std/src/lib.rs");
    if mires_std_lib_rs.is_file() {
        compile_mires_sysroot_crate(
            req,
            "std",
            "mires-std",
            &mires_std_lib_rs,
            &install_dir,
            &install_lib,
            target_arg,
            normalized_args,
            key,
        )?;
    }

    let mires_test_lib_rs = req.sources_root.join("mires-test/src/lib.rs");
    if mires_test_lib_rs.is_file() {
        compile_mires_sysroot_crate(
            req,
            "test",
            "mires-test",
            &mires_test_lib_rs,
            &install_dir,
            &install_lib,
            target_arg,
            normalized_args,
            key,
        )?;
    }

    let opt_str = req.rust_opt_level.map_or("", RustOptLevel::as_str);
    fs::write(install_dir.join(".js-args"), normalized_args.as_bytes())
        .map_err(|err| io_err("failed to write `.js-args`", err))?;
    fs::write(install_dir.join(".rust-opt-level"), opt_str.as_bytes())
        .map_err(|err| io_err("failed to write `.rust-opt-level`", err))?;
    fs::write(install_dir.join(".cache-key"), key.as_str().as_bytes())
        .map_err(|err| io_err("failed to write `.cache-key`", err))?;
    fs::write(install_dir.join(".target"), target_name.as_bytes())
        .map_err(|err| io_err("failed to write `.target`", err))?;
    fs::write(
        install_dir.join(".panic-fmt"),
        req.panic_fmt.as_str().as_bytes(),
    )
    .map_err(|err| io_err("failed to write `.panic-fmt`", err))?;

    remove_if_exists(sysroot_dir)?;
    fs::rename(&install_dir, sysroot_dir).map_err(|err| {
        io_err(
            format!(
                "failed to install sysroot `{}` -> `{}`",
                install_dir.display(),
                sysroot_dir.display()
            ),
            err,
        )
    })?;
    let _ = staging_guard.defuse();

    Ok(sysroot_dir.to_path_buf())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal sysroot crate compiler passes explicit target/sysroot staging paths"
)]
fn compile_mires_sysroot_crate(
    req: &SysrootBuildRequest<'_>,
    crate_name: &str,
    package_label: &str,
    lib_rs: &Path,
    install_dir: &Path,
    install_lib: &Path,
    target_arg: &str,
    normalized_args: &str,
    key: &Sha256Hex,
) -> Result<()> {
    let panic = req.panic_target.panic_mode();
    if req.verbose {
        eprintln!("cargo-mires: building sysroot crate `{crate_name}` ({package_label})...");
    }
    let hash = key.prefix(16);
    let opt_level = req.rust_opt_level.map_or("3", RustOptLevel::as_str);
    let mut remap = req.sources_root.to_string_lossy().into_owned();
    if !remap.ends_with(std::path::MAIN_SEPARATOR) {
        remap.push(std::path::MAIN_SEPARATOR);
    }

    let mut cmd = Command::new("rustc");
    cmd.arg(format!("+{}", req.channel))
        .arg("--crate-name")
        .arg(crate_name)
        .arg("--crate-type")
        .arg("rlib")
        .arg("--edition")
        .arg("2024")
        .arg("--target")
        .arg(target_arg);
    if panic == PanicMode::Unwind {
        cmd.arg("-Zunstable-options");
    }
    let dylib_abs = abs_dylib_path(req.dylib_path);
    cmd.arg("--sysroot")
        .arg(install_dir)
        .arg(format!("-Zcodegen-backend={}", dylib_abs.display()))
        .arg("-Zinline-mir")
        .arg(format!("-Cpanic={}", panic.as_str()))
        .arg("-Ccodegen-units=1")
        .arg("-Coverflow-checks=off")
        .arg("-Cdebug-assertions=off")
        .arg("-Cdebuginfo=0")
        .arg(format!("-Copt-level={opt_level}"))
        .arg("--check-cfg=cfg(mires_panic_fmt_minimal)");
    if req.panic_fmt == PanicFmt::Minimal {
        cmd.arg("--cfg").arg("mires_panic_fmt_minimal");
    }
    cmd.arg(format!("-Cmetadata=mires_{crate_name}_{hash}"))
        .arg(format!("-Cextra-filename=-{hash}"))
        .arg("--remap-path-prefix")
        .arg(format!("{remap}="))
        .arg(format!("-Cllvm-args=js-producer={}", req.dylib_sha256));

    for arg in normalized_args.split_whitespace() {
        cmd.arg(format!("-Cllvm-args={arg}"));
    }
    cmd.arg("--out-dir")
        .arg(install_lib)
        .arg(lib_rs)
        .stdout(stdio_for_verbose(req.verbose))
        .stderr(Stdio::inherit());
    scrub_cargo_env(&mut cmd);

    let status = cmd
        .status()
        .map_err(|err| io_err(format!("failed to run `rustc` for `{package_label}`"), err))?;
    if !status.success() {
        return Err(command_failed(
            "rustc",
            format!("building `{package_label}` exited with {status}"),
        ));
    }

    let expected_rlib = install_lib.join(format!("lib{crate_name}-{hash}.rlib"));
    if !expected_rlib.is_file() {
        return Err(MiresError::Toolchain(format!(
            "expected `{}` after building `{package_label}`",
            expected_rlib.display()
        )));
    }
    Ok(())
}

fn find_newest_rlib(profile_dir: &Path, prefix: &str) -> Option<PathBuf> {
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for dir in collect_cargo_artifact_dirs(profile_dir) {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.starts_with(prefix) || !name.ends_with(".rlib") {
                continue;
            }
            let modified = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            if best
                .as_ref()
                .is_none_or(|(best_t, best_p)| (modified, &path) >= (*best_t, best_p))
            {
                best = Some((modified, path));
            }
        }
    }
    best.map(|(_, path)| path)
}

fn resolve_target_arg(sources_root: &Path, panic_target: PanicTarget<'_>) -> Result<String> {
    match panic_target {
        PanicTarget::Abort => Ok(PanicMode::Abort.target_name().to_owned()),
        PanicTarget::Unwind { target_spec } => {
            let spec = target_spec
                .map(Path::to_path_buf)
                .unwrap_or_else(|| sources_root.join("targets").join("mires32-unwind.json"));
            if !spec.is_file() {
                return Err(MiresError::Toolchain(format!(
                    "unwind target spec not found at `{}`",
                    spec.display()
                )));
            }
            let canonical = crate::util::canonicalize_clean(&spec);
            Ok(canonical.to_string_lossy().into_owned())
        }
    }
}

fn locate_rust_src_library(channel: &str) -> Result<PathBuf> {
    let mut cmd = Command::new("rustc");
    cmd.arg(format!("+{channel}"))
        .args(["--print", "sysroot"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    scrub_cargo_env(&mut cmd);

    let output = cmd.output().map_err(|err| {
        io_err(
            format!("failed to run `rustc +{channel} --print sysroot`"),
            err,
        )
    })?;
    if !output.status.success() {
        return Err(command_failed(
            "rustc",
            format!("+{channel} --print sysroot exited with {}", output.status),
        ));
    }
    let sysroot = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
    let library = sysroot
        .join("lib")
        .join("rustlib")
        .join("src")
        .join("rust")
        .join("library");
    if !library.join("core").is_dir() {
        return Err(MiresError::Toolchain(format!(
            "missing `rust-src` component for `{channel}` at `{}`; \
             run `rustup component add rust-src --toolchain {channel}`",
            library.display()
        )));
    }
    Ok(library)
}

/// Restore pristine sources before reapplying patches, preserving Cargo's build directory.
fn sync_library_sources(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)
        .map_err(|err| io_err(format!("failed to create `{}`", dst.display()), err))?;
    sync_dir_recursive(src, dst, true)
}

fn sync_dir_recursive(src: &Path, dst: &Path, is_top_level: bool) -> Result<()> {
    let mut src_names: BTreeSet<std::ffi::OsString> = BTreeSet::new();
    let src_entries = fs::read_dir(src)
        .map_err(|err| io_err(format!("failed to read `{}`", src.display()), err))?;

    for entry in src_entries {
        let entry = entry
            .map_err(|err| io_err(format!("failed to read entry in `{}`", src.display()), err))?;
        let name = entry.file_name();
        if is_top_level && name == "target" {
            continue;
        }
        src_names.insert(name.clone());
        let src_path = entry.path();
        let dst_path = dst.join(&name);
        let file_type = entry
            .file_type()
            .map_err(|err| io_err(format!("failed to stat `{}`", src_path.display()), err))?;

        if file_type.is_dir() {
            if dst_path.is_file() || dst_path.is_symlink() {
                fs::remove_file(&dst_path).map_err(|err| {
                    io_err(format!("failed to remove `{}`", dst_path.display()), err)
                })?;
            }
            fs::create_dir_all(&dst_path)
                .map_err(|err| io_err(format!("failed to create `{}`", dst_path.display()), err))?;
            sync_dir_recursive(&src_path, &dst_path, false)?;
        } else if file_type.is_file() || file_type.is_symlink() {
            if dst_path.is_dir() {
                fs::remove_dir_all(&dst_path).map_err(|err| {
                    io_err(format!("failed to remove `{}`", dst_path.display()), err)
                })?;
            }
            let src_bytes = fs::read(&src_path)
                .map_err(|err| io_err(format!("failed to read `{}`", src_path.display()), err))?;
            let unchanged = dst_path.is_file()
                && fs::read(&dst_path).is_ok_and(|existing| existing == src_bytes);
            if !unchanged {
                fs::write(&dst_path, &src_bytes).map_err(|err| {
                    io_err(format!("failed to write `{}`", dst_path.display()), err)
                })?;
            }
        }
    }

    // Remove stale files/dirs in destination that no longer exist in source.
    if let Ok(dst_entries) = fs::read_dir(dst) {
        for entry in dst_entries.flatten() {
            let name = entry.file_name();
            if is_top_level && name == "target" {
                continue;
            }
            if !src_names.contains(&name) {
                let path = entry.path();
                remove_if_exists(&path)?;
            }
        }
    }
    Ok(())
}

fn apply_all_patches(
    sources_root: &Path,
    stdlib_dir: &Path,
    panic: PanicMode,
    verbose: bool,
) -> Result<()> {
    let mut patch_files = mires_config::collect_sorted_patches(&sources_root.join("patches"))
        .map_err(MiresError::Toolchain)?;
    if panic == PanicMode::Unwind {
        patch_files.extend(
            mires_config::collect_sorted_patches(&sources_root.join("patches").join("unwind"))
                .map_err(MiresError::Toolchain)?,
        );
    }

    for patch_path in patch_files {
        if verbose {
            if let Some(name) = patch_path.file_name().and_then(|n| n.to_str()) {
                eprintln!("cargo-mires: applying patch {name}");
            }
        }
        let text = fs::read_to_string(&patch_path).map_err(|err| {
            io_err(
                format!("failed to read patch `{}`", patch_path.display()),
                err,
            )
        })?;
        patch::apply_patch_p1(stdlib_dir, &text).map_err(|err| {
            MiresError::Patch(format!(
                "failed to apply patch `{}`: {err}",
                patch_path.display()
            ))
        })?;
    }
    Ok(())
}

fn query_rustc_identity(channel: &str) -> Result<String> {
    let mut cmd = Command::new("rustc");
    cmd.arg(format!("+{channel}"))
        .arg("-vV")
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    scrub_cargo_env(&mut cmd);

    let output = cmd
        .output()
        .map_err(|err| io_err(format!("failed to execute `rustc +{channel} -vV`"), err))?;
    if !output.status.success() {
        return Err(command_failed(
            "rustc",
            format!("cannot identify pinned Rust toolchain `{channel}` (`rustc +{channel} -vV` exited with {})", output.status),
        ));
    }
    let raw = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");
    Ok(raw.trim_end_matches('\n').to_owned())
}

fn stdio_for_verbose(verbose: bool) -> Stdio {
    if verbose {
        Stdio::inherit()
    } else {
        Stdio::null()
    }
}

fn remove_if_exists(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_dir() {
                fs::remove_dir_all(path)
                    .map_err(|err| io_err(format!("failed to remove `{}`", path.display()), err))
            } else {
                fs::remove_file(path)
                    .map_err(|err| io_err(format!("failed to remove `{}`", path.display()), err))
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(io_err(
            format!("failed to inspect `{}`", path.display()),
            err,
        )),
    }
}

const DEFAULT_KEY_LOCK_TIMEOUT: Duration = Duration::from_secs(600);
const KEY_LOCK_INITIAL_POLL: Duration = Duration::from_millis(50);
const KEY_LOCK_MAX_POLL: Duration = Duration::from_secs(1);
/// Lock directory without a written PID older than this is presumed abandoned mid-creation.
const EMPTY_LOCK_STALE_AGE: Duration = Duration::from_secs(5);
/// Fallback stale-lock threshold when process-liveness checks cannot determine PID status.
const FALLBACK_LOCK_STALE_AGE: Duration = Duration::from_secs(30 * 60);

struct KeyLock {
    dir: PathBuf,
}

impl KeyLock {
    fn acquire(lock_parent: &Path, key: &str) -> Result<Self> {
        Self::acquire_with_timeout(lock_parent, key, DEFAULT_KEY_LOCK_TIMEOUT)
    }

    fn acquire_with_timeout(lock_parent: &Path, key: &str, timeout: Duration) -> Result<Self> {
        Self::acquire_with_timeout_and_remover(lock_parent, key, timeout, |dir| {
            fs::remove_dir_all(dir)
        })
    }

    fn acquire_with_timeout_and_remover<F>(
        lock_parent: &Path,
        key: &str,
        timeout: Duration,
        mut remove_stale: F,
    ) -> Result<Self>
    where
        F: FnMut(&Path) -> std::io::Result<()>,
    {
        fs::create_dir_all(lock_parent)
            .map_err(|err| io_err(format!("failed to create `{}`", lock_parent.display()), err))?;
        let lock_dir = lock_parent.join(key);
        let started = Instant::now();
        let mut poll = KEY_LOCK_INITIAL_POLL;
        let mut logged_wait = false;

        loop {
            match fs::create_dir(&lock_dir) {
                Ok(()) => {
                    let now_secs = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs();
                    let _ = fs::write(lock_dir.join("pid"), std::process::id().to_string());
                    let _ = fs::write(lock_dir.join("timestamp"), now_secs.to_string());
                    return Ok(Self { dir: lock_dir });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    let owner = fs::read_to_string(lock_dir.join("pid")).unwrap_or_default();
                    let owner_trimmed = owner.trim();
                    let mut stale_remove_err: Option<std::io::Error> = None;
                    if is_lock_stale(&lock_dir, owner_trimmed) {
                        match remove_stale(&lock_dir) {
                            Ok(()) => continue,
                            Err(remove_err)
                                if remove_err.kind() == std::io::ErrorKind::NotFound =>
                            {
                                continue;
                            }
                            Err(remove_err) => {
                                // Removal failed (e.g. permissions or Windows sharing violation):
                                // fall through to timeout enforcement and exponential backoff
                                // instead of busy-spinning forever.
                                stale_remove_err = Some(remove_err);
                            }
                        }
                    }
                    let suffix = if owner_trimmed.is_empty() {
                        String::new()
                    } else {
                        format!(" by pid {owner_trimmed}")
                    };
                    let elapsed = started.elapsed();
                    if elapsed >= timeout {
                        let detail = stale_remove_err
                            .map(|remove_err| {
                                format!(" (failed to remove stale lock: {remove_err})")
                            })
                            .unwrap_or_default();
                        return Err(MiresError::Toolchain(format!(
                            "timed out after {}s waiting for sysroot `{key}` lock held{suffix}{detail}",
                            timeout.as_secs()
                        )));
                    }
                    if !logged_wait {
                        eprintln!(
                            "cargo-mires: sysroot `{key}` is being built{suffix}; waiting for lock..."
                        );
                        logged_wait = true;
                    }
                    let remaining = timeout.saturating_sub(elapsed);
                    thread::sleep(poll.min(remaining));
                    poll = (poll * 2).min(KEY_LOCK_MAX_POLL);
                }
                Err(err) => {
                    return Err(io_err(
                        format!("failed to acquire sysroot lock `{}`", lock_dir.display()),
                        err,
                    ));
                }
            }
        }
    }
}

impl Drop for KeyLock {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn lock_age(lock_dir: &Path) -> Option<Duration> {
    if let Ok(raw) = fs::read_to_string(lock_dir.join("timestamp")) {
        if let Ok(secs) = raw.trim().parse::<u64>() {
            let created = UNIX_EPOCH + Duration::from_secs(secs);
            return SystemTime::now().duration_since(created).ok();
        }
    }
    let meta = fs::metadata(lock_dir).ok()?;
    let modified = meta.modified().ok()?;
    SystemTime::now().duration_since(modified).ok()
}

fn is_lock_stale(lock_dir: &Path, owner_pid: &str) -> bool {
    if owner_pid.is_empty() {
        return lock_age(lock_dir).is_some_and(|age| age >= EMPTY_LOCK_STALE_AGE);
    }
    if is_pid_stale(owner_pid) {
        return true;
    }
    lock_age(lock_dir).is_some_and(|age| age >= FALLBACK_LOCK_STALE_AGE)
}

#[cfg(unix)]
fn is_pid_stale(pid: &str) -> bool {
    if !pid.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    Command::new("kill")
        .args(["-0", pid])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| !status.success())
}

#[cfg(windows)]
fn is_pid_stale(pid: &str) -> bool {
    if !pid.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    let filter = format!("PID eq {pid}");
    let Ok(output) = Command::new("tasklist")
        .args(["/FI", &filter, "/FO", "CSV", "/NH"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
    else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let quoted_pid = format!(",\"{pid}\",");
    !stdout.contains(&quoted_pid)
}

#[cfg(not(any(unix, windows)))]
fn is_pid_stale(_pid: &str) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_profile_and_emit_args_matching_shell_script() {
        for profile in [
            "js-profile=dev",
            "js-profile=release",
            "js-profile=release-fast",
            "js-profile=release-speed",
            "js-profile=release-size",
        ] {
            assert_eq!(
                normalize_sysroot_emit_args(profile, PanicMode::Unwind),
                "",
                "{profile} (unwind)"
            );
            assert_eq!(
                normalize_sysroot_emit_args(profile, PanicMode::Abort),
                "",
                "{profile} (abort)"
            );
        }
        assert_eq!(
            normalize_sysroot_emit_args(
                "js-opt=on js-minify=on js-opt-passes=link-dedup,sroa js-modules=esm",
                PanicMode::Abort
            ),
            ""
        );
        assert_eq!(
            normalize_sysroot_emit_args("js-profile=unknown", PanicMode::Unwind),
            "js-profile=unknown"
        );
        assert_eq!(
            normalize_sysroot_emit_args("js-profile=report", PanicMode::Unwind),
            "js-profile=report"
        );
    }

    #[test]
    fn compute_sysroot_key_partitions_panic_and_opt_modes() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let dylib = repo_root
            .join("target/release")
            .join(toolchain::current_dylib_filename());
        if !dylib.is_file() {
            return;
        }
        let channel = crate::sysroot::read_pinned_channel(repo_root);
        let spec = repo_root.join("targets/mires32-unwind.json");

        let cases = [
            ("js-profile=dev", PanicMode::Unwind, PanicFmt::Full, None),
            ("js-profile=dev", PanicMode::Abort, PanicFmt::Full, None),
            (
                "js-profile=release-speed",
                PanicMode::Unwind,
                PanicFmt::Full,
                None,
            ),
            (
                "js-profile=release-size",
                PanicMode::Unwind,
                PanicFmt::Full,
                None,
            ),
            (
                "js-profile=release-speed",
                PanicMode::Abort,
                PanicFmt::Full,
                None,
            ),
            (
                "js-profile=release-speed",
                PanicMode::Abort,
                PanicFmt::Minimal,
                None,
            ),
            (
                "js-profile=release-size",
                PanicMode::Unwind,
                PanicFmt::Minimal,
                None,
            ),
            (
                "js-profile=dev",
                PanicMode::Unwind,
                PanicFmt::Full,
                Some(mires_config::RustOptLevel::Oz),
            ),
        ];

        let mut unwind_full_profile_keys = Vec::new();
        let mut abort_full_key = None;
        let mut abort_minimal_key = None;
        let mut unwind_minimal_key = None;
        let mut unwind_full_oz_key = None;
        for (raw_args, panic, panic_fmt, rust_opt_level) in cases {
            let panic_target = match panic {
                PanicMode::Abort => PanicTarget::Abort,
                PanicMode::Unwind => PanicTarget::Unwind {
                    target_spec: Some(spec.as_path()),
                },
            };
            let rust_key = compute_sysroot_key(&SysrootKeyInput {
                sources_root: repo_root,
                dylib_path: &dylib,
                channel: &channel,
                panic_target,
                panic_fmt,
                emit_args_raw: raw_args,
                rust_opt_level,
            })
            .unwrap();

            if panic == PanicMode::Unwind && panic_fmt == PanicFmt::Full && rust_opt_level.is_none()
            {
                unwind_full_profile_keys.push(rust_key.clone());
            }
            if panic == PanicMode::Abort && panic_fmt == PanicFmt::Full {
                abort_full_key = Some(rust_key.clone());
            }
            if panic == PanicMode::Abort && panic_fmt == PanicFmt::Minimal {
                abort_minimal_key = Some(rust_key.clone());
            }
            if panic == PanicMode::Unwind && panic_fmt == PanicFmt::Minimal {
                unwind_minimal_key = Some(rust_key.clone());
            }
            if rust_opt_level == Some(mires_config::RustOptLevel::Oz) {
                unwind_full_oz_key = Some(rust_key);
            }
        }

        // All valid profiles share a single sysroot per (panic mode, panic_fmt, rust_opt_level).
        assert_eq!(unwind_full_profile_keys.len(), 3);
        assert!(unwind_full_profile_keys.windows(2).all(|w| w[0] == w[1]));
        // Distinct panic modes, panic_fmt levels, and rust opt levels produce distinct keys.
        assert_ne!(unwind_full_profile_keys.first(), abort_full_key.as_ref());
        assert_ne!(abort_full_key, abort_minimal_key);
        assert_ne!(
            unwind_full_profile_keys.first(),
            unwind_minimal_key.as_ref()
        );
        assert_ne!(
            unwind_full_profile_keys.first(),
            unwind_full_oz_key.as_ref()
        );
    }

    #[test]
    fn sysroot_rustflags_always_check_cfg_and_gate_minimal_cfg() {
        let dylib_sha = Sha256Hex::parse(&"0123456789abcdef".repeat(4)).unwrap();
        let req_full = SysrootBuildRequest {
            sources_root: Path::new("/mires"),
            cache_root: Path::new("/mires/build"),
            sysroots_dir: Path::new("/mires/build/sysroots"),
            dylib_path: Path::new("/mires/target/release/librustc_codegen_mires.dylib"),
            dylib_sha256: &dylib_sha,
            channel: "nightly",
            panic_target: PanicTarget::Abort,
            panic_fmt: PanicFmt::Full,
            emit_args_raw: "js-profile=release-speed",
            rust_opt_level: None,
            clean: false,
            verbose: false,
        };
        let full_flags = build_sysroot_rustflags(&req_full, "");
        assert!(full_flags.contains(&"--check-cfg=cfg(mires_panic_fmt_minimal)".to_owned()));
        assert!(!full_flags.contains(&"mires_panic_fmt_minimal".to_owned()));

        let req_min = SysrootBuildRequest {
            panic_fmt: PanicFmt::Minimal,
            rust_opt_level: Some(RustOptLevel::Oz),
            ..req_full
        };
        let min_flags = build_sysroot_rustflags(&req_min, "");
        assert!(min_flags.contains(&"--check-cfg=cfg(mires_panic_fmt_minimal)".to_owned()));
        assert!(min_flags
            .windows(2)
            .any(|w| w == ["--cfg", "mires_panic_fmt_minimal"]));
        assert!(min_flags.contains(&"-Copt-level=z".to_owned()));
    }

    #[test]
    fn sysroot_rustflags_absolutizes_relative_dylib_path() {
        let dylib_sha = Sha256Hex::parse(&"0123456789abcdef".repeat(4)).unwrap();
        let rel_dylib = PathBuf::from("dist")
            .join("stage")
            .join("librustc_codegen_mires.so");
        let req = SysrootBuildRequest {
            sources_root: Path::new("/mires"),
            cache_root: Path::new("/mires/build"),
            sysroots_dir: Path::new("/mires/build/sysroots"),
            dylib_path: &rel_dylib,
            dylib_sha256: &dylib_sha,
            channel: "nightly",
            panic_target: PanicTarget::Abort,
            panic_fmt: PanicFmt::Full,
            emit_args_raw: "",
            rust_opt_level: None,
            clean: false,
            verbose: false,
        };
        let flags = build_sysroot_rustflags(&req, "");
        let backend_flag = flags
            .iter()
            .find_map(|f| f.strip_prefix("-Zcodegen-backend="))
            .expect("missing -Zcodegen-backend flag");
        let backend_path = Path::new(backend_flag);
        assert!(
            backend_path.is_absolute(),
            "expected absolute codegen-backend path, got `{backend_flag}`"
        );
        assert!(
            backend_path.ends_with(&rel_dylib),
            "expected `{backend_flag}` to end with `{}`",
            rel_dylib.display()
        );
    }

    #[test]
    fn find_newest_rlib_supports_legacy_deps_and_build_unit_out_layouts() {
        let base = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-rlib").unwrap();
        let legacy_release = base.path().join("legacy");
        let legacy_deps = legacy_release.join("deps");
        fs::create_dir_all(&legacy_deps).unwrap();
        let legacy_core = legacy_deps.join("libcore-0123456789abcdef.rlib");
        fs::write(&legacy_core, b"rlib").unwrap();
        assert_eq!(
            find_newest_rlib(&legacy_release, "libcore-"),
            Some(legacy_core)
        );

        let modern_release = base.path().join("modern");
        let modern_core_out = modern_release
            .join("build")
            .join("core")
            .join("0123456789abcdef")
            .join("out");
        let modern_cb_out = modern_release
            .join("build")
            .join("compiler_builtins")
            .join("fedcba9876543210")
            .join("out");
        fs::create_dir_all(&modern_core_out).unwrap();
        fs::create_dir_all(&modern_cb_out).unwrap();
        let modern_core = modern_core_out.join("libcore-0123456789abcdef.rlib");
        let modern_cb = modern_cb_out.join("libcompiler_builtins-fedcba9876543210.rlib");
        fs::write(&modern_core, b"rlib").unwrap();
        fs::write(&modern_cb, b"rlib").unwrap();
        assert_eq!(
            find_newest_rlib(&modern_release, "libcore-"),
            Some(modern_core)
        );
        assert_eq!(
            find_newest_rlib(&modern_release, "libcompiler_builtins-"),
            Some(modern_cb)
        );
        assert_eq!(find_newest_rlib(&modern_release, "liballoc-"), None);
    }

    #[test]
    fn key_lock_waits_for_concurrent_holder_and_reclaims_stale_locks() {
        let base =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-keylock").unwrap();
        let locks = base.path().join(".locks");

        // 1. Concurrent waiter blocks until the first lock drops, then acquires cleanly.
        let held = KeyLock::acquire_with_timeout(&locks, "k-wait", Duration::from_secs(2)).unwrap();
        let locks_clone = locks.clone();
        let waiter = thread::spawn(move || {
            KeyLock::acquire_with_timeout(&locks_clone, "k-wait", Duration::from_secs(5))
        });
        thread::sleep(Duration::from_millis(120));
        drop(held);
        let acquired = waiter.join().unwrap().expect("waiter should acquire lock");
        drop(acquired);

        // 2. Active lock exceeding timeout errors with a timeout message.
        let _active =
            KeyLock::acquire_with_timeout(&locks, "k-timeout", Duration::from_secs(2)).unwrap();
        let err = KeyLock::acquire_with_timeout(&locks, "k-timeout", Duration::from_millis(120))
            .err()
            .expect("expected timeout error");
        assert!(
            err.to_string().contains("timed out"),
            "unexpected error: {err}"
        );

        // 3. Stale timestamped lock (e.g. crashed Windows/Unix process) is reclaimed immediately.
        let stale_dir = locks.join("k-stale");
        fs::create_dir_all(&stale_dir).unwrap();
        fs::write(stale_dir.join("pid"), std::process::id().to_string()).unwrap();
        fs::write(stale_dir.join("timestamp"), "1").unwrap();
        let reclaimed =
            KeyLock::acquire_with_timeout(&locks, "k-stale", Duration::from_millis(200))
                .expect("stale lock must be reclaimed");
        drop(reclaimed);
    }

    #[test]
    fn key_lock_stale_remove_failure_backs_off_and_times_out_boundedly() {
        let base = TempDirGuard::create_unique(
            &std::env::temp_dir(),
            "cargo-mires-keylock-stale-remove-fail",
        )
        .unwrap();
        let locks = base.path().join(".locks");
        let stale_dir = locks.join("k-stuck-stale");
        fs::create_dir_all(&stale_dir).unwrap();
        fs::write(stale_dir.join("pid"), std::process::id().to_string()).unwrap();
        fs::write(stale_dir.join("timestamp"), "1").unwrap();

        // 1. Persistent removal failure must back off and time out instead of spinning forever.
        let mut attempts = 0usize;
        let err = KeyLock::acquire_with_timeout_and_remover(
            &locks,
            "k-stuck-stale",
            Duration::from_millis(180),
            |_| {
                attempts += 1;
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "simulated sharing violation",
                ))
            },
        )
        .err()
        .expect("persistent stale-lock removal failure must time out");
        let msg = err.to_string();
        assert!(msg.contains("timed out"), "unexpected error: {msg}");
        assert!(
            msg.contains("simulated sharing violation"),
            "expected removal failure context in error: {msg}"
        );
        // Initial poll is 50ms then 100ms, so 180ms should allow only a handful of retries,
        // proving exponential backoff ran instead of a hot spin loop.
        assert!(
            (2..=10).contains(&attempts),
            "expected bounded backoff attempts, got {attempts}"
        );

        // 2. Transient removal failure followed by success (or NotFound race) recovers cleanly.
        let mut transient_attempts = 0usize;
        let recovered = KeyLock::acquire_with_timeout_and_remover(
            &locks,
            "k-stuck-stale",
            Duration::from_secs(2),
            |dir| {
                transient_attempts += 1;
                if transient_attempts == 1 {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "transient lock",
                    ))
                } else {
                    fs::remove_dir_all(dir)?;
                    Err(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "already removed by peer",
                    ))
                }
            },
        )
        .expect("transient removal failure must recover once directory is removed");
        assert_eq!(transient_attempts, 2);
        drop(recovered);
    }
}
