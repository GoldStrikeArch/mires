//! Pure-Rust sysroot cache key computation and native sysroot builder.
//!
//! Replaces `scripts/sysroot-cache.sh` and `scripts/build_sysroot.sh` with 100%
//! pure Rust so `cargo-mires` builds and caches sysroots identically on macOS,
//! Linux, and Windows with zero `bash`, `rsync`, or external `patch` tools.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use crate::cli::{PanicFmt, PanicMode, Profile};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::patch;
use crate::sysroot::{scrub_cargo_env, sha256_file};
use crate::toolchain;

/// Inputs needed to compute a sysroot cache key (matching `scripts/sysroot-cache.sh`).
#[derive(Clone, Debug)]
pub struct SysrootKeyInput<'a> {
    pub sources_root: &'a Path,
    pub dylib_path: &'a Path,
    pub channel: &'a str,
    pub panic: PanicMode,
    pub panic_fmt: PanicFmt,
    pub target_spec: Option<&'a Path>,
    pub emit_args_raw: &'a str,
    pub rust_opt_level: Option<&'a str>,
}

/// Request to ensure or build a native sysroot on disk.
#[derive(Clone, Debug)]
pub struct SysrootBuildRequest<'a> {
    /// Directory containing `patches/`, `mires-std/`, and `targets/mires32-unwind.json`.
    pub sources_root: &'a Path,
    /// Directory under which `sysroot-cache/<key>/` scratch builds are stored.
    pub cache_root: &'a Path,
    /// Directory under which final `<key>/` sysroots are installed.
    pub sysroots_dir: &'a Path,
    pub dylib_path: &'a Path,
    pub dylib_sha256: &'a str,
    pub channel: &'a str,
    pub target_spec: Option<&'a Path>,
    pub panic: PanicMode,
    pub emit_args_raw: &'a str,
    pub rust_opt_level: Option<&'a str>,
    pub clean: bool,
    pub verbose: bool,
}

/// Normalize emit-affecting backend options identically to `scripts/sysroot-cache.sh`.
pub fn normalize_sysroot_emit_args(raw: &str, _panic: PanicMode) -> String {
    mires_config::normalized_emit_args_str(raw)
}

/// Compute the 64-character SHA-256 sysroot cache key matching `scripts/sysroot-cache.sh` byte-for-byte.
pub fn compute_sysroot_key(input: &SysrootKeyInput<'_>) -> Result<String> {
    if !input.dylib_path.is_file() {
        return Err(MiresError::Toolchain(format!(
            "backend dylib not found at `{}`",
            input.dylib_path.display()
        )));
    }
    let spec_path = match input.panic {
        PanicMode::Unwind => {
            let spec = input.target_spec.map(Path::to_path_buf).unwrap_or_else(|| {
                input
                    .sources_root
                    .join("targets")
                    .join("mires32-unwind.json")
            });
            if !spec.is_file() {
                return Err(MiresError::Toolchain(format!(
                    "unwind panic mode requires target spec `{}`",
                    spec.display()
                )));
            }
            Some(spec)
        }
        PanicMode::Abort => None,
    };

    let backend_hash = sha256_file(input.dylib_path)?;
    let patches_hash = mires_config::patches_digest(&input.sources_root.join("patches"))
        .map_err(MiresError::Toolchain)?;
    let mires_std_hash = mires_config::mires_crate_digest(input.sources_root, "mires-std")
        .map_err(MiresError::Toolchain)?;
    let mires_test_hash = mires_config::mires_crate_digest(input.sources_root, "mires-test")
        .map_err(MiresError::Toolchain)?;
    let rustc_identity = query_rustc_identity(input.channel)?;
    let target = input.panic.target_name();
    let rust_opt = input.rust_opt_level.unwrap_or("default");
    let args = normalize_sysroot_emit_args(input.emit_args_raw, input.panic);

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
            mires_config::patches_digest(&input.sources_root.join("patches").join("unwind"))
                .map_err(MiresError::Toolchain)?;
        let _ = writeln!(material, "panic=unwind");
        let _ = writeln!(material, "target-spec={spec_hash}");
        let _ = writeln!(material, "unwind-patches={unwind_patches_hash}");
    }

    if input.panic_fmt == PanicFmt::Minimal {
        let _ = writeln!(material, "panic-fmt=minimal");
    }

    Ok(mires_config::sha256_bytes(material.as_bytes()))
}

/// Check whether a sysroot directory has all expected core libraries (`core`,
/// `compiler_builtins`, `alloc`, `std`, and `test`).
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

fn infer_default_panic_fmt(emit_args_raw: &str) -> PanicFmt {
    let mut profile: Option<Profile> = None;
    for token in emit_args_raw.split_whitespace() {
        if let Some(raw) = token.strip_prefix("js-profile=") {
            if let Some(parsed) = Profile::parse(raw) {
                profile = Some(parsed);
            }
        }
    }
    profile.map_or(PanicFmt::Full, PanicFmt::default_for_profile)
}

/// Build (or reuse) a keyed Mires sysroot in 100% pure Rust using the profile's default
/// panic formatting mode (`full` for `dev`, `minimal` for release profiles).
pub fn build_sysroot_native(req: &SysrootBuildRequest<'_>) -> Result<PathBuf> {
    build_sysroot_native_with_panic_fmt(req, infer_default_panic_fmt(req.emit_args_raw))
}

/// Build (or reuse) a keyed Mires sysroot in 100% pure Rust with an explicit [`PanicFmt`] mode.
pub fn build_sysroot_native_with_panic_fmt(
    req: &SysrootBuildRequest<'_>,
    panic_fmt: PanicFmt,
) -> Result<PathBuf> {
    if let Some(opt) = req.rust_opt_level {
        if !matches!(opt, "" | "0" | "1" | "2" | "3" | "s" | "z") {
            return Err(MiresError::Config(format!(
                "invalid rustc opt-level `{opt}`"
            )));
        }
    }

    toolchain::ensure_rustup_channel(req.channel, false, req.verbose)?;

    let target_name = req.panic.target_name();
    let normalized_args = normalize_sysroot_emit_args(req.emit_args_raw, req.panic);
    let rust_opt_str = req.rust_opt_level.unwrap_or("");
    let key = compute_sysroot_key(&SysrootKeyInput {
        sources_root: req.sources_root,
        dylib_path: req.dylib_path,
        channel: req.channel,
        panic: req.panic,
        panic_fmt,
        target_spec: req.target_spec,
        emit_args_raw: req.emit_args_raw,
        rust_opt_level: req.rust_opt_level,
    })?;

    let sysroot_dir = req.sysroots_dir.join(&key);
    let cache_dir = req.cache_root.join("sysroot-cache").join(&key);
    let stdlib_dir = cache_dir.join("stdlib");

    if !req.clean
        && keyed_sysroot_is_ready(
            &sysroot_dir,
            target_name,
            &key,
            &normalized_args,
            rust_opt_str,
            panic_fmt,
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
    let _lock = KeyLock::acquire(&lock_parent, &key)?;

    if req.clean {
        remove_if_exists(&cache_dir)?;
        remove_if_exists(&sysroot_dir)?;
    }

    // Re-check after acquiring lock in case another process just finished building this key.
    if !req.clean
        && keyed_sysroot_is_ready(
            &sysroot_dir,
            target_name,
            &key,
            &normalized_args,
            rust_opt_str,
            panic_fmt,
        )
    {
        return Ok(sysroot_dir);
    }

    eprintln!(
        "cargo-mires: building sysroot (target={target_name}, panic-fmt={panic_fmt}, key={}...)",
        &key[..12]
    );
    let started = Instant::now();

    let rust_src_library = locate_rust_src_library(req.channel)?;
    let dst_library = stdlib_dir.join("library");
    sync_library_sources(&rust_src_library, &dst_library)?;

    apply_all_patches(req.sources_root, &stdlib_dir, req.panic, req.verbose)?;

    let target_arg = resolve_target_arg(req.sources_root, req.target_spec, req.panic)?;
    compile_stdlib_crates(
        req,
        &stdlib_dir,
        &target_arg,
        target_name,
        &normalized_args,
        panic_fmt,
        &key,
    )?;

    let install_dir = stage_and_install_sysroot(
        req,
        &stdlib_dir,
        &sysroot_dir,
        &target_arg,
        target_name,
        &normalized_args,
        panic_fmt,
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
    panic_fmt: PanicFmt,
    key: &str,
) -> Result<()> {
    let core_manifest = stdlib_dir.join("library/core/Cargo.toml");
    let builtins_manifest =
        stdlib_dir.join("library/compiler-builtins/compiler-builtins/Cargo.toml");
    let alloc_manifest = stdlib_dir.join("library/alloc/Cargo.toml");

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
    if existing_stamp.trim() != key {
        remove_if_exists(&stdlib_dir.join("library/target"))?;
    }

    let rustflags_vec = build_sysroot_rustflags(req, normalized_args, panic_fmt);
    let target_env_var = format!(
        "CARGO_TARGET_{}_RUSTFLAGS",
        target_name
            .chars()
            .map(|c| match c {
                '-' | '.' => '_',
                other => other.to_ascii_uppercase(),
            })
            .collect::<String>()
    );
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
        if req.panic == PanicMode::Unwind {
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

    fs::write(&stamp_path, key.as_bytes())
        .map_err(|err| io_err(format!("failed to write `{}`", stamp_path.display()), err))?;
    Ok(())
}

fn build_sysroot_rustflags(
    req: &SysrootBuildRequest<'_>,
    normalized_args: &str,
    panic_fmt: PanicFmt,
) -> Vec<String> {
    let mut flags = Vec::new();
    if req.panic == PanicMode::Unwind {
        flags.push("-Zunstable-options".to_owned());
    }
    flags.push(format!("-Zcodegen-backend={}", req.dylib_path.display()));
    flags.push("-Zinline-mir".to_owned());
    flags.push(format!("-Cpanic={}", req.panic.as_str()));
    flags.push("-Zforce-unstable-if-unmarked".to_owned());
    flags.push("-Ccodegen-units=1".to_owned());
    flags.push("-Coverflow-checks=off".to_owned());
    flags.push("-Cdebug-assertions=off".to_owned());
    flags.push("-Cdebuginfo=0".to_owned());
    flags.push("--check-cfg=cfg(mires_panic_fmt_minimal)".to_owned());
    if panic_fmt == PanicFmt::Minimal {
        flags.push("--cfg".to_owned());
        flags.push("mires_panic_fmt_minimal".to_owned());
    }
    flags.push(format!("-Cllvm-args=js-producer={}", req.dylib_sha256));
    for arg in normalized_args.split_whitespace() {
        flags.push(format!("-Cllvm-args={arg}"));
    }
    if let Some(opt) = req.rust_opt_level.filter(|s| !s.is_empty()) {
        flags.push(format!("-Copt-level={opt}"));
    }
    flags
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal sysroot staging helper passes explicit paths and mode parameters"
)]
fn stage_and_install_sysroot(
    req: &SysrootBuildRequest<'_>,
    stdlib_dir: &Path,
    sysroot_dir: &Path,
    target_arg: &str,
    target_name: &str,
    normalized_args: &str,
    panic_fmt: PanicFmt,
    key: &str,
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
    let _staging_guard = TempDirCleanup(install_dir.clone());

    let install_lib = install_dir
        .join("lib")
        .join("rustlib")
        .join(target_name)
        .join("lib");
    fs::create_dir_all(&install_lib)
        .map_err(|err| io_err(format!("failed to create `{}`", install_lib.display()), err))?;

    let deps_dir = stdlib_dir
        .join("library/target")
        .join(target_name)
        .join("release/deps");

    for prefix in ["libcore-", "libcompiler_builtins-", "liballoc-"] {
        let newest = find_newest_rlib(&deps_dir, prefix).ok_or_else(|| {
            MiresError::Toolchain(format!(
                "expected `{prefix}*.rlib` in `{}` after sysroot build",
                deps_dir.display()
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
            panic_fmt,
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
            panic_fmt,
            key,
        )?;
    }

    let opt_str = req.rust_opt_level.unwrap_or("");
    fs::write(install_dir.join(".js-args"), normalized_args.as_bytes())
        .map_err(|err| io_err("failed to write `.js-args`", err))?;
    fs::write(install_dir.join(".rust-opt-level"), opt_str.as_bytes())
        .map_err(|err| io_err("failed to write `.rust-opt-level`", err))?;
    fs::write(install_dir.join(".cache-key"), key.as_bytes())
        .map_err(|err| io_err("failed to write `.cache-key`", err))?;
    fs::write(install_dir.join(".target"), target_name.as_bytes())
        .map_err(|err| io_err("failed to write `.target`", err))?;
    fs::write(
        install_dir.join(".panic-fmt"),
        panic_fmt.as_str().as_bytes(),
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

    Ok(sysroot_dir.to_path_buf())
}

#[allow(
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
    panic_fmt: PanicFmt,
    key: &str,
) -> Result<()> {
    if req.verbose {
        eprintln!("cargo-mires: building sysroot crate `{crate_name}` ({package_label})...");
    }
    let hash = &key[..16.min(key.len())];
    let opt_level = req.rust_opt_level.filter(|s| !s.is_empty()).unwrap_or("3");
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
    if req.panic == PanicMode::Unwind {
        cmd.arg("-Zunstable-options");
    }
    cmd.arg("--sysroot")
        .arg(install_dir)
        .arg(format!("-Zcodegen-backend={}", req.dylib_path.display()))
        .arg("-Zinline-mir")
        .arg(format!("-Cpanic={}", req.panic.as_str()))
        .arg("-Ccodegen-units=1")
        .arg("-Coverflow-checks=off")
        .arg("-Cdebug-assertions=off")
        .arg("-Cdebuginfo=0")
        .arg(format!("-Copt-level={opt_level}"))
        .arg("--check-cfg=cfg(mires_panic_fmt_minimal)");
    if panic_fmt == PanicFmt::Minimal {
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

fn find_newest_rlib(deps_dir: &Path, prefix: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(deps_dir).ok()?;
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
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
        if best.as_ref().is_none_or(|(best_t, _)| modified >= *best_t) {
            best = Some((modified, path));
        }
    }
    best.map(|(_, path)| path)
}

fn resolve_target_arg(
    sources_root: &Path,
    target_spec: Option<&Path>,
    panic: PanicMode,
) -> Result<String> {
    match panic {
        PanicMode::Abort => Ok(panic.target_name().to_owned()),
        PanicMode::Unwind => {
            let spec = target_spec
                .map(Path::to_path_buf)
                .unwrap_or_else(|| sources_root.join("targets/mires32-unwind.json"));
            if !spec.is_file() {
                return Err(MiresError::Toolchain(format!(
                    "unwind target spec not found at `{}`",
                    spec.display()
                )));
            }
            let canonical = fs::canonicalize(&spec).unwrap_or(spec);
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
    let library = sysroot.join("lib/rustlib/src/rust/library");
    if !library.join("core").is_dir() {
        return Err(MiresError::Toolchain(format!(
            "missing `rust-src` component for `{channel}` at `{}`; \
             run `rustup component add rust-src --toolchain {channel}`",
            library.display()
        )));
    }
    Ok(library)
}

/// Pure-Rust recursive directory sync mirroring `rsync -a --delete --exclude target/`.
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

struct KeyLock {
    dir: PathBuf,
}

impl KeyLock {
    fn acquire(lock_parent: &Path, key: &str) -> Result<Self> {
        fs::create_dir_all(lock_parent)
            .map_err(|err| io_err(format!("failed to create `{}`", lock_parent.display()), err))?;
        let lock_dir = lock_parent.join(key);
        if fs::create_dir(&lock_dir).is_err() {
            let owner = fs::read_to_string(lock_dir.join("pid")).unwrap_or_default();
            let owner_trimmed = owner.trim();
            if !owner_trimmed.is_empty() && is_pid_stale(owner_trimmed) {
                let _ = fs::remove_dir_all(&lock_dir);
                fs::create_dir(&lock_dir).map_err(|err| {
                    io_err(
                        format!("sysroot `{key}` is already being built (failed to reclaim lock)"),
                        err,
                    )
                })?;
            } else {
                let suffix = if owner_trimmed.is_empty() {
                    String::new()
                } else {
                    format!(" by pid {owner_trimmed}")
                };
                return Err(MiresError::Toolchain(format!(
                    "sysroot `{key}` is already being built{suffix}"
                )));
            }
        }
        let _ = fs::write(lock_dir.join("pid"), std::process::id().to_string());
        Ok(Self { dir: lock_dir })
    }
}

impl Drop for KeyLock {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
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

#[cfg(not(unix))]
fn is_pid_stale(_pid: &str) -> bool {
    false
}

struct TempDirCleanup(PathBuf);

impl Drop for TempDirCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_profile_and_emit_args_matching_shell_script() {
        for profile in [
            "js-profile=dev",
            "js-profile=release",
            "js-profile=release-speed",
            "js-profile=release-size",
            "js-profile=release-balanced",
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
                "js-opt=on js-minify=on js-cleanup=off js-opt-passes=link-dedup,sroa js-modules=esm",
                PanicMode::Abort
            ),
            ""
        );
        assert_eq!(
            normalize_sysroot_emit_args(
                "js-profile=release-speed js-names=mangled js-opt=on",
                PanicMode::Unwind
            ),
            "js-names=mangled"
        );
        assert_eq!(
            normalize_sysroot_emit_args("js-names=readable js-names=mangled", PanicMode::Abort),
            "js-names=mangled"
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
    #[cfg(unix)]
    fn compute_sysroot_key_matches_shell_script_byte_for_byte() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let script = repo_root.join("scripts/sysroot-cache.sh");
        let dylib = repo_root
            .join("target/release")
            .join(toolchain::current_dylib_filename());
        if !script.is_file() || !dylib.is_file() {
            return;
        }
        let channel = crate::sysroot::read_pinned_channel(repo_root);
        let spec = repo_root.join("targets/mires32-unwind.json");

        let cases = [
            ("js-profile=dev", PanicMode::Unwind, PanicFmt::Full, None),
            (
                "js-profile=dev",
                PanicMode::Abort,
                PanicFmt::Full,
                Some("full"),
            ),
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
                "js-profile=release-balanced",
                PanicMode::Abort,
                PanicFmt::Full,
                None,
            ),
            ("js-names=mangled", PanicMode::Unwind, PanicFmt::Full, None),
            (
                "js-profile=release-speed",
                PanicMode::Abort,
                PanicFmt::Minimal,
                Some("minimal"),
            ),
            (
                "js-profile=release-size",
                PanicMode::Unwind,
                PanicFmt::Minimal,
                Some("minimal"),
            ),
        ];

        let mut unwind_full_profile_keys = Vec::new();
        let mut abort_full_key = None;
        let mut abort_minimal_key = None;
        let mut unwind_minimal_key = None;
        for (raw_args, panic, panic_fmt, shell_panic_fmt) in cases {
            let rust_key = compute_sysroot_key(&SysrootKeyInput {
                sources_root: repo_root,
                dylib_path: &dylib,
                channel: &channel,
                panic,
                panic_fmt,
                target_spec: (panic == PanicMode::Unwind).then_some(spec.as_path()),
                emit_args_raw: raw_args,
                rust_opt_level: None,
            })
            .unwrap();

            if panic == PanicMode::Unwind
                && panic_fmt == PanicFmt::Full
                && raw_args.starts_with("js-profile=")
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

            let mut cmd = Command::new("bash");
            cmd.arg(&script)
                .arg("path")
                .current_dir(repo_root)
                .env("JS_EXTRA_ARGS", raw_args)
                .env("JSC_PANIC", panic.as_str())
                .env_remove("JSC_PANIC_FMT")
                .env_remove("JSC_SYSROOT_ARGS")
                .env_remove("JSC_RUST_OPT_LEVEL")
                .env_remove("JSC_TARGET")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            if let Some(env_fmt) = shell_panic_fmt {
                cmd.env("JSC_PANIC_FMT", env_fmt);
            }
            scrub_cargo_env(&mut cmd);

            let output = cmd.output().unwrap();
            assert!(
                output.status.success(),
                "sysroot-cache.sh failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let shell_path = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
            let shell_key = shell_path.file_name().unwrap().to_str().unwrap();

            assert_eq!(
                rust_key, shell_key,
                "key mismatch for args=`{raw_args}` panic={panic} panic_fmt={panic_fmt}"
            );
        }

        // All valid profiles share a single sysroot per (panic mode, panic_fmt).
        assert_eq!(unwind_full_profile_keys.len(), 3);
        assert!(unwind_full_profile_keys.windows(2).all(|w| w[0] == w[1]));
        // Minimal and Full panic formatting produce distinct cache keys in both abort and unwind.
        assert_ne!(abort_full_key, abort_minimal_key);
        assert_ne!(
            unwind_full_profile_keys.first(),
            unwind_minimal_key.as_ref()
        );
    }

    #[test]
    fn sysroot_rustflags_always_check_cfg_and_gate_minimal_cfg() {
        let req = SysrootBuildRequest {
            sources_root: Path::new("/mires"),
            cache_root: Path::new("/mires/build"),
            sysroots_dir: Path::new("/mires/build/sysroots"),
            dylib_path: Path::new("/mires/target/release/librustc_codegen_mires.dylib"),
            dylib_sha256: "deadbeef",
            channel: "nightly",
            target_spec: None,
            panic: PanicMode::Abort,
            emit_args_raw: "js-profile=release-speed",
            rust_opt_level: None,
            clean: false,
            verbose: false,
        };
        let full_flags = build_sysroot_rustflags(&req, "", PanicFmt::Full);
        assert!(full_flags.contains(&"--check-cfg=cfg(mires_panic_fmt_minimal)".to_owned()));
        assert!(!full_flags.contains(&"mires_panic_fmt_minimal".to_owned()));

        let min_flags = build_sysroot_rustflags(&req, "", PanicFmt::Minimal);
        assert!(min_flags.contains(&"--check-cfg=cfg(mires_panic_fmt_minimal)".to_owned()));
        assert!(min_flags
            .windows(2)
            .any(|w| w == ["--cfg", "mires_panic_fmt_minimal"]));

        assert_eq!(infer_default_panic_fmt("js-profile=dev"), PanicFmt::Full);
        assert_eq!(
            infer_default_panic_fmt("js-profile=release-speed"),
            PanicFmt::Minimal
        );
        assert_eq!(
            infer_default_panic_fmt("js-profile=release-size"),
            PanicFmt::Minimal
        );
        assert_eq!(infer_default_panic_fmt(""), PanicFmt::Full);
    }
}
