//! `mires-config` defines cache identity. The CLI serializes competing builds
//! of the same key and stages the sysroot before publishing it to readers.

mod lock;
mod sources;

#[cfg(test)]
mod tests;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use mires_config::{PanicTarget, RustOptLevel, Sha256Hex, SysrootKeyInput};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cli::{PanicFmt, PanicMode};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::sysroot::scrub_cargo_env;
use crate::toolchain;
use crate::util::{collect_cargo_artifact_dirs, target_rustflags_env_name, TempDirGuard};

use lock::KeyLock;
use sources::{
    apply_all_patches, locate_rust_src_library, query_rustc_identity_cached, sync_library_sources,
};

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

const SYSROOT_KEY_CACHE_SCHEMA: u32 = 1;
const SYSROOT_KEY_CACHE_RACY_WINDOW: Duration = Duration::from_secs(2);

#[derive(Debug, Serialize, Deserialize)]
struct SysrootKeyCacheEntry {
    schema: u32,
    lookup_key: String,
    source_stat_digest: String,
    sysroot_key: String,
}

#[cfg(test)]
pub fn compute_sysroot_key(input: &SysrootKeyInput<'_>) -> Result<Sha256Hex> {
    let rustc_identity = query_rustc_identity_cached(input.channel, None)?;
    mires_config::compute_sysroot_key(input, &rustc_identity).map_err(MiresError::Toolchain)
}

pub fn compute_sysroot_key_with_dylib_sha(
    input: &SysrootKeyInput<'_>,
    dylib_sha256: &Sha256Hex,
    cache_root: Option<&Path>,
) -> Result<Sha256Hex> {
    let rustc_identity = query_rustc_identity_cached(input.channel, cache_root)?;
    compute_sysroot_key_with_identity_cached_at(
        input,
        dylib_sha256,
        &rustc_identity,
        cache_root,
        SystemTime::now(),
        || {
            mires_config::compute_sysroot_key_with_dylib_sha(input, dylib_sha256, &rustc_identity)
                .map_err(MiresError::Toolchain)
        },
    )
}

fn compute_sysroot_key_with_identity_cached_at<F>(
    input: &SysrootKeyInput<'_>,
    dylib_sha256: &Sha256Hex,
    rustc_identity: &str,
    cache_root: Option<&Path>,
    now: SystemTime,
    recompute_fn: F,
) -> Result<Sha256Hex>
where
    F: FnOnce() -> Result<Sha256Hex>,
{
    let Some(cache_root) = cache_root else {
        return recompute_fn();
    };

    let stat_digest = compute_sysroot_sources_stat_digest(input, now);
    let lookup_key = compute_sysroot_key_lookup_id(input, dylib_sha256, rustc_identity);
    let cache_file = cache_root
        .join("sha256-cache")
        .join(format!("sysroot-key-{}.json", &lookup_key.as_str()[..24]));

    if let Some(ref digest) = stat_digest {
        if let Ok(raw) = fs::read_to_string(&cache_file) {
            if let Ok(entry) = serde_json::from_str::<SysrootKeyCacheEntry>(&raw) {
                if entry.schema == SYSROOT_KEY_CACHE_SCHEMA
                    && entry.lookup_key == lookup_key.as_str()
                    && entry.source_stat_digest == digest.as_str()
                {
                    if let Ok(cached_key) = Sha256Hex::parse(&entry.sysroot_key) {
                        return Ok(cached_key);
                    }
                }
            }
        }
    }

    let computed = recompute_fn()?;
    if let Some(digest) = stat_digest {
        let entry = SysrootKeyCacheEntry {
            schema: SYSROOT_KEY_CACHE_SCHEMA,
            lookup_key: lookup_key.as_str().to_owned(),
            source_stat_digest: digest.as_str().to_owned(),
            sysroot_key: computed.as_str().to_owned(),
        };
        if let Ok(serialized) = serde_json::to_vec(&entry) {
            if crate::util::write_file_atomic(&cache_file, &serialized).is_err() {
                // Read-only cache directory: proceed without persisting cache entry.
            }
        }
    }
    Ok(computed)
}

fn compute_sysroot_key_lookup_id(
    input: &SysrootKeyInput<'_>,
    dylib_sha256: &Sha256Hex,
    rustc_identity: &str,
) -> Sha256Hex {
    let sources_canon = crate::util::canonicalize_clean(input.sources_root);
    let spec_canon = match input.panic_target {
        PanicTarget::Unwind {
            target_spec: Some(spec),
        } => crate::util::canonicalize_clean(spec)
            .to_string_lossy()
            .into_owned(),
        PanicTarget::Unwind { target_spec: None } | PanicTarget::Abort => String::new(),
    };
    let normalized_args = mires_config::normalized_emit_args_str(input.emit_args_raw);
    let rust_opt = input.rust_opt_level.map_or("default", RustOptLevel::as_str);

    let mut hasher = Sha256::new();
    for part in [
        "sysroot-key-cache-v1",
        &sources_canon.to_string_lossy(),
        input.channel,
        rustc_identity,
        dylib_sha256.as_str(),
        input.panic_target.target_name(),
        &spec_canon,
        input.panic_fmt.as_str(),
        &normalized_args,
        rust_opt,
    ] {
        hasher.update(part.as_bytes());
        hasher.update([0u8]);
    }
    let digest: [u8; 32] = hasher.finalize().into();
    Sha256Hex::from_digest_bytes(&digest)
}

/// Compute a lightweight stat-only digest over `patches/`, `mires-std/`, `mires-test/`, `targets/`
/// (and any explicit unwind target spec) without reading file contents.
///
/// Returns `None` (failing closed to full SHA-256 recomputation) if any watched file cannot be
/// stat'd or was modified within the racy filesystem timestamp window.
fn compute_sysroot_sources_stat_digest(
    input: &SysrootKeyInput<'_>,
    now: SystemTime,
) -> Option<Sha256Hex> {
    let mut entries: Vec<(String, u64, u64, u32)> = Vec::new();
    let root = input.sources_root;

    // 1. `patches/*.patch` and `patches/unwind/*.patch`
    collect_patch_stat_entries("patches", &root.join("patches"), now, &mut entries)?;
    collect_patch_stat_entries(
        "patches/unwind",
        &root.join("patches").join("unwind"),
        now,
        &mut entries,
    )?;

    // 2. `mires-std/` and `mires-test/` (`Cargo.toml` + `src/**/*.rs`)
    collect_crate_stat_entries(root, "mires-std", now, &mut entries)?;
    collect_crate_stat_entries(root, "mires-test", now, &mut entries)?;

    // 3. `targets/` (all regular files)
    let targets_dir = root.join("targets");
    if targets_dir.is_dir() {
        collect_tree_stat_entries("targets", &targets_dir, false, now, &mut entries)?;
    }

    // 4. Explicit unwind target spec (if supplied, possibly outside `targets/`)
    if let PanicTarget::Unwind {
        target_spec: Some(spec),
    } = input.panic_target
    {
        let (len, secs, nanos) = stat_settled_file(spec, now)?;
        let canon = crate::util::canonicalize_clean(spec);
        entries.push((
            format!("explicit-spec:{}", canon.to_string_lossy()),
            len,
            secs,
            nanos,
        ));
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut hasher = Sha256::new();
    hasher.update(b"sysroot-stat-v1\0");
    for (rel, len, secs, nanos) in entries {
        hasher.update(rel.as_bytes());
        hasher.update([0u8]);
        hasher.update(len.to_le_bytes());
        hasher.update(secs.to_le_bytes());
        hasher.update(nanos.to_le_bytes());
    }
    let digest: [u8; 32] = hasher.finalize().into();
    Some(Sha256Hex::from_digest_bytes(&digest))
}

fn stat_settled_file(path: &Path, now: SystemTime) -> Option<(u64, u64, u32)> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let modified = meta.modified().ok()?;
    let age = now.duration_since(modified).ok()?;
    if age < SYSROOT_KEY_CACHE_RACY_WINDOW {
        return None;
    }
    let since_epoch = modified.duration_since(UNIX_EPOCH).ok()?;
    Some((
        meta.len(),
        since_epoch.as_secs(),
        since_epoch.subsec_nanos(),
    ))
}

fn collect_patch_stat_entries(
    prefix: &str,
    dir: &Path,
    now: SystemTime,
    out: &mut Vec<(String, u64, u64, u32)>,
) -> Option<()> {
    if !dir.is_dir() {
        return Some(());
    }
    let read_dir = fs::read_dir(dir).ok()?;
    for entry in read_dir {
        let entry = entry.ok()?;
        let name = entry.file_name();
        let name_str = name.to_str()?;
        if name_str.starts_with('.') || !name_str.ends_with(".patch") {
            continue;
        }
        let path = entry.path();
        if path.is_file() {
            let (len, secs, nanos) = stat_settled_file(&path, now)?;
            out.push((format!("{prefix}/{name_str}"), len, secs, nanos));
        }
    }
    Some(())
}

fn collect_crate_stat_entries(
    sources_root: &Path,
    crate_dir_name: &str,
    now: SystemTime,
    out: &mut Vec<(String, u64, u64, u32)>,
) -> Option<()> {
    let dir = sources_root.join(crate_dir_name);
    let manifest = dir.join("Cargo.toml");
    if manifest.is_file() {
        let (len, secs, nanos) = stat_settled_file(&manifest, now)?;
        out.push((format!("{crate_dir_name}/Cargo.toml"), len, secs, nanos));
    }
    let src_dir = dir.join("src");
    if src_dir.is_dir() {
        collect_tree_stat_entries(&format!("{crate_dir_name}/src"), &src_dir, true, now, out)?;
    }
    Some(())
}

fn collect_tree_stat_entries(
    root_prefix: &str,
    root_dir: &Path,
    rs_only: bool,
    now: SystemTime,
    out: &mut Vec<(String, u64, u64, u32)>,
) -> Option<()> {
    let mut stack: Vec<(String, PathBuf)> = vec![(root_prefix.to_owned(), root_dir.to_path_buf())];
    while let Some((prefix, dir)) = stack.pop() {
        let read_dir = fs::read_dir(&dir).ok()?;
        for entry in read_dir {
            let entry = entry.ok()?;
            let ft = entry.file_type().ok()?;
            let name = entry.file_name();
            let name_str = name.to_str()?;
            let rel = format!("{prefix}/{name_str}");
            let path = entry.path();
            if ft.is_dir() {
                if !name_str.starts_with('.') && name_str != "target" {
                    stack.push((rel, path));
                }
            } else if ft.is_file() {
                if rs_only && !name_str.ends_with(".rs") {
                    continue;
                }
                let (len, secs, nanos) = stat_settled_file(&path, now)?;
                out.push((rel, len, secs, nanos));
            } else if ft.is_symlink() {
                let meta = fs::metadata(&path).ok()?;
                if meta.is_dir() {
                    if !name_str.starts_with('.') && name_str != "target" {
                        stack.push((rel, path));
                    }
                } else if meta.is_file() {
                    if rs_only && !name_str.ends_with(".rs") {
                        continue;
                    }
                    let (len, secs, nanos) = stat_settled_file(&path, now)?;
                    out.push((rel, len, secs, nanos));
                }
            }
        }
    }
    Some(())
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

/// Build or reuse a keyed Mires sysroot.
///
/// Callers ensure the pinned rustup channel is installed beforehand; when a sysroot build is
/// actually triggered on a cache miss, this function also ensures the `rust-src` component.
pub fn build_sysroot_native(req: &SysrootBuildRequest<'_>) -> Result<PathBuf> {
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
        Some(req.cache_root),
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
    flags.push("-Ccodegen-units=8".to_owned());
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

    let staging = SysrootStagingContext {
        install_dir: &install_dir,
        install_lib: &install_lib,
        target_arg,
        normalized_args,
        key,
    };

    let mires_std_lib_rs = req
        .sources_root
        .join("mires-std")
        .join("src")
        .join("lib.rs");
    if mires_std_lib_rs.is_file() {
        compile_mires_sysroot_crate(
            req,
            &staging,
            &MiresSysrootCrate {
                crate_name: "std",
                package_label: "mires-std",
                lib_rs: &mires_std_lib_rs,
            },
        )?;
    }

    let mires_test_lib_rs = req
        .sources_root
        .join("mires-test")
        .join("src")
        .join("lib.rs");
    if mires_test_lib_rs.is_file() {
        compile_mires_sysroot_crate(
            req,
            &staging,
            &MiresSysrootCrate {
                crate_name: "test",
                package_label: "mires-test",
                lib_rs: &mires_test_lib_rs,
            },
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

struct SysrootStagingContext<'a> {
    install_dir: &'a Path,
    install_lib: &'a Path,
    target_arg: &'a str,
    normalized_args: &'a str,
    key: &'a Sha256Hex,
}

struct MiresSysrootCrate<'a> {
    crate_name: &'a str,
    package_label: &'a str,
    lib_rs: &'a Path,
}

fn compile_mires_sysroot_crate(
    req: &SysrootBuildRequest<'_>,
    staging: &SysrootStagingContext<'_>,
    krate: &MiresSysrootCrate<'_>,
) -> Result<()> {
    let crate_name = krate.crate_name;
    let package_label = krate.package_label;
    let panic = req.panic_target.panic_mode();
    if req.verbose {
        eprintln!("cargo-mires: building sysroot crate `{crate_name}` ({package_label})...");
    }
    let hash = staging.key.prefix(16);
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
        .arg(staging.target_arg);
    if panic == PanicMode::Unwind {
        cmd.arg("-Zunstable-options");
    }
    let dylib_abs = abs_dylib_path(req.dylib_path);
    cmd.arg("--sysroot")
        .arg(staging.install_dir)
        .arg(format!("-Zcodegen-backend={}", dylib_abs.display()))
        .arg("-Zinline-mir")
        .arg(format!("-Cpanic={}", panic.as_str()))
        .arg("-Ccodegen-units=8")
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

    for arg in staging.normalized_args.split_whitespace() {
        cmd.arg(format!("-Cllvm-args={arg}"));
    }
    cmd.arg("--out-dir")
        .arg(staging.install_lib)
        .arg(krate.lib_rs)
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

    let expected_rlib = staging
        .install_lib
        .join(format!("lib{crate_name}-{hash}.rlib"));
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

fn stdio_for_verbose(verbose: bool) -> Stdio {
    if verbose {
        Stdio::inherit()
    } else {
        Stdio::null()
    }
}

pub(super) fn remove_if_exists(path: &Path) -> Result<()> {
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
