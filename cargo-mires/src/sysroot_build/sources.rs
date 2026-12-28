//! Rust `library/` source syncing, patch application, and `rustc -vV` identity probing.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use crate::cli::PanicMode;
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::patch;
use crate::sysroot::scrub_cargo_env;
use crate::toolchain;

use super::remove_if_exists;

pub(super) fn locate_rust_src_library(channel: &str) -> Result<PathBuf> {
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
pub(super) fn sync_library_sources(src: &Path, dst: &Path) -> Result<()> {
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

pub(super) fn apply_all_patches(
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

const RUSTC_IDENTITY_CACHE_SCHEMA: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
struct RustcIdentityCacheEntry {
    schema: u32,
    rustc_path: String,
    len: u64,
    mtime_secs: u64,
    mtime_nanos: u32,
    identity: String,
}

pub(super) fn query_rustc_identity_cached(
    channel: &str,
    cache_root: Option<&Path>,
) -> Result<String> {
    let rustc_bin = toolchain::locate_rustup_rustc_bin(channel);
    query_rustc_identity_cached_with(channel, rustc_bin.as_deref(), cache_root, || {
        query_rustc_identity(channel)
    })
}

pub(super) fn query_rustc_identity_cached_with<F>(
    channel: &str,
    rustc_bin: Option<&Path>,
    cache_root: Option<&Path>,
    query_fn: F,
) -> Result<String>
where
    F: FnOnce() -> Result<String>,
{
    let Some((rustc_path, cache_root)) = rustc_bin.zip(cache_root) else {
        return query_fn();
    };

    let Ok(meta) = fs::metadata(rustc_path) else {
        return query_fn();
    };
    let len = meta.len();
    let Some((mtime_secs, mtime_nanos)) = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| (d.as_secs(), d.subsec_nanos()))
    else {
        return query_fn();
    };

    let canon_path = crate::util::canonicalize_clean(rustc_path);
    let canon_str = canon_path.to_string_lossy().into_owned();
    let mut key_material = Vec::with_capacity(32 + channel.len() + canon_str.len());
    key_material.extend_from_slice(b"rustc-identity-v1\0");
    key_material.extend_from_slice(channel.as_bytes());
    key_material.push(0);
    key_material.extend_from_slice(canon_str.as_bytes());
    let key_hash = mires_config::sha256_bytes(&key_material);
    let cache_file = cache_root
        .join("sha256-cache")
        .join(format!("rustc-id-{}.json", &key_hash.as_str()[..24]));

    if let Ok(raw) = fs::read_to_string(&cache_file) {
        if let Ok(entry) = serde_json::from_str::<RustcIdentityCacheEntry>(&raw) {
            if entry.schema == RUSTC_IDENTITY_CACHE_SCHEMA
                && entry.rustc_path == canon_str
                && entry.len == len
                && entry.mtime_secs == mtime_secs
                && entry.mtime_nanos == mtime_nanos
                && !entry.identity.is_empty()
            {
                return Ok(entry.identity);
            }
        }
    }

    let identity = query_fn()?;
    let entry = RustcIdentityCacheEntry {
        schema: RUSTC_IDENTITY_CACHE_SCHEMA,
        rustc_path: canon_str,
        len,
        mtime_secs,
        mtime_nanos,
        identity: identity.clone(),
    };
    if let Ok(serialized) = serde_json::to_vec(&entry) {
        if crate::util::write_file_atomic(&cache_file, &serialized).is_err() {
            // Read-only cache directory: proceed without persisting cache entry.
        }
    }
    Ok(identity)
}

pub(super) fn query_rustc_identity(channel: &str) -> Result<String> {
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
