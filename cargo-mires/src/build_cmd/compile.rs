//! Cargo `rustc` invocation, Direct `rustc` Leaf Replay, and JSON artifact message extraction.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;

use crate::cli::{CargoSelection, UseClientMode};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::metadata::SelectedTarget;
use crate::sysroot::ToolchainInfo;
use crate::toolchain;
use crate::util::{target_rustflags_env_name, TempFileGuard};
use crate::wrapper::{self, CodegenConfig, ParentEnvSnapshot, WrapperConfig, WrapperMode};

use super::fingerprint::{
    apply_default_cargo_env, build_target_rustflags, collect_link_env_overrides, compute_build_fp,
    compute_link_fp, effective_cfgs, resolve_codegen_units,
};
use super::leaf_replay::{
    compute_plan_key_and_path, is_leaf_fastpath_enabled, record_leaf_plan, try_replay,
    LeafReplayIdentity, LeafReplayOutcome, PreBuildInputSnapshot,
};
use super::local_assets::discover_local_use_client_specifiers;
use super::plan::BuildPlan;

#[derive(Debug, Deserialize)]
struct CargoMessage {
    reason: String,
    #[serde(default)]
    package_id: String,
    #[serde(default)]
    target: Option<CargoArtifactTarget>,
    #[serde(default)]
    filenames: Vec<PathBuf>,
    #[serde(default)]
    executable: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct CargoArtifactTarget {
    name: String,
    #[serde(default)]
    kind: Vec<String>,
}

pub(super) const ENV_RSC_SPLIT: &str = "MIRES_RSC_SPLIT";
pub(super) const ENV_RSC_CLIENT_SPECIFIERS: &str = "MIRES_RSC_CLIENT_SPECIFIERS";
pub(super) const ENV_RSC_CLIENT_SPECIFIERS_FILE: &str = "MIRES_RSC_CLIENT_SPECIFIERS_FILE";
pub(super) const ENV_RSC_LOCAL_DIRS: &str = "MIRES_RSC_LOCAL_DIRS";

/// Byte threshold above which `MIRES_RSC_CLIENT_SPECIFIERS` is written to a file under `target_dir`
/// and passed via `MIRES_RSC_CLIENT_SPECIFIERS_FILE` to avoid OS `E2BIG` environment limits.
pub(super) const RSC_SPECIFIERS_INLINE_LIMIT_BYTES: usize = 2048;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum RscClientSpecifiersDelivery {
    Empty,
    Inline(String),
    File(PathBuf),
}

pub(super) fn prepare_rsc_client_specifiers_delivery(
    specifiers: &BTreeSet<String>,
    target_dir: &Path,
) -> Result<RscClientSpecifiersDelivery> {
    if specifiers.is_empty() {
        return Ok(RscClientSpecifiersDelivery::Empty);
    }
    let joined = specifiers
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join("\n");
    if joined.len() <= RSC_SPECIFIERS_INLINE_LIMIT_BYTES {
        return Ok(RscClientSpecifiersDelivery::Inline(joined));
    }
    let abs_target = if target_dir.is_relative() {
        env::current_dir()
            .map(|cwd| cwd.join(target_dir))
            .unwrap_or_else(|_| target_dir.to_path_buf())
    } else {
        target_dir.to_path_buf()
    };
    std::fs::create_dir_all(&abs_target).map_err(|err| {
        io_err(
            format!(
                "failed to create target directory `{}` for RSC client specifiers file",
                abs_target.display()
            ),
            err,
        )
    })?;
    let digest = mires_config::sha256_bytes(joined.as_bytes());
    let file_path = abs_target.join(format!(
        "mires-rsc-specifiers-{}.txt",
        &digest.as_str()[..16]
    ));
    let needs_write = std::fs::read(&file_path)
        .map(|existing| existing != joined.as_bytes())
        .unwrap_or(true);
    if needs_write {
        let tmp_path = abs_target.join(format!(
            ".mires-rsc-specifiers-{}-{}.tmp",
            &digest.as_str()[..16],
            std::process::id()
        ));
        std::fs::write(&tmp_path, joined.as_bytes()).map_err(|err| {
            io_err(
                format!(
                    "failed to write RSC client specifiers file `{}`",
                    tmp_path.display()
                ),
                err,
            )
        })?;
        if let Err(err) = std::fs::rename(&tmp_path, &file_path) {
            if std::fs::remove_file(&tmp_path).is_err() {
                // Best-effort cleanup of temp file after rename failure.
            }
            if std::fs::read(&file_path).ok().as_deref() != Some(joined.as_bytes()) {
                return Err(io_err(
                    format!(
                        "failed to install RSC client specifiers file `{}`",
                        file_path.display()
                    ),
                    err,
                ));
            }
        }
    }
    Ok(RscClientSpecifiersDelivery::File(file_path))
}

/// Collect link-affecting environment overrides including the build's RSC-split setting
/// (`MIRES_RSC_SPLIT=1` when `use_client` is active) so toggling `--use-client` invalidates
/// `mires_link_fp` without invalidating cached dependency `.rlib`s (`mires_build_fp`).
#[cfg(test)]
pub(super) fn effective_link_env_overrides(use_client: UseClientMode) -> Vec<(String, String)> {
    effective_link_env_overrides_with_specs(use_client, &BTreeSet::new())
}

fn rsc_split_env_value(use_client: UseClientMode) -> Option<&'static str> {
    match use_client {
        UseClientMode::Off => None,
        UseClientMode::Auto => Some("1"),
        UseClientMode::Always => Some("always"),
    }
}

pub(super) fn effective_link_env_overrides_with_specs(
    use_client: UseClientMode,
    client_specifiers: &BTreeSet<String>,
) -> Vec<(String, String)> {
    let mut overrides = collect_link_env_overrides();
    if let Some(mode_val) = rsc_split_env_value(use_client) {
        overrides.push((ENV_RSC_SPLIT.to_owned(), mode_val.to_owned()));
        if !client_specifiers.is_empty() {
            let joined = client_specifiers
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join("\n");
            overrides.push((ENV_RSC_CLIENT_SPECIFIERS.to_owned(), joined));
        }
    }
    overrides
}

/// Primary Cargo artifact path paired with the optional raw `rustc` output path (where sidecars
/// live).
pub(super) struct CompiledArtifactPaths {
    pub(super) artifact_path: PathBuf,
    pub(super) recorded_raw: Option<PathBuf>,
}

#[expect(
    clippy::too_many_lines,
    reason = "orchestrates RSC discovery, leaf replay, daemon wiring, and cargo rustc invocation in one linear build flow"
)]
pub(super) fn run_cargo_rustc(
    plan: &BuildPlan,
    toolchain: &ToolchainInfo,
    emit_args: &[String],
    link_args: &[String],
) -> Result<CompiledArtifactPaths> {
    let ctx = &plan.ctx;

    let rustflags_env = target_rustflags_env_name(toolchain.target.name());
    let existing_rustflags = env::var(&rustflags_env).ok();
    let global_rustflags = env::var("RUSTFLAGS").ok();
    let effective = effective_cfgs(
        &ctx.config.cfgs,
        existing_rustflags.as_deref(),
        global_rustflags.as_deref(),
    );

    let profile = ctx.config.profile();
    let codegen_units = resolve_codegen_units(profile);
    let (rsc_client_specifiers, rsc_local_dirs) = if ctx.config.use_client.is_enabled() {
        discover_local_use_client_specifiers(
            &ctx.package.manifest_dir,
            ctx.js_dir.as_deref(),
            &ctx.workspace_root,
            &ctx.config.out_dir,
        )
    } else {
        (BTreeSet::new(), Vec::new())
    };
    let link_env_overrides =
        effective_link_env_overrides_with_specs(ctx.config.use_client, &rsc_client_specifiers);
    let build_fp = compute_build_fp(
        toolchain,
        ctx.config.panic,
        emit_args,
        &effective,
        codegen_units,
    );
    let link_fp = compute_link_fp(toolchain, link_args, &link_env_overrides);

    let target_dir = plan
        .cargo
        .target_dir
        .as_deref()
        .unwrap_or(&ctx.target_directory);
    // Materialize any file-backed RSC client specifiers before leaf replay or Cargo runs so
    // direct `rustc` replay sees the same specifiers file on disk if it was cleaned externally.
    let rsc_specifiers_delivery = if ctx.config.use_client.is_enabled() {
        Some(prepare_rsc_client_specifiers_delivery(
            &rsc_client_specifiers,
            target_dir,
        )?)
    } else {
        None
    };
    let daemon_sock = crate::daemon_client::ensure_persistent_daemon(
        target_dir,
        &toolchain.mires_link_path,
        &toolchain.mires_link_sha256,
        plan.verbose,
    );

    let leaf_enabled = is_leaf_fastpath_enabled()
        && !ctx.package.has_build_script
        && !ctx.package.manifest_dir.join("build.rs").is_file();
    let invocation_cwd = env::current_dir().ok();
    let leaf_identity = invocation_cwd.as_deref().map(|cwd| LeafReplayIdentity {
        ctx,
        cargo: &plan.cargo,
        toolchain,
        target_dir,
        invocation_cwd: cwd,
        build_fp: &build_fp,
        link_fp: &link_fp,
        react_report: plan.react_report,
        verbose: plan.verbose,
    });
    let leaf_plan_slot = if leaf_enabled {
        leaf_identity
            .as_ref()
            .and_then(|id| compute_plan_key_and_path(id).map(|(k, p)| (id, k, p)))
    } else {
        None
    };

    if let Some((leaf_id, ref leaf_key, ref leaf_plan_path)) = leaf_plan_slot {
        match try_replay(leaf_id, leaf_key, leaf_plan_path, daemon_sock.as_deref()) {
            LeafReplayOutcome::Hit {
                artifact_path,
                raw_output_path,
            } => {
                return Ok(CompiledArtifactPaths {
                    artifact_path,
                    recorded_raw: Some(raw_output_path),
                });
            }
            LeafReplayOutcome::CompileFailed(err) => return Err(err),
            LeafReplayOutcome::Miss(reason) => {
                if plan.verbose {
                    eprintln!("cargo-mires (leaf-replay): falling back to cargo rustc ({reason})");
                }
            }
        }
    }

    let wrapper_exe = env::current_exe()
        .map_err(|err| io_err("failed to locate current `cargo-mires` executable", err))?;
    let record_file = TempFileGuard::new(temp_record_path(&ctx.package.name));
    let leaf_capture_guards = leaf_plan_slot.as_ref().map(|_| {
        let capture = temp_leaf_capture_path(&ctx.package.name);
        let multi = wrapper::leaf_capture_multi_marker(&capture);
        (TempFileGuard::new(capture), TempFileGuard::new(multi))
    });

    let target_rustflags =
        build_target_rustflags(existing_rustflags.as_deref(), Some(&build_fp), &effective);

    let mut cmd = toolchain::cargo_command_for_channel(&toolchain.channel);
    cmd.arg("rustc");
    if toolchain.target.is_json() {
        cmd.arg("-Z").arg("json-target-spec");
    }
    cmd.arg("--target")
        .arg(toolchain.target.rustc_arg().as_ref())
        .arg("--message-format=json-render-diagnostics")
        .arg("--manifest-path")
        .arg(&ctx.package.manifest_path)
        .arg("-p")
        .arg(&ctx.package.name);

    match &ctx.target {
        SelectedTarget::Lib { .. } => {
            cmd.arg("--lib").arg("--crate-type").arg("cdylib");
        }
        SelectedTarget::Bin { name } => {
            cmd.arg("--bin").arg(name);
        }
    }

    append_common_cargo_flags(&mut cmd, &plan.cargo, ctx.config.cargo_release());
    cmd.arg("--")
        .arg("--cfg")
        .arg(format!("mires_link_fp=\"{link_fp}\""));

    cmd.env("RUSTC_WRAPPER", &wrapper_exe)
        .env(&rustflags_env, &target_rustflags)
        .env(wrapper::ENV_WRAPPER_ACTIVE, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    if let Some((ref capture_guard, _)) = leaf_capture_guards {
        cmd.env(wrapper::ENV_LEAF_PLAN_OUT, capture_guard.path());
    } else {
        cmd.env_remove(wrapper::ENV_LEAF_PLAN_OUT);
    }
    if plan.react_report && env::var_os("MIRES_REACT_REPORT").is_none() {
        cmd.env("MIRES_REACT_REPORT", "manifest");
    }
    if let (Some(mode_val), Some(delivery)) = (
        rsc_split_env_value(ctx.config.use_client),
        rsc_specifiers_delivery,
    ) {
        cmd.env(ENV_RSC_SPLIT, mode_val);
        match delivery {
            RscClientSpecifiersDelivery::Empty => {
                cmd.env_remove(ENV_RSC_CLIENT_SPECIFIERS);
                cmd.env_remove(ENV_RSC_CLIENT_SPECIFIERS_FILE);
            }
            RscClientSpecifiersDelivery::Inline(joined) => {
                cmd.env(ENV_RSC_CLIENT_SPECIFIERS, joined);
                cmd.env_remove(ENV_RSC_CLIENT_SPECIFIERS_FILE);
            }
            RscClientSpecifiersDelivery::File(path) => {
                cmd.env_remove(ENV_RSC_CLIENT_SPECIFIERS);
                cmd.env(ENV_RSC_CLIENT_SPECIFIERS_FILE, path);
            }
        }
        if rsc_local_dirs.is_empty() {
            cmd.env_remove(ENV_RSC_LOCAL_DIRS);
        } else {
            let joined = rsc_local_dirs
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("\n");
            cmd.env(ENV_RSC_LOCAL_DIRS, joined);
        }
    } else {
        cmd.env_remove(ENV_RSC_SPLIT);
        cmd.env_remove(ENV_RSC_CLIENT_SPECIFIERS);
        cmd.env_remove(ENV_RSC_CLIENT_SPECIFIERS_FILE);
        cmd.env_remove(ENV_RSC_LOCAL_DIRS);
    }

    apply_default_cargo_env(&mut cmd, profile, Some(target_dir));
    if let Some(ref sock) = daemon_sock {
        cmd.env(crate::daemon_client::ENV_DAEMON_SOCK, sock);
    }

    // Snapshot the salted parent + command environment before spawning Cargo so the wrapper can
    // identify Cargo-injected `.cargo/config.toml` `[env]` variables without persisting plaintext
    // outer env values.
    let parent_env = leaf_plan_slot
        .as_ref()
        .map(|_| ParentEnvSnapshot::capture_for_command(&cmd));

    let dev_checks = !ctx.config.mode.is_release();
    let wrapper_config_json = WrapperConfig {
        mode: WrapperMode::Build {
            codegen: CodegenConfig {
                backend: toolchain.dylib_path.clone(),
                producer: toolchain.dylib_sha256.clone(),
                overflow_checks: dev_checks,
                debug_assertions: dev_checks,
                codegen_units,
                emit_args: emit_args.to_vec(),
                link_args: link_args.to_vec(),
                mires_link: toolchain.mires_link_path.clone(),
            },
            record_file: Some(record_file.path().to_path_buf()),
        },
        target: toolchain.target.clone(),
        sysroot: toolchain.sysroot_dir.clone(),
        panic: ctx.config.panic,
        cfgs: effective,
        verbose: plan.verbose,
        parent_env,
    }
    .to_env_json()?;
    cmd.env(wrapper::ENV_WRAPPER_CONFIG, &wrapper_config_json);

    // Capture pre-build timestamps and input file stamps BEFORE spawning `cargo rustc` so any
    // mid-build edit refuses recording (fail-closed TOCTOU protection).
    let pre_build_snapshot = leaf_plan_slot.as_ref().map(|(leaf_id, _, plan_path)| {
        PreBuildInputSnapshot::capture_before_cargo(leaf_id, plan_path)
    });

    let output = cmd
        .output()
        .map_err(|err| io_err("failed to invoke `cargo rustc`", err))?;

    if !output.status.success() {
        return Err(command_failed(
            "cargo rustc",
            format!("exited with {}", output.status),
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let artifact_path = extract_artifact_from_cargo_messages(&stdout, &ctx.package.id, &ctx.target)
        .ok_or_else(|| {
            MiresError::Build(format!(
                "`cargo rustc` succeeded but no program artifact was reported for `{}` ({})",
                ctx.package.name,
                ctx.target.name()
            ))
        })?;

    let recorded_raw = fs::read_to_string(record_file.path())
        .ok()
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| !p.as_os_str().is_empty());

    if let (Some((leaf_id, ref leaf_key, ref leaf_plan_path)), Some((ref capture_guard, _))) =
        (&leaf_plan_slot, &leaf_capture_guards)
    {
        let recorded = record_leaf_plan(
            leaf_id,
            leaf_key,
            leaf_plan_path,
            capture_guard.path(),
            &artifact_path,
            pre_build_snapshot.as_ref(),
        );
        if plan.verbose && recorded {
            eprintln!(
                "cargo-mires (leaf-replay): recorded leaf compile plan at {}",
                leaf_plan_path.display()
            );
        }
    }

    Ok(CompiledArtifactPaths {
        artifact_path,
        recorded_raw,
    })
}

pub(super) fn append_common_cargo_flags(
    cmd: &mut Command,
    cargo: &CargoSelection,
    cargo_release: bool,
) {
    if cargo_release {
        cmd.arg("--release");
    }
    if let Some(target_dir) = &cargo.target_dir {
        cmd.arg("--target-dir").arg(target_dir);
    }
    if cargo.no_default_features {
        cmd.arg("--no-default-features");
    }
    if cargo.all_features {
        cmd.arg("--all-features");
    }
    for feat in &cargo.features {
        cmd.arg("--features").arg(feat);
    }
}

/// Extract the primary compiled program artifact path from Cargo's JSON message stream.
pub fn extract_artifact_from_cargo_messages(
    stdout: &str,
    package_id: &str,
    target: &SelectedTarget,
) -> Option<PathBuf> {
    let mut fallback: Option<PathBuf> = None;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<CargoMessage>(trimmed) else {
            continue;
        };
        if msg.reason != "compiler-artifact" {
            continue;
        }

        let pkg_matches = msg.package_id == package_id
            || msg.target.as_ref().is_some_and(|t| t.name == target.name());
        if !pkg_matches {
            continue;
        }

        let target_matches = msg.target.as_ref().is_none_or(|t| match target {
            SelectedTarget::Lib { name } => {
                t.name == *name
                    && t.kind
                        .iter()
                        .any(|k| matches!(k.as_str(), "cdylib" | "dylib" | "lib"))
            }
            SelectedTarget::Bin { name } => t.name == *name && t.kind.iter().any(|k| k == "bin"),
        });

        let candidate = msg.executable.or_else(|| {
            msg.filenames
                .iter()
                .find(|p| is_program_artifact_file(p))
                .cloned()
        });

        if let Some(path) = candidate {
            if msg.package_id == package_id && target_matches {
                return Some(path);
            }
            fallback = Some(path);
        }
    }

    fallback
}

fn is_program_artifact_file(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("wasm" | "js" | "mjs")
    )
}

fn temp_record_path(package_name: &str) -> PathBuf {
    temp_build_file("record", package_name, "txt")
}

fn temp_leaf_capture_path(package_name: &str) -> PathBuf {
    temp_build_file("leaf-capture", package_name, "json")
}

fn temp_build_file(kind: &str, package_name: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let safe_name: String = package_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    env::temp_dir().join(format!(
        "cargo-mires-{kind}-{safe_name}-{}-{nanos}.{ext}",
        std::process::id()
    ))
}
