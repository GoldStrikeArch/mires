//! Fail-closed direct `rustc` leaf replay bypassing `rustup`, `cargo`, and `RUSTC_WRAPPER`
//! on leaf-only source edits.
//!
//! After a normal `cargo rustc` succeeds for a single leaf program target without a `build.rs`,
//! `cargo-mires` atomically records a [`LeafCompilePlan`] under
//! `<target_dir>/mires-leaf-cache/<key>.json`. On subsequent builds, if every toolchain,
//! fingerprint, manifest, `--extern` / `-L`, non-leaf path dependency, external `.d`, and
//! leaf auto-target invariant still holds, `cargo-mires` executes the resolved `rustc` binary
//! directly (or reuses the cached artifact immediately when zero inputs changed), falling back
//! cleanly to Cargo on any mismatch or unexpected I/O error.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mires_config::Sha256Hex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cli::CargoSelection;
use crate::daemon_client::ENV_DAEMON_SOCK;
use crate::error::{command_failed, MiresError};
use crate::metadata::{
    self, default_cargo_home_dir, scan_src_auto_targets, PackageContext, SelectedTarget,
};
use crate::sysroot::ToolchainInfo;
use crate::toolchain;
use crate::util::{append_ext, canonicalize_clean, write_file_atomic};
use crate::wrapper::{
    self, leaf_capture_multi_marker, ProgramOutputPaths, WrapperLeafCapture, ENV_LEAF_PLAN_OUT,
    ENV_WRAPPER_ACTIVE, ENV_WRAPPER_CONFIG,
};

/// Environment variable disabling the direct `rustc` leaf replay fast path (`1` / `true`).
pub(crate) const ENV_NO_LEAF_FASTPATH: &str = "MIRES_NO_LEAF_FASTPATH";

const LEAF_PLAN_SCHEMA: u32 = 3;
const LEAF_CACHE_DIR_NAME: &str = "mires-leaf-cache";
const RACY_MTIME_WINDOW: Duration = Duration::from_secs(2);

/// Returns `true` when `MIRES_NO_LEAF_FASTPATH` is set to a truthy value.
pub(crate) fn is_leaf_fastpath_disabled() -> bool {
    is_leaf_fastpath_disabled_value(env::var(ENV_NO_LEAF_FASTPATH).ok().as_deref())
}

pub(crate) fn is_leaf_fastpath_disabled_value(raw: Option<&str>) -> bool {
    raw.is_some_and(|val| {
        let trimmed = val.trim();
        if trimmed.is_empty() {
            return false;
        }
        mires_config::parse_env_bool(trimmed).unwrap_or(true)
    })
}

/// Result of attempting a direct `rustc` leaf replay before invoking Cargo.
#[derive(Debug)]
pub(crate) enum LeafReplayOutcome {
    /// Direct `rustc` (or zero-change cache hit) produced up-to-date artifacts.
    Hit {
        artifact_path: PathBuf,
        raw_output_path: PathBuf,
    },
    /// Validation succeeded, `rustc` ran directly, and the user's leaf crate failed to compile
    /// (real diagnostic already streamed to stderr — do not redundantly re-run Cargo).
    CompileFailed(MiresError),
    /// Fail-closed miss; caller should invoke `cargo rustc` normally.
    Miss(&'static str),
}

/// Inputs required to compute the leaf replay key and validate or record a [`LeafCompilePlan`].
pub(crate) struct LeafReplayIdentity<'a> {
    pub(crate) ctx: &'a PackageContext,
    pub(crate) cargo: &'a CargoSelection,
    pub(crate) toolchain: &'a ToolchainInfo,
    pub(crate) target_dir: &'a Path,
    pub(crate) build_fp: &'a str,
    pub(crate) link_fp: &'a str,
    pub(crate) react_report: bool,
    pub(crate) verbose: bool,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(crate) struct LeafPathStamp {
    pub(crate) path: PathBuf,
    pub(crate) kind: LeafStampKind,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(crate) enum LeafStampKind {
    Absent,
    File {
        len: u64,
        mtime_secs: u64,
        mtime_nanos: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        racy_sha256: Option<String>,
    },
    Dir {
        mtime_secs: u64,
        mtime_nanos: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        racy_entries: Option<Vec<String>>,
    },
}

/// Persisted fail-closed plan for direct `rustc` leaf replay.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(crate) struct LeafCompilePlan {
    pub(crate) schema: u32,
    pub(crate) cache_key: String,
    pub(crate) build_fp: String,
    pub(crate) link_fp: String,
    pub(crate) mires_link_sha256: Sha256Hex,
    pub(crate) dylib_sha256: Sha256Hex,
    pub(crate) sysroot_dir: PathBuf,
    pub(crate) rustc_bin: PathBuf,
    pub(crate) cwd: PathBuf,
    pub(crate) argv: Vec<String>,
    pub(crate) env: BTreeMap<String, String>,
    pub(crate) raw_output_path: PathBuf,
    pub(crate) cargo_expected_path: PathBuf,
    pub(crate) uplifted_artifact_path: PathBuf,
    pub(crate) dep_info_path: PathBuf,
    pub(crate) extern_stamps: Vec<LeafPathStamp>,
    pub(crate) non_leaf_dep_stamps: Vec<LeafPathStamp>,
    pub(crate) manifest_stamps: Vec<LeafPathStamp>,
    pub(crate) leaf_crate_dir: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) leaf_extra_src_root: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) leaf_extra_src_dir: Option<PathBuf>,
    pub(crate) leaf_src_targets: Vec<String>,
    pub(crate) leaf_dep_stamps: Vec<LeafPathStamp>,
    pub(crate) env_deps: BTreeMap<String, Option<String>>,
    #[serde(default)]
    pub(crate) non_leaf_env_deps: BTreeMap<String, Option<String>>,
    pub(crate) output_stamps: Vec<LeafPathStamp>,
    pub(crate) has_parts_dir: bool,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ParsedDepInfo {
    pub(crate) paths: Vec<PathBuf>,
    pub(crate) env_deps: BTreeMap<String, Option<String>>,
}

/// Compute the deterministic sidecar path `<target_dir>/mires-leaf-cache/<key[..24]>.json`
/// and full SHA-256 cache key for this build identity.
pub(crate) fn compute_plan_key_and_path(id: &LeafReplayIdentity<'_>) -> (String, PathBuf) {
    let env_map = collect_key_affecting_env();
    let key = compute_leaf_cache_key(id, &env_map);
    let path = id
        .target_dir
        .join(LEAF_CACHE_DIR_NAME)
        .join(format!("{}.json", &key.as_str()[..24]));
    (key.as_str().to_owned(), path)
}

fn collect_key_affecting_env() -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (k, v) in env::vars() {
        if v.is_empty() {
            continue;
        }
        if matches!(
            k.as_str(),
            "CARGO_MAKEFLAGS"
                | "RUSTC_WRAPPER"
                | "RUSTC_WORKSPACE_WRAPPER"
                | ENV_WRAPPER_ACTIVE
                | ENV_WRAPPER_CONFIG
                | ENV_LEAF_PLAN_OUT
                | ENV_NO_LEAF_FASTPATH
                | ENV_DAEMON_SOCK
                | wrapper::ENV_LINK_WRAPPER
                | wrapper::ENV_REAL_JSC_LINK
                | wrapper::ENV_TEST_CRATE_NAME
        ) {
            continue;
        }
        if k.starts_with("CARGO_")
            || k.starts_with("RUSTC_")
            || k.starts_with("MIRES_")
            || k == "RUSTFLAGS"
            || k == "RUSTUP_TOOLCHAIN"
            || k == "RUSTC"
        {
            out.insert(k, v);
        }
    }
    out
}

fn compute_leaf_cache_key(
    id: &LeafReplayIdentity<'_>,
    env_map: &BTreeMap<String, String>,
) -> Sha256Hex {
    let mut hasher = Sha256::new();
    let manifest_canon = canonicalize_clean(&id.ctx.package.manifest_path);
    let target_dir_canon = canonicalize_clean(id.target_dir);
    let target_kind = match &id.ctx.target {
        SelectedTarget::Lib { .. } => "lib",
        SelectedTarget::Bin { .. } => "bin",
    };

    for part in [
        "mires-leaf-replay-v1",
        &manifest_canon.to_string_lossy(),
        &id.ctx.package.id,
        &id.ctx.package.name,
        target_kind,
        id.ctx.target.name(),
        if id.ctx.config.cargo_release() {
            "release"
        } else {
            "dev"
        },
        if id.cargo.no_default_features {
            "no-default-features"
        } else {
            "default-features"
        },
        if id.cargo.all_features {
            "all-features"
        } else {
            "selected-features"
        },
        id.toolchain.channel.as_str(),
        id.toolchain.target.name(),
        id.toolchain.target.rustc_arg().as_ref(),
        id.build_fp,
        id.link_fp,
        if id.react_report {
            "react-report=on"
        } else {
            "react-report=off"
        },
        &target_dir_canon.to_string_lossy(),
    ] {
        hasher.update(part.as_bytes());
        hasher.update([0u8]);
    }
    hasher.update((id.cargo.features.len() as u64).to_le_bytes());
    for feat in &id.cargo.features {
        hasher.update(feat.as_bytes());
        hasher.update([0u8]);
    }
    hasher.update((env_map.len() as u64).to_le_bytes());
    for (k, v) in env_map {
        hasher.update(k.as_bytes());
        hasher.update(b"=");
        hasher.update(v.as_bytes());
        hasher.update([0u8]);
    }
    let digest: [u8; 32] = hasher.finalize().into();
    Sha256Hex::from_digest_bytes(&digest)
}

/// Attempt to satisfy this build via Direct `rustc` Leaf Replay (or instant zero-change hit)
/// without spawning Cargo. Always fails closed to [`LeafReplayOutcome::Miss`] on any ambiguity.
pub(crate) fn try_replay(
    id: &LeafReplayIdentity<'_>,
    cache_key: &str,
    plan_path: &Path,
    daemon_sock: Option<&Path>,
) -> LeafReplayOutcome {
    if is_leaf_fastpath_disabled() {
        return LeafReplayOutcome::Miss("disabled via MIRES_NO_LEAF_FASTPATH");
    }
    try_replay_at(
        id,
        cache_key,
        plan_path,
        daemon_sock,
        SystemTime::now(),
        None,
    )
}

pub(crate) fn try_replay_at(
    id: &LeafReplayIdentity<'_>,
    cache_key: &str,
    plan_path: &Path,
    daemon_sock: Option<&Path>,
    now: SystemTime,
    live_env_override: Option<&BTreeMap<String, String>>,
) -> LeafReplayOutcome {
    if id.ctx.package.has_build_script || id.ctx.package.manifest_dir.join("build.rs").is_file() {
        return LeafReplayOutcome::Miss("leaf crate has build.rs");
    }

    let Ok(raw) = fs::read(plan_path) else {
        return LeafReplayOutcome::Miss("no cached leaf plan");
    };
    let Ok(mut plan) = serde_json::from_slice::<LeafCompilePlan>(&raw) else {
        return LeafReplayOutcome::Miss("corrupt leaf plan JSON");
    };

    if let Err(reason) = validate_plan_for_replay(&plan, id, cache_key, now, live_env_override) {
        return LeafReplayOutcome::Miss(reason);
    }

    if can_skip_rustc_unchanged(&plan, now, live_env_override) {
        if id.verbose {
            eprintln!(
                "cargo-mires (leaf-replay): zero-change hit for `{}` ({})",
                id.ctx.package.name,
                plan.uplifted_artifact_path.display()
            );
        }
        return LeafReplayOutcome::Hit {
            artifact_path: plan.uplifted_artifact_path,
            raw_output_path: plan.raw_output_path,
        };
    }

    if id.verbose {
        eprintln!(
            "cargo-mires (leaf-replay): direct rustc replay for `{}` via {}",
            id.ctx.package.name,
            plan.rustc_bin.display()
        );
    }

    match execute_direct_rustc(&plan, daemon_sock, live_env_override) {
        DirectRustcResult::Success => {}
        DirectRustcResult::CompileFailed(err) => return LeafReplayOutcome::CompileFailed(err),
        DirectRustcResult::SpawnFailed => {
            return LeafReplayOutcome::Miss("direct rustc failed to spawn");
        }
    }

    let paths = ProgramOutputPaths {
        raw_output: plan.raw_output_path.clone(),
        cargo_expected: plan.cargo_expected_path.clone(),
    };
    let Some(actual_raw) = wrapper::bridge_program_output(&paths) else {
        return LeafReplayOutcome::Miss("direct rustc produced no raw artifact");
    };
    if actual_raw != plan.raw_output_path || !plan.raw_output_path.is_file() {
        return LeafReplayOutcome::Miss("raw artifact path mismatch after direct rustc");
    }
    if hard_link_or_copy(&plan.raw_output_path, &plan.uplifted_artifact_path).is_err() {
        return LeafReplayOutcome::Miss("failed to uplift direct rustc output");
    }

    // Refresh `.d`-derived stamps and output stamps after a successful direct replay so newly
    // added `mod` files, `include_str!` external files, and `# env-dep:` variables are tracked
    // on the next build.
    let after_now = SystemTime::now();
    if refresh_plan_after_replay(&mut plan, after_now) {
        if let Ok(serialized) = serde_json::to_vec(&plan) {
            if write_file_atomic(plan_path, &serialized).is_err() {
                // Best-effort refresh; existing plan stays valid or safely re-runs rustc.
            }
        }
    }

    LeafReplayOutcome::Hit {
        artifact_path: plan.uplifted_artifact_path,
        raw_output_path: plan.raw_output_path,
    }
}

fn validate_plan_for_replay(
    plan: &LeafCompilePlan,
    id: &LeafReplayIdentity<'_>,
    expected_key: &str,
    now: SystemTime,
    live_env_override: Option<&BTreeMap<String, String>>,
) -> std::result::Result<(), &'static str> {
    if plan.schema != LEAF_PLAN_SCHEMA {
        return Err("leaf plan schema mismatch");
    }
    if plan.cache_key != expected_key {
        return Err("leaf plan cache key mismatch");
    }
    if plan.build_fp != id.build_fp || plan.link_fp != id.link_fp {
        return Err("build_fp or link_fp mismatch");
    }
    if plan.mires_link_sha256 != id.toolchain.mires_link_sha256
        || plan.dylib_sha256 != id.toolchain.dylib_sha256
    {
        return Err("compiler binary digest mismatch");
    }
    if plan.sysroot_dir != id.toolchain.sysroot_dir {
        return Err("sysroot_dir mismatch");
    }
    if !plan.rustc_bin.is_file() {
        return Err("rustc_bin missing");
    }
    if !plan.cwd.is_dir() {
        return Err("recorded cwd missing");
    }
    if !plan.dep_info_path.is_file() {
        return Err("dep-info .d file missing");
    }

    if plan.manifest_stamps.is_empty() || !validate_leaf_stamps(&plan.manifest_stamps, now, false) {
        return Err("manifest stamp changed");
    }
    if !validate_leaf_stamps(&plan.extern_stamps, now, false) {
        return Err("extern or search-dir artifact changed");
    }
    if !validate_leaf_stamps(&plan.non_leaf_dep_stamps, now, false) {
        return Err("non-leaf dependency or external .d file changed");
    }
    if !non_leaf_env_deps_still_match(&plan.non_leaf_env_deps, live_env_override) {
        return Err("non-leaf dependency env var changed");
    }

    // Re-parse the live `.d` file and ensure every external (non-leaf) file it currently lists
    // is accounted for in `non_leaf_dep_stamps` (defends against stale or externally rewritten `.d`).
    let Ok(dep_text) = fs::read_to_string(&plan.dep_info_path) else {
        return Err("failed to read live .d dep-info file");
    };
    let Some(parsed_dep) = parse_dep_info_content(&dep_text) else {
        return Err("failed to parse live .d dep-info file");
    };
    let leaf_dir_canon = canonicalize_clean(&plan.leaf_crate_dir);
    let tracked_external: BTreeSet<PathBuf> = plan
        .non_leaf_dep_stamps
        .iter()
        .chain(plan.manifest_stamps.iter())
        .map(|s| s.path.clone())
        .collect();
    let leaf_scope = LeafSrcScope {
        crate_dir: &leaf_dir_canon,
        extra_src_root: plan.leaf_extra_src_root.as_deref(),
        extra_src_dir: plan.leaf_extra_src_dir.as_deref(),
    };
    for raw_dep in &parsed_dep.paths {
        let resolved = resolve_against_base(raw_dep, &plan.cwd);
        let canon = canonicalize_clean(&resolved);
        if !leaf_scope.owns(&canon) && !tracked_external.contains(&canon) {
            return Err("live .d file contains untracked external dependency");
        }
    }

    let Some(current_targets) = scan_src_auto_targets(&plan.leaf_crate_dir.join("src")) else {
        return Err("failed to scan leaf src auto-targets");
    };
    if current_targets.to_sorted_paths() != plan.leaf_src_targets {
        return Err("leaf crate auto-target set changed");
    }

    Ok(())
}

fn can_skip_rustc_unchanged(
    plan: &LeafCompilePlan,
    now: SystemTime,
    live_env_override: Option<&BTreeMap<String, String>>,
) -> bool {
    if plan.leaf_dep_stamps.is_empty() || plan.output_stamps.is_empty() {
        return false;
    }
    if !plan.raw_output_path.is_file() || !plan.uplifted_artifact_path.is_file() {
        return false;
    }
    if plan.has_parts_dir {
        let Some(parts_dir) = parts_dir_for_raw(&plan.raw_output_path) else {
            return false;
        };
        if !parts_dir.is_dir() {
            return false;
        }
    }
    if !validate_leaf_stamps(&plan.output_stamps, now, true) {
        return false;
    }
    if !validate_leaf_stamps(&plan.leaf_dep_stamps, now, true) {
        return false;
    }
    env_deps_still_match(&plan.env_deps, &plan.env, live_env_override)
}

fn read_live_env_var(
    key: &str,
    live_env_override: Option<&BTreeMap<String, String>>,
) -> Option<String> {
    if let Some(overrides) = live_env_override {
        overrides.get(key).cloned()
    } else {
        env::var(key).ok()
    }
}

fn non_leaf_env_deps_still_match(
    non_leaf_env_deps: &BTreeMap<String, Option<String>>,
    live_env_override: Option<&BTreeMap<String, String>>,
) -> bool {
    for (key, expected) in non_leaf_env_deps {
        let actual = read_live_env_var(key, live_env_override);
        if actual.as_ref() != expected.as_ref() {
            return false;
        }
    }
    true
}

fn env_deps_still_match(
    env_deps: &BTreeMap<String, Option<String>>,
    plan_env: &BTreeMap<String, String>,
    live_env_override: Option<&BTreeMap<String, String>>,
) -> bool {
    for (key, expected) in env_deps {
        let effective = if let Some(val) = plan_env.get(key) {
            Some(val.clone())
        } else {
            read_live_env_var(key, live_env_override)
        };
        if effective.as_ref() != expected.as_ref() {
            return false;
        }
    }
    true
}

enum DirectRustcResult {
    Success,
    CompileFailed(MiresError),
    SpawnFailed,
}

fn execute_direct_rustc(
    plan: &LeafCompilePlan,
    daemon_sock: Option<&Path>,
    live_env_override: Option<&BTreeMap<String, String>>,
) -> DirectRustcResult {
    let direct_args = rewrite_argv_for_direct_rustc(&plan.argv);
    let mut cmd = Command::new(&plan.rustc_bin);
    cmd.args(&direct_args)
        .current_dir(&plan.cwd)
        .env_remove(ENV_WRAPPER_ACTIVE)
        .env_remove(ENV_WRAPPER_CONFIG)
        .env_remove(ENV_LEAF_PLAN_OUT)
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .env_remove("CARGO_MAKEFLAGS")
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());

    if let Some(overrides) = live_env_override {
        for (k, v) in overrides {
            cmd.env(k, v);
        }
    }
    for (k, v) in &plan.env {
        cmd.env(k, v);
    }

    if let Some(sock) = daemon_sock {
        cmd.env(ENV_DAEMON_SOCK, sock);
    } else if env::var_os(ENV_DAEMON_SOCK).is_none_or(|v| v.is_empty()) {
        cmd.env_remove(ENV_DAEMON_SOCK);
    }

    match cmd.status() {
        Ok(status) if status.success() => DirectRustcResult::Success,
        Ok(status) => DirectRustcResult::CompileFailed(command_failed(
            "rustc",
            format!("exited with {status}"),
        )),
        Err(_) => DirectRustcResult::SpawnFailed,
    }
}

/// Strip Cargo's JSON-diagnostic flags (`--error-format=json`, `--json=...`,
/// `--diagnostic-width=...`) and select `--error-format=human` so direct `rustc` streams clean
/// human-rendered errors/warnings directly to stderr.
pub(crate) fn rewrite_argv_for_direct_rustc(argv: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(argv.len() + 1);
    let mut index = 0;
    while index < argv.len() {
        let arg = argv[index].as_str();
        if arg == "--error-format" || arg == "--json" || arg == "--diagnostic-width" {
            index += 2;
            continue;
        }
        if arg.starts_with("--error-format=")
            || arg.starts_with("--json=")
            || arg.starts_with("--diagnostic-width=")
        {
            index += 1;
            continue;
        }
        out.push(argv[index].clone());
        index += 1;
    }
    out.push("--error-format=human".to_owned());
    out
}

/// Finalize and atomically persist a [`LeafCompilePlan`] after a successful `cargo rustc` run.
///
/// Silently declines (fail-closed, returning `false`) if any recording invariant cannot be
/// proven (e.g., `build.rs` present, multiple program targets invoked, missing/malformed `.d`,
/// missing `--extern` artifact, or unreadable non-leaf dependency).
pub(crate) fn record_leaf_plan(
    id: &LeafReplayIdentity<'_>,
    cache_key: &str,
    plan_path: &Path,
    capture_path: &Path,
    uplifted_artifact_path: &Path,
) -> bool {
    if is_leaf_fastpath_disabled() {
        return false;
    }
    record_leaf_plan_at(
        id,
        cache_key,
        plan_path,
        capture_path,
        uplifted_artifact_path,
        None,
        SystemTime::now(),
    )
}

pub(crate) fn record_leaf_plan_at(
    id: &LeafReplayIdentity<'_>,
    cache_key: &str,
    plan_path: &Path,
    capture_path: &Path,
    uplifted_artifact_path: &Path,
    dep_files_override: Option<&[PathBuf]>,
    now: SystemTime,
) -> bool {
    record_leaf_plan_with_env(
        id,
        cache_key,
        plan_path,
        capture_path,
        uplifted_artifact_path,
        dep_files_override,
        now,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal testable recording entry point threading explicit time, dep_files, and live env overrides"
)]
fn record_leaf_plan_with_env(
    id: &LeafReplayIdentity<'_>,
    cache_key: &str,
    plan_path: &Path,
    capture_path: &Path,
    uplifted_artifact_path: &Path,
    dep_files_override: Option<&[PathBuf]>,
    now: SystemTime,
    live_env_override: Option<&BTreeMap<String, String>>,
) -> bool {
    if id.ctx.package.has_build_script || id.ctx.package.manifest_dir.join("build.rs").is_file() {
        return false;
    }
    if leaf_capture_multi_marker(capture_path).exists() {
        return false;
    }

    let Ok(capture_bytes) = fs::read(capture_path) else {
        return false;
    };
    let Ok(capture) = serde_json::from_slice::<WrapperLeafCapture>(&capture_bytes) else {
        return false;
    };

    let Some(dep_info_path) = capture.dep_info_path else {
        return false;
    };
    let dep_info_abs = resolve_against_base(&dep_info_path, &capture.cwd);
    let Ok(dep_text) = fs::read_to_string(&dep_info_abs) else {
        return false;
    };
    let Some(parsed_dep) = parse_dep_info_content(&dep_text) else {
        return false;
    };

    let rustc_bin = resolve_direct_rustc_bin(&capture.rustc_bin, &id.toolchain.channel);
    if !rustc_bin.is_file() {
        return false;
    }

    let Some(mut externs) = collect_extern_and_search_stamps(
        &capture.argv,
        &capture.cwd,
        &id.toolchain.sysroot_dir,
        now,
    ) else {
        return false;
    };

    let leaf_crate_dir = canonicalize_clean(&id.ctx.package.manifest_dir);
    let Some(leaf_src_targets) =
        scan_src_auto_targets(&leaf_crate_dir.join("src")).map(|t| t.to_sorted_paths())
    else {
        return false;
    };

    let dep_files: Vec<PathBuf> = match dep_files_override {
        Some(explicit) => explicit.to_vec(),
        None => {
            let Some(collected) = metadata::collect_dep_files_cached(id.ctx, id.cargo) else {
                return false;
            };
            collected
        }
    };

    let Some(local_dep_pkgs) =
        collect_local_dep_packages(&dep_files, &leaf_crate_dir, &id.ctx.workspace_root)
    else {
        return false;
    };

    let Some(manifest_stamps) = collect_manifest_stamps(
        &id.ctx.package.manifest_path,
        &leaf_crate_dir,
        &id.ctx.workspace_root,
        &capture.cwd,
        &dep_files,
        now,
    ) else {
        return false;
    };
    let manifest_paths: BTreeSet<PathBuf> =
        manifest_stamps.iter().map(|s| s.path.clone()).collect();
    let target_dir_canon = canonicalize_clean(id.target_dir);

    let Some(local_dep_info) = collect_local_dep_info_stamps(
        &local_dep_pkgs,
        &mut externs,
        &capture.cwd,
        &id.ctx.workspace_root,
        &target_dir_canon,
        id.ctx.config.cargo_release(),
        &manifest_paths,
        now,
        live_env_override,
    ) else {
        return false;
    };
    let LocalDepInfoSnapshot {
        stamps: local_dep_info_stamps,
        env_deps: non_leaf_env_deps,
    } = local_dep_info;

    let (leaf_extra_src_root, leaf_extra_src_dir) = resolve_external_leaf_src_scope(
        &capture.argv,
        &capture.cwd,
        &parsed_dep.paths,
        &leaf_crate_dir,
        &target_dir_canon,
        &dep_files,
        &manifest_paths,
    );

    let leaf_scope = LeafSrcScope {
        crate_dir: &leaf_crate_dir,
        extra_src_root: leaf_extra_src_root.as_deref(),
        extra_src_dir: leaf_extra_src_dir.as_deref(),
    };
    let Some((mut non_leaf_dep_stamps, leaf_dep_stamps)) = collect_dep_stamps(
        leaf_scope,
        &capture.cwd,
        &dep_files,
        &parsed_dep.paths,
        &manifest_paths,
        now,
    ) else {
        return false;
    };
    if !local_dep_info_stamps.is_empty() {
        let mut merged: BTreeMap<PathBuf, LeafPathStamp> = non_leaf_dep_stamps
            .into_iter()
            .map(|s| (s.path.clone(), s))
            .collect();
        merged.extend(local_dep_info_stamps);
        non_leaf_dep_stamps = merged.into_values().collect();
    }

    let raw_output_path = resolve_against_base(&capture.raw_output_path, &capture.cwd);
    let cargo_expected_path = resolve_against_base(&capture.cargo_expected_path, &capture.cwd);
    let uplifted_path = canonicalize_clean(uplifted_artifact_path);
    let Some((output_stamps, has_parts_dir)) =
        collect_output_stamps(&raw_output_path, &uplifted_path, now)
    else {
        return false;
    };

    let plan = LeafCompilePlan {
        schema: LEAF_PLAN_SCHEMA,
        cache_key: cache_key.to_owned(),
        build_fp: id.build_fp.to_owned(),
        link_fp: id.link_fp.to_owned(),
        mires_link_sha256: id.toolchain.mires_link_sha256.clone(),
        dylib_sha256: id.toolchain.dylib_sha256.clone(),
        sysroot_dir: id.toolchain.sysroot_dir.clone(),
        rustc_bin,
        cwd: capture.cwd,
        argv: capture.argv,
        env: capture.env,
        raw_output_path,
        cargo_expected_path,
        uplifted_artifact_path: uplifted_path,
        dep_info_path: dep_info_abs,
        extern_stamps: externs.stamps.into_values().collect(),
        non_leaf_dep_stamps,
        manifest_stamps,
        leaf_crate_dir,
        leaf_extra_src_root,
        leaf_extra_src_dir,
        leaf_src_targets,
        leaf_dep_stamps,
        env_deps: parsed_dep.env_deps,
        non_leaf_env_deps,
        output_stamps,
        has_parts_dir,
    };

    let Ok(serialized) = serde_json::to_vec(&plan) else {
        return false;
    };
    write_file_atomic(plan_path, &serialized).is_ok()
}

fn resolve_direct_rustc_bin(captured: &Path, channel: &str) -> PathBuf {
    if let Some(direct) = toolchain::locate_rustup_rustc_bin(channel) {
        if direct.is_file() {
            return direct;
        }
    }
    captured.to_path_buf()
}

fn refresh_plan_after_replay(plan: &mut LeafCompilePlan, now: SystemTime) -> bool {
    let Ok(dep_text) = fs::read_to_string(&plan.dep_info_path) else {
        return false;
    };
    let Some(parsed_dep) = parse_dep_info_content(&dep_text) else {
        return false;
    };

    let leaf_dir_canon = canonicalize_clean(&plan.leaf_crate_dir);
    let manifest_paths: BTreeSet<PathBuf> = plan
        .manifest_stamps
        .iter()
        .map(|s| s.path.clone())
        .collect();
    let mut non_leaf_map: BTreeMap<PathBuf, LeafPathStamp> = plan
        .non_leaf_dep_stamps
        .iter()
        .cloned()
        .map(|s| (s.path.clone(), s))
        .collect();
    let mut leaf_map: BTreeMap<PathBuf, LeafPathStamp> = BTreeMap::new();
    let leaf_scope = LeafSrcScope {
        crate_dir: &leaf_dir_canon,
        extra_src_root: plan.leaf_extra_src_root.as_deref(),
        extra_src_dir: plan.leaf_extra_src_dir.as_deref(),
    };

    for raw_dep in &parsed_dep.paths {
        let resolved = resolve_against_base(raw_dep, &plan.cwd);
        let canon = canonicalize_clean(&resolved);
        let Some(stamp) = capture_file_stamp(&canon, now) else {
            return false;
        };
        if leaf_scope.owns(&canon) {
            leaf_map.insert(canon, stamp);
        } else if !manifest_paths.contains(&canon) {
            non_leaf_map.insert(canon, stamp);
        }
    }

    let Some((output_stamps, has_parts_dir)) =
        collect_output_stamps(&plan.raw_output_path, &plan.uplifted_artifact_path, now)
    else {
        return false;
    };

    plan.non_leaf_dep_stamps = non_leaf_map.into_values().collect();
    plan.leaf_dep_stamps = leaf_map.into_values().collect();
    plan.env_deps = parsed_dep.env_deps;
    plan.output_stamps = output_stamps;
    plan.has_parts_dir = has_parts_dir;
    true
}

/// Parse a `rustc`-generated Make-format `.d` dep-info file into unique dependency paths and
/// `# env-dep:` entries. Fails closed (`None`) on empty or malformed content.
pub(crate) fn parse_dep_info_content(raw: &str) -> Option<ParsedDepInfo> {
    let mut paths: BTreeSet<PathBuf> = BTreeSet::new();
    let mut env_deps: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut saw_rule = false;

    for raw_line in raw.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('#') {
            let trimmed = rest.trim_start();
            let env_body = trimmed.strip_prefix("env-dep:")?;
            if let Some((key, escaped_val)) = env_body.split_once('=') {
                if key.is_empty() {
                    return None;
                }
                let val = unescape_env_dep_value(escaped_val)?;
                env_deps.insert(key.to_owned(), Some(val));
            } else {
                if env_body.is_empty() {
                    return None;
                }
                env_deps.insert(env_body.to_owned(), None);
            }
            continue;
        }

        let sep = find_dep_rule_colon(line)?;
        saw_rule = true;
        let rhs = &line[sep + 1..];
        if rhs.trim().is_empty() {
            continue;
        }
        parse_dep_rhs_tokens(rhs, &mut paths);
    }

    if !saw_rule || paths.is_empty() {
        return None;
    }

    Some(ParsedDepInfo {
        paths: paths.into_iter().collect(),
        env_deps,
    })
}

fn find_dep_rule_colon(line: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b':' && (i + 1 == bytes.len() || bytes[i + 1] == b' ' || bytes[i + 1] == b'\t') {
            return Some(i);
        }
    }
    None
}

fn parse_dep_rhs_tokens(rhs: &str, out: &mut BTreeSet<PathBuf>) {
    let mut current = String::new();
    let mut chars = rhs.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if chars.peek() == Some(&' ') {
                chars.next();
                current.push(' ');
            } else {
                current.push('\\');
            }
        } else if ch == ' ' || ch == '\t' {
            if !current.is_empty() {
                out.insert(PathBuf::from(std::mem::take(&mut current)));
            }
        } else {
            current.push(ch);
        }
    }
    if !current.is_empty() {
        out.insert(PathBuf::from(current));
    }
}

fn unescape_env_dep_value(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next()? {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '\\' => out.push('\\'),
                _ => return None,
            }
        } else {
            out.push(ch);
        }
    }
    Some(out)
}

fn extract_crate_name_and_out_dir(
    argv: &[String],
    cwd: &Path,
) -> (Option<String>, Option<PathBuf>) {
    let mut crate_name: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut index = 0;
    while index < argv.len() {
        let arg = argv[index].as_str();
        if arg == "--crate-name" {
            if let Some(name) = argv.get(index + 1) {
                crate_name = Some(name.clone());
            }
            index += 2;
            continue;
        }
        if let Some(name) = arg.strip_prefix("--crate-name=") {
            crate_name = Some(name.to_owned());
        } else if arg == "--out-dir" {
            if let Some(dir) = argv.get(index + 1) {
                out_dir = Some(canonicalize_clean(&resolve_against_base(
                    Path::new(dir),
                    cwd,
                )));
            }
            index += 2;
            continue;
        } else if let Some(dir) = arg.strip_prefix("--out-dir=") {
            out_dir = Some(canonicalize_clean(&resolve_against_base(
                Path::new(dir),
                cwd,
            )));
        }
        index += 1;
    }
    (crate_name, out_dir)
}

fn is_leaf_own_output_filename(file_name: &str, crate_name: &str) -> bool {
    let matches_stem = |name: &str, stem: &str| {
        name == stem
            || name
                .strip_prefix(stem)
                .is_some_and(|rest| rest.starts_with('-') || rest.starts_with('.'))
    };
    let lib_stem = format!("lib{crate_name}");
    matches_stem(file_name, crate_name) || matches_stem(file_name, &lib_stem)
}

fn is_rustc_dep_artifact_ext(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("rlib" | "rmeta" | "dylib" | "so" | "dll")
    )
}

fn strip_search_dir_kind(spec: &str) -> &str {
    for prefix in ["dependency=", "crate=", "native=", "framework=", "all="] {
        if let Some(rest) = spec.strip_prefix(prefix) {
            return rest;
        }
    }
    spec
}

struct ExternSearchArtifacts {
    stamps: BTreeMap<PathBuf, LeafPathStamp>,
    direct_externs: Vec<PathBuf>,
    search_artifacts: Vec<PathBuf>,
    out_dir_canon: Option<PathBuf>,
    leaf_crate_name: Option<String>,
}

fn collect_extern_and_search_stamps(
    argv: &[String],
    cwd: &Path,
    sysroot_dir: &Path,
    now: SystemTime,
) -> Option<ExternSearchArtifacts> {
    let (crate_name, out_dir_canon) = extract_crate_name_and_out_dir(argv, cwd);
    let sysroot_canon = canonicalize_clean(sysroot_dir);
    let mut stamps: BTreeMap<PathBuf, LeafPathStamp> = BTreeMap::new();
    let mut direct_externs: Vec<PathBuf> = Vec::new();
    let mut search_artifacts: Vec<PathBuf> = Vec::new();
    let mut search_dirs: BTreeSet<PathBuf> = BTreeSet::new();

    let mut index = 0;
    while index < argv.len() {
        let arg = argv[index].as_str();
        if arg == "--extern" {
            let spec = argv.get(index + 1)?;
            if let Some((_, raw_path)) = spec.split_once('=') {
                if !raw_path.is_empty() {
                    let abs = canonicalize_clean(&resolve_against_base(Path::new(raw_path), cwd));
                    let stamp = capture_file_stamp(&abs, now)?;
                    if !abs.starts_with(&sysroot_canon) {
                        direct_externs.push(abs.clone());
                    }
                    stamps.insert(abs, stamp);
                }
            }
            index += 2;
            continue;
        }
        if let Some(spec) = arg.strip_prefix("--extern=") {
            if let Some((_, raw_path)) = spec.split_once('=') {
                if !raw_path.is_empty() {
                    let abs = canonicalize_clean(&resolve_against_base(Path::new(raw_path), cwd));
                    let stamp = capture_file_stamp(&abs, now)?;
                    if !abs.starts_with(&sysroot_canon) {
                        direct_externs.push(abs.clone());
                    }
                    stamps.insert(abs, stamp);
                }
            }
        } else if arg == "-L" {
            if let Some(spec) = argv.get(index + 1) {
                let raw_dir = strip_search_dir_kind(spec);
                if !raw_dir.is_empty() {
                    search_dirs.insert(canonicalize_clean(&resolve_against_base(
                        Path::new(raw_dir),
                        cwd,
                    )));
                }
            }
            index += 2;
            continue;
        } else if let Some(spec) = arg.strip_prefix("-L") {
            if !spec.is_empty() {
                let raw_dir = strip_search_dir_kind(spec);
                if !raw_dir.is_empty() {
                    search_dirs.insert(canonicalize_clean(&resolve_against_base(
                        Path::new(raw_dir),
                        cwd,
                    )));
                }
            }
        }
        index += 1;
    }

    for dir in search_dirs {
        if dir.starts_with(&sysroot_canon) || !dir.is_dir() {
            continue;
        }
        let is_out_dir = out_dir_canon.as_ref() == Some(&dir);
        let Ok(entries) = fs::read_dir(&dir) else {
            return None;
        };
        for entry in entries {
            let entry = entry.ok()?;
            let path = entry.path();
            if !is_rustc_dep_artifact_ext(&path) {
                continue;
            }
            if is_out_dir {
                if let (Some(name), Some(krate)) = (
                    path.file_name().and_then(|n| n.to_str()),
                    crate_name.as_deref(),
                ) {
                    if is_leaf_own_output_filename(name, krate) {
                        continue;
                    }
                }
            }
            let canon = canonicalize_clean(&path);
            let meta = fs::metadata(&canon).ok()?;
            if meta.is_file() {
                search_artifacts.push(canon.clone());
                if let std::collections::btree_map::Entry::Vacant(slot) = stamps.entry(canon) {
                    let stamp = capture_file_stamp(slot.key(), now)?;
                    slot.insert(stamp);
                }
            }
        }
    }

    Some(ExternSearchArtifacts {
        stamps,
        direct_externs,
        search_artifacts,
        out_dir_canon,
        leaf_crate_name: crate_name,
    })
}

#[derive(Clone, Debug)]
struct LocalDepPackage {
    pkg_dir: PathBuf,
    crate_name: String,
    has_build_script: bool,
}

enum ParsedLocalDepManifest {
    VirtualWorkspace,
    Package(LocalDepPackage),
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else if ch == '"' {
            in_double = true;
        } else if ch == '\'' {
            in_single = true;
        } else if ch == '#' {
            return &line[..idx];
        }
    }
    line
}

fn parse_toml_string_literal(val: &str) -> Option<String> {
    let trimmed = val.trim();
    if let Some(inner) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        if inner.contains('"') || inner.contains('\\') {
            return None;
        }
        return Some(inner.to_owned());
    }
    if let Some(inner) = trimmed
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
    {
        if inner.contains('\'') {
            return None;
        }
        return Some(inner.to_owned());
    }
    None
}

fn parse_local_dep_manifest(manifest_path: &Path) -> Option<ParsedLocalDepManifest> {
    #[derive(Clone, Copy, Eq, PartialEq)]
    enum Section {
        Root,
        Package,
        Lib,
        Other,
    }

    let content = fs::read_to_string(manifest_path).ok()?;
    let mut section = Section::Root;
    let mut saw_package = false;
    let mut pkg_name: Option<String> = None;
    let mut lib_name: Option<String> = None;
    let mut explicit_build_script = false;
    let mut in_multiline: Option<&'static str> = None;

    for raw_line in content.lines() {
        if let Some(delim) = in_multiline {
            if raw_line.contains(delim) {
                in_multiline = None;
            }
            continue;
        }
        let no_comment = strip_toml_comment(raw_line);
        let trimmed = no_comment.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.matches("\"\"\"").count() % 2 == 1 {
            in_multiline = Some("\"\"\"");
            continue;
        }
        if trimmed.matches("'''").count() % 2 == 1 {
            in_multiline = Some("'''");
            continue;
        }
        if trimmed.starts_with('[') {
            section = match trimmed {
                "[package]" => {
                    saw_package = true;
                    Section::Package
                }
                "[lib]" => Section::Lib,
                _ => Section::Other,
            };
            continue;
        }
        let Some((raw_key, raw_val)) = trimmed.split_once('=') else {
            continue;
        };
        let key = raw_key.trim();
        let val = raw_val.trim();
        match (section, key) {
            (Section::Root, "package.build") | (Section::Package, "build") => {
                if val != "false" {
                    explicit_build_script = true;
                }
            }
            (Section::Root, "package.name") | (Section::Package, "name") => {
                if let Some(name) = parse_toml_string_literal(val) {
                    saw_package = true;
                    pkg_name = Some(name);
                }
            }
            (Section::Root, "lib.name") | (Section::Lib, "name") => {
                if let Some(name) = parse_toml_string_literal(val) {
                    lib_name = Some(name);
                }
            }
            _ => {}
        }
    }

    if !saw_package {
        return Some(ParsedLocalDepManifest::VirtualWorkspace);
    }
    let raw_crate = lib_name.or(pkg_name)?;
    let crate_name = raw_crate.replace('-', "_");
    if crate_name.is_empty() {
        return None;
    }
    let pkg_dir = manifest_path.parent()?.to_path_buf();
    let has_build_script = explicit_build_script || pkg_dir.join("build.rs").is_file();
    Some(ParsedLocalDepManifest::Package(LocalDepPackage {
        pkg_dir,
        crate_name,
        has_build_script,
    }))
}

/// Discovers every non-leaf local path dependency package from `dep_files` and fails closed
/// (`None`) if any local path dependency has a `build.rs` or custom build script.
fn collect_local_dep_packages(
    dep_files: &[PathBuf],
    leaf_crate_dir: &Path,
    workspace_root: &Path,
) -> Option<Vec<LocalDepPackage>> {
    let canon_deps: Vec<PathBuf> = dep_files.iter().map(|p| canonicalize_clean(p)).collect();
    let ws_dir = canonicalize_clean(workspace_root);
    let ws_manifest = ws_dir.join("Cargo.toml");
    let ws_lock = ws_dir.join("Cargo.lock");

    let mut manifests: BTreeSet<PathBuf> = BTreeSet::new();
    let mut manifest_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    for canon in &canon_deps {
        if canon.starts_with(leaf_crate_dir) {
            continue;
        }
        match canon.file_name().and_then(|n| n.to_str()) {
            Some("build.rs") => return None,
            Some("Cargo.toml") => {
                if let Some(parent) = canon.parent() {
                    manifest_dirs.insert(parent.to_path_buf());
                }
                manifests.insert(canon.clone());
            }
            _ => {}
        }
    }

    let mut pkgs: BTreeMap<PathBuf, LocalDepPackage> = BTreeMap::new();
    for manifest in manifests {
        if manifest == ws_manifest {
            // `collect_workspace_root_files` always includes `<workspace_root>/Cargo.toml`.
            // Only treat a non-virtual root package manifest as a local path dependency when
            // `dep_files` actually contains source paths belonging to `workspace_root` itself.
            let has_root_pkg_sources = canon_deps.iter().any(|dep| {
                dep.starts_with(&ws_dir)
                    && *dep != ws_manifest
                    && *dep != ws_lock
                    && !dep.starts_with(leaf_crate_dir)
                    && !manifest_dirs
                        .iter()
                        .any(|other_dir| *other_dir != ws_dir && dep.starts_with(other_dir))
            });
            if !has_root_pkg_sources {
                continue;
            }
        }
        match parse_local_dep_manifest(&manifest)? {
            ParsedLocalDepManifest::VirtualWorkspace => {}
            ParsedLocalDepManifest::Package(pkg) => {
                if pkg.has_build_script {
                    return None;
                }
                pkgs.insert(pkg.pkg_dir.clone(), pkg);
            }
        }
    }

    Some(pkgs.into_values().collect())
}

fn artifact_crate_name(artifact: &Path) -> Option<&str> {
    let ext = artifact.extension()?.to_str()?;
    let stem = artifact.file_stem()?.to_str()?;
    let base = match ext {
        "rlib" | "rmeta" | "dylib" | "so" => stem.strip_prefix("lib").unwrap_or(stem),
        "dll" => stem,
        _ => return None,
    };
    Some(base.split_once('-').map_or(base, |(prefix, _)| prefix))
}

fn sibling_dep_info_path(artifact: &Path) -> Option<PathBuf> {
    let parent = artifact.parent()?;
    let ext = artifact.extension()?.to_str()?;
    let stem = artifact.file_stem()?.to_str()?;
    let dep_stem = match ext {
        "rlib" | "rmeta" | "dylib" | "so" => stem.strip_prefix("lib").unwrap_or(stem),
        "dll" => stem,
        _ => return None,
    };
    if dep_stem.is_empty() {
        return None;
    }
    Some(parent.join(format!("{dep_stem}.d")))
}

fn is_cargo_package_env_var(key: &str) -> bool {
    matches!(
        key,
        "CARGO_MANIFEST_DIR"
            | "CARGO_MANIFEST_PATH"
            | "CARGO_PKG_VERSION"
            | "CARGO_PKG_VERSION_MAJOR"
            | "CARGO_PKG_VERSION_MINOR"
            | "CARGO_PKG_VERSION_PATCH"
            | "CARGO_PKG_VERSION_PRE"
            | "CARGO_PKG_AUTHORS"
            | "CARGO_PKG_NAME"
            | "CARGO_PKG_DESCRIPTION"
            | "CARGO_PKG_HOMEPAGE"
            | "CARGO_PKG_REPOSITORY"
            | "CARGO_PKG_LICENSE"
            | "CARGO_PKG_LICENSE_FILE"
            | "CARGO_PKG_RUST_VERSION"
            | "CARGO_PKG_README"
            | "CARGO_CRATE_NAME"
            | "CARGO_PRIMARY_PACKAGE"
            | "CARGO_TARGET_TMPDIR"
    )
}

fn resolve_dep_info_entry(
    raw_dep: &Path,
    cwd: &Path,
    workspace_root: &Path,
    pkg_dir: &Path,
) -> Option<PathBuf> {
    if raw_dep.is_absolute() {
        let canon = canonicalize_clean(raw_dep);
        return canon.is_file().then_some(canon);
    }
    for base in [cwd, workspace_root, pkg_dir] {
        let candidate = canonicalize_clean(&base.join(raw_dep));
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn scan_host_deps_artifacts(
    target_dir_canon: &Path,
    out_dir_canon: Option<&Path>,
    cargo_release: bool,
    leaf_crate_name: Option<&str>,
) -> Vec<PathBuf> {
    let profile_name = out_dir_canon
        .filter(|dir| dir.file_name().and_then(|n| n.to_str()) == Some("deps"))
        .and_then(|dir| dir.parent())
        .and_then(|profile_dir| profile_dir.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or(if cargo_release { "release" } else { "debug" });
    let host_deps = canonicalize_clean(&target_dir_canon.join(profile_name).join("deps"));
    if !host_deps.is_dir() {
        return Vec::new();
    }
    let is_out_dir = out_dir_canon == Some(host_deps.as_path());
    let Ok(entries) = fs::read_dir(&host_deps) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !is_rustc_dep_artifact_ext(&path) || !path.is_file() {
            continue;
        }
        if is_out_dir {
            if let (Some(name), Some(krate)) =
                (path.file_name().and_then(|n| n.to_str()), leaf_crate_name)
            {
                if is_leaf_own_output_filename(name, krate) {
                    continue;
                }
            }
        }
        out.push(canonicalize_clean(&path));
    }
    out
}

struct LocalDepInfoSnapshot {
    stamps: BTreeMap<PathBuf, LeafPathStamp>,
    env_deps: BTreeMap<String, Option<String>>,
}

/// For every local path dependency, locates its sibling rustc `.d` dep-info file, parses all
/// file and `# env-dep:` dependencies, and returns their `LeafPathStamp`s and env-var bindings.
/// Fails closed (`None`) if any local path dependency's `.d` file is missing, unreadable,
/// unparseable, references a missing file, uses `OUT_DIR`, or conflicts with the live environment.
#[expect(
    clippy::too_many_arguments,
    reason = "fail-closed local path dependency dep-info collector threading workspace, target, and env context"
)]
fn collect_local_dep_info_stamps(
    local_dep_pkgs: &[LocalDepPackage],
    externs: &mut ExternSearchArtifacts,
    cwd: &Path,
    workspace_root: &Path,
    target_dir_canon: &Path,
    cargo_release: bool,
    manifest_paths: &BTreeSet<PathBuf>,
    now: SystemTime,
    live_env_override: Option<&BTreeMap<String, String>>,
) -> Option<LocalDepInfoSnapshot> {
    let mut extra_stamps: BTreeMap<PathBuf, LeafPathStamp> = BTreeMap::new();
    let mut non_leaf_env_deps: BTreeMap<String, Option<String>> = BTreeMap::new();
    if local_dep_pkgs.is_empty() {
        return Some(LocalDepInfoSnapshot {
            stamps: extra_stamps,
            env_deps: non_leaf_env_deps,
        });
    }

    let mut host_deps_artifacts: Option<Vec<PathBuf>> = None;

    for pkg in local_dep_pkgs {
        let crate_name = pkg.crate_name.as_str();
        let mut matched: Vec<PathBuf> = externs
            .direct_externs
            .iter()
            .filter(|art| artifact_crate_name(art) == Some(crate_name))
            .cloned()
            .collect();
        if matched.is_empty() {
            matched = externs
                .search_artifacts
                .iter()
                .filter(|art| artifact_crate_name(art) == Some(crate_name))
                .cloned()
                .collect();
        }
        if matched.is_empty() {
            let host_list = host_deps_artifacts.get_or_insert_with(|| {
                scan_host_deps_artifacts(
                    target_dir_canon,
                    externs.out_dir_canon.as_deref(),
                    cargo_release,
                    externs.leaf_crate_name.as_deref(),
                )
            });
            for art in host_list
                .iter()
                .filter(|art| artifact_crate_name(art) == Some(crate_name))
            {
                if let std::collections::btree_map::Entry::Vacant(slot) =
                    externs.stamps.entry(art.clone())
                {
                    let stamp = capture_file_stamp(slot.key(), now)?;
                    slot.insert(stamp);
                }
                matched.push(art.clone());
            }
        }
        if matched.is_empty() {
            return None;
        }

        let mut dep_info_files: BTreeSet<PathBuf> = BTreeSet::new();
        for art in &matched {
            let dep_info = sibling_dep_info_path(art)?;
            dep_info_files.insert(canonicalize_clean(&dep_info));
        }

        for dep_info in dep_info_files {
            if !dep_info.is_file() {
                return None;
            }
            let dep_text = fs::read_to_string(&dep_info).ok()?;
            let parsed = parse_dep_info_content(&dep_text)?;
            let dep_info_stamp = capture_file_stamp(&dep_info, now)?;
            extra_stamps.insert(dep_info, dep_info_stamp);

            for raw_dep in &parsed.paths {
                let resolved = resolve_dep_info_entry(raw_dep, cwd, workspace_root, &pkg.pkg_dir)?;
                if !manifest_paths.contains(&resolved) {
                    let stamp = capture_file_stamp(&resolved, now)?;
                    extra_stamps.insert(resolved, stamp);
                }
            }

            for (env_key, expected_val) in parsed.env_deps {
                if env_key == "OUT_DIR" {
                    return None;
                }
                if is_cargo_package_env_var(&env_key) {
                    continue;
                }
                let live_val = read_live_env_var(&env_key, live_env_override);
                if live_val != expected_val {
                    return None;
                }
                if let Some(prev) = non_leaf_env_deps.get(&env_key) {
                    if prev != &expected_val {
                        return None;
                    }
                }
                non_leaf_env_deps.insert(env_key, expected_val);
            }
        }
    }

    Some(LocalDepInfoSnapshot {
        stamps: extra_stamps,
        env_deps: non_leaf_env_deps,
    })
}

fn collect_manifest_stamps(
    leaf_manifest: &Path,
    leaf_crate_dir: &Path,
    workspace_root: &Path,
    cwd: &Path,
    dep_files: &[PathBuf],
    now: SystemTime,
) -> Option<Vec<LeafPathStamp>> {
    let mut required_files: BTreeSet<PathBuf> = BTreeSet::new();
    let mut optional_files: BTreeSet<PathBuf> = BTreeSet::new();

    let leaf_manifest_canon = canonicalize_clean(leaf_manifest);
    required_files.insert(leaf_manifest_canon);
    // Track absence of leaf `build.rs` so adding one invalidates immediately.
    optional_files.insert(leaf_crate_dir.join("build.rs"));

    let ws_canon = canonicalize_clean(workspace_root);
    let ws_manifest = ws_canon.join("Cargo.toml");
    if ws_manifest.is_file() {
        required_files.insert(ws_manifest);
    } else {
        optional_files.insert(ws_manifest);
    }
    optional_files.insert(ws_canon.join("Cargo.lock"));

    let mut add_cargo_configs = |start: &Path| {
        let mut cursor = canonicalize_clean(start);
        loop {
            let cargo_dir = cursor.join(".cargo");
            optional_files.insert(cargo_dir.join("config.toml"));
            optional_files.insert(cargo_dir.join("config"));
            if !cursor.pop() {
                break;
            }
        }
    };
    add_cargo_configs(leaf_crate_dir);
    add_cargo_configs(cwd);

    if let Some(cargo_home) = env::var_os("CARGO_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(default_cargo_home_dir)
    {
        optional_files.insert(cargo_home.join("config.toml"));
        optional_files.insert(cargo_home.join("config"));
    }

    // Track non-leaf local path dependency manifests & build scripts as manifest stamps.
    for dep in dep_files {
        let canon = canonicalize_clean(dep);
        if canon.starts_with(leaf_crate_dir) {
            continue;
        }
        let name = canon.file_name().and_then(|n| n.to_str());
        if name == Some("Cargo.toml") {
            required_files.insert(canon.clone());
            if let Some(parent) = canon.parent() {
                optional_files.insert(parent.join("build.rs"));
            }
        } else if name == Some("build.rs") {
            optional_files.insert(canon);
        }
    }

    let mut stamps = BTreeMap::new();
    for path in required_files {
        let stamp = capture_file_stamp(&path, now)?;
        stamps.insert(path, stamp);
    }
    for path in optional_files {
        if stamps.contains_key(&path) {
            continue;
        }
        let stamp = capture_file_or_absent_stamp(&path, now)?;
        stamps.insert(path, stamp);
    }
    Some(stamps.into_values().collect())
}

fn is_rustc_two_token_option(arg: &str) -> bool {
    matches!(
        arg,
        "--crate-name"
            | "--crate-type"
            | "--edition"
            | "--emit"
            | "--error-format"
            | "--json"
            | "--diagnostic-width"
            | "--extern"
            | "--out-dir"
            | "--target"
            | "--sysroot"
            | "--cap-lints"
            | "--remap-path-prefix"
            | "--cfg"
            | "--check-cfg"
            | "--color"
            | "--explain"
            | "--print"
            | "--force-warn"
            | "--allow"
            | "--warn"
            | "--deny"
            | "--forbid"
            | "--codegen"
            | "-o"
            | "-L"
            | "-l"
            | "-C"
            | "-A"
            | "-W"
            | "-D"
            | "-F"
            | "-Z"
    )
}

/// Extracts the single positional `.rs` crate root input file from `rustc` `argv` when it is
/// also confirmed in `dep_info_paths`. Fails closed (`None`) on ambiguity.
fn extract_rustc_input_src_path(
    argv: &[String],
    cwd: &Path,
    dep_info_paths: &[PathBuf],
) -> Option<PathBuf> {
    let mut positional: Option<PathBuf> = None;
    let mut index = 0;
    while index < argv.len() {
        let arg = argv[index].as_str();
        if is_rustc_two_token_option(arg) {
            index += 2;
            continue;
        }
        if arg.starts_with('-') {
            index += 1;
            continue;
        }
        let canon = canonicalize_clean(&resolve_against_base(Path::new(arg), cwd));
        if canon.extension().is_some_and(|ext| ext == "rs") {
            if positional.is_some() {
                return None;
            }
            positional = Some(canon);
        }
        index += 1;
    }
    let root = positional?;
    let in_dep_info = dep_info_paths
        .iter()
        .any(|p| canonicalize_clean(&resolve_against_base(p, cwd)) == root);
    in_dep_info.then_some(root)
}

/// Resolves an external leaf target root file (and optionally its immediate parent directory) for
/// manifests with `[lib]` / `[[bin]]` `path = "../../src/foo.rs"` outside `leaf_crate_dir`.
///
/// Fails closed against overlapping any non-leaf path-dependency crate's `src/` directory,
/// `manifest_dir`, `manifest_paths`, or `target_dir`.
fn resolve_external_leaf_src_scope(
    argv: &[String],
    cwd: &Path,
    dep_info_paths: &[PathBuf],
    leaf_crate_dir: &Path,
    target_dir_canon: &Path,
    dep_files: &[PathBuf],
    manifest_paths: &BTreeSet<PathBuf>,
) -> (Option<PathBuf>, Option<PathBuf>) {
    let Some(src_root) = extract_rustc_input_src_path(argv, cwd, dep_info_paths) else {
        return (None, None);
    };
    if src_root.starts_with(leaf_crate_dir)
        || src_root.starts_with(target_dir_canon)
        || manifest_paths.contains(&src_root)
    {
        return (None, None);
    }

    // Collect non-leaf dependency package directories and their `src/` trees so we never treat a
    // non-leaf dependency crate's own source files as leaf-owned.
    let mut non_leaf_pkg_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    let mut non_leaf_src_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    for dep in dep_files {
        let canon = canonicalize_clean(dep);
        if canon.starts_with(leaf_crate_dir) {
            continue;
        }
        if canon.file_name().and_then(|n| n.to_str()) == Some("Cargo.toml") {
            if let Some(pkg_dir) = canon.parent() {
                let pkg_dir_buf = pkg_dir.to_path_buf();
                let src_dir = pkg_dir_buf.join("src");
                if src_dir.is_dir() {
                    non_leaf_src_dirs.insert(src_dir);
                }
                non_leaf_pkg_dirs.insert(pkg_dir_buf);
            }
        }
    }

    if non_leaf_src_dirs
        .iter()
        .any(|dir| src_root.starts_with(dir))
    {
        return (None, None);
    }

    let extra_dir = src_root.parent().and_then(|parent| {
        if parent.as_os_str().is_empty()
            || parent.starts_with(leaf_crate_dir)
            || parent.starts_with(target_dir_canon)
            || target_dir_canon.starts_with(parent)
            || parent.join("Cargo.toml").is_file()
            || non_leaf_pkg_dirs
                .iter()
                .any(|pkg| pkg == parent || pkg.starts_with(parent))
            || non_leaf_src_dirs
                .iter()
                .any(|src| parent.starts_with(src) || src.starts_with(parent))
        {
            return None;
        }
        Some(parent.to_path_buf())
    });

    (Some(src_root), extra_dir)
}

#[derive(Clone, Copy)]
struct LeafSrcScope<'a> {
    crate_dir: &'a Path,
    extra_src_root: Option<&'a Path>,
    extra_src_dir: Option<&'a Path>,
}

impl LeafSrcScope<'_> {
    fn owns(&self, canon: &Path) -> bool {
        canon.starts_with(self.crate_dir)
            || self.extra_src_root.is_some_and(|root| canon == root)
            || self.extra_src_dir.is_some_and(|dir| canon.starts_with(dir))
    }
}

fn collect_dep_stamps(
    leaf_scope: LeafSrcScope<'_>,
    cwd: &Path,
    dep_files: &[PathBuf],
    dep_info_paths: &[PathBuf],
    manifest_paths: &BTreeSet<PathBuf>,
    now: SystemTime,
) -> Option<(Vec<LeafPathStamp>, Vec<LeafPathStamp>)> {
    let mut non_leaf: BTreeMap<PathBuf, LeafPathStamp> = BTreeMap::new();
    let mut leaf: BTreeMap<PathBuf, LeafPathStamp> = BTreeMap::new();

    for path in dep_files {
        let canon = canonicalize_clean(path);
        if leaf_scope.owns(&canon) || manifest_paths.contains(&canon) {
            continue;
        }
        let meta = fs::metadata(&canon).ok()?;
        let stamp = if meta.is_file() {
            capture_file_stamp(&canon, now)?
        } else if meta.is_dir() {
            capture_dir_stamp(&canon, now)?
        } else {
            return None;
        };
        non_leaf.insert(canon, stamp);
    }

    for raw_dep in dep_info_paths {
        let resolved = resolve_against_base(raw_dep, cwd);
        let canon = canonicalize_clean(&resolved);
        let stamp = capture_file_stamp(&canon, now)?;
        if leaf_scope.owns(&canon) {
            leaf.insert(canon, stamp);
        } else if !manifest_paths.contains(&canon) {
            non_leaf.insert(canon, stamp);
        }
    }

    Some((
        non_leaf.into_values().collect(),
        leaf.into_values().collect(),
    ))
}

fn collect_output_stamps(
    raw_output_path: &Path,
    uplifted_artifact_path: &Path,
    now: SystemTime,
) -> Option<(Vec<LeafPathStamp>, bool)> {
    let mut stamps = BTreeMap::new();
    let raw_stamp = capture_file_stamp(raw_output_path, now)?;
    stamps.insert(raw_output_path.to_path_buf(), raw_stamp);

    if uplifted_artifact_path != raw_output_path {
        let uplifted_stamp = capture_file_stamp(uplifted_artifact_path, now)?;
        stamps.insert(uplifted_artifact_path.to_path_buf(), uplifted_stamp);
    }

    for sidecar in [
        append_ext(raw_output_path, ".map"),
        raw_output_path.with_extension("d.ts"),
        append_ext(raw_output_path, ".artifacts.json"),
    ] {
        if sidecar.is_file() {
            let stamp = capture_file_stamp(&sidecar, now)?;
            stamps.insert(sidecar, stamp);
        }
    }

    let has_parts_dir = parts_dir_for_raw(raw_output_path).is_some_and(|dir| dir.is_dir());
    Some((stamps.into_values().collect(), has_parts_dir))
}

fn parts_dir_for_raw(raw_output_path: &Path) -> Option<PathBuf> {
    let parent = raw_output_path.parent()?;
    let stem = raw_output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())?;
    Some(parent.join(format!("{stem}.parts")))
}

fn capture_file_stamp(path: &Path, now: SystemTime) -> Option<LeafPathStamp> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let modified = meta.modified().ok()?;
    let since_epoch = modified.duration_since(UNIX_EPOCH).ok()?;
    let is_settled = now
        .duration_since(modified)
        .is_ok_and(|age| age >= RACY_MTIME_WINDOW);
    let racy_sha256 = if is_settled {
        None
    } else {
        Some(mires_config::sha256_file(path).ok()?.as_str().to_owned())
    };
    Some(LeafPathStamp {
        path: path.to_path_buf(),
        kind: LeafStampKind::File {
            len: meta.len(),
            mtime_secs: since_epoch.as_secs(),
            mtime_nanos: since_epoch.subsec_nanos(),
            racy_sha256,
        },
    })
}

fn capture_file_or_absent_stamp(path: &Path, now: SystemTime) -> Option<LeafPathStamp> {
    match fs::metadata(path) {
        Ok(meta) if meta.is_file() => capture_file_stamp(path, now),
        Ok(_) => None,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Some(LeafPathStamp {
            path: path.to_path_buf(),
            kind: LeafStampKind::Absent,
        }),
        Err(_) => None,
    }
}

fn capture_dir_stamp(path: &Path, now: SystemTime) -> Option<LeafPathStamp> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_dir() {
        return None;
    }
    let modified = meta.modified().ok()?;
    let since_epoch = modified.duration_since(UNIX_EPOCH).ok()?;
    let is_settled = now
        .duration_since(modified)
        .is_ok_and(|age| age >= RACY_MTIME_WINDOW);
    let racy_entries = if is_settled {
        None
    } else {
        Some(read_sorted_dir_entries(path)?)
    };
    Some(LeafPathStamp {
        path: path.to_path_buf(),
        kind: LeafStampKind::Dir {
            mtime_secs: since_epoch.as_secs(),
            mtime_nanos: since_epoch.subsec_nanos(),
            racy_entries,
        },
    })
}

fn read_sorted_dir_entries(dir: &Path) -> Option<Vec<String>> {
    let mut names = Vec::new();
    for entry in fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
        names.push(entry.file_name().to_str()?.to_owned());
    }
    names.sort();
    Some(names)
}

fn validate_leaf_stamps(
    stamps: &[LeafPathStamp],
    now: SystemTime,
    require_settled_or_hashed: bool,
) -> bool {
    for stamp in stamps {
        match &stamp.kind {
            LeafStampKind::Absent => match fs::metadata(&stamp.path) {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                _ => return false,
            },
            LeafStampKind::File {
                len,
                mtime_secs,
                mtime_nanos,
                racy_sha256,
            } => {
                let Ok(meta) = fs::metadata(&stamp.path) else {
                    return false;
                };
                if !meta.is_file() || meta.len() != *len {
                    return false;
                }
                let Ok(modified) = meta.modified() else {
                    return false;
                };
                let Ok(age) = now.duration_since(modified) else {
                    return false;
                };
                let Ok(since_epoch) = modified.duration_since(UNIX_EPOCH) else {
                    return false;
                };
                if since_epoch.as_secs() != *mtime_secs
                    || since_epoch.subsec_nanos() != *mtime_nanos
                {
                    return false;
                }
                if let Some(expected_sha) = racy_sha256 {
                    let Ok(actual_sha) = mires_config::sha256_file(&stamp.path) else {
                        return false;
                    };
                    if actual_sha.as_str() != expected_sha.as_str() {
                        return false;
                    }
                } else if require_settled_or_hashed && age < RACY_MTIME_WINDOW {
                    return false;
                }
            }
            LeafStampKind::Dir {
                mtime_secs,
                mtime_nanos,
                racy_entries,
            } => {
                let Ok(meta) = fs::metadata(&stamp.path) else {
                    return false;
                };
                if !meta.is_dir() {
                    return false;
                }
                let Ok(modified) = meta.modified() else {
                    return false;
                };
                if now.duration_since(modified).is_err() {
                    return false;
                }
                let Ok(since_epoch) = modified.duration_since(UNIX_EPOCH) else {
                    return false;
                };
                if since_epoch.as_secs() != *mtime_secs
                    || since_epoch.subsec_nanos() != *mtime_nanos
                {
                    return false;
                }
                if let Some(expected_entries) = racy_entries {
                    let Some(actual_entries) = read_sorted_dir_entries(&stamp.path) else {
                        return false;
                    };
                    if actual_entries != *expected_entries {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn resolve_against_base(path: &Path, base: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    }
}

fn hard_link_or_copy(src: &Path, dst: &Path) -> std::io::Result<()> {
    if src == dst {
        return Ok(());
    }
    if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    if let Err(err) = fs::remove_file(dst) {
        if err.kind() != std::io::ErrorKind::NotFound {
            return Err(err);
        }
    }
    match fs::hard_link(src, dst) {
        Ok(()) => Ok(()),
        Err(_) => fs::copy(src, dst).map(|_| ()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{
        CargoSelection, DiscoverChunks, EcmaTarget, MessageFormat, OutputFormat, PanicFmt,
        PanicMode, RuntimeDelivery,
    };
    use crate::metadata::{BuildMode, ChunkPlan, PackageInfo, ResolvedBuildConfig};
    use crate::sysroot::TargetSpec;
    use crate::util::TempDirGuard;

    fn sample_workspace_fixture(
        root: &Path,
        has_build_script: bool,
    ) -> (PackageContext, ToolchainInfo, PathBuf, PathBuf, PathBuf) {
        let leaf_dir = root.join("crates").join("app");
        let shared_dir = root.join("crates").join("shared");
        let target_dir = root.join("target");
        let deps_dir = target_dir.join("mires32-unwind").join("debug").join("deps");
        fs::create_dir_all(leaf_dir.join("src")).unwrap();
        fs::create_dir_all(shared_dir.join("src")).unwrap();
        fs::create_dir_all(&deps_dir).unwrap();

        fs::write(
            root.join("Cargo.toml"),
            "[workspace]\nmembers = [\"crates/app\", \"crates/shared\"]\n",
        )
        .unwrap();
        fs::write(root.join("Cargo.lock"), "# lock\n").unwrap();
        fs::write(
            leaf_dir.join("Cargo.toml"),
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            leaf_dir.join("src").join("lib.rs"),
            "pub fn answer() -> i32 { 1 }\n",
        )
        .unwrap();
        fs::write(
            shared_dir.join("Cargo.toml"),
            "[package]\nname = \"shared\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            shared_dir.join("src").join("lib.rs"),
            "pub fn shared_fn() -> i32 { 2 }\n",
        )
        .unwrap();

        let shared_rlib = deps_dir.join("libshared-1111.rlib");
        let shared_dep_info = deps_dir.join("shared-1111.d");
        fs::write(&shared_rlib, b"rlib-v1").unwrap();
        fs::write(
            &shared_dep_info,
            format!(
                "{}: {}\n",
                shared_dep_info.display(),
                shared_dir.join("src").join("lib.rs").display()
            ),
        )
        .unwrap();

        let raw_output = deps_dir.join("app-aaaa");
        let uplifted = target_dir
            .join("mires32-unwind")
            .join("debug")
            .join("app.wasm");
        fs::write(&raw_output, b"export function answer() { return 1; }\n").unwrap();
        fs::write(&uplifted, b"export function answer() { return 1; }\n").unwrap();

        let ctx = PackageContext {
            workspace_root: root.to_path_buf(),
            target_directory: target_dir.clone(),
            package: PackageInfo {
                id: "app 0.1.0".to_owned(),
                name: "app".to_owned(),
                version: "0.1.0".to_owned(),
                description: None,
                license: None,
                repository: None,
                homepage: None,
                keywords: Vec::new(),
                readme: None,
                edition: "2021".to_owned(),
                manifest_path: leaf_dir.join("Cargo.toml"),
                manifest_dir: leaf_dir,
                has_build_script,
            },
            target: SelectedTarget::Lib {
                name: "app".to_owned(),
            },
            config: ResolvedBuildConfig {
                mode: BuildMode::Dev {
                    cargo_release: false,
                    dev_esm: false,
                },
                ecma_target: EcmaTarget::Latest,
                format: OutputFormat::Esm,
                runtime: RuntimeDelivery::Inline,
                dts: true,
                source_map: true,
                boundary_checks: true,
                use_client: false,
                npm: None,
                panic: PanicMode::Abort,
                panic_fmt: PanicFmt::Full,
                out_dir: target_dir.join("mires"),
                chunks: ChunkPlan::Enabled {
                    chunks: Vec::new(),
                    discover: DiscoverChunks::Auto,
                    shared_chunk: None,
                },
                cfgs: Vec::new(),
                reexport: Vec::new(),
                message_format: MessageFormat::Human,
            },
            js_dir: None,
            dep_files: vec![
                root.join("Cargo.toml"),
                root.join("Cargo.lock"),
                shared_dir.join("Cargo.toml"),
                shared_dir.join("src"),
                shared_dir.join("src").join("lib.rs"),
            ],
        };

        let toolchain = ToolchainInfo {
            channel: "nonexistent-test-channel-xyz".to_owned(),
            dylib_path: root.join("librustc_codegen_mires.dylib"),
            dylib_sha256: mires_config::sha256_bytes(b"dylib-v1"),
            mires_link_path: root.join("mires-link"),
            mires_link_sha256: mires_config::sha256_bytes(b"linker-v1"),
            sysroot_dir: root.join("sysroot"),
            target: TargetSpec::Builtin {
                name: "wasm32-unknown-unknown".to_owned(),
            },
        };

        (ctx, toolchain, shared_rlib, raw_output, uplifted)
    }

    #[cfg(unix)]
    fn write_mock_rustc_script(
        dir: &Path,
        raw_output: &Path,
        dep_info: &Path,
        log: &Path,
    ) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;

        let script = dir.join("mock-rustc.sh");
        let body = format!(
            "#!/bin/sh\n\
             printf 'ran:%s\\n' \"$*\" >> '{}'\n\
             if [ \"${{MOCK_RUSTC_FAIL:-0}}\" = \"1\" ]; then\n\
               echo 'error[E0308]: mismatched types' >&2\n\
               exit 1\n\
             fi\n\
             printf 'export const compiled = %s;\\n' \"${{MOCK_RUSTC_TAG:-ok}}\" > '{}'\n\
             if [ -n \"${{MOCK_EXTRA_DEP:-}}\" ]; then\n\
               printf '%s: %s %s\\n' '{}' 'crates/app/src/lib.rs' \"$MOCK_EXTRA_DEP\" > '{}'\n\
             fi\n",
            log.display(),
            raw_output.display(),
            dep_info.display(),
            dep_info.display(),
        );
        fs::write(&script, body).unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        script
    }

    #[test]
    fn parses_dep_info_with_escaped_spaces_windows_drive_and_env_deps() {
        let raw = "\
/tmp/out/my_app.d: /ws/dir\\ with\\ space/lib.rs C:\\Users\\dev\\my\\ proj\\inc.txt

/ws/dir\\ with\\ space/lib.rs:
C:\\Users\\dev\\my\\ proj\\inc.txt:

# env-dep:CARGO_PKG_NAME=my-app
# env-dep:MULTILINE=a\\nb=c
# env-dep:UNSET_VAR
";
        let parsed = parse_dep_info_content(raw).expect("parse valid dep-info");
        assert_eq!(
            parsed.paths,
            vec![
                PathBuf::from("/ws/dir with space/lib.rs"),
                PathBuf::from(r"C:\Users\dev\my proj\inc.txt"),
            ]
        );
        assert_eq!(
            parsed.env_deps.get("CARGO_PKG_NAME"),
            Some(&Some("my-app".to_owned()))
        );
        assert_eq!(
            parsed.env_deps.get("MULTILINE"),
            Some(&Some("a\nb=c".to_owned()))
        );
        assert_eq!(parsed.env_deps.get("UNSET_VAR"), Some(&None));

        // Corrupt / empty / unknown directive fails closed.
        assert_eq!(parse_dep_info_content(""), None);
        assert_eq!(parse_dep_info_content("not a valid rule line\n"), None);
        assert_eq!(
            parse_dep_info_content("/out.d: /src.rs\n# unknown-directive:foo\n"),
            None
        );
    }

    #[test]
    fn rewrites_argv_stripping_json_diagnostic_flags_for_direct_rustc() {
        let argv: Vec<String> = [
            "--crate-name",
            "app",
            "--error-format=json",
            "--json=diagnostic-rendered-ansi,artifacts",
            "--diagnostic-width=80",
            "--error-format",
            "json",
            "--json",
            "artifacts",
            "src/lib.rs",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert_eq!(
            rewrite_argv_for_direct_rustc(&argv),
            vec!["--crate-name", "app", "src/lib.rs", "--error-format=human"]
        );
    }

    #[test]
    fn fastpath_disable_flag_parses_truthy_and_falsy_values() {
        assert!(!is_leaf_fastpath_disabled_value(None));
        for falsy in ["", "   ", "0", "false", "FALSE", "off", "no"] {
            assert!(!is_leaf_fastpath_disabled_value(Some(falsy)), "{falsy:?}");
        }
        for truthy in ["1", "true", "TRUE", "yes", "on"] {
            assert!(is_leaf_fastpath_disabled_value(Some(truthy)), "{truthy:?}");
        }
    }

    #[cfg(unix)]
    struct MockReplayFixture {
        _guard: TempDirGuard,
        root: PathBuf,
        ctx: PackageContext,
        cargo: CargoSelection,
        toolchain: ToolchainInfo,
        shared_rlib: PathBuf,
        uplifted: PathBuf,
        outside_inc: PathBuf,
        log: PathBuf,
        capture_path: PathBuf,
    }

    #[cfg(unix)]
    fn setup_mock_replay_fixture(label: &str) -> MockReplayFixture {
        let guard = TempDirGuard::create_unique(&env::temp_dir(), label).unwrap();
        let root = guard.path().to_path_buf();
        let (ctx, toolchain, shared_rlib, raw_output, uplifted) =
            sample_workspace_fixture(&root, false);
        let cargo = CargoSelection::default();
        let deps_dir = raw_output.parent().unwrap();
        let dep_info = deps_dir.join("app-aaaa.d");
        let outside_inc = root.join("external-data.txt");
        fs::write(&outside_inc, "v1-data").unwrap();
        fs::write(
            &dep_info,
            format!(
                "{}: crates/app/src/lib.rs {}\n\n# env-dep:APP_MODE=dev\n",
                dep_info.display(),
                outside_inc.display()
            ),
        )
        .unwrap();

        let log = root.join("rustc-invocations.log");
        let mock_rustc = write_mock_rustc_script(&root, &raw_output, &dep_info, &log);
        let capture_path = root.join("leaf-capture.json");
        let capture = WrapperLeafCapture {
            rustc_bin: mock_rustc,
            cwd: root.clone(),
            argv: vec![
                "--crate-name".to_owned(),
                "app".to_owned(),
                "--error-format=json".to_owned(),
                "--json=artifacts".to_owned(),
                "--extern".to_owned(),
                format!("shared={}", shared_rlib.display()),
                "-L".to_owned(),
                format!("dependency={}", deps_dir.display()),
                "--out-dir".to_owned(),
                deps_dir.display().to_string(),
                "crates/app/src/lib.rs".to_owned(),
            ],
            env: BTreeMap::from([("CARGO_PKG_NAME".to_owned(), "app".to_owned())]),
            raw_output_path: raw_output.clone(),
            cargo_expected_path: deps_dir.join("app-aaaa.wasm"),
            dep_info_path: Some(dep_info),
        };
        wrapper::write_wrapper_leaf_capture(&capture_path, &capture);

        MockReplayFixture {
            _guard: guard,
            root,
            ctx,
            cargo,
            toolchain,
            shared_rlib,
            uplifted,
            outside_inc,
            log,
            capture_path,
        }
    }

    #[cfg(unix)]
    #[test]
    fn leaf_replay_hits_on_leaf_edits_skips_unchanged_and_tracks_dynamic_deps() {
        let fx = setup_mock_replay_fixture("cargo-mires-leaf-replay-hit");
        let id = LeafReplayIdentity {
            ctx: &fx.ctx,
            cargo: &fx.cargo,
            toolchain: &fx.toolchain,
            target_dir: &fx.ctx.target_directory,
            build_fp: "buildfp-1",
            link_fp: "linkfp-1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id);

        // 1. Record succeeds cleanly (even inside the 2s racy window, via racy sha256!).
        let t0 = SystemTime::now();
        assert!(record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &fx.capture_path,
            &fx.uplifted,
            Some(&fx.ctx.dep_files),
            t0
        ));
        assert!(plan_path.is_file());

        // 2. Zero-change replay skips invoking rustc completely when env-dep and files match.
        let mut live_env = BTreeMap::from([("APP_MODE".to_owned(), "dev".to_owned())]);
        let unchanged = try_replay_at(&id, &key, &plan_path, None, t0, Some(&live_env));
        assert!(matches!(unchanged, LeafReplayOutcome::Hit { .. }));
        assert!(
            !fx.log.exists(),
            "unchanged replay should skip invoking rustc completely"
        );

        // 3. Changing `# env-dep:APP_MODE` triggers direct rustc replay (never serves stale!).
        live_env.insert("APP_MODE".to_owned(), "prod".to_owned());
        live_env.insert("MOCK_RUSTC_TAG".to_owned(), "env_changed".to_owned());
        let env_hit = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        assert!(matches!(env_hit, LeafReplayOutcome::Hit { .. }));
        assert!(fs::read_to_string(&fx.uplifted)
            .unwrap()
            .contains("env_changed"));
        assert_eq!(fs::read_to_string(&fx.log).unwrap().lines().count(), 1);
        assert!(fs::read_to_string(&fx.log)
            .unwrap()
            .contains("--error-format=human"));

        // 4. Editing leaf `src/lib.rs` triggers direct rustc replay and updates uplifted artifact.
        fs::write(
            fx.ctx.package.manifest_dir.join("src").join("lib.rs"),
            "pub fn answer() -> i32 { 42 }\n",
        )
        .unwrap();
        live_env.insert("MOCK_RUSTC_TAG".to_owned(), "leaf_edit".to_owned());
        let leaf_hit = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        assert!(matches!(leaf_hit, LeafReplayOutcome::Hit { .. }));
        assert!(fs::read_to_string(&fx.uplifted)
            .unwrap()
            .contains("leaf_edit"));
        assert_eq!(fs::read_to_string(&fx.log).unwrap().lines().count(), 2);

        // 5. Real compile error from direct rustc returns CompileFailed (not Miss!).
        live_env.insert("MOCK_RUSTC_FAIL".to_owned(), "1".to_owned());
        fs::write(
            fx.ctx.package.manifest_dir.join("src").join("lib.rs"),
            "pub fn answer() -> i32 { \"bad\" }\n",
        )
        .unwrap();
        let compile_err = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        assert!(matches!(compile_err, LeafReplayOutcome::CompileFailed(_)));
        live_env.remove("MOCK_RUSTC_FAIL");

        // 6. Direct replay that discovers a NEW external `.d` file persists it in the plan,
        //    and editing that newly discovered external file invalidates the next build!
        let dynamic_outside = fx.root.join("newly-included.txt");
        fs::write(&dynamic_outside, "dyn-v1").unwrap();
        live_env.insert(
            "MOCK_EXTRA_DEP".to_owned(),
            dynamic_outside.display().to_string(),
        );
        live_env.insert("MOCK_RUSTC_TAG".to_owned(), "with_dyn_dep".to_owned());
        fs::write(
            fx.ctx.package.manifest_dir.join("src").join("lib.rs"),
            "pub fn answer() -> i32 { 43 }\n",
        )
        .unwrap();
        let dyn_hit = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        assert!(matches!(dyn_hit, LeafReplayOutcome::Hit { .. }));
        live_env.remove("MOCK_EXTRA_DEP");

        fs::write(&dynamic_outside, "dyn-v2-changed").unwrap();
        assert!(
            matches!(
                try_replay_at(
                    &id,
                    &key,
                    &plan_path,
                    None,
                    SystemTime::now(),
                    Some(&live_env),
                ),
                LeafReplayOutcome::Miss(_)
            ),
            "editing an external file added during a previous replay must invalidate"
        );
    }

    #[cfg(unix)]
    #[test]
    fn leaf_replay_invalidates_on_manifest_extern_non_leaf_and_auto_target_edits() {
        let fx = setup_mock_replay_fixture("cargo-mires-leaf-replay-inval");
        let id = LeafReplayIdentity {
            ctx: &fx.ctx,
            cargo: &fx.cargo,
            toolchain: &fx.toolchain,
            target_dir: &fx.ctx.target_directory,
            build_fp: "buildfp-1",
            link_fp: "linkfp-1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id);
        let live_env = BTreeMap::from([("APP_MODE".to_owned(), "dev".to_owned())]);

        let re_record = || {
            assert!(record_leaf_plan_at(
                &id,
                &key,
                &plan_path,
                &fx.capture_path,
                &fx.uplifted,
                Some(&fx.ctx.dep_files),
                SystemTime::now()
            ));
        };

        // 1. Editing external `include_str!` file outside leaf crate (in `.d`) invalidates!
        re_record();
        fs::write(&fx.outside_inc, "v2-data").unwrap();
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env)
            ),
            LeafReplayOutcome::Miss(_)
        ));

        // 2. Same-length racy edit to non-leaf local path dep `crates/shared/src/lib.rs` invalidates!
        re_record();
        fs::write(
            fx.root
                .join("crates")
                .join("shared")
                .join("src")
                .join("lib.rs"),
            "pub fn shared_fn() -> i32 { 9 }\n",
        )
        .unwrap();
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env)
            ),
            LeafReplayOutcome::Miss(_)
        ));

        // 3. Adding a new file inside non-leaf local path dep `crates/shared/src/` invalidates!
        re_record();
        fs::write(
            fx.root
                .join("crates")
                .join("shared")
                .join("src")
                .join("extra.rs"),
            "pub fn extra() {}\n",
        )
        .unwrap();
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env)
            ),
            LeafReplayOutcome::Miss(_)
        ));

        // 4. Editing `--extern` `.rlib` invalidates!
        re_record();
        fs::write(&fx.shared_rlib, b"rlib-v2").unwrap();
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env)
            ),
            LeafReplayOutcome::Miss(_)
        ));

        // 5. Editing leaf `Cargo.toml` invalidates!
        re_record();
        fs::write(
            &fx.ctx.package.manifest_path,
            "[package]\nname = \"app\"\nversion = \"0.2.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env)
            ),
            LeafReplayOutcome::Miss(_)
        ));

        // 6. Adding `src/main.rs` (changing leaf auto-target set) invalidates!
        re_record();
        let main_rs = fx.ctx.package.manifest_dir.join("src").join("main.rs");
        fs::write(&main_rs, "fn main() {}\n").unwrap();
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env)
            ),
            LeafReplayOutcome::Miss(_)
        ));
        fs::remove_file(&main_rs).unwrap();
    }

    #[test]
    fn refuses_to_record_when_build_rs_multiple_targets_bad_dep_info_or_missing_extern() {
        let guard =
            TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-leaf-refuse").unwrap();
        let root = guard.path();
        let (mut ctx, toolchain, shared_rlib, raw_output, uplifted) =
            sample_workspace_fixture(root, true);
        let cargo = CargoSelection::default();
        let deps_dir = raw_output.parent().unwrap();
        let dep_info = deps_dir.join("app-aaaa.d");
        fs::write(
            &dep_info,
            format!("{}: crates/app/src/lib.rs\n", dep_info.display()),
        )
        .unwrap();
        let fake_rustc = root.join("fake-rustc");
        fs::write(&fake_rustc, b"bin").unwrap();

        let capture_path = root.join("cap.json");
        let capture = WrapperLeafCapture {
            rustc_bin: fake_rustc,
            cwd: root.to_path_buf(),
            argv: vec![
                "--crate-name".to_owned(),
                "app".to_owned(),
                "--extern".to_owned(),
                format!("shared={}", shared_rlib.display()),
                "--out-dir".to_owned(),
                deps_dir.display().to_string(),
                "crates/app/src/lib.rs".to_owned(),
            ],
            env: BTreeMap::new(),
            raw_output_path: raw_output.clone(),
            cargo_expected_path: deps_dir.join("app-aaaa.wasm"),
            dep_info_path: Some(dep_info.clone()),
        };
        wrapper::write_wrapper_leaf_capture(&capture_path, &capture);

        let id_with_build_rs = LeafReplayIdentity {
            ctx: &ctx,
            cargo: &cargo,
            toolchain: &toolchain,
            target_dir: &ctx.target_directory,
            build_fp: "b1",
            link_fp: "l1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id_with_build_rs);

        // 1. Refuses when `has_build_script == true`.
        assert!(!record_leaf_plan_at(
            &id_with_build_rs,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now()
        ));
        assert!(!plan_path.exists());

        // 2. Refuses when multiple program invocations happened (second write creates `.multi`).
        ctx.package.has_build_script = false;
        let id_clean = LeafReplayIdentity {
            ctx: &ctx,
            cargo: &cargo,
            toolchain: &toolchain,
            target_dir: &ctx.target_directory,
            build_fp: "b1",
            link_fp: "l1",
            react_report: false,
            verbose: false,
        };
        wrapper::write_wrapper_leaf_capture(&capture_path, &capture);
        assert!(leaf_capture_multi_marker(&capture_path).exists());
        assert!(!record_leaf_plan_at(
            &id_clean,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now()
        ));
        fs::remove_file(leaf_capture_multi_marker(&capture_path)).unwrap();

        // 3. Refuses when `.d` file is missing or malformed.
        fs::write(&dep_info, "corrupt dep file without colon").unwrap();
        assert!(!record_leaf_plan_at(
            &id_clean,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now()
        ));
        fs::write(
            &dep_info,
            format!("{}: crates/app/src/lib.rs\n", dep_info.display()),
        )
        .unwrap();

        // 4. Refuses when `--extern` artifact is missing on disk.
        fs::remove_file(&shared_rlib).unwrap();
        assert!(!record_leaf_plan_at(
            &id_clean,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now()
        ));
    }

    #[test]
    fn end_to_end_real_rustc_replay_recompiles_after_leaf_source_edit() {
        let Some(rustc_bin) = toolchain::locate_rustup_rustc_bin(toolchain::DEFAULT_PINNED_CHANNEL)
        else {
            return;
        };

        let guard =
            TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-real-rustc-replay").unwrap();
        let root = guard.path();
        let (mut ctx, mut toolchain, _shared_rlib, _unused_raw, _unused_uplifted) =
            sample_workspace_fixture(root, false);
        ctx.dep_files = vec![root.join("Cargo.toml"), root.join("Cargo.lock")];
        toolchain.channel = toolchain::DEFAULT_PINNED_CHANNEL.to_owned();
        let cargo = CargoSelection::default();

        let out_dir = root.join("out");
        fs::create_dir_all(&out_dir).unwrap();
        let raw_output = out_dir.join("app_e2e");
        let uplifted = out_dir.join("app_e2e_uplifted");
        let dep_info = out_dir.join("app_e2e.d");
        let src_rs = ctx.package.manifest_dir.join("src").join("main.rs");
        fs::write(&src_rs, "fn main() { println!(\"v1\"); }\n").unwrap();

        let argv = vec![
            "--crate-name".to_owned(),
            "app_e2e".to_owned(),
            "--crate-type".to_owned(),
            "bin".to_owned(),
            "--edition=2021".to_owned(),
            "--emit=dep-info,link".to_owned(),
            "--error-format=json".to_owned(),
            "--json=diagnostic-rendered-ansi,artifacts".to_owned(),
            "-o".to_owned(),
            raw_output.display().to_string(),
            src_rs.display().to_string(),
        ];

        // Initial compile simulating Cargo's first invocation.
        let status = Command::new(&rustc_bin)
            .args(&argv)
            .current_dir(root)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("invoke real rustc");
        assert!(status.success(), "initial real rustc compile failed");
        assert!(raw_output.is_file());
        assert!(dep_info.is_file());
        fs::copy(&raw_output, &uplifted).unwrap();

        let out_v1 = Command::new(&uplifted).output().expect("run v1 binary");
        assert_eq!(String::from_utf8_lossy(&out_v1.stdout).trim(), "v1");

        let capture_path = root.join("real-capture.json");
        let capture = WrapperLeafCapture {
            rustc_bin,
            cwd: root.to_path_buf(),
            argv,
            env: BTreeMap::new(),
            raw_output_path: raw_output,
            cargo_expected_path: out_dir.join("app_e2e"),
            dep_info_path: Some(dep_info),
        };
        wrapper::write_wrapper_leaf_capture(&capture_path, &capture);

        let id = LeafReplayIdentity {
            ctx: &ctx,
            cargo: &cargo,
            toolchain: &toolchain,
            target_dir: &ctx.target_directory,
            build_fp: "real-b1",
            link_fp: "real-l1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id);
        assert!(record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now()
        ));

        // Edit leaf source and replay directly through real `rustc` (zero Cargo!).
        fs::write(&src_rs, "fn main() { println!(\"v2-replayed\"); }\n").unwrap();
        let outcome = try_replay_at(&id, &key, &plan_path, None, SystemTime::now(), None);
        assert!(
            matches!(outcome, LeafReplayOutcome::Hit { .. }),
            "expected direct rustc replay hit, got {outcome:?}"
        );

        let out_v2 = Command::new(&uplifted).output().expect("run v2 binary");
        assert_eq!(
            String::from_utf8_lossy(&out_v2.stdout).trim(),
            "v2-replayed"
        );
    }

    #[cfg(unix)]
    #[test]
    fn external_leaf_src_path_replays_directly_and_fails_closed_on_dep_edit() {
        let guard = TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-ext-src").unwrap();
        let root = guard.path();
        let ws = root.join("workloads");
        let build_pkg_dir = ws.join("_build").join("marked");
        let entries_dir = ws.join("entries");
        let dep_src_dir = ws.join("src");
        let target_dir = root.join("target");
        let deps_dir = target_dir.join("debug").join("deps");
        fs::create_dir_all(&build_pkg_dir).unwrap();
        fs::create_dir_all(&entries_dir).unwrap();
        fs::create_dir_all(&dep_src_dir).unwrap();
        fs::create_dir_all(&deps_dir).unwrap();

        // Mirrors `experiments/browser-workloads/_build/marked/Cargo.toml` pointing to
        // `../../entries/marked.rs` while depending on path crate `browser-workloads` at `../..`.
        let leaf_manifest = build_pkg_dir.join("Cargo.toml");
        let dep_manifest = ws.join("Cargo.toml");
        let dep_lib_rs = dep_src_dir.join("lib.rs");
        let ext_src_rs = entries_dir.join("marked.rs");
        let ext_helper_rs = entries_dir.join("marked_helper.rs");
        let shared_rlib = deps_dir.join("libbrowser_workloads-1111.rlib");
        let shared_dep_info = deps_dir.join("browser_workloads-1111.d");
        let raw_output = deps_dir.join("marked-aaaa.js");
        let uplifted = target_dir.join("debug").join("marked.js");
        let dep_info = deps_dir.join("marked-aaaa.d");

        fs::write(&leaf_manifest, "[package]\nname = \"marked\"\n").unwrap();
        fs::write(&dep_manifest, "[package]\nname = \"browser-workloads\"\n").unwrap();
        fs::write(&dep_lib_rs, "pub fn shared() -> u32 { 1 }\n").unwrap();
        fs::write(&ext_src_rs, "pub fn run() -> u32 { 1 }\n").unwrap();
        fs::write(&ext_helper_rs, "pub const K: u32 = 1;\n").unwrap();
        fs::write(&shared_rlib, b"rlib-v1").unwrap();
        fs::write(
            &shared_dep_info,
            format!("{}: {}\n", shared_dep_info.display(), dep_lib_rs.display()),
        )
        .unwrap();
        fs::write(&raw_output, b"export const compiled = v1;\n").unwrap();
        fs::write(&uplifted, b"export const compiled = v1;\n").unwrap();
        fs::write(
            &dep_info,
            format!(
                "{}: {} {}\n",
                dep_info.display(),
                ext_src_rs.display(),
                ext_helper_rs.display(),
            ),
        )
        .unwrap();

        let log = root.join("mock.log");
        let mock_rustc = write_mock_rustc_script(root, &raw_output, &dep_info, &log);
        let (mut ctx, toolchain, _, _, _) = sample_workspace_fixture(root, false);
        ctx.workspace_root = ws;
        ctx.target_directory = target_dir;
        ctx.package.id = "marked 0.1.0".to_owned();
        ctx.package.name = "marked".to_owned();
        ctx.package.manifest_path = leaf_manifest;
        ctx.package.manifest_dir = build_pkg_dir.clone();
        ctx.target = SelectedTarget::Lib {
            name: "marked".to_owned(),
        };
        ctx.dep_files = vec![dep_manifest.clone(), dep_src_dir, dep_lib_rs.clone()];
        let cargo = CargoSelection::default();

        let capture_path = root.join("ext-capture.json");
        let capture = WrapperLeafCapture {
            rustc_bin: mock_rustc,
            cwd: build_pkg_dir,
            argv: vec![
                "--crate-name".to_owned(),
                "marked".to_owned(),
                "--extern".to_owned(),
                format!("browser_workloads={}", shared_rlib.display()),
                "../../entries/marked.rs".to_owned(),
            ],
            env: BTreeMap::new(),
            raw_output_path: raw_output,
            cargo_expected_path: deps_dir.join("marked-aaaa.js"),
            dep_info_path: Some(dep_info),
        };
        wrapper::write_wrapper_leaf_capture(&capture_path, &capture);

        let id = LeafReplayIdentity {
            ctx: &ctx,
            cargo: &cargo,
            toolchain: &toolchain,
            target_dir: &ctx.target_directory,
            build_fp: "b1",
            link_fp: "l1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id);
        let t0 = SystemTime::now();
        assert!(record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            t0
        ));

        // Verify external leaf source files were classified as leaf deps (NOT non-leaf deps).
        let plan: LeafCompilePlan =
            serde_json::from_slice(&fs::read(&plan_path).unwrap()).expect("valid plan");
        assert!(plan.leaf_extra_src_root.is_some());
        assert!(plan.leaf_extra_src_dir.is_some());
        assert!(
            plan.leaf_dep_stamps
                .iter()
                .any(|s| s.path == canonicalize_clean(&ext_src_rs)),
            "external leaf root must be in leaf_dep_stamps"
        );
        assert!(
            plan.leaf_dep_stamps
                .iter()
                .any(|s| s.path == canonicalize_clean(&ext_helper_rs)),
            "sibling file in external leaf entries/ dir must be in leaf_dep_stamps"
        );
        assert!(
            !plan.non_leaf_dep_stamps.iter().any(|s| {
                s.path == canonicalize_clean(&ext_src_rs)
                    || s.path == canonicalize_clean(&ext_helper_rs)
            }),
            "external leaf sources must not be misclassified as non_leaf_dep_stamps"
        );
        assert!(
            plan.non_leaf_dep_stamps
                .iter()
                .any(|s| s.path == canonicalize_clean(&dep_lib_rs)),
            "non-leaf path dep source must remain tracked in non_leaf_dep_stamps"
        );

        // 1. Unchanged -> zero-change Hit (no rustc invocation).
        let out_zero = try_replay_at(&id, &key, &plan_path, None, SystemTime::now(), None);
        assert!(
            matches!(out_zero, LeafReplayOutcome::Hit { .. }),
            "expected zero-change Hit, got {out_zero:?}"
        );
        assert!(!log.exists(), "zero-change hit must not invoke rustc");

        // 2. Editing external leaf source `entries/marked.rs` -> direct rustc replay Hit!
        fs::write(&ext_src_rs, "pub fn run() -> u32 { 2 /* 1L-REAL */ }\n").unwrap();
        let out_hit = try_replay_at(&id, &key, &plan_path, None, SystemTime::now(), None);
        assert!(
            matches!(out_hit, LeafReplayOutcome::Hit { .. }),
            "editing external leaf root must stay on direct rustc replay, got {out_hit:?}"
        );
        let invocations_after_edit = fs::read_to_string(&log).unwrap().lines().count();
        assert_eq!(
            invocations_after_edit, 1,
            "direct rustc replay must invoke rustc once"
        );

        // 3. After replay refresh, unchanged again -> zero-change Hit (no 2nd rustc call)!
        let out_zero2 = try_replay_at(&id, &key, &plan_path, None, SystemTime::now(), None);
        assert!(
            matches!(out_zero2, LeafReplayOutcome::Hit { .. }),
            "post-replay unchanged check must hit zero-change, got {out_zero2:?}"
        );
        assert_eq!(
            fs::read_to_string(&log).unwrap().lines().count(),
            1,
            "post-replay zero-change hit must not invoke rustc again"
        );

        // 4. Editing non-leaf path dependency manifest `workloads/Cargo.toml` MUST fail closed to
        //    Cargo fallback (Miss)!
        fs::write(
            &dep_manifest,
            "[package]\nname = \"browser-workloads\"\nversion = \"0.2.0\"\n",
        )
        .unwrap();
        let out_dep_edit = try_replay_at(&id, &key, &plan_path, None, SystemTime::now(), None);
        assert!(
            matches!(out_dep_edit, LeafReplayOutcome::Miss(_)),
            "editing non-leaf path dep manifest must fall back to Cargo, got {out_dep_edit:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn local_path_dep_include_str_and_env_dep_invalidate_leaf_replay_fail_closed() {
        let fx = setup_mock_replay_fixture("cargo-mires-dep-include-str");
        let shared_dir = fx.root.join("crates").join("shared");
        let deps_dir = fx.shared_rlib.parent().unwrap();
        let shared_dep_info = deps_dir.join("shared-1111.d");

        // Non-`.rs` `include_str!` files in the local path dependency (both outside `src/` and
        // inside `src/`) plus a non-leaf `# env-dep:` variable.
        let outside_data = shared_dir.join("data.txt");
        let inside_data = shared_dir.join("src").join("template.txt");
        fs::write(&outside_data, "data-v1").unwrap();
        fs::write(&inside_data, "tmpl-v1").unwrap();
        fs::write(
            &shared_dep_info,
            format!(
                "{}: {} {} {}\n\n# env-dep:CARGO_PKG_NAME=shared\n# env-dep:SHARED_FEATURE=alpha\n",
                shared_dep_info.display(),
                shared_dir.join("src").join("lib.rs").display(),
                outside_data.display(),
                inside_data.display(),
            ),
        )
        .unwrap();

        let id = LeafReplayIdentity {
            ctx: &fx.ctx,
            cargo: &fx.cargo,
            toolchain: &fx.toolchain,
            target_dir: &fx.ctx.target_directory,
            build_fp: "buildfp-1",
            link_fp: "linkfp-1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id);
        let mut live_env = BTreeMap::from([
            ("APP_MODE".to_owned(), "dev".to_owned()),
            ("SHARED_FEATURE".to_owned(), "alpha".to_owned()),
        ]);

        let t0 = SystemTime::now();
        assert!(record_leaf_plan_with_env(
            &id,
            &key,
            &plan_path,
            &fx.capture_path,
            &fx.uplifted,
            Some(&fx.ctx.dep_files),
            t0,
            Some(&live_env),
        ));

        // 1. Unchanged -> zero-change Hit.
        let hit = try_replay_at(&id, &key, &plan_path, None, t0, Some(&live_env));
        assert!(matches!(hit, LeafReplayOutcome::Hit { .. }));

        // 2. Editing non-`.rs` `crates/shared/data.txt` (outside `src/`) invalidates replay!
        fs::write(&outside_data, "data-v2").unwrap();
        let miss_outside = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        assert!(
            matches!(miss_outside, LeafReplayOutcome::Miss(_)),
            "editing local path dep's include_str! data.txt must invalidate replay, got {miss_outside:?}"
        );

        // 3. Re-record, then edit non-`.rs` `crates/shared/src/template.txt` -> invalidates!
        assert!(record_leaf_plan_with_env(
            &id,
            &key,
            &plan_path,
            &fx.capture_path,
            &fx.uplifted,
            Some(&fx.ctx.dep_files),
            SystemTime::now(),
            Some(&live_env),
        ));
        fs::write(&inside_data, "tmpl-v2").unwrap();
        let miss_inside = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        assert!(
            matches!(miss_inside, LeafReplayOutcome::Miss(_)),
            "editing local path dep's src/template.txt must invalidate replay, got {miss_inside:?}"
        );

        // 4. Re-record, then change non-leaf `# env-dep:SHARED_FEATURE` -> invalidates!
        assert!(record_leaf_plan_with_env(
            &id,
            &key,
            &plan_path,
            &fx.capture_path,
            &fx.uplifted,
            Some(&fx.ctx.dep_files),
            SystemTime::now(),
            Some(&live_env),
        ));
        live_env.insert("SHARED_FEATURE".to_owned(), "beta".to_owned());
        let miss_env = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        assert!(
            matches!(miss_env, LeafReplayOutcome::Miss(_)),
            "changing local path dep's env-dep must invalidate replay, got {miss_env:?}"
        );

        // 5. Missing or corrupt local path dep `.d` file refuses recording (fail-closed)!
        live_env.insert("SHARED_FEATURE".to_owned(), "alpha".to_owned());
        fs::write(&shared_dep_info, "corrupt without colon").unwrap();
        assert!(
            !record_leaf_plan_with_env(
                &id,
                &key,
                &plan_path,
                &fx.capture_path,
                &fx.uplifted,
                Some(&fx.ctx.dep_files),
                SystemTime::now(),
                Some(&live_env),
            ),
            "malformed local path dep .d must refuse recording"
        );
        fs::remove_file(&shared_dep_info).unwrap();
        assert!(
            !record_leaf_plan_with_env(
                &id,
                &key,
                &plan_path,
                &fx.capture_path,
                &fx.uplifted,
                Some(&fx.ctx.dep_files),
                SystemTime::now(),
                Some(&live_env),
            ),
            "missing local path dep .d must refuse recording"
        );
    }

    #[test]
    fn local_path_dep_with_build_script_refuses_leaf_replay_recording() {
        let guard =
            TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-dep-build-rs").unwrap();
        let root = guard.path();
        let (ctx, toolchain, shared_rlib, raw_output, uplifted) =
            sample_workspace_fixture(root, false);
        let cargo = CargoSelection::default();
        let deps_dir = raw_output.parent().unwrap();
        let dep_info = deps_dir.join("app-aaaa.d");
        fs::write(
            &dep_info,
            format!("{}: crates/app/src/lib.rs\n", dep_info.display()),
        )
        .unwrap();
        let fake_rustc = root.join("fake-rustc");
        fs::write(&fake_rustc, b"bin").unwrap();

        let capture_path = root.join("cap.json");
        let capture = WrapperLeafCapture {
            rustc_bin: fake_rustc,
            cwd: root.to_path_buf(),
            argv: vec![
                "--crate-name".to_owned(),
                "app".to_owned(),
                "--extern".to_owned(),
                format!("shared={}", shared_rlib.display()),
                "--out-dir".to_owned(),
                deps_dir.display().to_string(),
                "crates/app/src/lib.rs".to_owned(),
            ],
            env: BTreeMap::new(),
            raw_output_path: raw_output.clone(),
            cargo_expected_path: deps_dir.join("app-aaaa.wasm"),
            dep_info_path: Some(dep_info),
        };
        wrapper::write_wrapper_leaf_capture(&capture_path, &capture);

        let id = LeafReplayIdentity {
            ctx: &ctx,
            cargo: &cargo,
            toolchain: &toolchain,
            target_dir: &ctx.target_directory,
            build_fp: "b1",
            link_fp: "l1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id);

        // Baseline without build.rs in local path dep records cleanly.
        assert!(record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now(),
        ));
        fs::remove_file(&plan_path).unwrap();

        // 1. Adding `build.rs` to local path dep `crates/shared/` refuses recording!
        let shared_dir = root.join("crates").join("shared");
        let shared_build_rs = shared_dir.join("build.rs");
        fs::write(
            &shared_build_rs,
            "fn main() { println!(\"cargo:rerun-if-changed=foo\"); }\n",
        )
        .unwrap();
        assert!(
            !record_leaf_plan_at(
                &id,
                &key,
                &plan_path,
                &capture_path,
                &uplifted,
                Some(&ctx.dep_files),
                SystemTime::now(),
            ),
            "local path dep with build.rs must refuse leaf replay recording"
        );
        assert!(!plan_path.exists());
        fs::remove_file(&shared_build_rs).unwrap();

        // 2. Custom `package.build = "scripts/gen.rs"` in local path dep `Cargo.toml` also refuses!
        fs::write(
            shared_dir.join("Cargo.toml"),
            "[package]\nname = \"shared\"\nversion = \"0.1.0\"\nedition = \"2021\"\nbuild = \"scripts/gen.rs\"\n",
        )
        .unwrap();
        assert!(
            !record_leaf_plan_at(
                &id,
                &key,
                &plan_path,
                &capture_path,
                &uplifted,
                Some(&ctx.dep_files),
                SystemTime::now(),
            ),
            "local path dep with custom package.build script must refuse leaf replay recording"
        );
        assert!(!plan_path.exists());
    }
}
