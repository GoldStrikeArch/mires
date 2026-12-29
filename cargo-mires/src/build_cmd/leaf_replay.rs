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
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mires_config::Sha256Hex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cargo_config::{
    collect_cargo_config_ancestor_candidates, collect_cargo_config_include_paths_best_effort,
    resolve_cargo_config_stamp_path, walk_cargo_config_includes_fail_closed, ConfigPresence,
};
use crate::cli::CargoSelection;
use crate::daemon_client::ENV_DAEMON_SOCK;
use crate::error::{command_failed, MiresError};
use crate::metadata::{
    self, default_cargo_home_dir, scan_src_auto_targets, PackageContext, SelectedTarget,
};
use crate::sysroot::ToolchainInfo;
use crate::toolchain;
use crate::util::{
    append_ext, canonicalize_clean, generate_env_digest_salt, hash_env_entry,
    strip_windows_verbatim_prefix, update_hasher_os_str, write_file_atomic, TempDirGuard,
};
use crate::wrapper::{
    self, is_secret_cargo_env_key, leaf_capture_multi_marker, ProgramOutputPaths,
    WrapperLeafCapture, ENV_LEAF_PLAN_OUT, ENV_WRAPPER_ACTIVE, ENV_WRAPPER_CONFIG,
};

/// Environment variable opting into the experimental direct `rustc` leaf replay fast path
/// (`1` / `true`). Leaf replay is disabled by default so Cargo remains the single source of truth
/// for dependency freshness, features, build scripts, and symlinks unless explicitly opted in.
pub(crate) const ENV_LEAF_FASTPATH: &str = "MIRES_LEAF_FASTPATH";

/// Environment variable disabling the direct `rustc` leaf replay fast path (`1` / `true`),
/// taking precedence over [`ENV_LEAF_FASTPATH`].
pub(crate) const ENV_NO_LEAF_FASTPATH: &str = "MIRES_NO_LEAF_FASTPATH";

const LEAF_PLAN_SCHEMA: u32 = 7;
const LEAF_CACHE_DIR_NAME: &str = "mires-leaf-cache";
const CARGO_LOCK_FILE_NAME: &str = ".cargo-lock";
const RACY_MTIME_WINDOW: Duration = Duration::from_secs(2);

/// Returns `true` only when `MIRES_LEAF_FASTPATH` is explicitly set to a truthy value AND
/// `MIRES_NO_LEAF_FASTPATH` is not set to a truthy (or non-UTF-8) value.
pub(crate) fn is_leaf_fastpath_enabled() -> bool {
    let opt_in = match env::var_os(ENV_LEAF_FASTPATH) {
        None => false,
        Some(raw) => match raw.to_str() {
            Some(s) => is_leaf_fastpath_opt_in_value(Some(s)),
            // Fail closed: non-UTF-8 opt-in knob keeps the fast path disabled.
            None => false,
        },
    };
    if !opt_in {
        return false;
    }
    let disabled = match env::var_os(ENV_NO_LEAF_FASTPATH) {
        None => false,
        Some(raw) => match raw.to_str() {
            Some(s) => is_leaf_fastpath_disabled_value(Some(s)),
            // Fail closed: non-UTF-8 disable knob disables the fast path.
            None => true,
        },
    };
    !disabled
}

/// Compute Cargo's exact target-profile build directory locked via `.cargo-lock`
/// (`<target_dir>/<target_name>/<profile_dir>`).
///
/// `cargo-mires` always passes `--target <toolchain.target.rustc_arg()>` and either `--release`
/// or the default `dev` profile (`debug`), never `--profile`. For custom JSON target specs,
/// Cargo uses the spec file stem (`toolchain.target.name()`).
fn cargo_build_lock_dir(id: &LeafReplayIdentity<'_>) -> Option<PathBuf> {
    let target_name = id.toolchain.target.name();
    let mut comps = Path::new(target_name).components();
    if target_name.is_empty()
        || !matches!(comps.next(), Some(std::path::Component::Normal(_)))
        || comps.next().is_some()
    {
        return None;
    }
    let profile_dir = if id.ctx.config.cargo_release() {
        "release"
    } else {
        "debug"
    };
    Some(id.target_dir.join(target_name).join(profile_dir))
}

/// RAII exclusive advisory lock on `<target_dir>/<target_name>/<profile_dir>/.cargo-lock`
/// matching Cargo's build directory lock so concurrent `cargo-mires` and `cargo` builds sharing
/// a target+profile never clobber artifacts or leaf plans.
struct TargetDirLock {
    file: fs::File,
}

impl TargetDirLock {
    fn acquire_for_build(id: &LeafReplayIdentity<'_>) -> std::io::Result<Self> {
        let lock_dir = cargo_build_lock_dir(id).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid target name for .cargo-lock",
            )
        })?;
        Self::acquire(&lock_dir)
    }

    fn acquire(lock_dir: &Path) -> std::io::Result<Self> {
        fs::create_dir_all(lock_dir)?;
        let lock_path = lock_dir.join(CARGO_LOCK_FILE_NAME);
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)?;
        file.lock()?;
        Ok(Self { file })
    }
}

impl Drop for TargetDirLock {
    fn drop(&mut self) {
        if self.file.unlock().is_err() {
            // Closing the file handle also releases the lock on Unix and Windows.
        }
    }
}

/// Pre-build snapshot of input file/directory stamps and auto-target layout captured **before**
/// spawning `cargo rustc` or direct `rustc`, used to detect mid-build saves (TOCTOU) and refuse
/// recording or refreshing a stale plan.
pub(crate) struct PreBuildInputSnapshot {
    pub(crate) started_at: SystemTime,
    /// Stamps that MUST remain unchanged from start to end of the compile (verified in full after
    /// direct `rustc` replay).
    tracked_stamps: BTreeMap<PathBuf, LeafPathStamp>,
    /// Additional pre-build stamps (such as leaf `src/` files) consulted whenever a path appears
    /// in `.d` or manifest stamps so even same-tick mid-build edits are detected.
    lookup_stamps: BTreeMap<PathBuf, LeafPathStamp>,
    leaf_src_targets: Option<Vec<String>>,
}

impl PreBuildInputSnapshot {
    /// Capture input file timestamps and racy digests right **before** invoking `cargo rustc`.
    pub(crate) fn capture_before_cargo(id: &LeafReplayIdentity<'_>, plan_path: &Path) -> Self {
        // Resolve transitive local dep_files BEFORE anchoring `started_at` so any initial
        // `Cargo.lock` update performed by `cargo metadata` completes before the TOCTOU baseline.
        let cached_deps = metadata::collect_dep_files_cached(id.ctx, id.cargo);
        let started_at = SystemTime::now();
        Self::capture_before_cargo_inner(id, plan_path, cached_deps.as_deref(), started_at)
    }

    fn capture_before_cargo_inner(
        id: &LeafReplayIdentity<'_>,
        plan_path: &Path,
        dep_files_override: Option<&[PathBuf]>,
        started_at: SystemTime,
    ) -> Self {
        let leaf_crate_dir = canonicalize_clean(&id.ctx.package.manifest_dir);
        let ws_canon = canonicalize_clean(&id.ctx.workspace_root);
        let target_dir_canon = canonicalize_clean(id.target_dir);
        let leaf_src_targets =
            scan_src_auto_targets(&leaf_crate_dir.join("src")).map(|t| t.to_sorted_paths());

        let mut candidate_paths: BTreeSet<PathBuf> = BTreeSet::new();
        candidate_paths.insert(canonicalize_clean(&id.ctx.package.manifest_path));
        candidate_paths.insert(leaf_crate_dir.join("build.rs"));
        candidate_paths.insert(ws_canon.join("Cargo.toml"));
        candidate_paths.insert(ws_canon.join("Cargo.lock"));

        let mut cargo_config_paths = BTreeSet::new();
        collect_cargo_config_candidate_paths(
            &leaf_crate_dir,
            &ws_canon,
            &[id.invocation_cwd],
            &mut cargo_config_paths,
        );
        collect_cargo_config_include_paths_best_effort(&cargo_config_paths, &mut candidate_paths);
        candidate_paths.extend(cargo_config_paths);
        collect_tree_files_iterative(&leaf_crate_dir.join("src"), &mut candidate_paths);

        let dep_slice = dep_files_override.unwrap_or(&id.ctx.dep_files);
        for dep in dep_slice {
            let canon = canonicalize_clean(dep);
            if canon.file_name().and_then(|n| n.to_str()) == Some("Cargo.toml") {
                if let Some(parent) = canon.parent() {
                    candidate_paths.insert(parent.join("build.rs"));
                }
            }
            candidate_paths.insert(canon);
        }

        if let Ok(raw) = fs::read(plan_path) {
            if let Ok(old_plan) = serde_json::from_slice::<LeafCompilePlan>(&raw) {
                for stamp in old_plan
                    .manifest_stamps
                    .iter()
                    .chain(old_plan.leaf_dep_stamps.iter())
                    .chain(old_plan.non_leaf_dep_stamps.iter())
                {
                    if !stamp.path.starts_with(&target_dir_canon) {
                        candidate_paths.insert(stamp.path.clone());
                    }
                }
            }
        }

        let mut lookup_stamps = BTreeMap::new();
        for path in candidate_paths {
            if let Some(stamp) = capture_path_any_stamp(&path, started_at) {
                lookup_stamps.insert(path, stamp);
            }
        }

        Self {
            started_at,
            tracked_stamps: BTreeMap::new(),
            lookup_stamps,
            leaf_src_targets,
        }
    }

    /// Capture all tracked input stamps right **before** spawning direct `rustc` in `try_replay`.
    fn capture_before_replay(plan: &LeafCompilePlan, started_at: SystemTime) -> Option<Self> {
        let leaf_crate_dir = canonicalize_clean(&plan.leaf_crate_dir);
        let leaf_src_targets =
            scan_src_auto_targets(&leaf_crate_dir.join("src")).map(|t| t.to_sorted_paths())?;

        let mut tracked_stamps = BTreeMap::new();
        for stamp in plan
            .manifest_stamps
            .iter()
            .chain(plan.extern_stamps.iter())
            .chain(plan.non_leaf_dep_stamps.iter())
            .chain(plan.leaf_dep_stamps.iter())
        {
            let captured = capture_path_any_stamp(&stamp.path, started_at)?;
            tracked_stamps.insert(stamp.path.clone(), captured);
        }

        let mut extra_paths = BTreeSet::new();
        collect_tree_files_iterative(&leaf_crate_dir.join("src"), &mut extra_paths);
        if let Some(extra_dir) = plan.leaf_extra_src_dir.as_deref() {
            collect_tree_files_iterative(extra_dir, &mut extra_paths);
        }
        let mut lookup_stamps = tracked_stamps.clone();
        for path in extra_paths {
            if let std::collections::btree_map::Entry::Vacant(slot) = lookup_stamps.entry(path) {
                if let Some(stamp) = capture_path_any_stamp(slot.key(), started_at) {
                    slot.insert(stamp);
                }
            }
        }

        Some(Self {
            started_at,
            tracked_stamps,
            lookup_stamps,
            leaf_src_targets: Some(leaf_src_targets),
        })
    }

    fn lookup(&self, path: &Path) -> Option<&LeafPathStamp> {
        self.lookup_stamps.get(path)
    }

    /// Verify that every pre-build tracked input stamp still matches the filesystem identically.
    fn verify_tracked_unchanged(&self) -> bool {
        for (path, expected) in &self.tracked_stamps {
            if !stamp_matches_pre_build(path, expected, self.started_at) {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Copy)]
struct RecordTiming<'a> {
    pre_build_now: SystemTime,
    post_build_now: SystemTime,
    pre_snapshot: Option<&'a PreBuildInputSnapshot>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum LiveEnvValue {
    Unset,
    Utf8(String),
    NonUtf8(OsString),
}

#[derive(Clone, Copy)]
enum LiveEnvSource<'a> {
    Process(std::marker::PhantomData<&'a ()>),
    #[cfg(test)]
    Utf8(&'a BTreeMap<String, String>),
    #[cfg(all(test, unix))]
    Os(&'a BTreeMap<OsString, OsString>),
}

impl LiveEnvSource<'static> {
    const fn process() -> Self {
        Self::Process(std::marker::PhantomData)
    }
}

fn remove_plan_file_best_effort(plan_path: &Path) {
    if let Err(err) = fs::remove_file(plan_path) {
        if err.kind() != std::io::ErrorKind::NotFound {
            // Best-effort cleanup when refusing/invalidating a stale leaf plan.
        }
    }
}

pub(crate) fn is_leaf_fastpath_opt_in_value(raw: Option<&str>) -> bool {
    raw.is_some_and(|val| {
        let trimmed = val.trim();
        if trimmed.is_empty() {
            return false;
        }
        // Fail closed on unrecognized values: only explicit truthy values opt in.
        mires_config::parse_env_bool(trimmed).unwrap_or(false)
    })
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
    pub(crate) invocation_cwd: &'a Path,
    pub(crate) build_fp: &'a str,
    pub(crate) link_fp: &'a str,
    pub(crate) react_report: bool,
    pub(crate) verbose: bool,
}

/// Tracks whether the latest up-to-date outputs reside in Cargo's target directory (read-only)
/// or in leaf replay's isolated `<target_dir>/mires-leaf-cache/<key_prefix>/` directory.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(crate) enum ActiveLeafOutput {
    /// Latest build came from `cargo rustc`; zero-change hits return Cargo's original artifacts.
    Cargo,
    /// Latest build came from direct `rustc` replay; outputs and `.d` live inside the isolated
    /// leaf-replay directory so Cargo's own artifacts and `.fingerprint/` stay 100% coherent.
    Replay {
        raw_output_path: PathBuf,
        artifact_path: PathBuf,
        dep_info_path: PathBuf,
    },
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
    pub(crate) active_output: ActiveLeafOutput,
    pub(crate) extern_stamps: Vec<LeafPathStamp>,
    pub(crate) non_leaf_dep_stamps: Vec<LeafPathStamp>,
    pub(crate) manifest_stamps: Vec<LeafPathStamp>,
    pub(crate) leaf_crate_dir: PathBuf,
    #[serde(default)]
    pub(crate) nested_pkg_dirs: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) leaf_extra_src_root: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) leaf_extra_src_dir: Option<PathBuf>,
    pub(crate) leaf_src_targets: Vec<String>,
    pub(crate) leaf_dep_stamps: Vec<LeafPathStamp>,
    pub(crate) env_deps: BTreeMap<String, Option<String>>,
    #[serde(default)]
    pub(crate) non_leaf_env_deps: BTreeMap<String, Option<String>>,
    /// Per-plan salt used to hash outer shell values for Cargo-injected `[env]` keys.
    #[serde(default)]
    pub(crate) outer_env_salt: String,
    /// Salted hash of the outer environment's value (`None` if unset) for every Cargo-injected
    /// `[env]` key at record time; never stores plaintext outer environment values on disk.
    #[serde(default)]
    pub(crate) cargo_injected_outer_env: BTreeMap<String, Option<String>>,
    /// `true` when any stamped `.cargo/config(.toml)` file defined an `[env]` table at record time.
    #[serde(default)]
    pub(crate) has_cargo_config_env: bool,
    pub(crate) output_stamps: Vec<LeafPathStamp>,
    pub(crate) has_parts_dir: bool,
}

impl LeafCompilePlan {
    fn active_raw_output_path(&self) -> &Path {
        match &self.active_output {
            ActiveLeafOutput::Cargo => &self.raw_output_path,
            ActiveLeafOutput::Replay {
                raw_output_path, ..
            } => raw_output_path,
        }
    }

    fn active_artifact_path(&self) -> &Path {
        match &self.active_output {
            ActiveLeafOutput::Cargo => &self.uplifted_artifact_path,
            ActiveLeafOutput::Replay { artifact_path, .. } => artifact_path,
        }
    }

    fn active_dep_info_path(&self) -> &Path {
        match &self.active_output {
            ActiveLeafOutput::Cargo => &self.dep_info_path,
            ActiveLeafOutput::Replay { dep_info_path, .. } => dep_info_path,
        }
    }
}

/// Isolated output paths owned exclusively by direct `rustc` leaf replay under
/// `<target_dir>/mires-leaf-cache/<key_prefix>/`.
struct IsolatedReplayPaths {
    out_dir: PathBuf,
    stage_dir: PathBuf,
    old_dir: PathBuf,
    incremental_dir: PathBuf,
    stage_raw_output: PathBuf,
    stage_cargo_expected: PathBuf,
    stage_dep_info: PathBuf,
    final_raw_output: PathBuf,
    final_artifact: PathBuf,
    final_dep_info: PathBuf,
}

impl IsolatedReplayPaths {
    fn for_plan(plan: &LeafCompilePlan, plan_path: &Path) -> Option<Self> {
        let cache_dir = plan_path.parent()?;
        let key_prefix = &plan.cache_key[..plan.cache_key.len().min(24)];
        if key_prefix.is_empty() {
            return None;
        }
        let raw_name = plan.raw_output_path.file_name()?;
        let expected_name = plan.cargo_expected_path.file_name()?;
        let uplifted_name = plan.uplifted_artifact_path.file_name()?;
        let dep_info_name = plan.dep_info_path.file_name()?;

        let replay_root = cache_dir.join(key_prefix);
        let out_dir = replay_root.join("out");
        let stage_dir = replay_root.join("out.stage");
        let old_dir = replay_root.join("out.old");
        let incremental_dir = replay_root.join("incremental");
        let uplifted_dir = replay_root.join("uplifted");

        Some(Self {
            stage_raw_output: stage_dir.join(raw_name),
            stage_cargo_expected: stage_dir.join(expected_name),
            stage_dep_info: stage_dir.join(dep_info_name),
            final_raw_output: out_dir.join(raw_name),
            final_artifact: uplifted_dir.join(uplifted_name),
            final_dep_info: out_dir.join(dep_info_name),
            out_dir,
            stage_dir,
            old_dir,
            incremental_dir,
        })
    }
}

fn cleanup_stale_replay_outputs(plan_path: &Path, cache_key: &str) {
    let Some(cache_dir) = plan_path.parent() else {
        return;
    };
    let key_prefix = &cache_key[..cache_key.len().min(24)];
    if key_prefix.is_empty() {
        return;
    }
    let replay_root = cache_dir.join(key_prefix);
    for sub in ["out", "out.stage", "out.old", "uplifted"] {
        let dir = replay_root.join(sub);
        if dir.exists() && fs::remove_dir_all(&dir).is_err() {
            // Best-effort cleanup of stale isolated replay artifacts after fresh Cargo build.
        }
    }
}

fn replace_dir_from_stage(stage_dir: &Path, dst_dir: &Path, old_dir: &Path) -> std::io::Result<()> {
    if old_dir.exists() {
        fs::remove_dir_all(old_dir)?;
    }
    let had_dst = dst_dir.exists();
    if had_dst {
        fs::rename(dst_dir, old_dir)?;
    }
    if let Err(err) = fs::rename(stage_dir, dst_dir) {
        if had_dst && fs::rename(old_dir, dst_dir).is_err() {
            // Best-effort rollback of previous replay output directory.
        }
        return Err(err);
    }
    if had_dst && fs::remove_dir_all(old_dir).is_err() {
        // Best-effort cleanup of replaced replay output directory.
    }
    Ok(())
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ParsedDepInfo {
    pub(crate) paths: Vec<PathBuf>,
    pub(crate) env_deps: BTreeMap<String, Option<String>>,
}

/// Compute the deterministic sidecar path `<target_dir>/mires-leaf-cache/<key[..24]>.json`
/// and full SHA-256 cache key for this build identity.
///
/// Fails closed (`None`) if `id.invocation_cwd` cannot be canonicalized.
pub(crate) fn compute_plan_key_and_path(id: &LeafReplayIdentity<'_>) -> Option<(String, PathBuf)> {
    let cwd_canon = fs::canonicalize(id.invocation_cwd)
        .ok()
        .map(strip_windows_verbatim_prefix)?;
    let env_map = collect_key_affecting_env();
    let key = compute_leaf_cache_key(id, &cwd_canon, &env_map);
    let path = id
        .target_dir
        .join(LEAF_CACHE_DIR_NAME)
        .join(format!("{}.json", &key.as_str()[..24]));
    Some((key.as_str().to_owned(), path))
}

fn collect_key_affecting_env() -> BTreeMap<OsString, OsString> {
    collect_key_affecting_env_from(env::vars_os())
}

fn collect_key_affecting_env_from<I>(vars: I) -> BTreeMap<OsString, OsString>
where
    I: IntoIterator<Item = (OsString, OsString)>,
{
    let mut out = BTreeMap::new();
    for (k, v) in vars {
        if let Some(ks) = k.to_str() {
            if matches!(
                ks,
                "CARGO_MAKEFLAGS"
                    | "RUSTC_WRAPPER"
                    | "RUSTC_WORKSPACE_WRAPPER"
                    | ENV_WRAPPER_ACTIVE
                    | ENV_WRAPPER_CONFIG
                    | ENV_LEAF_PLAN_OUT
                    | ENV_LEAF_FASTPATH
                    | ENV_NO_LEAF_FASTPATH
                    | ENV_DAEMON_SOCK
                    | wrapper::ENV_LINK_WRAPPER
                    | wrapper::ENV_REAL_JSC_LINK
                    | wrapper::ENV_TEST_CRATE_NAME
            ) || is_secret_cargo_env_key(ks)
            {
                continue;
            }
            if ks.starts_with("CARGO_")
                || ks.starts_with("RUSTC_")
                || ks.starts_with("MIRES_")
                || ks == "RUSTFLAGS"
                || ks == "RUSTUP_TOOLCHAIN"
                || ks == "RUSTC"
            {
                out.insert(k, v);
            }
        } else {
            #[cfg(unix)]
            {
                use std::os::unix::ffi::OsStrExt;
                let bytes = k.as_bytes();
                if bytes.starts_with(b"CARGO_")
                    || bytes.starts_with(b"RUSTC_")
                    || bytes.starts_with(b"MIRES_")
                {
                    out.insert(k, v);
                }
            }
        }
    }
    out
}

fn compute_leaf_cache_key(
    id: &LeafReplayIdentity<'_>,
    invocation_cwd_canon: &Path,
    env_map: &BTreeMap<OsString, OsString>,
) -> Sha256Hex {
    let mut hasher = Sha256::new();
    let manifest_canon = canonicalize_clean(&id.ctx.package.manifest_path);
    let target_dir_canon = canonicalize_clean(id.target_dir);
    let target_kind = match &id.ctx.target {
        SelectedTarget::Lib { .. } => "lib",
        SelectedTarget::Bin { .. } => "bin",
    };

    for part in [
        "mires-leaf-replay-v3",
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
    hasher.update(b"cwd=");
    update_hasher_os_str(&mut hasher, invocation_cwd_canon.as_os_str());
    hasher.update([0u8]);
    hasher.update((id.cargo.features.len() as u64).to_le_bytes());
    for feat in &id.cargo.features {
        hasher.update(feat.as_bytes());
        hasher.update([0u8]);
    }
    hasher.update((env_map.len() as u64).to_le_bytes());
    for (k, v) in env_map {
        update_hasher_os_str(&mut hasher, k);
        hasher.update(b"=");
        update_hasher_os_str(&mut hasher, v);
        hasher.update([0u8]);
    }
    let digest: [u8; 32] = hasher.finalize().into();
    Sha256Hex::from_digest_bytes(&digest)
}

/// Attempt to satisfy this build via Direct `rustc` Leaf Replay (or instant zero-change hit)
/// without spawning Cargo. Always fails closed to [`LeafReplayOutcome::Miss`] on any ambiguity.
///
/// Acquires `<target_dir>/<target_name>/<profile_dir>/.cargo-lock` across validation, direct
/// `rustc`, uplift, and plan refresh, and always drops the lock before returning so Cargo
/// fallback never deadlocks.
pub(crate) fn try_replay(
    id: &LeafReplayIdentity<'_>,
    cache_key: &str,
    plan_path: &Path,
    daemon_sock: Option<&Path>,
) -> LeafReplayOutcome {
    if !is_leaf_fastpath_enabled() {
        return LeafReplayOutcome::Miss("disabled (set MIRES_LEAF_FASTPATH=1 to opt in)");
    }
    if id.ctx.package.has_build_script || id.ctx.package.manifest_dir.join("build.rs").is_file() {
        return LeafReplayOutcome::Miss("leaf crate has build.rs");
    }
    if !plan_path.is_file() {
        return LeafReplayOutcome::Miss("no cached leaf plan");
    }
    let Ok(_lock) = TargetDirLock::acquire_for_build(id) else {
        return LeafReplayOutcome::Miss("failed to acquire target .cargo-lock");
    };
    try_replay_locked(
        id,
        cache_key,
        plan_path,
        daemon_sock,
        SystemTime::now(),
        LiveEnvSource::process(),
    )
}

#[cfg(test)]
pub(crate) fn try_replay_at(
    id: &LeafReplayIdentity<'_>,
    cache_key: &str,
    plan_path: &Path,
    daemon_sock: Option<&Path>,
    now: SystemTime,
    live_env_override: Option<&BTreeMap<String, String>>,
) -> LeafReplayOutcome {
    let env_source = match live_env_override {
        Some(map) => LiveEnvSource::Utf8(map),
        None => LiveEnvSource::process(),
    };
    try_replay_with_env_source(id, cache_key, plan_path, daemon_sock, now, env_source)
}

#[cfg(test)]
fn try_replay_with_env_source(
    id: &LeafReplayIdentity<'_>,
    cache_key: &str,
    plan_path: &Path,
    daemon_sock: Option<&Path>,
    now: SystemTime,
    live_env: LiveEnvSource<'_>,
) -> LeafReplayOutcome {
    if id.ctx.package.has_build_script || id.ctx.package.manifest_dir.join("build.rs").is_file() {
        return LeafReplayOutcome::Miss("leaf crate has build.rs");
    }
    if !plan_path.is_file() {
        return LeafReplayOutcome::Miss("no cached leaf plan");
    }
    let Ok(_lock) = TargetDirLock::acquire_for_build(id) else {
        return LeafReplayOutcome::Miss("failed to acquire target .cargo-lock");
    };
    try_replay_locked(id, cache_key, plan_path, daemon_sock, now, live_env)
}

fn try_replay_locked(
    id: &LeafReplayIdentity<'_>,
    cache_key: &str,
    plan_path: &Path,
    daemon_sock: Option<&Path>,
    now: SystemTime,
    live_env: LiveEnvSource<'_>,
) -> LeafReplayOutcome {
    let Ok(raw) = fs::read(plan_path) else {
        return LeafReplayOutcome::Miss("no cached leaf plan");
    };
    let Ok(mut plan) = serde_json::from_slice::<LeafCompilePlan>(&raw) else {
        return LeafReplayOutcome::Miss("corrupt leaf plan JSON");
    };

    if let Err(reason) = validate_plan_for_replay(&plan, id, cache_key, now, live_env) {
        return LeafReplayOutcome::Miss(reason);
    }

    if can_skip_rustc_unchanged(&plan, now, live_env) {
        let artifact_path = plan.active_artifact_path().to_path_buf();
        let raw_output_path = plan.active_raw_output_path().to_path_buf();
        if id.verbose {
            eprintln!(
                "cargo-mires (leaf-replay): zero-change hit for `{}` ({})",
                id.ctx.package.name,
                artifact_path.display()
            );
        }
        return LeafReplayOutcome::Hit {
            artifact_path,
            raw_output_path,
        };
    }

    let Some(replay) = IsolatedReplayPaths::for_plan(&plan, plan_path) else {
        return LeafReplayOutcome::Miss("failed to derive isolated replay output paths");
    };
    let Some(direct_args) = rewrite_argv_for_direct_rustc_isolated(
        &plan.argv,
        &replay.stage_dir,
        &replay.stage_raw_output,
        &replay.stage_dep_info,
        &replay.incremental_dir,
    ) else {
        return LeafReplayOutcome::Miss("rustc argv cannot be isolated from Cargo target dir");
    };

    if replay.stage_dir.exists() && fs::remove_dir_all(&replay.stage_dir).is_err() {
        return LeafReplayOutcome::Miss("failed to clean replay staging directory");
    }
    if fs::create_dir_all(&replay.stage_dir).is_err()
        || fs::create_dir_all(&replay.incremental_dir).is_err()
    {
        return LeafReplayOutcome::Miss("failed to create isolated replay directories");
    }
    let stage_guard = TempDirGuard::new(replay.stage_dir.clone());

    // Snapshot all tracked inputs right BEFORE spawning direct `rustc` so any mid-replay save
    // invalidates the plan rather than stamping post-compile inputs onto stale JS output.
    let pre_replay_snapshot = PreBuildInputSnapshot::capture_before_replay(&plan, now);

    if id.verbose {
        eprintln!(
            "cargo-mires (leaf-replay): direct rustc replay for `{}` via {}",
            id.ctx.package.name,
            plan.rustc_bin.display()
        );
    }

    match execute_direct_rustc(&plan, &direct_args, daemon_sock, live_env) {
        DirectRustcResult::Success => {}
        DirectRustcResult::CompileFailed(err) => return LeafReplayOutcome::CompileFailed(err),
        DirectRustcResult::SpawnFailed => {
            return LeafReplayOutcome::Miss("direct rustc failed to spawn");
        }
    }

    let stage_paths = ProgramOutputPaths {
        raw_output: replay.stage_raw_output.clone(),
        cargo_expected: replay.stage_cargo_expected.clone(),
    };
    let Some(actual_raw) = wrapper::bridge_program_output(&stage_paths) else {
        return LeafReplayOutcome::Miss("direct rustc produced no raw artifact");
    };
    if actual_raw != replay.stage_raw_output || !replay.stage_raw_output.is_file() {
        return LeafReplayOutcome::Miss("raw artifact path mismatch after direct rustc");
    }
    if !replay.stage_dep_info.is_file() {
        return LeafReplayOutcome::Miss("direct rustc produced no isolated .d dep-info file");
    }

    let stage_dir_owned = stage_guard.defuse();
    if replace_dir_from_stage(&stage_dir_owned, &replay.out_dir, &replay.old_dir).is_err() {
        if stage_dir_owned.exists() && fs::remove_dir_all(&stage_dir_owned).is_err() {
            // Best-effort cleanup of failed stage directory.
        }
        return LeafReplayOutcome::Miss("failed to promote isolated replay output directory");
    }
    if hard_link_or_copy(&replay.final_raw_output, &replay.final_artifact).is_err() {
        return LeafReplayOutcome::Miss("failed to link isolated direct rustc artifact");
    }

    plan.active_output = ActiveLeafOutput::Replay {
        raw_output_path: replay.final_raw_output.clone(),
        artifact_path: replay.final_artifact.clone(),
        dep_info_path: replay.final_dep_info.clone(),
    };

    // Refresh `.d`-derived stamps and output stamps ONLY if zero tracked inputs changed during
    // direct `rustc` and no newly discovered `.d` input has `mtime >= pre_replay_now`. Otherwise
    // delete the plan file so the very next build MUST recompile the newly saved edit.
    let post_replay_now = SystemTime::now().max(now);
    let refreshed = pre_replay_snapshot
        .as_ref()
        .is_some_and(|pre| refresh_plan_after_replay(&mut plan, now, post_replay_now, pre));
    if refreshed {
        if let Ok(serialized) = serde_json::to_vec(&plan) {
            if write_file_atomic(plan_path, &serialized).is_err() {
                remove_plan_file_best_effort(plan_path);
            }
        } else {
            remove_plan_file_best_effort(plan_path);
        }
    } else {
        remove_plan_file_best_effort(plan_path);
    }

    LeafReplayOutcome::Hit {
        artifact_path: replay.final_artifact,
        raw_output_path: replay.final_raw_output,
    }
}

fn validate_plan_for_replay(
    plan: &LeafCompilePlan,
    id: &LeafReplayIdentity<'_>,
    expected_key: &str,
    now: SystemTime,
    live_env: LiveEnvSource<'_>,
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
    let active_dep_info = plan.active_dep_info_path();
    if !active_dep_info.is_file() {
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
    if !cargo_injected_outer_env_still_matches(
        &plan.outer_env_salt,
        &plan.cargo_injected_outer_env,
        live_env,
    ) {
        return Err("outer env changed for Cargo-injected [env] variable");
    }
    if plan.has_cargo_config_env && !env_deps_still_match(&plan.env_deps, &plan.env, live_env) {
        return Err("env-dep changed while .cargo/config [env] is present");
    }
    if !non_leaf_env_deps_still_match(&plan.non_leaf_env_deps, live_env) {
        return Err("non-leaf dependency env var changed");
    }

    // Re-parse the live `.d` file and ensure every external (non-leaf) file it currently lists
    // is accounted for in `non_leaf_dep_stamps` (defends against stale or externally rewritten `.d`).
    let Ok(dep_text) = fs::read_to_string(active_dep_info) else {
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
        nested_pkg_dirs: &plan.nested_pkg_dirs,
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
    live_env: LiveEnvSource<'_>,
) -> bool {
    if plan.leaf_dep_stamps.is_empty() || plan.output_stamps.is_empty() {
        return false;
    }
    let active_raw = plan.active_raw_output_path();
    let active_artifact = plan.active_artifact_path();
    if !active_raw.is_file() || !active_artifact.is_file() {
        return false;
    }
    if plan.has_parts_dir {
        let Some(parts_dir) = parts_dir_for_raw(active_raw) else {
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
    env_deps_still_match(&plan.env_deps, &plan.env, live_env)
}

fn read_live_env_value(key: &str, live_env: LiveEnvSource<'_>) -> LiveEnvValue {
    match live_env {
        LiveEnvSource::Process(_) => match env::var_os(key) {
            None => LiveEnvValue::Unset,
            Some(os) => match os.into_string() {
                Ok(s) => LiveEnvValue::Utf8(s),
                Err(non_utf8) => LiveEnvValue::NonUtf8(non_utf8),
            },
        },
        #[cfg(test)]
        LiveEnvSource::Utf8(overrides) => match overrides.get(key) {
            Some(s) => LiveEnvValue::Utf8(s.clone()),
            None => LiveEnvValue::Unset,
        },
        #[cfg(all(test, unix))]
        LiveEnvSource::Os(overrides) => match overrides.get(OsStr::new(key)) {
            None => LiveEnvValue::Unset,
            Some(os) => match os.to_str() {
                Some(s) => LiveEnvValue::Utf8(s.to_owned()),
                None => LiveEnvValue::NonUtf8(os.clone()),
            },
        },
    }
}

fn live_env_matches_expected(actual: &LiveEnvValue, expected: Option<&str>) -> bool {
    match (actual, expected) {
        (LiveEnvValue::Unset, None) => true,
        (LiveEnvValue::Utf8(v), Some(exp)) => v == exp,
        // Non-UTF-8 on any referenced `# env-dep:` key always fails closed.
        (LiveEnvValue::NonUtf8(_), _)
        | (LiveEnvValue::Unset, Some(_))
        | (LiveEnvValue::Utf8(_), None) => false,
    }
}

fn hash_live_outer_env(salt: &str, key: &str, live_env: LiveEnvSource<'_>) -> Option<String> {
    match read_live_env_value(key, live_env) {
        LiveEnvValue::Unset => None,
        LiveEnvValue::Utf8(s) => Some(hash_env_entry(salt, OsStr::new(key), OsStr::new(&s))),
        LiveEnvValue::NonUtf8(os) => Some(hash_env_entry(salt, OsStr::new(key), &os)),
    }
}

fn cargo_injected_outer_env_still_matches(
    salt: &str,
    expected_map: &BTreeMap<String, Option<String>>,
    live_env: LiveEnvSource<'_>,
) -> bool {
    for (key, expected_hash) in expected_map {
        let actual_hash = hash_live_outer_env(salt, key, live_env);
        if actual_hash != *expected_hash {
            return false;
        }
    }
    true
}

fn non_leaf_env_deps_still_match(
    non_leaf_env_deps: &BTreeMap<String, Option<String>>,
    live_env: LiveEnvSource<'_>,
) -> bool {
    for (key, expected) in non_leaf_env_deps {
        let actual = read_live_env_value(key, live_env);
        if !live_env_matches_expected(&actual, expected.as_deref()) {
            return false;
        }
    }
    true
}

fn env_deps_still_match(
    env_deps: &BTreeMap<String, Option<String>>,
    plan_env: &BTreeMap<String, String>,
    live_env: LiveEnvSource<'_>,
) -> bool {
    for (key, expected) in env_deps {
        // User-controlled `MIRES_*` env vars are mirrored into `plan_env` when set (including
        // empty strings), so always validate them against the live process env. Other `plan_env`
        // entries (such as Cargo-injected `CARGO_PKG_*` or `.cargo/config.toml` `[env] force = true`
        // vars, whose outer env values are separately hashed by `cargo_injected_outer_env`) keep
        // `plan_env` precedence.
        let actual = if key.starts_with("MIRES_") {
            read_live_env_value(key, live_env)
        } else if let Some(val) = plan_env.get(key) {
            LiveEnvValue::Utf8(val.clone())
        } else {
            read_live_env_value(key, live_env)
        };
        if !live_env_matches_expected(&actual, expected.as_deref()) {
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
    direct_args: &[String],
    daemon_sock: Option<&Path>,
    live_env: LiveEnvSource<'_>,
) -> DirectRustcResult {
    let mut cmd = Command::new(&plan.rustc_bin);
    cmd.args(direct_args)
        .current_dir(&plan.cwd)
        .env_remove(ENV_WRAPPER_ACTIVE)
        .env_remove(ENV_WRAPPER_CONFIG)
        .env_remove(ENV_LEAF_PLAN_OUT)
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .env_remove("CARGO_MAKEFLAGS")
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());

    match live_env {
        LiveEnvSource::Process(_) => {}
        #[cfg(test)]
        LiveEnvSource::Utf8(overrides) => {
            for (k, v) in overrides {
                cmd.env(k, v);
            }
        }
        #[cfg(all(test, unix))]
        LiveEnvSource::Os(overrides) => {
            for (k, v) in overrides {
                cmd.env(k, v);
            }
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

fn rewrite_emit_spec_for_isolation(spec: &str, dep_info: &str) -> Option<String> {
    let mut parts = Vec::new();
    for item in spec.split(',') {
        if item.starts_with("dep-info=") {
            parts.push(format!("dep-info={dep_info}"));
        } else if item.contains('=') {
            // Any other explicit `--emit=<kind>=<path>` could write outside the isolated dir.
            return None;
        } else {
            parts.push(item.to_owned());
        }
    }
    Some(parts.join(","))
}

/// Strip Cargo's JSON-diagnostic flags, select `--error-format=human`, and redirect `--out-dir`,
/// `-o`, `--emit=dep-info=...`, and `-C incremental=...` into leaf replay's isolated directory so
/// direct `rustc` replay NEVER overwrites Cargo-owned artifacts, `.d` files, or incremental state.
///
/// Fails closed (`None`) if the invocation lacks both `--out-dir` and `-o`, contains an explicit
/// `--emit=<kind>=<path>` other than `dep-info=`, or uses non-UTF-8 isolated output paths.
pub(crate) fn rewrite_argv_for_direct_rustc_isolated(
    argv: &[String],
    out_dir: &Path,
    raw_output: &Path,
    dep_info: &Path,
    incremental_dir: &Path,
) -> Option<Vec<String>> {
    let out_dir_str = out_dir.to_str()?;
    let raw_output_str = raw_output.to_str()?;
    let dep_info_str = dep_info.to_str()?;
    let inc_dir_str = incremental_dir.to_str()?;

    let mut out = Vec::with_capacity(argv.len() + 2);
    let mut saw_output_target = false;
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
        if arg == "--out-dir" {
            let _ = argv.get(index + 1)?;
            out.push("--out-dir".to_owned());
            out.push(out_dir_str.to_owned());
            saw_output_target = true;
            index += 2;
            continue;
        }
        if arg.starts_with("--out-dir=") {
            out.push("--out-dir".to_owned());
            out.push(out_dir_str.to_owned());
            saw_output_target = true;
            index += 1;
            continue;
        }
        if arg == "-o" {
            let _ = argv.get(index + 1)?;
            out.push("-o".to_owned());
            out.push(raw_output_str.to_owned());
            saw_output_target = true;
            index += 2;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("-o") {
            if !rest.is_empty() {
                out.push("-o".to_owned());
                out.push(raw_output_str.to_owned());
                saw_output_target = true;
                index += 1;
                continue;
            }
        }
        if arg == "--emit" {
            let spec = argv.get(index + 1)?;
            let rewritten = rewrite_emit_spec_for_isolation(spec, dep_info_str)?;
            out.push("--emit".to_owned());
            out.push(rewritten);
            index += 2;
            continue;
        }
        if let Some(spec) = arg.strip_prefix("--emit=") {
            let rewritten = rewrite_emit_spec_for_isolation(spec, dep_info_str)?;
            out.push(format!("--emit={rewritten}"));
            index += 1;
            continue;
        }
        if arg == "-C" {
            if let Some(next) = argv.get(index + 1) {
                if next.starts_with("incremental=") {
                    out.push("-C".to_owned());
                    out.push(format!("incremental={inc_dir_str}"));
                    index += 2;
                    continue;
                }
            }
        } else if arg.starts_with("-Cincremental=") {
            out.push("-C".to_owned());
            out.push(format!("incremental={inc_dir_str}"));
            index += 1;
            continue;
        }
        out.push(argv[index].clone());
        index += 1;
    }
    if !saw_output_target {
        return None;
    }
    out.push("--error-format=human".to_owned());
    Some(out)
}

/// Finalize and atomically persist a [`LeafCompilePlan`] after a successful `cargo rustc` run.
///
/// Acquires `<target_dir>/<target_name>/<profile_dir>/.cargo-lock` so concurrent builds never
/// race on plan writes or invalidations. Fails closed (deleting any stale plan file and returning
/// `false`) if any recording invariant cannot be proven or if any input file changed during the
/// build.
pub(crate) fn record_leaf_plan(
    id: &LeafReplayIdentity<'_>,
    cache_key: &str,
    plan_path: &Path,
    capture_path: &Path,
    uplifted_artifact_path: &Path,
    pre_snapshot: Option<&PreBuildInputSnapshot>,
) -> bool {
    if !is_leaf_fastpath_enabled() {
        return false;
    }
    let pre_build_now = pre_snapshot.map_or_else(SystemTime::now, |s| s.started_at);
    record_leaf_plan_inner(
        id,
        cache_key,
        plan_path,
        capture_path,
        uplifted_artifact_path,
        None,
        RecordTiming {
            pre_build_now,
            post_build_now: SystemTime::now().max(pre_build_now),
            pre_snapshot,
        },
        LiveEnvSource::process(),
    )
}

#[cfg(test)]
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

#[cfg(test)]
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
    let env_source = match live_env_override {
        Some(map) => LiveEnvSource::Utf8(map),
        None => LiveEnvSource::process(),
    };
    let pre_snapshot =
        PreBuildInputSnapshot::capture_before_cargo_inner(id, plan_path, dep_files_override, now);
    record_leaf_plan_inner(
        id,
        cache_key,
        plan_path,
        capture_path,
        uplifted_artifact_path,
        dep_files_override,
        RecordTiming {
            pre_build_now: now,
            post_build_now: SystemTime::now().max(now),
            pre_snapshot: Some(&pre_snapshot),
        },
        env_source,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "fail-closed recording core threading identity, paths, pre-build snapshot timing, and live env source"
)]
fn record_leaf_plan_inner(
    id: &LeafReplayIdentity<'_>,
    cache_key: &str,
    plan_path: &Path,
    capture_path: &Path,
    uplifted_artifact_path: &Path,
    dep_files_override: Option<&[PathBuf]>,
    timing: RecordTiming<'_>,
    live_env: LiveEnvSource<'_>,
) -> bool {
    let Ok(_lock) = TargetDirLock::acquire_for_build(id) else {
        remove_plan_file_best_effort(plan_path);
        return false;
    };

    let plan = match build_leaf_compile_plan(
        id,
        cache_key,
        capture_path,
        uplifted_artifact_path,
        dep_files_override,
        timing,
        live_env,
    ) {
        Ok(plan) => plan,
        Err(reason) => {
            if id.verbose {
                eprintln!("cargo-mires (leaf-replay): declined to record leaf plan ({reason})");
            }
            remove_plan_file_best_effort(plan_path);
            return false;
        }
    };

    let Ok(serialized) = serde_json::to_vec(&plan) else {
        remove_plan_file_best_effort(plan_path);
        return false;
    };
    if write_file_atomic(plan_path, &serialized).is_err() {
        remove_plan_file_best_effort(plan_path);
        return false;
    }
    cleanup_stale_replay_outputs(plan_path, cache_key);
    true
}

fn build_leaf_compile_plan(
    id: &LeafReplayIdentity<'_>,
    cache_key: &str,
    capture_path: &Path,
    uplifted_artifact_path: &Path,
    dep_files_override: Option<&[PathBuf]>,
    timing: RecordTiming<'_>,
    live_env: LiveEnvSource<'_>,
) -> std::result::Result<LeafCompilePlan, &'static str> {
    if id.ctx.package.has_build_script || id.ctx.package.manifest_dir.join("build.rs").is_file() {
        return Err("leaf crate has build.rs");
    }
    if leaf_capture_multi_marker(capture_path).exists() {
        return Err("multiple program invocations or uncapturable env");
    }

    let capture_bytes = fs::read(capture_path).map_err(|_| "no wrapper leaf capture written")?;
    let capture = serde_json::from_slice::<WrapperLeafCapture>(&capture_bytes)
        .map_err(|_| "corrupt wrapper leaf capture")?;

    // Defense in depth: refuse to persist any capture that somehow carried a secret Cargo key.
    if capture.env.keys().any(|k| is_secret_cargo_env_key(k)) {
        return Err("secret Cargo env key in capture");
    }

    let dep_info_path = capture.dep_info_path.ok_or("missing dep_info_path")?;
    let dep_info_abs = resolve_against_base(&dep_info_path, &capture.cwd);
    let dep_text = fs::read_to_string(&dep_info_abs).map_err(|_| "failed to read leaf .d file")?;
    let parsed_dep = parse_dep_info_content(&dep_text).ok_or("failed to parse leaf .d file")?;
    if parsed_dep
        .env_deps
        .keys()
        .any(|k| is_secret_cargo_env_key(k))
    {
        return Err("secret Cargo env key in leaf .d");
    }

    let rustc_bin = resolve_direct_rustc_bin(&capture.rustc_bin, &id.toolchain.channel);
    if !rustc_bin.is_file() {
        return Err("resolved rustc_bin does not exist");
    }

    let mut externs = collect_extern_and_search_stamps(
        &capture.argv,
        &capture.cwd,
        &id.toolchain.sysroot_dir,
        timing.post_build_now,
    )
    .ok_or("failed to stamp extern or search-dir artifacts")?;

    let leaf_crate_dir = canonicalize_clean(&id.ctx.package.manifest_dir);
    let leaf_src_targets = scan_src_auto_targets(&leaf_crate_dir.join("src"))
        .map(|t| t.to_sorted_paths())
        .ok_or("failed to scan leaf src auto-targets")?;
    if let Some(pre) = timing.pre_snapshot {
        if pre.leaf_src_targets.as_ref() != Some(&leaf_src_targets) {
            return Err("leaf src auto-targets changed during build");
        }
    }

    let dep_files: Vec<PathBuf> = match dep_files_override {
        Some(explicit) => explicit.to_vec(),
        None => metadata::collect_dep_files_cached(id.ctx, id.cargo)
            .ok_or("failed to load cached dep_files")?,
    };

    let nested_pkg_dirs =
        collect_nested_pkg_dirs(&leaf_crate_dir, &id.ctx.workspace_package_dirs, &dep_files);
    // Fail closed if a nested Cargo package resides inside `leaf/src` (ambiguous ownership with
    // leaf auto-target discovery) or if the leaf crate root `.rs` itself lies inside a nested pkg.
    let leaf_src_dir = leaf_crate_dir.join("src");
    if nested_pkg_dirs
        .iter()
        .any(|nested| nested.starts_with(&leaf_src_dir))
    {
        return Err("nested Cargo package inside leaf src/");
    }
    if let Some(input_src) =
        extract_rustc_input_src_path(&capture.argv, &capture.cwd, &parsed_dep.paths)
    {
        if nested_pkg_dirs
            .iter()
            .any(|nested| input_src.starts_with(nested))
        {
            return Err("leaf crate root inside nested Cargo package");
        }
    }

    let mut local_dep_pkgs = collect_local_dep_packages(
        &dep_files,
        &leaf_crate_dir,
        &nested_pkg_dirs,
        &id.ctx.workspace_root,
    )
    .ok_or("local path dependency has build.rs or invalid manifest")?;

    // When replaying a `--bin` target in a package that also has a library target linked via
    // `--extern <lib>=.../lib<lib>-<hash>.rlib`, include the own-package library in
    // `local_dep_pkgs` so `lib<lib>-<hash>.d` (including `include_str!`/`include_bytes!` files and
    // `# env-dep:` variables consumed by the library) is verified in `non_leaf_dep_stamps` and
    // `non_leaf_env_deps`.
    if matches!(id.ctx.target, SelectedTarget::Bin { .. }) {
        let leaf_manifest = canonicalize_clean(&id.ctx.package.manifest_path);
        match parse_local_dep_manifest(&leaf_manifest) {
            Some(ParsedLocalDepManifest::Package(mut own_pkg)) => {
                own_pkg.pkg_dir = leaf_crate_dir.clone();
                let links_own_lib = externs
                    .direct_externs
                    .iter()
                    .any(|art| artifact_crate_name(art) == Some(own_pkg.crate_name.as_str()));
                if links_own_lib {
                    if own_pkg.has_build_script || id.ctx.package.has_build_script {
                        return Err("own-package library has build script");
                    }
                    if !local_dep_pkgs
                        .iter()
                        .any(|p| p.pkg_dir == own_pkg.pkg_dir && p.crate_name == own_pkg.crate_name)
                    {
                        local_dep_pkgs.push(own_pkg);
                    }
                }
            }
            _ => return Err("failed to parse own package manifest for bin leaf replay"),
        }
    }

    let (manifest_stamps, config_env_keys) = collect_manifest_stamps(
        &id.ctx.package.manifest_path,
        &leaf_crate_dir,
        &nested_pkg_dirs,
        &id.ctx.workspace_root,
        &[&capture.cwd, id.invocation_cwd],
        &dep_files,
        timing,
    )
    .ok_or("manifest or Cargo config stamp verification failed")?;
    if config_env_keys
        .iter()
        .any(|key| is_secret_cargo_env_key(key))
    {
        return Err("secret Cargo env key in Cargo config");
    }
    let has_cargo_config_env = !config_env_keys.is_empty();
    let manifest_paths: BTreeSet<PathBuf> =
        manifest_stamps.iter().map(|s| s.path.clone()).collect();
    let target_dir_canon = canonicalize_clean(id.target_dir);

    let LocalDepInfoSnapshot {
        stamps: local_dep_info_stamps,
        env_deps: non_leaf_env_deps,
    } = collect_local_dep_info_stamps(
        &local_dep_pkgs,
        &mut externs,
        &capture.cwd,
        &id.ctx.workspace_root,
        &target_dir_canon,
        id.ctx.config.cargo_release(),
        &manifest_paths,
        timing,
        live_env,
    )
    .ok_or("failed to verify local path dependency .d dep-info")?;

    let (leaf_extra_src_root, leaf_extra_src_dir) = resolve_external_leaf_src_scope(
        &capture.argv,
        &capture.cwd,
        &parsed_dep.paths,
        &leaf_crate_dir,
        &nested_pkg_dirs,
        &target_dir_canon,
        &dep_files,
        &manifest_paths,
    );

    let leaf_scope = LeafSrcScope {
        crate_dir: &leaf_crate_dir,
        nested_pkg_dirs: &nested_pkg_dirs,
        extra_src_root: leaf_extra_src_root.as_deref(),
        extra_src_dir: leaf_extra_src_dir.as_deref(),
    };
    let (mut non_leaf_dep_stamps, leaf_dep_stamps) = collect_dep_stamps(
        leaf_scope,
        &capture.cwd,
        &dep_files,
        &parsed_dep.paths,
        &manifest_paths,
        timing,
    )
    .ok_or("dependency source stamp verification failed")?;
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
    // Validate that outputs have filenames and `argv` can be isolated away from Cargo's target dir
    // before persisting a replay plan.
    if raw_output_path.file_name().is_none()
        || cargo_expected_path.file_name().is_none()
        || uplifted_path.file_name().is_none()
        || dep_info_abs.file_name().is_none()
    {
        return Err("missing output or dep-info filename");
    }
    let probe_out = PathBuf::from("out");
    let probe_raw = probe_out.join("raw");
    let probe_dep = probe_out.join("dep.d");
    let probe_inc = PathBuf::from("inc");
    rewrite_argv_for_direct_rustc_isolated(
        &capture.argv,
        &probe_out,
        &probe_raw,
        &probe_dep,
        &probe_inc,
    )
    .ok_or("rustc argv cannot be isolated from Cargo target dir")?;
    let (output_stamps, has_parts_dir) =
        collect_output_stamps(&raw_output_path, &uplifted_path, timing.post_build_now)
            .ok_or("failed to stamp build outputs")?;

    let mut all_outer_env_keys: BTreeSet<String> =
        capture.cargo_injected_keys.iter().cloned().collect();
    all_outer_env_keys.extend(config_env_keys);

    let outer_env_salt = if all_outer_env_keys.is_empty() {
        String::new()
    } else {
        generate_env_digest_salt()
    };
    let mut cargo_injected_outer_env = BTreeMap::new();
    for key in &all_outer_env_keys {
        let outer_hash = hash_live_outer_env(&outer_env_salt, key, live_env);
        cargo_injected_outer_env.insert(key.clone(), outer_hash);
    }

    Ok(LeafCompilePlan {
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
        active_output: ActiveLeafOutput::Cargo,
        extern_stamps: externs.stamps.into_values().collect(),
        non_leaf_dep_stamps,
        manifest_stamps,
        leaf_crate_dir,
        nested_pkg_dirs,
        leaf_extra_src_root,
        leaf_extra_src_dir,
        leaf_src_targets,
        leaf_dep_stamps,
        env_deps: parsed_dep.env_deps,
        non_leaf_env_deps,
        outer_env_salt,
        cargo_injected_outer_env,
        has_cargo_config_env,
        output_stamps,
        has_parts_dir,
    })
}

fn resolve_direct_rustc_bin(captured: &Path, channel: &str) -> PathBuf {
    if let Some(direct) = toolchain::locate_rustup_rustc_bin(channel) {
        if direct.is_file() {
            return direct;
        }
    }
    captured.to_path_buf()
}

fn refresh_plan_after_replay(
    plan: &mut LeafCompilePlan,
    pre_replay_now: SystemTime,
    post_replay_now: SystemTime,
    pre_replay_snapshot: &PreBuildInputSnapshot,
) -> bool {
    // 1. Every input tracked before `rustc` started MUST still be completely unchanged.
    if !pre_replay_snapshot.verify_tracked_unchanged() {
        return false;
    }

    let leaf_dir_canon = canonicalize_clean(&plan.leaf_crate_dir);
    let Some(current_targets) =
        scan_src_auto_targets(&leaf_dir_canon.join("src")).map(|t| t.to_sorted_paths())
    else {
        return false;
    };
    if current_targets != plan.leaf_src_targets
        || pre_replay_snapshot.leaf_src_targets.as_ref() != Some(&current_targets)
    {
        return false;
    }

    let Ok(dep_text) = fs::read_to_string(plan.active_dep_info_path()) else {
        return false;
    };
    let Some(parsed_dep) = parse_dep_info_content(&dep_text) else {
        return false;
    };
    if parsed_dep
        .env_deps
        .keys()
        .any(|k| is_secret_cargo_env_key(k))
    {
        return false;
    }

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
        nested_pkg_dirs: &plan.nested_pkg_dirs,
        extra_src_root: plan.leaf_extra_src_root.as_deref(),
        extra_src_dir: plan.leaf_extra_src_dir.as_deref(),
    };

    // 2. Every input listed in the fresh `.d` must match its pre-replay snapshot (or, if newly
    //    discovered, have `mtime < pre_replay_now`).
    for raw_dep in &parsed_dep.paths {
        let resolved = resolve_against_base(raw_dep, &plan.cwd);
        let canon = canonicalize_clean(&resolved);
        let Some(stamp) =
            capture_verified_input_file_stamp(&canon, pre_replay_now, Some(pre_replay_snapshot))
        else {
            return false;
        };
        if leaf_scope.owns(&canon) {
            leaf_map.insert(canon, stamp);
        } else if !manifest_paths.contains(&canon) {
            non_leaf_map.insert(canon, stamp);
        }
    }

    let Some((output_stamps, has_parts_dir)) = collect_output_stamps(
        plan.active_raw_output_path(),
        plan.active_artifact_path(),
        post_replay_now,
    ) else {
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

/// Discover every nested Cargo package directory strictly inside `leaf_crate_dir` from both
/// `cargo metadata`'s workspace packages and `dep_files` manifests.
fn collect_nested_pkg_dirs(
    leaf_crate_dir: &Path,
    workspace_package_dirs: &[PathBuf],
    dep_files: &[PathBuf],
) -> Vec<PathBuf> {
    let mut nested: BTreeSet<PathBuf> = BTreeSet::new();
    for dir in workspace_package_dirs {
        let canon = canonicalize_clean(dir);
        if canon != leaf_crate_dir && canon.starts_with(leaf_crate_dir) {
            nested.insert(canon);
        }
    }
    for dep in dep_files {
        let canon = canonicalize_clean(dep);
        if canon.file_name().and_then(|n| n.to_str()) == Some("Cargo.toml") {
            if let Some(parent) = canon.parent() {
                if parent != leaf_crate_dir && parent.starts_with(leaf_crate_dir) {
                    nested.insert(parent.to_path_buf());
                }
            }
        }
    }
    nested.into_iter().collect()
}

fn is_in_nested_pkg_dirs(canon: &Path, nested_pkg_dirs: &[PathBuf]) -> bool {
    nested_pkg_dirs
        .iter()
        .any(|nested| canon.starts_with(nested))
}

fn is_leaf_owned_under_crate_dir(
    canon: &Path,
    leaf_crate_dir: &Path,
    nested_pkg_dirs: &[PathBuf],
) -> bool {
    canon.starts_with(leaf_crate_dir) && !is_in_nested_pkg_dirs(canon, nested_pkg_dirs)
}

/// Discovers every non-leaf local path dependency package from `dep_files` (including nested
/// packages located strictly inside `leaf_crate_dir`) and fails closed (`None`) if any local path
/// dependency has a `build.rs` or custom build script.
fn collect_local_dep_packages(
    dep_files: &[PathBuf],
    leaf_crate_dir: &Path,
    nested_pkg_dirs: &[PathBuf],
    workspace_root: &Path,
) -> Option<Vec<LocalDepPackage>> {
    let canon_deps: Vec<PathBuf> = dep_files.iter().map(|p| canonicalize_clean(p)).collect();
    let ws_dir = canonicalize_clean(workspace_root);
    let ws_manifest = ws_dir.join("Cargo.toml");
    let ws_lock = ws_dir.join("Cargo.lock");
    let leaf_manifest = leaf_crate_dir.join("Cargo.toml");

    let mut manifests: BTreeSet<PathBuf> = BTreeSet::new();
    let mut manifest_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    for canon in &canon_deps {
        if *canon == leaf_manifest
            || is_leaf_owned_under_crate_dir(canon, leaf_crate_dir, nested_pkg_dirs)
        {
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
            if ws_dir == leaf_crate_dir {
                continue;
            }
            // `collect_workspace_root_files` always includes `<workspace_root>/Cargo.toml`.
            // Only treat a non-virtual root package manifest as a local path dependency when
            // `dep_files` actually contains source paths belonging to `workspace_root` itself.
            let has_root_pkg_sources = canon_deps.iter().any(|dep| {
                dep.starts_with(&ws_dir)
                    && *dep != ws_manifest
                    && *dep != ws_lock
                    && !is_leaf_owned_under_crate_dir(dep, leaf_crate_dir, nested_pkg_dirs)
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

/// Infer the Cargo profile directory name (`debug`, `release`, or custom) from either Cargo's
/// legacy flat `<target>/<triple>/<profile>/deps` or Cargo 1.102+'s per-unit
/// `<target>/<triple>/<profile>/build/<pkg>/<unit-hash>/out` layout.
fn infer_profile_name_from_out_dir(out_dir_canon: Option<&Path>, cargo_release: bool) -> &str {
    if let Some(dir) = out_dir_canon {
        match dir.file_name().and_then(OsStr::to_str) {
            Some("deps") => {
                if let Some(profile) = dir
                    .parent()
                    .and_then(Path::file_name)
                    .and_then(OsStr::to_str)
                {
                    return profile;
                }
            }
            Some("out") => {
                let build_dir = dir.parent().and_then(Path::parent).and_then(Path::parent);
                if build_dir.and_then(Path::file_name).and_then(OsStr::to_str) == Some("build") {
                    if let Some(profile) = build_dir
                        .and_then(Path::parent)
                        .and_then(Path::file_name)
                        .and_then(OsStr::to_str)
                    {
                        return profile;
                    }
                }
            }
            _ => {}
        }
    }
    if cargo_release {
        "release"
    } else {
        "debug"
    }
}

fn scan_host_deps_artifacts(
    target_dir_canon: &Path,
    out_dir_canon: Option<&Path>,
    cargo_release: bool,
    leaf_crate_name: Option<&str>,
) -> Vec<PathBuf> {
    let profile_name = infer_profile_name_from_out_dir(out_dir_canon, cargo_release);
    let host_profile_dir = target_dir_canon.join(profile_name);
    let mut out = Vec::new();
    for dir in crate::util::collect_cargo_artifact_dirs(&host_profile_dir) {
        let dir_canon = canonicalize_clean(&dir);
        let is_out_dir = out_dir_canon == Some(dir_canon.as_path());
        let Ok(entries) = fs::read_dir(&dir_canon) else {
            continue;
        };
        let mut dir_artifacts = Vec::new();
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
            dir_artifacts.push(canonicalize_clean(&path));
        }
        dir_artifacts.sort();
        out.extend(dir_artifacts);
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
    reason = "fail-closed local path dependency dep-info collector threading workspace, target, timing, and env context"
)]
fn collect_local_dep_info_stamps(
    local_dep_pkgs: &[LocalDepPackage],
    externs: &mut ExternSearchArtifacts,
    cwd: &Path,
    workspace_root: &Path,
    target_dir_canon: &Path,
    cargo_release: bool,
    manifest_paths: &BTreeSet<PathBuf>,
    timing: RecordTiming<'_>,
    live_env: LiveEnvSource<'_>,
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
                    let stamp = capture_file_stamp(slot.key(), timing.post_build_now)?;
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
            // The `.d` file itself is generated under `target_dir` during `cargo rustc`.
            let dep_info_stamp = capture_file_stamp(&dep_info, timing.post_build_now)?;
            extra_stamps.insert(dep_info, dep_info_stamp);

            for raw_dep in &parsed.paths {
                let resolved = resolve_dep_info_entry(raw_dep, cwd, workspace_root, &pkg.pkg_dir)?;
                if !manifest_paths.contains(&resolved) {
                    let stamp = capture_verified_input_file_stamp(
                        &resolved,
                        timing.pre_build_now,
                        timing.pre_snapshot,
                    )?;
                    extra_stamps.insert(resolved, stamp);
                }
            }

            for (env_key, expected_val) in parsed.env_deps {
                if env_key == "OUT_DIR" || is_secret_cargo_env_key(&env_key) {
                    return None;
                }
                if is_cargo_package_env_var(&env_key) {
                    continue;
                }
                let live_val = read_live_env_value(&env_key, live_env);
                if !live_env_matches_expected(&live_val, expected_val.as_deref()) {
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

fn collect_cargo_config_candidate_paths(
    leaf_crate_dir: &Path,
    ws_canon: &Path,
    cwds: &[&Path],
    out: &mut BTreeSet<PathBuf>,
) {
    collect_cargo_config_ancestor_candidates(leaf_crate_dir, out);
    collect_cargo_config_ancestor_candidates(ws_canon, out);
    for cwd_dir in cwds {
        collect_cargo_config_ancestor_candidates(cwd_dir, out);
    }

    if let Some(cargo_home) = env::var_os("CARGO_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(default_cargo_home_dir)
    {
        out.insert(resolve_cargo_config_stamp_path(
            &cargo_home.join("config.toml"),
        ));
        out.insert(resolve_cargo_config_stamp_path(&cargo_home.join("config")));
    }
}

/// Fail-closed iterative traversal of Cargo config files and all transitive `include` directives
/// backed by `crate::cargo_config`.
fn collect_cargo_config_includes_and_env_keys(
    cargo_config_files: &BTreeSet<PathBuf>,
    stamps: &mut BTreeMap<PathBuf, LeafPathStamp>,
    timing: RecordTiming<'_>,
) -> Option<BTreeSet<String>> {
    walk_cargo_config_includes_fail_closed(cargo_config_files, |stamp_path, optional| {
        if optional {
            if !stamps.contains_key(stamp_path) {
                let stamp = capture_verified_input_file_or_absent_stamp(
                    stamp_path,
                    timing.pre_build_now,
                    timing.pre_snapshot,
                )?;
                stamps.insert(stamp_path.to_path_buf(), stamp);
            }
            match stamps.get(stamp_path).map(|s| &s.kind) {
                Some(LeafStampKind::Absent) => Some(ConfigPresence::Absent),
                Some(LeafStampKind::File { .. }) => Some(ConfigPresence::File),
                _ => None,
            }
        } else if let Some(existing) = stamps.get(stamp_path) {
            matches!(existing.kind, LeafStampKind::File { .. }).then_some(ConfigPresence::File)
        } else {
            let stamp = capture_verified_input_file_stamp(
                stamp_path,
                timing.pre_build_now,
                timing.pre_snapshot,
            )?;
            stamps.insert(stamp_path.to_path_buf(), stamp);
            Some(ConfigPresence::File)
        }
    })
}

#[cfg(test)]
fn extract_cargo_config_env_keys(text: &str) -> Option<BTreeSet<String>> {
    crate::cargo_config::parse_cargo_config(text).map(|cfg| cfg.env_keys)
}

fn collect_manifest_stamps(
    leaf_manifest: &Path,
    leaf_crate_dir: &Path,
    nested_pkg_dirs: &[PathBuf],
    workspace_root: &Path,
    cwds: &[&Path],
    dep_files: &[PathBuf],
    timing: RecordTiming<'_>,
) -> Option<(Vec<LeafPathStamp>, BTreeSet<String>)> {
    let mut required_files: BTreeSet<PathBuf> = BTreeSet::new();
    let mut optional_files: BTreeSet<PathBuf> = BTreeSet::new();
    let mut cargo_config_files: BTreeSet<PathBuf> = BTreeSet::new();

    let leaf_manifest_canon = canonicalize_clean(leaf_manifest);
    required_files.insert(leaf_manifest_canon.clone());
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

    collect_cargo_config_candidate_paths(leaf_crate_dir, &ws_canon, cwds, &mut cargo_config_files);

    // Track non-leaf local path dependency manifests & build scripts (including nested packages
    // located strictly inside `leaf_crate_dir`) as manifest stamps.
    for dep in dep_files {
        let canon = canonicalize_clean(dep);
        if canon == leaf_manifest_canon
            || is_leaf_owned_under_crate_dir(&canon, leaf_crate_dir, nested_pkg_dirs)
        {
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
        let stamp =
            capture_verified_input_file_stamp(&path, timing.pre_build_now, timing.pre_snapshot)?;
        stamps.insert(path, stamp);
    }
    for path in optional_files {
        if stamps.contains_key(&path) {
            continue;
        }
        let stamp = capture_verified_input_file_or_absent_stamp(
            &path,
            timing.pre_build_now,
            timing.pre_snapshot,
        )?;
        stamps.insert(path, stamp);
    }

    let config_env_keys =
        collect_cargo_config_includes_and_env_keys(&cargo_config_files, &mut stamps, timing)?;

    Some((stamps.into_values().collect(), config_env_keys))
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
#[expect(
    clippy::too_many_arguments,
    reason = "external leaf source scope resolver threading argv, cwd, dep-info, crate/nested dirs, target dir, and manifests"
)]
fn resolve_external_leaf_src_scope(
    argv: &[String],
    cwd: &Path,
    dep_info_paths: &[PathBuf],
    leaf_crate_dir: &Path,
    nested_pkg_dirs: &[PathBuf],
    target_dir_canon: &Path,
    dep_files: &[PathBuf],
    manifest_paths: &BTreeSet<PathBuf>,
) -> (Option<PathBuf>, Option<PathBuf>) {
    let Some(src_root) = extract_rustc_input_src_path(argv, cwd, dep_info_paths) else {
        return (None, None);
    };
    if src_root.starts_with(leaf_crate_dir)
        || is_in_nested_pkg_dirs(&src_root, nested_pkg_dirs)
        || src_root.starts_with(target_dir_canon)
        || manifest_paths.contains(&src_root)
    {
        return (None, None);
    }

    // Collect non-leaf dependency package directories and their `src/` trees so we never treat a
    // non-leaf dependency crate's own source files as leaf-owned.
    let mut non_leaf_pkg_dirs: BTreeSet<PathBuf> = nested_pkg_dirs.iter().cloned().collect();
    let mut non_leaf_src_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    for nested in nested_pkg_dirs {
        let src_dir = nested.join("src");
        if src_dir.is_dir() {
            non_leaf_src_dirs.insert(src_dir);
        }
    }
    for dep in dep_files {
        let canon = canonicalize_clean(dep);
        if is_leaf_owned_under_crate_dir(&canon, leaf_crate_dir, nested_pkg_dirs) {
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
    nested_pkg_dirs: &'a [PathBuf],
    extra_src_root: Option<&'a Path>,
    extra_src_dir: Option<&'a Path>,
}

impl LeafSrcScope<'_> {
    fn owns(&self, canon: &Path) -> bool {
        if is_in_nested_pkg_dirs(canon, self.nested_pkg_dirs) {
            return false;
        }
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
    timing: RecordTiming<'_>,
) -> Option<(Vec<LeafPathStamp>, Vec<LeafPathStamp>)> {
    let mut non_leaf: BTreeMap<PathBuf, LeafPathStamp> = BTreeMap::new();
    let mut leaf: BTreeMap<PathBuf, LeafPathStamp> = BTreeMap::new();
    let dep_info_canons: BTreeSet<PathBuf> = dep_info_paths
        .iter()
        .map(|raw_dep| canonicalize_clean(&resolve_against_base(raw_dep, cwd)))
        .collect();

    for path in dep_files {
        let canon = canonicalize_clean(path);
        // Only skip `leaf_scope.owns(&canon)` from `non_leaf` when this leaf target's own `.d`
        // (`dep_info_canons`) actually includes it; a `--bin` target depending on the same
        // package's `src/lib.rs` does NOT list `src/lib.rs` in its own `.d`, so `src/lib.rs`
        // must remain in `non_leaf` to force a Cargo rebuild when edited.
        if manifest_paths.contains(&canon)
            || (leaf_scope.owns(&canon) && dep_info_canons.contains(&canon))
        {
            continue;
        }
        let meta = fs::metadata(&canon).ok()?;
        let stamp = if meta.is_file() {
            capture_verified_input_file_stamp(&canon, timing.pre_build_now, timing.pre_snapshot)?
        } else if meta.is_dir() {
            capture_verified_input_dir_stamp(&canon, timing.pre_build_now, timing.pre_snapshot)?
        } else {
            return None;
        };
        non_leaf.insert(canon, stamp);
    }

    for raw_dep in dep_info_paths {
        let resolved = resolve_against_base(raw_dep, cwd);
        let canon = canonicalize_clean(&resolved);
        let stamp =
            capture_verified_input_file_stamp(&canon, timing.pre_build_now, timing.pre_snapshot)?;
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

fn capture_path_any_stamp(path: &Path, now: SystemTime) -> Option<LeafPathStamp> {
    match fs::metadata(path) {
        Ok(meta) if meta.is_file() => capture_file_stamp(path, now),
        Ok(meta) if meta.is_dir() => capture_dir_stamp(path, now),
        Ok(_) => None,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Some(LeafPathStamp {
            path: path.to_path_buf(),
            kind: LeafStampKind::Absent,
        }),
        Err(_) => None,
    }
}

fn collect_tree_files_iterative(root: &Path, out: &mut BTreeSet<PathBuf>) {
    if !root.is_dir() {
        return;
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            if name
                .to_str()
                .is_some_and(|n| n.starts_with('.') || n == "target")
            {
                continue;
            }
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                stack.push(path);
            } else if ft.is_file() {
                out.insert(canonicalize_clean(&path));
            }
        }
    }
}

fn stamp_matches_pre_build(path: &Path, pre: &LeafPathStamp, pre_build_now: SystemTime) -> bool {
    match &pre.kind {
        LeafStampKind::Absent => matches!(
            fs::metadata(path),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound
        ),
        LeafStampKind::File {
            len,
            mtime_secs,
            mtime_nanos,
            racy_sha256,
        } => {
            let Ok(meta) = fs::metadata(path) else {
                return false;
            };
            if !meta.is_file() || meta.len() != *len {
                return false;
            }
            let Ok(modified) = meta.modified() else {
                return false;
            };
            if pre_build_now.duration_since(modified).is_err() {
                return false;
            }
            let Ok(since_epoch) = modified.duration_since(UNIX_EPOCH) else {
                return false;
            };
            if since_epoch.as_secs() != *mtime_secs || since_epoch.subsec_nanos() != *mtime_nanos {
                return false;
            }
            if let Some(expected_sha) = racy_sha256 {
                let Ok(actual_sha) = mires_config::sha256_file(path) else {
                    return false;
                };
                if actual_sha.as_str() != expected_sha.as_str() {
                    return false;
                }
            }
            true
        }
        LeafStampKind::Dir {
            mtime_secs,
            mtime_nanos,
            racy_entries,
        } => {
            let Ok(meta) = fs::metadata(path) else {
                return false;
            };
            if !meta.is_dir() {
                return false;
            }
            let Ok(modified) = meta.modified() else {
                return false;
            };
            if pre_build_now.duration_since(modified).is_err() {
                return false;
            }
            let Ok(since_epoch) = modified.duration_since(UNIX_EPOCH) else {
                return false;
            };
            if since_epoch.as_secs() != *mtime_secs || since_epoch.subsec_nanos() != *mtime_nanos {
                return false;
            }
            if let Some(expected_entries) = racy_entries {
                let Some(actual_entries) = read_sorted_dir_entries(path) else {
                    return false;
                };
                if actual_entries != *expected_entries {
                    return false;
                }
            }
            true
        }
    }
}

/// Capture an input file's stamp anchored to `pre_build_now` and verify it was NOT modified
/// during the build (fail-closed TOCTOU protection).
///
/// - If `path` was snapshotted before the build, it must still match the pre-build snapshot
///   (exact `len`, `mtime`, and `racy_sha256` when within `RACY_MTIME_WINDOW`) with
///   `mtime <= pre_build_now`.
/// - If `path` was not in the pre-build snapshot, its `mtime` must be settled at least
///   `RACY_MTIME_WINDOW` before `pre_build_now` so coarse kernel clocks (Linux
///   `CLOCK_REALTIME_COARSE`) and 1s-granularity filesystems cannot misclassify a mid-build
///   edit as pre-build.
fn capture_verified_input_file_stamp(
    path: &Path,
    pre_build_now: SystemTime,
    pre_snapshot: Option<&PreBuildInputSnapshot>,
) -> Option<LeafPathStamp> {
    if let Some(pre) = pre_snapshot.and_then(|snap| snap.lookup(path)) {
        if !matches!(pre.kind, LeafStampKind::File { .. }) {
            return None;
        }
        return stamp_matches_pre_build(path, pre, pre_build_now).then(|| pre.clone());
    }
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let modified = meta.modified().ok()?;
    let age = pre_build_now.duration_since(modified).ok()?;
    if age < RACY_MTIME_WINDOW {
        return None;
    }
    let since_epoch = modified.duration_since(UNIX_EPOCH).ok()?;
    Some(LeafPathStamp {
        path: path.to_path_buf(),
        kind: LeafStampKind::File {
            len: meta.len(),
            mtime_secs: since_epoch.as_secs(),
            mtime_nanos: since_epoch.subsec_nanos(),
            racy_sha256: None,
        },
    })
}

fn capture_verified_input_file_or_absent_stamp(
    path: &Path,
    pre_build_now: SystemTime,
    pre_snapshot: Option<&PreBuildInputSnapshot>,
) -> Option<LeafPathStamp> {
    if let Some(pre) = pre_snapshot.and_then(|snap| snap.lookup(path)) {
        if matches!(pre.kind, LeafStampKind::Dir { .. }) {
            return None;
        }
        return stamp_matches_pre_build(path, pre, pre_build_now).then(|| pre.clone());
    }
    match fs::metadata(path) {
        Ok(meta) if meta.is_file() => capture_verified_input_file_stamp(path, pre_build_now, None),
        Ok(_) => None,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Some(LeafPathStamp {
            path: path.to_path_buf(),
            kind: LeafStampKind::Absent,
        }),
        Err(_) => None,
    }
}

fn capture_verified_input_dir_stamp(
    path: &Path,
    pre_build_now: SystemTime,
    pre_snapshot: Option<&PreBuildInputSnapshot>,
) -> Option<LeafPathStamp> {
    if let Some(pre) = pre_snapshot.and_then(|snap| snap.lookup(path)) {
        if !matches!(pre.kind, LeafStampKind::Dir { .. }) {
            return None;
        }
        return stamp_matches_pre_build(path, pre, pre_build_now).then(|| pre.clone());
    }
    let meta = fs::metadata(path).ok()?;
    if !meta.is_dir() {
        return None;
    }
    let modified = meta.modified().ok()?;
    let age = pre_build_now.duration_since(modified).ok()?;
    if age < RACY_MTIME_WINDOW {
        return None;
    }
    let since_epoch = modified.duration_since(UNIX_EPOCH).ok()?;
    Some(LeafPathStamp {
        path: path.to_path_buf(),
        kind: LeafStampKind::Dir {
            mtime_secs: since_epoch.as_secs(),
            mtime_nanos: since_epoch.subsec_nanos(),
            racy_entries: None,
        },
    })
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
    use crate::cargo_config::{
        parse_cargo_config, CargoConfigInclude, MAX_CARGO_CONFIG_INCLUDE_DEPTH,
    };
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
                manifest_dir: leaf_dir.clone(),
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
                use_client: crate::cli::UseClientMode::Off,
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
            workspace_package_dirs: vec![leaf_dir.clone(), shared_dir],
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

        let raw_name = raw_output.file_name().unwrap().to_str().unwrap();
        let dep_name = dep_info.file_name().unwrap().to_str().unwrap();
        let default_out_dir = raw_output.parent().unwrap();
        let script = dir.join("mock-rustc.sh");
        let body = format!(
            "#!/bin/sh\n\
             printf 'ran:%s\\n' \"$*\" >> '{}'\n\
             OUT_DIR='{}'\n\
             PREV=''\n\
             for arg in \"$@\"; do\n\
               if [ \"$PREV\" = \"--out-dir\" ]; then\n\
                 OUT_DIR=\"$arg\"\n\
                 PREV=''\n\
                 continue\n\
               fi\n\
               case \"$arg\" in\n\
                 --out-dir) PREV=\"--out-dir\" ;;\n\
                 --out-dir=*) OUT_DIR=\"${{arg#--out-dir=}}\" ;;\n\
               esac\n\
             done\n\
             if [ \"${{MOCK_RUSTC_FAIL:-0}}\" = \"1\" ]; then\n\
               echo 'error[E0308]: mismatched types' >&2\n\
               exit 1\n\
             fi\n\
             printf 'export const compiled = %s;\\n' \"${{MOCK_RUSTC_TAG:-ok}}\" > \"$OUT_DIR/{raw_name}\"\n\
             if [ -n \"${{MOCK_EXTRA_DEP:-}}\" ]; then\n\
               printf '%s: %s %s\\n' \"$OUT_DIR/{dep_name}\" 'crates/app/src/lib.rs' \"$MOCK_EXTRA_DEP\" > \"$OUT_DIR/{dep_name}\"\n\
             else\n\
               cp '{}' \"$OUT_DIR/{dep_name}\"\n\
             fi\n",
            log.display(),
            default_out_dir.display(),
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
        let parsed_set: BTreeSet<PathBuf> = parsed.paths.iter().cloned().collect();
        let expected_set: BTreeSet<PathBuf> = BTreeSet::from([
            PathBuf::from("/ws/dir with space/lib.rs"),
            PathBuf::from(r"C:\Users\dev\my proj\inc.txt"),
        ]);
        assert_eq!(parsed.paths.len(), 2);
        assert_eq!(parsed_set, expected_set);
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
    fn rewrites_argv_stripping_json_diagnostic_flags_and_isolating_outputs_for_direct_rustc() {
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
            "--out-dir",
            "/cargo/target/debug/deps",
            "--emit=dep-info=/cargo/target/debug/deps/app.d,link",
            "-C",
            "incremental=/cargo/target/debug/incremental",
            "src/lib.rs",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let iso_out = Path::new("/iso/out");
        let iso_raw = Path::new("/iso/out/app");
        let iso_dep = Path::new("/iso/out/app.d");
        let iso_inc = Path::new("/iso/inc");
        assert_eq!(
            rewrite_argv_for_direct_rustc_isolated(&argv, iso_out, iso_raw, iso_dep, iso_inc),
            Some(vec![
                "--crate-name".to_owned(),
                "app".to_owned(),
                "--out-dir".to_owned(),
                "/iso/out".to_owned(),
                "--emit=dep-info=/iso/out/app.d,link".to_owned(),
                "-C".to_owned(),
                "incremental=/iso/inc".to_owned(),
                "src/lib.rs".to_owned(),
                "--error-format=human".to_owned(),
            ])
        );

        // Fails closed when neither `--out-dir` nor `-o` is present.
        let no_out = vec!["--crate-name".to_owned(), "app".to_owned()];
        assert_eq!(
            rewrite_argv_for_direct_rustc_isolated(&no_out, iso_out, iso_raw, iso_dep, iso_inc),
            None
        );

        // Fails closed on explicit `--emit=link=<path>` that could overwrite Cargo outputs.
        let explicit_link = vec![
            "--out-dir".to_owned(),
            "/cargo/out".to_owned(),
            "--emit=dep-info,link=/cargo/target/app.wasm".to_owned(),
        ];
        assert_eq!(
            rewrite_argv_for_direct_rustc_isolated(
                &explicit_link,
                iso_out,
                iso_raw,
                iso_dep,
                iso_inc
            ),
            None
        );
    }

    #[test]
    fn fastpath_opt_in_and_disable_flags_parse_fail_closed() {
        assert!(!is_leaf_fastpath_opt_in_value(None));
        for falsy in ["", "   ", "0", "false", "FALSE", "off", "no", "bogus"] {
            assert!(!is_leaf_fastpath_opt_in_value(Some(falsy)), "{falsy:?}");
        }
        for truthy in ["1", "true", "TRUE", "yes", "on"] {
            assert!(is_leaf_fastpath_opt_in_value(Some(truthy)), "{truthy:?}");
        }

        assert!(!is_leaf_fastpath_disabled_value(None));
        for falsy in ["", "   ", "0", "false", "FALSE", "off", "no"] {
            assert!(!is_leaf_fastpath_disabled_value(Some(falsy)), "{falsy:?}");
        }
        for truthy in ["1", "true", "TRUE", "yes", "on", "bogus"] {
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
    fn settle_file_mtime(path: &Path) {
        let settled = SystemTime::now() - RACY_MTIME_WINDOW - Duration::from_secs(2);
        fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(settled)
            .unwrap();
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
        settle_file_mtime(&outside_inc);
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
            cargo_injected_keys: Vec::new(),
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
            invocation_cwd: &fx.ctx.workspace_root,
            build_fp: "buildfp-1",
            link_fp: "linkfp-1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");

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

        // 3. Changing `# env-dep:APP_MODE` triggers direct rustc replay (never serves stale!)
        //    and writes into isolated replay outputs without overwriting Cargo's `uplifted`!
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
        let LeafReplayOutcome::Hit {
            artifact_path: env_artifact,
            raw_output_path: env_raw,
        } = env_hit
        else {
            panic!("expected Hit on env_changed replay, got {env_hit:?}");
        };
        assert_ne!(env_artifact, fx.uplifted);
        assert!(fs::read_to_string(&env_artifact)
            .unwrap()
            .contains("env_changed"));
        assert!(fs::read_to_string(&env_raw)
            .unwrap()
            .contains("env_changed"));
        assert!(
            fs::read_to_string(&fx.uplifted)
                .unwrap()
                .contains("return 1"),
            "direct replay must never overwrite Cargo's uplifted artifact"
        );
        assert_eq!(fs::read_to_string(&fx.log).unwrap().lines().count(), 1);
        assert!(fs::read_to_string(&fx.log)
            .unwrap()
            .contains("--error-format=human"));

        // 4. Editing leaf `src/lib.rs` triggers direct rustc replay and updates isolated artifact.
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
        let LeafReplayOutcome::Hit {
            artifact_path: leaf_artifact,
            ..
        } = leaf_hit
        else {
            panic!("expected Hit on leaf_edit replay, got {leaf_hit:?}");
        };
        assert!(fs::read_to_string(&leaf_artifact)
            .unwrap()
            .contains("leaf_edit"));
        assert!(
            fs::read_to_string(&fx.uplifted)
                .unwrap()
                .contains("return 1"),
            "direct replay must leave Cargo's uplifted artifact untouched"
        );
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
            invocation_cwd: &fx.ctx.workspace_root,
            build_fp: "buildfp-1",
            link_fp: "linkfp-1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");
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
            cargo_injected_keys: Vec::new(),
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
            invocation_cwd: &ctx.workspace_root,
            build_fp: "b1",
            link_fp: "l1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) =
            compute_plan_key_and_path(&id_with_build_rs).expect("compute plan key");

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
            invocation_cwd: &ctx.workspace_root,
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
        let exe_suffix = std::env::consts::EXE_SUFFIX;
        let raw_output = out_dir.join(format!("app_e2e{exe_suffix}"));
        let uplifted = out_dir.join(format!("app_e2e_uplifted{exe_suffix}"));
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
            cargo_injected_keys: Vec::new(),
            raw_output_path: raw_output.clone(),
            cargo_expected_path: raw_output,
            dep_info_path: Some(dep_info),
        };
        wrapper::write_wrapper_leaf_capture(&capture_path, &capture);

        let id = LeafReplayIdentity {
            ctx: &ctx,
            cargo: &cargo,
            toolchain: &toolchain,
            target_dir: &ctx.target_directory,
            invocation_cwd: &ctx.workspace_root,
            build_fp: "real-b1",
            link_fp: "real-l1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");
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
        let LeafReplayOutcome::Hit {
            artifact_path: replayed_bin,
            ..
        } = outcome
        else {
            panic!("expected direct rustc replay hit, got {outcome:?}");
        };

        let out_v2 = Command::new(&replayed_bin)
            .output()
            .expect("run v2 replayed binary");
        assert_eq!(
            String::from_utf8_lossy(&out_v2.stdout).trim(),
            "v2-replayed"
        );
        // Cargo's original uplifted binary MUST remain untouched (`v1`).
        let out_cargo_still_v1 = Command::new(&uplifted)
            .output()
            .expect("run untouched cargo binary");
        assert_eq!(
            String::from_utf8_lossy(&out_cargo_still_v1.stdout).trim(),
            "v1"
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
        settle_file_mtime(&ext_src_rs);
        settle_file_mtime(&ext_helper_rs);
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
                "--out-dir".to_owned(),
                deps_dir.display().to_string(),
                "../../entries/marked.rs".to_owned(),
            ],
            env: BTreeMap::new(),
            cargo_injected_keys: Vec::new(),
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
            invocation_cwd: &ctx.workspace_root,
            build_fp: "b1",
            link_fp: "l1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");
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
        settle_file_mtime(&outside_data);
        settle_file_mtime(&inside_data);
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
            invocation_cwd: &fx.ctx.workspace_root,
            build_fp: "buildfp-1",
            link_fp: "linkfp-1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");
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
        settle_file_mtime(&outside_data);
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
        settle_file_mtime(&inside_data);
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
            cargo_injected_keys: Vec::new(),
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
            invocation_cwd: &ctx.workspace_root,
            build_fp: "b1",
            link_fp: "l1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");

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

    #[cfg(unix)]
    #[test]
    fn mid_build_file_save_toctou_refuses_recording_and_deletes_stale_plan() {
        let fx = setup_mock_replay_fixture("cargo-mires-toctou-record");
        let id = LeafReplayIdentity {
            ctx: &fx.ctx,
            cargo: &fx.cargo,
            toolchain: &fx.toolchain,
            target_dir: &fx.ctx.target_directory,
            invocation_cwd: &fx.ctx.workspace_root,
            build_fp: "buildfp-1",
            link_fp: "linkfp-1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");
        let lib_rs = fx.ctx.package.manifest_dir.join("src").join("lib.rs");

        // 1. Seed a valid cached plan first so we can verify mid-build saves delete stale plans.
        assert!(record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &fx.capture_path,
            &fx.uplifted,
            Some(&fx.ctx.dep_files),
            SystemTime::now(),
        ));
        assert!(plan_path.is_file());

        // 2. Capture pre-build snapshot BEFORE a simulated `cargo rustc`, then save `src/lib.rs`
        //    mid-build (same length, new mtime >= pre_build_now, different contents).
        let pre_snapshot = PreBuildInputSnapshot::capture_before_cargo(&id, &plan_path);
        std::thread::sleep(Duration::from_millis(20));
        fs::write(&lib_rs, "pub fn answer() -> i32 { 9 }\n").unwrap();

        let recorded = record_leaf_plan_inner(
            &id,
            &key,
            &plan_path,
            &fx.capture_path,
            &fx.uplifted,
            Some(&fx.ctx.dep_files),
            RecordTiming {
                pre_build_now: pre_snapshot.started_at,
                post_build_now: SystemTime::now(),
                pre_snapshot: Some(&pre_snapshot),
            },
            LiveEnvSource::process(),
        );
        assert!(
            !recorded,
            "mid-build edit during cargo rustc must refuse recording a leaf plan"
        );
        assert!(
            !plan_path.exists(),
            "refusing to record after a mid-build save must delete any stale plan file"
        );

        // 3. Even without a pre-build snapshot, an input file with `mtime >= pre_build_now`
        //    must refuse recording and delete any existing plan.
        assert!(record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &fx.capture_path,
            &fx.uplifted,
            Some(&fx.ctx.dep_files),
            SystemTime::now(),
        ));
        assert!(plan_path.is_file());
        let pre_now = SystemTime::now();
        std::thread::sleep(Duration::from_millis(20));
        fs::write(&lib_rs, "pub fn answer() -> i32 { 7 }\n").unwrap();
        assert!(
            !record_leaf_plan_at(
                &id,
                &key,
                &plan_path,
                &fx.capture_path,
                &fx.uplifted,
                Some(&fx.ctx.dep_files),
                pre_now,
            ),
            "input modified at or after pre_build_now must refuse recording"
        );
        assert!(
            !plan_path.exists(),
            "refusing to record when mtime >= pre_build_now must delete existing plan"
        );
    }

    #[cfg(unix)]
    #[test]
    fn mid_replay_file_save_toctou_invalidates_plan_so_next_build_must_recompile() {
        use std::os::unix::fs::PermissionsExt;

        let fx = setup_mock_replay_fixture("cargo-mires-toctou-replay");
        let lib_rs = fx.ctx.package.manifest_dir.join("src").join("lib.rs");
        let raw_output = fx
            .ctx
            .target_directory
            .join("mires32-unwind")
            .join("debug")
            .join("deps")
            .join("app-aaaa");

        // Custom mock rustc that writes stale v2 JS while mutating `src/lib.rs` to v3 mid-compile.
        let racy_rustc = fx.root.join("racy-mock-rustc.sh");
        let script = format!(
            "#!/bin/sh\n\
             OUT_DIR='{}'\n\
             PREV=''\n\
             for arg in \"$@\"; do\n\
               if [ \"$PREV\" = \"--out-dir\" ]; then OUT_DIR=\"$arg\"; PREV=''; continue; fi\n\
               case \"$arg\" in\n\
                 --out-dir) PREV=\"--out-dir\" ;;\n\
                 --out-dir=*) OUT_DIR=\"${{arg#--out-dir=}}\" ;;\n\
               esac\n\
             done\n\
             sleep 0.02\n\
             printf 'pub fn answer() -> i32 {{ 3 }}\\n' > '{}'\n\
             printf 'export const compiled = stale_v2;\\n' > \"$OUT_DIR/app-aaaa\"\n\
             printf '%s: crates/app/src/lib.rs {}\\n\\n# env-dep:APP_MODE=dev\\n' \"$OUT_DIR/app-aaaa.d\" > \"$OUT_DIR/app-aaaa.d\"\n",
            raw_output.parent().unwrap().display(),
            lib_rs.display(),
            fx.outside_inc.display(),
        );
        fs::write(&racy_rustc, script).unwrap();
        fs::set_permissions(&racy_rustc, fs::Permissions::from_mode(0o755)).unwrap();

        let mut capture: WrapperLeafCapture =
            serde_json::from_slice(&fs::read(&fx.capture_path).unwrap()).unwrap();
        capture.rustc_bin = racy_rustc;
        fs::remove_file(&fx.capture_path).unwrap();
        wrapper::write_wrapper_leaf_capture(&fx.capture_path, &capture);

        let id = LeafReplayIdentity {
            ctx: &fx.ctx,
            cargo: &fx.cargo,
            toolchain: &fx.toolchain,
            target_dir: &fx.ctx.target_directory,
            invocation_cwd: &fx.ctx.workspace_root,
            build_fp: "buildfp-1",
            link_fp: "linkfp-1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");
        let live_env = BTreeMap::from([("APP_MODE".to_owned(), "dev".to_owned())]);

        assert!(record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &fx.capture_path,
            &fx.uplifted,
            Some(&fx.ctx.dep_files),
            SystemTime::now(),
        ));

        // Trigger direct rustc replay by editing `src/lib.rs` to v2; during `racy-mock-rustc.sh`,
        // `src/lib.rs` is overwritten with v3 while JS stays stale_v2.
        std::thread::sleep(Duration::from_millis(20));
        fs::write(&lib_rs, "pub fn answer() -> i32 { 2 }\n").unwrap();
        let replay_outcome = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        assert!(matches!(replay_outcome, LeafReplayOutcome::Hit { .. }));
        assert!(
            !plan_path.exists(),
            "mid-replay input edit must remove plan rather than refreshing with post-compile stamps"
        );

        // Next build MUST miss (cannot falsely serve stale_v2 as a zero-change hit!).
        let next = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        assert!(
            matches!(next, LeafReplayOutcome::Miss(_)),
            "next build after mid-replay save must miss and recompile v3, got {next:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn cargo_config_env_replays_invalidates_on_config_or_outer_change_and_never_leaks_secrets() {
        use std::os::unix::fs::PermissionsExt;

        let fx = setup_mock_replay_fixture("cargo-mires-config-env");
        let cargo_dir = fx.root.join(".cargo");
        fs::create_dir_all(&cargo_dir).unwrap();
        let config_toml = cargo_dir.join("config.toml");
        fs::write(
            &config_toml,
            "[env]\nAPI_BASE = \"https://cfg.example\"\nFORCED_KEY = { value = \"forced_v1\", force = true }\n",
        )
        .unwrap();

        let raw_output = fx
            .ctx
            .target_directory
            .join("mires32-unwind")
            .join("debug")
            .join("deps")
            .join("app-aaaa");
        let dep_info = raw_output.parent().unwrap().join("app-aaaa.d");

        // Mock rustc echoes API_BASE and FORCED_KEY into the isolated output JS.
        let env_rustc = fx.root.join("env-mock-rustc.sh");
        let script = format!(
            "#!/bin/sh\n\
             OUT_DIR='{}'\n\
             PREV=''\n\
             for arg in \"$@\"; do\n\
               if [ \"$PREV\" = \"--out-dir\" ]; then OUT_DIR=\"$arg\"; PREV=''; continue; fi\n\
               case \"$arg\" in\n\
                 --out-dir) PREV=\"--out-dir\" ;;\n\
                 --out-dir=*) OUT_DIR=\"${{arg#--out-dir=}}\" ;;\n\
               esac\n\
             done\n\
             printf 'export const env = \"%s|%s\";\\n' \"${{API_BASE:-UNSET}}\" \"${{FORCED_KEY:-UNSET}}\" > \"$OUT_DIR/app-aaaa\"\n\
             printf '%s: crates/app/src/lib.rs {}\\n\\n# env-dep:APP_MODE=dev\\n# env-dep:API_BASE=%s\\n# env-dep:FORCED_KEY=%s\\n' \"$OUT_DIR/app-aaaa.d\" \"${{API_BASE:-}}\" \"${{FORCED_KEY:-}}\" > \"$OUT_DIR/app-aaaa.d\"\n",
            raw_output.parent().unwrap().display(),
            fx.outside_inc.display(),
        );
        fs::write(&env_rustc, script).unwrap();
        fs::set_permissions(&env_rustc, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(
            &dep_info,
            format!(
                "{}: crates/app/src/lib.rs {}\n\n# env-dep:APP_MODE=dev\n# env-dep:API_BASE=https://cfg.example\n# env-dep:FORCED_KEY=forced_v1\n",
                dep_info.display(),
                fx.outside_inc.display()
            ),
        )
        .unwrap();

        // Simulate wrapper capturing env with secrets in outer shell + `[env]` injected by Cargo.
        let parent_snap = wrapper::ParentEnvSnapshot::from_os_vars(
            "cfg-env-salt".to_owned(),
            vec![
                (
                    OsString::from("CARGO_REGISTRY_TOKEN"),
                    OsString::from("leak-check-token-1"),
                ),
                (
                    OsString::from("CARGO_REGISTRIES_PRIVATE_TOKEN"),
                    OsString::from("leak-check-token-2"),
                ),
                (OsString::from("FORCED_KEY"), OsString::from("outer_orig")),
                (OsString::from("APP_MODE"), OsString::from("dev")),
            ],
        );
        let captured_env = wrapper::collect_captured_rustc_env_from(
            Path::new("/bin/mires-link"),
            Some(&parent_snap),
            vec![
                (
                    OsString::from("CARGO_REGISTRY_TOKEN"),
                    OsString::from("leak-check-token-1"),
                ),
                (
                    OsString::from("CARGO_REGISTRIES_PRIVATE_TOKEN"),
                    OsString::from("leak-check-token-2"),
                ),
                (OsString::from("CARGO_PKG_NAME"), OsString::from("app")),
                (OsString::from("APP_MODE"), OsString::from("dev")),
                (
                    OsString::from("API_BASE"),
                    OsString::from("https://cfg.example"),
                ),
                (OsString::from("FORCED_KEY"), OsString::from("forced_v1")),
            ],
        )
        .expect("wrapper env capture should succeed");

        let mut capture: WrapperLeafCapture =
            serde_json::from_slice(&fs::read(&fx.capture_path).unwrap()).unwrap();
        capture.rustc_bin = env_rustc;
        capture.env = captured_env.env;
        capture.cargo_injected_keys = captured_env.cargo_injected_keys;
        fs::remove_file(&fx.capture_path).unwrap();
        wrapper::write_wrapper_leaf_capture(&fx.capture_path, &capture);

        let id = LeafReplayIdentity {
            ctx: &fx.ctx,
            cargo: &fx.cargo,
            toolchain: &fx.toolchain,
            target_dir: &fx.ctx.target_directory,
            invocation_cwd: &fx.ctx.workspace_root,
            build_fp: "buildfp-1",
            link_fp: "linkfp-1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");

        let mut live_env = BTreeMap::from([
            ("APP_MODE".to_owned(), "dev".to_owned()),
            ("FORCED_KEY".to_owned(), "outer_orig".to_owned()),
        ]);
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

        // Verify ZERO secret tokens or plaintext outer values appear in capture or plan JSON!
        let capture_json = fs::read_to_string(&fx.capture_path).unwrap();
        let plan_json = fs::read_to_string(&plan_path).unwrap();
        for secret in [
            "CARGO_REGISTRY_TOKEN",
            "CARGO_REGISTRIES_PRIVATE_TOKEN",
            "leak-check-token-1",
            "leak-check-token-2",
            "outer_orig",
        ] {
            assert!(
                !capture_json.contains(secret),
                "WrapperLeafCapture leaked `{secret}`: {capture_json}"
            );
            assert!(
                !plan_json.contains(secret),
                "LeafCompilePlan leaked `{secret}`: {plan_json}"
            );
        }

        // 1. Leaf edit replays directly and passes `.cargo/config.toml` `[env]` vars to `rustc`!
        fs::write(
            fx.ctx.package.manifest_dir.join("src").join("lib.rs"),
            "pub fn answer() -> i32 { 10 }\n",
        )
        .unwrap();
        let hit = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        let LeafReplayOutcome::Hit {
            artifact_path: cfg_artifact,
            ..
        } = hit
        else {
            panic!("expected Hit on config env replay, got {hit:?}");
        };
        assert_eq!(
            fs::read_to_string(&cfg_artifact).unwrap().trim(),
            "export const env = \"https://cfg.example|forced_v1\";"
        );

        // 2. Setting `API_BASE` in the outer shell invalidates replay (falls back to Cargo for `[env]` precedence).
        live_env.insert("API_BASE".to_owned(), "https://override.example".to_owned());
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env),
            ),
            LeafReplayOutcome::Miss(_)
        ));
        live_env.remove("API_BASE");

        // 3. Changing `FORCED_KEY` in the outer shell also invalidates replay (falls back to Cargo).
        live_env.insert("FORCED_KEY".to_owned(), "outer_changed".to_owned());
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env),
            ),
            LeafReplayOutcome::Miss(_)
        ));
        live_env.insert("FORCED_KEY".to_owned(), "outer_orig".to_owned());

        // 4. Changing `APP_MODE` while `.cargo/config.toml` defines `[env]` falls back to Cargo
        //    (handles non-force `[env]` fallback when outer shell variable changes/unsets).
        live_env.remove("APP_MODE");
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env),
            ),
            LeafReplayOutcome::Miss(_)
        ));
        live_env.insert("APP_MODE".to_owned(), "dev".to_owned());

        // 5. Editing `.cargo/config.toml` immediately invalidates replay!
        fs::write(
            &config_toml,
            "[env]\nAPI_BASE = \"https://cfg-v2.example\"\nFORCED_KEY = { value = \"forced_v1\", force = true }\n",
        )
        .unwrap();
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env),
            ),
            LeafReplayOutcome::Miss(_)
        ));
    }

    #[cfg(unix)]
    #[test]
    fn leaf_replay_handles_non_utf8_env_vars_without_panicking_and_fails_closed_on_env_dep() {
        use std::os::unix::ffi::OsStrExt;

        let bad_val = OsStr::from_bytes(b"raw-\xff-bytes").to_os_string();
        let bad_key = OsStr::from_bytes(b"UNRELATED_\xfe").to_os_string();

        // 1. Key-affecting env collection ignores unrelated non-UTF-8 vars and secrets safely.
        let collected = collect_key_affecting_env_from([
            (OsString::from("BAD_VAR"), bad_val.clone()),
            (bad_key, OsString::from("ignored")),
            (
                OsString::from("CARGO_REGISTRY_TOKEN"),
                OsString::from("secret-ignored"),
            ),
            (OsString::from("CARGO_CUSTOM_RAW"), bad_val.clone()),
            (OsString::from("RUSTFLAGS"), OsString::from("-Copt-level=2")),
        ]);
        assert!(!collected.contains_key(OsStr::new("BAD_VAR")));
        assert!(!collected.contains_key(OsStr::new("CARGO_REGISTRY_TOKEN")));
        assert_eq!(
            collected.get(OsStr::new("CARGO_CUSTOM_RAW")),
            Some(&bad_val)
        );
        assert_eq!(
            collected.get(OsStr::new("RUSTFLAGS")),
            Some(&OsString::from("-Copt-level=2"))
        );

        // 2. Non-UTF-8 value on an unrelated env var does not break zero-change replay, while a
        //    non-UTF-8 value on a referenced `# env-dep:` fails closed instead of matching Unset.
        let fx = setup_mock_replay_fixture("cargo-mires-non-utf8-env-dep");
        let deps_dir = fx.shared_rlib.parent().unwrap();
        let dep_info = deps_dir.join("app-aaaa.d");
        fs::write(
            &dep_info,
            format!(
                "{}: crates/app/src/lib.rs {}\n\n# env-dep:UNSET_FLAG\n",
                dep_info.display(),
                fx.outside_inc.display()
            ),
        )
        .unwrap();

        let id = LeafReplayIdentity {
            ctx: &fx.ctx,
            cargo: &fx.cargo,
            toolchain: &fx.toolchain,
            target_dir: &fx.ctx.target_directory,
            invocation_cwd: &fx.ctx.workspace_root,
            build_fp: "buildfp-1",
            link_fp: "linkfp-1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");
        let t0 = SystemTime::now();
        assert!(record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &fx.capture_path,
            &fx.uplifted,
            Some(&fx.ctx.dep_files),
            t0,
        ));

        let mut os_env = BTreeMap::from([(OsString::from("BAD_VAR"), bad_val.clone())]);
        let hit =
            try_replay_with_env_source(&id, &key, &plan_path, None, t0, LiveEnvSource::Os(&os_env));
        assert!(matches!(hit, LeafReplayOutcome::Hit { .. }));
        assert!(
            !fx.log.exists(),
            "unrelated non-UTF-8 env var should still hit zero-change replay"
        );

        // Setting the referenced `# env-dep:UNSET_FLAG` to non-UTF-8 MUST NOT match Unset!
        os_env.insert(OsString::from("UNSET_FLAG"), bad_val);
        let mut plan: LeafCompilePlan =
            serde_json::from_slice(&fs::read(&plan_path).unwrap()).unwrap();
        assert!(
            !can_skip_rustc_unchanged(&plan, t0, LiveEnvSource::Os(&os_env)),
            "non-UTF-8 value on `# env-dep:UNSET_FLAG` must fail closed rather than matching Unset"
        );
        plan.non_leaf_env_deps.insert("UNSET_FLAG".to_owned(), None);
        assert!(
            !non_leaf_env_deps_still_match(&plan.non_leaf_env_deps, LiveEnvSource::Os(&os_env)),
            "non-UTF-8 value on non-leaf `# env-dep:` must fail closed"
        );
    }

    #[test]
    fn target_dir_cargo_lock_serializes_concurrent_acquirers_and_releases_on_miss() {
        use std::sync::{Arc, Barrier};

        let guard =
            TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-cargo-lock").unwrap();
        let (mut ctx, mut toolchain, _shared_rlib, _raw_output, _uplifted) =
            sample_workspace_fixture(guard.path(), false);
        let cargo = CargoSelection::default();

        // 1. `cargo_build_lock_dir` matches Cargo's exact `<target_dir>/<target_name>/<profile>`
        //    layout for both built-in triples and custom JSON target specs across debug & release.
        {
            let id = LeafReplayIdentity {
                ctx: &ctx,
                cargo: &cargo,
                toolchain: &toolchain,
                target_dir: &ctx.target_directory,
                invocation_cwd: &ctx.workspace_root,
                build_fp: "b1",
                link_fp: "l1",
                react_report: false,
                verbose: false,
            };
            assert_eq!(
                cargo_build_lock_dir(&id),
                Some(
                    ctx.target_directory
                        .join("wasm32-unknown-unknown")
                        .join("debug")
                )
            );
        }
        ctx.config.mode = BuildMode::resolve(crate::cli::Profile::ReleaseSpeed, true, false, false);
        {
            let id = LeafReplayIdentity {
                ctx: &ctx,
                cargo: &cargo,
                toolchain: &toolchain,
                target_dir: &ctx.target_directory,
                invocation_cwd: &ctx.workspace_root,
                build_fp: "b1",
                link_fp: "l1",
                react_report: false,
                verbose: false,
            };
            assert_eq!(
                cargo_build_lock_dir(&id),
                Some(
                    ctx.target_directory
                        .join("wasm32-unknown-unknown")
                        .join("release")
                )
            );
        }
        toolchain.target = TargetSpec::Json {
            spec_path: guard.path().join("targets").join("mires32-unwind.json"),
            name: "mires32-unwind".to_owned(),
        };
        ctx.config.mode = BuildMode::Dev {
            cargo_release: false,
            dev_esm: false,
        };
        let lock_dir = {
            let id = LeafReplayIdentity {
                ctx: &ctx,
                cargo: &cargo,
                toolchain: &toolchain,
                target_dir: &ctx.target_directory,
                invocation_cwd: &ctx.workspace_root,
                build_fp: "b1",
                link_fp: "l1",
                react_report: false,
                verbose: false,
            };
            let dir = cargo_build_lock_dir(&id).expect("valid JSON target lock dir");
            assert_eq!(
                dir,
                ctx.target_directory.join("mires32-unwind").join("debug")
            );
            dir
        };

        // Invalid / traversal target names fail closed (`None`).
        for bad_name in ["", "..", "a/b"] {
            let mut bad_tc = toolchain.clone();
            bad_tc.target = TargetSpec::Builtin {
                name: bad_name.to_owned(),
            };
            let bad_id = LeafReplayIdentity {
                ctx: &ctx,
                cargo: &cargo,
                toolchain: &bad_tc,
                target_dir: &ctx.target_directory,
                invocation_cwd: &ctx.workspace_root,
                build_fp: "b1",
                link_fp: "l1",
                react_report: false,
                verbose: false,
            };
            assert_eq!(cargo_build_lock_dir(&bad_id), None, "{bad_name:?}");
        }

        // 2. Holding TargetDirLock locks `<target_dir>/<target_name>/<profile>/.cargo-lock`
        //    (never `<target_dir>/.cargo-lock`) and blocks a second acquirer until dropped.
        let id = LeafReplayIdentity {
            ctx: &ctx,
            cargo: &cargo,
            toolchain: &toolchain,
            target_dir: &ctx.target_directory,
            invocation_cwd: &ctx.workspace_root,
            build_fp: "b1",
            link_fp: "l1",
            react_report: false,
            verbose: false,
        };
        let lock1 =
            TargetDirLock::acquire_for_build(&id).expect("acquire initial target .cargo-lock");
        assert!(lock_dir.join(CARGO_LOCK_FILE_NAME).is_file());
        assert!(
            !ctx.target_directory.join(CARGO_LOCK_FILE_NAME).exists(),
            "Cargo never locks <target_dir>/.cargo-lock directly"
        );

        let ready = Arc::new(Barrier::new(2));
        let ready_bg = Arc::clone(&ready);
        let bg_lock_dir = lock_dir.clone();
        let handle = std::thread::spawn(move || {
            ready_bg.wait();
            let started = std::time::Instant::now();
            let _lock2 =
                TargetDirLock::acquire(&bg_lock_dir).expect("acquire second target .cargo-lock");
            started.elapsed()
        });

        ready.wait();
        std::thread::sleep(Duration::from_millis(80));
        drop(lock1);

        let waited = handle.join().expect("lock acquirer thread panicked");
        assert!(
            waited >= Duration::from_millis(50),
            "second acquirer should have blocked on .cargo-lock until first dropped (waited {waited:?})"
        );

        // 3. A `try_replay_at` Miss locks the target-profile dir and drops `.cargo-lock` before
        //    returning so Cargo fallback cannot deadlock.
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");
        fs::create_dir_all(plan_path.parent().unwrap()).unwrap();
        fs::write(&plan_path, b"corrupt-plan-triggers-miss").unwrap();

        let outcome = try_replay_at(&id, &key, &plan_path, None, SystemTime::now(), None);
        assert!(matches!(outcome, LeafReplayOutcome::Miss(_)));
        assert!(lock_dir.join(CARGO_LOCK_FILE_NAME).is_file());
        assert!(!ctx.target_directory.join(CARGO_LOCK_FILE_NAME).exists());

        // Lock must be immediately re-acquirable (no leaked lock handle).
        let reacquired =
            TargetDirLock::acquire_for_build(&id).expect("re-acquire target lock after Miss");
        drop(reacquired);
    }

    #[test]
    fn parse_cargo_config_handles_all_include_forms_and_fails_closed() {
        // 1. Single basic string, literal string, and multiline strings.
        assert_eq!(
            parse_cargo_config("include = \"other.toml\"\n")
                .expect("single basic string")
                .includes,
            vec![CargoConfigInclude {
                path: "other.toml".to_owned(),
                optional: false,
            }]
        );
        assert_eq!(
            parse_cargo_config("include = 'sub/other.toml'\n")
                .expect("single literal string")
                .includes,
            vec![CargoConfigInclude {
                path: "sub/other.toml".to_owned(),
                optional: false,
            }]
        );
        assert_eq!(
            parse_cargo_config("include = \"\"\"\nmulti.toml\"\"\"\n")
                .expect("multiline basic string")
                .includes,
            vec![CargoConfigInclude {
                path: "multi.toml".to_owned(),
                optional: false,
            }]
        );
        assert_eq!(
            parse_cargo_config("include = '''\nlit-multi.toml'''\n")
                .expect("multiline literal string")
                .includes,
            vec![CargoConfigInclude {
                path: "lit-multi.toml".to_owned(),
                optional: false,
            }]
        );

        // 2. Array of strings and inline tables with comments, newlines, and trailing commas.
        let array_toml = r#"
# include = "commented-out.toml"
include = [
    "a.toml", # trailing comment
    { path = "b.toml" },
    { path = 'c.toml', optional = true },
    { "path" = "d.toml", 'optional' = false, },
]

[build]
include = "not-top-level.toml"
rustflags = ["""
include = "inside-multiline.toml"
[[include]]
path = "inside-multiline-aot.toml"
"""]

[env]
include = "env-var-named-include"
"#;
        let parsed_array = parse_cargo_config(array_toml).expect("valid array include");
        assert_eq!(
            parsed_array.includes,
            vec![
                CargoConfigInclude {
                    path: "a.toml".to_owned(),
                    optional: false,
                },
                CargoConfigInclude {
                    path: "b.toml".to_owned(),
                    optional: false,
                },
                CargoConfigInclude {
                    path: "c.toml".to_owned(),
                    optional: true,
                },
                CargoConfigInclude {
                    path: "d.toml".to_owned(),
                    optional: false,
                },
            ]
        );
        assert_eq!(
            parsed_array.env_keys,
            BTreeSet::from(["include".to_owned()])
        );

        // 3. Empty array and single inline table.
        assert!(parse_cargo_config("include = []\n")
            .expect("empty include array")
            .includes
            .is_empty());
        assert_eq!(
            parse_cargo_config("include = { path = \"single.toml\", optional = true }\n")
                .expect("single inline table")
                .includes,
            vec![CargoConfigInclude {
                path: "single.toml".to_owned(),
                optional: true,
            }]
        );

        // 4. `[[include]]` array-of-tables syntax (including quoted & spaced headers and
        //    interleaved `[env]` table).
        let aot_toml = r#"
[[include]]
path = "first.toml"

[env]
FROM_ROOT = "1"

[[ "include" ]]
path = 'second.toml'
optional = true

[['include']]
path = "third.toml"
optional = false
"#;
        let parsed_aot = parse_cargo_config(aot_toml).expect("valid [[include]]");
        assert_eq!(
            parsed_aot.includes,
            vec![
                CargoConfigInclude {
                    path: "first.toml".to_owned(),
                    optional: false,
                },
                CargoConfigInclude {
                    path: "second.toml".to_owned(),
                    optional: true,
                },
                CargoConfigInclude {
                    path: "third.toml".to_owned(),
                    optional: false,
                },
            ]
        );
        assert_eq!(
            parsed_aot.env_keys,
            BTreeSet::from(["FROM_ROOT".to_owned()])
        );

        // 5. All malformed or unrecognized `include` forms MUST fail closed (`None`).
        for bad in [
            "include = \"\"\n",
            "include = [\"\"]\n",
            "include = \"dir/\"\n",
            "include = 'dir\\'\n",
            "include = 123\n",
            "include = true\n",
            "include = [123]\n",
            "include = [[\"nested.toml\"]]\n",
            "include = {}\n",
            "include = { optional = true }\n",
            "include = { path = \"a.toml\", optional = \"true\" }\n",
            "include = { path = \"a.toml\", optional = truefoo }\n",
            "include = { path = \"a.toml\", extra = 1 }\n",
            "include = { path = \"a.toml\", path = \"b.toml\" }\n",
            "include = { path = \"a.toml\", optional = true, optional = false }\n",
            "include = { path.sub = \"a.toml\" }\n",
            "include.foo = \"a.toml\"\n",
            "[include]\npath = \"a.toml\"\n",
            "[include.foo]\npath = \"a.toml\"\n",
            "[[include.foo]]\npath = \"a.toml\"\n",
            "[[include]]\noptional = true\n",
            "[[include]]\npath = \"a.toml\"\nextra = 1\n",
            "[[include]]\npath = \"a.toml\"\npath = \"b.toml\"\n",
            "[[include]]\npath = \"a.toml\"\noptional = \"yes\"\n",
            "include = \"a.toml\"\ninclude = \"b.toml\"\n",
            "include = \"a.toml\"\n[[include]]\npath = \"b.toml\"\n",
            "include = [\"a.toml\"\n",
            "include = { path = \"a.toml\"\n",
        ] {
            assert!(
                parse_cargo_config(bad).is_none(),
                "expected malformed include to fail closed: {bad:?}"
            );
        }
    }

    #[test]
    fn cargo_config_include_graph_fails_closed_on_missing_cycles_depth_and_toctou() {
        let guard =
            TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-cfg-include-graph").unwrap();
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
            cargo_injected_keys: Vec::new(),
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
            invocation_cwd: &ctx.workspace_root,
            build_fp: "b1",
            link_fp: "l1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");
        let cargo_dir = root.join(".cargo");
        fs::create_dir_all(&cargo_dir).unwrap();
        let root_cfg = cargo_dir.join("config.toml");

        // 1. Missing non-optional included file refuses recording (fail closed).
        fs::write(&root_cfg, "include = \"does-not-exist.toml\"\n").unwrap();
        assert!(!record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now(),
        ));

        // 2. Direct self-cycle (even when marked optional) refuses recording.
        fs::write(
            &root_cfg,
            "include = [{ path = \"config.toml\", optional = true }]\n",
        )
        .unwrap();
        assert!(!record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now(),
        ));

        // 3. Mutual cycle (`config.toml` -> `a.toml` -> `b.toml` -> `a.toml`) refuses recording.
        fs::write(&root_cfg, "include = \"a.toml\"\n").unwrap();
        fs::write(cargo_dir.join("a.toml"), "include = \"b.toml\"\n").unwrap();
        fs::write(cargo_dir.join("b.toml"), "include = \"a.toml\"\n").unwrap();
        assert!(!record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now(),
        ));

        // 4. Diamond include (`config.toml` -> `a.toml` & `b.toml` -> `shared.toml`) succeeds
        //    even right after saving (pre-build snapshot covers included files inside 2s window!).
        fs::write(&root_cfg, "include = [\"a.toml\", \"b.toml\"]\n").unwrap();
        fs::write(cargo_dir.join("a.toml"), "include = \"shared.toml\"\n").unwrap();
        fs::write(cargo_dir.join("b.toml"), "include = \"shared.toml\"\n").unwrap();
        fs::write(
            cargo_dir.join("shared.toml"),
            "[env]\nDIAMOND_KEY = \"v1\"\n",
        )
        .unwrap();
        assert!(record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now(),
        ));
        let diamond_plan: LeafCompilePlan =
            serde_json::from_slice(&fs::read(&plan_path).unwrap()).unwrap();
        assert!(diamond_plan
            .cargo_injected_outer_env
            .contains_key("DIAMOND_KEY"));
        assert!(diamond_plan.has_cargo_config_env);

        // 5. Depth cap: chain of depth == MAX_CARGO_CONFIG_INCLUDE_DEPTH succeeds,
        //    chain of depth == MAX_CARGO_CONFIG_INCLUDE_DEPTH + 1 fails closed.
        let chain_dir = cargo_dir.join("chain");
        fs::create_dir_all(&chain_dir).unwrap();
        fs::write(&root_cfg, "include = \"chain/l1.toml\"\n").unwrap();
        for level in 1..MAX_CARGO_CONFIG_INCLUDE_DEPTH {
            fs::write(
                chain_dir.join(format!("l{level}.toml")),
                format!("include = \"l{}.toml\"\n", level + 1),
            )
            .unwrap();
        }
        fs::write(
            chain_dir.join(format!("l{MAX_CARGO_CONFIG_INCLUDE_DEPTH}.toml")),
            "[env]\nDEEP_OK = \"1\"\n",
        )
        .unwrap();
        assert!(record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now(),
        ));
        fs::write(
            chain_dir.join(format!("l{MAX_CARGO_CONFIG_INCLUDE_DEPTH}.toml")),
            format!(
                "include = \"l{}.toml\"\n",
                MAX_CARGO_CONFIG_INCLUDE_DEPTH + 1
            ),
        )
        .unwrap();
        fs::write(
            chain_dir.join(format!("l{}.toml", MAX_CARGO_CONFIG_INCLUDE_DEPTH + 1)),
            "[env]\nTOO_DEEP = \"1\"\n",
        )
        .unwrap();
        assert!(!record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now(),
        ));

        // 6. Include pointing to a directory refuses recording.
        fs::write(&root_cfg, "include = \"chain\"\n").unwrap();
        assert!(!record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now(),
        ));

        // 7. Mid-build TOCTOU edit to an included file refuses recording and deletes stale plan.
        fs::write(&root_cfg, "include = \"shared.toml\"\n").unwrap();
        assert!(record_leaf_plan_at(
            &id,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            SystemTime::now(),
        ));
        let pre_snap = PreBuildInputSnapshot::capture_before_cargo(&id, &plan_path);
        std::thread::sleep(Duration::from_millis(20));
        fs::write(
            cargo_dir.join("shared.toml"),
            "[env]\nDIAMOND_KEY = \"v2\"\n",
        )
        .unwrap();
        assert!(!record_leaf_plan_inner(
            &id,
            &key,
            &plan_path,
            &capture_path,
            &uplifted,
            Some(&ctx.dep_files),
            RecordTiming {
                pre_build_now: pre_snap.started_at,
                post_build_now: SystemTime::now(),
                pre_snapshot: Some(&pre_snap),
            },
            LiveEnvSource::process(),
        ));
        assert!(!plan_path.exists());

        // 8. Unreadable included file refuses recording (Unix permissions check).
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let unreadable = cargo_dir.join("secret-unreadable.toml");
            fs::write(&unreadable, "[env]\nHIDDEN = \"1\"\n").unwrap();
            fs::write(&root_cfg, "include = \"secret-unreadable.toml\"\n").unwrap();
            fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o000)).unwrap();
            let actually_unreadable = fs::read_to_string(&unreadable).is_err();
            if actually_unreadable {
                assert!(!record_leaf_plan_at(
                    &id,
                    &key,
                    &plan_path,
                    &capture_path,
                    &uplifted,
                    Some(&ctx.dep_files),
                    SystemTime::now(),
                ));
            }
            fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o644)).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn cargo_config_include_invalidates_on_nested_env_edit_shadowed_unset_and_optional_create() {
        let fx = setup_mock_replay_fixture("cargo-mires-cfg-include-e2e");
        let cargo_dir = fx.root.join(".cargo");
        let sub_dir = cargo_dir.join("sub");
        let nested_dir = sub_dir.join("nested");
        fs::create_dir_all(&nested_dir).unwrap();

        let root_cfg = cargo_dir.join("config.toml");
        let sub_cfg = sub_dir.join("base.toml");
        let nested_cfg = nested_dir.join("env.toml");
        let optional_cfg = fx.root.join("optional-local.toml");

        fs::write(
            &root_cfg,
            "include = [\n  \"sub/base.toml\",\n  { path = \"../optional-local.toml\", optional = true },\n]\n",
        )
        .unwrap();
        fs::write(&sub_cfg, "[[include]]\npath = \"nested/env.toml\"\n").unwrap();
        fs::write(
            &nested_cfg,
            "[env]\nINC_API = \"https://v1.example\"\nSHADOWED_INC = \"from_included_default\"\n",
        )
        .unwrap();

        let id = LeafReplayIdentity {
            ctx: &fx.ctx,
            cargo: &fx.cargo,
            toolchain: &fx.toolchain,
            target_dir: &fx.ctx.target_directory,
            invocation_cwd: &fx.ctx.workspace_root,
            build_fp: "buildfp-1",
            link_fp: "linkfp-1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");

        // Build 1: outer shell shadows `SHADOWED_INC`, so Cargo did NOT inject it in capture.
        // Recording immediately after writing files succeeds because PreBuildInputSnapshot walks
        // included config files too!
        let mut live_env = BTreeMap::from([
            ("APP_MODE".to_owned(), "dev".to_owned()),
            ("SHADOWED_INC".to_owned(), "from_shell".to_owned()),
        ]);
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
        let plan: LeafCompilePlan = serde_json::from_slice(&fs::read(&plan_path).unwrap()).unwrap();
        assert!(plan.has_cargo_config_env);
        assert!(plan.cargo_injected_outer_env.contains_key("INC_API"));
        assert!(plan.cargo_injected_outer_env.contains_key("SHADOWED_INC"));

        // Unchanged -> zero-change Hit.
        let hit = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        assert!(matches!(hit, LeafReplayOutcome::Hit { .. }));

        // 1. Unsetting shadowed outer-shell env var whose key is defined in a nested included
        //    `[env]` file MUST invalidate replay (fall back to Cargo)!
        live_env.remove("SHADOWED_INC");
        let miss_unset = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        assert!(
            matches!(miss_unset, LeafReplayOutcome::Miss(_)),
            "unsetting shadowed env key from included config must invalidate replay, got {miss_unset:?}"
        );
        live_env.insert("SHADOWED_INC".to_owned(), "from_shell".to_owned());

        // 2. Changing an `[env]` value in the deeply nested included file invalidates replay!
        fs::write(
            &nested_cfg,
            "[env]\nINC_API = \"https://v2.example\"\nSHADOWED_INC = \"from_included_default\"\n",
        )
        .unwrap();
        let miss_edit = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        assert!(
            matches!(miss_edit, LeafReplayOutcome::Miss(_)),
            "editing included config file must invalidate replay, got {miss_edit:?}"
        );

        // 3. Re-record with `optional-local.toml` still missing, then create it -> invalidates!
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
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env),
            ),
            LeafReplayOutcome::Hit { .. }
        ));
        fs::write(&optional_cfg, "[env]\nOPT_LOCAL = \"created\"\n").unwrap();
        let miss_opt_created = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&live_env),
        );
        assert!(
            matches!(miss_opt_created, LeafReplayOutcome::Miss(_)),
            "creating a previously missing optional = true included file must invalidate replay, got {miss_opt_created:?}"
        );

        // 4. Re-record now that `optional-local.toml` exists -> tracks `OPT_LOCAL` and
        //    invalidates if deleted later!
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
        let plan_with_opt: LeafCompilePlan =
            serde_json::from_slice(&fs::read(&plan_path).unwrap()).unwrap();
        assert!(plan_with_opt
            .cargo_injected_outer_env
            .contains_key("OPT_LOCAL"));
        fs::remove_file(&optional_cfg).unwrap();
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env),
            ),
            LeafReplayOutcome::Miss(_)
        ));
    }

    #[test]
    fn extract_cargo_config_env_keys_handles_all_toml_spellings_and_fails_closed() {
        let toml = r#"
# [env]
# FAKE_COMMENT = "1"
[build]
rustflags = ["""
[env]
NOT_REAL = "1"
"""]

[ env ]
FOO = "bar"
"QUOTED_KEY" = { value = "v", force = true }

["env"]
SECOND = "2"

['env'.SUB_KEY]
value = "sub"
force = true
"#;
        let keys = extract_cargo_config_env_keys(toml).expect("valid toml must parse");
        assert_eq!(
            keys,
            BTreeSet::from([
                "FOO".to_owned(),
                "QUOTED_KEY".to_owned(),
                "SECOND".to_owned(),
                "SUB_KEY".to_owned(),
            ])
        );

        let inline = "env\t= { A = \"1\", 'B' = { value = \"2\", force = true } }\n";
        assert_eq!(
            extract_cargo_config_env_keys(inline).expect("inline env table"),
            BTreeSet::from(["A".to_owned(), "B".to_owned()])
        );

        let dotted = "env.DOTTED_A = \"1\"\n\"env\".'DOTTED_B'.value = \"2\"\n";
        assert_eq!(
            extract_cargo_config_env_keys(dotted).expect("dotted root env"),
            BTreeSet::from(["DOTTED_A".to_owned(), "DOTTED_B".to_owned()])
        );

        // Malformed TOML fails closed (`None`).
        assert!(extract_cargo_config_env_keys("[env\nFOO = \"bar\"\n").is_none());
        assert!(extract_cargo_config_env_keys("env = { FOO = \"unclosed\n").is_none());
        assert!(extract_cargo_config_env_keys("[[env]]\nFOO = \"bar\"\n").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn shadowed_cargo_config_env_key_invalidates_replay_when_outer_shell_unsets_it() {
        let fx = setup_mock_replay_fixture("shadowed-cfg-env");
        let cargo_dir = fx.ctx.workspace_root.join(".cargo");
        fs::create_dir_all(&cargo_dir).unwrap();
        fs::write(
            cargo_dir.join("config.toml"),
            "[env]\nCFG_DEFAULT = \"from_config\"\n",
        )
        .unwrap();

        let cargo = CargoSelection::default();
        let id = LeafReplayIdentity {
            ctx: &fx.ctx,
            cargo: &cargo,
            toolchain: &fx.toolchain,
            target_dir: &fx.ctx.target_directory,
            invocation_cwd: &fx.ctx.workspace_root,
            build_fp: "buildfp-1",
            link_fp: "linkfp-1",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("compute plan key");
        let settled_now = SystemTime::now() + RACY_MTIME_WINDOW + Duration::from_secs(2);

        // Build 1: outer shell shadows `CFG_DEFAULT="from_shell"`, so Cargo does NOT inject it
        // (`capture.cargo_injected_keys` is empty). `record_leaf_plan_with_env` must still record
        // `CFG_DEFAULT`'s salted outer-shell hash from `.cargo/config.toml`!
        let outer_b1 = BTreeMap::from([
            ("APP_MODE".to_owned(), "dev".to_owned()),
            ("CFG_DEFAULT".to_owned(), "from_shell".to_owned()),
        ]);
        assert!(record_leaf_plan_with_env(
            &id,
            &key,
            &plan_path,
            &fx.capture_path,
            &fx.uplifted,
            Some(&fx.ctx.dep_files),
            settled_now,
            Some(&outer_b1),
        ));

        // Same outer env still validates cleanly.
        let plan: LeafCompilePlan = serde_json::from_slice(&fs::read(&plan_path).unwrap()).unwrap();
        assert!(plan.cargo_injected_outer_env.contains_key("CFG_DEFAULT"));
        let res_b1 = validate_plan_for_replay(
            &plan,
            &id,
            &key,
            settled_now,
            LiveEnvSource::Utf8(&outer_b1),
        );
        assert!(res_b1.is_ok(), "same outer env must validate: {res_b1:?}");

        // Build 2: outer shell unsets `CFG_DEFAULT`; direct rustc replay MUST miss and fall back
        // to Cargo so `CFG_DEFAULT="from_config"` is injected!
        let outer_b2 = BTreeMap::from([("APP_MODE".to_owned(), "dev".to_owned())]);
        assert!(validate_plan_for_replay(
            &plan,
            &id,
            &key,
            settled_now,
            LiveEnvSource::Utf8(&outer_b2),
        )
        .is_err());
    }

    #[test]
    fn unsnapshotted_input_within_racy_mtime_window_fails_closed() {
        let guard =
            TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-racy-unsnap").unwrap();
        let file = guard.path().join("outside.txt");
        fs::write(&file, b"v1").unwrap();
        let mtime = fs::metadata(&file).unwrap().modified().unwrap();

        // 1ms after mtime (simulating Linux CLOCK_REALTIME_COARSE / 1s-granularity FS lag)
        // must fail closed when `pre_snapshot` is None.
        let racy_now = mtime + Duration::from_millis(1);
        assert!(
            capture_verified_input_file_stamp(&file, racy_now, None).is_none(),
            "unsnapshotted file within RACY_MTIME_WINDOW must fail closed"
        );
        assert!(
            capture_verified_input_dir_stamp(guard.path(), racy_now, None).is_none(),
            "unsnapshotted dir within RACY_MTIME_WINDOW must fail closed"
        );

        // Once settled past RACY_MTIME_WINDOW, unsnapshotted file/dir stamps cleanly.
        let settled_now = mtime + RACY_MTIME_WINDOW + Duration::from_secs(1);
        assert!(capture_verified_input_file_stamp(&file, settled_now, None).is_some());
        assert!(capture_verified_input_dir_stamp(guard.path(), settled_now, None).is_some());
    }

    #[test]
    fn infer_profile_name_supports_legacy_deps_and_cargo_1_102_build_layout() {
        let legacy_debug = PathBuf::from("target")
            .join("wasm32-unknown-unknown")
            .join("debug")
            .join("deps");
        assert_eq!(
            infer_profile_name_from_out_dir(Some(&legacy_debug), false),
            "debug"
        );
        let legacy_release = PathBuf::from("target")
            .join("mires32-unwind")
            .join("release")
            .join("deps");
        assert_eq!(
            infer_profile_name_from_out_dir(Some(&legacy_release), true),
            "release"
        );
        let per_unit_custom = PathBuf::from("target")
            .join("wasm32-unknown-unknown")
            .join("release-fast")
            .join("build")
            .join("app")
            .join("9489c8813d4652d0")
            .join("out");
        assert_eq!(
            infer_profile_name_from_out_dir(Some(&per_unit_custom), true),
            "release-fast"
        );
        let per_unit_debug = PathBuf::from("target")
            .join("wasm32-unknown-unknown")
            .join("debug")
            .join("build")
            .join("app")
            .join("1111222233334444")
            .join("out");
        assert_eq!(
            infer_profile_name_from_out_dir(Some(&per_unit_debug), false),
            "debug"
        );
        assert_eq!(infer_profile_name_from_out_dir(None, false), "debug");
        assert_eq!(infer_profile_name_from_out_dir(None, true), "release");
    }

    #[cfg(unix)]
    #[test]
    fn cargo_1_102_per_unit_build_layout_records_hits_replays_and_invalidates_host_proc_macro() {
        let guard =
            TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-1-102-layout").unwrap();
        let root = guard.path();
        let leaf_dir = root.join("crates").join("app");
        let facade_dir = root.join("crates").join("facade");
        let macro_dir = root.join("crates").join("my-macro");
        let abi_dir = root.join("crates").join("macro-abi");
        let target_dir = root.join("target");

        // Fresh Cargo 1.102+ per-unit `build/<pkg>/<unit-hash>/out/` layout with ZERO `deps/` dirs!
        let app_out = target_dir
            .join("wasm32-unknown-unknown")
            .join("debug")
            .join("build")
            .join("app")
            .join("aaaa1111bbbb2222")
            .join("out");
        let facade_out = target_dir
            .join("wasm32-unknown-unknown")
            .join("debug")
            .join("build")
            .join("facade")
            .join("cccc3333dddd4444")
            .join("out");
        let macro_out = target_dir
            .join("debug")
            .join("build")
            .join("my-macro")
            .join("eeee5555ffff6666")
            .join("out");
        let abi_out = target_dir
            .join("debug")
            .join("build")
            .join("macro-abi")
            .join("7777888899990000")
            .join("out");
        for dir in [
            leaf_dir.join("src"),
            facade_dir.join("src"),
            macro_dir.join("src"),
            abi_dir.join("src"),
            app_out.clone(),
            facade_out.clone(),
            macro_out.clone(),
            abi_out.clone(),
        ] {
            fs::create_dir_all(&dir).unwrap();
        }
        assert!(!target_dir.join("debug").join("deps").exists());
        assert!(!target_dir
            .join("wasm32-unknown-unknown")
            .join("debug")
            .join("deps")
            .exists());

        fs::write(
            root.join("Cargo.toml"),
            "[workspace]\nmembers = [\"crates/app\", \"crates/facade\", \"crates/my-macro\", \"crates/macro-abi\"]\n",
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
            "pub fn f() -> u32 { 1 }\n",
        )
        .unwrap();
        fs::write(
            facade_dir.join("Cargo.toml"),
            "[package]\nname = \"facade\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            facade_dir.join("src").join("lib.rs"),
            "pub fn g() -> u32 { 2 }\n",
        )
        .unwrap();
        fs::write(
            macro_dir.join("Cargo.toml"),
            "[package]\nname = \"my-macro\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n",
        )
        .unwrap();
        fs::write(
            macro_dir.join("src").join("lib.rs"),
            "pub fn mac() -> u32 { 3 }\n",
        )
        .unwrap();
        fs::write(
            abi_dir.join("Cargo.toml"),
            "[package]\nname = \"macro-abi\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        let abi_lib_rs = abi_dir.join("src").join("lib.rs");
        fs::write(&abi_lib_rs, "pub const ABI_V: u32 = 1;\n").unwrap();

        let facade_rlib = facade_out.join("libfacade-cccc3333dddd4444.rlib");
        let facade_d = facade_out.join("facade-cccc3333dddd4444.d");
        fs::write(&facade_rlib, b"rlib").unwrap();
        fs::write(
            &facade_d,
            format!(
                "{}: {}\n",
                facade_d.display(),
                facade_dir.join("src").join("lib.rs").display()
            ),
        )
        .unwrap();

        let macro_dylib = macro_out.join("libmy_macro-eeee5555ffff6666.dylib");
        let macro_d = macro_out.join("my_macro-eeee5555ffff6666.d");
        fs::write(&macro_dylib, b"dylib").unwrap();
        fs::write(
            &macro_d,
            format!(
                "{}: {}\n",
                macro_d.display(),
                macro_dir.join("src").join("lib.rs").display()
            ),
        )
        .unwrap();

        // Transitive host dependency of proc-macro NOT listed in leaf's `-L` or `--extern`!
        let abi_rlib = abi_out.join("libmacro_abi-7777888899990000.rlib");
        let abi_d = abi_out.join("macro_abi-7777888899990000.d");
        fs::write(&abi_rlib, b"host-rlib").unwrap();
        fs::write(
            &abi_d,
            format!("{}: {}\n", abi_d.display(), abi_lib_rs.display()),
        )
        .unwrap();

        let raw_output = app_out.join("app.wasm");
        let dep_info = app_out.join("app.d");
        let uplifted = target_dir
            .join("wasm32-unknown-unknown")
            .join("debug")
            .join("app.wasm");
        fs::write(&raw_output, b"export const v = 1;\n").unwrap();
        fs::write(&uplifted, b"export const v = 1;\n").unwrap();
        fs::write(
            &dep_info,
            format!("{}: crates/app/src/lib.rs\n", dep_info.display()),
        )
        .unwrap();

        let log = root.join("rustc-1-102.log");
        let mock_rustc = write_mock_rustc_script(root, &raw_output, &dep_info, &log);
        let capture_path = root.join("cap-1-102.json");
        let capture = WrapperLeafCapture {
            rustc_bin: mock_rustc,
            cwd: root.to_path_buf(),
            argv: vec![
                "--crate-name".to_owned(),
                "app".to_owned(),
                "--crate-type".to_owned(),
                "cdylib".to_owned(),
                "--emit=dep-info,link".to_owned(),
                "--out-dir".to_owned(),
                app_out.display().to_string(),
                "-L".to_owned(),
                format!("dependency={}", macro_out.display()),
                "--extern".to_owned(),
                format!("facade={}", facade_rlib.display()),
                "crates/app/src/lib.rs".to_owned(),
            ],
            env: BTreeMap::new(),
            cargo_injected_keys: Vec::new(),
            raw_output_path: raw_output,
            cargo_expected_path: app_out.join("app.wasm"),
            dep_info_path: Some(dep_info),
        };
        wrapper::write_wrapper_leaf_capture(&capture_path, &capture);

        let (mut ctx, toolchain, _, _, _) = sample_workspace_fixture(root, false);
        ctx.workspace_root = root.to_path_buf();
        ctx.target_directory = target_dir;
        ctx.package.manifest_path = leaf_dir.join("Cargo.toml");
        ctx.package.manifest_dir = leaf_dir.clone();
        ctx.dep_files = vec![
            root.join("Cargo.toml"),
            root.join("Cargo.lock"),
            facade_dir.join("Cargo.toml"),
            facade_dir.join("src"),
            facade_dir.join("src").join("lib.rs"),
            macro_dir.join("Cargo.toml"),
            macro_dir.join("src"),
            macro_dir.join("src").join("lib.rs"),
            abi_dir.join("Cargo.toml"),
            abi_dir.join("src"),
            abi_lib_rs.clone(),
        ];
        ctx.workspace_package_dirs = vec![leaf_dir, facade_dir, macro_dir, abi_dir];
        let cargo = CargoSelection::default();
        let id = LeafReplayIdentity {
            ctx: &ctx,
            cargo: &cargo,
            toolchain: &toolchain,
            target_dir: &ctx.target_directory,
            invocation_cwd: &ctx.workspace_root,
            build_fp: "b-1102",
            link_fp: "l-1102",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("plan key");

        // 1. Recording succeeds cleanly on Cargo 1.102+ layout without any `deps/` directory!
        let t0 = SystemTime::now();
        assert!(
            record_leaf_plan_at(
                &id,
                &key,
                &plan_path,
                &capture_path,
                &uplifted,
                Some(&ctx.dep_files),
                t0,
            ),
            "leaf plan recording must succeed on Cargo 1.102+ per-unit build/ layout"
        );

        // 2. Zero-change hit succeeds without invoking rustc.
        let hit0 = try_replay_at(&id, &key, &plan_path, None, t0, None);
        assert!(matches!(hit0, LeafReplayOutcome::Hit { .. }));
        assert!(!log.exists());

        // 3. Leaf source edit triggers direct rustc replay!
        fs::write(
            ctx.package.manifest_dir.join("src").join("lib.rs"),
            "pub fn f() -> u32 { 42 }\n",
        )
        .unwrap();
        let hit1 = try_replay_at(&id, &key, &plan_path, None, SystemTime::now(), None);
        assert!(matches!(hit1, LeafReplayOutcome::Hit { .. }));
        assert_eq!(fs::read_to_string(&log).unwrap().lines().count(), 1);

        // 4. Editing transitive host crate `macro-abi` (found via `collect_cargo_artifact_dirs`)
        //    invalidates replay immediately!
        fs::write(&abi_lib_rs, "pub const ABI_V: u32 = 2;\n").unwrap();
        let miss = try_replay_at(&id, &key, &plan_path, None, SystemTime::now(), None);
        assert!(
            matches!(miss, LeafReplayOutcome::Miss(_)),
            "editing transitive host crate under build/<pkg>/<hash>/out must invalidate replay, got {miss:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn direct_replay_isolates_outputs_preserving_cargo_artifacts_and_fingerprint_coherence() {
        use std::os::unix::fs::PermissionsExt;

        let fx = setup_mock_replay_fixture("cargo-mires-iso-replay");
        let deps_dir = fx.shared_rlib.parent().unwrap();
        let cargo_raw = deps_dir.join("app-aaaa");
        let cargo_dep = deps_dir.join("app-aaaa.d");
        let cargo_map = deps_dir.join("app-aaaa.map");
        let cargo_dts = deps_dir.join("app-aaaa.d.ts");
        let cargo_manifest = deps_dir.join("app-aaaa.artifacts.json");

        // Initial Cargo build with API_URL=one.
        fs::write(&cargo_raw, "export const API = \"one\";\n").unwrap();
        fs::write(&fx.uplifted, "export const API = \"one\";\n").unwrap();
        fs::write(&cargo_map, "{\"version\":3,\"file\":\"one\"}\n").unwrap();
        fs::write(&cargo_dts, "export declare const API: \"one\";\n").unwrap();
        fs::write(&cargo_manifest, "{\"tag\":\"one\"}\n").unwrap();
        fs::write(
            &cargo_dep,
            format!(
                "{}: crates/app/src/lib.rs {}\n\n# env-dep:API_URL=one\n",
                cargo_dep.display(),
                fx.outside_inc.display()
            ),
        )
        .unwrap();

        let env_rustc = fx.root.join("iso-mock-rustc.sh");
        let script = format!(
            "#!/bin/sh\n\
             OUT_DIR=''\n\
             PREV=''\n\
             for arg in \"$@\"; do\n\
               if [ \"$PREV\" = \"--out-dir\" ]; then OUT_DIR=\"$arg\"; PREV=''; continue; fi\n\
               case \"$arg\" in\n\
                 --out-dir) PREV=\"--out-dir\" ;;\n\
                 --out-dir=*) OUT_DIR=\"${{arg#--out-dir=}}\" ;;\n\
               esac\n\
             done\n\
             printf 'ran:%s\\n' \"$OUT_DIR\" >> '{}'\n\
             printf 'export const API = \"%s\";\\n' \"${{API_URL:-unset}}\" > \"$OUT_DIR/app-aaaa\"\n\
             printf '{{\"version\":3,\"file\":\"%s\"}}\\n' \"${{API_URL:-unset}}\" > \"$OUT_DIR/app-aaaa.map\"\n\
             printf 'export declare const API: \"%s\";\\n' \"${{API_URL:-unset}}\" > \"$OUT_DIR/app-aaaa.d.ts\"\n\
             printf '{{\"tag\":\"%s\"}}\\n' \"${{API_URL:-unset}}\" > \"$OUT_DIR/app-aaaa.artifacts.json\"\n\
             printf '%s: crates/app/src/lib.rs {}\\n\\n# env-dep:API_URL=%s\\n' \"$OUT_DIR/app-aaaa.d\" \"${{API_URL:-unset}}\" > \"$OUT_DIR/app-aaaa.d\"\n",
            fx.log.display(),
            fx.outside_inc.display(),
        );
        fs::write(&env_rustc, script).unwrap();
        fs::set_permissions(&env_rustc, fs::Permissions::from_mode(0o755)).unwrap();

        let mut capture: WrapperLeafCapture =
            serde_json::from_slice(&fs::read(&fx.capture_path).unwrap()).unwrap();
        capture.rustc_bin = env_rustc;
        fs::remove_file(&fx.capture_path).unwrap();
        wrapper::write_wrapper_leaf_capture(&fx.capture_path, &capture);

        let id = LeafReplayIdentity {
            ctx: &fx.ctx,
            cargo: &fx.cargo,
            toolchain: &fx.toolchain,
            target_dir: &fx.ctx.target_directory,
            invocation_cwd: &fx.ctx.workspace_root,
            build_fp: "b-iso",
            link_fp: "l-iso",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("plan key");

        // 1. Record Cargo build (API_URL=one); zero-change hit returns Cargo's original paths.
        let env_one = BTreeMap::from([("API_URL".to_owned(), "one".to_owned())]);
        let t0 = SystemTime::now();
        assert!(record_leaf_plan_with_env(
            &id,
            &key,
            &plan_path,
            &fx.capture_path,
            &fx.uplifted,
            Some(&fx.ctx.dep_files),
            t0,
            Some(&env_one),
        ));
        let hit_cargo = try_replay_at(&id, &key, &plan_path, None, t0, Some(&env_one));
        let LeafReplayOutcome::Hit {
            artifact_path: cargo_hit_art,
            raw_output_path: cargo_hit_raw,
        } = hit_cargo
        else {
            panic!("expected zero-change Cargo hit, got {hit_cargo:?}");
        };
        assert_eq!(cargo_hit_art, canonicalize_clean(&fx.uplifted));
        assert_eq!(cargo_hit_raw, cargo_raw);
        assert!(!fx.log.exists());

        // 2. Build with API_URL=two via direct replay -> writes ONLY under `mires-leaf-cache/<key>/`!
        let env_two = BTreeMap::from([("API_URL".to_owned(), "two".to_owned())]);
        let hit_replay = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&env_two),
        );
        let LeafReplayOutcome::Hit {
            artifact_path: replay_art,
            raw_output_path: replay_raw,
        } = hit_replay
        else {
            panic!("expected direct replay Hit for API_URL=two, got {hit_replay:?}");
        };
        assert!(
            replay_raw.starts_with(fx.ctx.target_directory.join(LEAF_CACHE_DIR_NAME)),
            "replay raw output must be isolated under mires-leaf-cache: {}",
            replay_raw.display()
        );
        assert!(
            replay_art.starts_with(fx.ctx.target_directory.join(LEAF_CACHE_DIR_NAME)),
            "replay artifact must be isolated under mires-leaf-cache: {}",
            replay_art.display()
        );
        assert_eq!(
            replay_art.file_name(),
            fx.uplifted.file_name(),
            "isolated replay artifact must preserve uplifted filename stem for publisher"
        );
        assert_eq!(
            fs::read_to_string(&replay_art).unwrap().trim(),
            "export const API = \"two\";"
        );
        assert!(fs::read_to_string(append_ext(&replay_raw, ".map"))
            .unwrap()
            .contains("\"two\""));
        assert!(fs::read_to_string(replay_raw.with_extension("d.ts"))
            .unwrap()
            .contains("\"two\""));
        assert!(
            fs::read_to_string(append_ext(&replay_raw, ".artifacts.json"))
                .unwrap()
                .contains("\"two\"")
        );

        // 3. Zero-change hit right after direct replay returns the isolated replay paths (0 new rustc).
        let hit_replay_zero = try_replay_at(
            &id,
            &key,
            &plan_path,
            None,
            SystemTime::now(),
            Some(&env_two),
        );
        let LeafReplayOutcome::Hit {
            artifact_path: zero_art,
            raw_output_path: zero_raw,
        } = hit_replay_zero
        else {
            panic!("expected zero-change replay Hit, got {hit_replay_zero:?}");
        };
        assert_eq!(zero_art, replay_art);
        assert_eq!(zero_raw, replay_raw);
        assert_eq!(fs::read_to_string(&fx.log).unwrap().lines().count(), 1);

        // 4. Cargo's original artifacts, sidecars, and `.d` MUST STILL contain `"one"` (100% intact)!
        assert_eq!(
            fs::read_to_string(&fx.uplifted).unwrap().trim(),
            "export const API = \"one\";"
        );
        assert_eq!(
            fs::read_to_string(&cargo_raw).unwrap().trim(),
            "export const API = \"one\";"
        );
        assert!(fs::read_to_string(&cargo_map).unwrap().contains("\"one\""));
        assert!(fs::read_to_string(&cargo_dts).unwrap().contains("\"one\""));
        assert!(fs::read_to_string(&cargo_manifest)
            .unwrap()
            .contains("\"one\""));
        assert!(fs::read_to_string(&cargo_dep)
            .unwrap()
            .contains("# env-dep:API_URL=one"));
    }

    #[cfg(unix)]
    #[test]
    fn nested_path_dependency_inside_leaf_crate_invalidates_replay_and_refuses_build_rs_or_src_overlap(
    ) {
        let fx = setup_mock_replay_fixture("cargo-mires-nested-dep");
        let leaf_dir = fx.ctx.package.manifest_dir.clone();
        let nested_dir = leaf_dir.join("nested_helper");
        fs::create_dir_all(nested_dir.join("src")).unwrap();
        let nested_manifest = nested_dir.join("Cargo.toml");
        let nested_lib = nested_dir.join("src").join("lib.rs");
        fs::write(
            &nested_manifest,
            "[package]\nname = \"nested_helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(&nested_lib, "pub fn nested() -> u32 { 1 }\n").unwrap();

        let deps_dir = fx.shared_rlib.parent().unwrap();
        let nested_rlib = deps_dir.join("libnested_helper-2222.rlib");
        let nested_d = deps_dir.join("nested_helper-2222.d");
        fs::write(&nested_rlib, b"nested-rlib-v1").unwrap();
        fs::write(
            &nested_d,
            format!("{}: {}\n", nested_d.display(), nested_lib.display()),
        )
        .unwrap();

        let mut capture: WrapperLeafCapture =
            serde_json::from_slice(&fs::read(&fx.capture_path).unwrap()).unwrap();
        capture.argv.push("--extern".to_owned());
        capture
            .argv
            .push(format!("nested_helper={}", nested_rlib.display()));
        fs::remove_file(&fx.capture_path).unwrap();
        wrapper::write_wrapper_leaf_capture(&fx.capture_path, &capture);

        let mut ctx = fx.ctx.clone();
        ctx.dep_files.push(nested_manifest.clone());
        ctx.dep_files.push(nested_dir.join("src"));
        ctx.dep_files.push(nested_lib.clone());
        ctx.workspace_package_dirs.push(nested_dir.clone());

        let id = LeafReplayIdentity {
            ctx: &ctx,
            cargo: &fx.cargo,
            toolchain: &fx.toolchain,
            target_dir: &ctx.target_directory,
            invocation_cwd: &ctx.workspace_root,
            build_fp: "b-nested",
            link_fp: "l-nested",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("plan key");
        let live_env = BTreeMap::from([("APP_MODE".to_owned(), "dev".to_owned())]);

        assert!(record_leaf_plan_with_env(
            &id,
            &key,
            &plan_path,
            &fx.capture_path,
            &fx.uplifted,
            Some(&ctx.dep_files),
            SystemTime::now(),
            Some(&live_env),
        ));

        let plan: LeafCompilePlan = serde_json::from_slice(&fs::read(&plan_path).unwrap()).unwrap();
        let nested_canon = canonicalize_clean(&nested_dir);
        assert!(plan.nested_pkg_dirs.contains(&nested_canon));
        let scope = LeafSrcScope {
            crate_dir: &canonicalize_clean(&leaf_dir),
            nested_pkg_dirs: &plan.nested_pkg_dirs,
            extra_src_root: None,
            extra_src_dir: None,
        };
        assert!(!scope.owns(&canonicalize_clean(&nested_lib)));
        assert!(!scope.owns(&canonicalize_clean(&nested_manifest)));
        assert!(scope.owns(&canonicalize_clean(&leaf_dir.join("src").join("lib.rs"))));

        // 1. Editing nested path dep's `src/lib.rs` MUST invalidate replay (Miss -> Cargo fallback)!
        fs::write(&nested_lib, "pub fn nested() -> u32 { 2 }\n").unwrap();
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
            "editing nested path dependency source inside leaf_crate_dir must invalidate replay"
        );

        // 2. Re-record, then editing nested path dep's `Cargo.toml` MUST invalidate replay!
        assert!(record_leaf_plan_with_env(
            &id,
            &key,
            &plan_path,
            &fx.capture_path,
            &fx.uplifted,
            Some(&ctx.dep_files),
            SystemTime::now(),
            Some(&live_env),
        ));
        fs::write(
            &nested_manifest,
            "[package]\nname = \"nested_helper\"\nversion = \"0.2.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env),
            ),
            LeafReplayOutcome::Miss(_)
        ));

        // 3. Adding `build.rs` inside the nested package MUST refuse recording (fail closed)!
        let nested_build_rs = nested_dir.join("build.rs");
        fs::write(&nested_build_rs, "fn main() {}\n").unwrap();
        assert!(
            !record_leaf_plan_with_env(
                &id,
                &key,
                &plan_path,
                &fx.capture_path,
                &fx.uplifted,
                Some(&ctx.dep_files),
                SystemTime::now(),
                Some(&live_env),
            ),
            "nested package with build.rs must refuse leaf replay recording"
        );
        fs::remove_file(&nested_build_rs).unwrap();

        // 4. Ambiguous ownership (nested package inside `leaf/src/`) MUST refuse recording!
        let src_nested = leaf_dir.join("src").join("subpkg");
        fs::create_dir_all(&src_nested).unwrap();
        fs::write(
            src_nested.join("Cargo.toml"),
            "[package]\nname = \"subpkg\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        ctx.workspace_package_dirs.push(src_nested);
        let id_ambig = LeafReplayIdentity {
            ctx: &ctx,
            cargo: &fx.cargo,
            toolchain: &fx.toolchain,
            target_dir: &ctx.target_directory,
            invocation_cwd: &ctx.workspace_root,
            build_fp: "b-nested",
            link_fp: "l-nested",
            react_report: false,
            verbose: false,
        };
        assert!(
            !record_leaf_plan_with_env(
                &id_ambig,
                &key,
                &plan_path,
                &fx.capture_path,
                &fx.uplifted,
                Some(&ctx.dep_files),
                SystemTime::now(),
                Some(&live_env),
            ),
            "nested package inside leaf/src must refuse recording (ambiguous ownership)"
        );
    }

    #[cfg(unix)]
    #[test]
    fn replay_cache_key_includes_invocation_cwd_and_stamps_cwd_cargo_config_includes() {
        let fx = setup_mock_replay_fixture("cargo-mires-cwd-key");
        let sub_dir = fx.root.join("subdir");
        let sub_cargo_dir = sub_dir.join(".cargo");
        fs::create_dir_all(&sub_cargo_dir).unwrap();
        let sub_cfg = sub_cargo_dir.join("config.toml");
        let sub_inc = sub_cargo_dir.join("extra.toml");
        fs::write(&sub_cfg, "include = \"extra.toml\"\n").unwrap();
        fs::write(&sub_inc, "[env]\nSUB_ONLY = \"v1\"\n").unwrap();

        let id_root = LeafReplayIdentity {
            ctx: &fx.ctx,
            cargo: &fx.cargo,
            toolchain: &fx.toolchain,
            target_dir: &fx.ctx.target_directory,
            invocation_cwd: &fx.root,
            build_fp: "b-cwd",
            link_fp: "l-cwd",
            react_report: false,
            verbose: false,
        };
        let id_sub = LeafReplayIdentity {
            invocation_cwd: &sub_dir,
            ..id_root
        };

        let (key_root, path_root) = compute_plan_key_and_path(&id_root).expect("root key");
        let (key_sub, path_sub) = compute_plan_key_and_path(&id_sub).expect("sub key");
        assert_ne!(
            key_root, key_sub,
            "distinct invocation directories must produce distinct leaf replay cache keys"
        );
        assert_ne!(path_root, path_sub);

        // Missing/nonexistent invocation_cwd fails closed (`None`).
        let missing_cwd = fx.root.join("does-not-exist-cwd");
        let id_missing = LeafReplayIdentity {
            invocation_cwd: &missing_cwd,
            ..id_root
        };
        assert!(compute_plan_key_and_path(&id_missing).is_none());

        // Recording from `subdir` stamps `subdir/.cargo/config.toml` and its `include` even though
        // `capture.cwd` (rustc's cwd) is `fx.root`!
        let live_env = BTreeMap::from([("APP_MODE".to_owned(), "dev".to_owned())]);
        assert!(record_leaf_plan_with_env(
            &id_sub,
            &key_sub,
            &path_sub,
            &fx.capture_path,
            &fx.uplifted,
            Some(&fx.ctx.dep_files),
            SystemTime::now(),
            Some(&live_env),
        ));
        let plan_sub: LeafCompilePlan =
            serde_json::from_slice(&fs::read(&path_sub).unwrap()).unwrap();
        assert!(plan_sub.cargo_injected_outer_env.contains_key("SUB_ONLY"));

        // Editing the included file under `subdir/.cargo/` invalidates `id_sub` immediately!
        fs::write(&sub_inc, "[env]\nSUB_ONLY = \"v2\"\n").unwrap();
        assert!(
            matches!(
                try_replay_at(
                    &id_sub,
                    &key_sub,
                    &path_sub,
                    None,
                    SystemTime::now(),
                    Some(&live_env),
                ),
                LeafReplayOutcome::Miss(_)
            ),
            "editing included config under invocation_cwd must invalidate replay"
        );
    }

    #[cfg(unix)]
    #[test]
    fn leaf_replay_distinguishes_empty_mires_env_and_invalidates_bin_on_same_package_lib_edit() {
        let fx = setup_mock_replay_fixture("cargo-mires-env-and-ownlib");

        // 1. Empty string `MIRES_NATIVE_RC=""` vs unset must hash differently in plan keys AND
        //    validate strictly against live env.
        let unset_env: Vec<(OsString, OsString)> = Vec::new();
        let empty_env: Vec<(OsString, OsString)> =
            vec![(OsString::from("MIRES_NATIVE_RC"), OsString::new())];
        assert_ne!(
            collect_key_affecting_env_from(unset_env),
            collect_key_affecting_env_from(empty_env),
            "empty MIRES_* env var must remain distinct from unset"
        );

        // 2. Review A regression: a `--bin` target in the same package as `src/lib.rs` compiles
        //    `src/lib.rs` as a separate crate, so `src/lib.rs` is NOT listed in the bin's own
        //    `.d` dep-info even though it lives under the package's `src/` dir. Editing
        //    `src/lib.rs` MUST invalidate the bin's leaf replay cache!
        let app_dir = fx.root.join("crates").join("app");
        let bin_dir = app_dir.join("src").join("bin");
        fs::create_dir_all(&bin_dir).unwrap();
        let bin_rs = bin_dir.join("app_cli.rs");
        fs::write(&bin_rs, "fn main() { let _ = app::answer(); }\n").unwrap();
        settle_file_mtime(&bin_rs);

        let own_lib_rs = app_dir.join("src").join("lib.rs");
        fs::write(&own_lib_rs, "pub fn answer() -> u32 { 1 }\n").unwrap();
        settle_file_mtime(&own_lib_rs);

        // Simulate a bin compile whose `.d` lists ONLY `src/bin/app_cli.rs` (not `src/lib.rs`),
        // while `dep_files` includes `src/lib.rs` via the separate lib crate compilation.
        let mut ctx = fx.ctx.clone();
        ctx.dep_files = vec![bin_rs.clone(), own_lib_rs.clone()];
        let mut capture: WrapperLeafCapture =
            serde_json::from_slice(&fs::read(&fx.capture_path).unwrap()).unwrap();
        for arg in &mut capture.argv {
            if arg.ends_with("crates/app/src/lib.rs") {
                *arg = bin_rs.to_string_lossy().into_owned();
            }
        }
        let dep_info_path = fx.root.join("target").join("app-bin.d");
        fs::write(
            &dep_info_path,
            format!(
                "{}: {}\n\n# env-dep:APP_MODE=dev\n",
                dep_info_path.display(),
                bin_rs.display()
            ),
        )
        .unwrap();
        capture.dep_info_path = Some(dep_info_path);
        let bin_capture = fx.root.join("bin-capture.json");
        wrapper::write_wrapper_leaf_capture(&bin_capture, &capture);

        let id = LeafReplayIdentity {
            ctx: &ctx,
            cargo: &fx.cargo,
            toolchain: &fx.toolchain,
            target_dir: &ctx.target_directory,
            invocation_cwd: &ctx.workspace_root,
            build_fp: "b-ownlib",
            link_fp: "l-ownlib",
            react_report: false,
            verbose: false,
        };
        let (key, plan_path) = compute_plan_key_and_path(&id).expect("bin plan key");
        let live_env = BTreeMap::from([("APP_MODE".to_owned(), "dev".to_owned())]);
        assert!(record_leaf_plan_with_env(
            &id,
            &key,
            &plan_path,
            &bin_capture,
            &fx.uplifted,
            Some(&ctx.dep_files),
            SystemTime::now(),
            Some(&live_env),
        ));

        // Unchanged -> Hit.
        assert!(matches!(
            try_replay_at(
                &id,
                &key,
                &plan_path,
                None,
                SystemTime::now(),
                Some(&live_env),
            ),
            LeafReplayOutcome::Hit { .. }
        ));

        // Edit same-package `src/lib.rs` -> MUST Miss so Cargo recompiles the lib crate!
        fs::write(&own_lib_rs, "pub fn answer() -> u32 { 2 }\n").unwrap();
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
            "editing same-package src/lib.rs must invalidate --bin leaf replay"
        );

        // 3. When a `--bin` links its own package's library via `--extern app=.../libapp-<hash>.rlib`,
        //    the sibling `libapp-<hash>.d` dep-info (including `include_str!` files and
        //    `# env-dep:` variables consumed by `src/lib.rs`) MUST ALSO be stamped and verified!
        let deps_dir = fx.root.join("target").join("deps");
        fs::create_dir_all(&deps_dir).unwrap();
        let own_lib_rlib = deps_dir.join("libapp-0123456789abcdef.rlib");
        let own_lib_dep = deps_dir.join("app-0123456789abcdef.d");
        let own_lib_data = app_dir.join("data.txt");
        fs::write(&own_lib_data, "hello-v1\n").unwrap();
        settle_file_mtime(&own_lib_data);
        fs::write(&own_lib_rlib, b"rlib").unwrap();
        settle_file_mtime(&own_lib_rlib);
        fs::write(
            &own_lib_dep,
            format!(
                "{}: {} {}\n\n# env-dep:OWN_LIB_VAR=alpha\n",
                own_lib_rlib.display(),
                own_lib_rs.display(),
                own_lib_data.display(),
            ),
        )
        .unwrap();
        settle_file_mtime(&own_lib_dep);
        settle_file_mtime(&own_lib_rs);

        let mut bin_ctx = ctx.clone();
        bin_ctx.target = SelectedTarget::Bin {
            name: "app_cli".to_owned(),
        };
        let mut own_capture = capture.clone();
        own_capture.argv.push("--extern".to_owned());
        own_capture
            .argv
            .push(format!("app={}", own_lib_rlib.display()));
        let own_bin_capture = fx.root.join("bin-ownlib-capture.json");
        wrapper::write_wrapper_leaf_capture(&own_bin_capture, &own_capture);

        let id_bin = LeafReplayIdentity {
            ctx: &bin_ctx,
            ..id
        };
        let (key_bin, plan_path_bin) = compute_plan_key_and_path(&id_bin).expect("bin ownlib key");
        let live_env_own = BTreeMap::from([
            ("APP_MODE".to_owned(), "dev".to_owned()),
            ("OWN_LIB_VAR".to_owned(), "alpha".to_owned()),
        ]);
        assert!(record_leaf_plan_with_env(
            &id_bin,
            &key_bin,
            &plan_path_bin,
            &own_bin_capture,
            &fx.uplifted,
            Some(&bin_ctx.dep_files),
            SystemTime::now(),
            Some(&live_env_own),
        ));
        assert!(matches!(
            try_replay_at(
                &id_bin,
                &key_bin,
                &plan_path_bin,
                None,
                SystemTime::now(),
                Some(&live_env_own),
            ),
            LeafReplayOutcome::Hit { .. }
        ));

        // Changing env var read by own-package lib (`OWN_LIB_VAR`) -> MUST Miss!
        let live_env_changed = BTreeMap::from([
            ("APP_MODE".to_owned(), "dev".to_owned()),
            ("OWN_LIB_VAR".to_owned(), "beta".to_owned()),
        ]);
        assert!(
            matches!(
                try_replay_at(
                    &id_bin,
                    &key_bin,
                    &plan_path_bin,
                    None,
                    SystemTime::now(),
                    Some(&live_env_changed),
                ),
                LeafReplayOutcome::Miss(_)
            ),
            "changing # env-dep var from own-package lib .d must invalidate --bin leaf replay"
        );

        // Editing included file (`data.txt`) from own-package lib .d -> MUST Miss!
        fs::write(&own_lib_data, "hello-v2\n").unwrap();
        assert!(
            matches!(
                try_replay_at(
                    &id_bin,
                    &key_bin,
                    &plan_path_bin,
                    None,
                    SystemTime::now(),
                    Some(&live_env_own),
                ),
                LeafReplayOutcome::Miss(_)
            ),
            "editing include_str! file from own-package lib .d must invalidate --bin leaf replay"
        );
    }
}
