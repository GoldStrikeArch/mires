//! Pure-std file-watching loop for `cargo mires watch`.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use sha2::{Digest, Sha256};

use crate::bindgen;
use crate::build_cmd::{self, BuildPlan};
use crate::cli::{BindgenCliOptions, BuildCliOptions, PanicFmt, PanicMode, Profile};
use crate::daemon_client::{is_daemon_disabled, ENV_DAEMON_SOCK, MAX_UNIX_SOCK_PATH_LEN};
#[cfg(unix)]
use crate::daemon_client::{probe_daemon_ping, send_daemon_shutdown};
use crate::error::Result;
use crate::link;
use crate::metadata;
use crate::sysroot::ToolchainInfo;
use crate::toolchain::{self, ToolchainSource};
use crate::util::canonicalize_clean;

/// Responsive active poll interval (~25ms median edit-detection latency).
const ACTIVE_POLL_INTERVAL: Duration = Duration::from_millis(50);
/// Relaxed poll interval once the workspace has been idle for [`IDLE_BACKOFF_AFTER`].
const IDLE_POLL_INTERVAL: Duration = Duration::from_millis(150);
/// Idle duration before backing off from [`ACTIVE_POLL_INTERVAL`] to [`IDLE_POLL_INTERVAL`].
const IDLE_BACKOFF_AFTER: Duration = Duration::from_secs(5);

fn poll_interval_for_idle(idle_for: Duration) -> Duration {
    if idle_for >= IDLE_BACKOFF_AFTER {
        IDLE_POLL_INTERVAL
    } else {
        ACTIVE_POLL_INTERVAL
    }
}

/// Retained [`ToolchainInfo`] across watch rebuilds so `cargo mires watch` skips re-hashing
/// `mires-link` and `librustc_codegen_mires` on every edit, while invalidating immediately if
/// either binary changes on disk or if sysroot settings (`profile`, `panic`, `panic_fmt`) change.
struct RetainedToolchain {
    info: ToolchainInfo,
    profile: Profile,
    panic: PanicMode,
    panic_fmt: PanicFmt,
    dylib_stamp: FileStamp,
    linker_stamp: FileStamp,
}

impl RetainedToolchain {
    fn capture(ctx: &metadata::PackageContext, info: ToolchainInfo) -> Option<Self> {
        let dylib_stamp = stat_file_stamp(&info.dylib_path)?;
        let linker_stamp = stat_file_stamp(&info.mires_link_path)?;
        Some(Self {
            info,
            profile: ctx.config.profile(),
            panic: ctx.config.panic,
            panic_fmt: ctx.config.panic_fmt,
            dylib_stamp,
            linker_stamp,
        })
    }

    fn matches(&self, ctx: &metadata::PackageContext) -> bool {
        self.profile == ctx.config.profile()
            && self.panic == ctx.config.panic
            && self.panic_fmt == ctx.config.panic_fmt
            && stat_file_stamp(&self.info.dylib_path) == Some(self.dylib_stamp)
            && stat_file_stamp(&self.info.mires_link_path) == Some(self.linker_stamp)
    }
}

/// Maximum watched file size (256 KiB) hashed for same-length/same-mtime edit detection.
/// Manifests (`Cargo.toml`, `Cargo.lock`) are always hashed regardless of size.
const MAX_WATCH_CONTENT_HASH_BYTES: u64 = 256 * 1024;

fn stat_file_stamp(path: &Path) -> Option<FileStamp> {
    let meta = fs::metadata(path).ok()?;
    meta.is_file().then(|| FileStamp {
        len: meta.len(),
        modified: meta.modified().ok(),
        content_sha256: None,
    })
}

fn watched_file_stamp(path: &Path, meta: &fs::Metadata) -> FileStamp {
    let len = meta.len();
    let is_manifest = matches!(
        path.file_name().and_then(|n| n.to_str()),
        Some("Cargo.toml" | "Cargo.lock")
    );
    let content_sha256 = if is_manifest || len <= MAX_WATCH_CONTENT_HASH_BYTES {
        fs::read(path)
            .ok()
            .map(|bytes| Sha256::digest(&bytes).into())
    } else {
        None
    };
    FileStamp {
        len,
        modified: meta.modified().ok(),
        content_sha256,
    }
}

const SKIP_DIRS: [&str; 6] = ["target", "build", ".git", "node_modules", ".hg", ".svn"];

#[cfg(unix)]
const DAEMON_READY_TIMEOUT: Duration = Duration::from_secs(2);
#[cfg(unix)]
const DAEMON_POLL_STEP: Duration = Duration::from_millis(10);
#[cfg(unix)]
const DAEMON_SHUTDOWN_WAIT: Duration = Duration::from_millis(500);

/// Metadata and content-digest stamp used to detect source and manifest edits reliably even
/// when file length and coarse filesystem timestamps (e.g. Windows NTFS ticks or preserved
/// mtimes) do not change.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FileStamp {
    pub len: u64,
    pub modified: Option<SystemTime>,
    pub content_sha256: Option<[u8; 32]>,
}

/// Snapshot of watched `.rs` and `Cargo.toml` files mapped to their metadata stamps.
pub type Snapshot = BTreeMap<PathBuf, FileStamp>;

/// Canonicalizes `path` even when leaf directories do not exist yet (e.g. a relative
/// `--out-dir src/generated` before the first build creates it): resolves relative paths
/// against `base_dir` (or the current working directory), normalizes `.`/`..` segments, walks up
/// to the deepest existing ancestor, canonicalizes that ancestor, and re-joins the remaining
/// non-existent tail components.
fn canonicalize_existing_prefix(path: &Path, base_dir: Option<&Path>) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Some(base) = base_dir {
        base.join(path)
    } else if let Ok(cwd) = env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    let normalized = metadata::normalize_lexical_path(&abs);
    if let Ok(canon) = fs::canonicalize(&normalized) {
        return canon;
    }
    let mut tail: Vec<OsString> = Vec::new();
    let mut cur = normalized.as_path();
    while let Some(parent) = cur.parent() {
        if let Some(name) = cur.file_name() {
            tail.push(name.to_os_string());
        }
        if parent.as_os_str().is_empty() || parent == cur {
            break;
        }
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            let mut result = canon_parent;
            for seg in tail.into_iter().rev() {
                result.push(seg);
            }
            return result;
        }
        cur = parent;
    }
    normalized
}

fn sha256_file_bytes(path: &Path) -> Option<[u8; 32]> {
    let bytes = fs::read(path).ok()?;
    let digest = Sha256::digest(&bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Some(out)
}

fn parse_toml_quoted_value(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let quote = trimmed.bytes().next()?;
    if !matches!(quote, b'"' | b'\'') {
        return None;
    }
    let rest = &trimmed[1..];
    let mut out = String::new();
    let mut escaped = false;
    for ch in rest.chars() {
        if escaped {
            out.push(ch);
            escaped = false;
            continue;
        }
        if quote == b'"' && ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == quote as char {
            return Some(out);
        }
        out.push(ch);
    }
    None
}

/// Inspect a `Cargo.toml` manifest and its directory to extract `[package].name` and whether
/// Cargo can execute a build script for that crate (`build = "<script>"` or `build.rs` when
/// `build = false` is not set).
fn parse_package_toml_name_and_build(manifest_path: &Path) -> (Option<String>, bool) {
    let manifest_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let default_build_rs = manifest_dir.join("build.rs").is_file();
    let Ok(raw) = fs::read_to_string(manifest_path) else {
        return (None, default_build_rs);
    };
    let mut in_package = false;
    let mut pkg_name: Option<String> = None;
    let mut explicit_build: Option<bool> = None;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') {
            in_package = trimmed == "[package]";
            continue;
        }
        if !in_package {
            continue;
        }
        let Some((key, val)) = trimmed.split_once('=') else {
            continue;
        };
        match key.trim() {
            "name" => {
                if let Some(parsed) = parse_toml_quoted_value(val) {
                    pkg_name = Some(parsed);
                }
            }
            "build" => {
                let val_no_comment = val.split('#').next().unwrap_or(val).trim();
                if val_no_comment == "false" {
                    explicit_build = Some(false);
                } else if let Some(script) = parse_toml_quoted_value(val_no_comment) {
                    explicit_build = Some(!script.trim().is_empty());
                }
            }
            _ => {}
        }
    }
    let has_build_script = explicit_build.unwrap_or(default_build_rs);
    (pkg_name, has_build_script)
}

/// Collect package names of all watched local crates (root package, workspace members, and local
/// path dependencies) that declare or contain a Cargo build script.
fn discover_build_script_packages(ctx: &metadata::PackageContext) -> BTreeSet<String> {
    let mut packages = BTreeSet::new();
    let (root_name, root_has_bs) = parse_package_toml_name_and_build(&ctx.package.manifest_path);
    if ctx.package.has_build_script || root_has_bs {
        packages.insert(root_name.unwrap_or_else(|| ctx.package.name.clone()));
    }
    for dir in &ctx.workspace_package_dirs {
        let (name, has_bs) = parse_package_toml_name_and_build(&dir.join("Cargo.toml"));
        if has_bs {
            if let Some(pkg) =
                name.or_else(|| dir.file_name().and_then(|n| n.to_str()).map(str::to_owned))
            {
                packages.insert(pkg);
            }
        }
    }
    for dep in &ctx.dep_files {
        if dep.file_name().and_then(|n| n.to_str()) != Some("Cargo.toml") {
            continue;
        }
        let (name, has_bs) = parse_package_toml_name_and_build(dep);
        if has_bs {
            if let Some(pkg) = name.or_else(|| {
                dep.parent()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .map(str::to_owned)
            }) {
                packages.insert(pkg);
            }
        }
    }
    packages
}

type BuildScriptMarkerSnapshot = BTreeMap<PathBuf, FileStamp>;

fn record_marker_file(path: PathBuf, out: &mut BuildScriptMarkerSnapshot) {
    if let Ok(meta) = fs::metadata(&path) {
        if meta.is_file() {
            let stamp = watched_file_stamp(&path, &meta);
            out.insert(path, stamp);
        }
    }
}

fn dir_matches_package(dir_name: &str, packages: &BTreeSet<String>) -> (bool, bool) {
    for pkg in packages {
        let underscored = pkg.replace('-', "_");
        if dir_name == pkg || dir_name == underscored {
            return (true, false);
        }
        if dir_name
            .strip_prefix(pkg.as_str())
            .is_some_and(|rest| rest.starts_with('-'))
            || dir_name
                .strip_prefix(underscored.as_str())
                .is_some_and(|rest| rest.starts_with('-'))
        {
            return (false, true);
        }
    }
    (false, false)
}

fn scan_build_dir_markers(
    build_dir: &Path,
    packages: &BTreeSet<String>,
    out: &mut BuildScriptMarkerSnapshot,
) {
    let Ok(entries) = fs::read_dir(build_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() {
            continue;
        }
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        let (is_nested_pkg, is_classic_pkg) = dir_matches_package(name, packages);
        let entry_path = entry.path();
        if is_classic_pkg {
            for marker in ["output", "root-output", "invoked.timestamp"] {
                record_marker_file(entry_path.join(marker), out);
            }
        } else if is_nested_pkg {
            let Ok(hashes) = fs::read_dir(&entry_path) else {
                continue;
            };
            for hash_entry in hashes.flatten() {
                if !hash_entry.file_type().is_ok_and(|t| t.is_dir()) {
                    continue;
                }
                let hash_dir = hash_entry.path();
                let run_dir = hash_dir.join("run");
                if run_dir.is_dir() {
                    for marker in ["root-output", "stdout", "stderr"] {
                        record_marker_file(run_dir.join(marker), out);
                    }
                }
                let fp_dir = hash_dir.join("fingerprint");
                if let Ok(fp_entries) = fs::read_dir(&fp_dir) {
                    for fp_entry in fp_entries.flatten() {
                        if fp_entry
                            .file_name()
                            .to_str()
                            .is_some_and(|n| n.starts_with("run-build-script-"))
                        {
                            record_marker_file(fp_entry.path(), out);
                        }
                    }
                }
            }
        }
    }
}

/// Snapshot Cargo build-script execution markers under `target_dir` for the given local package
/// names, supporting both classic (`build/<pkg>-<hash>/output`) and Cargo nightly
/// (`build/<pkg>/<hash>/run/root-output` + `fingerprint/run-build-script-*`) layouts.
fn snapshot_build_script_markers(
    target_dir: &Path,
    packages: &BTreeSet<String>,
) -> BuildScriptMarkerSnapshot {
    let mut out = BTreeMap::new();
    if packages.is_empty() || !target_dir.is_dir() {
        return out;
    }
    let Ok(level1) = fs::read_dir(target_dir) else {
        return out;
    };
    for entry in level1.flatten() {
        if !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let p1 = entry.path();
        let build_d1 = p1.join("build");
        if build_d1.is_dir() {
            scan_build_dir_markers(&build_d1, packages, &mut out);
        }
        let Ok(level2) = fs::read_dir(&p1) else {
            continue;
        };
        for sub in level2.flatten() {
            if !sub.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            let build_d2 = sub.path().join("build");
            if build_d2.is_dir() {
                scan_build_dir_markers(&build_d2, packages, &mut out);
            }
        }
    }
    out
}

/// Evidence of whether a local Cargo build script (`build.rs`) actually ran during a build and
/// when it completed, used to distinguish genuine `build.rs` write loops from consecutive
/// mid-build user edits.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct BuildScriptEvidence {
    latest_run_mtime: Option<SystemTime>,
}

impl BuildScriptEvidence {
    #[cfg(test)]
    fn none() -> Self {
        Self {
            latest_run_mtime: None,
        }
    }

    #[cfg(test)]
    fn ran_at(mtime: SystemTime) -> Self {
        Self {
            latest_run_mtime: Some(mtime),
        }
    }

    fn from_marker_diff(
        before: &BuildScriptMarkerSnapshot,
        after: &BuildScriptMarkerSnapshot,
    ) -> Self {
        let mut latest: Option<SystemTime> = None;
        for (path, after_stamp) in after {
            if before.get(path) != Some(after_stamp) {
                if let Some(mtime) = after_stamp.modified {
                    latest = Some(match latest {
                        Some(prev) => prev.max(mtime),
                        None => mtime,
                    });
                }
            }
        }
        Self {
            latest_run_mtime: latest,
        }
    }

    fn could_have_written(&self, file_mtime: Option<SystemTime>) -> bool {
        let Some(bs_mtime) = self.latest_run_mtime else {
            return false;
        };
        match file_mtime {
            // A file saved strictly after the build script finished (e.g. a late user edit
            // during `rustc` or `mires-link`) cannot have been written by `build.rs`.
            Some(mtime) => mtime <= bs_mtime,
            None => true,
        }
    }
}

/// Returns `true` for user-authored manifests, build scripts, and crate root entrypoints that
/// must never be silently baselined as `build.rs`-generated outputs.
fn is_protected_user_input(path: &Path) -> bool {
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if matches!(
        file_name,
        "Cargo.toml" | "Cargo.lock" | "build.rs" | "tsconfig.json" | "tsconfig.app.json"
    ) {
        return true;
    }
    matches!(file_name, "lib.rs" | "main.rs")
        && path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            == Some("src")
}

/// Content-hash & self-trigger guard that suppresses infinite watch rebuild loops caused by
/// `build.rs` scripts writing into watched source directories (whether rewriting identical bytes
/// with a newer mtime or writing changing content such as timestamps on every build), while
/// preserving genuine mid-build user edits (including consecutive late saves during startup or
/// warm rebuilds).
#[derive(Clone, Debug, Default)]
struct WatchContentGuard {
    hashes: BTreeMap<PathBuf, (FileStamp, [u8; 32])>,
    consecutive_build_mutations: BTreeMap<PathBuf, u32>,
    cold_build_mutated: BTreeSet<PathBuf>,
    warned_build_outputs: BTreeSet<PathBuf>,
}

impl WatchContentGuard {
    fn seed(&mut self, snapshot: &Snapshot) {
        self.hashes.clear();
        for (path, &stamp) in snapshot {
            if let Some(hash) = sha256_file_bytes(path) {
                self.hashes.insert(path.clone(), (stamp, hash));
            }
        }
    }

    fn content_hash(&mut self, path: &Path, stamp: FileStamp) -> Option<[u8; 32]> {
        if let Some((cached_stamp, cached_hash)) = self.hashes.get(path) {
            if *cached_stamp == stamp {
                return Some(*cached_hash);
            }
        }
        let hash = sha256_file_bytes(path)?;
        self.hashes.insert(path.to_path_buf(), (stamp, hash));
        Some(hash)
    }

    /// Computes genuinely changed paths between `last_snapshot` and `current`, filtering out
    /// mtime-only touches whose file contents are byte-for-byte identical (updating `last_snapshot`
    /// in place so identical rewrites never re-trigger).
    fn filter_real_changes(
        &mut self,
        last_snapshot: &mut Snapshot,
        current: &Snapshot,
    ) -> Vec<PathBuf> {
        let raw_changed = diff_snapshots(last_snapshot, current);
        let mut real_changed = Vec::new();
        for path in raw_changed {
            match (
                last_snapshot.get(&path).copied(),
                current.get(&path).copied(),
            ) {
                (Some(prev_stamp), Some(curr_stamp)) => {
                    let prev_hash = self
                        .hashes
                        .get(&path)
                        .and_then(|(s, h)| (*s == prev_stamp).then_some(*h));
                    let curr_hash = self.content_hash(&path, curr_stamp);
                    if prev_hash.is_some() && prev_hash == curr_hash {
                        last_snapshot.insert(path, curr_stamp);
                        continue;
                    }
                    real_changed.push(path);
                }
                (None, Some(curr_stamp)) => {
                    let _ = self.content_hash(&path, curr_stamp);
                    real_changed.push(path);
                }
                (Some(_), None) => {
                    self.hashes.remove(&path);
                    real_changed.push(path);
                }
                (None, None) => {}
            }
        }
        real_changed
    }

    /// Reconciles `last_snapshot` right after a build finishes:
    /// - Same-content mtime touches made during the build are baselined immediately.
    /// - Genuine content mutations are NEVER baselined unless there is concrete evidence a local
    ///   build script executed during this build and could have written `path` (not a protected
    ///   user entrypoint, and `path`'s mtime is not later than the build script's completion).
    /// - Only paths meeting that build-script evidence across back-to-back builds (`streak >= 3`,
    ///   or `streak >= 2` when the streak began during an unprompted cold build) are baselined to
    ///   `post_build` so non-idempotent `build.rs` writes cannot loop forever.
    ///
    /// Returns any newly detected self-modifying build-output paths (for one-time diagnostics).
    fn reconcile_after_build(
        &mut self,
        triggered_by: Option<&[PathBuf]>,
        pre_build: &Snapshot,
        post_build: &Snapshot,
        build_script: &BuildScriptEvidence,
        last_snapshot: &mut Snapshot,
    ) -> Vec<PathBuf> {
        let mut newly_detected = Vec::new();
        let mut mutated_by_build: BTreeSet<PathBuf> = BTreeSet::new();
        let mutated_during_build = diff_snapshots(pre_build, post_build);
        for path in mutated_during_build {
            let prev_stamp = pre_build.get(&path).copied();
            let curr_stamp = post_build.get(&path).copied();
            match (prev_stamp, curr_stamp) {
                (Some(prev_s), Some(curr_s)) => {
                    let prev_hash = self
                        .hashes
                        .get(&path)
                        .and_then(|(s, h)| (*s == prev_s).then_some(*h));
                    let curr_hash = sha256_file_bytes(&path);
                    if prev_hash.is_some() && prev_hash == curr_hash {
                        // Identical content rewrite (e.g. idempotent `build.rs` write): baseline.
                        if let Some(h) = curr_hash {
                            self.hashes.insert(path.clone(), (curr_s, h));
                        }
                        last_snapshot.insert(path, curr_s);
                        continue;
                    }
                    if is_protected_user_input(&path)
                        || !build_script.could_have_written(curr_s.modified)
                    {
                        continue;
                    }
                    mutated_by_build.insert(path.clone());
                    let streak = self
                        .consecutive_build_mutations
                        .entry(path.clone())
                        .or_insert(0);
                    if *streak == 0 && triggered_by.is_none() {
                        self.cold_build_mutated.insert(path.clone());
                    }
                    *streak = streak.saturating_add(1);
                    let threshold = if self.cold_build_mutated.contains(&path) {
                        2
                    } else {
                        3
                    };
                    if *streak >= threshold {
                        if self.warned_build_outputs.insert(path.clone()) {
                            newly_detected.push(path.clone());
                        }
                        if let Some(h) = curr_hash {
                            self.hashes.insert(path.clone(), (curr_s, h));
                        }
                        last_snapshot.insert(path, curr_s);
                    }
                }
                (None, Some(curr_s)) => {
                    if is_protected_user_input(&path)
                        || !build_script.could_have_written(curr_s.modified)
                    {
                        continue;
                    }
                    mutated_by_build.insert(path.clone());
                    let streak = self
                        .consecutive_build_mutations
                        .entry(path.clone())
                        .or_insert(0);
                    if *streak == 0 && triggered_by.is_none() {
                        self.cold_build_mutated.insert(path.clone());
                    }
                    *streak = streak.saturating_add(1);
                    let threshold = if self.cold_build_mutated.contains(&path) {
                        2
                    } else {
                        3
                    };
                    if *streak >= threshold {
                        if self.warned_build_outputs.insert(path.clone()) {
                            newly_detected.push(path.clone());
                        }
                        if let Some(h) = sha256_file_bytes(&path) {
                            self.hashes.insert(path.clone(), (curr_s, h));
                        }
                        last_snapshot.insert(path, curr_s);
                    }
                }
                (Some(_), None) | (None, None) => {}
            }
        }
        self.consecutive_build_mutations
            .retain(|path, _| mutated_by_build.contains(path));
        self.cold_build_mutated
            .retain(|path| mutated_by_build.contains(path));
        newly_detected
    }
}

/// Pre-canonicalized watch configuration reused across polling ticks so `fs::canonicalize`
/// is only called when loading or reloading `Cargo.toml` metadata, never per directory on every tick.
#[derive(Clone, Debug)]
struct WatchState {
    workspace_root: PathBuf,
    manifest_path: PathBuf,
    package_opt: Option<String>,
    roots: Vec<(PathBuf, PathBuf)>,
    canonical_ignores: Vec<PathBuf>,
    bindgen_inputs: BTreeSet<PathBuf>,
    canonical_bindgen_inputs: BTreeSet<PathBuf>,
    tsconfig_files: BTreeSet<PathBuf>,
    local_assets: BTreeSet<PathBuf>,
    build_script_packages: BTreeSet<String>,
}

impl WatchState {
    #[cfg(test)]
    fn from_context(ctx: &metadata::PackageContext) -> Self {
        Self::from_context_with_std(ctx, None, None)
    }

    fn from_context_with_std(
        ctx: &metadata::PackageContext,
        package_opt: Option<&str>,
        mires_std_src: Option<&Path>,
    ) -> Self {
        let mut roots = watched_roots(
            &ctx.workspace_root,
            &ctx.package.manifest_dir,
            &ctx.dep_files,
        );
        if let Some(std_src) = mires_std_src {
            let std_canon = canonicalize_clean(std_src);
            if !roots
                .iter()
                .any(|existing| std_canon.starts_with(canonicalize_clean(existing)))
            {
                roots.push(std_canon);
            }
        }
        let ignore_dirs = vec![ctx.config.out_dir.clone(), ctx.target_directory.clone()];
        let cwd = env::current_dir().ok();
        let bindgen_inputs = bindgen::resolve_local_bindgen_inputs(
            &ctx.package.manifest_path,
            package_opt,
            cwd.as_deref(),
        );
        let mut tsconfig_files = BTreeSet::new();
        for dir in [
            Some(ctx.package.manifest_dir.as_path()),
            ctx.js_dir.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            tsconfig_files.insert(dir.join("tsconfig.json"));
            tsconfig_files.insert(dir.join("tsconfig.app.json"));
        }
        let mut state = Self::new_with_extras_and_base(
            ctx.workspace_root.clone(),
            ctx.package.manifest_path.clone(),
            &roots,
            &ignore_dirs,
            bindgen_inputs,
            tsconfig_files,
            cwd.as_deref(),
        );
        state.package_opt = package_opt.map(str::to_owned);
        state.build_script_packages = discover_build_script_packages(ctx);
        state
    }

    #[cfg(test)]
    fn new(
        workspace_root: PathBuf,
        manifest_path: PathBuf,
        roots: &[PathBuf],
        ignore_dirs: &[PathBuf],
        bindgen_inputs: BTreeSet<PathBuf>,
    ) -> Self {
        Self::new_with_extras_and_base(
            workspace_root,
            manifest_path,
            roots,
            ignore_dirs,
            bindgen_inputs,
            BTreeSet::new(),
            None,
        )
    }

    #[cfg(test)]
    fn new_with_extras(
        workspace_root: PathBuf,
        manifest_path: PathBuf,
        roots: &[PathBuf],
        ignore_dirs: &[PathBuf],
        bindgen_inputs: BTreeSet<PathBuf>,
        tsconfig_files: BTreeSet<PathBuf>,
    ) -> Self {
        Self::new_with_extras_and_base(
            workspace_root,
            manifest_path,
            roots,
            ignore_dirs,
            bindgen_inputs,
            tsconfig_files,
            None,
        )
    }

    fn new_with_extras_and_base(
        workspace_root: PathBuf,
        manifest_path: PathBuf,
        roots: &[PathBuf],
        ignore_dirs: &[PathBuf],
        bindgen_inputs: BTreeSet<PathBuf>,
        tsconfig_files: BTreeSet<PathBuf>,
        ignore_base_dir: Option<&Path>,
    ) -> Self {
        let canonical_roots: Vec<(PathBuf, PathBuf)> = roots
            .iter()
            .map(|r| {
                let canon = canonicalize_existing_prefix(r, ignore_base_dir);
                (r.clone(), canon)
            })
            .collect();
        let canonical_manifest = canonicalize_existing_prefix(&manifest_path, ignore_base_dir);
        let canonical_ignores = ignore_dirs
            .iter()
            .map(|p| canonicalize_existing_prefix(p, ignore_base_dir))
            .filter(|canon_ignore| {
                !canonical_roots
                    .iter()
                    .any(|(_, canon_root)| canon_root.starts_with(canon_ignore))
                    && !canonical_manifest.starts_with(canon_ignore)
            })
            .collect();
        let canonical_bindgen_inputs = bindgen_inputs
            .iter()
            .map(|p| canonicalize_existing_prefix(p, ignore_base_dir))
            .collect();
        Self {
            workspace_root,
            manifest_path,
            package_opt: None,
            roots: canonical_roots,
            canonical_ignores,
            bindgen_inputs,
            canonical_bindgen_inputs,
            tsconfig_files,
            local_assets: BTreeSet::new(),
            build_script_packages: BTreeSet::new(),
        }
    }

    fn tracks_outside_local_assets(&self, path: &Path) -> bool {
        if self.bindgen_inputs.contains(path) || self.tsconfig_files.contains(path) {
            return true;
        }
        if !is_watched_file(path) {
            return false;
        }
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.roots
            .iter()
            .any(|(root, canon_root)| path.starts_with(root) || canon.starts_with(canon_root))
    }

    /// Updates the tracked `local_assets` set after a build and merges ONLY newly discovered
    /// external local-asset paths (not already present in `snapshot`) into `snapshot`.
    ///
    /// Existing entries in `snapshot` are intentionally preserved at their pre-build stamps so
    /// edits saved to `.rs`/`.ts`/`.tsx` files while `run_once` was compiling still diff on the
    /// next poll tick and trigger a fresh rebuild.
    fn update_local_assets_and_merge_snapshot(
        &mut self,
        assets: impl IntoIterator<Item = PathBuf>,
        snapshot: &mut Snapshot,
    ) {
        let prev_assets = std::mem::take(&mut self.local_assets);
        let next_assets: BTreeSet<PathBuf> = assets.into_iter().collect();

        for removed in prev_assets.difference(&next_assets) {
            if !self.tracks_outside_local_assets(removed) {
                snapshot.remove(removed);
            }
        }

        for path in &next_assets {
            if snapshot.contains_key(path) {
                continue;
            }
            if let Ok(meta) = fs::metadata(path) {
                if meta.is_file() {
                    snapshot.insert(path.clone(), watched_file_stamp(path, &meta));
                }
            }
        }

        self.local_assets = next_assets;
    }

    fn snapshot(&self) -> Snapshot {
        let mut snapshot = BTreeMap::new();
        for (root, canon_root) in &self.roots {
            scan_dir_iterative(root, canon_root, &self.canonical_ignores, &mut snapshot);
        }
        for path in self
            .bindgen_inputs
            .iter()
            .chain(&self.tsconfig_files)
            .chain(&self.local_assets)
        {
            if let Ok(meta) = fs::metadata(path) {
                if meta.is_file() {
                    snapshot.insert(path.clone(), watched_file_stamp(path, &meta));
                }
            }
        }
        snapshot
    }

    fn has_bindgen_input_change(&self, changed: &[PathBuf]) -> bool {
        changed.iter().any(|path| {
            self.bindgen_inputs.contains(path)
                || self
                    .canonical_bindgen_inputs
                    .contains(&fs::canonicalize(path).unwrap_or_else(|_| path.clone()))
        })
    }
}

/// Locate local `<mires_root>/mires-std/src` when developing against a local Mires checkout
/// (`--mires-root`, `MIRES_ROOT`, or auto-detected sibling source checkout) so editing `mires-std`
/// clears `retained_toolchain` and triggers a sysroot + app rebuild in `cargo mires watch`.
fn resolve_mires_std_src_dir(mires_root_override: Option<&Path>) -> Option<PathBuf> {
    if let Some(root) = mires_root_override {
        let std_src = root.join("mires-std").join("src");
        return std_src.is_dir().then(|| canonicalize_clean(&std_src));
    }
    if let Some(env_root) = env::var_os("MIRES_ROOT").filter(|v| !v.is_empty()) {
        let std_src = PathBuf::from(env_root).join("mires-std").join("src");
        return std_src.is_dir().then(|| canonicalize_clean(&std_src));
    }
    if let Ok(ToolchainSource::SourceCheckout(checkout_root)) =
        toolchain::resolve_toolchain_source(None)
    {
        let std_src = checkout_root.join("mires-std").join("src");
        return std_src.is_dir().then(|| canonicalize_clean(&std_src));
    }
    None
}

struct ReloadOutcome {
    next_snapshot: Snapshot,
    metadata_valid: bool,
}

struct WatchSession {
    ctx: metadata::PackageContext,
    watch_state: WatchState,
    content_guard: WatchContentGuard,
    last_snapshot: Snapshot,
    metadata_valid: bool,
    retained_toolchain: Option<RetainedToolchain>,
    mires_std_src: Option<PathBuf>,
}

impl WatchSession {
    #[cfg(test)]
    fn new(ctx: metadata::PackageContext, mires_std_src: Option<PathBuf>) -> Self {
        Self::new_with_package(ctx, None, mires_std_src)
    }

    fn new_with_package(
        ctx: metadata::PackageContext,
        package_opt: Option<&str>,
        mires_std_src: Option<PathBuf>,
    ) -> Self {
        let watch_state =
            WatchState::from_context_with_std(&ctx, package_opt, mires_std_src.as_deref());
        let last_snapshot = watch_state.snapshot();
        let mut content_guard = WatchContentGuard::default();
        content_guard.seed(&last_snapshot);
        Self {
            ctx,
            watch_state,
            content_guard,
            last_snapshot,
            metadata_valid: true,
            retained_toolchain: None,
            mires_std_src,
        }
    }

    /// Process a detected filesystem snapshot change.
    ///
    /// Returns `Some(changed_paths)` when real content changes exist and metadata is valid so a
    /// rebuild should run, or `None` when only mtime-only rewrites occurred or metadata validation
    /// failed (keeping previous watch roots for recovery and skipping `run_once_warm` until a
    /// subsequent edit makes metadata valid again).
    fn handle_change(
        &mut self,
        current: Snapshot,
        reload_fn: impl FnOnce() -> Result<metadata::PackageContext>,
        err_out: &mut impl std::io::Write,
    ) -> Option<Vec<PathBuf>> {
        let changed = self
            .content_guard
            .filter_real_changes(&mut self.last_snapshot, &current);
        if changed.is_empty() {
            return None;
        }
        let in_mires_std = |path: &Path| {
            self.mires_std_src
                .as_deref()
                .is_some_and(|dir| canonicalize_clean(path).starts_with(dir))
        };
        let mires_std_changed = changed.iter().any(|path| in_mires_std(path));
        let manifest_changed = changed.iter().any(|path| {
            !in_mires_std(path)
                && matches!(
                    path.file_name().and_then(|n| n.to_str()),
                    Some("Cargo.toml" | "Cargo.lock")
                )
        });
        let structure_changed = changed.iter().any(|path| {
            !in_mires_std(path)
                && self.last_snapshot.contains_key(path) != current.contains_key(path)
        });

        if manifest_changed || mires_std_changed {
            self.retained_toolchain = None;
        }

        if !self.metadata_valid || manifest_changed || structure_changed {
            let was_invalid = !self.metadata_valid;
            let outcome = apply_metadata_reload(
                reload_fn(),
                &mut self.ctx,
                &mut self.watch_state,
                self.mires_std_src.as_deref(),
                current,
                err_out,
            );
            self.last_snapshot = outcome.next_snapshot;
            self.metadata_valid = outcome.metadata_valid;
            if !self.metadata_valid {
                return None;
            }
            self.content_guard.seed(&self.last_snapshot);
            if was_invalid {
                self.retained_toolchain = None;
            }
        } else {
            self.last_snapshot = current;
        }

        Some(changed)
    }
}

/// Run an initial build and then poll workspace/crate sources with adaptive backoff (50ms active,
/// 150ms idle), retaining validated `ToolchainInfo` across rebuilds while auto-syncing local
/// bindgen sources and guarding against `build.rs` write loops.
pub fn run(opts: &BuildCliOptions) -> Result<()> {
    let ctx = metadata::load_package_context(opts)?;
    let _validated_plan = BuildPlan::from_context(opts, ctx.clone())?;
    let mires_std_src = resolve_mires_std_src_dir(opts.compile.mires_root.as_deref());
    let mut session =
        WatchSession::new_with_package(ctx, opts.cargo.package.as_deref(), mires_std_src);

    let mut daemon = start_watch_daemon(opts, &session.ctx.target_directory);

    let initial_pre_build = session.last_snapshot.clone();
    let initial_bs_before = snapshot_build_script_markers(
        &session.ctx.target_directory,
        &session.watch_state.build_script_packages,
    );
    if let Some(local_assets) = run_once_warm(opts, &session.ctx, &mut session.retained_toolchain) {
        session
            .watch_state
            .update_local_assets_and_merge_snapshot(local_assets, &mut session.last_snapshot);
    }
    let initial_post_build = session.watch_state.snapshot();
    let initial_bs_after = snapshot_build_script_markers(
        &session.ctx.target_directory,
        &session.watch_state.build_script_packages,
    );
    let initial_bs_evidence =
        BuildScriptEvidence::from_marker_diff(&initial_bs_before, &initial_bs_after);
    for path in session.content_guard.reconcile_after_build(
        None,
        &initial_pre_build,
        &initial_post_build,
        &initial_bs_evidence,
        &mut session.last_snapshot,
    ) {
        let display = path
            .strip_prefix(&session.watch_state.workspace_root)
            .unwrap_or(&path)
            .display();
        eprintln!(
            "warning: `{display}` is modified during builds (e.g. by `build.rs`); baselining post-build snapshot to avoid an infinite watch loop"
        );
    }
    if session.watch_state.bindgen_inputs.is_empty() {
        eprintln!(
            "watching for changes in Rust sources, crate assets, and Cargo manifests (Ctrl-C to stop)..."
        );
    } else {
        eprintln!(
            "watching for changes in Rust sources, crate assets, Cargo manifests, and {} local bindgen source(s) (Ctrl-C to stop)...",
            session.watch_state.bindgen_inputs.len()
        );
    }

    let mut last_activity = Instant::now();
    loop {
        thread::sleep(poll_interval_for_idle(last_activity.elapsed()));
        let current = session.watch_state.snapshot();
        if current == session.last_snapshot {
            continue;
        }

        let mut stderr = std::io::stderr();
        let Some(changed) = session.handle_change(
            current,
            || metadata::load_package_context(opts),
            &mut stderr,
        ) else {
            continue;
        };
        last_activity = Instant::now();

        let bindgen_changed = session.watch_state.has_bindgen_input_change(&changed);

        if let Some(first) = changed.first() {
            let display = first
                .strip_prefix(&session.watch_state.workspace_root)
                .unwrap_or(first)
                .display();
            let action = if bindgen_changed {
                "syncing bindgen and rebuilding"
            } else {
                "rebuilding"
            };
            if changed.len() == 1 {
                eprintln!("\nchange detected in {display}; {action}...");
            } else {
                eprintln!(
                    "\nchange detected in {display} (+{} more); {action}...",
                    changed.len() - 1
                );
            }
        } else {
            eprintln!("\nchange detected; rebuilding...");
        }

        if bindgen_changed {
            let sync_opts = BindgenCliOptions {
                sync: true,
                manifest_path: Some(session.watch_state.manifest_path.clone()),
                package: opts.cargo.package.clone(),
                ..BindgenCliOptions::default()
            };
            if let Err(err) = bindgen::run_bindgen(&sync_opts) {
                eprintln!("error: {err}");
                continue;
            }
            // Refresh snapshot after `--sync` rewrites generated `.rs` bindings so we don't
            // trigger a redundant second rebuild on the next poll tick.
            session.last_snapshot = session.watch_state.snapshot();
            session.content_guard.seed(&session.last_snapshot);
        }

        if let Some(guard) = daemon.as_mut() {
            guard.restart_if_exited(opts.compile.verbose);
        }
        let pre_build = session.last_snapshot.clone();
        let bs_before = snapshot_build_script_markers(
            &session.ctx.target_directory,
            &session.watch_state.build_script_packages,
        );
        if let Some(local_assets) =
            run_once_warm(opts, &session.ctx, &mut session.retained_toolchain)
        {
            session
                .watch_state
                .update_local_assets_and_merge_snapshot(local_assets, &mut session.last_snapshot);
        }
        let post_build = session.watch_state.snapshot();
        let bs_after = snapshot_build_script_markers(
            &session.ctx.target_directory,
            &session.watch_state.build_script_packages,
        );
        let bs_evidence = BuildScriptEvidence::from_marker_diff(&bs_before, &bs_after);
        let loop_files = session.content_guard.reconcile_after_build(
            Some(&changed),
            &pre_build,
            &post_build,
            &bs_evidence,
            &mut session.last_snapshot,
        );
        for path in loop_files {
            let display = path
                .strip_prefix(&session.watch_state.workspace_root)
                .unwrap_or(&path)
                .display();
            eprintln!(
                "warning: `{display}` is modified during builds (e.g. by `build.rs`); baselining post-build snapshot to avoid an infinite watch loop"
            );
        }
    }
}

/// Apply a metadata reload result in `cargo mires watch`, unconditionally writing reload errors
/// to `err_out` (never gated on `--verbose`) while keeping previous watch roots intact.
fn apply_metadata_reload(
    reload_result: Result<metadata::PackageContext>,
    ctx: &mut metadata::PackageContext,
    watch_state: &mut WatchState,
    mires_std_src: Option<&Path>,
    current_snapshot: Snapshot,
    err_out: &mut impl std::io::Write,
) -> ReloadOutcome {
    match reload_result {
        Ok(reloaded) => {
            let prev_local_assets = std::mem::take(&mut watch_state.local_assets);
            let package_opt = watch_state.package_opt.clone();
            *watch_state =
                WatchState::from_context_with_std(&reloaded, package_opt.as_deref(), mires_std_src);
            watch_state.local_assets = prev_local_assets;
            *ctx = reloaded;
            ReloadOutcome {
                next_snapshot: watch_state.snapshot(),
                metadata_valid: true,
            }
        }
        Err(err) => {
            if writeln!(
                err_out,
                "cargo-mires (watch): keeping previous watch roots after metadata reload error: {err}"
            )
            .is_err()
            {
                // Best-effort diagnostic output; keep watching even if stderr is closed.
            }
            ReloadOutcome {
                next_snapshot: current_snapshot,
                metadata_valid: false,
            }
        }
    }
}

/// Computes the Unix domain socket path for a watch-managed `mires-link --daemon`.
///
/// Prefers `<target_directory>/mires-daemon-<pid>.sock`, falling back to a short deterministic
/// path under the OS temp directory when the target path would exceed Unix `SUN_LEN` limits.
#[must_use]
pub fn daemon_socket_path(target_directory: &Path, pid: u32) -> PathBuf {
    let candidate = target_directory.join(format!("mires-daemon-{pid}.sock"));
    if candidate.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN {
        return candidate;
    }
    let digest = Sha256::digest(target_directory.to_string_lossy().as_bytes());
    let short_hash = format!(
        "{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    );
    let short_name = format!("mires-d-{pid}-{short_hash}.sock");
    let temp_candidate = env::temp_dir().join(&short_name);
    if temp_candidate.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN {
        temp_candidate
    } else {
        #[cfg(unix)]
        {
            PathBuf::from("/tmp").join(short_name)
        }
        #[cfg(not(unix))]
        {
            temp_candidate
        }
    }
}

fn start_watch_daemon(opts: &BuildCliOptions, target_directory: &Path) -> Option<DaemonGuard> {
    if is_daemon_disabled() {
        return None;
    }
    if env::var_os(ENV_DAEMON_SOCK).is_some_and(|v| !v.is_empty()) {
        return None;
    }
    if !cfg!(unix) {
        return None;
    }
    let mires_link = match link::resolve_mires_link_bin(
        opts.compile.mires_root.as_deref(),
        opts.compile.verbose,
    ) {
        Ok(path) => path,
        Err(err) => {
            if opts.compile.verbose {
                eprintln!(
                    "cargo-mires (watch): continuing without linker daemon (could not locate mires-link: {err})"
                );
            }
            return None;
        }
    };
    let sock_path = daemon_socket_path(target_directory, std::process::id());
    match DaemonGuard::start(&mires_link, sock_path, opts.compile.verbose) {
        Some(guard) => {
            if opts.compile.verbose {
                eprintln!(
                    "cargo-mires (watch): persistent linker daemon active at {}",
                    guard.socket_path().display()
                );
            }
            Some(guard)
        }
        None => {
            if opts.compile.verbose {
                eprintln!(
                    "cargo-mires (watch): linker daemon failed to start; falling back to per-build linking"
                );
            }
            None
        }
    }
}

/// RAII guard owning a background `mires-link --daemon` process and its `MIRES_DAEMON_SOCK` export.
///
/// Dropping the guard restores `MIRES_DAEMON_SOCK`, requests graceful daemon shutdown (falling
/// back to terminating and reaping the child), and removes any leftover socket file.
pub struct DaemonGuard {
    #[cfg(unix)]
    mires_link: PathBuf,
    #[cfg(unix)]
    child: Option<std::process::Child>,
    socket_path: PathBuf,
    prev_env: Option<OsString>,
    env_installed: bool,
}

impl DaemonGuard {
    /// Returns the socket path managed by this guard.
    #[must_use]
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Spawns `mires-link --daemon --socket <socket_path>`, waits up to 2s for `Ping` readiness,
    /// and sets `MIRES_DAEMON_SOCK` for child `cargo` builds spawned in this single-threaded watch
    /// loop. Returns `None` cleanly on failure or on non-Unix platforms.
    #[cfg(unix)]
    pub fn start(mires_link: &Path, socket_path: PathBuf, verbose: bool) -> Option<Self> {
        let child = spawn_and_wait_daemon(mires_link, &socket_path, verbose)?;
        let prev_env = env::var_os(ENV_DAEMON_SOCK);
        env::set_var(ENV_DAEMON_SOCK, &socket_path);
        Some(Self {
            mires_link: mires_link.to_path_buf(),
            child: Some(child),
            socket_path,
            prev_env,
            env_installed: true,
        })
    }

    #[cfg(not(unix))]
    pub fn start(_mires_link: &Path, _socket_path: PathBuf, _verbose: bool) -> Option<Self> {
        None
    }

    /// Restarts the daemon if it exited unexpectedly between watch rebuilds.
    #[cfg(unix)]
    pub fn restart_if_exited(&mut self, verbose: bool) {
        let exited = match self.child.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(Some(_))),
            None => true,
        };
        if !exited {
            return;
        }
        self.child = spawn_and_wait_daemon(&self.mires_link, &self.socket_path, verbose);
        if self.child.is_none() && verbose {
            eprintln!(
                "cargo-mires (watch): linker daemon restart failed; falling back to per-build linking"
            );
        }
    }

    #[cfg(not(unix))]
    pub fn restart_if_exited(&mut self, _verbose: bool) {}
}

impl Drop for DaemonGuard {
    fn drop(&mut self) {
        if self.env_installed {
            match self.prev_env.take() {
                Some(prev) => env::set_var(ENV_DAEMON_SOCK, prev),
                None => env::remove_var(ENV_DAEMON_SOCK),
            }
            self.env_installed = false;
        }
        #[cfg(unix)]
        {
            send_daemon_shutdown(&self.socket_path);
            if let Some(mut child) = self.child.take() {
                let deadline = std::time::Instant::now() + DAEMON_SHUTDOWN_WAIT;
                let mut reaped = false;
                while std::time::Instant::now() < deadline {
                    match child.try_wait() {
                        Ok(Some(_)) => {
                            reaped = true;
                            break;
                        }
                        Ok(None) => thread::sleep(DAEMON_POLL_STEP),
                        Err(_) => break,
                    }
                }
                if !reaped {
                    if child.kill().is_err() {
                        // Child may have exited concurrently right before kill.
                    }
                    if child.wait().is_err() {
                        // Best-effort wait to avoid leaving a zombie process.
                    }
                }
            }
        }
        if self.socket_path.exists() && fs::remove_file(&self.socket_path).is_err() {
            // Best-effort removal if the daemon already unlinked the socket on exit.
        }
    }
}

#[cfg(unix)]
fn spawn_and_wait_daemon(
    mires_link: &Path,
    socket_path: &Path,
    verbose: bool,
) -> Option<std::process::Child> {
    use std::process::{Command, Stdio};
    use std::time::Instant;

    if let Some(parent) = socket_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        if fs::create_dir_all(parent).is_err() {
            return None;
        }
    }
    let mut cmd = Command::new(mires_link);
    cmd.arg("--daemon")
        .arg("--socket")
        .arg(socket_path)
        .arg("--watch-parent-stdin")
        .env_remove(ENV_DAEMON_SOCK)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) => {
            if verbose {
                eprintln!(
                    "cargo-mires (watch): failed to spawn `{}`: {err}",
                    mires_link.display()
                );
            }
            return None;
        }
    };

    let deadline = Instant::now() + DAEMON_READY_TIMEOUT;
    while Instant::now() < deadline {
        if let Ok(Some(_status)) = child.try_wait() {
            return None;
        }
        if probe_daemon_ping(socket_path) {
            return Some(child);
        }
        thread::sleep(DAEMON_POLL_STEP);
    }

    send_daemon_shutdown(socket_path);
    if child.kill().is_err() {
        // Child may already have exited while timing out.
    }
    if child.wait().is_err() {
        // Best-effort reap after failed readiness probe.
    }
    if socket_path.exists() && fs::remove_file(socket_path).is_err() {
        // Best-effort cleanup of unready socket file.
    }
    None
}

fn run_once_warm(
    opts: &BuildCliOptions,
    ctx: &metadata::PackageContext,
    retained_toolchain: &mut Option<RetainedToolchain>,
) -> Option<Vec<PathBuf>> {
    let started = Instant::now();
    let plan = match BuildPlan::from_context(opts, ctx.clone()) {
        Ok(plan) => plan,
        Err(err) => {
            eprintln!("error: {err}");
            return None;
        }
    };
    let toolchain = match retained_toolchain.as_ref().filter(|tc| tc.matches(ctx)) {
        Some(cached) => cached.info.clone(),
        None => match build_cmd::ensure_toolchain_for_plan(&plan) {
            Ok(fresh) => {
                *retained_toolchain = RetainedToolchain::capture(ctx, fresh.clone());
                fresh
            }
            Err(err) => {
                eprintln!("error: {err}");
                return None;
            }
        },
    };
    match build_cmd::run_build_with_plan(plan, toolchain, started) {
        Ok(local_assets) => Some(local_assets),
        Err(err) => {
            eprintln!("error: {err}");
            None
        }
    }
}

fn watched_roots(
    workspace_root: &Path,
    manifest_dir: &Path,
    dep_files: &[PathBuf],
) -> Vec<PathBuf> {
    let mut roots = vec![workspace_root.to_path_buf()];
    if !manifest_dir.starts_with(workspace_root) && !roots.iter().any(|r| r == manifest_dir) {
        roots.push(manifest_dir.to_path_buf());
    }
    for dep in dep_files {
        if dep.file_name().and_then(|n| n.to_str()) != Some("Cargo.toml") {
            continue;
        }
        let Some(parent) = dep.parent() else {
            continue;
        };
        if !roots.iter().any(|existing| parent.starts_with(existing)) {
            roots.push(parent.to_path_buf());
        }
    }
    roots
}

/// Iteratively scan `roots` for Rust sources, crate assets, and Cargo manifests, skipping build/VCS dirs.
#[cfg(test)]
pub fn snapshot_files(roots: &[PathBuf], ignore_dirs: &[PathBuf]) -> Snapshot {
    let ws = roots.first().cloned().unwrap_or_default();
    let state = WatchState::new(
        ws.clone(),
        ws.join("Cargo.toml"),
        roots,
        ignore_dirs,
        BTreeSet::new(),
    );
    state.snapshot()
}

fn scan_dir_iterative(
    root: &Path,
    canon_root: &Path,
    canon_ignores: &[PathBuf],
    snapshot: &mut Snapshot,
) {
    if is_ignored_dir(root, canon_root, canon_ignores) {
        return;
    }
    let mut stack = vec![(root.to_path_buf(), canon_root.to_path_buf())];
    while let Some((dir, canon_dir)) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let name = entry.file_name();
            let path = dir.join(&name);
            if file_type.is_dir() {
                let canon_child = canon_dir.join(&name);
                if !is_ignored_dir(&path, &canon_child, canon_ignores) {
                    stack.push((path, canon_child));
                }
            } else if file_type.is_file() && is_watched_file(&path) {
                if let Ok(meta) = entry.metadata() {
                    let stamp = watched_file_stamp(&path, &meta);
                    snapshot.insert(path, stamp);
                }
            }
        }
    }
}

fn is_ignored_dir(dir: &Path, canon_dir: &Path, canon_ignores: &[PathBuf]) -> bool {
    if let Some(name) = dir.file_name().and_then(|n| n.to_str()) {
        if SKIP_DIRS.contains(&name) {
            return true;
        }
    }
    canon_ignores
        .iter()
        .any(|ignored| canon_dir == ignored || canon_dir.starts_with(ignored))
}

const WATCHED_ASSET_EXTS: &[&str] = &[
    "js", "mjs", "cjs", "jsx", "ts", "tsx", "mts", "cts", "css", "html", "htm", "svg", "json",
    "txt", "toml", "sql", "wgsl", "glsl", "xml", "yml", "yaml", "csv",
];

fn is_watched_file(path: &Path) -> bool {
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if matches!(
        file_name,
        "Cargo.toml" | "Cargo.lock" | "tsconfig.json" | "tsconfig.app.json"
    ) {
        return true;
    }
    if file_name == "mires-env.d.ts"
        || file_name.ends_with(".d.ts")
        || file_name.ends_with(".d.mts")
        || file_name.ends_with(".d.cts")
    {
        return false;
    }
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    if ext == "rs" {
        return true;
    }
    let in_asset_tree = path.components().any(|comp| {
        matches!(
            comp.as_os_str().to_str(),
            Some("src" | "assets" | "static" | "templates")
        )
    });
    in_asset_tree && WATCHED_ASSET_EXTS.contains(&ext)
}

/// Return sorted paths that were added, modified, or removed between two snapshots.
pub fn diff_snapshots(before: &Snapshot, after: &Snapshot) -> Vec<PathBuf> {
    let mut changed = Vec::new();
    for (path, stamp) in after {
        if before.get(path) != Some(stamp) {
            changed.push(path.clone());
        }
    }
    for path in before.keys() {
        if !after.contains_key(path) {
            changed.push(path.clone());
        }
    }
    changed.sort();
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::UNIX_EPOCH;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "cargo-mires-watch-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn snapshot_tracks_rs_and_cargo_toml_and_skips_ignored_dirs() {
        let root = unique_temp_dir("scan");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("target")).unwrap();
        fs::create_dir_all(root.join("node_modules")).unwrap();
        fs::create_dir_all(root.join("dist")).unwrap();

        let cargo_toml = root.join("Cargo.toml");
        let cargo_lock = root.join("Cargo.lock");
        let lib_rs = root.join("src").join("lib.rs");
        let helper_js = root.join("src").join("helper.js");
        let shim_dts = root.join("src").join("mires-env.d.ts");
        let readme = root.join("README.md");
        let target_rs = root.join("target").join("generated.rs");
        let dist_rs = root.join("dist").join("out.rs");

        fs::write(&cargo_toml, "[package]\nname = \"demo\"\n").unwrap();
        fs::write(&cargo_lock, "# lockfile\n").unwrap();
        fs::write(&lib_rs, "pub fn hi() {}\n").unwrap();
        fs::write(&helper_js, "export const x = 1;\n").unwrap();
        fs::write(&shim_dts, "// generated\n").unwrap();
        fs::write(&readme, "# ignore me\n").unwrap();
        fs::write(&target_rs, "fn skip() {}\n").unwrap();
        fs::write(&dist_rs, "fn skip_dist() {}\n").unwrap();

        let snap = snapshot_files(std::slice::from_ref(&root), &[root.join("dist")]);
        assert!(snap.contains_key(&cargo_toml));
        assert!(snap.contains_key(&cargo_lock));
        assert!(snap.contains_key(&lib_rs));
        assert!(snap.contains_key(&helper_js));
        assert!(!snap.contains_key(&shim_dts));
        assert!(!snap.contains_key(&readme));
        assert!(!snap.contains_key(&target_rs));
        assert!(!snap.contains_key(&dist_rs));

        // Modify a tracked file and add a new one
        let extra_rs = root.join("src").join("extra.rs");
        fs::write(&lib_rs, "pub fn hi() -> i32 { 42 }\n").unwrap();
        fs::write(&extra_rs, "pub fn extra() {}\n").unwrap();

        let snap2 = snapshot_files(std::slice::from_ref(&root), &[root.join("dist")]);
        let changed = diff_snapshots(&snap, &snap2);
        assert!(changed.contains(&lib_rs));
        assert!(changed.contains(&extra_rs));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn watched_roots_includes_external_path_dependencies() {
        let ws = PathBuf::from("proj").join("ws");
        let member = ws.join("crates").join("app");
        let external = PathBuf::from("proj").join("shared").join("Cargo.toml");
        let internal = ws.join("crates").join("core").join("Cargo.toml");
        let roots = watched_roots(&ws, &member, &[external, internal]);
        assert_eq!(roots, vec![ws, PathBuf::from("proj").join("shared")]);
    }

    #[test]
    fn adaptive_poll_interval_uses_50ms_active_and_150ms_idle() {
        assert_eq!(
            poll_interval_for_idle(Duration::from_millis(0)),
            Duration::from_millis(50)
        );
        assert_eq!(
            poll_interval_for_idle(Duration::from_secs(4)),
            Duration::from_millis(50)
        );
        assert_eq!(
            poll_interval_for_idle(Duration::from_secs(5)),
            Duration::from_millis(150)
        );
        assert_eq!(
            poll_interval_for_idle(Duration::from_secs(60)),
            Duration::from_millis(150)
        );
    }

    #[test]
    fn retained_toolchain_reuses_unchanged_binaries_and_invalidates_on_edit_or_config_change() {
        use crate::cli::{
            DiscoverChunks, EcmaTarget, MessageFormat, OutputFormat, RuntimeDelivery,
        };
        use crate::metadata::{
            BuildMode, ChunkPlan, PackageContext, PackageInfo, ResolvedBuildConfig, SelectedTarget,
        };
        use crate::sysroot::TargetSpec;

        let root = unique_temp_dir("retained-tc");
        let dylib = root.join("librustc_codegen_mires.dylib");
        let linker = root.join("mires-link");
        fs::write(&dylib, b"dylib-v1").unwrap();
        fs::write(&linker, b"linker-v1").unwrap();

        let mut ctx = PackageContext {
            workspace_root: root.clone(),
            target_directory: root.join("target"),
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
                manifest_path: root.join("Cargo.toml"),
                manifest_dir: root.clone(),
                has_build_script: false,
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
                out_dir: root.join("dist"),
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
            dep_files: Vec::new(),
            workspace_package_dirs: Vec::new(),
        };

        let info = ToolchainInfo {
            channel: "nightly".to_owned(),
            dylib_path: dylib,
            dylib_sha256: mires_config::sha256_bytes(b"dylib-v1"),
            mires_link_path: linker.clone(),
            mires_link_sha256: mires_config::sha256_bytes(b"linker-v1"),
            sysroot_dir: root.join("sysroot"),
            target: TargetSpec::Builtin {
                name: "wasm32-unknown-unknown".to_owned(),
            },
        };

        let retained = RetainedToolchain::capture(&ctx, info).expect("capture retained toolchain");
        assert!(retained.matches(&ctx));

        // Changing panic mode invalidates retained toolchain.
        ctx.config.panic = PanicMode::Unwind;
        assert!(!retained.matches(&ctx));
        ctx.config.panic = PanicMode::Abort;
        assert!(retained.matches(&ctx));

        // Rebuilding mires-link invalidates retained toolchain immediately.
        fs::write(&linker, b"linker-v2-rebuilt").unwrap();
        assert!(!retained.matches(&ctx));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn daemon_socket_path_uses_target_dir_and_bounds_long_paths() {
        let short_target = PathBuf::from("proj").join("target");
        let short_sock = daemon_socket_path(&short_target, 4242);
        assert_eq!(short_sock, short_target.join("mires-daemon-4242.sock"));

        let mut deep = PathBuf::from("a");
        for i in 0..20 {
            deep = deep.join(format!("nested_segment_{i}"));
        }
        let deep_sock = daemon_socket_path(&deep, 4242);
        assert_eq!(deep_sock, daemon_socket_path(&deep, 4242));
        assert!(
            deep_sock.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN,
            "fallback socket path too long ({} bytes): {}",
            deep_sock.as_os_str().len(),
            deep_sock.display()
        );
        assert_eq!(deep_sock.extension().and_then(|e| e.to_str()), Some("sock"));
    }

    #[cfg(unix)]
    #[test]
    fn daemon_guard_probe_and_drop_cleanup_over_unix_socket() {
        use std::io::{Read, Write};
        use std::os::unix::net::UnixListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        use crate::daemon_client::{
            DAEMON_PROTOCOL_VERSION, DAEMON_RESP_PONG_TAG, PING_FRAME, SHUTDOWN_FRAME,
        };

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let sock_name = format!(
            "mires-watch-test-{}-{}.sock",
            std::process::id(),
            nanos % 100_000
        );
        let sock_path = {
            let candidate = env::temp_dir().join(&sock_name);
            if candidate.as_os_str().len() <= MAX_UNIX_SOCK_PATH_LEN {
                candidate
            } else {
                PathBuf::from("/tmp").join(sock_name)
            }
        };
        if sock_path.exists() {
            fs::remove_file(&sock_path).expect("remove stale test socket");
        }

        let listener = UnixListener::bind(&sock_path).expect("bind mock daemon socket");
        let saw_shutdown = Arc::new(AtomicBool::new(false));
        let saw_shutdown_bg = Arc::clone(&saw_shutdown);

        let server = thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut frame = [0u8; 6];
                if stream.read_exact(&mut frame).is_err() {
                    continue;
                }
                if frame == PING_FRAME {
                    // Minimal valid Pong response (`version=2`, `WireDaemonResponse::Pong { 0, 0, 0 }`).
                    let pong_payload = [DAEMON_PROTOCOL_VERSION, DAEMON_RESP_PONG_TAG, 0, 0, 0];
                    let len = (pong_payload.len() as u32).to_le_bytes();
                    stream.write_all(&len).expect("write pong len");
                    stream.write_all(&pong_payload).expect("write pong payload");
                    stream.flush().expect("flush pong");
                } else if frame == SHUTDOWN_FRAME {
                    saw_shutdown_bg.store(true, Ordering::SeqCst);
                    let reply = [DAEMON_PROTOCOL_VERSION, 1];
                    let len = (reply.len() as u32).to_le_bytes();
                    if stream.write_all(&len).is_ok()
                        && stream.write_all(&reply).is_ok()
                        && stream.flush().is_err()
                    {
                        // Client may close right after reading shutdown ack.
                    }
                    break;
                }
            }
        });

        assert!(
            probe_daemon_ping(&sock_path),
            "expected Ping probe to succeed"
        );

        let prev_env = env::var_os(ENV_DAEMON_SOCK);
        env::set_var(ENV_DAEMON_SOCK, &sock_path);
        {
            let guard = DaemonGuard {
                mires_link: PathBuf::new(),
                child: None,
                socket_path: sock_path.clone(),
                prev_env: prev_env.clone(),
                env_installed: true,
            };
            assert_eq!(guard.socket_path(), sock_path.as_path());
            assert_eq!(
                env::var_os(ENV_DAEMON_SOCK).as_deref(),
                Some(sock_path.as_os_str())
            );
        }

        server.join().expect("mock daemon thread panicked");
        assert!(
            saw_shutdown.load(Ordering::SeqCst),
            "DaemonGuard::drop should send Shutdown frame"
        );
        assert!(
            !sock_path.exists(),
            "DaemonGuard::drop should remove socket file"
        );
        assert_eq!(
            env::var_os(ENV_DAEMON_SOCK),
            prev_env,
            "DaemonGuard::drop should restore previous MIRES_DAEMON_SOCK"
        );
    }

    #[test]
    fn watch_state_tracks_local_bindgen_sources_and_ignores_node_modules() {
        let root = unique_temp_dir("bindgen-watch");
        let src_dir = root.join("src");
        let web_dir = root.join("web");
        let nm_pkg = web_dir.join("node_modules").join("dep-lib");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        fs::create_dir_all(web_dir.join("src")).expect("mkdir web/src");
        fs::create_dir_all(&nm_pkg).expect("mkdir nm");

        let bridge_tsx = web_dir.join("src").join("bridge.tsx");
        fs::write(
            &bridge_tsx,
            "export function ping(): number { return 1; }\n",
        )
        .expect("write bridge.tsx");
        fs::write(
            nm_pkg.join("package.json"),
            r#"{"name": "dep-lib", "types": "index.d.ts"}"#,
        )
        .expect("write dep pkg");
        fs::write(
            nm_pkg.join("index.d.ts"),
            "export declare function dep(): void;\n",
        )
        .expect("write dep dts");
        fs::write(src_dir.join("lib.rs"), "pub fn init() {}\n").expect("write lib.rs");

        let manifest = root.join("Cargo.toml");
        fs::write(
            &manifest,
            r#"[package]
name = "watch-bindgen-demo"
version = "0.1.0"
edition = "2021"

[package.metadata.mires]
js-dir = "web"

[package.metadata.mires.bindgen."src/bridge.rs"]
package = "src/bridge.tsx"

[package.metadata.mires.bindgen."src/dep.rs"]
package = "dep-lib"
"#,
        )
        .expect("write Cargo.toml");

        let inputs = bindgen::resolve_local_bindgen_inputs(&manifest, None, Some(&root));
        assert_eq!(
            inputs.len(),
            1,
            "expected only local bridge.tsx: {inputs:?}"
        );
        let tracked_bridge = inputs.iter().next().expect("tracked bridge").clone();
        assert_eq!(
            fs::canonicalize(&tracked_bridge).expect("canon tracked"),
            fs::canonicalize(&bridge_tsx).expect("canon bridge")
        );

        let state = WatchState::new(
            root.clone(),
            manifest,
            std::slice::from_ref(&root),
            &[],
            inputs,
        );
        let snap1 = state.snapshot();
        assert!(
            snap1.contains_key(&tracked_bridge),
            "snapshot must include local bindgen input"
        );

        // Editing the local `.tsx` bridge file is detected and classified as a bindgen input change.
        fs::write(
            &bridge_tsx,
            "export function ping(): number { return 42; }\n",
        )
        .expect("update bridge.tsx");
        let snap2 = state.snapshot();
        let changed = diff_snapshots(&snap1, &snap2);
        assert!(
            state.has_bindgen_input_change(&changed),
            "expected bindgen input change for {changed:?}"
        );

        // Editing a Rust file alone must NOT classify as a bindgen input change.
        let lib_rs = src_dir.join("lib.rs");
        fs::write(&lib_rs, "pub fn init() -> i32 { 2 }\n").expect("update lib.rs");
        let snap3 = state.snapshot();
        let changed_rs = diff_snapshots(&snap2, &snap3);
        assert!(
            !state.has_bindgen_input_change(&changed_rs),
            "Rust-only edit must not trigger bindgen --sync: {changed_rs:?}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn watch_tracks_ts_tsx_jsx_tsconfig_and_published_local_assets() {
        let root = unique_temp_dir("ts-tsx-local-assets");
        let crate_dir = root.join("crate");
        let src_dir = crate_dir.join("src");
        let web_dir = root.join("web");
        let components_dir = web_dir.join("components");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        fs::create_dir_all(&components_dir).expect("mkdir web/components");

        let f_ts = src_dir.join("util.ts");
        let f_tsx = src_dir.join("Button.tsx");
        let f_mts = src_dir.join("mod.mts");
        let f_cts = src_dir.join("cjs.cts");
        let f_jsx = src_dir.join("Legacy.jsx");
        let f_dts = src_dir.join("types.d.ts");
        let f_dmts = src_dir.join("types.d.mts");
        let f_dcts = src_dir.join("types.d.cts");
        let crate_tsconfig = crate_dir.join("tsconfig.json");
        let web_tsconfig_app = web_dir.join("tsconfig.app.json");
        let external_helper = components_dir.join("Card.tsx");

        for p in [
            &f_ts,
            &f_tsx,
            &f_mts,
            &f_cts,
            &f_jsx,
            &f_dts,
            &f_dmts,
            &f_dcts,
            &crate_tsconfig,
            &web_tsconfig_app,
            &external_helper,
        ] {
            fs::write(p, "// v1\n").expect("write watched file");
        }

        let tsconfig_files = BTreeSet::from([
            crate_tsconfig.clone(),
            crate_dir.join("tsconfig.app.json"),
            web_dir.join("tsconfig.json"),
            web_tsconfig_app.clone(),
        ]);
        let mut state = WatchState::new_with_extras(
            crate_dir.clone(),
            crate_dir.join("Cargo.toml"),
            std::slice::from_ref(&crate_dir),
            &[],
            BTreeSet::new(),
            tsconfig_files,
        );
        let mut snap1 = state.snapshot();
        state.update_local_assets_and_merge_snapshot(vec![external_helper.clone()], &mut snap1);
        for tracked in [
            &f_ts,
            &f_tsx,
            &f_mts,
            &f_cts,
            &f_jsx,
            &crate_tsconfig,
            &web_tsconfig_app,
            &external_helper,
        ] {
            assert!(
                snap1.contains_key(tracked),
                "expected `{}` to be watched in snapshot",
                tracked.display()
            );
        }
        for ignored in [&f_dts, &f_dmts, &f_dcts] {
            assert!(
                !snap1.contains_key(ignored),
                "declaration file `{}` must remain ignored",
                ignored.display()
            );
        }

        // Edits to `.tsx`, `tsconfig.app.json`, and external `local_assets` helper trigger diffs.
        fs::write(&f_tsx, "// v2 updated tsx\n").unwrap();
        fs::write(&web_tsconfig_app, "{\"compilerOptions\":{}}\n").unwrap();
        fs::write(&external_helper, "// v2 updated external helper\n").unwrap();
        let snap2 = state.snapshot();
        let changed = diff_snapshots(&snap1, &snap2);
        assert!(changed.contains(&f_tsx), "{changed:?}");
        assert!(changed.contains(&web_tsconfig_app), "{changed:?}");
        assert!(changed.contains(&external_helper), "{changed:?}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn watch_preserves_mid_build_edits_when_merging_local_assets() {
        let root = unique_temp_dir("mid-build-edit");
        let crate_dir = root.join("crate");
        let src_dir = crate_dir.join("src");
        let web_dir = root.join("web");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        fs::create_dir_all(&web_dir).expect("mkdir web");

        let lib_rs = src_dir.join("lib.rs");
        let helper_ts = src_dir.join("helper.ts");
        let external_tsx = web_dir.join("Widget.tsx");
        fs::write(&lib_rs, "pub fn count() -> i32 { 1 }\n").unwrap();
        fs::write(&helper_ts, "export const x = 1;\n").unwrap();
        fs::write(&external_tsx, "export const Widget = () => null;\n").unwrap();

        let mut state = WatchState::new(
            crate_dir.clone(),
            crate_dir.join("Cargo.toml"),
            std::slice::from_ref(&crate_dir),
            &[],
            BTreeSet::new(),
        );

        // Snapshot taken BEFORE `run_once` starts compiling.
        let mut last_snapshot = state.snapshot();

        // Simulate user saving edits to `src/lib.rs` and `src/helper.ts` WHILE `run_once` compiles.
        fs::write(&lib_rs, "pub fn count() -> i32 { 42 }\n").unwrap();
        fs::write(&helper_ts, "export const x = 222;\n").unwrap();

        // `run_once` finishes and reports both an in-crate asset and a newly discovered external asset.
        state.update_local_assets_and_merge_snapshot(
            vec![helper_ts.clone(), external_tsx.clone()],
            &mut last_snapshot,
        );

        // On the very next poll tick, `current` MUST differ from `last_snapshot` on the mid-build
        // edits (`lib.rs`, `helper.ts`) while NOT spuriously firing for newly merged `external_tsx`.
        let current = state.snapshot();
        let changed = diff_snapshots(&last_snapshot, &current);
        assert!(
            changed.contains(&lib_rs),
            "mid-build edit to lib.rs must trigger rebuild: {changed:?}"
        );
        assert!(
            changed.contains(&helper_ts),
            "mid-build edit to helper.ts must trigger rebuild: {changed:?}"
        );
        assert!(
            !changed.contains(&external_tsx),
            "newly discovered external local asset must be baselined without spurious diff: {changed:?}"
        );

        // Subsequent edit to the newly tracked `external_tsx` MUST trigger a rebuild.
        fs::write(&external_tsx, "export const Widget = () => 'v2';\n").unwrap();
        let after_ext = state.snapshot();
        let changed_ext = diff_snapshots(&current, &after_ext);
        assert!(
            changed_ext.contains(&external_tsx),
            "edit to external local asset must trigger rebuild: {changed_ext:?}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn watch_ignores_nonexistent_relative_out_dir_and_breaks_build_rs_write_loops() {
        let root = unique_temp_dir("rel-out-and-build-rs");
        let src_dir = root.join("src");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        let lib_rs = src_dir.join("lib.rs");
        let gen_rs = src_dir.join("generated_by_build_rs.rs");
        fs::write(&lib_rs, "pub fn hi() -> i32 { 1 }\n").unwrap();

        // 1. Non-existent relative `--out-dir src/generated` resolved against `root` MUST be
        //    ignored once the build creates `src/generated/demo.mjs`.
        let state = WatchState::new_with_extras_and_base(
            root.clone(),
            root.join("Cargo.toml"),
            std::slice::from_ref(&root),
            &[PathBuf::from("src").join("generated")],
            BTreeSet::new(),
            BTreeSet::new(),
            Some(&root),
        );
        let snap_before_out = state.snapshot();
        assert!(snap_before_out.contains_key(&lib_rs));

        let out_dir = src_dir.join("generated");
        fs::create_dir_all(&out_dir).unwrap();
        fs::write(
            out_dir.join("demo.mjs"),
            "export function hi() { return 1; }\n",
        )
        .unwrap();
        let snap_after_out = state.snapshot();
        assert_eq!(
            snap_before_out, snap_after_out,
            "files created inside non-existent relative --out-dir src/generated must be ignored"
        );

        // 2. Idempotent `build.rs` rewrite (same content, newer mtime) produces zero rebuild diff.
        fs::write(&gen_rs, "pub const REV: u32 = 1;\n").unwrap();
        let mut guard = WatchContentGuard::default();
        let mut last = state.snapshot();
        guard.seed(&last);
        let pre = last.clone();
        // Rewrite identical bytes with a distinct synthetic stamp via `reconcile_after_build`.
        fs::write(&gen_rs, "pub const REV: u32 = 1;\n").unwrap();
        let mut post = state.snapshot();
        if let Some(stamp) = post.get_mut(&gen_rs) {
            stamp.modified = Some(
                stamp
                    .modified
                    .unwrap_or(UNIX_EPOCH)
                    .checked_add(Duration::from_secs(5))
                    .unwrap(),
            );
        }
        guard.reconcile_after_build(None, &pre, &post, &BuildScriptEvidence::none(), &mut last);
        assert!(
            guard.filter_real_changes(&mut last, &post).is_empty(),
            "idempotent same-content build.rs rewrite must not trigger rebuild"
        );

        // 3. Non-idempotent `build.rs` writing changing content (e.g. timestamp) into `src/`
        //    breaks the loop after detecting self-triggered writes while still honoring genuine
        //    mid-build user edits to `src/lib.rs`!
        let set_mtime = |path: &Path, secs: u64| {
            let file = fs::File::options().write(true).open(path).unwrap();
            file.set_modified(UNIX_EPOCH + Duration::from_secs(secs))
                .unwrap();
        };
        let pre_b1 = last.clone();
        fs::write(&gen_rs, "pub const BUILD_TS: u64 = 1001;\n").unwrap();
        set_mtime(&gen_rs, 1_700_000_010);
        let post_b1 = state.snapshot();
        guard.reconcile_after_build(
            None,
            &pre_b1,
            &post_b1,
            &BuildScriptEvidence::ran_at(UNIX_EPOCH + Duration::from_secs(1_700_000_010)),
            &mut last,
        );
        // After build #1, `gen_rs` differs once (could have been a user edit during initial build).
        let changed_after_b1 = guard.filter_real_changes(&mut last, &post_b1);
        assert_eq!(changed_after_b1, vec![gen_rs.clone()]);

        // Build #2 is triggered by `gen_rs`; during build #2, `build.rs` writes `gen_rs` AGAIN
        // AND the user saves a genuine mid-build edit to `lib.rs`!
        last = post_b1;
        let pre_b2 = last.clone();
        fs::write(&gen_rs, "pub const BUILD_TS: u64 = 1002;\n").unwrap();
        set_mtime(&gen_rs, 1_700_000_020);
        fs::write(&lib_rs, "pub fn hi() -> i32 { 99 }\n").unwrap();
        set_mtime(&lib_rs, 1_700_000_020);
        let post_b2 = state.snapshot();
        let detected = guard.reconcile_after_build(
            Some(&changed_after_b1),
            &pre_b2,
            &post_b2,
            &BuildScriptEvidence::ran_at(UNIX_EPOCH + Duration::from_secs(1_700_000_020)),
            &mut last,
        );
        assert_eq!(
            detected,
            vec![gen_rs.clone()],
            "self-triggered build.rs file must be detected"
        );
        // Next poll tick MUST pick up `lib.rs` (user mid-build edit) and MUST NOT re-trigger on `gen_rs`!
        let changed_after_b2 = guard.filter_real_changes(&mut last, &post_b2);
        assert_eq!(
            changed_after_b2,
            vec![lib_rs],
            "user mid-build edit must still trigger rebuild while build.rs output stays baselined"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn watch_rebuilds_repeated_mid_build_edits_to_same_triggering_file_without_false_warning() {
        let root = unique_temp_dir("same-file-mid-build");
        let src_dir = root.join("src");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        let lib_rs = src_dir.join("lib.rs");
        let set_mtime = |path: &Path, secs: u64| {
            let file = fs::File::options().write(true).open(path).unwrap();
            file.set_modified(UNIX_EPOCH + Duration::from_secs(secs))
                .unwrap();
        };
        fs::write(&lib_rs, "pub fn answer() -> i32 { 41 }\n").unwrap();
        set_mtime(&lib_rs, 1_700_000_000);

        let state = WatchState::new(
            root.clone(),
            root.join("Cargo.toml"),
            std::slice::from_ref(&root),
            &[],
            BTreeSet::new(),
        );
        let mut guard = WatchContentGuard::default();
        let mut last = state.snapshot();
        guard.seed(&last);

        // Save 1: user changes `src/lib.rs` to 42 -> triggers Build 1.
        fs::write(&lib_rs, "pub fn answer() -> i32 { 42 }\n").unwrap();
        set_mtime(&lib_rs, 1_700_000_010);
        let snap_42 = state.snapshot();
        let changed_1 = guard.filter_real_changes(&mut last, &snap_42);
        assert_eq!(changed_1, vec![lib_rs.clone()]);
        last = snap_42;
        let pre_b1 = last.clone();

        // While Build 1 is running, user saves `src/lib.rs` AGAIN (43).
        fs::write(&lib_rs, "pub fn answer() -> i32 { 43 }\n").unwrap();
        set_mtime(&lib_rs, 1_700_000_020);
        let post_b1 = state.snapshot();
        let warned_1 = guard.reconcile_after_build(
            Some(&changed_1),
            &pre_b1,
            &post_b1,
            &BuildScriptEvidence::none(),
            &mut last,
        );
        assert!(
            warned_1.is_empty(),
            "single mid-build edit to triggering file must not warn: {warned_1:?}"
        );

        // Next poll tick MUST pick up edit 43 and trigger Build 2.
        let changed_2 = guard.filter_real_changes(&mut last, &post_b1);
        assert_eq!(
            changed_2,
            vec![lib_rs.clone()],
            "mid-build edit 43 must trigger Build 2"
        );
        last = post_b1;
        let pre_b2 = last.clone();
        // Build 2 finishes with no further edits -> streak resets to 0!
        let post_b2 = state.snapshot();
        let warned_2 = guard.reconcile_after_build(
            Some(&changed_2),
            &pre_b2,
            &post_b2,
            &BuildScriptEvidence::none(),
            &mut last,
        );
        assert!(warned_2.is_empty());
        assert!(guard.filter_real_changes(&mut last, &post_b2).is_empty());

        // Later, user saves 43 -> 430 (starts Build 3), then saves 44 WHILE Build 3 runs.
        fs::write(&lib_rs, "pub fn answer() -> i32 { 430 }\n").unwrap();
        set_mtime(&lib_rs, 1_700_000_030);
        let snap_430 = state.snapshot();
        let changed_3 = guard.filter_real_changes(&mut last, &snap_430);
        assert_eq!(changed_3, vec![lib_rs.clone()]);
        last = snap_430;
        let pre_b3 = last.clone();

        fs::write(&lib_rs, "pub fn answer() -> i32 { 44 }\n").unwrap();
        set_mtime(&lib_rs, 1_700_000_040);
        let post_b3 = state.snapshot();
        let warned_3 = guard.reconcile_after_build(
            Some(&changed_3),
            &pre_b3,
            &post_b3,
            &BuildScriptEvidence::none(),
            &mut last,
        );
        assert!(
            warned_3.is_empty(),
            "subsequent mid-build edit to same file must not warn: {warned_3:?}"
        );
        let changed_4 = guard.filter_real_changes(&mut last, &post_b3);
        assert_eq!(
            changed_4,
            vec![lib_rs],
            "subsequent mid-build edit 44 must still trigger rebuild"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn watch_breaks_non_idempotent_build_rs_loop_introduced_after_initial_build() {
        let root = unique_temp_dir("late-build-rs-loop");
        let src_dir = root.join("src");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        let gen_rs = src_dir.join("gen.rs");
        let build_rs = root.join("build.rs");
        let set_mtime = |path: &Path, secs: u64| {
            let file = fs::File::options().write(true).open(path).unwrap();
            file.set_modified(UNIX_EPOCH + Duration::from_secs(secs))
                .unwrap();
        };
        fs::write(&gen_rs, "pub const TS: u64 = 0;\n").unwrap();
        set_mtime(&gen_rs, 1_700_000_000);
        fs::write(&build_rs, "fn main() {}\n").unwrap();
        set_mtime(&build_rs, 1_700_000_000);

        let state = WatchState::new(
            root.clone(),
            root.join("Cargo.toml"),
            std::slice::from_ref(&root),
            &[],
            BTreeSet::new(),
        );
        let mut guard = WatchContentGuard::default();
        let mut last = state.snapshot();
        guard.seed(&last);

        // User edits `build.rs` to write a new timestamp into `src/gen.rs` on every build.
        fs::write(&build_rs, "fn main() { /* write gen.rs */ }\n").unwrap();
        set_mtime(&build_rs, 1_700_000_010);
        let snap_edit = state.snapshot();
        let mut triggered = guard.filter_real_changes(&mut last, &snap_edit);
        assert_eq!(triggered, vec![build_rs]);
        last = snap_edit;

        // Builds 1 and 2 see `gen.rs` mutate (streak 1 and 2 < 3); Build 3 hits streak 3,
        // baselines `gen.rs`, warns once, and breaks the infinite watch loop.
        for step in 1u64..=3 {
            let pre = last.clone();
            let step_ts = 1_700_000_020 + step * 10;
            fs::write(&gen_rs, format!("pub const TS: u64 = {};\n", 1000 + step)).unwrap();
            set_mtime(&gen_rs, step_ts);
            let post = state.snapshot();
            let warned = guard.reconcile_after_build(
                Some(&triggered),
                &pre,
                &post,
                &BuildScriptEvidence::ran_at(UNIX_EPOCH + Duration::from_secs(step_ts)),
                &mut last,
            );
            if step < 3 {
                assert!(warned.is_empty(), "step {step} must not warn prematurely");
                triggered = guard.filter_real_changes(&mut last, &post);
                assert_eq!(triggered, vec![gen_rs.clone()]);
                last = post;
            } else {
                assert_eq!(warned, vec![gen_rs.clone()], "step 3 must warn once");
                assert!(
                    guard.filter_real_changes(&mut last, &post).is_empty(),
                    "step 3 must baseline gen.rs to stop looping"
                );
            }
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn watch_out_dir_parent_or_self_still_tracks_crate_rust_edits() {
        let root = unique_temp_dir("out-dir-parent");
        let crate_dir = root.join("my_crate");
        let src_dir = crate_dir.join("src");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        let cargo_toml = crate_dir.join("Cargo.toml");
        let lib_rs = src_dir.join("lib.rs");
        fs::write(&cargo_toml, "[package]\nname = \"my_crate\"\n").unwrap();
        fs::write(&lib_rs, "pub fn val() -> i32 { 1 }\n").unwrap();

        // `--out-dir ..` resolves to the parent directory of `crate_dir`.
        let state_parent = WatchState::new_with_extras_and_base(
            crate_dir.clone(),
            cargo_toml.clone(),
            std::slice::from_ref(&crate_dir),
            &[PathBuf::from("..")],
            BTreeSet::new(),
            BTreeSet::new(),
            Some(&crate_dir),
        );
        let snap1 = state_parent.snapshot();
        assert!(
            snap1.contains_key(&lib_rs),
            "watch --out-dir .. must still track src/lib.rs: {snap1:?}"
        );

        // `--out-dir .` resolves to `crate_dir` itself.
        let state_self = WatchState::new_with_extras_and_base(
            crate_dir.clone(),
            cargo_toml,
            std::slice::from_ref(&crate_dir),
            &[PathBuf::from(".")],
            BTreeSet::new(),
            BTreeSet::new(),
            Some(&crate_dir),
        );
        let snap_self = state_self.snapshot();
        assert!(
            snap_self.contains_key(&lib_rs),
            "watch --out-dir . must still track src/lib.rs: {snap_self:?}"
        );

        // Editing `src/lib.rs` is detected under `--out-dir ..`.
        fs::write(&lib_rs, "pub fn val() -> i32 { 42 }\n").unwrap();
        let snap2 = state_parent.snapshot();
        assert!(
            diff_snapshots(&snap1, &snap2).contains(&lib_rs),
            "Rust edit must be detected with --out-dir .."
        );

        // Workspace member `ws/crates/app` with `--out-dir ..` (`ws/crates`) still watches `app/src/lib.rs`.
        let ws = root.join("ws");
        let member = ws.join("crates").join("app");
        let member_src = member.join("src");
        fs::create_dir_all(&member_src).expect("mkdir member src");
        let member_manifest = member.join("Cargo.toml");
        let member_lib = member_src.join("lib.rs");
        fs::write(&member_manifest, "[package]\nname = \"app\"\n").unwrap();
        fs::write(&member_lib, "pub fn m() -> i32 { 1 }\n").unwrap();

        let state_ws = WatchState::new_with_extras_and_base(
            ws.clone(),
            member_manifest,
            std::slice::from_ref(&ws),
            &[PathBuf::from("..")],
            BTreeSet::new(),
            BTreeSet::new(),
            Some(&member),
        );
        assert!(
            state_ws.snapshot().contains_key(&member_lib),
            "workspace member with --out-dir .. must still track src/lib.rs"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn metadata_reload_error_is_always_reported_without_verbose_and_preserves_roots() {
        use crate::cli::{
            DiscoverChunks, EcmaTarget, MessageFormat, OutputFormat, RuntimeDelivery,
        };
        use crate::error::MiresError;
        use crate::metadata::{
            BuildMode, ChunkPlan, PackageContext, PackageInfo, ResolvedBuildConfig, SelectedTarget,
        };

        let guard =
            crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-reload-err")
                .unwrap();
        let root = guard.path().to_path_buf();
        fs::create_dir_all(root.join("src")).unwrap();
        let lib_rs = root.join("src").join("lib.rs");
        fs::write(&lib_rs, "pub fn hi() {}\n").unwrap();

        let mut ctx = PackageContext {
            workspace_root: root.clone(),
            target_directory: root.join("target"),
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
                manifest_path: root.join("Cargo.toml"),
                manifest_dir: root.clone(),
                has_build_script: false,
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
                out_dir: root.join("dist"),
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
            dep_files: Vec::new(),
            workspace_package_dirs: Vec::new(),
        };
        let mut watch_state = WatchState::from_context(&ctx);
        let current_snapshot = watch_state.snapshot();
        let mut err_buf = Vec::new();

        let outcome = apply_metadata_reload(
            Err(MiresError::Config(
                "failed to parse broken Cargo.toml".to_owned(),
            )),
            &mut ctx,
            &mut watch_state,
            None,
            current_snapshot.clone(),
            &mut err_buf,
        );

        let err_text = String::from_utf8(err_buf).expect("UTF-8 watch diagnostic");
        assert!(
            err_text.contains("metadata reload error")
                && err_text.contains("failed to parse broken Cargo.toml"),
            "expected reload error to be reported unconditionally, got: {err_text:?}"
        );
        assert!(!outcome.metadata_valid);
        assert_eq!(outcome.next_snapshot, current_snapshot);
        assert_eq!(ctx.package.name, "app");
    }

    #[test]
    fn watch_skips_build_while_metadata_invalid_retries_on_next_edit_and_resumes_on_recovery() {
        use crate::cli::{
            DiscoverChunks, EcmaTarget, MessageFormat, OutputFormat, RuntimeDelivery,
        };
        use crate::error::MiresError;
        use crate::metadata::{
            BuildMode, ChunkPlan, PackageContext, PackageInfo, ResolvedBuildConfig, SelectedTarget,
        };

        let guard =
            crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-watch-invalid")
                .unwrap();
        let root = guard.path().to_path_buf();
        fs::create_dir_all(root.join("src")).unwrap();
        let cargo_toml = root.join("Cargo.toml");
        let lib_rs = root.join("src").join("lib.rs");
        fs::write(&cargo_toml, "[package]\nname = \"app\"\n").unwrap();
        fs::write(&lib_rs, "pub fn hi() -> i32 { 1 }\n").unwrap();

        let make_ctx = |version: &str| PackageContext {
            workspace_root: root.clone(),
            target_directory: root.join("target"),
            package: PackageInfo {
                id: format!("app {version}"),
                name: "app".to_owned(),
                version: version.to_owned(),
                description: None,
                license: None,
                repository: None,
                homepage: None,
                keywords: Vec::new(),
                readme: None,
                edition: "2021".to_owned(),
                manifest_path: cargo_toml.clone(),
                manifest_dir: root.clone(),
                has_build_script: false,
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
                out_dir: root.join("dist"),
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
            dep_files: Vec::new(),
            workspace_package_dirs: Vec::new(),
        };

        let mut session = WatchSession::new(make_ctx("0.1.0"), None);
        assert!(session.metadata_valid);

        // 1. Corrupt Cargo.toml with the exact same 23-byte length and preserved mtime (matching
        //    Windows NTFS coarse timestamp ticks and tools that preserve mtime) -> content hash
        //    must detect the edit, reload metadata, skip building (`None`), and stay invalid.
        let orig_mtime = fs::metadata(&cargo_toml).unwrap().modified().unwrap();
        let corrupt = "[package\nbroken = true\n";
        assert_eq!(corrupt.len(), "[package]\nname = \"app\"\n".len());
        fs::write(&cargo_toml, corrupt).unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(&cargo_toml)
            .unwrap()
            .set_modified(orig_mtime)
            .unwrap();
        let snap1 = session.watch_state.snapshot();
        let mut err_buf = Vec::new();
        let mut reload_calls = 0usize;
        let res1 = session.handle_change(
            snap1,
            || {
                reload_calls += 1;
                Err(MiresError::Config("invalid Cargo.toml".to_owned()))
            },
            &mut err_buf,
        );
        assert_eq!(reload_calls, 1);
        assert!(
            res1.is_none(),
            "must skip build after metadata reload error"
        );
        assert!(!session.metadata_valid);

        // 2. Subsequent `.rs` edit while metadata is still invalid MUST retry metadata reload and
        //    still refuse to build until metadata validates!
        fs::write(&lib_rs, "pub fn hi() -> i32 { 222 }\n").unwrap();
        let snap2 = session.watch_state.snapshot();
        let res2 = session.handle_change(
            snap2,
            || {
                reload_calls += 1;
                Err(MiresError::Config("still invalid".to_owned()))
            },
            &mut err_buf,
        );
        assert_eq!(reload_calls, 2);
        assert!(
            res2.is_none(),
            "must keep skipping build on source edits while metadata is invalid"
        );
        assert!(!session.metadata_valid);

        // 3. Fix Cargo.toml -> metadata validates -> resumes building with updated context!
        fs::write(
            &cargo_toml,
            "[package]\nname = \"app\"\nversion = \"0.2.0\"\n",
        )
        .unwrap();
        let snap3 = session.watch_state.snapshot();
        let res3 = session.handle_change(
            snap3,
            || {
                reload_calls += 1;
                Ok(make_ctx("0.2.0"))
            },
            &mut err_buf,
        );
        assert_eq!(reload_calls, 3);
        assert!(
            res3.is_some(),
            "must resume building once metadata validates"
        );
        assert!(session.metadata_valid);
        assert_eq!(session.ctx.package.version, "0.2.0");
    }

    #[test]
    fn watch_mires_std_src_edit_clears_retained_toolchain_and_triggers_rebuild() {
        use crate::cli::{
            DiscoverChunks, EcmaTarget, MessageFormat, OutputFormat, RuntimeDelivery,
        };
        use crate::metadata::{
            BuildMode, ChunkPlan, PackageContext, PackageInfo, ResolvedBuildConfig, SelectedTarget,
        };
        use crate::sysroot::TargetSpec;

        let guard =
            crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-watch-std")
                .unwrap();
        let root = guard.path();
        let app_root = root.join("app");
        let mires_root = root.join("mires-checkout");
        let std_src = mires_root.join("mires-std").join("src");
        fs::create_dir_all(app_root.join("src")).unwrap();
        fs::create_dir_all(&std_src).unwrap();
        fs::write(app_root.join("Cargo.toml"), "[package]\nname = \"app\"\n").unwrap();
        fs::write(app_root.join("src").join("lib.rs"), "pub fn hi() {}\n").unwrap();
        let std_lib = std_src.join("lib.rs");
        fs::write(&std_lib, "pub fn std_v1() {}\n").unwrap();

        let dylib = root.join("librustc_codegen_mires.dylib");
        let linker = root.join("mires-link");
        fs::write(&dylib, b"dylib").unwrap();
        fs::write(&linker, b"linker").unwrap();

        let ctx = PackageContext {
            workspace_root: app_root.clone(),
            target_directory: app_root.join("target"),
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
                manifest_path: app_root.join("Cargo.toml"),
                manifest_dir: app_root,
                has_build_script: false,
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
                out_dir: root.join("dist"),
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
            dep_files: Vec::new(),
            workspace_package_dirs: Vec::new(),
        };

        let resolved_std = resolve_mires_std_src_dir(Some(&mires_root));
        assert_eq!(resolved_std, Some(canonicalize_clean(&std_src)));

        let mut session = WatchSession::new(ctx.clone(), resolved_std);
        let tc = ToolchainInfo {
            channel: "nightly".to_owned(),
            dylib_path: dylib,
            dylib_sha256: mires_config::sha256_bytes(b"dylib"),
            mires_link_path: linker,
            mires_link_sha256: mires_config::sha256_bytes(b"linker"),
            sysroot_dir: root.join("sysroot"),
            target: TargetSpec::Builtin {
                name: "wasm32-unknown-unknown".to_owned(),
            },
        };
        session.retained_toolchain = RetainedToolchain::capture(&ctx, tc);
        assert!(session.retained_toolchain.is_some());

        // Editing `<mires_root>/mires-std/src/lib.rs` must be detected, clear `retained_toolchain`,
        // avoid triggering a redundant app metadata reload, and return `Some(changed)` for rebuild!
        fs::write(&std_lib, "pub fn std_v2_changed() {}\n").unwrap();
        let current = session.watch_state.snapshot();
        assert_ne!(current, session.last_snapshot);
        let mut err_buf = Vec::new();
        let mut reload_calls = 0usize;
        let changed = session.handle_change(
            current,
            || {
                reload_calls += 1;
                Ok(ctx.clone())
            },
            &mut err_buf,
        );
        assert_eq!(reload_calls, 0);
        assert!(changed.is_some());
        assert!(
            session.retained_toolchain.is_none(),
            "editing mires-std/src must clear retained_toolchain so sysroot is rebuilt"
        );
    }

    #[test]
    fn watch_retains_consecutive_late_saves_during_startup_and_warm_builds_without_build_script() {
        let dir_guard =
            crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-late-saves")
                .unwrap();
        let root = dir_guard.path().to_path_buf();
        let src_dir = root.join("src");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        let lib_rs = src_dir.join("lib.rs");
        let helper_rs = src_dir.join("helper.rs");
        let set_mtime = |path: &Path, secs: u64| {
            let file = fs::File::options().write(true).open(path).unwrap();
            file.set_modified(UNIX_EPOCH + Duration::from_secs(secs))
                .unwrap();
        };
        fs::write(&lib_rs, "pub fn version() -> u32 { 1 }\n").unwrap();
        set_mtime(&lib_rs, 1_700_000_000);
        fs::write(&helper_rs, "pub fn helper() -> u32 { 1 }\n").unwrap();
        set_mtime(&helper_rs, 1_700_000_000);

        let state = WatchState::new(
            root.clone(),
            root.join("Cargo.toml"),
            std::slice::from_ref(&root),
            &[],
            BTreeSet::new(),
        );
        let mut guard = WatchContentGuard::default();
        let mut last = state.snapshot();
        guard.seed(&last);

        // 1. Two consecutive late saves during startup (matching `watch.py`: v1 -> v2 during
        //    initial build, v2 -> v3 during triggered rebuild, zero intervening quiet build).
        let pre_init = last.clone();
        fs::write(&lib_rs, "pub fn version() -> u32 { 2 }\n").unwrap();
        set_mtime(&lib_rs, 1_700_000_010);
        let post_init = state.snapshot();
        let warned_init = guard.reconcile_after_build(
            None,
            &pre_init,
            &post_init,
            &BuildScriptEvidence::none(),
            &mut last,
        );
        assert!(warned_init.is_empty(), "startup save 1 must not warn");
        let trig_v2 = guard.filter_real_changes(&mut last, &post_init);
        assert_eq!(trig_v2, vec![lib_rs.clone()]);
        last = post_init;

        let pre_v2 = last.clone();
        fs::write(&lib_rs, "pub fn version() -> u32 { 3 }\n").unwrap();
        set_mtime(&lib_rs, 1_700_000_020);
        let post_v2 = state.snapshot();
        let warned_v2 = guard.reconcile_after_build(
            Some(&trig_v2),
            &pre_v2,
            &post_v2,
            &BuildScriptEvidence::none(),
            &mut last,
        );
        assert!(
            warned_v2.is_empty(),
            "second consecutive startup late save must NOT be misclassified as build.rs loop"
        );
        let trig_v3 = guard.filter_real_changes(&mut last, &post_v2);
        assert_eq!(
            trig_v3,
            vec![lib_rs],
            "version 3 edit must remain pending and trigger rebuild"
        );
        last = post_v2;

        // 2. Three consecutive late saves on a warm watcher (to a non-root module `src/helper.rs`,
        //    with NO intervening quiet build) must ALL trigger rebuilds without warning.
        fs::write(&helper_rs, "pub fn helper() -> u32 { 10 }\n").unwrap();
        set_mtime(&helper_rs, 1_700_000_030);
        let snap_10 = state.snapshot();
        let mut triggered = guard.filter_real_changes(&mut last, &snap_10);
        assert_eq!(triggered, vec![helper_rs.clone()]);
        last = snap_10;

        for step in 1u64..=3 {
            let pre = last.clone();
            fs::write(
                &helper_rs,
                format!("pub fn helper() -> u32 {{ {} }}\n", 10 + step),
            )
            .unwrap();
            set_mtime(&helper_rs, 1_700_000_030 + step * 10);
            let post = state.snapshot();
            let warned = guard.reconcile_after_build(
                Some(&triggered),
                &pre,
                &post,
                &BuildScriptEvidence::none(),
                &mut last,
            );
            assert!(
                warned.is_empty(),
                "warm consecutive save #{step} without build script must not warn: {warned:?}"
            );
            triggered = guard.filter_real_changes(&mut last, &post);
            assert_eq!(
                triggered,
                vec![helper_rs.clone()],
                "warm consecutive save #{step} must stay pending and trigger rebuild"
            );
            last = post;
        }
    }

    #[test]
    fn watch_retains_late_saves_after_build_script_finishes_and_protects_root_entrypoints() {
        let dir_guard =
            crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-late-saves-bs")
                .unwrap();
        let root = dir_guard.path().to_path_buf();
        let src_dir = root.join("src");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        let lib_rs = src_dir.join("lib.rs");
        let helper_rs = src_dir.join("helper.rs");
        let set_mtime = |path: &Path, secs: u64| {
            let file = fs::File::options().write(true).open(path).unwrap();
            file.set_modified(UNIX_EPOCH + Duration::from_secs(secs))
                .unwrap();
        };
        fs::write(&lib_rs, "pub fn v() -> u32 { 1 }\n").unwrap();
        set_mtime(&lib_rs, 1_700_000_000);
        fs::write(&helper_rs, "pub fn h() -> u32 { 1 }\n").unwrap();
        set_mtime(&helper_rs, 1_700_000_000);

        let state = WatchState::new(
            root.clone(),
            root.join("Cargo.toml"),
            std::slice::from_ref(&root),
            &[],
            BTreeSet::new(),
        );
        let mut guard = WatchContentGuard::default();
        let mut last = state.snapshot();
        guard.seed(&last);

        // Even when a build script runs on every build, late saves written AFTER `build.rs`
        // completes (mtime > bs_mtime) on `src/helper.rs` AND saves to protected `src/lib.rs`
        // (even at the same timestamp as `build.rs`) must never be baselined across 3 builds.
        let mut triggered: Option<Vec<PathBuf>> = None;
        for step in 1u64..=3 {
            let pre = last.clone();
            let bs_ts = 1_700_000_000 + step * 20;
            fs::write(&lib_rs, format!("pub fn v() -> u32 {{ {} }}\n", step + 1)).unwrap();
            set_mtime(&lib_rs, bs_ts);
            fs::write(
                &helper_rs,
                format!("pub fn h() -> u32 {{ {} }}\n", step + 1),
            )
            .unwrap();
            set_mtime(&helper_rs, bs_ts + 5);
            let post = state.snapshot();
            let warned = guard.reconcile_after_build(
                triggered.as_deref(),
                &pre,
                &post,
                &BuildScriptEvidence::ran_at(UNIX_EPOCH + Duration::from_secs(bs_ts)),
                &mut last,
            );
            assert!(warned.is_empty(), "step {step} must not warn: {warned:?}");
            let next_changed = guard.filter_real_changes(&mut last, &post);
            assert!(next_changed.contains(&lib_rs), "step {step} dropped lib.rs");
            assert!(
                next_changed.contains(&helper_rs),
                "step {step} dropped late helper.rs edit"
            );
            triggered = Some(next_changed);
            last = post;
        }
    }

    #[test]
    fn build_script_marker_snapshot_detects_classic_and_nightly_cargo_layouts() {
        let dir_guard =
            crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-bs-markers")
                .unwrap();
        let root = dir_guard.path().to_path_buf();
        let target_dir = root.join("target");
        let packages = BTreeSet::from(["my-crate".to_owned()]);

        let set_mtime = |path: &Path, secs: u64| {
            let file = fs::File::options().write(true).open(path).unwrap();
            file.set_modified(UNIX_EPOCH + Duration::from_secs(secs))
                .unwrap();
        };

        // 1. Classic layout: `<target>/wasm32-unknown-unknown/release/build/my-crate-deadbeef/output`
        let classic_dir = target_dir
            .join("wasm32-unknown-unknown")
            .join("release")
            .join("build")
            .join("my-crate-deadbeef");
        fs::create_dir_all(&classic_dir).unwrap();
        let classic_out = classic_dir.join("output");
        fs::write(&classic_out, "cargo:rustc-cfg=v1\n").unwrap();
        set_mtime(&classic_out, 1_700_000_100);

        // 2. Nightly layout: `<target>/release/build/my-crate/<hash>/run/root-output`
        let nightly_run = target_dir
            .join("release")
            .join("build")
            .join("my-crate")
            .join("abcdef123456")
            .join("run");
        fs::create_dir_all(&nightly_run).unwrap();
        let nightly_out = nightly_run.join("root-output");
        fs::write(&nightly_out, "out_v1\n").unwrap();
        set_mtime(&nightly_out, 1_700_000_100);

        let before = snapshot_build_script_markers(&target_dir, &packages);
        assert_eq!(before.len(), 2);

        // No build script ran -> evidence is empty.
        let same_after = snapshot_build_script_markers(&target_dir, &packages);
        assert_eq!(
            BuildScriptEvidence::from_marker_diff(&before, &same_after),
            BuildScriptEvidence::none()
        );

        // Classic marker updated -> evidence captures its mtime.
        fs::write(&classic_out, "cargo:rustc-cfg=v2\n").unwrap();
        set_mtime(&classic_out, 1_700_000_200);
        let after_classic = snapshot_build_script_markers(&target_dir, &packages);
        let ev_classic = BuildScriptEvidence::from_marker_diff(&before, &after_classic);
        assert_eq!(
            ev_classic,
            BuildScriptEvidence::ran_at(UNIX_EPOCH + Duration::from_secs(1_700_000_200))
        );
        assert!(
            ev_classic.could_have_written(Some(UNIX_EPOCH + Duration::from_secs(1_700_000_200)))
        );
        assert!(
            !ev_classic.could_have_written(Some(UNIX_EPOCH + Duration::from_secs(1_700_000_201)))
        );

        // Nightly marker updated -> evidence captures its mtime.
        fs::write(&nightly_out, "out_v2\n").unwrap();
        set_mtime(&nightly_out, 1_700_000_300);
        let after_nightly = snapshot_build_script_markers(&target_dir, &packages);
        let ev_nightly = BuildScriptEvidence::from_marker_diff(&after_classic, &after_nightly);
        assert_eq!(
            ev_nightly,
            BuildScriptEvidence::ran_at(UNIX_EPOCH + Duration::from_secs(1_700_000_300))
        );

        // `build = false` in Cargo.toml disables build script detection even if `build.rs` exists.
        let disabled_dir = root.join("disabled_pkg");
        fs::create_dir_all(&disabled_dir).unwrap();
        fs::write(disabled_dir.join("build.rs"), "fn main() {}\n").unwrap();
        fs::write(
            disabled_dir.join("Cargo.toml"),
            "[package]\nname = \"no-bs\"\nbuild = false\n",
        )
        .unwrap();
        assert_eq!(
            parse_package_toml_name_and_build(&disabled_dir.join("Cargo.toml")),
            (Some("no-bs".to_owned()), false)
        );
    }
}
