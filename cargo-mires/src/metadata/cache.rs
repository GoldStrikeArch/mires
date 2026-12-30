//! Fail-closed disk cache for `cargo metadata --format-version=1` JSON output.
//!
//! Stores cached metadata JSON under `<target_dir>/mires-meta-cache/` keyed on the canonical
//! manifest path, exact `cargo metadata` flags, Cargo environment overrides, and filesystem
//! stat stamps for the workspace manifest, lockfile, `.cargo/config(.toml)` chain, every
//! workspace member's `Cargo.toml`, and member package/target auto-discovery directories.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mires_config::Sha256Hex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cargo_config::{
    collect_cargo_config_ancestor_candidates, resolve_cargo_config_stamp_path,
    walk_cargo_config_includes_fail_closed, ConfigPresence,
};
use crate::error::Result;
use crate::util::{canonicalize_clean, update_hasher_os_str, write_file_atomic};

const META_CACHE_SCHEMA: u32 = 6;
const META_CACHE_DIR_NAME: &str = "mires-meta-cache";
const RACY_MTIME_WINDOW: Duration = Duration::from_secs(2);
const MAX_GLOB_WATCH_DIRS: usize = 512;

/// Cargo auto-discovered target set inside a package's `src/` directory:
/// `src/lib.rs`, `src/main.rs`, `src/bin/*.rs`, and `src/bin/*/main.rs`.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub(crate) struct SrcAutoTargets {
    pub(crate) has_lib_rs: bool,
    pub(crate) has_main_rs: bool,
    pub(crate) bin_targets: Vec<String>,
}

impl SrcAutoTargets {
    /// Render all discovered auto-targets as deterministic sorted crate-relative paths
    /// (e.g. `src/bin/tool.rs`, `src/lib.rs`, `src/main.rs`).
    pub(crate) fn to_sorted_paths(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(
            usize::from(self.has_lib_rs) + usize::from(self.has_main_rs) + self.bin_targets.len(),
        );
        if self.has_lib_rs {
            out.push("src/lib.rs".to_owned());
        }
        if self.has_main_rs {
            out.push("src/main.rs".to_owned());
        }
        for bin in &self.bin_targets {
            out.push(format!("src/bin/{bin}"));
        }
        out.sort();
        out
    }
}

fn file_exists_fail_closed(path: &Path) -> Option<bool> {
    match fs::metadata(path) {
        Ok(meta) => Some(meta.is_file()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Some(false),
        Err(_) => None,
    }
}

/// Scan `<pkg_dir>/src` for Cargo's auto-discovered library/binary targets without depending on
/// raw `src/` directory mtime (which changes on every editor atomic save).
///
/// Returns `None` (fail closed) on unexpected I/O errors or non-UTF-8 `src/bin` entries.
pub(crate) fn scan_src_auto_targets(src_dir: &Path) -> Option<SrcAutoTargets> {
    match fs::metadata(src_dir) {
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => return Some(SrcAutoTargets::default()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Some(SrcAutoTargets::default());
        }
        Err(_) => return None,
    }

    let has_lib_rs = file_exists_fail_closed(&src_dir.join("lib.rs"))?;
    let has_main_rs = file_exists_fail_closed(&src_dir.join("main.rs"))?;

    let mut bin_targets = Vec::new();
    let bin_dir = src_dir.join("bin");
    match fs::read_dir(&bin_dir) {
        Ok(entries) => {
            for entry in entries {
                let entry = entry.ok()?;
                let ft = entry.file_type().ok()?;
                let name = entry.file_name().to_str()?.to_owned();
                let path = entry.path();
                if ft.is_file() {
                    if name.ends_with(".rs") {
                        bin_targets.push(name);
                    }
                } else if ft.is_dir() {
                    if file_exists_fail_closed(&path.join("main.rs"))? {
                        bin_targets.push(format!("{name}/main.rs"));
                    }
                } else if ft.is_symlink() {
                    match fs::metadata(&path) {
                        Ok(meta) if meta.is_file() => {
                            if name.ends_with(".rs") {
                                bin_targets.push(name);
                            }
                        }
                        Ok(meta) if meta.is_dir() => {
                            if file_exists_fail_closed(&path.join("main.rs"))? {
                                bin_targets.push(format!("{name}/main.rs"));
                            }
                        }
                        Ok(_) => {}
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                            if name.ends_with(".rs") {
                                return None;
                            }
                        }
                        Err(_) => return None,
                    }
                }
            }
            bin_targets.sort();
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => match fs::metadata(&bin_dir) {
            Ok(meta) if !meta.is_dir() => {}
            _ => return None,
        },
    }

    Some(SrcAutoTargets {
        has_lib_rs,
        has_main_rs,
        bin_targets,
    })
}

fn collect_metadata_env() -> BTreeMap<OsString, OsString> {
    collect_metadata_env_from(env::vars_os())
}

pub(super) fn collect_metadata_env_from<I>(vars: I) -> BTreeMap<OsString, OsString>
where
    I: IntoIterator<Item = (OsString, OsString)>,
{
    let mut out = BTreeMap::new();
    for (k, v) in vars {
        if v.is_empty() {
            continue;
        }
        if is_metadata_env_key(&k) {
            out.insert(k, v);
        }
    }
    out
}

fn is_metadata_env_key(key: &OsStr) -> bool {
    if let Some(s) = key.to_str() {
        return s.starts_with("CARGO_") || s == "RUSTUP_TOOLCHAIN" || s == "RUSTC";
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        key.as_bytes().starts_with(b"CARGO_")
    }
    #[cfg(not(unix))]
    {
        false
    }
}

pub(crate) fn default_cargo_home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    let home = env::var_os("USERPROFILE").or_else(|| env::var_os("HOME"));
    #[cfg(not(windows))]
    let home = env::var_os("HOME");
    home.filter(|v| !v.is_empty())
        .map(|h| PathBuf::from(h).join(".cargo"))
}

pub(super) struct MetadataCacheRequest<'a> {
    pub manifest_path: Option<&'a Path>,
    pub target_dir_override: Option<&'a Path>,
    pub flags: &'a [String],
    pub need_dep_graph: bool,
    pub allow_create_target_dir: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct MetadataCacheEntry {
    schema: u32,
    cache_key: String,
    stamps: Vec<PathStamp>,
    metadata_json: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct PathStamp {
    path: PathBuf,
    kind: StampKind,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
enum StampKind {
    Absent,
    File {
        len: u64,
        mtime_secs: u64,
        mtime_nanos: u32,
        /// Canonical path resolved through any symlinks at capture time so retargeting a
        /// manifest or config symlink immediately invalidates the cache.
        canonical_path: PathBuf,
        /// Unconditional SHA-256 digest of the manifest/config/lock file so equal-length edits
        /// with preserved older mtimes still invalidate cleanly.
        sha256: String,
    },
    Dir {
        mtime_secs: u64,
        mtime_nanos: u32,
        /// Populated only when the directory was modified within `RACY_MTIME_WINDOW` of cache
        /// creation so newly added/removed entries within the same filesystem tick invalidate.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        racy_entries: Option<Vec<String>>,
    },
    /// Tracks Cargo's auto-discovered targets inside `pkg_dir/src` (`src/lib.rs`, `src/main.rs`,
    /// `src/bin/*.rs`, `src/bin/*/main.rs`) without invalidating on raw `src/` mtime bumps
    /// caused by editor atomic temp-file saves.
    AutoTargetDir {
        targets: SrcAutoTargets,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StampExpectation {
    File,
    FileOrAbsent,
    Dir,
    DirOrAbsent,
    AutoTargetDir,
    /// Directory is BOTH a tracked directory (e.g. ancestor of a workspace member glob such as
    /// `members = ["src/common"]`) AND a package's `src/` auto-target root. Emits both a `Dir`
    /// stamp and an `AutoTargetDir` stamp so additions to either `src/` or `src/bin/*` invalidate.
    DirAndAutoTargetDir,
    DirOrAbsentAndAutoTargetDir,
}

#[derive(Debug, Deserialize)]
struct CacheableMetaSummary {
    workspace_root: PathBuf,
    target_directory: PathBuf,
    #[serde(default)]
    packages: Vec<CacheablePackageSummary>,
}

#[derive(Debug, Deserialize)]
struct CacheablePackageSummary {
    manifest_path: PathBuf,
    #[serde(default)]
    source: Option<String>,
}

/// Load cached `cargo metadata` JSON if every tracked manifest, lockfile, Cargo config, and
/// package source/target directory stamp matches; otherwise invoke `run_fn` and update the cache
/// atomically.
pub(super) fn load_or_run_cargo_metadata<F>(
    req: &MetadataCacheRequest<'_>,
    run_fn: F,
) -> Result<Vec<u8>>
where
    F: FnOnce() -> Result<Vec<u8>>,
{
    let cwd = env::current_dir().ok();
    let env_map = collect_metadata_env();
    let default_home = default_cargo_home_dir();
    load_or_run_cargo_metadata_with(
        req,
        cwd.as_deref(),
        &env_map,
        default_home.as_deref(),
        SystemTime::now(),
        run_fn,
    )
}

pub(super) fn load_or_run_cargo_metadata_with<F>(
    req: &MetadataCacheRequest<'_>,
    cwd: Option<&Path>,
    env_map: &BTreeMap<OsString, OsString>,
    default_cargo_home: Option<&Path>,
    now: SystemTime,
    run_fn: F,
) -> Result<Vec<u8>>
where
    F: FnOnce() -> Result<Vec<u8>>,
{
    let Some((manifest_raw, manifest_canon)) = resolve_manifest_path(req.manifest_path, cwd) else {
        return run_fn();
    };
    let cwd_canon = cwd.map(canonicalize_clean);

    let resolved_target_override = req
        .target_dir_override
        .map(|dir| resolve_against_cwd(dir, cwd));
    let cargo_home = env_map
        .get(OsStr::new("CARGO_HOME"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| default_cargo_home.map(Path::to_path_buf));
    let cache_key = compute_cache_key(
        &manifest_raw,
        &manifest_canon,
        cwd_canon.as_deref(),
        req.flags,
        resolved_target_override.as_deref(),
        cargo_home.as_deref(),
        env_map,
    );
    let cache_filename = format!("{}.json", &cache_key.as_str()[..24]);

    let candidate_target_dirs = collect_candidate_target_dirs(
        &manifest_raw,
        resolved_target_override.as_deref(),
        cwd,
        env_map,
    );

    for target_dir in &candidate_target_dirs {
        let cache_file = target_dir.join(META_CACHE_DIR_NAME).join(&cache_filename);
        if let Some(hit) = try_read_valid_cache(&cache_file, cache_key.as_str(), now) {
            return Ok(hit);
        }
    }

    // Capture pre-run file snapshots BEFORE invoking `cargo metadata` so a concurrent edit saved
    // while Cargo is running (including `mv` preserving an older mtime) cannot poison the newly
    // written cache entry with old metadata paired against new stamps.
    let pre_run_stamps = collect_pre_run_stamps(
        &manifest_raw,
        &manifest_canon,
        cwd_canon.as_deref(),
        cargo_home.as_deref(),
        now,
    );
    let pre_run_wall = SystemTime::now();
    let before_run = now;
    let stdout = run_fn()?;

    if let Some(pre_stamps) = pre_run_stamps {
        if let Ok(metadata_json) = String::from_utf8(stdout.clone()) {
            if let Ok(summary) = serde_json::from_str::<CacheableMetaSummary>(&metadata_json) {
                let lock_missing_for_dep_graph =
                    req.need_dep_graph && !summary.workspace_root.join("Cargo.lock").is_file();
                if !lock_missing_for_dep_graph {
                    let write_target_dir = resolved_target_override
                        .unwrap_or_else(|| summary.target_directory.clone());
                    if req.allow_create_target_dir || write_target_dir.is_dir() {
                        // Verify pre-run snapshots BEFORE `create_dir_all(&cache_dir)` can create
                        // `<workspace_root>/target` and bump `workspace_root`'s mtime/entries.
                        if pre_run_stamps_unchanged(&pre_stamps) {
                            let created_target_in_parent: Option<(PathBuf, String)> =
                                (!write_target_dir.exists())
                                    .then(|| {
                                        let parent =
                                            write_target_dir.parent().map(canonicalize_clean)?;
                                        let name = write_target_dir
                                            .file_name()
                                            .and_then(|n| n.to_str())?
                                            .to_owned();
                                        Some((parent, name))
                                    })
                                    .flatten();
                            let cache_dir = write_target_dir.join(META_CACHE_DIR_NAME);
                            // Create the cache directory *before* capturing directory mtimes so
                            // creating `<workspace_root>/target/mires-meta-cache/` does not
                            // immediately invalidate the newly captured `workspace_root` stamp.
                            if fs::create_dir_all(&cache_dir).is_ok() {
                                if let Some(stamps) = collect_stamps(
                                    &manifest_raw,
                                    &manifest_canon,
                                    cwd_canon.as_deref(),
                                    &summary,
                                    req.need_dep_graph,
                                    cargo_home.as_deref(),
                                    before_run,
                                ) {
                                    let stable_across_run = !any_stamp_potentially_racy(
                                        &stamps,
                                        &pre_stamps,
                                        created_target_in_parent.as_ref(),
                                        pre_run_wall,
                                        before_run,
                                    );
                                    if stable_across_run {
                                        let entry = MetadataCacheEntry {
                                            schema: META_CACHE_SCHEMA,
                                            cache_key: cache_key.as_str().to_owned(),
                                            stamps,
                                            metadata_json,
                                        };
                                        if let Ok(serialized) = serde_json::to_vec(&entry) {
                                            let cache_file = cache_dir.join(&cache_filename);
                                            if write_file_atomic(&cache_file, &serialized).is_err()
                                            {
                                                // Best-effort cache persistence; ignore read-only target dirs.
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(stdout)
}

fn try_read_valid_cache(cache_file: &Path, expected_key: &str, now: SystemTime) -> Option<Vec<u8>> {
    let raw = fs::read(cache_file).ok()?;
    let entry: MetadataCacheEntry = serde_json::from_slice(&raw).ok()?;
    if entry.schema != META_CACHE_SCHEMA || entry.cache_key != expected_key {
        return None;
    }
    if entry.stamps.is_empty() || !stamps_still_valid(&entry.stamps, now) {
        return None;
    }
    Some(entry.metadata_json.into_bytes())
}

fn resolve_manifest_path(
    explicit: Option<&Path>,
    cwd: Option<&Path>,
) -> Option<(PathBuf, PathBuf)> {
    if let Some(path) = explicit {
        let resolved = resolve_against_cwd(path, cwd);
        return resolved.is_file().then(|| {
            let canon = canonicalize_clean(&resolved);
            (resolved, canon)
        });
    }
    let mut cursor = cwd?.to_path_buf();
    loop {
        let candidate = cursor.join("Cargo.toml");
        if candidate.is_file() {
            let canon = canonicalize_clean(&candidate);
            return Some((candidate, canon));
        }
        if !cursor.pop() {
            return None;
        }
    }
}

fn resolve_against_cwd(path: &Path, cwd: Option<&Path>) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else if let Some(cwd) = cwd {
        cwd.join(path)
    } else {
        path.to_path_buf()
    }
}

fn compute_cache_key(
    manifest_raw: &Path,
    manifest_canon: &Path,
    cwd_canon: Option<&Path>,
    flags: &[String],
    target_dir_override: Option<&Path>,
    cargo_home: Option<&Path>,
    env_map: &BTreeMap<OsString, OsString>,
) -> Sha256Hex {
    let mut hasher = Sha256::new();
    hasher.update(b"mires-cargo-meta-cache-v6\0");
    update_hasher_os_str(&mut hasher, manifest_raw.as_os_str());
    hasher.update([0u8]);
    update_hasher_os_str(&mut hasher, manifest_canon.as_os_str());
    hasher.update([0u8]);
    if let Some(cwd) = cwd_canon {
        hasher.update(b"cwd=");
        update_hasher_os_str(&mut hasher, cwd.as_os_str());
    }
    hasher.update([0u8]);
    hasher.update((flags.len() as u64).to_le_bytes());
    for flag in flags {
        hasher.update(flag.as_bytes());
        hasher.update([0u8]);
    }
    if let Some(dir) = target_dir_override {
        hasher.update(b"target-override=");
        let canon = canonicalize_clean(dir);
        update_hasher_os_str(&mut hasher, canon.as_os_str());
    }
    hasher.update([0u8]);
    if let Some(home) = cargo_home {
        hasher.update(b"cargo-home=");
        update_hasher_os_str(&mut hasher, home.as_os_str());
    }
    hasher.update([0u8]);
    hasher.update((env_map.len() as u64).to_le_bytes());
    for (name, val) in env_map {
        update_hasher_os_str(&mut hasher, name);
        hasher.update(b"=");
        update_hasher_os_str(&mut hasher, val);
        hasher.update([0u8]);
    }
    let digest: [u8; 32] = hasher.finalize().into();
    Sha256Hex::from_digest_bytes(&digest)
}

/// Resolves the logical package/manifest directory of `raw_manifest` without following a symlink
/// on the `Cargo.toml` file itself (matching Cargo's own directory resolution for `src/`,
/// `target/`, `.cargo/config.toml`, and enclosing workspace discovery).
fn logical_parent_dir(raw_manifest: &Path) -> Option<PathBuf> {
    raw_manifest.parent().map(canonicalize_clean)
}

fn collect_candidate_target_dirs(
    manifest_raw: &Path,
    target_dir_override: Option<&Path>,
    cwd: Option<&Path>,
    env_map: &BTreeMap<OsString, OsString>,
) -> Vec<PathBuf> {
    if let Some(dir) = target_dir_override {
        return vec![dir.to_path_buf()];
    }
    // `CARGO_TARGET_DIR` takes precedence over `CARGO_BUILD_TARGET_DIR`.
    if let Some(dir) = env_map
        .get(OsStr::new("CARGO_TARGET_DIR"))
        .or_else(|| env_map.get(OsStr::new("CARGO_BUILD_TARGET_DIR")))
    {
        return vec![resolve_against_cwd(Path::new(dir), cwd)];
    }

    let Some(manifest_dir) = logical_parent_dir(manifest_raw) else {
        return Vec::new();
    };
    let ws_root = find_enclosing_workspace_root(&manifest_dir);
    let mut dirs = vec![ws_root.join("target")];
    if ws_root != manifest_dir {
        dirs.push(manifest_dir.join("target"));
    }
    dirs
}

fn find_enclosing_workspace_root(manifest_dir: &Path) -> PathBuf {
    let mut cursor = manifest_dir.to_path_buf();
    loop {
        let toml_path = cursor.join("Cargo.toml");
        if toml_path.is_file() {
            if let Ok(text) = fs::read_to_string(&toml_path) {
                if has_workspace_header(&text) {
                    return cursor;
                }
            }
        }
        if !cursor.pop() {
            return manifest_dir.to_path_buf();
        }
    }
}

fn has_workspace_header(toml_text: &str) -> bool {
    crate::cargo_config::parse_workspace_manifest_toml(toml_text)
        .is_some_and(|parsed| parsed.has_workspace)
}

fn insert_expectation(
    map: &mut BTreeMap<PathBuf, StampExpectation>,
    path: PathBuf,
    exp: StampExpectation,
) {
    // Prefer stricter expectations when duplicated, and combine `Dir`/`DirOrAbsent` with
    // `AutoTargetDir` so a package's `src/` that is also an ancestor of a workspace member
    // (e.g. `members = ["src/common"]`) watches both `src/` entries and `src/bin/*` auto-targets.
    map.entry(path)
        .and_modify(|existing| {
            *existing = match (*existing, exp) {
                (StampExpectation::File, _) | (_, StampExpectation::File) => StampExpectation::File,
                (StampExpectation::DirAndAutoTargetDir, _)
                | (_, StampExpectation::DirAndAutoTargetDir)
                | (StampExpectation::Dir, StampExpectation::AutoTargetDir)
                | (StampExpectation::AutoTargetDir, StampExpectation::Dir)
                | (StampExpectation::Dir, StampExpectation::DirOrAbsentAndAutoTargetDir)
                | (StampExpectation::DirOrAbsentAndAutoTargetDir, StampExpectation::Dir) => {
                    StampExpectation::DirAndAutoTargetDir
                }
                (StampExpectation::DirOrAbsentAndAutoTargetDir, _)
                | (_, StampExpectation::DirOrAbsentAndAutoTargetDir)
                | (StampExpectation::DirOrAbsent, StampExpectation::AutoTargetDir)
                | (StampExpectation::AutoTargetDir, StampExpectation::DirOrAbsent) => {
                    StampExpectation::DirOrAbsentAndAutoTargetDir
                }
                (StampExpectation::Dir, _) | (_, StampExpectation::Dir) => StampExpectation::Dir,
                (StampExpectation::AutoTargetDir, _) | (_, StampExpectation::AutoTargetDir) => {
                    StampExpectation::AutoTargetDir
                }
                (a, _) => a,
            };
        })
        .or_insert(exp);
}

fn watch_cargo_config_ancestors(
    watched: &mut BTreeMap<PathBuf, StampExpectation>,
    start_dirs: &[&Path],
    cargo_home: Option<&Path>,
) -> Option<()> {
    let mut root_configs: BTreeSet<PathBuf> = BTreeSet::new();
    for dir in start_dirs {
        collect_cargo_config_ancestor_candidates(dir, &mut root_configs);
    }
    if let Some(home_path) = cargo_home {
        root_configs.insert(resolve_cargo_config_stamp_path(
            &home_path.join("config.toml"),
        ));
        root_configs.insert(resolve_cargo_config_stamp_path(&home_path.join("config")));
    }

    walk_cargo_config_includes_fail_closed(&root_configs, |path, optional| {
        match fs::metadata(path) {
            Ok(meta) if meta.is_file() => {
                insert_expectation(watched, path.to_path_buf(), StampExpectation::File);
                Some(ConfigPresence::File)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound && optional => {
                insert_expectation(watched, path.to_path_buf(), StampExpectation::FileOrAbsent);
                Some(ConfigPresence::Absent)
            }
            _ => None,
        }
    })?;
    Some(())
}

fn watch_auto_target_dir_and_subdirs(
    watched: &mut BTreeMap<PathBuf, StampExpectation>,
    dir: PathBuf,
) {
    let is_dir = dir.is_dir();
    insert_expectation(watched, dir.clone(), StampExpectation::DirOrAbsent);
    if is_dir {
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                    insert_expectation(watched, entry.path(), StampExpectation::Dir);
                }
            }
        }
    }
}

/// Extracts `[workspace]` `members = [...]` string patterns from `toml_text` via the fail-closed
/// TOML scanner in [`crate::cargo_config::parse_workspace_manifest_toml`].
fn parse_workspace_member_patterns(toml_text: &str) -> std::result::Result<Vec<String>, ()> {
    crate::cargo_config::parse_workspace_manifest_toml(toml_text)
        .map(|parsed| parsed.members)
        .ok_or(())
}

fn segment_has_glob_meta(seg: &str) -> bool {
    seg.bytes().any(|b| matches!(b, b'*' | b'?' | b'['))
}

fn glob_segment_matches(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < t.len() {
        if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if pi < p.len() && p[pi] == '?' {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '[' {
            if let Some((matched, next_pi)) = match_char_class(&p, pi, t[ti]) {
                if matched {
                    pi = next_pi;
                    ti += 1;
                    continue;
                }
            }
            if let Some(sp) = star_pi {
                star_ti += 1;
                ti = star_ti;
                pi = sp + 1;
            } else {
                return false;
            }
        } else if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if let Some(sp) = star_pi {
            star_ti += 1;
            ti = star_ti;
            pi = sp + 1;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn match_char_class(p: &[char], start: usize, ch: char) -> Option<(bool, usize)> {
    let mut i = start + 1;
    if i >= p.len() {
        return None;
    }
    // Match Cargo's `glob` crate semantics: `[!...]` negates, while `[^...]` matches literal `^`.
    let negate = p[i] == '!';
    if negate {
        i += 1;
    }
    let mut matched = false;
    let first = i;
    while i < p.len() {
        if p[i] == ']' && i > first {
            return Some((if negate { !matched } else { matched }, i + 1));
        }
        if i + 2 < p.len() && p[i + 1] == '-' && p[i + 2] != ']' {
            if ch >= p[i] && ch <= p[i + 2] {
                matched = true;
            }
            i += 3;
        } else {
            if ch == p[i] {
                matched = true;
            }
            i += 1;
        }
    }
    None
}

/// Watches every directory traversed by `[workspace] members` globs in `ws_root/Cargo.toml` so
/// adding a new package under a multi-level glob (e.g. `crates/*/sub` inside an already-existing
/// empty `crates/b` directory) immediately invalidates the metadata cache.
fn watch_workspace_member_globs(
    watched: &mut BTreeMap<PathBuf, StampExpectation>,
    ws_root: &Path,
) -> Option<()> {
    let ws_toml = ws_root.join("Cargo.toml");
    let toml_text = fs::read_to_string(&ws_toml).ok()?;
    let patterns = parse_workspace_member_patterns(&toml_text).ok()?;
    if patterns.is_empty() {
        return Some(());
    }

    let mut dir_budget = MAX_GLOB_WATCH_DIRS;
    let mut work: Vec<(PathBuf, Vec<&str>)> = Vec::new();
    for pat in &patterns {
        let trimmed = pat.trim_end_matches(['/', '\\']);
        if trimmed.is_empty() || trimmed == "." {
            continue;
        }
        if Path::new(trimmed).is_absolute()
            || trimmed.starts_with('/')
            || trimmed.starts_with('\\')
            || (trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':')
        {
            return None;
        }
        let segs: Vec<&str> = trimmed
            .split(['/', '\\'])
            .filter(|s| !s.is_empty() && *s != ".")
            .collect();
        if segs.contains(&"..") {
            return None;
        }
        work.push((ws_root.to_path_buf(), segs));
    }

    while let Some((dir, segs)) = work.pop() {
        if dir_budget == 0 {
            return None;
        }
        dir_budget -= 1;

        match fs::metadata(&dir) {
            Ok(meta) if meta.is_dir() => {
                insert_expectation(watched, dir.clone(), StampExpectation::Dir);
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                insert_expectation(watched, dir, StampExpectation::DirOrAbsent);
                continue;
            }
            Ok(_) => continue,
            Err(_) => return None,
        }

        let Some((&head, tail)) = segs.split_first() else {
            insert_expectation(
                watched,
                dir.join("Cargo.toml"),
                StampExpectation::FileOrAbsent,
            );
            continue;
        };

        if head == "**" {
            work.push((dir.clone(), tail.to_vec()));
            let entries = fs::read_dir(&dir).ok()?;
            for entry in entries {
                let entry = entry.ok()?;
                let name = entry.file_name();
                let name_str = name.to_str()?;
                if name_str == ".git" {
                    continue;
                }
                let child = entry.path();
                if dir == ws_root && name_str == "target" && child.join("CACHEDIR.TAG").is_file() {
                    continue;
                }
                if fs::metadata(&child).is_ok_and(|m| m.is_dir()) {
                    work.push((child, segs.clone()));
                }
            }
        } else if segment_has_glob_meta(head) {
            let entries = fs::read_dir(&dir).ok()?;
            for entry in entries {
                let entry = entry.ok()?;
                let name = entry.file_name();
                let name_str = name.to_str()?;
                if glob_segment_matches(head, name_str) {
                    let child = entry.path();
                    if fs::metadata(&child).is_ok_and(|m| m.is_dir()) {
                        work.push((child, tail.to_vec()));
                    }
                }
            }
        } else {
            let child = dir.join(head);
            work.push((child, tail.to_vec()));
        }
    }

    Some(())
}

fn watch_package_auto_target_dirs(
    watched: &mut BTreeMap<PathBuf, StampExpectation>,
    pkg_dir: &Path,
) {
    insert_expectation(
        watched,
        pkg_dir.join("src"),
        StampExpectation::AutoTargetDir,
    );
    for extra_dir in ["tests", "benches", "examples"] {
        watch_auto_target_dir_and_subdirs(watched, pkg_dir.join(extra_dir));
    }
}

fn collect_pre_run_stamps(
    manifest_raw: &Path,
    manifest_canon: &Path,
    cwd_canon: Option<&Path>,
    cargo_home: Option<&Path>,
    _before_run: SystemTime,
) -> Option<Vec<PathStamp>> {
    let mut watched: BTreeMap<PathBuf, StampExpectation> = BTreeMap::new();
    insert_expectation(
        &mut watched,
        manifest_raw.to_path_buf(),
        StampExpectation::File,
    );
    insert_expectation(
        &mut watched,
        manifest_canon.to_path_buf(),
        StampExpectation::File,
    );

    let manifest_dir = logical_parent_dir(manifest_raw);
    let ws_root = manifest_dir
        .as_deref()
        .map(find_enclosing_workspace_root)
        .unwrap_or_else(|| manifest_canon.to_path_buf());
    let ws_toml = ws_root.join("Cargo.toml");
    if ws_toml.is_file() {
        insert_expectation(&mut watched, ws_toml, StampExpectation::File);
        insert_expectation(
            &mut watched,
            ws_root.join("Cargo.lock"),
            StampExpectation::FileOrAbsent,
        );
        watch_workspace_member_globs(&mut watched, &ws_root)?;
    }

    // Snapshot auto-target discovery directories for `manifest_dir`, `ws_root`, and any existing
    // workspace member directories discovered from `[workspace] members` globs so adding a new
    // binary/example/member mid-run cannot poison the newly persisted cache entry.
    let mut pkg_dirs_to_watch: BTreeSet<PathBuf> = BTreeSet::new();
    if let Some(dir) = manifest_dir.as_ref() {
        pkg_dirs_to_watch.insert(dir.clone());
    }
    if ws_root.join("Cargo.toml").is_file() {
        pkg_dirs_to_watch.insert(ws_root.clone());
    }
    for (path, exp) in &watched {
        if *exp == StampExpectation::FileOrAbsent
            && path.file_name() == Some(OsStr::new("Cargo.toml"))
            && path.is_file()
        {
            if let Some(parent) = path.parent() {
                pkg_dirs_to_watch.insert(parent.to_path_buf());
            }
        }
    }
    for pkg_dir in pkg_dirs_to_watch {
        if pkg_dir.is_dir() {
            insert_expectation(&mut watched, pkg_dir.clone(), StampExpectation::Dir);
            let mut cursor = pkg_dir.parent();
            while let Some(ancestor) = cursor {
                if !ancestor.starts_with(&ws_root) {
                    break;
                }
                insert_expectation(&mut watched, ancestor.to_path_buf(), StampExpectation::Dir);
                if ancestor == ws_root {
                    break;
                }
                cursor = ancestor.parent();
            }
        }
        watch_package_auto_target_dirs(&mut watched, &pkg_dir);
    }

    let mut config_start_dirs: Vec<&Path> = Vec::with_capacity(3);
    if let Some(dir) = manifest_dir.as_deref() {
        config_start_dirs.push(dir);
    }
    config_start_dirs.push(&ws_root);
    if let Some(cwd_dir) = cwd_canon {
        config_start_dirs.push(cwd_dir);
    }
    watch_cargo_config_ancestors(&mut watched, &config_start_dirs, cargo_home)?;

    // Capture exact pre-run snapshots (including sorted directory entries for `Dir` via
    // `UNIX_EPOCH` as `before_run` so `is_settled` is false and `racy_entries` is always recorded).
    let mut stamps = Vec::with_capacity(watched.len());
    for (path, expectation) in watched {
        capture_stamps_into(&mut stamps, path, expectation, UNIX_EPOCH)?;
    }
    Some(stamps)
}

fn pre_run_stamps_unchanged(pre_stamps: &[PathStamp]) -> bool {
    for stamp in pre_stamps {
        match &stamp.kind {
            StampKind::Absent => match fs::metadata(&stamp.path) {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                _ => return false,
            },
            StampKind::File {
                len,
                mtime_secs,
                mtime_nanos,
                canonical_path,
                sha256,
            } => {
                let Ok(meta) = fs::metadata(&stamp.path) else {
                    return false;
                };
                if !meta.is_file() || meta.len() != *len {
                    return false;
                }
                let Ok(since_epoch) = meta
                    .modified()
                    .ok()
                    .and_then(|m| m.duration_since(UNIX_EPOCH).ok())
                    .ok_or(())
                else {
                    return false;
                };
                if since_epoch.as_secs() != *mtime_secs
                    || since_epoch.subsec_nanos() != *mtime_nanos
                {
                    return false;
                }
                if canonicalize_clean(&stamp.path) != *canonical_path {
                    return false;
                }
                let Ok(actual_sha) = mires_config::sha256_file(&stamp.path) else {
                    return false;
                };
                if actual_sha.as_str() != sha256.as_str() {
                    return false;
                }
            }
            StampKind::Dir {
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
                let Ok(since_epoch) = meta
                    .modified()
                    .ok()
                    .and_then(|m| m.duration_since(UNIX_EPOCH).ok())
                    .ok_or(())
                else {
                    return false;
                };
                if since_epoch.as_secs() != *mtime_secs
                    || since_epoch.subsec_nanos() != *mtime_nanos
                {
                    return false;
                }
                if let Some(expected_entries) = racy_entries {
                    let Some(actual_entries) = read_sorted_dir_entry_names(&stamp.path) else {
                        return false;
                    };
                    if actual_entries != *expected_entries {
                        return false;
                    }
                }
            }
            StampKind::AutoTargetDir { targets } => {
                let Some(actual_targets) = scan_src_auto_targets(&stamp.path) else {
                    return false;
                };
                if actual_targets != *targets {
                    return false;
                }
            }
        }
    }
    true
}

fn dir_mtime_is_racy(dir: &Path, pre_run_wall: SystemTime, before_run: SystemTime) -> bool {
    let Ok(meta) = fs::metadata(dir) else {
        return false;
    };
    let Ok(modified) = meta.modified() else {
        return true;
    };
    if modified > pre_run_wall {
        return true;
    }
    !before_run
        .duration_since(modified)
        .is_ok_and(|age| age >= RACY_MTIME_WINDOW)
}

fn any_stamp_potentially_racy(
    stamps: &[PathStamp],
    pre_stamps: &[PathStamp],
    created_target_in_parent: Option<&(PathBuf, String)>,
    pre_run_wall: SystemTime,
    before_run: SystemTime,
) -> bool {
    let Ok(wall_since_epoch) = pre_run_wall.duration_since(UNIX_EPOCH) else {
        return true;
    };
    let wall_key = (wall_since_epoch.as_secs(), wall_since_epoch.subsec_nanos());
    let stamp_tag = |kind: &StampKind| -> u8 {
        match kind {
            StampKind::Absent => 0,
            StampKind::File { .. } => 1,
            StampKind::Dir { .. } => 2,
            StampKind::AutoTargetDir { .. } => 3,
        }
    };
    let mut snapshotted: BTreeMap<(PathBuf, u8), &PathStamp> = BTreeMap::new();
    for s in pre_stamps {
        let tag = stamp_tag(&s.kind);
        snapshotted.insert((s.path.clone(), tag), s);
        let canon = canonicalize_clean(&s.path);
        snapshotted.entry((canon, tag)).or_insert(s);
    }

    stamps.iter().any(|stamp| {
        let tag = stamp_tag(&stamp.kind);
        let pre_match = snapshotted
            .get(&(stamp.path.clone(), tag))
            .copied()
            .or_else(|| {
                snapshotted
                    .get(&(canonicalize_clean(&stamp.path), tag))
                    .copied()
            });
        let was_snapshotted = pre_match.is_some();
        match &stamp.kind {
            StampKind::File {
                mtime_secs,
                mtime_nanos,
                ..
            } => {
                if (*mtime_secs, *mtime_nanos) > wall_key {
                    return true;
                }
                if !was_snapshotted {
                    let mtime = UNIX_EPOCH + Duration::new(*mtime_secs, *mtime_nanos);
                    if !before_run
                        .duration_since(mtime)
                        .is_ok_and(|age| age >= RACY_MTIME_WINDOW)
                    {
                        return true;
                    }
                }
                false
            }
            StampKind::Dir {
                mtime_secs,
                mtime_nanos,
                ..
            } => {
                let bumped_by_target_create =
                    created_target_in_parent.is_some_and(|(parent, target_name)| {
                        parent == &stamp.path
                            && pre_match.is_some_and(|pre| match &pre.kind {
                                StampKind::Dir {
                                    racy_entries: Some(pre_entries),
                                    ..
                                } => {
                                    read_sorted_dir_entry_names(&stamp.path).is_some_and(|actual| {
                                        let mut expected = pre_entries.clone();
                                        if !expected.iter().any(|e| e == target_name) {
                                            expected.push(target_name.clone());
                                            expected.sort();
                                        }
                                        actual == expected
                                    })
                                }
                                _ => false,
                            })
                    });
                if bumped_by_target_create {
                    return false;
                }
                if (*mtime_secs, *mtime_nanos) > wall_key {
                    return true;
                }
                if !was_snapshotted {
                    let mtime = UNIX_EPOCH + Duration::new(*mtime_secs, *mtime_nanos);
                    if !before_run
                        .duration_since(mtime)
                        .is_ok_and(|age| age >= RACY_MTIME_WINDOW)
                    {
                        return true;
                    }
                }
                false
            }
            StampKind::AutoTargetDir { .. } => {
                if was_snapshotted {
                    return false;
                }
                dir_mtime_is_racy(&stamp.path, pre_run_wall, before_run)
                    || dir_mtime_is_racy(&stamp.path.join("bin"), pre_run_wall, before_run)
            }
            StampKind::Absent => false,
        }
    })
}

fn collect_stamps(
    manifest_raw: &Path,
    manifest_canon: &Path,
    cwd_canon: Option<&Path>,
    summary: &CacheableMetaSummary,
    need_dep_graph: bool,
    cargo_home: Option<&Path>,
    before_run: SystemTime,
) -> Option<Vec<PathStamp>> {
    let mut watched: BTreeMap<PathBuf, StampExpectation> = BTreeMap::new();

    insert_expectation(
        &mut watched,
        manifest_raw.to_path_buf(),
        StampExpectation::File,
    );
    insert_expectation(
        &mut watched,
        manifest_canon.to_path_buf(),
        StampExpectation::File,
    );

    let ws_root_raw = &summary.workspace_root;
    let ws_root = canonicalize_clean(ws_root_raw);
    insert_expectation(
        &mut watched,
        ws_root_raw.join("Cargo.toml"),
        StampExpectation::File,
    );
    insert_expectation(
        &mut watched,
        ws_root.join("Cargo.toml"),
        StampExpectation::File,
    );
    insert_expectation(
        &mut watched,
        ws_root.join("Cargo.lock"),
        StampExpectation::FileOrAbsent,
    );
    watch_workspace_member_globs(&mut watched, &ws_root)?;

    // Track `.cargo/config.toml` and `.cargo/config` (plus all recursive `include` directives)
    // along `manifest_raw`'s logical directory, `ws_root`, and `cwd` ancestor chains as well as
    // `$CARGO_HOME`.
    let manifest_dir = logical_parent_dir(manifest_raw);
    let mut config_start_dirs: Vec<&Path> = Vec::with_capacity(3);
    if let Some(dir) = manifest_dir.as_deref() {
        config_start_dirs.push(dir);
    }
    config_start_dirs.push(&ws_root);
    if let Some(cwd_dir) = cwd_canon {
        config_start_dirs.push(cwd_dir);
    }
    watch_cargo_config_ancestors(&mut watched, &config_start_dirs, cargo_home)?;

    for pkg in &summary.packages {
        if need_dep_graph && pkg.source.is_some() {
            continue;
        }
        // Watch BOTH the original (potentially symlinked) manifest path reported by Cargo and its
        // canonicalized target so retargeting a member `Cargo.toml` symlink always invalidates.
        // Resolve the package directory from the raw manifest's logical parent so a symlinked
        // `Cargo.toml` still watches the package's actual `src/`, `tests/`, `examples/`, and
        // `benches/` directories rather than the symlink target's directory.
        let pkg_manifest_raw = pkg.manifest_path.clone();
        let pkg_manifest = canonicalize_clean(&pkg.manifest_path);
        insert_expectation(&mut watched, pkg_manifest_raw, StampExpectation::File);
        insert_expectation(&mut watched, pkg_manifest, StampExpectation::File);

        let Some(pkg_dir) = logical_parent_dir(&pkg.manifest_path) else {
            continue;
        };
        insert_expectation(&mut watched, pkg_dir.clone(), StampExpectation::Dir);

        // Track every ancestor directory inside `ws_root` to detect newly added glob members
        // including nested globs such as `crates/*/sub`.
        let mut cursor = pkg_dir.parent();
        while let Some(ancestor) = cursor {
            if !ancestor.starts_with(&ws_root) {
                break;
            }
            insert_expectation(&mut watched, ancestor.to_path_buf(), StampExpectation::Dir);
            if ancestor == ws_root {
                break;
            }
            cursor = ancestor.parent();
        }

        // Track target auto-discovery directories: `src/` (via AutoTargetDir so editor atomic
        // saves of `src/lib.rs` or other source files never thrash metadata cache while adding or
        // removing `src/lib.rs`, `src/main.rs`, or `src/bin/*` still invalidates immediately),
        // plus `tests/*/`, `benches/*/`, `examples/*/`.
        watch_package_auto_target_dirs(&mut watched, &pkg_dir);
    }

    let mut stamps = Vec::with_capacity(watched.len());
    for (path, expectation) in watched {
        capture_stamps_into(&mut stamps, path, expectation, before_run)?;
    }
    Some(stamps)
}

fn capture_stamps_into(
    out: &mut Vec<PathStamp>,
    path: PathBuf,
    expectation: StampExpectation,
    before_run: SystemTime,
) -> Option<()> {
    match expectation {
        StampExpectation::DirAndAutoTargetDir => {
            out.push(capture_stamp(
                path.clone(),
                StampExpectation::Dir,
                before_run,
            )?);
            out.push(capture_stamp(
                path,
                StampExpectation::AutoTargetDir,
                before_run,
            )?);
            Some(())
        }
        StampExpectation::DirOrAbsentAndAutoTargetDir => {
            out.push(capture_stamp(
                path.clone(),
                StampExpectation::DirOrAbsent,
                before_run,
            )?);
            out.push(capture_stamp(
                path,
                StampExpectation::AutoTargetDir,
                before_run,
            )?);
            Some(())
        }
        other => {
            out.push(capture_stamp(path, other, before_run)?);
            Some(())
        }
    }
}

fn capture_stamp(
    path: PathBuf,
    expectation: StampExpectation,
    before_run: SystemTime,
) -> Option<PathStamp> {
    if expectation == StampExpectation::AutoTargetDir {
        let targets = scan_src_auto_targets(&path)?;
        return Some(PathStamp {
            path,
            kind: StampKind::AutoTargetDir { targets },
        });
    }
    match fs::metadata(&path) {
        Ok(meta) => {
            let modified = meta.modified().ok()?;
            let since_epoch = modified.duration_since(UNIX_EPOCH).ok()?;
            let mtime_secs = since_epoch.as_secs();
            let mtime_nanos = since_epoch.subsec_nanos();
            let is_settled = before_run
                .duration_since(modified)
                .is_ok_and(|age| age >= RACY_MTIME_WINDOW);

            if meta.is_file() {
                if matches!(expectation, StampExpectation::Dir) {
                    return None;
                }
                let canonical_path = canonicalize_clean(&path);
                let digest = mires_config::sha256_file(&path).ok()?;
                Some(PathStamp {
                    path,
                    kind: StampKind::File {
                        len: meta.len(),
                        mtime_secs,
                        mtime_nanos,
                        canonical_path,
                        sha256: digest.as_str().to_owned(),
                    },
                })
            } else if meta.is_dir() {
                if matches!(expectation, StampExpectation::File) {
                    return None;
                }
                let racy_entries = if is_settled {
                    None
                } else {
                    Some(read_sorted_dir_entry_names(&path)?)
                };
                Some(PathStamp {
                    path,
                    kind: StampKind::Dir {
                        mtime_secs,
                        mtime_nanos,
                        racy_entries,
                    },
                })
            } else {
                None
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => match expectation {
            StampExpectation::FileOrAbsent | StampExpectation::DirOrAbsent => Some(PathStamp {
                path,
                kind: StampKind::Absent,
            }),
            StampExpectation::File
            | StampExpectation::Dir
            | StampExpectation::AutoTargetDir
            | StampExpectation::DirAndAutoTargetDir
            | StampExpectation::DirOrAbsentAndAutoTargetDir => None,
        },
        Err(_) => None,
    }
}

fn read_sorted_dir_entry_names(dir: &Path) -> Option<Vec<String>> {
    let entries = fs::read_dir(dir).ok()?;
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.ok()?;
        let name = entry.file_name().to_str()?.to_owned();
        names.push(name);
    }
    names.sort();
    Some(names)
}

fn stamps_still_valid(stamps: &[PathStamp], now: SystemTime) -> bool {
    for stamp in stamps {
        match &stamp.kind {
            StampKind::Absent => match fs::metadata(&stamp.path) {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                _ => return false,
            },
            StampKind::File {
                len,
                mtime_secs,
                mtime_nanos,
                canonical_path,
                sha256,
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
                if now.duration_since(modified).is_err() {
                    // File mtime is in the future relative to `now`: fail closed.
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
                if canonicalize_clean(&stamp.path) != *canonical_path {
                    return false;
                }
                let Ok(actual_sha) = mires_config::sha256_file(&stamp.path) else {
                    return false;
                };
                if actual_sha.as_str() != sha256.as_str() {
                    return false;
                }
            }
            StampKind::Dir {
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
                    let Some(actual_entries) = read_sorted_dir_entry_names(&stamp.path) else {
                        return false;
                    };
                    if actual_entries != *expected_entries {
                        return false;
                    }
                }
            }
            StampKind::AutoTargetDir { targets } => {
                let Some(actual_targets) = scan_src_auto_targets(&stamp.path) else {
                    return false;
                };
                if actual_targets != *targets {
                    return false;
                }
            }
        }
    }
    true
}
