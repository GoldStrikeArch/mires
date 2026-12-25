//! Fail-closed disk cache for `cargo metadata --format-version=1` JSON output.
//!
//! Stores cached metadata JSON under `<target_dir>/mires-meta-cache/` keyed on the canonical
//! manifest path, exact `cargo metadata` flags, Cargo environment overrides, and filesystem
//! stat stamps for the workspace manifest, lockfile, `.cargo/config(.toml)` chain, every
//! workspace member's `Cargo.toml`, and member package/target auto-discovery directories.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mires_config::Sha256Hex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::Result;
use crate::util::{canonicalize_clean, write_file_atomic};

const META_CACHE_SCHEMA: u32 = 2;
const META_CACHE_DIR_NAME: &str = "mires-meta-cache";
const RACY_MTIME_WINDOW: Duration = Duration::from_secs(2);

fn collect_metadata_env() -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (k, v) in env::vars() {
        if v.is_empty() {
            continue;
        }
        if k.starts_with("CARGO_") || k == "RUSTUP_TOOLCHAIN" || k == "RUSTC" {
            out.insert(k, v);
        }
    }
    out
}

fn default_cargo_home_dir() -> Option<PathBuf> {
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
        /// Populated only when the file was modified within `RACY_MTIME_WINDOW` of cache
        /// creation so rapid back-to-back edits with identical length/mtime never hit stale cache.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        racy_sha256: Option<String>,
    },
    Dir {
        mtime_secs: u64,
        mtime_nanos: u32,
        /// Populated only when the directory was modified within `RACY_MTIME_WINDOW` of cache
        /// creation so newly added/removed entries within the same filesystem tick invalidate.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        racy_entries: Option<Vec<String>>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StampExpectation {
    File,
    FileOrAbsent,
    Dir,
    DirOrAbsent,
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
    env_map: &BTreeMap<String, String>,
    default_cargo_home: Option<&Path>,
    now: SystemTime,
    run_fn: F,
) -> Result<Vec<u8>>
where
    F: FnOnce() -> Result<Vec<u8>>,
{
    let Some(manifest_canon) = resolve_manifest_path(req.manifest_path, cwd) else {
        return run_fn();
    };
    let cwd_canon = cwd.map(canonicalize_clean);

    let resolved_target_override = req
        .target_dir_override
        .map(|dir| resolve_against_cwd(dir, cwd));
    let cargo_home = env_map
        .get("CARGO_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| default_cargo_home.map(Path::to_path_buf));
    let cache_key = compute_cache_key(
        &manifest_canon,
        cwd_canon.as_deref(),
        req.flags,
        resolved_target_override.as_deref(),
        cargo_home.as_deref(),
        env_map,
    );
    let cache_filename = format!("{}.json", &cache_key.as_str()[..24]);

    let candidate_target_dirs = collect_candidate_target_dirs(
        &manifest_canon,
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

    let before_run = now;
    let stdout = run_fn()?;

    if let Ok(metadata_json) = String::from_utf8(stdout.clone()) {
        if let Ok(summary) = serde_json::from_str::<CacheableMetaSummary>(&metadata_json) {
            let lock_missing_for_dep_graph =
                req.need_dep_graph && !summary.workspace_root.join("Cargo.lock").is_file();
            if !lock_missing_for_dep_graph {
                let write_target_dir =
                    resolved_target_override.unwrap_or_else(|| summary.target_directory.clone());
                if req.allow_create_target_dir || write_target_dir.is_dir() {
                    let cache_dir = write_target_dir.join(META_CACHE_DIR_NAME);
                    // Create the cache directory *before* capturing directory mtimes so creating
                    // `<workspace_root>/target/mires-meta-cache/` does not immediately invalidate
                    // the newly captured `workspace_root` / package directory stamp.
                    if fs::create_dir_all(&cache_dir).is_ok() {
                        if let Some(stamps) = collect_stamps(
                            &manifest_canon,
                            cwd_canon.as_deref(),
                            &summary,
                            req.need_dep_graph,
                            cargo_home.as_deref(),
                            before_run,
                        ) {
                            let entry = MetadataCacheEntry {
                                schema: META_CACHE_SCHEMA,
                                cache_key: cache_key.as_str().to_owned(),
                                stamps,
                                metadata_json,
                            };
                            if let Ok(serialized) = serde_json::to_vec(&entry) {
                                let cache_file = cache_dir.join(&cache_filename);
                                if write_file_atomic(&cache_file, &serialized).is_err() {
                                    // Best-effort cache persistence; ignore read-only target dirs.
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

fn resolve_manifest_path(explicit: Option<&Path>, cwd: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        let resolved = resolve_against_cwd(path, cwd);
        return resolved.is_file().then(|| canonicalize_clean(&resolved));
    }
    let mut cursor = cwd?.to_path_buf();
    loop {
        let candidate = cursor.join("Cargo.toml");
        if candidate.is_file() {
            return Some(canonicalize_clean(&candidate));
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
    manifest_canon: &Path,
    cwd_canon: Option<&Path>,
    flags: &[String],
    target_dir_override: Option<&Path>,
    cargo_home: Option<&Path>,
    env_map: &BTreeMap<String, String>,
) -> Sha256Hex {
    let mut hasher = Sha256::new();
    hasher.update(b"mires-cargo-meta-cache-v2\0");
    hasher.update(manifest_canon.to_string_lossy().as_bytes());
    hasher.update([0u8]);
    if let Some(cwd) = cwd_canon {
        hasher.update(b"cwd=");
        hasher.update(cwd.to_string_lossy().as_bytes());
    }
    hasher.update([0u8]);
    hasher.update((flags.len() as u64).to_le_bytes());
    for flag in flags {
        hasher.update(flag.as_bytes());
        hasher.update([0u8]);
    }
    if let Some(dir) = target_dir_override {
        hasher.update(b"target-override=");
        hasher.update(canonicalize_clean(dir).to_string_lossy().as_bytes());
    }
    hasher.update([0u8]);
    if let Some(home) = cargo_home {
        hasher.update(b"cargo-home=");
        hasher.update(home.to_string_lossy().as_bytes());
    }
    hasher.update([0u8]);
    hasher.update((env_map.len() as u64).to_le_bytes());
    for (name, val) in env_map {
        hasher.update(name.as_bytes());
        hasher.update(b"=");
        hasher.update(val.as_bytes());
        hasher.update([0u8]);
    }
    let digest: [u8; 32] = hasher.finalize().into();
    Sha256Hex::from_digest_bytes(&digest)
}

fn collect_candidate_target_dirs(
    manifest_canon: &Path,
    target_dir_override: Option<&Path>,
    cwd: Option<&Path>,
    env_map: &BTreeMap<String, String>,
) -> Vec<PathBuf> {
    if let Some(dir) = target_dir_override {
        return vec![dir.to_path_buf()];
    }
    // `CARGO_TARGET_DIR` takes precedence over `CARGO_BUILD_TARGET_DIR`.
    if let Some(dir) = env_map
        .get("CARGO_TARGET_DIR")
        .or_else(|| env_map.get("CARGO_BUILD_TARGET_DIR"))
        .map(String::as_str)
    {
        return vec![resolve_against_cwd(Path::new(dir), cwd)];
    }

    let Some(manifest_dir) = manifest_canon.parent() else {
        return Vec::new();
    };
    let ws_root = find_enclosing_workspace_root(manifest_dir);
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
    toml_text.lines().any(|line| {
        let trimmed = line.trim_start();
        trimmed == "[workspace]"
            || trimmed.starts_with("[workspace]")
            || trimmed.starts_with("[workspace.")
            || trimmed.starts_with("[workspace ")
    })
}

fn insert_expectation(
    map: &mut BTreeMap<PathBuf, StampExpectation>,
    path: PathBuf,
    exp: StampExpectation,
) {
    // Prefer stricter expectations (File > FileOrAbsent, Dir > DirOrAbsent) when duplicated.
    map.entry(path)
        .and_modify(|existing| {
            *existing = match (*existing, exp) {
                (StampExpectation::File, _) | (_, StampExpectation::File) => StampExpectation::File,
                (StampExpectation::Dir, _) | (_, StampExpectation::Dir) => StampExpectation::Dir,
                (a, _) => a,
            };
        })
        .or_insert(exp);
}

fn watch_cargo_config_ancestors(
    watched: &mut BTreeMap<PathBuf, StampExpectation>,
    start_dir: &Path,
) {
    let mut dir = start_dir.to_path_buf();
    loop {
        let cargo_dir = dir.join(".cargo");
        insert_expectation(
            watched,
            cargo_dir.join("config.toml"),
            StampExpectation::FileOrAbsent,
        );
        insert_expectation(
            watched,
            cargo_dir.join("config"),
            StampExpectation::FileOrAbsent,
        );
        if !dir.pop() {
            break;
        }
    }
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

fn collect_stamps(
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
        manifest_canon.to_path_buf(),
        StampExpectation::File,
    );

    let ws_root = canonicalize_clean(&summary.workspace_root);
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

    // Track `.cargo/config.toml` and `.cargo/config` along both `manifest_canon` and `cwd`
    // ancestor chains, plus `$CARGO_HOME` (or default `$HOME/.cargo`).
    if let Some(dir) = manifest_canon.parent() {
        watch_cargo_config_ancestors(&mut watched, dir);
    }
    if let Some(cwd_dir) = cwd_canon {
        watch_cargo_config_ancestors(&mut watched, cwd_dir);
    }
    if let Some(home_path) = cargo_home {
        insert_expectation(
            &mut watched,
            home_path.join("config.toml"),
            StampExpectation::FileOrAbsent,
        );
        insert_expectation(
            &mut watched,
            home_path.join("config"),
            StampExpectation::FileOrAbsent,
        );
    }

    for pkg in &summary.packages {
        if need_dep_graph && pkg.source.is_some() {
            continue;
        }
        let pkg_manifest = canonicalize_clean(&pkg.manifest_path);
        insert_expectation(&mut watched, pkg_manifest.clone(), StampExpectation::File);

        let Some(pkg_dir) = pkg_manifest.parent() else {
            continue;
        };
        insert_expectation(&mut watched, pkg_dir.to_path_buf(), StampExpectation::Dir);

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

        // Track target auto-discovery directories (`src/`, `src/bin/*/`, `tests/*/`, `benches/*/`,
        // `examples/*/`).
        let src_dir = pkg_dir.join("src");
        insert_expectation(&mut watched, src_dir.clone(), StampExpectation::DirOrAbsent);
        watch_auto_target_dir_and_subdirs(&mut watched, src_dir.join("bin"));
        for extra_dir in ["tests", "benches", "examples"] {
            watch_auto_target_dir_and_subdirs(&mut watched, pkg_dir.join(extra_dir));
        }
    }

    let mut stamps = Vec::with_capacity(watched.len());
    for (path, expectation) in watched {
        stamps.push(capture_stamp(path, expectation, before_run)?);
    }
    Some(stamps)
}

fn capture_stamp(
    path: PathBuf,
    expectation: StampExpectation,
    before_run: SystemTime,
) -> Option<PathStamp> {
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
                let racy_sha256 = if is_settled {
                    None
                } else {
                    let digest = mires_config::sha256_file(&path).ok()?;
                    Some(digest.as_str().to_owned())
                };
                Some(PathStamp {
                    path,
                    kind: StampKind::File {
                        len: meta.len(),
                        mtime_secs,
                        mtime_nanos,
                        racy_sha256,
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
            StampExpectation::File | StampExpectation::Dir => None,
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
                if let Some(expected_sha) = racy_sha256 {
                    let Ok(actual_sha) = mires_config::sha256_file(&stamp.path) else {
                        return false;
                    };
                    if actual_sha.as_str() != expected_sha.as_str() {
                        return false;
                    }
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
        }
    }
    true
}
