//! Unified JavaScript/TypeScript companion project root (`js-dir`) resolution.
//!
//! Resolution precedence:
//! 1. Explicit CLI `--js-dir <DIR>` (resolved relative to `cwd`; fails closed if missing).
//! 2. Configured `[package.metadata.mires].js-dir` (resolved relative to `manifest_dir`; fails
//!    closed if missing).
//! 3. Optional upward JS/TS project discovery from `manifest_dir`, bounded by the VCS `.git` root.

use std::path::{Path, PathBuf};

use crate::error::{MiresError, Result};

use super::config::resolve_relative_dir;

const PARENT_JS_CONFIG_FILES: &[&str] = &[
    "vite.config.ts",
    "vite.config.mts",
    "vite.config.js",
    "vite.config.mjs",
    "vite.config.cjs",
    "vite.config.cts",
    "next.config.ts",
    "next.config.mts",
    "next.config.js",
    "next.config.mjs",
    "next.config.cjs",
];

/// Provenance of a resolved JS/TS companion project root.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JsRootSource {
    /// Explicit CLI `--js-dir <DIR>` resolved relative to `cwd`.
    Cli,
    /// Configured `[package.metadata.mires].js-dir` resolved relative to `manifest_dir`.
    Metadata,
    /// Upward JS/TS project root discovered from `manifest_dir` (bounded by `.git`).
    Discovered,
}

/// Resolved JS/TS companion project directory paired with its [`JsRootSource`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedJsRoot {
    pub path: PathBuf,
    pub source: JsRootSource,
}

impl ResolvedJsRoot {
    /// Returns `true` when the root was explicitly provided via CLI or Cargo metadata
    /// (as opposed to inferred by upward discovery).
    #[must_use]
    pub const fn is_explicit(&self) -> bool {
        matches!(self.source, JsRootSource::Cli | JsRootSource::Metadata)
    }
}

/// Controls whether [`resolve_js_root`] falls back to upward discovery when neither CLI nor
/// Cargo metadata configures a JS directory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JsRootDiscovery {
    /// Only honor explicit CLI `--js-dir` or `[package.metadata.mires].js-dir`.
    ConfiguredOnly,
    /// Fall back to [`discover_js_project_root`] from `manifest_dir` up to `.git`.
    UpwardToGit,
}

/// Inputs for [`resolve_js_root`].
#[derive(Clone, Copy, Debug)]
pub struct JsRootQuery<'a> {
    /// Explicit CLI `--js-dir <DIR>` (resolved relative to `cwd`).
    pub cli_js_dir: Option<&'a Path>,
    /// Configured `[package.metadata.mires].js-dir` (resolved relative to `manifest_dir`; may
    /// already be normalized/absolute).
    pub metadata_js_dir: Option<&'a Path>,
    /// Rust crate manifest directory (anchor for `metadata_js_dir` and upward discovery).
    pub manifest_dir: Option<&'a Path>,
    /// Current working directory (anchor for `cli_js_dir`).
    pub cwd: Option<&'a Path>,
    /// Discovery policy when neither CLI nor metadata sets a JS directory.
    pub discovery: JsRootDiscovery,
}

/// Resolve a directory path against an optional base directory lexically without touching disk.
#[must_use]
pub fn resolve_dir_against_base(dir: &Path, base: Option<&Path>) -> PathBuf {
    match base {
        Some(base_dir) => resolve_relative_dir(base_dir, dir),
        None => resolve_relative_dir(Path::new("."), dir),
    }
}

/// Lexically resolve `[package.metadata.mires].js-dir` relative to `manifest_dir` without
/// requiring the target directory to exist on disk.
#[must_use]
pub fn resolve_metadata_js_dir(manifest_dir: &Path, raw: &str) -> PathBuf {
    resolve_relative_dir(manifest_dir, Path::new(raw))
}

/// Resolve the JS/TS companion project root using strict precedence:
/// `CLI --js-dir > [package.metadata.mires].js-dir > optional upward discovery up to .git`.
///
/// Fails closed if an explicit CLI `--js-dir` or configured `[package.metadata.mires].js-dir`
/// does not exist or is not a directory.
pub fn resolve_js_root(query: JsRootQuery<'_>) -> Result<Option<ResolvedJsRoot>> {
    if let Some(cli_dir) = query.cli_js_dir {
        if cli_dir.as_os_str().is_empty() {
            return Err(MiresError::Cli(
                "`--js-dir` must be a non-empty directory path".to_owned(),
            ));
        }
        let resolved = resolve_dir_against_base(cli_dir, query.cwd);
        if !resolved.is_dir() {
            return Err(MiresError::Cli(format!(
                "JS project directory `{}` does not exist",
                cli_dir.display()
            )));
        }
        return Ok(Some(ResolvedJsRoot {
            path: resolved,
            source: JsRootSource::Cli,
        }));
    }

    if let Some(meta_dir) = query.metadata_js_dir {
        if meta_dir.as_os_str().is_empty() {
            return Err(MiresError::Config(
                "invalid `[package.metadata.mires].js-dir`: value must not be empty".to_owned(),
            ));
        }
        let resolved = resolve_dir_against_base(meta_dir, query.manifest_dir);
        if !resolved.is_dir() {
            return Err(MiresError::Config(format!(
                "configured `[package.metadata.mires].js-dir` directory `{}` does not exist (update `Cargo.toml` or pass `--js-dir`)",
                resolved.display()
            )));
        }
        return Ok(Some(ResolvedJsRoot {
            path: resolved,
            source: JsRootSource::Metadata,
        }));
    }

    if query.discovery == JsRootDiscovery::UpwardToGit {
        if let Some(manifest_dir) = query.manifest_dir {
            if let Some(discovered) = discover_js_project_root(manifest_dir) {
                return Ok(Some(ResolvedJsRoot {
                    path: discovered,
                    source: JsRootSource::Discovered,
                }));
            }
        }
    }

    Ok(None)
}

/// Discover a JS/TS project root at `manifest_dir` or an enclosing ancestor (stopping after
/// checking the VCS `.git` root).
///
/// Returns `Some(manifest_dir)` when `manifest_dir` itself contains `tsconfig.json` or
/// `package.json`, or `Some(ancestor)` when an enclosing directory up to `.git` contains
/// `tsconfig.json` or `package.json` alongside `src/` / `vite.config.*` / `next.config.*`.
/// Returns `None` when no JS/TS project root is detected within the `.git` boundary.
#[must_use]
pub fn discover_js_project_root(manifest_dir: &Path) -> Option<PathBuf> {
    if manifest_dir.join("tsconfig.json").is_file() || manifest_dir.join("package.json").is_file() {
        return Some(manifest_dir.to_path_buf());
    }
    if manifest_dir.join(".git").exists() {
        return None;
    }

    let search_start = if manifest_dir.is_absolute() {
        manifest_dir.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(manifest_dir)
    } else {
        return None;
    };

    for ancestor in search_start.ancestors().skip(1) {
        if is_parent_js_ts_root(ancestor) {
            return Some(ancestor.to_path_buf());
        }
        if ancestor.join(".git").exists() {
            break;
        }
    }
    None
}

fn is_parent_js_ts_root(dir: &Path) -> bool {
    if dir.join("tsconfig.json").is_file() {
        return true;
    }
    if !dir.join("package.json").is_file() {
        return false;
    }
    dir.join("src").is_dir()
        || PARENT_JS_CONFIG_FILES
            .iter()
            .any(|name| dir.join(name).is_file())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cargo-mires-js-root-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolve_js_root_enforces_precedence_and_fails_closed_on_missing_dirs() {
        let repo = temp_dir("precedence");
        let rust_dir = repo.join("rust");
        let meta_web = repo.join("web");
        let cli_web = repo.join("override-web");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(&rust_dir).unwrap();
        fs::create_dir_all(&meta_web).unwrap();
        fs::create_dir_all(&cli_web).unwrap();
        fs::write(repo.join("tsconfig.json"), "{}\n").unwrap();

        // 1. CLI `--js-dir` beats metadata and discovered ancestors.
        let cli_hit = resolve_js_root(JsRootQuery {
            cli_js_dir: Some(Path::new("override-web")),
            metadata_js_dir: Some(Path::new("../web")),
            manifest_dir: Some(&rust_dir),
            cwd: Some(&repo),
            discovery: JsRootDiscovery::UpwardToGit,
        })
        .unwrap()
        .expect("CLI root should resolve");
        assert_eq!(cli_hit.path, cli_web);
        assert_eq!(cli_hit.source, JsRootSource::Cli);
        assert!(cli_hit.is_explicit());

        // 2. Missing CLI `--js-dir` fails closed even if metadata is valid.
        let cli_err = resolve_js_root(JsRootQuery {
            cli_js_dir: Some(Path::new("no-such-dir")),
            metadata_js_dir: Some(Path::new("../web")),
            manifest_dir: Some(&rust_dir),
            cwd: Some(&repo),
            discovery: JsRootDiscovery::UpwardToGit,
        })
        .expect_err("missing CLI --js-dir must fail closed");
        assert!(cli_err.to_string().contains("no-such-dir"), "{cli_err}");

        // 3. Metadata `[package.metadata.mires].js-dir` resolves relative to `manifest_dir`.
        let meta_hit = resolve_js_root(JsRootQuery {
            cli_js_dir: None,
            metadata_js_dir: Some(Path::new("../web")),
            manifest_dir: Some(&rust_dir),
            cwd: Some(&repo),
            discovery: JsRootDiscovery::UpwardToGit,
        })
        .unwrap()
        .expect("metadata root should resolve");
        assert_eq!(meta_hit.path, meta_web);
        assert_eq!(meta_hit.source, JsRootSource::Metadata);
        assert!(meta_hit.is_explicit());

        // 4. Missing metadata `js-dir` fails closed instead of silently falling back.
        let meta_err = resolve_js_root(JsRootQuery {
            cli_js_dir: None,
            metadata_js_dir: Some(Path::new("../missing-web")),
            manifest_dir: Some(&rust_dir),
            cwd: Some(&repo),
            discovery: JsRootDiscovery::UpwardToGit,
        })
        .expect_err("missing metadata js-dir must fail closed");
        assert!(
            meta_err
                .to_string()
                .contains("[package.metadata.mires].js-dir"),
            "{meta_err}"
        );

        // 5. Discovered fallback vs ConfiguredOnly distinction.
        let discovered = resolve_js_root(JsRootQuery {
            cli_js_dir: None,
            metadata_js_dir: None,
            manifest_dir: Some(&rust_dir),
            cwd: Some(&repo),
            discovery: JsRootDiscovery::UpwardToGit,
        })
        .unwrap()
        .expect("upward discovery should find repo/tsconfig.json");
        assert_eq!(discovered.path, repo);
        assert_eq!(discovered.source, JsRootSource::Discovered);
        assert!(!discovered.is_explicit());

        let configured_only = resolve_js_root(JsRootQuery {
            cli_js_dir: None,
            metadata_js_dir: None,
            manifest_dir: Some(&rust_dir),
            cwd: Some(&repo),
            discovery: JsRootDiscovery::ConfiguredOnly,
        })
        .unwrap();
        assert_eq!(configured_only, None);

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn discover_js_project_root_respects_git_boundary_and_avoids_bare_parent_package_json() {
        let outer = temp_dir("git-boundary");
        fs::write(outer.join("tsconfig.json"), "{}\n").unwrap();

        // Inner repo has a bare parent package.json (no src/ or bundler config) and a .git boundary.
        let inner = outer.join("inner");
        let rust_crate = inner.join("crates").join("app");
        fs::create_dir_all(inner.join(".git")).unwrap();
        fs::create_dir_all(&rust_crate).unwrap();
        fs::write(inner.join("package.json"), "{\"private\": true}\n").unwrap();

        assert_eq!(
            discover_js_project_root(&rust_crate),
            None,
            "must not escape .git or treat bare parent package.json as a JS/TS app root"
        );

        // Adding vite.config.ts makes inner a valid JS app root.
        fs::write(inner.join("vite.config.ts"), "export default {};\n").unwrap();
        assert_eq!(discover_js_project_root(&rust_crate), Some(inner));

        let _ = fs::remove_dir_all(&outer);
    }
}
