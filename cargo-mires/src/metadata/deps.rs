//! Workspace and local path-dependency source file discovery for watch/build tracking.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::cli::CargoSelection;
use crate::error::{MiresError, Result};

use super::config::PackageContext;

#[derive(Debug, Deserialize)]
struct CargoDepMetadata {
    packages: Vec<CargoDepPackage>,
    resolve: Option<CargoDepResolve>,
    workspace_root: PathBuf,
}

#[derive(Debug, Deserialize)]
struct CargoDepPackage {
    id: String,
    source: Option<String>,
    manifest_path: PathBuf,
    #[serde(default)]
    targets: Vec<CargoDepTarget>,
}

#[derive(Debug, Deserialize)]
struct CargoDepTarget {
    #[serde(default)]
    src_path: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct CargoDepResolve {
    #[serde(default)]
    nodes: Vec<CargoDepNode>,
}

#[derive(Debug, Deserialize)]
struct CargoDepNode {
    id: String,
    #[serde(default)]
    dependencies: Vec<String>,
    #[serde(default)]
    deps: Vec<CargoDepEdge>,
}

#[derive(Debug, Deserialize)]
struct CargoDepEdge {
    pkg: String,
    #[serde(default)]
    dep_kinds: Vec<CargoDepKind>,
}

#[derive(Debug, Deserialize)]
struct CargoDepKind {
    #[serde(default)]
    kind: Option<String>,
}

/// Collect transitive local path/workspace dependency files via cached `cargo metadata`
/// (`mires-meta-cache`), returning `None` on failure so fail-closed callers do not silently
/// substitute an incomplete fallback list.
pub(crate) fn collect_dep_files_cached(
    ctx: &PackageContext,
    cargo: &CargoSelection,
) -> Option<Vec<PathBuf>> {
    if !ctx.dep_files.is_empty() {
        return Some(ctx.dep_files.clone());
    }
    let mut selection = cargo.clone();
    if selection.manifest_path.is_none() {
        selection.manifest_path = Some(ctx.package.manifest_path.clone());
    }
    let stdout = super::resolve::run_cargo_metadata(&selection, true).ok()?;
    let files = collect_dep_files_from_metadata_json(&stdout, &ctx.package.id).ok()?;
    (!files.is_empty()).then_some(files)
}

/// Collect manifests, source directories, and `.rs` files for the target crate and every
/// transitive local path/workspace dependency so downstream build scripts (`mires-build`)
/// emit complete `cargo:rerun-if-changed` directives.
pub fn collect_dep_files(ctx: &PackageContext, cargo: &CargoSelection) -> Vec<PathBuf> {
    if let Some(files) = collect_dep_files_cached(ctx, cargo) {
        return files;
    }

    let mut fallback = BTreeSet::new();
    collect_local_package_paths(&ctx.package.manifest_path, &[], &mut fallback);
    collect_workspace_root_files(&ctx.workspace_root, &mut fallback);
    fallback.into_iter().collect()
}

/// Parse `cargo metadata --format-version=1` JSON and collect watched files/directories for
/// `root_pkg_id` and every transitive local path dependency (`source == null`).
pub fn collect_dep_files_from_metadata_json(
    bytes: &[u8],
    root_pkg_id: &str,
) -> Result<Vec<PathBuf>> {
    let meta: CargoDepMetadata = serde_json::from_slice(bytes).map_err(|err| {
        MiresError::Config(format!(
            "failed to parse `cargo metadata` dependency graph: {err}"
        ))
    })?;

    let pkg_by_id: BTreeMap<&str, &CargoDepPackage> = meta
        .packages
        .iter()
        .map(|pkg| (pkg.id.as_str(), pkg))
        .collect();
    let deps_by_id: BTreeMap<&str, Vec<&str>> = meta
        .resolve
        .as_ref()
        .map(|resolve| {
            resolve
                .nodes
                .iter()
                .map(|node| {
                    let edges: Vec<&str> = if !node.deps.is_empty() {
                        node.deps
                            .iter()
                            .filter(|edge| {
                                edge.dep_kinds.is_empty()
                                    || edge
                                        .dep_kinds
                                        .iter()
                                        .any(|dk| dk.kind.as_deref() != Some("dev"))
                            })
                            .map(|edge| edge.pkg.as_str())
                            .collect()
                    } else {
                        node.dependencies.iter().map(String::as_str).collect()
                    };
                    (node.id.as_str(), edges)
                })
                .collect()
        })
        .unwrap_or_default();

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    queue.push_back(root_pkg_id);
    visited.insert(root_pkg_id);

    let mut watched = BTreeSet::new();
    while let Some(id) = queue.pop_front() {
        if let Some(pkg) = pkg_by_id.get(id) {
            if pkg.source.is_none() {
                let target_srcs: Vec<&Path> = pkg
                    .targets
                    .iter()
                    .filter_map(|t| t.src_path.as_deref())
                    .collect();
                collect_local_package_paths(&pkg.manifest_path, &target_srcs, &mut watched);
            }
        }
        if let Some(deps) = deps_by_id.get(id) {
            for &dep in deps {
                if visited.insert(dep) {
                    queue.push_back(dep);
                }
            }
        }
    }

    collect_workspace_root_files(&meta.workspace_root, &mut watched);
    Ok(watched.into_iter().collect())
}

pub(super) fn collect_local_package_paths(
    manifest_path: &Path,
    target_srcs: &[&Path],
    out: &mut BTreeSet<PathBuf>,
) {
    out.insert(manifest_path.to_path_buf());
    if let Some(pkg_dir) = manifest_path.parent() {
        let src_dir = pkg_dir.join("src");
        if src_dir.is_dir() {
            collect_source_tree(&src_dir, out);
        }
        let build_rs = pkg_dir.join("build.rs");
        if build_rs.is_file() {
            out.insert(build_rs);
        }
    }
    for src in target_srcs {
        if src.is_file() {
            out.insert((*src).to_path_buf());
        }
    }
}

fn collect_source_tree(dir: &Path, out: &mut BTreeSet<PathBuf>) {
    out.insert(dir.to_path_buf());
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if path.is_dir() {
            if name != "target" && !name.starts_with('.') {
                collect_source_tree(&path, out);
            }
        } else if !name.starts_with('.') && path.is_file() {
            out.insert(path);
        }
    }
}

pub(super) fn collect_workspace_root_files(workspace_root: &Path, out: &mut BTreeSet<PathBuf>) {
    let ws_manifest = workspace_root.join("Cargo.toml");
    if ws_manifest.is_file() {
        out.insert(ws_manifest);
    }
    let ws_lock = workspace_root.join("Cargo.lock");
    if ws_lock.is_file() {
        out.insert(ws_lock);
    }
}
