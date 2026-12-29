//! Built-in npm package verification (`verify_npm_package_static`, `verify_npm_package_full`)
//! and `cargo mires pack` tarball creation & verification.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use mires_config::SafeRelPath;

use crate::archive;
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::npm;
use crate::util::TempDirGuard;

use super::local_assets::{
    esm_import_has_json_attribute, extract_css_relative_urls, extract_esm_exports,
    extract_esm_import_bindings, for_each_esm_specifier, join_posix_segments,
    scan_cjs_dependencies, EsmExportSummary,
};
use super::manifest::classify_non_portable_npm_import;

/// Summary returned by successful npm package verification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct NpmVerifyReport {
    pub(crate) package_name: String,
    pub(crate) covered_files: usize,
    pub(crate) js_files_checked: usize,
    pub(crate) dts_files_checked: usize,
    pub(crate) node_syntax_checked: usize,
}

/// Returns `true` for raw TypeScript or JSX source files (`.ts`, `.tsx`, `.mts`, `.cts`, `.jsx`),
/// while allowing TypeScript declaration files (`.d.ts`, `.d.mts`, `.d.cts`).
#[must_use]
pub(crate) fn is_raw_ts_or_jsx_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".d.ts") || lower.ends_with(".d.mts") || lower.ends_with(".d.cts") {
        return false;
    }
    lower.ends_with(".ts")
        || lower.ends_with(".tsx")
        || lower.ends_with(".mts")
        || lower.ends_with(".cts")
        || lower.ends_with(".jsx")
}

fn is_js_module_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".mjs") || lower.ends_with(".js")
}

fn is_cjs_module_path(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".cjs")
}

fn is_css_path(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".css")
}

fn is_json_path(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".json")
}

fn is_dts_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".d.mts") || lower.ends_with(".d.ts") || lower.ends_with(".d.cts")
}

struct ParsedPackageManifest {
    name: String,
    files: Vec<String>,
    export_targets: Vec<(String, String)>,
    dts_targets: Vec<(String, String)>,
    declared_deps: BTreeSet<String>,
    declared_dep_entries: Vec<(String, String)>,
}

fn parse_package_manifest(pkg_dir: &Path) -> Result<ParsedPackageManifest> {
    let pkg_json_path = pkg_dir.join("package.json");
    let raw = fs::read_to_string(&pkg_json_path).map_err(|err| {
        io_err(
            format!(
                "npm package verification failed: cannot read `{}`",
                pkg_json_path.display()
            ),
            err,
        )
    })?;
    let doc: serde_json::Value = serde_json::from_str(&raw).map_err(|err| {
        MiresError::Build(format!(
            "npm package verification failed: invalid JSON in `{}`: {err}",
            pkg_json_path.display()
        ))
    })?;

    let name = doc
        .get("name")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_owned();

    let files: Vec<String> = doc
        .get("files")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();

    let mut export_targets = Vec::new();
    let mut dts_targets = Vec::new();

    if let Some(main) = doc.get("main").and_then(serde_json::Value::as_str) {
        export_targets.push(("main".to_owned(), main.to_owned()));
    }
    if let Some(types) = doc.get("types").and_then(serde_json::Value::as_str) {
        export_targets.push(("types".to_owned(), types.to_owned()));
        dts_targets.push(("types".to_owned(), types.to_owned()));
    }
    if let Some(exports) = doc.get("exports") {
        collect_export_targets("exports", exports, &mut export_targets, &mut dts_targets);
    }

    let mut declared_deps = BTreeSet::new();
    let mut declared_dep_entries = Vec::new();
    for section in ["dependencies", "peerDependencies", "optionalDependencies"] {
        if let Some(map) = doc.get(section).and_then(serde_json::Value::as_object) {
            for dep in map.keys() {
                declared_deps.insert(dep.clone());
                declared_dep_entries.push((section.to_owned(), dep.clone()));
            }
        }
    }

    Ok(ParsedPackageManifest {
        name,
        files,
        export_targets,
        dts_targets,
        declared_deps,
        declared_dep_entries,
    })
}

fn collect_export_targets(
    label: &str,
    val: &serde_json::Value,
    out: &mut Vec<(String, String)>,
    dts_out: &mut Vec<(String, String)>,
) {
    match val {
        serde_json::Value::String(s) => {
            out.push((label.to_owned(), s.clone()));
            if label.ends_with(".types") || is_dts_path(s) {
                dts_out.push((label.to_owned(), s.clone()));
            }
        }
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                let next_label = format!("{label}.{k}");
                collect_export_targets(&next_label, v, out, dts_out);
            }
        }
        serde_json::Value::Array(arr) => {
            for (idx, item) in arr.iter().enumerate() {
                let next_label = format!("{label}[{idx}]");
                collect_export_targets(&next_label, item, out, dts_out);
            }
        }
        _ => {}
    }
}

fn collect_dir_files_recursive(
    root: &Path,
    rel_prefix: &str,
    out: &mut BTreeSet<String>,
) -> Result<()> {
    let mut stack = vec![(join_posix_segments(root, rel_prefix), rel_prefix.to_owned())];
    while let Some((dir, rel)) = stack.pop() {
        let entries = fs::read_dir(&dir)
            .map_err(|err| io_err(format!("failed to read `{}`", dir.display()), err))?;
        let mut children: Vec<(String, PathBuf, bool)> = Vec::new();
        for entry in entries {
            let entry = entry
                .map_err(|err| io_err(format!("failed to iterate `{}`", dir.display()), err))?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let child_rel = if rel.is_empty() {
                name.to_owned()
            } else {
                format!("{rel}/{name}")
            };
            let is_dir = entry
                .file_type()
                .map_err(|err| io_err(format!("failed to inspect `{}`", path.display()), err))?
                .is_dir();
            children.push((child_rel, path, is_dir));
        }
        children.sort_by(|a, b| a.0.cmp(&b.0));
        for (child_rel, path, is_dir) in children {
            if is_dir {
                stack.push((path, child_rel));
            } else {
                out.insert(child_rel);
            }
        }
    }
    Ok(())
}

fn resolve_relative_within_pkg(from_file_rel: &str, spec: &str) -> Option<String> {
    if spec.contains('\\') || spec.contains('\0') {
        return None;
    }
    let from_dir = from_file_rel.rsplit_once('/').map_or("", |(dir, _)| dir);
    let mut parts: Vec<&str> = from_dir.split('/').filter(|s| !s.is_empty()).collect();
    for seg in spec.split('/') {
        match seg {
            "" => return None,
            "." => {}
            ".." => {
                parts.pop()?;
            }
            normal => parts.push(normal),
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

/// Resolves whether `export_name` is provided by local ES module `target_rel` (directly or via
/// transitive `export * from "./..."`). Returns `true` if the export exists or if the target
/// transitively performs `export * from "<bare-external-package>"` (opaque external star re-export).
fn module_provides_named_export(
    target_rel: &str,
    export_name: &str,
    exports_by_file: &BTreeMap<String, EsmExportSummary>,
    visited: &mut BTreeSet<String>,
) -> bool {
    if !visited.insert(target_rel.to_owned()) {
        return false;
    }
    let Some(summary) = exports_by_file.get(target_rel) else {
        return false;
    };
    if summary.names.contains(export_name) {
        return true;
    }
    for star_spec in &summary.star_reexports {
        if !(star_spec == "."
            || star_spec == ".."
            || star_spec.starts_with("./")
            || star_spec.starts_with("../"))
        {
            // Opaque external `export * from "pkg"` cannot be checked statically against local files.
            return true;
        }
        let Some(next_rel) = resolve_relative_within_pkg(target_rel, star_spec) else {
            continue;
        };
        if module_provides_named_export(&next_rel, export_name, exports_by_file, visited) {
            return true;
        }
    }
    false
}

fn is_valid_npm_package_segment(seg: &str) -> bool {
    if seg.is_empty() || seg.starts_with('.') || seg.starts_with('_') {
        return false;
    }
    seg.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn is_emitted_chunk_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".mjs") || lower.ends_with(".cjs")
}

fn validate_declared_npm_dep_name(
    section: &str,
    dep: &str,
    covered_files: &BTreeSet<String>,
) -> Option<String> {
    if dep.is_empty() || dep.len() > 214 || dep.trim() != dep {
        return Some(format!(
            "`package.json` `{section}` contains invalid npm package name `{dep}`"
        ));
    }
    let valid_name = if let Some(rest) = dep.strip_prefix('@') {
        let mut parts = rest.split('/');
        match (parts.next(), parts.next(), parts.next()) {
            (Some(scope), Some(pkg), None) => {
                is_valid_npm_package_segment(scope) && is_valid_npm_package_segment(pkg)
            }
            _ => false,
        }
    } else {
        !dep.contains('/') && is_valid_npm_package_segment(dep)
    };
    if !valid_name {
        return Some(format!(
            "`package.json` `{section}` contains invalid npm package name `{dep}`"
        ));
    }
    // Reject leaked top-level Mires/bundler `.mjs`/`.cjs` chunks and Rolldown/esbuild chunks
    // emitted under `_mires_local/`, while permitting legitimate dotted npm package names such as
    // `lodash.map`, `animate.css`, `normalize.css`, `highlight.js`, and `big.js` (even when a
    // local helper file happens to share a basename like `_mires_local/big.js`).
    if !dep.contains('/') && is_emitted_chunk_filename(dep) {
        let matches_top_level_chunk = covered_files.contains(dep);
        let matches_local_bundler_chunk = covered_files.contains(&format!("_mires_local/{dep}"));
        if matches_top_level_chunk || matches_local_bundler_chunk {
            return Some(format!(
                "`package.json` `{section}` contains emitted local chunk `{dep}` instead of an external npm package"
            ));
        }
    }
    None
}

fn resolve_cjs_require_within_pkg(
    pkg_dir: &Path,
    from_cjs_rel: &str,
    spec: &str,
    covered_files: &BTreeSet<String>,
) -> Option<(String, bool, bool)> {
    let resolved = resolve_relative_within_pkg(from_cjs_rel, spec)?;
    let candidates = [
        resolved.clone(),
        format!("{resolved}.cjs"),
        format!("{resolved}.json"),
        format!("{resolved}/index.cjs"),
        format!("{resolved}/index.json"),
    ];
    for cand in candidates {
        let disk = join_posix_segments(pkg_dir, &cand);
        if disk.is_file() {
            let covered = covered_files.contains(&cand);
            return Some((cand, true, covered));
        }
    }
    Some((resolved, false, false))
}

fn verify_published_cjs_files(
    pkg_dir: &Path,
    manifest: &ParsedPackageManifest,
    covered_files: &BTreeSet<String>,
    require_declared_deps: bool,
    actual_imported_pkgs: &mut BTreeSet<String>,
    violations: &mut Vec<String>,
) -> Result<usize> {
    let cjs_files: Vec<String> = covered_files
        .iter()
        .filter(|rel| is_cjs_module_path(rel))
        .cloned()
        .collect();

    for rel_cjs in &cjs_files {
        let full_path = join_posix_segments(pkg_dir, rel_cjs);
        let content = fs::read_to_string(&full_path).map_err(|err| {
            io_err(
                format!(
                    "failed to read published CJS file `{}`",
                    full_path.display()
                ),
                err,
            )
        })?;
        let scan = scan_cjs_dependencies(&content);

        for span in &scan.dynamic_imports {
            let spec = span.specifier.as_str();
            if spec == "." || spec == ".." || spec.starts_with("./") || spec.starts_with("../") {
                if is_raw_ts_or_jsx_path(spec) {
                    violations.push(format!(
                        "`{rel_cjs}` dynamically imports raw TypeScript/JSX source `{spec}`"
                    ));
                    continue;
                }
                let Some(resolved) = resolve_relative_within_pkg(rel_cjs, spec) else {
                    violations.push(format!(
                        "`{rel_cjs}` has invalid or escaping relative dynamic import `{spec}`"
                    ));
                    continue;
                };
                if is_raw_ts_or_jsx_path(&resolved) {
                    violations.push(format!(
                        "`{rel_cjs}` dynamically imports raw TypeScript/JSX source `{spec}`"
                    ));
                    continue;
                }
                let target_disk = join_posix_segments(pkg_dir, &resolved);
                if !target_disk.is_file() {
                    violations.push(format!(
                        "`{rel_cjs}` dynamically imports `{spec}` -> `{resolved}`, which does not exist on disk"
                    ));
                } else if !covered_files.contains(&resolved) {
                    violations.push(format!(
                        "`{rel_cjs}` dynamically imports `{spec}` -> `{resolved}`, which is not covered by `package.json` `files`"
                    ));
                } else if is_json_path(&resolved)
                    && !esm_import_has_json_attribute(&content, span.literal_end)
                {
                    violations.push(format!(
                        "`{rel_cjs}` dynamically imports local JSON module `{spec}` without `with {{ type: \"json\" }}`"
                    ));
                }
                continue;
            }
            if let Some(reason) =
                classify_non_portable_npm_import(spec, "", "", covered_files, pkg_dir)
            {
                violations.push(format!(
                    "`{rel_cjs}` dynamically imports non-portable specifier `{spec}` ({})",
                    reason.explanation()
                ));
                continue;
            }
            if let Some(pkg_name) = npm::npm_package_from_specifier(spec) {
                actual_imported_pkgs.insert(pkg_name.clone());
                if require_declared_deps
                    && pkg_name != manifest.name
                    && !manifest.declared_deps.contains(&pkg_name)
                {
                    violations.push(format!(
                        "`{rel_cjs}` dynamically imports `{spec}` (package `{pkg_name}`), which is not declared in `package.json` `dependencies`, `peerDependencies`, or `optionalDependencies`"
                    ));
                }
            }
        }

        for spec in &scan.require_specifiers {
            if spec == "." || spec == ".." || spec.starts_with("./") || spec.starts_with("../") {
                if is_raw_ts_or_jsx_path(spec) {
                    violations.push(format!(
                        "`{rel_cjs}` requires raw TypeScript/JSX source `{spec}`"
                    ));
                    continue;
                }
                let Some((resolved, exists, covered)) =
                    resolve_cjs_require_within_pkg(pkg_dir, rel_cjs, spec, covered_files)
                else {
                    violations.push(format!(
                        "`{rel_cjs}` has invalid or escaping relative require `{spec}`"
                    ));
                    continue;
                };
                if is_raw_ts_or_jsx_path(&resolved) {
                    violations.push(format!(
                        "`{rel_cjs}` requires raw TypeScript/JSX source `{spec}`"
                    ));
                } else if !exists {
                    violations.push(format!(
                        "`{rel_cjs}` requires `{spec}` -> `{resolved}`, which does not exist on disk"
                    ));
                } else if !covered {
                    violations.push(format!(
                        "`{rel_cjs}` requires `{spec}` -> `{resolved}`, which is not covered by `package.json` `files`"
                    ));
                }
                continue;
            }
            if let Some(reason) =
                classify_non_portable_npm_import(spec, "", "", covered_files, pkg_dir)
            {
                violations.push(format!(
                    "`{rel_cjs}` requires non-portable specifier `{spec}` ({})",
                    reason.explanation()
                ));
                continue;
            }
            if let Some(pkg_name) = npm::npm_package_from_specifier(spec) {
                actual_imported_pkgs.insert(pkg_name.clone());
                if require_declared_deps
                    && pkg_name != manifest.name
                    && !manifest.declared_deps.contains(&pkg_name)
                {
                    violations.push(format!(
                        "`{rel_cjs}` requires `{spec}` (package `{pkg_name}`), which is not declared in `package.json` `dependencies`, `peerDependencies`, or `optionalDependencies`"
                    ));
                }
            }
        }
    }

    Ok(cjs_files.len())
}

fn verify_published_css_files(
    pkg_dir: &Path,
    covered_files: &BTreeSet<String>,
    violations: &mut Vec<String>,
) -> Result<()> {
    for rel_css in covered_files.iter().filter(|rel| is_css_path(rel)) {
        let full_path = join_posix_segments(pkg_dir, rel_css);
        let content = fs::read_to_string(&full_path).map_err(|err| {
            io_err(
                format!(
                    "failed to read published CSS file `{}`",
                    full_path.display()
                ),
                err,
            )
        })?;
        let urls = match extract_css_relative_urls(&content) {
            Ok(urls) => urls,
            Err(err) => {
                violations.push(format!("`{rel_css}`: {err}"));
                continue;
            }
        };
        for rel_url in urls {
            let Some(resolved) = resolve_relative_within_pkg(rel_css, &rel_url) else {
                violations.push(format!(
                    "`{rel_css}` has invalid or escaping CSS asset URL `{rel_url}`"
                ));
                continue;
            };
            let target_disk = join_posix_segments(pkg_dir, &resolved);
            if !target_disk.is_file() {
                violations.push(format!(
                    "`{rel_css}` references CSS asset `{rel_url}` -> `{resolved}`, which does not exist on disk"
                ));
            } else if !covered_files.contains(&resolved) {
                violations.push(format!(
                    "`{rel_css}` references CSS asset `{rel_url}` -> `{resolved}`, which is not covered by `package.json` `files`"
                ));
            }
        }
    }
    Ok(())
}

/// Static npm package graph verification (runs automatically on `--npm` publish, fail closed).
///
/// Verifies:
/// 1. Every file listed in `package.json` `files`, `main`, `types`, and `exports` exists on disk.
/// 2. Zero raw `.ts`/`.tsx`/`.jsx` files exist in `files` or are referenced by any published JS import.
/// 3. Every relative import across all published `.mjs`/`.js` files resolves to an existing file
///    covered by `package.json` `files`, and every static named import (`import { foo } from "./..."`)
///    targeting a local `.mjs`/`.js` file matches an actual export in that target module.
/// 4. Every bare non-Node-builtin import across all published `.mjs`/`.js` files is portable (never
///    a leaked `@/`/`~/`/`virtual:` specifier or absolute path) and, when `require_declared_deps`
///    is `true`, declared in `package.json` `dependencies`, `peerDependencies`, or
///    `optionalDependencies`.
pub(crate) fn verify_npm_package_static(
    pkg_dir: &Path,
    require_declared_deps: bool,
) -> Result<NpmVerifyReport> {
    verify_npm_package_static_with_bundled(
        pkg_dir,
        require_declared_deps,
        &BTreeSet::new(),
        &BTreeSet::new(),
    )
}

pub(crate) fn verify_npm_package_static_with_bundled(
    pkg_dir: &Path,
    require_declared_deps: bool,
    bundled_alias_pkgs: &BTreeSet<String>,
    user_declared_deps: &BTreeSet<String>,
) -> Result<NpmVerifyReport> {
    let manifest = parse_package_manifest(pkg_dir)?;
    let mut violations: Vec<String> = Vec::new();
    let mut covered_files: BTreeSet<String> = BTreeSet::new();

    // 1. Check every `files` entry exists on disk and collect all covered relative file paths.
    for raw_entry in &manifest.files {
        let trimmed = raw_entry.trim_start_matches("./").trim_end_matches('/');
        let Ok(safe) = SafeRelPath::parse(trimmed) else {
            violations.push(format!(
                "`package.json` `files` contains unsafe path `{raw_entry}`"
            ));
            continue;
        };
        let norm = safe.as_str().to_owned();
        if is_raw_ts_or_jsx_path(&norm) {
            violations.push(format!(
                "`package.json` `files` includes raw TypeScript/JSX source `{norm}` (must be compiled to `.mjs`)"
            ));
        }
        let disk_path = join_posix_segments(pkg_dir, &norm);
        if disk_path.is_file() {
            covered_files.insert(norm);
        } else if disk_path.is_dir() {
            collect_dir_files_recursive(pkg_dir, &norm, &mut covered_files)?;
        } else {
            violations.push(format!(
                "`package.json` `files` entry `{raw_entry}` does not exist on disk (`{}`)",
                disk_path.display()
            ));
        }
    }

    // Check every covered file inside directory entries for raw `.ts`/`.tsx`/`.jsx`.
    for rel in &covered_files {
        if is_raw_ts_or_jsx_path(rel)
            && !manifest
                .files
                .iter()
                .any(|f| f.trim_start_matches("./") == rel)
        {
            violations.push(format!(
                "published package directory contains raw TypeScript/JSX source `{rel}`"
            ));
        }
    }

    // Check every declared dependency/peerDependency key is a valid npm package name (and never
    // a leaked bundler chunk filename like `chunk-shared-XXXX.mjs`).
    for (section, dep) in &manifest.declared_dep_entries {
        if let Some(err) = validate_declared_npm_dep_name(section, dep, &covered_files) {
            violations.push(err);
        }
    }

    // Check every `main`, `types`, and `exports` target exists on disk and is covered by `files`.
    for (field, raw_target) in &manifest.export_targets {
        let trimmed = raw_target.trim_start_matches("./");
        let Ok(safe) = SafeRelPath::parse(trimmed) else {
            violations.push(format!(
                "`package.json` `{field}` points to unsafe path `{raw_target}`"
            ));
            continue;
        };
        let norm = safe.as_str();
        if is_raw_ts_or_jsx_path(norm) {
            violations.push(format!(
                "`package.json` `{field}` points to raw TypeScript/JSX source `{raw_target}`"
            ));
        }
        let disk_path = join_posix_segments(pkg_dir, norm);
        if !disk_path.is_file() {
            violations.push(format!(
                "`package.json` `{field}` target `{raw_target}` does not exist on disk"
            ));
        } else if norm != "package.json" && !covered_files.contains(norm) {
            violations.push(format!(
                "`package.json` `{field}` target `{raw_target}` is not covered by `package.json` `files`"
            ));
        }
    }

    // 3 & 4. Inspect every published `.mjs`/`.js` file across the entire package.
    let js_files: Vec<String> = covered_files
        .iter()
        .filter(|rel| is_js_module_path(rel))
        .cloned()
        .collect();

    let mut js_contents: BTreeMap<String, String> = BTreeMap::new();
    let mut exports_by_file: BTreeMap<String, EsmExportSummary> = BTreeMap::new();

    for rel_js in &js_files {
        let full_path = join_posix_segments(pkg_dir, rel_js);
        let content = fs::read_to_string(&full_path).map_err(|err| {
            io_err(
                format!("failed to read published JS file `{}`", full_path.display()),
                err,
            )
        })?;
        exports_by_file.insert(rel_js.clone(), extract_esm_exports(&content));
        js_contents.insert(rel_js.clone(), content);
    }

    let mut actual_imported_pkgs: BTreeSet<String> = BTreeSet::new();
    for rel_js in &js_files {
        let content = &js_contents[rel_js];
        for_each_esm_specifier(content, |span| {
            let spec = span.specifier.as_str();
            if spec == "." || spec == ".." || spec.starts_with("./") || spec.starts_with("../") {
                if is_raw_ts_or_jsx_path(spec) {
                    violations.push(format!(
                        "`{rel_js}` imports raw TypeScript/JSX source `{spec}`"
                    ));
                    return;
                }
                let Some(resolved) = resolve_relative_within_pkg(rel_js, spec) else {
                    violations.push(format!(
                        "`{rel_js}` has invalid or escaping relative import `{spec}`"
                    ));
                    return;
                };
                if is_raw_ts_or_jsx_path(&resolved) {
                    violations.push(format!(
                        "`{rel_js}` imports raw TypeScript/JSX source `{spec}`"
                    ));
                    return;
                }
                let target_disk = join_posix_segments(pkg_dir, &resolved);
                if !target_disk.is_file() {
                    violations.push(format!(
                        "`{rel_js}` imports `{spec}` -> `{resolved}`, which does not exist on disk"
                    ));
                } else if !covered_files.contains(&resolved) {
                    violations.push(format!(
                        "`{rel_js}` imports `{spec}` -> `{resolved}`, which is not covered by `package.json` `files`"
                    ));
                } else if is_json_path(&resolved)
                    && !esm_import_has_json_attribute(content, span.literal_end)
                {
                    violations.push(format!(
                        "`{rel_js}` imports local JSON module `{spec}` without `with {{ type: \"json\" }}` (will fail with `ERR_IMPORT_ATTRIBUTE_MISSING` in Node.js)"
                    ));
                } else if !is_json_path(&resolved)
                    && esm_import_has_json_attribute(content, span.literal_end)
                {
                    violations.push(format!(
                        "`{rel_js}` imports non-JSON module `{spec}` (`{resolved}`) with `with {{ type: \"json\" }}` (will fail with `ERR_IMPORT_ATTRIBUTE_TYPE_INCOMPATIBLE` in Node.js)"
                    ));
                }
                return;
            }

            if let Some(reason) =
                classify_non_portable_npm_import(spec, "", "", &covered_files, pkg_dir)
            {
                violations.push(format!(
                    "`{rel_js}` imports non-portable specifier `{spec}` ({})",
                    reason.explanation()
                ));
                return;
            }

            if let Some(pkg_name) = npm::npm_package_from_specifier(spec) {
                actual_imported_pkgs.insert(pkg_name.clone());
                if require_declared_deps
                    && pkg_name != manifest.name
                    && !manifest.declared_deps.contains(&pkg_name)
                {
                    violations.push(format!(
                        "`{rel_js}` imports `{spec}` (package `{pkg_name}`), which is not declared in `package.json` `dependencies`, `peerDependencies`, or `optionalDependencies`"
                    ));
                }
            }
        });

        // Verify every static named import / re-export targeting a local `.mjs`/`.js` module
        // matches an actual export in that target file.
        for binding in extract_esm_import_bindings(content) {
            let spec = binding.specifier.as_str();
            if !(spec.starts_with("./") || spec.starts_with("../")) {
                continue;
            }
            let Some(resolved) = resolve_relative_within_pkg(rel_js, spec) else {
                continue;
            };
            if !is_js_module_path(&resolved) || !exports_by_file.contains_key(&resolved) {
                continue;
            }
            for named in &binding.named {
                let mut visited = BTreeSet::new();
                if !module_provides_named_export(&resolved, named, &exports_by_file, &mut visited) {
                    violations.push(format!(
                        "`{rel_js}` imports named export `{named}` from `{spec}` -> `{resolved}`, which does not export `{named}`"
                    ));
                }
            }
        }
    }

    let cjs_files_checked = verify_published_cjs_files(
        pkg_dir,
        &manifest,
        &covered_files,
        require_declared_deps,
        &mut actual_imported_pkgs,
        &mut violations,
    )?;
    verify_published_css_files(pkg_dir, &covered_files, &mut violations)?;

    if !bundled_alias_pkgs.is_empty() {
        for (section, dep) in &manifest.declared_dep_entries {
            if bundled_alias_pkgs.contains(dep)
                && !user_declared_deps.contains(dep)
                && !actual_imported_pkgs.contains(dep)
            {
                violations.push(format!(
                    "`package.json` `{section}` declares bundled local alias `{dep}`, which was already rewritten to `./_mires_local/...` and is no longer imported externally"
                ));
            }
        }
    }

    if !violations.is_empty() {
        let mut msg = format!(
            "npm package verification failed for `{}` ({} issue(s)):\n",
            pkg_dir.display(),
            violations.len()
        );
        for v in &violations {
            msg.push_str(&format!("  - {v}\n"));
        }
        return Err(MiresError::Build(msg));
    }

    let dts_count = covered_files.iter().filter(|rel| is_dts_path(rel)).count();
    Ok(NpmVerifyReport {
        package_name: manifest.name,
        covered_files: covered_files.len(),
        js_files_checked: js_files.len() + cjs_files_checked,
        dts_files_checked: dts_count,
        node_syntax_checked: 0,
    })
}

/// Full npm package verification (`--verify` and `cargo mires pack --verify`).
///
/// Performs static verification, runs `node --check` on every published `.mjs`/`.js` file, and
/// verifies every `.d.mts`/`.d.ts` declaration target and internal relative reference exists.
pub(crate) fn verify_npm_package_full(
    pkg_dir: &Path,
    require_declared_deps: bool,
) -> Result<NpmVerifyReport> {
    let mut report = verify_npm_package_static(pkg_dir, require_declared_deps)?;
    let manifest = parse_package_manifest(pkg_dir)?;

    let mut covered_files = BTreeSet::new();
    for raw_entry in &manifest.files {
        let trimmed = raw_entry.trim_start_matches("./").trim_end_matches('/');
        if let Ok(safe) = SafeRelPath::parse(trimmed) {
            let norm = safe.as_str().to_owned();
            let disk = join_posix_segments(pkg_dir, &norm);
            if disk.is_file() {
                covered_files.insert(norm);
            } else if disk.is_dir() {
                collect_dir_files_recursive(pkg_dir, &norm, &mut covered_files)?;
            }
        }
    }

    let mut violations = Vec::new();

    // 1. Run `node --check` on every published `.mjs`/`.js`/`.cjs` file.
    let js_files: Vec<String> = covered_files
        .iter()
        .filter(|rel| is_js_module_path(rel) || is_cjs_module_path(rel))
        .cloned()
        .collect();
    for rel_js in &js_files {
        let full = join_posix_segments(pkg_dir, rel_js);
        let output = Command::new("node")
            .arg("--check")
            .arg(&full)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .map_err(|err| {
                io_err(
                    "failed to invoke `node --check` during `--verify` (ensure Node.js is on PATH)",
                    err,
                )
            })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            violations.push(format!(
                "`node --check` failed for `{rel_js}`: {}",
                if stderr.is_empty() {
                    output.status.to_string()
                } else {
                    stderr
                }
            ));
        } else {
            report.node_syntax_checked += 1;
        }
    }

    // 2. Verify all `.d.mts`/`.d.ts` files and their relative import/reference targets exist.
    let mut dts_files: BTreeSet<String> = covered_files
        .iter()
        .filter(|rel| is_dts_path(rel))
        .cloned()
        .collect();
    for (field, raw_target) in &manifest.dts_targets {
        let trimmed = raw_target.trim_start_matches("./");
        let full = join_posix_segments(pkg_dir, trimmed);
        if !full.is_file() {
            violations.push(format!(
                "declaration target `{field}` -> `{raw_target}` does not exist on disk"
            ));
        } else {
            dts_files.insert(trimmed.to_owned());
        }
    }

    for rel_dts in &dts_files {
        let full = join_posix_segments(pkg_dir, rel_dts);
        let content = fs::read_to_string(&full).map_err(|err| {
            io_err(
                format!("failed to read declaration file `{}`", full.display()),
                err,
            )
        })?;
        let mut refs = BTreeSet::new();
        for_each_esm_specifier(&content, |span| {
            if span.specifier.starts_with("./") || span.specifier.starts_with("../") {
                refs.insert(span.specifier);
            }
        });
        for triple_ref in extract_triple_slash_path_refs(&content) {
            if triple_ref.starts_with("./") || triple_ref.starts_with("../") {
                refs.insert(triple_ref);
            }
        }
        for spec in refs {
            if !dts_relative_target_exists(pkg_dir, rel_dts, &spec, &covered_files) {
                violations.push(format!(
                    "declaration `{rel_dts}` references missing relative target `{spec}`"
                ));
            }
        }
    }

    if !violations.is_empty() {
        let mut msg = format!(
            "npm package full verification (`--verify`) failed for `{}` ({} issue(s)):\n",
            pkg_dir.display(),
            violations.len()
        );
        for v in &violations {
            msg.push_str(&format!("  - {v}\n"));
        }
        return Err(MiresError::Build(msg));
    }

    report.dts_files_checked = dts_files.len();
    Ok(report)
}

fn extract_triple_slash_path_refs(dts: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in dts.lines() {
        let trimmed = line.trim_start();
        let Some(rest) = trimmed.strip_prefix("///") else {
            continue;
        };
        let rest = rest.trim();
        if !rest.starts_with("<reference") {
            continue;
        }
        for marker in ["path=\"", "path='"] {
            if let Some(pos) = rest.find(marker) {
                let quote = marker.as_bytes()[marker.len() - 1] as char;
                let tail = &rest[pos + marker.len()..];
                if let Some(end) = tail.find(quote) {
                    out.push(tail[..end].to_owned());
                }
            }
        }
    }
    out
}

fn dts_relative_target_exists(
    pkg_dir: &Path,
    from_dts_rel: &str,
    spec: &str,
    covered_files: &BTreeSet<String>,
) -> bool {
    let Some(resolved) = resolve_relative_within_pkg(from_dts_rel, spec) else {
        return false;
    };
    let mut candidates = vec![resolved.clone()];
    if let Some(stem) = resolved.strip_suffix(".mjs") {
        candidates.push(format!("{stem}.d.mts"));
    } else if let Some(stem) = resolved.strip_suffix(".js") {
        candidates.push(format!("{stem}.d.ts"));
        candidates.push(format!("{stem}.d.mts"));
    } else if let Some(stem) = resolved.strip_suffix(".cjs") {
        candidates.push(format!("{stem}.d.cts"));
    } else if !is_dts_path(&resolved) && !is_js_module_path(&resolved) {
        for ext in [".d.mts", ".d.ts", ".mjs", ".js"] {
            candidates.push(format!("{resolved}{ext}"));
        }
    }
    candidates
        .iter()
        .any(|c| covered_files.contains(c) && join_posix_segments(pkg_dir, c).is_file())
}

fn npm_program() -> &'static str {
    if cfg!(windows) {
        "npm.cmd"
    } else {
        "npm"
    }
}

/// Run `npm pack` inside `out_dir` and return the created `.tgz` tarball path.
pub(crate) fn run_npm_pack(out_dir: &Path) -> Result<PathBuf> {
    let output = Command::new(npm_program())
        .arg("pack")
        .current_dir(out_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|err| {
            io_err(
                "failed to invoke `npm pack` (ensure npm is installed and on PATH)",
                err,
            )
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(command_failed(
            "npm pack",
            if stderr.is_empty() {
                format!("exited with {}", output.status)
            } else {
                stderr
            },
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let filename = stdout
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| line.ends_with(".tgz"))
        .ok_or_else(|| {
            MiresError::Build(format!(
                "`npm pack` succeeded but did not report a `.tgz` filename on stdout (`{}`)",
                stdout.trim()
            ))
        })?;
    let safe_name = SafeRelPath::parse(filename).map_err(|err| {
        MiresError::Build(format!(
            "`npm pack` reported an unexpected tarball filename `{filename}`: {err}"
        ))
    })?;
    let tarball_path = join_posix_segments(out_dir, safe_name.as_str());
    if !tarball_path.is_file() {
        return Err(MiresError::Build(format!(
            "`npm pack` reported `{filename}`, but `{}` does not exist on disk",
            tarball_path.display()
        )));
    }
    Ok(tarball_path)
}

/// Extract a packed `.tgz` tarball into a temporary directory and run full verification
/// (files, relative imports, declared dependencies, `.d.mts` references, and `node --check`)
/// against the actual packed tarball contents.
pub(crate) fn verify_packed_tarball(
    tarball_path: &Path,
    require_declared_deps: bool,
) -> Result<NpmVerifyReport> {
    let temp = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-pack-verify")?;
    archive::extract_tar_gz(tarball_path, temp.path())?;

    let package_root = temp.path().join("package");
    if !package_root.is_dir() {
        return Err(MiresError::Build(format!(
            "packed tarball `{}` did not contain an expected `package/` root directory",
            tarball_path.display()
        )));
    }
    verify_npm_package_full(&package_root, require_declared_deps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_valid_pkg(dir: &Path) {
        fs::create_dir_all(dir.join("_mires_local")).unwrap();
        fs::write(
            dir.join("demo.mjs"),
            "import { Button } from \"./_mires_local/button.mjs\";\nimport { useState } from \"react\";\nexport { Button, useState };\n",
        )
        .unwrap();
        fs::write(
            dir.join("_mires_local").join("button.mjs"),
            "import { clsx } from \"clsx\";\nexport function Button() { return clsx('a'); }\n",
        )
        .unwrap();
        fs::write(
            dir.join("demo.d.mts"),
            "export declare function Button(): string;\n",
        )
        .unwrap();
        fs::write(
            dir.join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "type": "module",
                "main": "./demo.mjs",
                "types": "./demo.d.mts",
                "exports": {
                    ".": {
                        "types": "./demo.d.mts",
                        "import": "./demo.mjs",
                        "default": "./demo.mjs"
                    },
                    "./package.json": "./package.json"
                },
                "files": [
                    "_mires_local/button.mjs",
                    "demo.d.mts",
                    "demo.mjs"
                ],
                "peerDependencies": {
                    "clsx": "^2.1.1",
                    "react": "^19.0.0"
                }
            }))
            .unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn verifier_passes_valid_package_including_node_check_and_dts() {
        let dir =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-ok").unwrap();
        write_valid_pkg(dir.path());

        let report = verify_npm_package_full(dir.path(), true).expect("valid package must pass");
        assert_eq!(report.package_name, "demo");
        assert_eq!(report.js_files_checked, 2);
        assert_eq!(report.dts_files_checked, 1);
        assert_eq!(report.node_syntax_checked, 2);
    }

    #[test]
    fn verifier_catches_raw_tsx_missing_cn_undeclared_bare_dep_and_alias_leak() {
        // 1. Raw `.tsx` in `files` or imported by `.mjs`
        let dir_tsx =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-tsx").unwrap();
        fs::create_dir_all(dir_tsx.path().join("src")).unwrap();
        fs::write(
            dir_tsx.path().join("demo.mjs"),
            "import { Button } from \"./src/button.tsx\";\nexport { Button };\n",
        )
        .unwrap();
        fs::write(
            dir_tsx.path().join("src").join("button.tsx"),
            "export const Button = () => <button />;\n",
        )
        .unwrap();
        fs::write(
            dir_tsx.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "main": "./demo.mjs",
                "files": ["demo.mjs", "src/button.tsx"]
            }))
            .unwrap(),
        )
        .unwrap();
        let err_tsx = verify_npm_package_static(dir_tsx.path(), true)
            .expect_err("raw .tsx must fail verification")
            .to_string();
        assert!(err_tsx.contains("src/button.tsx"), "{err_tsx}");

        // 2. Missing `./cn` relative import
        let dir_cn =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-cn").unwrap();
        fs::write(
            dir_cn.path().join("demo.mjs"),
            "import { cn } from \"./cn\";\nexport { cn };\n",
        )
        .unwrap();
        fs::write(
            dir_cn.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "main": "./demo.mjs",
                "files": ["demo.mjs"]
            }))
            .unwrap(),
        )
        .unwrap();
        let err_cn = verify_npm_package_static(dir_cn.path(), true)
            .expect_err("missing ./cn must fail verification")
            .to_string();
        assert!(err_cn.contains("./cn"), "{err_cn}");

        // 3. Undeclared bare npm dependency
        let dir_dep =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-dep").unwrap();
        fs::write(
            dir_dep.path().join("demo.mjs"),
            "import { clsx } from \"clsx\";\nexport { clsx };\n",
        )
        .unwrap();
        fs::write(
            dir_dep.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "main": "./demo.mjs",
                "files": ["demo.mjs"]
            }))
            .unwrap(),
        )
        .unwrap();
        let err_dep = verify_npm_package_static(dir_dep.path(), true)
            .expect_err("undeclared bare dep must fail verification")
            .to_string();
        assert!(err_dep.contains("clsx"), "{err_dep}");

        // 4. Leaked `@/alias` specifier
        let dir_alias =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-alias").unwrap();
        fs::write(
            dir_alias.path().join("demo.mjs"),
            "import { x } from \"@/lib/utils\";\nexport { x };\n",
        )
        .unwrap();
        fs::write(
            dir_alias.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "main": "./demo.mjs",
                "files": ["demo.mjs"]
            }))
            .unwrap(),
        )
        .unwrap();
        let err_alias = verify_npm_package_static(dir_alias.path(), true)
            .expect_err("leaked @/ alias must fail verification")
            .to_string();
        assert!(err_alias.contains("@/lib/utils"), "{err_alias}");
    }

    #[test]
    fn verifier_full_catches_js_syntax_error_and_broken_dts_reference() {
        let dir = TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-syntax")
            .unwrap();
        fs::write(dir.path().join("demo.mjs"), "export function broken( {\n").unwrap();
        fs::write(
            dir.path().join("demo.d.mts"),
            "import type { Missing } from \"./missing.mjs\";\nexport declare const x: Missing;\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "main": "./demo.mjs",
                "types": "./demo.d.mts",
                "files": ["demo.mjs", "demo.d.mts"]
            }))
            .unwrap(),
        )
        .unwrap();

        let err = verify_npm_package_full(dir.path(), true)
            .expect_err("syntax error and broken .d.mts ref must fail --verify")
            .to_string();
        assert!(err.contains("node --check"), "{err}");
        assert!(err.contains("./missing.mjs"), "{err}");
    }

    #[test]
    fn verifier_catches_missing_local_named_export_and_respects_optional_deps_and_infer_flag() {
        // 1. Missing named export in local relative `.mjs` module fails static verification.
        let dir_missing =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-named-export")
                .unwrap();
        fs::write(
            dir_missing.path().join("entry.mjs"),
            "import { presentFn, missingFn } from \"./helper.mjs\";\nexport { presentFn, missingFn };\n",
        )
        .unwrap();
        fs::write(
            dir_missing.path().join("helper.mjs"),
            "export default { presentFn() {} };\nexport const { presentFn } = { presentFn() {} };\n",
        )
        .unwrap();
        fs::write(
            dir_missing.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "main": "./entry.mjs",
                "files": ["entry.mjs", "helper.mjs"]
            }))
            .unwrap(),
        )
        .unwrap();
        let err = verify_npm_package_static(dir_missing.path(), true)
            .expect_err("missing named export must fail static verification")
            .to_string();
        assert!(err.contains("missingFn"), "{err}");
        assert!(!err.contains("presentFn"), "{err}");

        // 1b. Semicolon-free local helper exports (`export const a = 1\nexport const b = () => 2`)
        //     must pass both static and full verification.
        let dir_no_semi =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-no-semi")
                .unwrap();
        fs::write(
            dir_no_semi.path().join("entry.mjs"),
            "import { a, b, c } from \"./helper.mjs\"\nexport { a, b, c }\n",
        )
        .unwrap();
        fs::write(
            dir_no_semi.path().join("helper.mjs"),
            "export const a = 1\nexport const b = () => 2\nexport let c = \"hi\"\n",
        )
        .unwrap();
        fs::write(
            dir_no_semi.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "type": "module",
                "main": "./entry.mjs",
                "files": ["entry.mjs", "helper.mjs"]
            }))
            .unwrap(),
        )
        .unwrap();
        verify_npm_package_full(dir_no_semi.path(), true)
            .expect("semicolon-free helper exports must pass full verification");

        // 1c. Bogus leaked bundler chunk names in `peerDependencies` must be caught by verification,
        //     while legitimate `.js`-suffixed npm packages like `highlight.js` remain valid.
        let dir_bogus_peer =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-bogus-peer")
                .unwrap();
        fs::write(
            dir_bogus_peer.path().join("entry.mjs"),
            "import hljs from \"highlight.js\";\nimport { x } from \"./chunk-shared-abcd.mjs\";\nexport { hljs, x };\n",
        )
        .unwrap();
        fs::write(
            dir_bogus_peer.path().join("chunk-shared-abcd.mjs"),
            "export const x = 1;\n",
        )
        .unwrap();
        fs::write(
            dir_bogus_peer.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "type": "module",
                "main": "./entry.mjs",
                "files": ["entry.mjs", "chunk-shared-abcd.mjs"],
                "peerDependencies": {
                    "highlight.js": "^11.0.0",
                    "chunk-shared-abcd.mjs": "*"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let peer_err = verify_npm_package_static(dir_bogus_peer.path(), true)
            .expect_err("leaked chunk filename in peerDependencies must fail verification")
            .to_string();
        assert!(peer_err.contains("chunk-shared-abcd.mjs"), "{peer_err}");
        assert!(!peer_err.contains("highlight.js"), "{peer_err}");

        // 2. `optionalDependencies` counts as declared, and `require_declared_deps = false`
        //    permits undeclared bare imports while still rejecting non-portable specifiers.
        let dir_opt =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-opt-deps")
                .unwrap();
        fs::write(
            dir_opt.path().join("entry.mjs"),
            "import { optThing } from \"opt-lib\";\nimport { bare } from \"undeclared-lib\";\nexport { optThing, bare };\n",
        )
        .unwrap();
        fs::write(
            dir_opt.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "main": "./entry.mjs",
                "files": ["entry.mjs"],
                "optionalDependencies": { "opt-lib": "^1.0.0" }
            }))
            .unwrap(),
        )
        .unwrap();
        // With `require_declared_deps = true`, `opt-lib` passes and only `undeclared-lib` fails.
        let err_strict = verify_npm_package_static(dir_opt.path(), true)
            .expect_err("undeclared-lib must fail when require_declared_deps=true")
            .to_string();
        assert!(err_strict.contains("undeclared-lib"), "{err_strict}");
        assert!(!err_strict.contains("opt-lib"), "{err_strict}");

        // With `require_declared_deps = false` (`infer-peer-dependencies = false`), succeeds!
        verify_npm_package_static(dir_opt.path(), false)
            .expect("undeclared bare dep must pass when require_declared_deps=false");

        // Non-portable `@/alias` STILL fails even when `require_declared_deps = false`.
        fs::write(
            dir_opt.path().join("entry.mjs"),
            "import { bad } from \"@/secret\";\nexport { bad };\n",
        )
        .unwrap();
        let err_alias = verify_npm_package_static(dir_opt.path(), false)
            .expect_err("non-portable alias must still fail when require_declared_deps=false")
            .to_string();
        assert!(err_alias.contains("@/secret"), "{err_alias}");
    }

    #[test]
    fn npm_pack_and_verify_packed_tarball_end_to_end() {
        let dir =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-pack-e2e").unwrap();
        write_valid_pkg(dir.path());

        let tarball = run_npm_pack(dir.path()).expect("npm pack should create tarball");
        assert!(tarball.is_file());
        let report = verify_packed_tarball(&tarball, true)
            .expect("packed tarball should pass full verification");
        assert_eq!(report.package_name, "demo");
        assert_eq!(report.js_files_checked, 2);
        assert_eq!(report.node_syntax_checked, 2);
    }

    #[test]
    fn verifier_allows_dotted_npm_packages_and_rejects_emitted_local_chunks_and_bundled_aliases() {
        let dir =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-dotted-pkgs")
                .unwrap();
        fs::create_dir_all(dir.path().join("_mires_local")).unwrap();
        fs::write(
            dir.path().join("entry.mjs"),
            concat!(
                "import map from \"lodash.map\";\n",
                "import \"animate.css\";\n",
                "import \"normalize.css\";\n",
                "import Big from \"big.js\";\n",
                "import { helper } from \"./_mires_local/big.js\";\n",
                "export { map, Big, helper };\n",
            ),
        )
        .unwrap();
        fs::write(
            dir.path().join("_mires_local").join("big.js"),
            "export const helper = 42;\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "type": "module",
                "main": "./entry.mjs",
                "files": ["entry.mjs", "_mires_local/big.js"],
                "peerDependencies": {
                    "lodash.map": "^4.6.0",
                    "animate.css": "^4.1.1",
                    "normalize.css": "^8.0.1",
                    "big.js": "^6.2.1"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        verify_npm_package_static(dir.path(), true)
            .expect("lodash.map, animate.css, normalize.css, and big.js (with _mires_local/big.js) must pass");

        // Leaked `_mires_local/chunk-shared-abc123.mjs` and top-level `my_crate.client.mjs` MUST fail.
        fs::write(
            dir.path()
                .join("_mires_local")
                .join("chunk-shared-abc123.mjs"),
            "export const shared = 1;\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("my_crate.client.mjs"),
            "\"use client\";\nexport const Btn = () => null;\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "type": "module",
                "main": "./entry.mjs",
                "files": [
                    "entry.mjs",
                    "_mires_local/big.js",
                    "_mires_local/chunk-shared-abc123.mjs",
                    "my_crate.client.mjs"
                ],
                "peerDependencies": {
                    "lodash.map": "^4.6.0",
                    "animate.css": "^4.1.1",
                    "normalize.css": "^8.0.1",
                    "big.js": "^6.2.1",
                    "chunk-shared-abc123.mjs": "*",
                    "my_crate.client.mjs": "*"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let err = verify_npm_package_static(dir.path(), true)
            .expect_err("leaked bundler and client chunk names must fail verification")
            .to_string();
        assert!(err.contains("chunk-shared-abc123.mjs"), "{err}");
        assert!(err.contains("my_crate.client.mjs"), "{err}");
        assert!(!err.contains("lodash.map"), "{err}");
        assert!(!err.contains("animate.css"), "{err}");
        assert!(!err.contains("normalize.css"), "{err}");
        assert!(!err.contains("big.js"), "{err}");

        // Bundled tsconfig alias left behind in `peerDependencies` must fail `verify_npm_package_static_with_bundled`.
        fs::write(
            dir.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "type": "module",
                "main": "./entry.mjs",
                "files": ["entry.mjs", "_mires_local/big.js"],
                "peerDependencies": {
                    "lodash.map": "^4.6.0",
                    "animate.css": "^4.1.1",
                    "normalize.css": "^8.0.1",
                    "big.js": "^6.2.1",
                    "@app/fmt": "*"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let bundled_aliases = BTreeSet::from(["@app/fmt".to_owned()]);
        let alias_err = verify_npm_package_static_with_bundled(
            dir.path(),
            true,
            &bundled_aliases,
            &BTreeSet::new(),
        )
        .expect_err("bundled alias in peerDependencies must fail verification")
        .to_string();
        assert!(alias_err.contains("@app/fmt"), "{alias_err}");

        // Explicitly user-declared dependency sharing a bundled alias package name MUST pass.
        let user_declared = BTreeSet::from(["@app/fmt".to_owned()]);
        verify_npm_package_static_with_bundled(dir.path(), true, &bundled_aliases, &user_declared)
            .expect("explicitly user-declared dependency sharing a bundled alias name must pass");
    }

    #[test]
    fn verifier_checks_cjs_dynamic_imports_requires_json_attributes_and_css_urls() {
        // 1. CJS missing dynamic `import("./child.mjs")` and missing `require("./dep.cjs")` fail.
        let dir_cjs =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-cjs").unwrap();
        fs::write(
            dir_cjs.path().join("entry.mjs"),
            "import helper from \"./helper.cjs\";\nexport { helper };\n",
        )
        .unwrap();
        fs::write(
            dir_cjs.path().join("helper.cjs"),
            "const dep = require(\"./missing_dep.cjs\");\nmodule.exports = () => import(\"./missing_child.mjs\");\n",
        )
        .unwrap();
        fs::write(
            dir_cjs.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "type": "module",
                "main": "./entry.mjs",
                "files": ["entry.mjs", "helper.cjs"]
            }))
            .unwrap(),
        )
        .unwrap();
        let err_cjs = verify_npm_package_static(dir_cjs.path(), true)
            .expect_err("missing CJS require/dynamic import targets must fail verification")
            .to_string();
        assert!(err_cjs.contains("missing_child.mjs"), "{err_cjs}");
        assert!(err_cjs.contains("missing_dep.cjs"), "{err_cjs}");

        // 2. Bare `.json` import without `with { type: "json" }` fails verification, while
        //    `with { type: "json" }` passes.
        let dir_json =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-json").unwrap();
        fs::write(
            dir_json.path().join("entry.mjs"),
            "import data from \"./data.json\";\nexport const n = data.n;\n",
        )
        .unwrap();
        fs::write(dir_json.path().join("data.json"), "{\"n\": 41}\n").unwrap();
        fs::write(
            dir_json.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "type": "module",
                "main": "./entry.mjs",
                "files": ["entry.mjs", "data.json"]
            }))
            .unwrap(),
        )
        .unwrap();
        let err_json = verify_npm_package_static(dir_json.path(), true)
            .expect_err("bare .json import without import attribute must fail verification")
            .to_string();
        assert!(err_json.contains("with { type: \"json\" }"), "{err_json}");

        fs::write(
            dir_json.path().join("entry.mjs"),
            "import data from \"./data.json\" with { type: \"json\" };\nexport const n = data.n;\n",
        )
        .unwrap();
        verify_npm_package_full(dir_json.path(), true)
            .expect("JSON import with `with { type: \"json\" }` must pass full verification");

        // 3. CSS referencing missing `url("./icon.svg")` fails verification, and passes once present.
        let dir_css =
            TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-verify-css").unwrap();
        fs::write(
            dir_css.path().join("entry.mjs"),
            "import \"./style.css\";\nexport const ok = true;\n",
        )
        .unwrap();
        fs::write(
            dir_css.path().join("style.css"),
            ".widget { background-image: url(\"./icon.svg\"); }\n",
        )
        .unwrap();
        fs::write(
            dir_css.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "type": "module",
                "main": "./entry.mjs",
                "files": ["entry.mjs", "style.css"]
            }))
            .unwrap(),
        )
        .unwrap();
        let err_css = verify_npm_package_static(dir_css.path(), true)
            .expect_err("CSS with missing relative url(...) asset must fail verification")
            .to_string();
        assert!(err_css.contains("icon.svg"), "{err_css}");

        fs::write(
            dir_css.path().join("icon.svg"),
            "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>\n",
        )
        .unwrap();
        fs::write(
            dir_css.path().join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "name": "demo",
                "version": "0.1.0",
                "type": "module",
                "main": "./entry.mjs",
                "files": ["entry.mjs", "style.css", "icon.svg"]
            }))
            .unwrap(),
        )
        .unwrap();
        verify_npm_package_full(dir_css.path(), true)
            .expect("CSS with covered relative url(...) asset must pass full verification");
    }
}
