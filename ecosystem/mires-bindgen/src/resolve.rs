//! Pure-Rust package entry resolution (`package.json`, `node_modules/`, `@types/`) and
//! multi-file TypeScript `.d.ts` dependency graph loader with scope-aware merging.
//!
//! Zero external dependencies, `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Component, Path, PathBuf};

use crate::ast::{
    DtsFile, DtsItem, ExportKind, TsClass, TsExportDirective, TsImport, TsNamespace, TsType,
    TsTypeAlias, TsTypeParam, TsTypeRef,
};
use crate::emit::collect_item_type_refs;
use crate::parser::ParsedDtsFile;
use crate::{infer_module_specifier, infer_module_specifier_from, BindgenError};

/// Resolved `.d.ts` entry point and inferred ES module specifier.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedEntry {
    /// Path on disk to the resolved `.d.ts` / `.d.mts` / `.d.cts` file.
    pub dts_path: PathBuf,
    /// Inferred ES module specifier (e.g. `"marked"`, `"@scope/pkg"`, `"minisearch/SearchableMap"`).
    pub inferred_module: Option<String>,
}

/// Resolves a CLI/API input — a `.d.ts` file path, a package directory, or a bare npm package
/// specifier (`marked`, `@scope/pkg`, `pkg/subpath`) — relative to the current working directory.
pub fn resolve_entry_point(input: &str) -> Result<ResolvedEntry, BindgenError> {
    let cwd = std::env::current_dir().map_err(|source| BindgenError::Io {
        path: PathBuf::from("."),
        source,
    })?;
    resolve_entry_point_in(input, &[cwd.as_path()])
}

/// Resolves an input (file path, package directory, or bare npm package specifier) using `cwd` as
/// the starting directory for relative paths and upward `node_modules/` lookup.
pub fn resolve_entry_point_from(input: &str, cwd: &Path) -> Result<ResolvedEntry, BindgenError> {
    resolve_entry_point_in(input, &[cwd])
}

/// Resolves an input (file path, package directory, or bare npm package specifier) across an
/// ordered list of search roots (e.g. `[js_root, cwd, manifest_dir]`).
///
/// Relative file/directory inputs and bare npm specifiers are searched in `search_roots` order so
/// an explicit JS project root (`--js-dir` or `[package.metadata.mires].js-dir`) takes precedence
/// over fallback directories while still finding crate-local `.d.ts` paths when absent from the JS
/// directory.
pub fn resolve_entry_point_in(
    input: &str,
    search_roots: &[&Path],
) -> Result<ResolvedEntry, BindgenError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(BindgenError::Resolve {
            message: "empty bindgen input specifier".to_owned(),
        });
    }

    let mut roots: Vec<&Path> = Vec::with_capacity(search_roots.len().max(1));
    for root in search_roots {
        if !roots.contains(root) {
            roots.push(*root);
        }
    }
    if roots.is_empty() {
        roots.push(Path::new("."));
    }

    let raw_path = Path::new(trimmed);
    if raw_path.is_absolute() {
        if raw_path.is_file() {
            let inferred_module = infer_module_specifier_from(raw_path, roots.first().copied());
            return Ok(ResolvedEntry {
                dts_path: raw_path.to_path_buf(),
                inferred_module,
            });
        }
        if raw_path.is_dir() {
            if let Some(dts_path) = resolve_package_dir_entry(raw_path, None) {
                let inferred_module =
                    infer_module_specifier(raw_path).or_else(|| infer_module_specifier(&dts_path));
                return Ok(ResolvedEntry {
                    dts_path,
                    inferred_module,
                });
            }
            return Err(BindgenError::Resolve {
                message: format!(
                    "no TypeScript declaration entry found in directory `{}`",
                    raw_path.display()
                ),
            });
        }
        let err = std::fs::metadata(raw_path)
            .err()
            .unwrap_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "not found"));
        return Err(BindgenError::Io {
            path: raw_path.to_path_buf(),
            source: err,
        });
    }

    let mut first_empty_dir: Option<PathBuf> = None;
    for root in &roots {
        let candidate = root.join(raw_path);
        if candidate.is_file() {
            let inferred_module = infer_module_specifier_from(&candidate, Some(root));
            return Ok(ResolvedEntry {
                dts_path: candidate,
                inferred_module,
            });
        }
        if candidate.is_dir() {
            if let Some(dts_path) = resolve_package_dir_entry(&candidate, None) {
                let inferred_module = infer_module_specifier(&candidate)
                    .or_else(|| infer_module_specifier(&dts_path));
                return Ok(ResolvedEntry {
                    dts_path,
                    inferred_module,
                });
            }
            if first_empty_dir.is_none() {
                first_empty_dir = Some(candidate);
            }
        }
    }

    if let Some(dir) = first_empty_dir {
        return Err(BindgenError::Resolve {
            message: format!(
                "no TypeScript declaration entry found in directory `{}`",
                dir.display()
            ),
        });
    }

    // Explicit filesystem path or `.d.*ts` filename that does not exist on disk -> IO error.
    if looks_like_file_path(trimmed) {
        let candidate = roots[0].join(raw_path);
        let err = std::fs::metadata(&candidate)
            .err()
            .unwrap_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "not found"));
        return Err(BindgenError::Io {
            path: raw_path.to_path_buf(),
            source: err,
        });
    }

    // Bare npm package specifier (`marked`, `@scope/pkg`, `pkg/subpath`, `@scope/pkg/subpath`).
    let Some((pkg_name, subpath)) = parse_bare_package_specifier(trimmed) else {
        return Err(BindgenError::Resolve {
            message: format!("invalid package specifier `{trimmed}`"),
        });
    };
    let dt_name = to_definitely_typed_dir(&pkg_name);

    for root in &roots {
        if let Some(dts_path) =
            resolve_bare_package_dts_in_ancestors(root, &pkg_name, subpath.as_deref(), &dt_name)
        {
            return Ok(ResolvedEntry {
                dts_path,
                inferred_module: Some(trimmed.to_owned()),
            });
        }
    }

    let searched = if roots.len() == 1 {
        format!("`{}`", roots[0].display())
    } else {
        roots
            .iter()
            .map(|r| format!("`{}`", r.display()))
            .collect::<Vec<_>>()
            .join(", ")
    };

    Err(BindgenError::Resolve {
        message: format!(
            "could not resolve package `{trimmed}` from {searched} (checked `node_modules/{pkg_name}` \
             and `node_modules/@types/{dt_name}`); run `npm install {pkg_name}` (or \
             `npm install -D @types/{dt_name}`) or pass a `.d.ts` path directly"
        ),
    })
}

fn resolve_bare_package_dts_in_ancestors(
    start_dir: &Path,
    pkg_name: &str,
    subpath: Option<&str>,
    dt_name: &str,
) -> Option<PathBuf> {
    for ancestor in start_dir.ancestors() {
        let nm = ancestor.join("node_modules");
        if !nm.is_dir() {
            continue;
        }
        let pkg_dir = nm.join(pkg_name);
        if pkg_dir.is_dir() {
            if let Some(dts_path) = resolve_package_dir_entry(&pkg_dir, subpath) {
                return Some(dts_path);
            }
        }
        let dt_dir = nm.join("@types").join(dt_name);
        if dt_dir.is_dir() {
            if let Some(dts_path) = resolve_package_dir_entry(&dt_dir, subpath) {
                return Some(dts_path);
            }
        }
    }
    None
}

fn is_skipped_bare_package_specifier(specifier: &str) -> bool {
    matches!(
        specifier,
        "react"
            | "react-dom"
            | "csstype"
            | "scheduler"
            | "prop-types"
            | "@types/react"
            | "@types/react-dom"
            | "fs"
            | "path"
            | "url"
            | "http"
            | "https"
            | "stream"
            | "events"
            | "crypto"
            | "buffer"
            | "util"
            | "os"
            | "net"
            | "tls"
            | "zlib"
            | "child_process"
    ) || specifier.starts_with("react/")
        || specifier.starts_with("react-dom/")
        || specifier.starts_with("@types/react/")
        || specifier.starts_with("@types/react-dom/")
        || specifier.starts_with("node:")
}

fn resolve_bare_package_dts(base_dir: &Path, specifier: &str) -> Option<PathBuf> {
    if is_skipped_bare_package_specifier(specifier) || looks_like_file_path(specifier) {
        return None;
    }
    let (pkg_name, subpath) = parse_bare_package_specifier(specifier)?;
    let dt_name = to_definitely_typed_dir(&pkg_name);
    resolve_bare_package_dts_in_ancestors(base_dir, &pkg_name, subpath.as_deref(), &dt_name)
}

fn is_react_import_specifier(specifier: &str) -> bool {
    matches!(
        specifier,
        "react" | "react/jsx-runtime" | "react/jsx-dev-runtime"
    )
}

fn looks_like_file_path(s: &str) -> bool {
    s.starts_with('.')
        || s.starts_with('/')
        || s.starts_with('\\')
        || s.ends_with(".d.ts")
        || s.ends_with(".d.mts")
        || s.ends_with(".d.cts")
        || s.ends_with(".tsx")
        || s.ends_with(".ts")
        || s.ends_with(".mts")
        || s.ends_with(".cts")
        || (s.len() >= 2 && s.as_bytes()[1] == b':')
}

fn parse_bare_package_specifier(spec: &str) -> Option<(String, Option<String>)> {
    let spec = spec.trim_end_matches('/');
    if spec.is_empty() {
        return None;
    }
    if spec.starts_with('@') {
        let mut parts = spec.splitn(3, '/');
        let scope = parts.next()?;
        let pkg = parts.next()?;
        if scope.len() <= 1 || pkg.is_empty() {
            return None;
        }
        let name = format!("{scope}/{pkg}");
        let sub = parts.next().filter(|s| !s.is_empty()).map(str::to_owned);
        Some((name, sub))
    } else {
        let mut parts = spec.splitn(2, '/');
        let pkg = parts.next()?;
        if pkg.is_empty() {
            return None;
        }
        let sub = parts.next().filter(|s| !s.is_empty()).map(str::to_owned);
        Some((pkg.to_owned(), sub))
    }
}

fn to_definitely_typed_dir(pkg_name: &str) -> String {
    if let Some(rest) = pkg_name.strip_prefix('@') {
        if let Some((scope, pkg)) = rest.split_once('/') {
            return format!("{scope}__{pkg}");
        }
    }
    pkg_name.to_owned()
}

/// Discovers the TypeScript declaration entry inside a package directory using `package.json`
/// (`"exports"` -> `"types"` -> `"typings"` -> `"module"` -> `"main"` -> `index.d.*ts`).
pub(crate) fn resolve_package_dir_entry(pkg_dir: &Path, subpath: Option<&str>) -> Option<PathBuf> {
    let pkg_json_path = pkg_dir.join("package.json");
    if let Ok(contents) = std::fs::read_to_string(&pkg_json_path) {
        if let Some(JsonValue::Object(root)) = parse_json(&contents) {
            if let Some(exports_val) = json_obj_get(&root, "exports") {
                if let Some(found) = resolve_from_exports(pkg_dir, exports_val, subpath) {
                    return Some(found);
                }
            }

            if let Some(sub) = subpath {
                if let Some(found) = resolve_relative_dts_in_dir(pkg_dir, sub) {
                    return Some(found);
                }
                return None;
            }

            for key in ["types", "typings"] {
                if let Some(JsonValue::String(rel)) = json_obj_get(&root, key) {
                    if let Some(found) = resolve_dts_or_dir(pkg_dir, rel) {
                        return Some(found);
                    }
                }
            }

            for key in ["module", "main"] {
                if let Some(JsonValue::String(rel)) = json_obj_get(&root, key) {
                    if let Some(found) = resolve_target_to_dts(pkg_dir, rel) {
                        return Some(found);
                    }
                }
            }
        }
    }

    if let Some(sub) = subpath {
        return resolve_relative_dts_in_dir(pkg_dir, sub);
    }

    for index_name in ["index.d.ts", "index.d.mts", "index.d.cts"] {
        let candidate = pkg_dir.join(index_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn resolve_from_exports(
    pkg_dir: &Path,
    exports_val: &JsonValue,
    subpath: Option<&str>,
) -> Option<PathBuf> {
    match exports_val {
        JsonValue::String(rel) => {
            if subpath.is_none() {
                resolve_target_to_dts(pkg_dir, rel)
            } else {
                None
            }
        }
        JsonValue::Array(_) => {
            if subpath.is_none() {
                resolve_exports_condition(pkg_dir, exports_val, None)
            } else {
                None
            }
        }
        JsonValue::Object(entries) => {
            let is_subpath_map = entries.iter().any(|(k, _)| k.starts_with('.'));
            if !is_subpath_map {
                return if subpath.is_none() {
                    resolve_exports_condition(pkg_dir, exports_val, None)
                } else {
                    None
                };
            }

            let export_key = match subpath {
                None => ".".to_owned(),
                Some(sub) => format!("./{}", sub.trim_start_matches("./")),
            };

            if let Some(val) = json_obj_get(entries, &export_key) {
                if let Some(found) = resolve_exports_condition(pkg_dir, val, None) {
                    return Some(found);
                }
            }

            // Simple wildcard export keys such as `"./*"` or `"./dist/*"`.
            for (pattern, val) in entries {
                if let Some(matched) = match_export_wildcard(pattern, &export_key) {
                    if let Some(found) = resolve_exports_condition(pkg_dir, val, Some(matched)) {
                        return Some(found);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn match_export_wildcard<'a>(pattern: &str, key: &'a str) -> Option<&'a str> {
    let (prefix, suffix) = pattern.split_once('*')?;
    let rest = key.strip_prefix(prefix)?;
    let middle = rest.strip_suffix(suffix)?;
    if middle.is_empty() {
        None
    } else {
        Some(middle)
    }
}

fn resolve_exports_condition(
    pkg_dir: &Path,
    val: &JsonValue,
    wildcard_sub: Option<&str>,
) -> Option<PathBuf> {
    match val {
        JsonValue::String(rel) => {
            let expanded = match wildcard_sub {
                Some(sub) => rel.replace('*', sub),
                None => rel.clone(),
            };
            resolve_target_to_dts(pkg_dir, &expanded)
        }
        JsonValue::Array(items) => {
            for item in items {
                if let Some(found) = resolve_exports_condition(pkg_dir, item, wildcard_sub) {
                    return Some(found);
                }
            }
            None
        }
        JsonValue::Object(conds) => {
            // 1. Versioned TypeScript `exports` conditions (`"types@>=5.5"`, `"types@*"`, ...).
            //    Modern open-ended lower bounds (`>=X.Y` / `>X.Y`, highest first) and wildcards
            //    (`*`) take precedence over bare `"types"` (which packages like `jotai@3` use for
            //    legacy error stubs). Upper-bound-only legacy keys (`<X.Y` / `<=X.Y`) never beat
            //    modern `>=` keys or bare `"types"`.
            let mut modern_types: Vec<(TsVersion, bool, usize, &JsonValue)> = Vec::new();
            let mut wildcard_types: Vec<&JsonValue> = Vec::new();
            let mut exact_types: Vec<(TsVersion, usize, &JsonValue)> = Vec::new();
            let mut legacy_types: Vec<(TsVersion, usize, &JsonValue)> = Vec::new();
            for (idx, (key, inner)) in conds.iter().enumerate() {
                let Some(kind) = parse_versioned_types_condition(key) else {
                    continue;
                };
                match kind {
                    VersionedTypesCond::ModernLowerBound { ver, strict_gt } => {
                        modern_types.push((ver, strict_gt, idx, inner));
                    }
                    VersionedTypesCond::Wildcard => wildcard_types.push(inner),
                    VersionedTypesCond::ExactOrCaret(ver) => exact_types.push((ver, idx, inner)),
                    VersionedTypesCond::LegacyBounded(ver) => legacy_types.push((ver, idx, inner)),
                }
            }
            modern_types.sort_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)).then_with(|| a.2.cmp(&b.2)));
            for (_, _, _, inner) in modern_types {
                if let Some(found) = resolve_exports_condition(pkg_dir, inner, wildcard_sub) {
                    return Some(found);
                }
            }
            for inner in wildcard_types {
                if let Some(found) = resolve_exports_condition(pkg_dir, inner, wildcard_sub) {
                    return Some(found);
                }
            }

            // 2. Standard unversioned `exports` conditions.
            const PRIORITY: &[&str] = &["types", "import", "default", "node", "browser", "require"];
            for key in PRIORITY {
                if let Some(inner) = json_obj_get(conds, key) {
                    if let Some(found) = resolve_exports_condition(pkg_dir, inner, wildcard_sub) {
                        return Some(found);
                    }
                }
            }

            // 3. Last-resort fallback to exact/caret or upper-bounded `types@...` entries if no
            //    modern versioned or standard condition resolved to an existing `.d.ts` file.
            exact_types.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (_, _, inner) in exact_types {
                if let Some(found) = resolve_exports_condition(pkg_dir, inner, wildcard_sub) {
                    return Some(found);
                }
            }
            legacy_types.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (_, _, inner) in legacy_types {
                if let Some(found) = resolve_exports_condition(pkg_dir, inner, wildcard_sub) {
                    return Some(found);
                }
            }
            None
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct TsVersion(u32, u32, u32);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VersionedTypesCond {
    /// Open-ended modern floor such as `types@>=5.5` or `types@>5.0` (no upper bound).
    ModernLowerBound { ver: TsVersion, strict_gt: bool },
    /// Unconstrained wildcard (`types@*`).
    Wildcard,
    /// Exact, caret, or tilde selector (`types@5.5`, `types@^5.0`, `types@~5.5`).
    ExactOrCaret(TsVersion),
    /// Range containing an upper bound (`types@<5.0`, `types@<=4.9`, `types@>=4.5 <5.0`).
    LegacyBounded(TsVersion),
}

fn parse_versioned_types_condition(key: &str) -> Option<VersionedTypesCond> {
    let raw = key.strip_prefix("types@")?.trim();
    if raw.is_empty() {
        return None;
    }
    if raw == "*" {
        return Some(VersionedTypesCond::Wildcard);
    }

    // Tokenize comparator expressions while supporting optional whitespace after operators
    // (e.g. `>=5.5`, `>= 5.5`, `>=4.5 <5.0`, `<=4.7`, `*`).
    let mut best_lower: Option<(TsVersion, bool)> = None;
    let mut best_upper: Option<TsVersion> = None;
    let mut best_exact: Option<TsVersion> = None;
    let mut saw_wildcard = false;

    let mut rest = raw;
    while !rest.is_empty() {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        if let Some(after) = rest.strip_prefix('*') {
            if after.is_empty() || after.starts_with(char::is_whitespace) {
                saw_wildcard = true;
                rest = after;
                continue;
            }
            return None;
        }
        let (op, after_op) = if let Some(s) = rest.strip_prefix(">=") {
            (">=", s)
        } else if let Some(s) = rest.strip_prefix("<=") {
            ("<=", s)
        } else if let Some(s) = rest.strip_prefix('>') {
            (">", s)
        } else if let Some(s) = rest.strip_prefix('<') {
            ("<", s)
        } else if let Some(s) = rest.strip_prefix('^') {
            ("^", s)
        } else if let Some(s) = rest.strip_prefix('~') {
            ("~", s)
        } else if let Some(s) = rest.strip_prefix('=') {
            ("=", s)
        } else {
            ("", rest)
        };
        let after_op = after_op.trim_start();
        let token_len = after_op.find(char::is_whitespace).unwrap_or(after_op.len());
        let ver_str = &after_op[..token_len];
        let ver = parse_ts_version(ver_str)?;
        rest = &after_op[token_len..];

        match op {
            ">=" => {
                let candidate = (ver, false);
                if best_lower.is_none_or(|prev| candidate > prev) {
                    best_lower = Some(candidate);
                }
            }
            ">" => {
                let candidate = (ver, true);
                if best_lower.is_none_or(|prev| candidate > prev) {
                    best_lower = Some(candidate);
                }
            }
            "<=" | "<" => {
                if best_upper.is_none_or(|prev| ver > prev) {
                    best_upper = Some(ver);
                }
            }
            "^" | "~" | "=" | "" => {
                if best_exact.is_none_or(|prev| ver > prev) {
                    best_exact = Some(ver);
                }
            }
            _ => return None,
        }
    }

    if let Some(upper) = best_upper {
        let rank_ver = best_lower.map_or(upper, |(lo, _)| lo.max(upper));
        return Some(VersionedTypesCond::LegacyBounded(rank_ver));
    }
    if let Some((ver, strict_gt)) = best_lower {
        return Some(VersionedTypesCond::ModernLowerBound { ver, strict_gt });
    }
    if let Some(ver) = best_exact {
        return Some(VersionedTypesCond::ExactOrCaret(ver));
    }
    if saw_wildcard {
        return Some(VersionedTypesCond::Wildcard);
    }
    None
}

fn parse_ts_version(raw: &str) -> Option<TsVersion> {
    let core = raw.split(['-', '+']).next()?.trim();
    if core.is_empty() {
        return None;
    }
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = match parts.next() {
        Some(s) if s == "x" || s == "X" || s == "*" => 0,
        Some(s) => s.parse::<u32>().ok()?,
        None => 0,
    };
    let patch = match parts.next() {
        Some(s) if s == "x" || s == "X" || s == "*" => 0,
        Some(s) => s.parse::<u32>().ok()?,
        None => 0,
    };
    if parts.next().is_some() {
        return None;
    }
    Some(TsVersion(major, minor, patch))
}

fn resolve_dts_or_dir(base_dir: &Path, rel: &str) -> Option<PathBuf> {
    let cleaned = rel.trim();
    if cleaned.is_empty() {
        return None;
    }
    let joined = base_dir.join(cleaned);
    if joined.is_file() && is_dts_path(&joined) {
        return Some(joined);
    }
    resolve_relative_dts_in_dir(base_dir, cleaned)
}

fn resolve_target_to_dts(base_dir: &Path, rel: &str) -> Option<PathBuf> {
    let cleaned = rel.trim();
    if cleaned.is_empty() {
        return None;
    }
    resolve_relative_dts_in_dir(base_dir, cleaned)
}

fn is_dts_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    name.ends_with(".d.ts") || name.ends_with(".d.mts") || name.ends_with(".d.cts")
}

/// Resolves a relative specifier (`./foo.js`, `./foo`, `../types`, `extra.d.ts`) from `base_dir`
/// to an existing `.d.ts` / `.d.mts` / `.d.cts` file on disk.
pub(crate) fn resolve_relative_dts_in_dir(base_dir: &Path, specifier: &str) -> Option<PathBuf> {
    let trimmed = specifier.trim();
    if trimmed.is_empty() {
        return None;
    }
    let raw = base_dir.join(trimmed);

    // 1. Direct `.d.ts` / `.d.mts` / `.d.cts` hit.
    if is_dts_path(&raw) && raw.is_file() {
        return Some(raw);
    }

    // 2. TypeScript ESM extension swapping (`.mjs` -> `.d.mts`, `.cjs` -> `.d.cts`, `.js` -> `.d.ts`, etc.).
    let swap_candidates: &[(&str, &[&str])] = &[
        (".mjs", &[".d.mts", ".d.ts"]),
        (".mts", &[".d.mts", ".d.ts"]),
        (".cjs", &[".d.cts", ".d.ts"]),
        (".cts", &[".d.cts", ".d.ts"]),
        (".js", &[".d.ts", ".d.mts", ".d.cts"]),
        (".jsx", &[".d.ts", ".d.mts", ".d.cts"]),
        (".ts", &[".d.ts", ".d.mts", ".d.cts"]),
        (".tsx", &[".d.ts", ".d.mts", ".d.cts"]),
    ];
    for (src_ext, dts_exts) in swap_candidates {
        if let Some(stem) = trimmed.strip_suffix(src_ext) {
            for dts_ext in *dts_exts {
                let candidate = base_dir.join(format!("{stem}{dts_ext}"));
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
            return None;
        }
    }

    // 3. Extensionless specifier: try `<spec>.d.ts`, `<spec>.d.mts`, `<spec>.d.cts`.
    for ext in [".d.ts", ".d.mts", ".d.cts"] {
        let candidate = base_dir.join(format!("{trimmed}{ext}"));
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    // 4. Directory index: `<spec>/index.d.ts`, `<spec>/index.d.mts`, `<spec>/index.d.cts`.
    if raw.is_dir() {
        for index_name in ["index.d.ts", "index.d.mts", "index.d.cts"] {
            let candidate = raw.join(index_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn is_relative_specifier(spec: &str) -> bool {
    spec.starts_with("./") || spec.starts_with("../") || spec == "." || spec == ".."
}

fn canonicalize_or_normalize(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    let mut normalized = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

// ============================================================================
// Multi-file `.d.ts` graph loading & scope-aware merging
// ============================================================================

/// Phase 2 of the bindgen pipeline: a single-file or multi-file TypeScript declaration program
/// whose export directives and relative module imports have been resolved and merged.
///
/// Consumed into an immutable [`crate::IndexedProgram`] via [`ResolvedDtsProgram::index`] before
/// Rust code emission.
///
/// ```compile_fail
/// use mires_bindgen::ParsedDtsFile;
///
/// let resolved = ParsedDtsFile::parse_str("export function hi(): void;")
///     .unwrap()
///     .resolve_single();
/// // Cannot skip symbol indexing and call `.emit()` directly on `ResolvedDtsProgram`:
/// let _ = resolved.emit();
/// ```
#[derive(Clone, Debug)]
pub struct ResolvedDtsProgram {
    file: DtsFile,
}

impl ParsedDtsFile {
    /// Applies single-file export directives (`export default Ident`, `export = Ident`,
    /// `export { foo as bar }`) and consumes this parsed file into a [`ResolvedDtsProgram`].
    #[must_use]
    pub fn resolve_single(self) -> ResolvedDtsProgram {
        let mut file = self.into_inner();
        apply_single_file_export_directives(&mut file);
        ResolvedDtsProgram { file }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ImportFollowPolicy {
    EntryOnly,
    FollowImports,
}

impl ResolvedDtsProgram {
    /// Loads `entry_path`, optionally follows relative imports/re-exports/triple-slash
    /// references, and returns one scope-merged [`ResolvedDtsProgram`] ready for indexing.
    pub fn load_file(entry_path: &Path, follow_imports: bool) -> Result<Self, BindgenError> {
        let policy = if follow_imports {
            ImportFollowPolicy::FollowImports
        } else {
            ImportFollowPolicy::EntryOnly
        };
        let file = load_and_merge_file(entry_path, policy)?;
        Ok(Self { file })
    }

    /// Non-fatal diagnostics collected during parsing and module resolution.
    #[must_use]
    pub fn warnings(&self) -> &[String] {
        &self.file.warnings
    }

    pub(crate) fn into_inner(self) -> DtsFile {
        self.file
    }
}

/// Loads `entry_path`, optionally follows relative imports/re-exports/triple-slash references,
/// and returns one scope-merged [`DtsFile`] ready for code generation.
fn load_and_merge_file(
    entry_path: &Path,
    policy: ImportFollowPolicy,
) -> Result<DtsFile, BindgenError> {
    if policy == ImportFollowPolicy::EntryOnly {
        let mut parsed = read_and_parse_dts(entry_path)?;
        apply_single_file_export_directives(&mut parsed);
        return Ok(parsed);
    }

    let mut loader = GraphLoader::default();
    let entry_canon = canonicalize_or_normalize(entry_path);
    loader.load_recursive(entry_path, &entry_canon, 0)?;

    // Single-file fast path when no relative sub-files were pulled in.
    if loader.files.len() <= 1 {
        let mut entry = loader
            .files
            .remove(&entry_canon)
            .expect("entry file was loaded");
        for w in loader.warnings {
            entry.decl_warnings.push((None, w.clone()));
            entry.warnings.push(w);
        }
        apply_single_file_export_directives(&mut entry);
        return Ok(entry);
    }

    let merger = GraphMerger {
        files: &loader.files,
        resolved_targets: &loader.resolved_targets,
        bare_external_files: &loader.bare_external_files,
    };
    let mut merged = merger.merge(&entry_canon);
    for w in loader.warnings {
        merged.decl_warnings.push((None, w.clone()));
        merged.warnings.push(w);
    }
    Ok(merged)
}

fn read_and_parse_dts(path: &Path) -> Result<DtsFile, BindgenError> {
    let source = std::fs::read_to_string(path).map_err(|source| BindgenError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut file = ParsedDtsFile::parse_str(&source)?.into_inner();
    let label = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned)
        .unwrap_or_else(|| path.display().to_string());
    for warning in &mut file.warnings {
        if !warning.starts_with(&label) {
            *warning = format!("{label}: {warning}");
        }
    }
    for (_, warning) in &mut file.decl_warnings {
        if !warning.starts_with(&label) {
            *warning = format!("{label}: {warning}");
        }
    }
    Ok(file)
}

/// Applies local export directives (`export default Foo`, `export = Foo`, `export { Foo as default }`,
/// `export { foo as bar }`) to a single parsed [`DtsFile`].
fn apply_single_file_export_directives(file: &mut DtsFile) {
    let mut default_targets: BTreeSet<String> = BTreeSet::new();
    let mut renamed_exports: Vec<(String, String)> = Vec::new();

    for exp in &file.exports {
        match exp {
            TsExportDirective::DefaultIdent(name) | TsExportDirective::ExportEquals(name) => {
                default_targets.insert(name.clone());
            }
            TsExportDirective::LocalNamed { bindings, .. } => {
                for b in bindings {
                    if b.alias == "default" {
                        default_targets.insert(b.source_name.clone());
                    } else if b.alias != b.source_name {
                        renamed_exports.push((b.source_name.clone(), b.alias.clone()));
                    }
                }
            }
            TsExportDirective::StarFrom { .. }
            | TsExportDirective::NamespaceFrom { .. }
            | TsExportDirective::NamedFrom { .. }
            | TsExportDirective::AsNamespace(_) => {}
        }
    }

    if !default_targets.is_empty() {
        for item in &mut file.items {
            if let Some(name) = item.name().map(str::to_owned) {
                if default_targets.contains(&name) {
                    set_item_default_export(item);
                }
            }
        }
    }

    if !renamed_exports.is_empty() {
        let mut extras = Vec::new();
        for (src, alias) in renamed_exports {
            for item in &file.items {
                if item.name() == Some(src.as_str()) {
                    if let Some(renamed) = clone_item_with_export_alias(item, &alias) {
                        extras.push(renamed);
                    }
                }
            }
        }
        file.items.extend(extras);
    }
}

const MAX_BARE_IMPORT_DEPTH: usize = 2;
const MAX_BARE_EXTERNAL_FILES: usize = 48;

#[derive(Default)]
struct GraphLoader {
    files: BTreeMap<PathBuf, DtsFile>,
    resolved_targets: BTreeMap<(PathBuf, String), PathBuf>,
    bare_external_files: BTreeSet<PathBuf>,
    visited: BTreeSet<PathBuf>,
    warnings: Vec<String>,
}

enum NextTarget {
    Reference(String),
    Relative(String),
    BareReexport(String),
    BareSiblingImport(String),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RelativeLoadKind {
    ReferenceDirective,
    ImportOrExport,
}

impl RelativeLoadKind {
    const fn label(self) -> &'static str {
        match self {
            Self::ReferenceDirective => "/// <reference path>",
            Self::ImportOrExport => "relative import/export",
        }
    }
}

impl GraphLoader {
    fn load_recursive(
        &mut self,
        orig_path: &Path,
        canon_path: &Path,
        bare_depth: usize,
    ) -> Result<(), BindgenError> {
        if !self.visited.insert(canon_path.to_path_buf()) {
            return Ok(());
        }

        let parsed = read_and_parse_dts(orig_path)?;
        let base_dir = orig_path.parent().unwrap_or_else(|| Path::new("."));
        let locally_reexported = collect_locally_reexported(&parsed);
        let next_targets = collect_next_targets(&parsed, &locally_reexported, bare_depth);

        self.files.insert(canon_path.to_path_buf(), parsed);

        for target in next_targets {
            match target {
                NextTarget::Reference(spec) => {
                    self.load_relative_target(
                        orig_path,
                        canon_path,
                        base_dir,
                        spec,
                        RelativeLoadKind::ReferenceDirective,
                        bare_depth,
                    )?;
                }
                NextTarget::Relative(spec) => {
                    self.load_relative_target(
                        orig_path,
                        canon_path,
                        base_dir,
                        spec,
                        RelativeLoadKind::ImportOrExport,
                        bare_depth,
                    )?;
                }
                NextTarget::BareReexport(spec) => {
                    if let Some(target_path) = resolve_bare_package_dts(base_dir, &spec) {
                        let target_canon = canonicalize_or_normalize(&target_path);
                        self.resolved_targets
                            .insert((canon_path.to_path_buf(), spec), target_canon.clone());
                        self.load_recursive(&target_path, &target_canon, bare_depth)?;
                    }
                }
                NextTarget::BareSiblingImport(spec) => {
                    if self.bare_external_files.len() >= MAX_BARE_EXTERNAL_FILES {
                        continue;
                    }
                    if let Some(target_path) = resolve_bare_package_dts(base_dir, &spec) {
                        let target_canon = canonicalize_or_normalize(&target_path);
                        self.resolved_targets
                            .insert((canon_path.to_path_buf(), spec), target_canon.clone());
                        self.bare_external_files.insert(target_canon.clone());
                        if let Err(err) =
                            self.load_recursive(&target_path, &target_canon, bare_depth + 1)
                        {
                            // Sibling npm declarations are best-effort supporting types; never abort
                            // bindgen on an unrelated peer package parse quirk.
                            self.warnings.push(format!(
                                "{}: skipped sibling declaration `{}`: {err}",
                                orig_path.display(),
                                target_path.display()
                            ));
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn load_relative_target(
        &mut self,
        orig_path: &Path,
        canon_path: &Path,
        base_dir: &Path,
        spec: String,
        kind: RelativeLoadKind,
        bare_depth: usize,
    ) -> Result<(), BindgenError> {
        if let Some(target_path) = resolve_relative_dts_in_dir(base_dir, &spec) {
            let target_canon = canonicalize_or_normalize(&target_path);
            self.resolved_targets
                .insert((canon_path.to_path_buf(), spec), target_canon.clone());
            if bare_depth > 0 {
                self.bare_external_files.insert(target_canon.clone());
            }
            self.load_recursive(&target_path, &target_canon, bare_depth)?;
        } else if bare_depth == 0
            && !spec.ends_with(".json")
            && !spec.ends_with(".css")
            && !spec.ends_with(".wasm")
        {
            self.warnings.push(format!(
                "could not resolve {} `{spec}` from `{}`",
                kind.label(),
                orig_path.display()
            ));
        }
        Ok(())
    }
}

/// Local names re-exported from a file (`export { Foo }`, `export default Foo`, `export = Foo`),
/// used to follow `import { Foo } from "pkg"; export { Foo };` without pulling in unrelated imports.
fn collect_locally_reexported(parsed: &DtsFile) -> BTreeSet<String> {
    let mut locally_reexported = BTreeSet::new();
    for exp in &parsed.exports {
        match exp {
            TsExportDirective::LocalNamed { bindings, .. } => {
                for b in bindings {
                    locally_reexported.insert(b.source_name.clone());
                }
            }
            TsExportDirective::DefaultIdent(name) | TsExportDirective::ExportEquals(name) => {
                locally_reexported.insert(name.clone());
            }
            TsExportDirective::StarFrom { .. }
            | TsExportDirective::NamespaceFrom { .. }
            | TsExportDirective::NamedFrom { .. }
            | TsExportDirective::AsNamespace(_) => {}
        }
    }
    locally_reexported
}

fn collect_next_targets(
    parsed: &DtsFile,
    locally_reexported: &BTreeSet<String>,
    bare_depth: usize,
) -> Vec<NextTarget> {
    let mut next_targets = Vec::new();
    for ref_path in &parsed.references {
        if !Path::new(ref_path).is_absolute() {
            next_targets.push(NextTarget::Reference(ref_path.clone()));
        }
    }
    for imp in &parsed.imports {
        match imp {
            TsImport::SideEffect { specifier } => {
                if is_relative_specifier(specifier) {
                    next_targets.push(NextTarget::Relative(specifier.clone()));
                }
            }
            TsImport::Clause {
                specifier,
                bindings,
                ..
            } => {
                if is_relative_specifier(specifier) {
                    next_targets.push(NextTarget::Relative(specifier.clone()));
                } else if import_bindings_reexported(bindings, locally_reexported) {
                    next_targets.push(NextTarget::BareReexport(specifier.clone()));
                } else if bare_depth < MAX_BARE_IMPORT_DEPTH
                    && !is_skipped_bare_package_specifier(specifier)
                {
                    next_targets.push(NextTarget::BareSiblingImport(specifier.clone()));
                }
            }
            TsImport::EqualsRequire { alias, specifier } => {
                if is_relative_specifier(specifier) {
                    next_targets.push(NextTarget::Relative(specifier.clone()));
                } else if locally_reexported.contains(alias) {
                    next_targets.push(NextTarget::BareReexport(specifier.clone()));
                } else if bare_depth < MAX_BARE_IMPORT_DEPTH
                    && !is_skipped_bare_package_specifier(specifier)
                {
                    next_targets.push(NextTarget::BareSiblingImport(specifier.clone()));
                }
            }
        }
    }
    for exp in &parsed.exports {
        let spec = match exp {
            TsExportDirective::StarFrom { specifier, .. }
            | TsExportDirective::NamespaceFrom { specifier, .. }
            | TsExportDirective::NamedFrom { specifier, .. } => Some(specifier),
            TsExportDirective::LocalNamed { .. }
            | TsExportDirective::DefaultIdent(_)
            | TsExportDirective::ExportEquals(_)
            | TsExportDirective::AsNamespace(_) => None,
        };
        if let Some(spec) = spec {
            if is_relative_specifier(spec) {
                next_targets.push(NextTarget::Relative(spec.clone()));
            } else {
                next_targets.push(NextTarget::BareReexport(spec.clone()));
            }
        }
    }
    next_targets
}

fn import_bindings_reexported(
    bindings: &crate::ast::ImportBindings,
    locally_reexported: &BTreeSet<String>,
) -> bool {
    if locally_reexported.is_empty() {
        return false;
    }
    if bindings
        .default_binding()
        .is_some_and(|n| locally_reexported.contains(n))
    {
        return true;
    }
    if bindings
        .namespace_binding()
        .is_some_and(|n| locally_reexported.contains(n))
    {
        return true;
    }
    bindings
        .named()
        .iter()
        .any(|b| locally_reexported.contains(&b.alias))
}

struct GraphMerger<'a> {
    files: &'a BTreeMap<PathBuf, DtsFile>,
    resolved_targets: &'a BTreeMap<(PathBuf, String), PathBuf>,
    bare_external_files: &'a BTreeSet<PathBuf>,
}

impl<'a> GraphMerger<'a> {
    fn merge(&self, entry_canon: &Path) -> DtsFile {
        let mut active_stack = BTreeSet::new();
        let public_items = self.collect_module_exports(entry_canon, &mut active_stack);

        // Preserve React import declarations across loaded files so downstream React component
        // detection recognizes aliased React namespaces (`import * as React$1 from "react"`).
        let mut react_imports = Vec::new();
        for file in self.files.values() {
            for imp in &file.imports {
                let spec = match imp {
                    TsImport::SideEffect { specifier }
                    | TsImport::Clause { specifier, .. }
                    | TsImport::EqualsRequire { specifier, .. } => specifier.as_str(),
                };
                if is_react_import_specifier(spec) {
                    react_imports.push(imp.clone());
                }
            }
        }

        // Build supporting type pool (never functions or constants from non-re-exported files!).
        let supporting_pool = self.build_supporting_type_pool(entry_canon);

        // Track type names already emitted in `public_items`.
        let mut defined_public_types: BTreeSet<String> = BTreeSet::new();
        for item in &public_items {
            if is_type_declaration(item) {
                if let Some(name) = item.name() {
                    defined_public_types.insert(name.to_owned());
                }
            }
        }

        // Transitive dependency closure over referenced types starting from `public_items`.
        let mut queue: VecDeque<String> = VecDeque::new();
        let mut visited_names: BTreeSet<String> = BTreeSet::new();
        for item in &public_items {
            let mut refs = Vec::new();
            collect_item_type_refs(item, &mut refs);
            for r in refs {
                if visited_names.insert(r.clone()) {
                    queue.push_back(r);
                }
            }
        }

        let mut needed_supporting: Vec<DtsItem> = Vec::new();
        let mut emitted_supporting_names: BTreeSet<String> = BTreeSet::new();
        while let Some(name) = queue.pop_front() {
            if defined_public_types.contains(&name)
                || !emitted_supporting_names.insert(name.clone())
            {
                continue;
            }
            if let Some(items) = supporting_pool.get(&name) {
                for item in items {
                    let mut refs = Vec::new();
                    collect_item_type_refs(item, &mut refs);
                    for dep in refs {
                        if visited_names.insert(dep.clone()) {
                            queue.push_back(dep);
                        }
                    }
                    needed_supporting.push(item.clone());
                }
            }
        }

        let mut merged_items = public_items;
        merged_items.extend(needed_supporting);

        let kept_decl_names: BTreeSet<String> = merged_items
            .iter()
            .filter_map(|item| item.name().map(str::to_owned))
            .collect();

        // Gather warnings across entry-package files in deterministic order, dropping parser
        // warnings owned by dead sibling declarations that were never pulled into `merged_items`.
        let mut decl_warnings = Vec::new();
        if let Some(entry_file) = self.files.get(entry_canon) {
            decl_warnings.extend(entry_file.decl_warnings.iter().cloned());
        }
        for (path, file) in self.files {
            if path != entry_canon && !self.bare_external_files.contains(path) {
                for (owner, msg) in &file.decl_warnings {
                    let keep = owner
                        .as_deref()
                        .is_none_or(|name| kept_decl_names.contains(name));
                    if keep {
                        decl_warnings.push((owner.clone(), msg.clone()));
                    }
                }
            }
        }
        let warnings = decl_warnings.iter().map(|(_, m)| m.clone()).collect();

        DtsFile {
            items: merged_items,
            imports: react_imports,
            exports: Vec::new(),
            references: Vec::new(),
            warnings,
            decl_warnings,
        }
    }

    fn resolve_target(&self, from_file: &Path, specifier: &str) -> Option<PathBuf> {
        if let Some(cached) = self
            .resolved_targets
            .get(&(from_file.to_path_buf(), specifier.to_owned()))
        {
            return self.files.contains_key(cached).then(|| cached.clone());
        }
        let base_dir = from_file.parent().unwrap_or_else(|| Path::new("."));
        let found = if is_relative_specifier(specifier) {
            resolve_relative_dts_in_dir(base_dir, specifier)?
        } else {
            resolve_bare_package_dts(base_dir, specifier)?
        };
        let canon = canonicalize_or_normalize(&found);
        self.files.contains_key(&canon).then_some(canon)
    }

    fn collect_module_exports(
        &self,
        file_canon: &Path,
        active_stack: &mut BTreeSet<PathBuf>,
    ) -> Vec<DtsItem> {
        if !active_stack.insert(file_canon.to_path_buf()) {
            return Vec::new();
        }
        let Some(file) = self.files.get(file_canon) else {
            active_stack.remove(file_canon);
            return Vec::new();
        };

        let is_module = !file.imports.is_empty()
            || !file.exports.is_empty()
            || file.items.iter().any(DtsItem::is_exported);

        let mut local_by_name: BTreeMap<String, Vec<DtsItem>> = BTreeMap::new();
        for item in &file.items {
            if let Some(name) = item.name() {
                local_by_name
                    .entry(name.to_owned())
                    .or_default()
                    .push(item.clone());
            }
        }

        let mut out: Vec<DtsItem> = Vec::new();
        let mut directly_exported: BTreeSet<String> = BTreeSet::new();

        // 1. Direct exports (or all items if ambient script file).
        for item in &file.items {
            if !is_module || item.is_exported() {
                if let Some(name) = item.name() {
                    directly_exported.insert(name.to_owned());
                }
                out.push(item.clone());
            }
        }

        let mut collector = ModuleExportCollector {
            merger: self,
            file_canon,
            file,
            local_by_name,
            directly_exported,
            out,
            active_stack,
        };

        // 2. Non-declaration export directives.
        for exp in &file.exports {
            collector.apply_export_directive(exp);
        }

        // 3. Triple-slash `/// <reference path="..." />` ambient includes.
        for ref_path in &file.references {
            if let Some(target_canon) = collector.merger.resolve_target(file_canon, ref_path) {
                let ref_items = collector
                    .merger
                    .collect_module_exports(&target_canon, collector.active_stack);
                for item in ref_items {
                    let dominated = item
                        .name()
                        .is_some_and(|n| collector.directly_exported.contains(n))
                        && !matches!(item, DtsItem::Function(_) | DtsItem::Interface(_));
                    if !dominated {
                        collector.out.push(item);
                    }
                }
            }
        }

        let out = collector.out;
        active_stack.remove(file_canon);
        out
    }

    fn build_supporting_type_pool(&self, entry_canon: &Path) -> BTreeMap<String, Vec<DtsItem>> {
        let mut pool: BTreeMap<String, Vec<DtsItem>> = BTreeMap::new();

        // Process entry file first, then entry-package files, then external sibling packages.
        let mut ordered_paths: Vec<&PathBuf> = self.files.keys().collect();
        ordered_paths.sort_by_key(|p| {
            (
                i32::from(p.as_path() != entry_canon),
                i32::from(self.bare_external_files.contains(p.as_path())),
            )
        });

        for file_path in &ordered_paths {
            let Some(file) = self.files.get(*file_path) else {
                continue;
            };
            for item in &file.items {
                if let Some(supporting) = to_supporting_type_item(item) {
                    if let Some(name) = supporting.name() {
                        let entry = pool.entry(name.to_owned()).or_default();
                        // Merge multiple interface declarations, and preserve value-space `const`
                        // alongside type-space declarations (`declare const Mode = ...; type Mode = ...`)
                        // so `typeof Mode` resolves cleanly.
                        let is_const = matches!(supporting, DtsItem::Const(_));
                        let has_type = entry.iter().any(|it| !matches!(it, DtsItem::Const(_)));
                        let has_const = entry.iter().any(|it| matches!(it, DtsItem::Const(_)));
                        if entry.is_empty()
                            || matches!(supporting, DtsItem::Interface(_))
                            || (is_const && !has_const)
                            || (!is_const && !has_type)
                        {
                            entry.push(supporting);
                        }
                    }
                }
            }
        }

        // Register local import aliases (`import { A as B } from "./sub"` and `import * as Ns from "./sub"`).
        for file_path in &ordered_paths {
            let Some(file) = self.files.get(*file_path) else {
                continue;
            };
            for imp in &file.imports {
                let TsImport::Clause {
                    specifier,
                    bindings,
                    ..
                } = imp
                else {
                    continue;
                };
                let Some(target_canon) = self.resolve_target(file_path, specifier) else {
                    continue;
                };
                let Some(target_file) = self.files.get(&target_canon) else {
                    continue;
                };

                if let Some(ns_alias) = bindings.namespace_binding() {
                    if !pool.contains_key(ns_alias) {
                        let exported =
                            self.collect_module_exports(&target_canon, &mut BTreeSet::new());
                        let source_items = if exported.is_empty() {
                            &target_file.items
                        } else {
                            &exported
                        };
                        let type_items: Vec<DtsItem> = source_items
                            .iter()
                            .filter_map(to_supporting_type_item)
                            .collect();
                        if !type_items.is_empty() {
                            pool.insert(
                                ns_alias.to_owned(),
                                vec![DtsItem::Namespace(TsNamespace {
                                    doc: None,
                                    name: ns_alias.to_owned(),
                                    export: ExportKind::Local,
                                    items: type_items,
                                })],
                            );
                        }
                    }
                }

                if let Some(def_alias) = bindings.default_binding() {
                    if !pool.contains_key(def_alias) {
                        let exported =
                            self.collect_module_exports(&target_canon, &mut BTreeSet::new());
                        let def_item = exported
                            .iter()
                            .chain(target_file.items.iter())
                            .find(|it| it.is_default_export())
                            .and_then(to_supporting_type_item);
                        if let Some(def_item) = def_item {
                            if let Some(src_name) = def_item.name() {
                                if src_name != def_alias {
                                    pool.insert(
                                        def_alias.to_owned(),
                                        vec![make_type_alias_redirect(
                                            def_alias,
                                            src_name,
                                            item_type_params(&def_item),
                                        )],
                                    );
                                }
                            }
                        }
                    }
                }

                for b in bindings.named() {
                    if b.alias != b.source_name && !pool.contains_key(&b.alias) {
                        let exported =
                            self.collect_module_exports(&target_canon, &mut BTreeSet::new());
                        let type_params = exported
                            .iter()
                            .chain(target_file.items.iter())
                            .find(|it| it.name() == Some(b.source_name.as_str()))
                            .map(item_type_params)
                            .unwrap_or_default();
                        pool.insert(
                            b.alias.clone(),
                            vec![make_type_alias_redirect(
                                &b.alias,
                                &b.source_name,
                                type_params,
                            )],
                        );
                    }
                }
            }
        }

        pool
    }
}

struct ModuleExportCollector<'a, 'b> {
    merger: &'a GraphMerger<'a>,
    file_canon: &'b Path,
    file: &'a DtsFile,
    local_by_name: BTreeMap<String, Vec<DtsItem>>,
    directly_exported: BTreeSet<String>,
    out: Vec<DtsItem>,
    active_stack: &'b mut BTreeSet<PathBuf>,
}

impl<'a, 'b> ModuleExportCollector<'a, 'b> {
    fn apply_export_directive(&mut self, exp: &TsExportDirective) {
        match exp {
            TsExportDirective::LocalNamed { bindings, .. } => {
                for b in bindings {
                    let resolved = self.resolve_local_or_imported(&b.source_name);
                    for mut item in resolved {
                        if b.alias == "default" {
                            set_item_default_export(&mut item);
                            self.out.push(item);
                        } else if b.alias != b.source_name {
                            if let Some(renamed) = clone_item_with_export_alias(&item, &b.alias) {
                                self.directly_exported.insert(b.alias.clone());
                                self.out.push(renamed);
                            }
                        } else if self.directly_exported.insert(b.source_name.clone()) {
                            mark_item_exported(&mut item);
                            self.out.push(item);
                        }
                    }
                }
            }
            TsExportDirective::DefaultIdent(name) | TsExportDirective::ExportEquals(name) => {
                let resolved = self.resolve_local_or_imported(name);
                // If already emitted directly into `out`, update it in place; otherwise push it.
                let mut updated_existing = false;
                for item in &mut self.out {
                    if item.name() == Some(name.as_str()) {
                        set_item_default_export(item);
                        updated_existing = true;
                    }
                }
                if !updated_existing {
                    for mut item in resolved {
                        set_item_default_export(&mut item);
                        self.directly_exported.insert(name.clone());
                        self.out.push(item);
                    }
                }
            }
            TsExportDirective::StarFrom { specifier, .. } => {
                if let Some(target_canon) = self.merger.resolve_target(self.file_canon, specifier) {
                    let sub_exports = self
                        .merger
                        .collect_module_exports(&target_canon, self.active_stack);
                    for item in sub_exports {
                        if item.is_default_export() {
                            continue;
                        }
                        let dominated = item
                            .name()
                            .is_some_and(|n| self.directly_exported.contains(n))
                            && !matches!(item, DtsItem::Function(_) | DtsItem::Interface(_));
                        if !dominated {
                            if let Some(name) = item.name() {
                                self.directly_exported.insert(name.to_owned());
                            }
                            self.out.push(item);
                        }
                    }
                }
            }
            TsExportDirective::NamespaceFrom {
                alias, specifier, ..
            } => {
                if let Some(target_canon) = self.merger.resolve_target(self.file_canon, specifier) {
                    let sub_exports = self
                        .merger
                        .collect_module_exports(&target_canon, self.active_stack);
                    if !sub_exports.is_empty() {
                        self.directly_exported.insert(alias.clone());
                        self.out.push(DtsItem::Namespace(TsNamespace {
                            doc: None,
                            name: alias.clone(),
                            export: ExportKind::Named { alias: None },
                            items: sub_exports,
                        }));
                    }
                }
            }
            TsExportDirective::NamedFrom {
                specifier,
                bindings,
                ..
            } => {
                if let Some(target_canon) = self.merger.resolve_target(self.file_canon, specifier) {
                    let sub_exports = self
                        .merger
                        .collect_module_exports(&target_canon, self.active_stack);
                    for b in bindings {
                        for item in &sub_exports {
                            let matched = if b.source_name == "default" {
                                item.is_default_export()
                            } else {
                                item.name() == Some(b.source_name.as_str())
                            };
                            if !matched {
                                continue;
                            }
                            if b.alias == "default" {
                                let mut cloned = item.clone();
                                set_item_default_export(&mut cloned);
                                self.out.push(cloned);
                            } else if b.source_name == "default" || b.alias != b.source_name {
                                if let Some(renamed) = clone_item_with_export_alias(item, &b.alias)
                                {
                                    self.directly_exported.insert(b.alias.clone());
                                    self.out.push(renamed);
                                }
                            } else {
                                let mut cloned = item.clone();
                                mark_item_exported(&mut cloned);
                                self.directly_exported.insert(b.alias.clone());
                                self.out.push(cloned);
                            }
                        }
                    }
                }
            }
            TsExportDirective::AsNamespace(_) => {}
        }
    }

    fn resolve_local_or_imported(&mut self, local_name: &str) -> Vec<DtsItem> {
        if let Some(items) = self.local_by_name.get(local_name) {
            return items.clone();
        }
        // Check imports in `file` for re-export of an imported binding (`import { A } from "./x"; export { A };`).
        for imp in &self.file.imports {
            match imp {
                TsImport::Clause {
                    specifier,
                    bindings,
                    ..
                } => {
                    let Some(target_canon) = self.merger.resolve_target(self.file_canon, specifier)
                    else {
                        continue;
                    };
                    if bindings.default_binding() == Some(local_name) {
                        let sub = self
                            .merger
                            .collect_module_exports(&target_canon, self.active_stack);
                        let matched: Vec<DtsItem> =
                            sub.into_iter().filter(DtsItem::is_default_export).collect();
                        if !matched.is_empty() {
                            return matched;
                        }
                    }
                    if bindings.namespace_binding() == Some(local_name) {
                        let sub = self
                            .merger
                            .collect_module_exports(&target_canon, self.active_stack);
                        return vec![DtsItem::Namespace(TsNamespace {
                            doc: None,
                            name: local_name.to_owned(),
                            export: ExportKind::Named { alias: None },
                            items: sub,
                        })];
                    }
                    for b in bindings.named() {
                        if b.alias == local_name {
                            let sub = self
                                .merger
                                .collect_module_exports(&target_canon, self.active_stack);
                            let matched: Vec<DtsItem> = sub
                                .into_iter()
                                .filter(|it| it.name() == Some(b.source_name.as_str()))
                                .collect();
                            if !matched.is_empty() {
                                return matched;
                            }
                        }
                    }
                }
                TsImport::EqualsRequire { alias, specifier } if alias == local_name => {
                    if let Some(target_canon) =
                        self.merger.resolve_target(self.file_canon, specifier)
                    {
                        return self
                            .merger
                            .collect_module_exports(&target_canon, self.active_stack);
                    }
                }
                _ => {}
            }
        }
        Vec::new()
    }
}

fn is_type_declaration(item: &DtsItem) -> bool {
    matches!(
        item,
        DtsItem::Interface(_)
            | DtsItem::TypeAlias(_)
            | DtsItem::Enum(_)
            | DtsItem::Class(_)
            | DtsItem::Namespace(_)
    )
}

fn to_supporting_type_item(item: &DtsItem) -> Option<DtsItem> {
    match item {
        DtsItem::Interface(_) | DtsItem::TypeAlias(_) | DtsItem::Enum(_) => Some(item.clone()),
        DtsItem::Class(cls) => {
            let mut copy: TsClass = cls.clone();
            copy.export = ExportKind::InternalTypeOnly;
            Some(DtsItem::Class(copy))
        }
        DtsItem::Const(c) => {
            let mut copy = c.clone();
            copy.export = ExportKind::InternalTypeOnly;
            Some(DtsItem::Const(copy))
        }
        DtsItem::Namespace(ns) => {
            let inner: Vec<DtsItem> = ns
                .items
                .iter()
                .filter_map(to_supporting_type_item)
                .collect();
            if inner.is_empty() {
                None
            } else {
                Some(DtsItem::Namespace(TsNamespace {
                    doc: ns.doc.clone(),
                    name: ns.name.clone(),
                    export: ExportKind::Local,
                    items: inner,
                }))
            }
        }
        DtsItem::Function(_) | DtsItem::Module(_) | DtsItem::Global(_) => None,
    }
}

fn item_type_params(item: &DtsItem) -> Vec<TsTypeParam> {
    match item {
        DtsItem::Class(c) => c.type_params.clone(),
        DtsItem::Interface(i) => i.type_params.clone(),
        DtsItem::TypeAlias(t) => t.type_params.clone(),
        _ => Vec::new(),
    }
}

fn make_type_alias_redirect(
    alias: &str,
    target_name: &str,
    type_params: Vec<TsTypeParam>,
) -> DtsItem {
    let type_args: Vec<TsType> = type_params
        .iter()
        .map(|tp| {
            TsType::Reference(TsTypeRef {
                path: vec![tp.name.clone()],
                type_args: Vec::new(),
            })
        })
        .collect();
    DtsItem::TypeAlias(TsTypeAlias {
        doc: None,
        name: alias.to_owned(),
        export: ExportKind::Local,
        type_params,
        ty: TsType::Reference(TsTypeRef {
            path: vec![target_name.to_owned()],
            type_args,
        }),
    })
}

fn mark_item_exported(item: &mut DtsItem) {
    match item {
        DtsItem::Function(f) => f.export.mark_exported(),
        DtsItem::Const(c) => c.export.mark_exported(),
        DtsItem::Class(c) => c.export.mark_exported(),
        DtsItem::Interface(i) => i.export.mark_exported(),
        DtsItem::TypeAlias(t) => t.export.mark_exported(),
        DtsItem::Enum(e) => e.export.mark_exported(),
        DtsItem::Namespace(n) => n.export.mark_exported(),
        DtsItem::Module(_) | DtsItem::Global(_) => {}
    }
}

fn set_item_default_export(item: &mut DtsItem) {
    match item {
        DtsItem::Function(f) => f.export = ExportKind::Default,
        DtsItem::Const(c) => c.export = ExportKind::Default,
        DtsItem::Class(c) => c.export = ExportKind::Default,
        DtsItem::Namespace(n) => n.export = ExportKind::Default,
        DtsItem::Interface(i) => i.export.mark_exported(),
        DtsItem::TypeAlias(t) => t.export.mark_exported(),
        DtsItem::Enum(e) => e.export.mark_exported(),
        DtsItem::Module(_) | DtsItem::Global(_) => {}
    }
}

fn clone_item_with_export_alias(item: &DtsItem, alias: &str) -> Option<DtsItem> {
    match item {
        DtsItem::Function(f) => {
            let mut c = f.clone();
            c.name = alias.to_owned();
            c.export = ExportKind::Named {
                alias: Some(alias.to_owned()),
            };
            Some(DtsItem::Function(c))
        }
        DtsItem::Const(k) => {
            let mut c = k.clone();
            c.name = alias.to_owned();
            c.export = ExportKind::Named {
                alias: Some(alias.to_owned()),
            };
            Some(DtsItem::Const(c))
        }
        DtsItem::Class(cls) => {
            let mut c = cls.clone();
            c.name = alias.to_owned();
            c.export = ExportKind::Named {
                alias: Some(alias.to_owned()),
            };
            Some(DtsItem::Class(c))
        }
        DtsItem::Interface(iface) => {
            let mut c = iface.clone();
            c.name = alias.to_owned();
            c.export = ExportKind::Named { alias: None };
            Some(DtsItem::Interface(c))
        }
        DtsItem::TypeAlias(ta) => {
            let mut c = ta.clone();
            c.name = alias.to_owned();
            c.export = ExportKind::Named { alias: None };
            Some(DtsItem::TypeAlias(c))
        }
        DtsItem::Enum(e) => {
            let mut c = e.clone();
            c.name = alias.to_owned();
            c.export = ExportKind::Named { alias: None };
            Some(DtsItem::Enum(c))
        }
        DtsItem::Namespace(ns) => {
            let mut c = ns.clone();
            c.name = alias.to_owned();
            c.export = ExportKind::Named {
                alias: Some(alias.to_owned()),
            };
            Some(DtsItem::Namespace(c))
        }
        DtsItem::Module(_) | DtsItem::Global(_) => None,
    }
}

// ============================================================================
// Pure-Rust minimal JSON parser for `package.json` (zero dependencies)
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum JsonValue {
    Null,
    Bool(bool),
    Number,
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

pub(crate) fn json_obj_get<'a>(
    entries: &'a [(String, JsonValue)],
    key: &str,
) -> Option<&'a JsonValue> {
    entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

pub(crate) fn parse_json(src: &str) -> Option<JsonValue> {
    let mut parser = JsonParser {
        src,
        bytes: src.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value()?;
    parser.skip_ws();
    (parser.pos == parser.bytes.len()).then_some(val)
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Option<JsonValue> {
        self.skip_ws();
        match self.peek()? {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.eat_literal("true").then_some(JsonValue::Bool(true)),
            b'f' => self.eat_literal("false").then_some(JsonValue::Bool(false)),
            b'n' => self.eat_literal("null").then_some(JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => None,
        }
    }

    fn eat_literal(&mut self, lit: &str) -> bool {
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn parse_object(&mut self) -> Option<JsonValue> {
        self.pos += 1; // `{`
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Some(JsonValue::Object(entries));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return None;
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Some(JsonValue::Object(entries));
                }
                _ => return None,
            }
        }
    }

    fn parse_array(&mut self) -> Option<JsonValue> {
        self.pos += 1; // `[`
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(JsonValue::Array(items));
        }
        loop {
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Some(JsonValue::Array(items));
            }
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Some(JsonValue::Array(items));
                }
                _ => return None,
            }
        }
    }

    fn parse_string(&mut self) -> Option<String> {
        if self.peek() != Some(b'"') {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let ch = self.src[self.pos..].chars().next()?;
            self.pos += ch.len_utf8();
            match ch {
                '"' => return Some(out),
                '\\' => {
                    let esc = self.src[self.pos..].chars().next()?;
                    self.pos += esc.len_utf8();
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{0008}'),
                        'f' => out.push('\u{000C}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let hex = self.src.get(self.pos..self.pos + 4)?;
                            self.pos += 4;
                            if let Ok(code) = u32::from_str_radix(hex, 16) {
                                if let Some(decoded) = char::from_u32(code) {
                                    out.push(decoded);
                                }
                            }
                        }
                        other => out.push(other),
                    }
                }
                other => out.push(other),
            }
        }
        None
    }

    fn parse_number(&mut self) -> Option<JsonValue> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        Some(JsonValue::Number)
    }
}

#[cfg(test)]
mod js_root_tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::{generate_from_entry_in, BindgenOptions};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mires-bindgen-resolve-js-root-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolve_entry_point_in_prefers_explicit_js_root_and_falls_back_to_crate_root() {
        let repo = temp_dir("search-roots");
        let rust_dir = repo.join("rust");
        let rust_types = rust_dir.join("types");
        let web_dir = repo.join("web");
        let pkg_dir = web_dir.join("node_modules").join("demo-pkg");
        fs::create_dir_all(&rust_types).unwrap();
        fs::create_dir_all(&pkg_dir).unwrap();

        fs::write(
            pkg_dir.join("package.json"),
            r#"{"name": "demo-pkg", "types": "index.d.ts"}"#,
        )
        .unwrap();
        fs::write(
            pkg_dir.join("index.d.ts"),
            "export declare function renderLabel(text: string): string;\n",
        )
        .unwrap();
        fs::write(
            rust_types.join("local.d.ts"),
            "export declare function localHelper(): number;\n",
        )
        .unwrap();

        // Bare npm package resolves from explicit `web_dir` even when invoked from `rust_dir`.
        let bare = resolve_entry_point_in("demo-pkg", &[web_dir.as_path(), rust_dir.as_path()])
            .expect("bare package should resolve via js_root");
        assert_eq!(bare.dts_path, pkg_dir.join("index.d.ts"));
        assert_eq!(bare.inferred_module.as_deref(), Some("demo-pkg"));

        // Relative `.d.ts` missing from `web_dir` falls back cleanly to `rust_dir`.
        let local =
            resolve_entry_point_in("types/local.d.ts", &[web_dir.as_path(), rust_dir.as_path()])
                .expect("relative d.ts should fall back to crate dir");
        assert_eq!(local.dts_path, rust_types.join("local.d.ts"));

        // `generate_from_entry_in` honors `BindgenOptions::with_js_root`.
        let opts = BindgenOptions {
            ts_resolve: false,
            ..BindgenOptions::default()
        }
        .with_js_root(&web_dir);
        let (entry, out) =
            generate_from_entry_in("demo-pkg", &rust_dir, &opts).expect("generate from js_root");
        assert_eq!(entry.dts_path, pkg_dir.join("index.d.ts"));
        assert!(out.code.contains("pub fn render_label("), "{}", out.code);

        let _ = fs::remove_dir_all(&repo);
    }
}
