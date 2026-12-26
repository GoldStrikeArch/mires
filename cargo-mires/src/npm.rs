//! Generates an npm `package.json` for compiled Mires artifacts (`--npm`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Serialize;

use crate::cli::OutputFormat;
use crate::error::{io_err, MiresError, Result};
use crate::metadata::{JsonScalar, NpmBinMetadata, ResolvedNpmConfig};

/// One code-split chunk subpath exported from `package.json` (`"./<name>"`).
#[derive(Clone, Debug)]
pub struct NpmChunkExport<'a> {
    pub name: &'a str,
    pub entry_file: &'a str,
    pub dts_file: Option<&'a str>,
}

/// Inputs describing the emitted package artifacts inside `--out-dir`.
#[derive(Clone, Debug)]
pub struct NpmPackageInput<'a> {
    pub name: &'a str,
    pub version: &'a str,
    pub description: Option<&'a str>,
    pub license: Option<&'a str>,
    pub repository: Option<&'a str>,
    pub homepage: Option<&'a str>,
    pub keywords: &'a [String],
    pub format: OutputFormat,
    pub entry_file: &'a str,
    pub dts_file: Option<&'a str>,
    pub chunks: &'a [NpmChunkExport<'a>],
    pub files: &'a [String],
    pub css_files: &'a [String],
    pub external_imports: &'a [String],
    pub npm_config: Option<&'a ResolvedNpmConfig>,
    pub local_versions: Option<&'a BTreeMap<String, String>>,
}

#[derive(Serialize)]
struct PackageJson<'a> {
    name: &'a str,
    version: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    license: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    repository: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    homepage: Option<&'a str>,
    #[serde(skip_serializing_if = "is_empty_slice")]
    keywords: &'a [String],
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pkg_type: Option<&'a str>,
    #[serde(rename = "sideEffects", skip_serializing_if = "Option::is_none")]
    side_effects: Option<SideEffects>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bin: Option<&'a NpmBinMetadata>,
    main: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    types: Option<String>,
    exports: BTreeMap<String, ExportEntry>,
    files: Vec<String>,
    #[serde(skip_serializing_if = "is_none_or_empty_map")]
    engines: Option<&'a BTreeMap<String, String>>,
    #[serde(
        rename = "publishConfig",
        skip_serializing_if = "is_none_or_empty_scalar_map"
    )]
    publish_config: Option<&'a BTreeMap<String, JsonScalar>>,
    #[serde(skip_serializing_if = "is_none_or_empty_map")]
    dependencies: Option<&'a BTreeMap<String, String>>,
    #[serde(
        rename = "peerDependencies",
        skip_serializing_if = "is_none_or_empty_map"
    )]
    peer_dependencies: Option<&'a BTreeMap<String, String>>,
}

fn is_empty_slice(items: &&[String]) -> bool {
    items.is_empty()
}

fn is_none_or_empty_map(map: &Option<&BTreeMap<String, String>>) -> bool {
    map.is_none_or(BTreeMap::is_empty)
}

fn is_none_or_empty_scalar_map(map: &Option<&BTreeMap<String, JsonScalar>>) -> bool {
    map.is_none_or(BTreeMap::is_empty)
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(untagged)]
enum SideEffects {
    Bool(bool),
    Patterns(Vec<String>),
}

#[derive(Serialize)]
#[serde(untagged)]
enum ExportEntry {
    Conditions(ExportConditions),
    Path(String),
}

/// Conditional exports for `"."` and `"./<chunk>"` subpaths.
///
/// `types` is placed first because TypeScript's `node16`/`bundler` module resolution
/// requires the `"types"` condition to precede `"import"`.
#[derive(Serialize)]
struct ExportConditions {
    #[serde(skip_serializing_if = "Option::is_none")]
    types: Option<String>,
    import: String,
    default: String,
}

fn conditions_for(entry: String, dts: Option<String>) -> ExportConditions {
    ExportConditions {
        types: dts,
        default: entry.clone(),
        import: entry,
    }
}

/// Render a deterministic, pretty-printed `package.json` string (with trailing newline).
pub fn render_package_json(input: &NpmPackageInput<'_>) -> Result<String> {
    let _ = input.format;
    let entry_rel = dot_slash(input.entry_file);
    let dts_rel = input.dts_file.map(dot_slash);

    let pkg_type = Some("module");

    let mut exports = BTreeMap::new();
    exports.insert(
        ".".to_owned(),
        ExportEntry::Conditions(conditions_for(entry_rel.clone(), dts_rel.clone())),
    );
    exports.insert(
        "./package.json".to_owned(),
        ExportEntry::Path("./package.json".to_owned()),
    );

    let mut files_set: BTreeSet<String> = input
        .files
        .iter()
        .map(|f| f.trim_start_matches("./").to_owned())
        .filter(|f| !f.is_empty() && f != "package.json" && !f.ends_with(".artifacts.json"))
        .collect();
    files_set.insert(input.entry_file.trim_start_matches("./").to_owned());
    if let Some(dts) = input.dts_file {
        files_set.insert(dts.trim_start_matches("./").to_owned());
    }

    for chunk in input.chunks {
        let subpath = format!("./{}", chunk.name);
        let chunk_entry = dot_slash(chunk.entry_file);
        let chunk_dts = chunk.dts_file.map(dot_slash);
        files_set.insert(chunk.entry_file.trim_start_matches("./").to_owned());
        if let Some(dts) = chunk.dts_file {
            files_set.insert(dts.trim_start_matches("./").to_owned());
        }
        exports.insert(
            subpath,
            ExportEntry::Conditions(conditions_for(chunk_entry, chunk_dts)),
        );
    }

    let mut css_rel_set: BTreeSet<String> = BTreeSet::new();
    for css in input.css_files {
        let trimmed = css.trim_start_matches("./");
        if !trimmed.is_empty() {
            files_set.insert(trimmed.to_owned());
            css_rel_set.insert(trimmed.to_owned());
        }
    }
    let css_rel_list: Vec<String> = css_rel_set.into_iter().collect();
    if css_rel_list.len() == 1 {
        exports.insert(
            "./styles.css".to_owned(),
            ExportEntry::Path(dot_slash(&css_rel_list[0])),
        );
    } else if css_rel_list.len() > 1 {
        for css in &css_rel_list {
            let rel = dot_slash(css);
            exports.insert(rel.clone(), ExportEntry::Path(rel));
        }
    }

    let name = input
        .npm_config
        .and_then(|cfg| cfg.name.as_deref())
        .unwrap_or(input.name);
    let repository = input
        .npm_config
        .and_then(|cfg| cfg.repository.as_deref())
        .or(input.repository);
    let homepage = input.homepage;
    let keywords = input
        .npm_config
        .filter(|cfg| !cfg.keywords.is_empty())
        .map_or(input.keywords, |cfg| cfg.keywords.as_slice());
    let side_effects = match input.npm_config.and_then(|cfg| cfg.side_effects) {
        Some(flag) => Some(SideEffects::Bool(flag)),
        None if !css_rel_list.is_empty() => Some(SideEffects::Patterns(vec!["*.css".to_owned()])),
        None => None,
    };
    let bin = input.npm_config.and_then(|cfg| cfg.bin.as_ref());
    let engines = input.npm_config.map(|cfg| &cfg.engines);
    let publish_config = input.npm_config.map(|cfg| &cfg.publish_config);
    let dependencies = input.npm_config.map(|cfg| &cfg.dependencies);
    let merged_peers = resolve_peer_dependencies(
        name,
        input.external_imports,
        dependencies,
        input.npm_config,
        input.local_versions,
    );
    let peer_dependencies = (!merged_peers.is_empty()).then_some(&merged_peers);

    let manifest = PackageJson {
        name,
        version: input.version,
        description: input.description,
        license: input.license,
        repository,
        homepage,
        keywords,
        pkg_type,
        side_effects,
        bin,
        main: entry_rel,
        types: dts_rel,
        exports,
        files: files_set.into_iter().collect(),
        engines,
        publish_config,
        dependencies,
        peer_dependencies,
    };

    let mut json = serde_json::to_string_pretty(&manifest)
        .map_err(|err| MiresError::Build(format!("failed to serialize `package.json`: {err}")))?;
    json.push('\n');
    Ok(json)
}

/// Write `package.json` inside `out_dir`, returning its path.
pub fn write_package_json(
    out_dir: &Path,
    input: &NpmPackageInput<'_>,
) -> Result<std::path::PathBuf> {
    let json = render_package_json(input)?;
    let path = out_dir.join("package.json");
    std::fs::write(&path, json.as_bytes())
        .map_err(|err| io_err(format!("failed to write `{}`", path.display()), err))?;
    Ok(path)
}

fn dot_slash(path: &str) -> String {
    let stripped = path.trim_start_matches("./");
    format!("./{stripped}")
}

/// Read dependency version ranges from candidate local `package.json` directories (earliest dir wins;
/// within a file `peerDependencies` > `dependencies` > `devDependencies`) for smarter peer inference.
///
/// Bare exact `MAJOR.MINOR.PATCH` pins in `dependencies` / `devDependencies` are widened to
/// `^MAJOR.MINOR.PATCH` so published packages do not inherit app-level exact locks as rigid peer
/// constraints; explicit `peerDependencies` entries are preserved verbatim.
pub fn read_local_package_versions(dirs: &[&Path]) -> BTreeMap<String, String> {
    let mut versions = BTreeMap::new();
    for dir in dirs {
        let pkg_path = dir.join("package.json");
        let Ok(raw) = std::fs::read_to_string(&pkg_path) else {
            continue;
        };
        let Ok(doc) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        for (section, widen_exact) in [
            ("peerDependencies", false),
            ("dependencies", true),
            ("devDependencies", true),
        ] {
            let Some(map) = doc.get(section).and_then(serde_json::Value::as_object) else {
                continue;
            };
            for (pkg, ver) in map {
                if let Some(ver_str) = ver.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    // Skip workspace/file/link protocols that are not valid published npm ranges.
                    if ver_str.starts_with("file:")
                        || ver_str.starts_with("link:")
                        || ver_str.starts_with("workspace:")
                    {
                        continue;
                    }
                    versions.entry(pkg.clone()).or_insert_with(|| {
                        if widen_exact && is_bare_exact_semver(ver_str) {
                            format!("^{ver_str}")
                        } else {
                            ver_str.to_owned()
                        }
                    });
                }
            }
        }
    }
    versions
}

/// Returns `true` when any `package.json` in `dirs` declares `tailwindcss` or
/// `@tailwindcss/vite` in its dependency sections.
#[must_use]
pub fn has_tailwind_dependency(dirs: &[&Path]) -> bool {
    for dir in dirs {
        let pkg_path = dir.join("package.json");
        let Ok(raw) = std::fs::read_to_string(&pkg_path) else {
            continue;
        };
        let Ok(doc) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        for section in [
            "dependencies",
            "devDependencies",
            "peerDependencies",
            "optionalDependencies",
        ] {
            let Some(map) = doc.get(section).and_then(serde_json::Value::as_object) else {
                continue;
            };
            if map.contains_key("tailwindcss") || map.contains_key("@tailwindcss/vite") {
                return true;
            }
        }
    }
    false
}

/// Collect all npm package names declared across `package.json` files in `dirs` (including
/// `dependencies`, `peerDependencies`, `devDependencies`, and `optionalDependencies`), together
/// with a boolean indicating whether a local JS/TS dependency context exists (at least one
/// declared package or an existing `node_modules` directory).
#[must_use]
pub fn collect_local_declared_packages(dirs: &[&Path]) -> (BTreeSet<String>, bool) {
    let mut packages = BTreeSet::new();
    let mut has_node_modules = false;
    for dir in dirs {
        if dir.join("node_modules").is_dir() {
            has_node_modules = true;
        }
        let pkg_path = dir.join("package.json");
        let Ok(raw) = std::fs::read_to_string(&pkg_path) else {
            continue;
        };
        let Ok(doc) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        for section in [
            "dependencies",
            "peerDependencies",
            "devDependencies",
            "optionalDependencies",
        ] {
            let Some(map) = doc.get(section).and_then(serde_json::Value::as_object) else {
                continue;
            };
            for pkg in map.keys() {
                packages.insert(pkg.clone());
            }
        }
    }
    let has_js_project = has_node_modules || !packages.is_empty();
    (packages, has_js_project)
}

fn is_bare_exact_semver(spec: &str) -> bool {
    let mut parts = spec.split('.');
    let (Some(major), Some(minor), Some(patch), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    [major, minor, patch]
        .into_iter()
        .all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()))
}

fn resolve_peer_dependencies(
    package_name: &str,
    external_imports: &[String],
    explicit_deps: Option<&BTreeMap<String, String>>,
    npm_config: Option<&ResolvedNpmConfig>,
    local_versions: Option<&BTreeMap<String, String>>,
) -> BTreeMap<String, String> {
    let mut peers = npm_config
        .map(|cfg| cfg.peer_dependencies.clone())
        .unwrap_or_default();
    let infer = npm_config.is_none_or(|cfg| cfg.infer_peer_dependencies);
    if !infer {
        return peers;
    }

    for spec in external_imports {
        let Some(pkg) = npm_package_from_specifier(spec) else {
            continue;
        };
        if pkg == package_name {
            continue;
        }
        if explicit_deps.is_some_and(|deps| deps.contains_key(&pkg)) {
            continue;
        }
        peers.entry(pkg.clone()).or_insert_with(|| {
            local_versions
                .and_then(|map| map.get(&pkg))
                .cloned()
                .unwrap_or_else(|| default_inferred_peer_version(&pkg).to_owned())
        });
    }

    peers
}

/// Extracts the bare npm package name from an ES module import specifier.
///
/// Maps subpath imports like `"react/jsx-runtime"` -> `"react"`, `"react-dom/client"` ->
/// `"react-dom"`, and `"@mui/material/Button"` -> `"@mui/material"`. Returns `None` for relative
/// paths, URLs, virtual modules, and Node/Bun/Deno built-in modules.
#[must_use]
pub fn npm_package_from_specifier(spec: &str) -> Option<String> {
    let trimmed = spec.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('.')
        || trimmed.starts_with('/')
        || trimmed.starts_with('#')
        || trimmed.starts_with('~')
    {
        return None;
    }
    if trimmed.contains(':') {
        // Excludes `node:*`, `bun:*`, `deno:*`, `cloudflare:*`, `virtual:*`, `http(s):*`, `file:*`, `data:*`.
        return None;
    }

    if let Some(rest) = trimmed.strip_prefix('@') {
        let mut parts = rest.split('/');
        let scope = parts.next().filter(|s| !s.is_empty())?;
        let pkg = parts.next().filter(|s| !s.is_empty())?;
        return Some(format!("@{scope}/{pkg}"));
    }

    let pkg = trimmed.split('/').next().filter(|s| !s.is_empty())?;
    if is_node_builtin(pkg) {
        return None;
    }
    Some(pkg.to_owned())
}

fn default_inferred_peer_version(pkg: &str) -> &'static str {
    match pkg {
        "react" | "react-dom" => ">=19",
        _ => "*",
    }
}

fn is_node_builtin(pkg: &str) -> bool {
    matches!(
        pkg,
        "assert"
            | "async_hooks"
            | "buffer"
            | "child_process"
            | "cluster"
            | "console"
            | "constants"
            | "crypto"
            | "dgram"
            | "diagnostics_channel"
            | "dns"
            | "domain"
            | "events"
            | "fs"
            | "http"
            | "http2"
            | "https"
            | "inspector"
            | "module"
            | "net"
            | "os"
            | "path"
            | "perf_hooks"
            | "process"
            | "punycode"
            | "querystring"
            | "readline"
            | "repl"
            | "stream"
            | "string_decoder"
            | "sys"
            | "test"
            | "timers"
            | "tls"
            | "trace_events"
            | "tty"
            | "url"
            | "util"
            | "v8"
            | "vm"
            | "wasi"
            | "worker_threads"
            | "zlib"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_esm_package_json_with_types_before_import() {
        let files = vec![
            "my_lib.mjs".to_owned(),
            "my_lib.mjs.map".to_owned(),
            "my_lib.d.ts".to_owned(),
            "my_lib.artifacts.json".to_owned(),
            "shim.mjs".to_owned(),
        ];
        let chunks = vec![NpmChunkExport {
            name: "counter",
            entry_file: "counter.mjs",
            dts_file: Some("counter.d.mts"),
        }];
        let rendered = render_package_json(&NpmPackageInput {
            name: "my-lib",
            version: "1.2.3",
            description: Some("Compiled with Mires"),
            license: Some("MIT"),
            repository: Some("https://github.com/org/my-lib"),
            homepage: Some("https://my-lib.dev"),
            keywords: &["rust".to_owned()],
            format: OutputFormat::Esm,
            entry_file: "my_lib.mjs",
            dts_file: Some("my_lib.d.ts"),
            chunks: &chunks,
            files: &files,
            css_files: &[],
            external_imports: &[],
            npm_config: None,
            local_versions: None,
        })
        .unwrap();

        let parsed: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(parsed["name"], "my-lib");
        assert_eq!(parsed["version"], "1.2.3");
        assert_eq!(parsed["description"], "Compiled with Mires");
        assert_eq!(parsed["license"], "MIT");
        assert_eq!(parsed["repository"], "https://github.com/org/my-lib");
        assert_eq!(parsed["homepage"], "https://my-lib.dev");
        assert_eq!(parsed["keywords"], serde_json::json!(["rust"]));
        assert_eq!(parsed["type"], "module");
        assert_eq!(parsed["main"], "./my_lib.mjs");
        assert_eq!(parsed["types"], "./my_lib.d.ts");
        assert_eq!(parsed["exports"]["."]["types"], "./my_lib.d.ts");
        assert_eq!(parsed["exports"]["."]["import"], "./my_lib.mjs");
        assert_eq!(parsed["exports"]["."]["default"], "./my_lib.mjs");
        assert_eq!(parsed["exports"]["./package.json"], "./package.json");
        assert_eq!(parsed["exports"]["./counter"]["types"], "./counter.d.mts");
        assert_eq!(parsed["exports"]["./counter"]["import"], "./counter.mjs");
        assert_eq!(parsed["exports"]["./counter"]["default"], "./counter.mjs");
        assert_eq!(
            parsed["files"],
            serde_json::json!([
                "counter.d.mts",
                "counter.mjs",
                "my_lib.d.ts",
                "my_lib.mjs",
                "my_lib.mjs.map",
                "shim.mjs"
            ])
        );

        let types_pos = rendered.find("\"types\": \"./my_lib.d.ts\"").unwrap();
        let import_pos = rendered.find("\"import\": \"./my_lib.mjs\"").unwrap();
        assert!(types_pos < import_pos);
    }

    #[test]
    fn renders_minimal_esm_package_json_without_optional_fields() {
        let files = vec!["app.mjs".to_owned()];
        let rendered = render_package_json(&NpmPackageInput {
            name: "app",
            version: "0.1.0",
            description: None,
            license: None,
            repository: None,
            homepage: None,
            keywords: &[],
            format: OutputFormat::Esm,
            entry_file: "app.mjs",
            dts_file: None,
            chunks: &[],
            files: &files,
            css_files: &[],
            external_imports: &[],
            npm_config: None,
            local_versions: None,
        })
        .unwrap();

        let parsed: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(parsed["type"], "module");
        assert!(parsed.get("description").is_none());
        assert!(parsed.get("license").is_none());
        assert!(parsed.get("types").is_none());
        assert!(parsed.get("repository").is_none());
        assert!(parsed.get("keywords").is_none());
        assert!(parsed.get("sideEffects").is_none());
        assert!(parsed.get("bin").is_none());
        assert!(parsed.get("engines").is_none());
        assert!(parsed.get("publishConfig").is_none());
        assert!(parsed.get("dependencies").is_none());
        assert!(parsed.get("peerDependencies").is_none());
        assert_eq!(parsed["main"], "./app.mjs");
        assert_eq!(parsed["exports"]["."]["import"], "./app.mjs");
        assert_eq!(parsed["exports"]["./package.json"], "./package.json");
    }

    #[test]
    fn renders_scoped_name_and_rich_npm_metadata() {
        let files = vec!["my_lib.mjs".to_owned(), "my_lib.d.mts".to_owned()];
        let npm_config = ResolvedNpmConfig {
            name: Some("@org/pkg".to_owned()),
            dependencies: BTreeMap::from([("lodash-es".to_owned(), "^4.17.21".to_owned())]),
            peer_dependencies: BTreeMap::from([
                ("react".to_owned(), ">=18".to_owned()),
                ("react-dom".to_owned(), ">=18".to_owned()),
            ]),
            infer_peer_dependencies: true,
            side_effects: Some(false),
            keywords: vec!["rust".to_owned(), "mires".to_owned()],
            repository: Some("https://github.com/org/pkg".to_owned()),
            publish_config: BTreeMap::from([
                ("access".to_owned(), JsonScalar::String("public".to_owned())),
                ("provenance".to_owned(), JsonScalar::Bool(true)),
            ]),
            bin: Some(NpmBinMetadata::Map(BTreeMap::from([(
                "pkg-cli".to_owned(),
                "./my_lib.mjs".to_owned(),
            )]))),
            engines: BTreeMap::from([("node".to_owned(), ">=18".to_owned())]),
        };

        let rendered = render_package_json(&NpmPackageInput {
            name: "my-lib",
            version: "2.0.0",
            description: Some("Scoped package"),
            license: Some("MIT"),
            repository: Some("https://github.com/org/fallback"),
            homepage: None,
            keywords: &["fallback".to_owned()],
            format: OutputFormat::Esm,
            entry_file: "my_lib.mjs",
            dts_file: Some("my_lib.d.mts"),
            chunks: &[],
            files: &files,
            css_files: &[],
            external_imports: &[],
            npm_config: Some(&npm_config),
            local_versions: None,
        })
        .unwrap();

        let parsed: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(parsed["name"], "@org/pkg");
        assert_eq!(parsed["version"], "2.0.0");
        assert_eq!(parsed["description"], "Scoped package");
        assert_eq!(parsed["license"], "MIT");
        assert_eq!(parsed["repository"], "https://github.com/org/pkg");
        assert_eq!(parsed["keywords"], serde_json::json!(["rust", "mires"]));
        assert_eq!(parsed["type"], "module");
        assert_eq!(parsed["sideEffects"], false);
        assert_eq!(
            parsed["bin"],
            serde_json::json!({ "pkg-cli": "./my_lib.mjs" })
        );
        assert_eq!(parsed["engines"], serde_json::json!({ "node": ">=18" }));
        assert_eq!(
            parsed["publishConfig"],
            serde_json::json!({ "access": "public", "provenance": true })
        );
        assert_eq!(parsed["main"], "./my_lib.mjs");
        assert_eq!(parsed["types"], "./my_lib.d.mts");
        assert_eq!(
            parsed["dependencies"],
            serde_json::json!({ "lodash-es": "^4.17.21" })
        );
        assert_eq!(
            parsed["peerDependencies"],
            serde_json::json!({ "react": ">=18", "react-dom": ">=18" })
        );
    }

    #[test]
    fn empty_resolved_npm_config_matches_none_byte_for_byte_and_supports_side_effects_true() {
        let files = vec!["lib.mjs".to_owned()];
        let empty = ResolvedNpmConfig::default();

        let with_none = render_package_json(&NpmPackageInput {
            name: "lib",
            version: "0.1.0",
            description: None,
            license: None,
            repository: None,
            homepage: None,
            keywords: &[],
            format: OutputFormat::Esm,
            entry_file: "lib.mjs",
            dts_file: None,
            chunks: &[],
            files: &files,
            css_files: &[],
            external_imports: &[],
            npm_config: None,
            local_versions: None,
        })
        .unwrap();

        let with_empty = render_package_json(&NpmPackageInput {
            name: "lib",
            version: "0.1.0",
            description: None,
            license: None,
            repository: None,
            homepage: None,
            keywords: &[],
            format: OutputFormat::Esm,
            entry_file: "lib.mjs",
            dts_file: None,
            chunks: &[],
            files: &files,
            css_files: &[],
            external_imports: &[],
            npm_config: Some(&empty),
            local_versions: None,
        })
        .unwrap();

        assert_eq!(with_none, with_empty);
        let parsed: serde_json::Value = serde_json::from_str(&with_empty).unwrap();
        assert!(parsed.get("repository").is_none());
        assert!(parsed.get("keywords").is_none());
        assert!(parsed.get("sideEffects").is_none());
        assert!(parsed.get("dependencies").is_none());
        assert!(parsed.get("peerDependencies").is_none());

        let with_side_effects_true = ResolvedNpmConfig {
            side_effects: Some(true),
            ..Default::default()
        };
        let rendered_true = render_package_json(&NpmPackageInput {
            name: "lib",
            version: "0.1.0",
            description: None,
            license: None,
            repository: None,
            homepage: None,
            keywords: &[],
            format: OutputFormat::Esm,
            entry_file: "lib.mjs",
            dts_file: None,
            chunks: &[],
            files: &files,
            css_files: &[],
            external_imports: &[],
            npm_config: Some(&with_side_effects_true),
            local_versions: None,
        })
        .unwrap();
        let parsed_true: serde_json::Value = serde_json::from_str(&rendered_true).unwrap();
        assert_eq!(parsed_true["sideEffects"], true);
    }

    #[test]
    fn infers_peer_dependencies_from_external_imports_with_overrides_and_opt_out() {
        let files = vec!["widget.mjs".to_owned(), "widget.d.mts".to_owned()];
        let external_imports = vec![
            "./shim.mjs".to_owned(),
            "node:fs".to_owned(),
            "path".to_owned(),
            "virtual:mires".to_owned(),
            "react".to_owned(),
            "react/jsx-runtime".to_owned(),
            "react/compiler-runtime".to_owned(),
            "react-dom/client".to_owned(),
            "react-dom/server".to_owned(),
            "@mui/material/Button".to_owned(),
            "zod/v3".to_owned(),
            "lodash-es/debounce".to_owned(),
            "@org/widget".to_owned(),
        ];
        let npm_config = ResolvedNpmConfig {
            name: Some("@org/widget".to_owned()),
            dependencies: BTreeMap::from([("lodash-es".to_owned(), "^4.17.21".to_owned())]),
            peer_dependencies: BTreeMap::from([("react".to_owned(), "^19.0.0".to_owned())]),
            ..Default::default()
        };
        let local_versions = BTreeMap::from([
            ("zod".to_owned(), "^3.23.0".to_owned()),
            ("react".to_owned(), "^18.0.0".to_owned()),
        ]);

        let rendered = render_package_json(&NpmPackageInput {
            name: "widget",
            version: "0.1.0",
            description: None,
            license: None,
            repository: None,
            homepage: None,
            keywords: &[],
            format: OutputFormat::Esm,
            entry_file: "widget.mjs",
            dts_file: Some("widget.d.mts"),
            chunks: &[],
            files: &files,
            css_files: &[],
            external_imports: &external_imports,
            npm_config: Some(&npm_config),
            local_versions: Some(&local_versions),
        })
        .unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        // Explicit peer wins (`react: ^19.0.0`); local package.json wins for `zod` (`^3.23.0`);
        // `react-dom` gets `>=19`; `@mui/material` gets `*`; `lodash-es` stays only in `dependencies`.
        assert_eq!(
            parsed["peerDependencies"],
            serde_json::json!({
                "@mui/material": "*",
                "react": "^19.0.0",
                "react-dom": ">=19",
                "zod": "^3.23.0"
            })
        );

        let opt_out = ResolvedNpmConfig {
            infer_peer_dependencies: false,
            ..Default::default()
        };
        let rendered_opt_out = render_package_json(&NpmPackageInput {
            name: "widget",
            version: "0.1.0",
            description: None,
            license: None,
            repository: None,
            homepage: None,
            keywords: &[],
            format: OutputFormat::Esm,
            entry_file: "widget.mjs",
            dts_file: Some("widget.d.mts"),
            chunks: &[],
            files: &files,
            css_files: &[],
            external_imports: &external_imports,
            npm_config: Some(&opt_out),
            local_versions: Some(&local_versions),
        })
        .unwrap();
        let parsed_opt_out: serde_json::Value = serde_json::from_str(&rendered_opt_out).unwrap();
        assert!(parsed_opt_out.get("peerDependencies").is_none());
    }

    #[test]
    fn read_local_package_versions_widens_bare_exact_deps_and_preserves_peers_and_ranges() {
        let dir = crate::util::TempDirGuard::create_unique(
            &std::env::temp_dir(),
            "cargo-mires-local-versions",
        )
        .unwrap();
        let child = dir.path().join("child");
        let parent = dir.path().join("parent");
        std::fs::create_dir_all(&child).unwrap();
        std::fs::create_dir_all(&parent).unwrap();

        std::fs::write(
            child.join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "peerDependencies": {
                    "exact-peer": "19.3.1",
                    "range-peer": ">=18.0.0 <20.0.0",
                    "peer-wins": "2.1.0"
                },
                "dependencies": {
                    "react": "19.3.1",
                    "react-dom": " 19.3.1 ",
                    "zero-major": "0.2.1",
                    "peer-wins": "2.9.9",
                    "caret": "^19.3.0",
                    "tilde": "~19.3.1",
                    "gte": ">=18",
                    "explicit-eq": "=19.3.1",
                    "prerelease": "19.3.1-rc.1",
                    "build-meta": "19.3.1+build.1",
                    "or-range": "19.3.1 || 18.2.0",
                    "wildcard": "*",
                    "partial": "19.3",
                    "ws-dep": "workspace:*",
                    "file-dep": "file:../local",
                    "link-dep": "link:../linked"
                },
                "devDependencies": {
                    "zod": "3.23.8",
                    "react": "^18.0.0"
                }
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            parent.join("package.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "dependencies": {
                    "react": "18.2.0",
                    "ws-dep": "1.4.2",
                    "parent-only": "4.5.6"
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let versions = read_local_package_versions(&[child.as_path(), parent.as_path()]);
        assert_eq!(
            versions.get("exact-peer").map(String::as_str),
            Some("19.3.1")
        );
        assert_eq!(
            versions.get("range-peer").map(String::as_str),
            Some(">=18.0.0 <20.0.0")
        );
        assert_eq!(versions.get("peer-wins").map(String::as_str), Some("2.1.0"));
        assert_eq!(versions.get("react").map(String::as_str), Some("^19.3.1"));
        assert_eq!(
            versions.get("react-dom").map(String::as_str),
            Some("^19.3.1")
        );
        assert_eq!(
            versions.get("zero-major").map(String::as_str),
            Some("^0.2.1")
        );
        assert_eq!(versions.get("caret").map(String::as_str), Some("^19.3.0"));
        assert_eq!(versions.get("tilde").map(String::as_str), Some("~19.3.1"));
        assert_eq!(versions.get("gte").map(String::as_str), Some(">=18"));
        assert_eq!(
            versions.get("explicit-eq").map(String::as_str),
            Some("=19.3.1")
        );
        assert_eq!(
            versions.get("prerelease").map(String::as_str),
            Some("19.3.1-rc.1")
        );
        assert_eq!(
            versions.get("build-meta").map(String::as_str),
            Some("19.3.1+build.1")
        );
        assert_eq!(
            versions.get("or-range").map(String::as_str),
            Some("19.3.1 || 18.2.0")
        );
        assert_eq!(versions.get("wildcard").map(String::as_str), Some("*"));
        assert_eq!(versions.get("partial").map(String::as_str), Some("19.3"));
        assert_eq!(versions.get("zod").map(String::as_str), Some("^3.23.8"));
        // Skipped workspace protocol in child falls through to parent's bare pin (widened).
        assert_eq!(versions.get("ws-dep").map(String::as_str), Some("^1.4.2"));
        assert_eq!(
            versions.get("parent-only").map(String::as_str),
            Some("^4.5.6")
        );
        assert!(!versions.contains_key("file-dep"));
        assert!(!versions.contains_key("link-dep"));

        // End-to-end rendering with inferred peers picks up the widened caret ranges.
        let files = vec!["widget.mjs".to_owned()];
        let external_imports = vec![
            "react".to_owned(),
            "exact-peer".to_owned(),
            "zod".to_owned(),
        ];
        let rendered = render_package_json(&NpmPackageInput {
            name: "widget",
            version: "0.1.0",
            description: None,
            license: None,
            repository: None,
            homepage: None,
            keywords: &[],
            format: OutputFormat::Esm,
            entry_file: "widget.mjs",
            dts_file: None,
            chunks: &[],
            files: &files,
            css_files: &[],
            external_imports: &external_imports,
            npm_config: None,
            local_versions: Some(&versions),
        })
        .unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(
            parsed["peerDependencies"],
            serde_json::json!({
                "exact-peer": "19.3.1",
                "react": "^19.3.1",
                "zod": "^3.23.8"
            })
        );
    }

    #[test]
    fn renders_css_exports_and_side_effects_default_unless_user_configured() {
        let files = vec![
            "widget.mjs".to_owned(),
            "_mires_local/button.mjs".to_owned(),
        ];
        let single_css = vec!["_mires_local/button.css".to_owned()];

        let single_rendered = render_package_json(&NpmPackageInput {
            name: "widget",
            version: "0.1.0",
            description: None,
            license: None,
            repository: None,
            homepage: None,
            keywords: &[],
            format: OutputFormat::Esm,
            entry_file: "widget.mjs",
            dts_file: None,
            chunks: &[],
            files: &files,
            css_files: &single_css,
            external_imports: &[],
            npm_config: None,
            local_versions: None,
        })
        .unwrap();
        let single_parsed: serde_json::Value = serde_json::from_str(&single_rendered).unwrap();
        assert_eq!(single_parsed["sideEffects"], serde_json::json!(["*.css"]));
        assert_eq!(
            single_parsed["exports"]["./styles.css"],
            "./_mires_local/button.css"
        );
        assert!(single_parsed["files"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "_mires_local/button.css"));

        // Explicit user `side_effects = false` overrides the CSS default.
        let explicit_cfg = ResolvedNpmConfig {
            side_effects: Some(false),
            ..Default::default()
        };
        let multi_css = vec![
            "_mires_local/a.css".to_owned(),
            "_mires_local/b.css".to_owned(),
        ];
        let multi_rendered = render_package_json(&NpmPackageInput {
            name: "widget",
            version: "0.1.0",
            description: None,
            license: None,
            repository: None,
            homepage: None,
            keywords: &[],
            format: OutputFormat::Esm,
            entry_file: "widget.mjs",
            dts_file: None,
            chunks: &[],
            files: &files,
            css_files: &multi_css,
            external_imports: &[],
            npm_config: Some(&explicit_cfg),
            local_versions: None,
        })
        .unwrap();
        let multi_parsed: serde_json::Value = serde_json::from_str(&multi_rendered).unwrap();
        assert_eq!(multi_parsed["sideEffects"], false);
        assert!(multi_parsed["exports"].get("./styles.css").is_none());
        assert_eq!(
            multi_parsed["exports"]["./_mires_local/a.css"],
            "./_mires_local/a.css"
        );
        assert_eq!(
            multi_parsed["exports"]["./_mires_local/b.css"],
            "./_mires_local/b.css"
        );
    }

    #[test]
    fn detects_tailwind_and_local_declared_packages() {
        let dir = crate::util::TempDirGuard::create_unique(
            &std::env::temp_dir(),
            "cargo-mires-tailwind-detect",
        )
        .unwrap();
        assert!(!has_tailwind_dependency(&[dir.path()]));
        let (empty_pkgs, has_proj) = collect_local_declared_packages(&[dir.path()]);
        assert!(empty_pkgs.is_empty());
        assert!(!has_proj);

        std::fs::write(
            dir.path().join("package.json"),
            r#"{"dependencies": {"react": "^19.0.0"}, "devDependencies": {"@tailwindcss/vite": "^4.0.0"}}"#,
        )
        .unwrap();
        assert!(has_tailwind_dependency(&[dir.path()]));
        let (pkgs, has_proj) = collect_local_declared_packages(&[dir.path()]);
        assert!(has_proj);
        assert!(pkgs.contains("react"));
        assert!(pkgs.contains("@tailwindcss/vite"));
    }
}
