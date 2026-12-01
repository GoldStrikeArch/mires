//! Generates an npm `package.json` for compiled Mires artifacts (`--npm`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Serialize;

use crate::cli::OutputFormat;
use crate::error::{io_err, MiresError, Result};
use crate::metadata::ResolvedNpmConfig;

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
    pub format: OutputFormat,
    pub entry_file: &'a str,
    pub dts_file: Option<&'a str>,
    pub chunks: &'a [NpmChunkExport<'a>],
    pub files: &'a [String],
    pub npm_config: Option<&'a ResolvedNpmConfig>,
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
    #[serde(skip_serializing_if = "is_empty_slice")]
    keywords: &'a [String],
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pkg_type: Option<&'a str>,
    #[serde(rename = "sideEffects", skip_serializing_if = "Option::is_none")]
    side_effects: Option<bool>,
    main: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    types: Option<String>,
    exports: BTreeMap<String, ExportConditions>,
    files: Vec<String>,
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

/// Conditional exports for `"."` and `"./<chunk>"` subpaths.
///
/// `types` is placed first because TypeScript's `node16`/`bundler` module resolution
/// requires the `"types"` condition to precede `"import"` / `"default"`.
#[derive(Serialize)]
struct ExportConditions {
    #[serde(skip_serializing_if = "Option::is_none")]
    types: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    import: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    default: Option<String>,
}

fn conditions_for(format: OutputFormat, entry: String, dts: Option<String>) -> ExportConditions {
    match format {
        OutputFormat::Esm => ExportConditions {
            types: dts,
            import: Some(entry),
            default: None,
        },
        OutputFormat::Script => ExportConditions {
            types: dts,
            import: None,
            default: Some(entry),
        },
    }
}

/// Render a deterministic, pretty-printed `package.json` string (with trailing newline).
pub fn render_package_json(input: &NpmPackageInput<'_>) -> Result<String> {
    let entry_rel = dot_slash(input.entry_file);
    let dts_rel = input.dts_file.map(dot_slash);

    let pkg_type = match input.format {
        OutputFormat::Esm => Some("module"),
        OutputFormat::Script => None,
    };

    let mut exports = BTreeMap::new();
    exports.insert(
        ".".to_owned(),
        conditions_for(input.format, entry_rel.clone(), dts_rel.clone()),
    );

    let mut files_set: BTreeSet<String> = input
        .files
        .iter()
        .map(|f| f.trim_start_matches("./").to_owned())
        .filter(|f| !f.is_empty() && f != "package.json")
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
            conditions_for(input.format, chunk_entry, chunk_dts),
        );
    }

    let name = input
        .npm_config
        .and_then(|cfg| cfg.name.as_deref())
        .unwrap_or(input.name);
    let repository = input.npm_config.and_then(|cfg| cfg.repository.as_deref());
    let keywords = input
        .npm_config
        .map_or(&[][..], |cfg| cfg.keywords.as_slice());
    let side_effects = input.npm_config.and_then(|cfg| cfg.side_effects);
    let dependencies = input.npm_config.map(|cfg| &cfg.dependencies);
    let peer_dependencies = input.npm_config.map(|cfg| &cfg.peer_dependencies);

    let manifest = PackageJson {
        name,
        version: input.version,
        description: input.description,
        license: input.license,
        repository,
        keywords,
        pkg_type,
        side_effects,
        main: entry_rel,
        types: dts_rel,
        exports,
        files: files_set.into_iter().collect(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_esm_package_json_with_types_before_import() {
        let files = vec![
            "my_lib.mjs".to_owned(),
            "my_lib.mjs.map".to_owned(),
            "my_lib.d.ts".to_owned(),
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
            format: OutputFormat::Esm,
            entry_file: "my_lib.mjs",
            dts_file: Some("my_lib.d.ts"),
            chunks: &chunks,
            files: &files,
            npm_config: None,
        })
        .unwrap();

        let parsed: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(parsed["name"], "my-lib");
        assert_eq!(parsed["version"], "1.2.3");
        assert_eq!(parsed["description"], "Compiled with Mires");
        assert_eq!(parsed["license"], "MIT");
        assert_eq!(parsed["type"], "module");
        assert_eq!(parsed["main"], "./my_lib.mjs");
        assert_eq!(parsed["types"], "./my_lib.d.ts");
        assert_eq!(parsed["exports"]["."]["types"], "./my_lib.d.ts");
        assert_eq!(parsed["exports"]["."]["import"], "./my_lib.mjs");
        assert_eq!(parsed["exports"]["./counter"]["types"], "./counter.d.mts");
        assert_eq!(parsed["exports"]["./counter"]["import"], "./counter.mjs");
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
    fn renders_script_package_json_without_module_type_or_optional_fields() {
        let files = vec!["app.js".to_owned()];
        let rendered = render_package_json(&NpmPackageInput {
            name: "app",
            version: "0.1.0",
            description: None,
            license: None,
            format: OutputFormat::Script,
            entry_file: "app.js",
            dts_file: None,
            chunks: &[],
            files: &files,
            npm_config: None,
        })
        .unwrap();

        let parsed: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert!(parsed.get("type").is_none());
        assert!(parsed.get("description").is_none());
        assert!(parsed.get("license").is_none());
        assert!(parsed.get("types").is_none());
        assert!(parsed.get("repository").is_none());
        assert!(parsed.get("keywords").is_none());
        assert!(parsed.get("sideEffects").is_none());
        assert!(parsed.get("dependencies").is_none());
        assert!(parsed.get("peerDependencies").is_none());
        assert_eq!(parsed["main"], "./app.js");
        assert_eq!(parsed["exports"]["."]["default"], "./app.js");
        assert!(parsed["exports"]["."].get("import").is_none());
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
            side_effects: Some(false),
            keywords: vec!["rust".to_owned(), "mires".to_owned()],
            repository: Some("https://github.com/org/pkg".to_owned()),
        };

        let rendered = render_package_json(&NpmPackageInput {
            name: "my-lib",
            version: "2.0.0",
            description: Some("Scoped package"),
            license: Some("MIT"),
            format: OutputFormat::Esm,
            entry_file: "my_lib.mjs",
            dts_file: Some("my_lib.d.mts"),
            chunks: &[],
            files: &files,
            npm_config: Some(&npm_config),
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
            format: OutputFormat::Esm,
            entry_file: "lib.mjs",
            dts_file: None,
            chunks: &[],
            files: &files,
            npm_config: None,
        })
        .unwrap();

        let with_empty = render_package_json(&NpmPackageInput {
            name: "lib",
            version: "0.1.0",
            description: None,
            license: None,
            format: OutputFormat::Esm,
            entry_file: "lib.mjs",
            dts_file: None,
            chunks: &[],
            files: &files,
            npm_config: Some(&empty),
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
            format: OutputFormat::Esm,
            entry_file: "lib.mjs",
            dts_file: None,
            chunks: &[],
            files: &files,
            npm_config: Some(&with_side_effects_true),
        })
        .unwrap();
        let parsed_true: serde_json::Value = serde_json::from_str(&rendered_true).unwrap();
        assert_eq!(parsed_true["sideEffects"], true);
    }
}
