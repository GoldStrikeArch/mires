//! Detection and migration hints for `wasm-bindgen`, `js-sys`, and `web-sys` dependencies.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::sysroot::scrub_cargo_env;

use super::{CheckStatus, DoctorCheck};

#[derive(Debug, serde::Deserialize)]
pub(super) struct DoctorCargoMetadata {
    #[serde(default)]
    pub(super) packages: Vec<DoctorMetadataPackage>,
    #[serde(default)]
    pub(super) resolve: Option<DoctorMetadataResolve>,
}

#[derive(Debug, serde::Deserialize)]
pub(super) struct DoctorMetadataPackage {
    pub(super) id: String,
    pub(super) name: String,
    #[serde(default)]
    pub(super) version: String,
}

#[derive(Debug, serde::Deserialize)]
pub(super) struct DoctorMetadataResolve {
    #[serde(default)]
    pub(super) nodes: Vec<DoctorMetadataNode>,
}

#[derive(Debug, serde::Deserialize)]
pub(super) struct DoctorMetadataNode {
    pub(super) id: String,
    #[serde(default)]
    pub(super) dependencies: Vec<String>,
    #[serde(default)]
    pub(super) features: Vec<String>,
}

const WASM_INTEROP_CRATES: &[&str] = &["wasm-bindgen", "js-sys", "web-sys"];

pub(super) fn check_wasm_interop_deps(manifest_path: &Path, toml_src: &str) -> Option<DoctorCheck> {
    let mut cmd = Command::new("cargo");
    cmd.args(["metadata", "--format-version=1", "--manifest-path"])
        .arg(manifest_path);
    scrub_cargo_env(&mut cmd);
    if let Ok(output) = cmd.output() {
        if output.status.success() {
            if let Ok(meta) = serde_json::from_slice::<DoctorCargoMetadata>(&output.stdout) {
                return analyze_wasm_interop_metadata(&meta);
            }
        }
    }
    detect_wasm_interop_in_toml(toml_src)
}

pub(super) fn analyze_wasm_interop_metadata(meta: &DoctorCargoMetadata) -> Option<DoctorCheck> {
    use std::collections::{BTreeMap, BTreeSet};

    let mut id_to_pkg: BTreeMap<&str, (&str, &str)> = BTreeMap::new();
    let mut found_wasm_crates: BTreeSet<&str> = BTreeSet::new();
    let mut wasm_ids: BTreeSet<&str> = BTreeSet::new();
    let mut versions_by_name: BTreeMap<&str, &str> = BTreeMap::new();

    for pkg in &meta.packages {
        id_to_pkg.insert(pkg.id.as_str(), (pkg.name.as_str(), pkg.version.as_str()));
        versions_by_name
            .entry(pkg.name.as_str())
            .or_insert(pkg.version.as_str());
        if WASM_INTEROP_CRATES.contains(&pkg.name.as_str()) {
            found_wasm_crates.insert(pkg.name.as_str());
            wasm_ids.insert(pkg.id.as_str());
        }
    }

    let mut callers: BTreeSet<String> = BTreeSet::new();
    let mut has_uuid_js = false;
    let mut has_chrono_wasmbind = false;
    let mut has_getrandom_wasm = false;

    if let Some(resolve) = &meta.resolve {
        for node in &resolve.nodes {
            let Some(&(pkg_name, _)) = id_to_pkg.get(node.id.as_str()) else {
                continue;
            };
            let depends_on_wasm = node
                .dependencies
                .iter()
                .any(|dep| wasm_ids.contains(dep.as_str()));
            if depends_on_wasm && !WASM_INTEROP_CRATES.contains(&pkg_name) {
                callers.insert(pkg_name.to_owned());
            }
            if pkg_name == "uuid" && (depends_on_wasm || node.features.iter().any(|f| f == "js")) {
                has_uuid_js = true;
            }
            if pkg_name == "chrono"
                && (depends_on_wasm || node.features.iter().any(|f| f == "wasmbind"))
            {
                has_chrono_wasmbind = true;
            }
            if pkg_name == "getrandom"
                && (depends_on_wasm || node.features.iter().any(|f| f == "wasm_js" || f == "js"))
            {
                has_getrandom_wasm = true;
            }
        }
    }

    if found_wasm_crates.is_empty() && !has_uuid_js && !has_chrono_wasmbind && !has_getrandom_wasm {
        return None;
    }

    let mut recipes = Vec::new();
    if has_uuid_js {
        let ver = versions_by_name.get("uuid").copied().unwrap_or("1");
        recipes.push(format!(
            "uuid: replace `js` with `uuid = {{ version = \"{ver}\", features = [\"v4\", \"rng-getrandom\"] }}`"
        ));
    }
    if has_chrono_wasmbind {
        let ver = versions_by_name.get("chrono").copied().unwrap_or("0.4");
        recipes.push(format!(
            "chrono: replace `wasmbind` with `chrono = {{ version = \"{ver}\", features = [\"clock\", \"std\"] }}`"
        ));
    }
    if has_getrandom_wasm {
        recipes.push(
            "getrandom: remove `wasm_js`/`js` features (Mires automatically injects `--cfg getrandom_backend=\"custom\"` backed by JS `crypto.getRandomValues`)"
                .to_owned(),
        );
    }
    if recipes.is_empty()
        || callers
            .iter()
            .any(|c| !matches!(c.as_str(), "uuid" | "chrono" | "getrandom"))
    {
        recipes.push(
            "Direct JS/DOM interop: use `mires::prelude::*` (`#[js_export]`, `js_bindings!`), `mires-web`, and `cargo mires bindgen` instead of `wasm-bindgen`/`js-sys`/`web-sys`"
                .to_owned(),
        );
    }

    let found_list: Vec<&str> = found_wasm_crates.into_iter().collect();
    let summary = if found_list.is_empty() {
        "Wasm-only crate feature(s) detected in dependency graph (not needed on Mires)".to_owned()
    } else {
        format!(
            "Wasm interop crate(s) detected in dependency graph: {}",
            found_list.join(", ")
        )
    };
    let detail = if callers.is_empty() {
        Some(
            "Mires compiles directly to native JavaScript without WebAssembly; `wasm-bindgen`/`js-sys`/`web-sys` bindings will not work at runtime."
                .to_owned(),
        )
    } else {
        let caller_list: Vec<String> = callers.into_iter().collect();
        Some(format!(
            "Pulled in by: {} (Mires compiles directly to native JS, not Wasm)",
            caller_list.join(", ")
        ))
    };

    Some(DoctorCheck {
        id: "project_wasm_interop",
        category: "project",
        status: CheckStatus::Warn,
        summary,
        detail,
        fix: Some(recipes.join("\n")),
    })
}

pub(super) fn detect_wasm_interop_in_toml(toml_src: &str) -> Option<DoctorCheck> {
    let mut detected = Vec::new();
    let mut recipes = Vec::new();

    for crate_name in WASM_INTEROP_CRATES {
        let pattern_eq = format!("{crate_name} =");
        let pattern_tbl = format!(".{crate_name}]");
        if toml_src.contains(&pattern_eq) || toml_src.contains(&pattern_tbl) {
            detected.push(*crate_name);
        }
    }

    let has_uuid_js = toml_src.lines().any(|line| {
        let trimmed = line.trim();
        trimmed.starts_with("uuid") && (trimmed.contains("\"js\"") || trimmed.contains("'js'"))
    });
    if has_uuid_js {
        recipes.push(
            "uuid: replace `js` with `uuid = { features = [\"v4\", \"rng-getrandom\"] }`"
                .to_owned(),
        );
    }

    let has_chrono_wasmbind = toml_src.lines().any(|line| {
        let trimmed = line.trim();
        trimmed.starts_with("chrono") && trimmed.contains("wasmbind")
    });
    if has_chrono_wasmbind {
        recipes.push(
            "chrono: replace `wasmbind` with `chrono = { features = [\"clock\", \"std\"] }`"
                .to_owned(),
        );
    }

    let has_getrandom_wasm = toml_src.lines().any(|line| {
        let trimmed = line.trim();
        trimmed.starts_with("getrandom")
            && (trimmed.contains("wasm_js")
                || trimmed.contains("\"js\"")
                || trimmed.contains("'js'"))
    });
    if has_getrandom_wasm {
        recipes.push(
            "getrandom: remove `wasm_js`/`js` features (Mires automatically configures `--cfg getrandom_backend=\"custom\"`)"
                .to_owned(),
        );
    }

    if detected.is_empty() && recipes.is_empty() {
        return None;
    }

    if !detected.is_empty() {
        recipes.push(
            "Direct JS/DOM interop: use `mires::prelude::*` (`#[js_export]`, `js_bindings!`), `mires-web`, and `cargo mires bindgen` instead of `wasm-bindgen`/`js-sys`/`web-sys`"
                .to_owned(),
        );
    }

    let summary = if detected.is_empty() {
        "Wasm-only feature flags detected in Cargo.toml (not needed on Mires)".to_owned()
    } else {
        format!(
            "Wasm interop dependency declared in Cargo.toml: {}",
            detected.join(", ")
        )
    };

    Some(DoctorCheck {
        id: "project_wasm_interop",
        category: "project",
        status: CheckStatus::Warn,
        summary,
        detail: Some(
            "Mires compiles directly to native JS without WebAssembly; replace Wasm-specific crates/features with Mires equivalents."
                .to_owned(),
        ),
        fix: Some(recipes.join("\n")),
    })
}

pub(super) fn detect_wasm_interop_in_js(js_paths: &[PathBuf]) -> Option<DoctorCheck> {
    const MARKERS: &[&str] = &["__wbindgen_", "wasm_bindgen", "wasm-bindgen"];
    for path in js_paths {
        let Ok(js) = fs::read_to_string(path) else {
            continue;
        };
        if MARKERS.iter().any(|m| js.contains(m)) {
            let label = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("emitted JS");
            return Some(DoctorCheck {
                id: "project_wasm_interop",
                category: "project",
                status: CheckStatus::Warn,
                summary: format!("Emitted JS `{label}` references `wasm-bindgen` symbols"),
                detail: Some(
                    "Mires compiles directly to JS without a Wasm runtime; `wasm-bindgen` imports/stubs will fail at runtime."
                        .to_owned(),
                ),
                fix: Some(
                    "Replace `wasm-bindgen`/`js-sys`/`web-sys` features (e.g. `uuid = { features = [\"v4\", \"rng-getrandom\"] }`, `chrono = { features = [\"clock\", \"std\"] }`, remove `getrandom` `wasm_js`) or use `mires-web` + `cargo mires bindgen`"
                        .to_owned(),
                ),
            });
        }
    }
    None
}
