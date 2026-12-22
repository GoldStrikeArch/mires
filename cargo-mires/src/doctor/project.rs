//! Project health checks, React/bindgen audits, and reachability-backed JS diagnostics.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::build_cmd;
use crate::cli::{
    BuildCliOptions, BuildOverrides, CargoSelection, DoctorCliOptions, SharedCompileOptions,
};
use crate::toolchain;

use super::wasm_interop::{check_wasm_interop_deps, detect_wasm_interop_in_js};
use super::{CheckStatus, DoctorCheck};

pub(super) fn run_project_audit(opts: &DoctorCliOptions, checks: &mut Vec<DoctorCheck>) {
    let Some(manifest_path) = locate_project_manifest(opts.manifest_path.as_deref()) else {
        checks.push(DoctorCheck {
            id: "project_manifest",
            category: "project",
            status: CheckStatus::Fail,
            summary: "No Cargo.toml found for `--project` audit".to_owned(),
            detail: None,
            fix: Some(
                "Run inside a Rust crate directory or pass `--manifest-path <Cargo.toml>`"
                    .to_owned(),
            ),
        });
        return;
    };

    check_project_health(&manifest_path, checks);

    let build_opts = BuildCliOptions {
        cargo: CargoSelection {
            package: opts.package.clone(),
            manifest_path: Some(manifest_path),
            ..CargoSelection::default()
        },
        compile: SharedCompileOptions {
            mires_root: opts.mires_root.clone(),
            ..SharedCompileOptions::default()
        },
        emit: BuildOverrides {
            dts: Some(true),
            source_map: Some(false),
            ..BuildOverrides::default()
        },
    };

    let artifacts = match build_cmd::build_artifacts_for_doctor(&build_opts) {
        Ok(artifacts) => artifacts,
        Err(err) => {
            checks.push(DoctorCheck {
                id: "project_compile",
                category: "project",
                status: CheckStatus::Fail,
                summary: "Project failed to compile for the Mires JS target".to_owned(),
                detail: Some(err.to_string()),
                fix: Some("Run `cargo mires check` to inspect the full compiler output".to_owned()),
            });
            return;
        }
    };

    checks.push(DoctorCheck {
        id: "project_compile",
        category: "project",
        status: CheckStatus::Ok,
        summary: format!(
            "Crate `{}` compiled cleanly to JavaScript",
            artifacts.package_name
        ),
        detail: Some(format!("output: {}", artifacts.program.display())),
        fix: None,
    });

    audit_project_exports(artifacts.dts.as_deref(), checks);

    let mut js_paths = vec![artifacts.program.clone()];
    js_paths.extend(artifacts.chunk_programs.iter().cloned());
    audit_project_reachability(&js_paths, checks);

    // Check React version compatibility when React is imported or configured in package.json.
    if let Some(react_check) =
        check_project_react_version(&artifacts.manifest_dir, &artifacts.external_imports)
    {
        checks.push(react_check);
    }

    // Audit checked-in `mires-bindgen` output files for `JsValue` fallbacks.
    if let Some(bindgen_check) = audit_generated_bindgen_files(&artifacts.manifest_dir.join("src"))
    {
        checks.push(bindgen_check);
    }
}

fn audit_project_exports(dts_path: Option<&Path>, checks: &mut Vec<DoctorCheck>) {
    let Some(dts_path) = dts_path else {
        checks.push(DoctorCheck {
            id: "project_exports",
            category: "project",
            status: CheckStatus::Warn,
            summary: "No `.d.mts` declaration file was emitted".to_owned(),
            detail: None,
            fix: Some("Ensure `dts = true` (default) in `[package.metadata.mires]`".to_owned()),
        });
        return;
    };

    let export_count = fs::read_to_string(dts_path)
        .map(|src| count_dts_exports(&src))
        .unwrap_or(0);
    if export_count > 0 {
        checks.push(DoctorCheck {
            id: "project_exports",
            category: "project",
            status: CheckStatus::Ok,
            summary: format!("{export_count} JavaScript export(s) with TypeScript declarations"),
            detail: Some(format!("declarations: {}", dts_path.display())),
            fix: None,
        });
    } else {
        checks.push(DoctorCheck {
            id: "project_exports",
            category: "project",
            status: CheckStatus::Warn,
            summary: "0 JavaScript exports found in emitted `.d.mts`".to_owned(),
            detail: Some(
                "Annotate public functions with `#[mires::js_export]` or components with `#[component(export)]`."
                    .to_owned(),
            ),
            fix: Some("Add `#[mires::js_export]` to the functions you want to call from JS".to_owned()),
        });
    }
}

fn audit_project_reachability(js_paths: &[PathBuf], checks: &mut Vec<DoctorCheck>) {
    // Real whole-program reachability check: inspect linked JS outputs for `mires-std`
    // Unsupported stub messages that survived dead-code elimination.
    let reachable_stubs = detect_reachable_unsupported_stubs(js_paths);
    if reachable_stubs.is_empty() {
        checks.push(DoctorCheck {
            id: "project_reachability",
            category: "project",
            status: CheckStatus::Ok,
            summary: "No unsupported std::fs / std::net / std::thread / std::process calls reachable from exports"
                .to_owned(),
            detail: None,
            fix: None,
        });
    } else {
        for stub in reachable_stubs {
            checks.push(DoctorCheck {
                id: stub.check_id,
                category: "project",
                status: CheckStatus::Warn,
                summary: format!(
                    "Exported code reaches {} (returns Unsupported or panics on JS)",
                    stub.api_name
                ),
                detail: Some(format!("matched reachable stub in {}", stub.matched_file)),
                fix: Some(stub.fix_hint.to_owned()),
            });
        }
    }

    // Check emitted JS for any surviving wasm-bindgen / js-sys / web-sys interop symbols
    // if metadata did not already flag them.
    if !checks.iter().any(|c| c.id == "project_wasm_interop") {
        if let Some(wasm_js_check) = detect_wasm_interop_in_js(js_paths) {
            checks.push(wasm_js_check);
        }
    }
}

pub(super) struct ReachableStubHit {
    pub(super) check_id: &'static str,
    api_name: &'static str,
    matched_file: String,
    fix_hint: &'static str,
}

const UNSUPPORTED_STUB_MARKERS: &[(&str, &str, &[&str], &str)] = &[
    (
        "project_reachability_fs",
        "std::fs filesystem access",
        &["filesystem operations are not supported on JavaScript targets"],
        "Gate filesystem code behind `#[cfg(not(mires))]` or move it to a server crate",
    ),
    (
        "project_reachability_net",
        "std::net native sockets",
        &["networking sockets are not supported on JavaScript targets"],
        "Use `mires_web::fetch` or JS WebSocket bindings on the JS target",
    ),
    (
        "project_reachability_thread",
        "std::thread spawning / blocking sleep",
        &[
            "spawning threads is not supported on JavaScript targets",
            "thread::sleep is not supported on single-threaded JavaScript targets",
            "thread::park_timeout is not supported on single-threaded JavaScript targets",
        ],
        "Use async JS timers (`mires_web::timers::sleep`) or Web Workers instead of OS threads",
    ),
    (
        "project_reachability_process",
        "std::process child process spawning",
        &["process spawning is not supported on JavaScript targets"],
        "Gate process spawning behind `#[cfg(not(mires))]`",
    ),
    (
        "project_reachability_env_paths",
        "std::env::{current_dir, current_exe}",
        &[
            "current_dir is not supported on JavaScript targets",
            "set_current_dir is not supported on JavaScript targets",
            "current_exe is not supported on JavaScript targets",
        ],
        "Avoid host working-directory / executable-path lookups in JS-exported code",
    ),
];

pub(super) fn detect_reachable_unsupported_stubs(js_paths: &[PathBuf]) -> Vec<ReachableStubHit> {
    let mut hits = Vec::new();
    let mut seen_ids = std::collections::BTreeSet::new();
    for path in js_paths {
        let Ok(js) = fs::read_to_string(path) else {
            continue;
        };
        let label = path
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_owned)
            .unwrap_or_else(|| path.display().to_string());
        for &(check_id, api_name, markers, fix_hint) in UNSUPPORTED_STUB_MARKERS {
            if seen_ids.contains(check_id) {
                continue;
            }
            if markers.iter().any(|m| js.contains(m)) {
                seen_ids.insert(check_id);
                hits.push(ReachableStubHit {
                    check_id,
                    api_name,
                    matched_file: label.clone(),
                    fix_hint,
                });
            }
        }
    }
    hits
}

pub(super) fn count_dts_exports(dts: &str) -> usize {
    dts.lines()
        .map(str::trim_start)
        .filter(|line| {
            line.starts_with("export declare function ")
                || line.starts_with("export declare class ")
                || line.starts_with("export declare const ")
                || line.starts_with("export default ")
        })
        .count()
}

pub(super) fn check_project_react_version(
    manifest_dir: &Path,
    external_imports: &[String],
) -> Option<DoctorCheck> {
    let pkg_json_path = [
        manifest_dir.join("package.json"),
        manifest_dir
            .parent()
            .map(|p| p.join("package.json"))
            .unwrap_or_default(),
    ]
    .into_iter()
    .find(|p| p.is_file());

    let uses_react = external_imports
        .iter()
        .any(|imp| imp == "react" || imp.starts_with("react/"));

    if let Some(pkg_path) = pkg_json_path {
        if let Ok(raw) = fs::read_to_string(&pkg_path) {
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&raw) {
                let react_ver = ["dependencies", "peerDependencies", "devDependencies"]
                    .into_iter()
                    .find_map(|sec| {
                        parsed
                            .get(sec)
                            .and_then(serde_json::Value::as_object)
                            .and_then(|m| m.get("react"))
                            .and_then(serde_json::Value::as_str)
                    });
                if let Some(ver) = react_ver {
                    let major = parse_semver_major(ver);
                    if major.is_some_and(|m| m < 19) {
                        return Some(DoctorCheck {
                            id: "project_react",
                            category: "project",
                            status: CheckStatus::Warn,
                            summary: format!(
                                "React `{ver}` detected in {} (`mires-react` targets React 19+)",
                                pkg_path.display()
                            ),
                            detail: Some(
                                "`mires-react` auto-memoization imports `react/compiler-runtime` and React 19 JSX runtime."
                                    .to_owned(),
                            ),
                            fix: Some("npm install react@^19 react-dom@^19".to_owned()),
                        });
                    }
                    return Some(DoctorCheck {
                        id: "project_react",
                        category: "project",
                        status: CheckStatus::Ok,
                        summary: format!("React {ver} detected (React 19+ compatible)"),
                        detail: None,
                        fix: None,
                    });
                }
            }
        }
    }

    if uses_react {
        return Some(DoctorCheck {
            id: "project_react",
            category: "project",
            status: CheckStatus::Warn,
            summary:
                "Emitted JS imports `react`, but no `package.json` with `react` was found nearby"
                    .to_owned(),
            detail: None,
            fix: Some(
                "Ensure consuming frontend installs `react@^19` and `react-dom@^19`".to_owned(),
            ),
        });
    }
    None
}

fn parse_semver_major(spec: &str) -> Option<u32> {
    let digits: String = spec
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse::<u32>().ok()
    }
}

pub(super) fn audit_generated_bindgen_files(src_dir: &Path) -> Option<DoctorCheck> {
    if !src_dir.is_dir() {
        return None;
    }
    let mut stack = vec![src_dir.to_path_buf()];
    let mut bindgen_files = 0_usize;
    let mut js_value_hits = 0_usize;
    let mut files_with_fallbacks = Vec::new();

    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                if let Ok(src) = fs::read_to_string(&path) {
                    if src.contains("Automatically generated by `mires-bindgen`.") {
                        bindgen_files += 1;
                        let count = src.matches("JsValue").count();
                        if count > 0 {
                            js_value_hits += count;
                            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                                files_with_fallbacks.push(format!("{name} ({count})"));
                            }
                        }
                    }
                }
            }
        }
    }

    if bindgen_files == 0 {
        return None;
    }
    files_with_fallbacks.sort();
    if js_value_hits == 0 {
        Some(DoctorCheck {
            id: "project_bindgen",
            category: "project",
            status: CheckStatus::Ok,
            summary: format!(
                "{bindgen_files} generated bindgen file(s) with 0 `JsValue` fallbacks"
            ),
            detail: None,
            fix: None,
        })
    } else {
        Some(DoctorCheck {
            id: "project_bindgen",
            category: "project",
            status: CheckStatus::Warn,
            summary: format!(
                "{bindgen_files} generated bindgen file(s) contain {js_value_hits} `JsValue` fallback reference(s)"
            ),
            detail: Some(files_with_fallbacks.join(", ")),
            fix: Some("Run `cargo mires bindgen --strict` to review degraded TypeScript types".to_owned()),
        })
    }
}

pub(super) fn locate_project_manifest(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return Some(path.to_path_buf());
    }
    let cwd = env::current_dir().ok()?;
    let mut dir = cwd.as_path();
    loop {
        let candidate = dir.join("Cargo.toml");
        if candidate.is_file() {
            // Skip flagging the Mires compiler repo root itself as a downstream app crate.
            if toolchain::is_source_checkout(dir) {
                return None;
            }
            return Some(candidate);
        }
        dir = dir.parent()?;
    }
}

pub(super) fn check_project_health(manifest_path: &Path, checks: &mut Vec<DoctorCheck>) {
    if !manifest_path.is_file() {
        checks.push(DoctorCheck {
            id: "project_manifest",
            category: "project",
            status: CheckStatus::Fail,
            summary: format!("Manifest not found at {}", manifest_path.display()),
            detail: None,
            fix: Some(
                "Pass a valid `--manifest-path <Cargo.toml>` or run inside a Cargo project"
                    .to_owned(),
            ),
        });
        return;
    }

    let Ok(toml_src) = fs::read_to_string(manifest_path) else {
        checks.push(DoctorCheck {
            id: "project_manifest",
            category: "project",
            status: CheckStatus::Fail,
            summary: format!("Failed to read {}", manifest_path.display()),
            detail: None,
            fix: None,
        });
        return;
    };

    let project_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let analysis = analyze_project_dir(project_dir, &toml_src);

    checks.push(DoctorCheck {
        id: "project_manifest",
        category: "project",
        status: CheckStatus::Ok,
        summary: format!("Found Cargo manifest at {}", manifest_path.display()),
        detail: analysis.summary_detail,
        fix: None,
    });

    if let Some(warn) = analysis.check_cfg_warning {
        checks.push(warn);
    }
    if let Some(wasm_check) = check_wasm_interop_deps(manifest_path, &toml_src) {
        checks.push(wasm_check);
    }
    if let Some(js_check) = analysis.js_project_check {
        checks.push(js_check);
    }
}

pub(super) struct ProjectAnalysis {
    pub(super) summary_detail: Option<String>,
    pub(super) check_cfg_warning: Option<DoctorCheck>,
    pub(super) js_project_check: Option<DoctorCheck>,
}

pub(super) fn analyze_project_dir(project_dir: &Path, cargo_toml: &str) -> ProjectAnalysis {
    let uses_mires_crate =
        cargo_toml.contains("mires") || cargo_toml.contains("[package.metadata.mires]");
    let has_check_cfg_in_toml = cargo_toml.contains("cfg(mires)");
    let has_mires_build_rs = fs::read_to_string(project_dir.join("build.rs"))
        .map(|s| s.contains("mires_build"))
        .unwrap_or(false);
    let src_uses_cfg_mires = dir_contains_cfg_mires(&project_dir.join("src"));

    let check_cfg_warning = if src_uses_cfg_mires && !has_check_cfg_in_toml && !has_mires_build_rs {
        Some(DoctorCheck {
            id: "project_check_cfg",
            category: "project",
            status: CheckStatus::Warn,
            summary: "`src/` uses `cfg(mires)` without a `check-cfg` declaration".to_owned(),
            detail: Some(
                "Stable `cargo check` and `rust-analyzer` may emit `unexpected_cfgs` warnings."
                    .to_owned(),
            ),
            fix: Some(
                "Add to Cargo.toml: [lints.rust]\\nunexpected_cfgs = { level = \"warn\", check-cfg = ['cfg(mires)'] }"
                    .to_owned(),
            ),
        })
    } else {
        None
    };

    let js_project_check = analyze_js_companion(project_dir);

    let summary_detail = if uses_mires_crate {
        Some("Mires crate configuration detected".to_owned())
    } else {
        None
    };

    ProjectAnalysis {
        summary_detail,
        check_cfg_warning,
        js_project_check,
    }
}

fn analyze_js_companion(project_dir: &Path) -> Option<DoctorCheck> {
    let pkg_json_path = project_dir.join("package.json");
    let raw = fs::read_to_string(&pkg_json_path).ok()?;
    let parsed: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(val) => val,
        Err(err) => {
            return Some(DoctorCheck {
                id: "project_js",
                category: "project",
                status: CheckStatus::Fail,
                summary: format!("Invalid JSON in {}", pkg_json_path.display()),
                detail: Some(err.to_string()),
                fix: Some("Fix syntax errors in package.json".to_owned()),
            });
        }
    };

    let has_plugin =
        json_has_dep(&parsed, "vite-plugin-mires") || json_has_dep(&parsed, "unplugin-mires");
    let has_node_modules = project_dir.join("node_modules").is_dir();

    if has_plugin && !has_node_modules {
        return Some(DoctorCheck {
            id: "project_js",
            category: "project",
            status: CheckStatus::Warn,
            summary: "JS bundler plugin configured, but `node_modules/` is missing".to_owned(),
            detail: Some(format!("found {}", pkg_json_path.display())),
            fix: Some("npm install".to_owned()),
        });
    }

    let shim_exists = project_dir.join("src").join("mires-env.d.ts").is_file()
        || project_dir.join("mires-env.d.ts").is_file();
    let detail = if has_plugin {
        if shim_exists {
            "Mires bundler plugin installed; `mires-env.d.ts` present".to_owned()
        } else {
            "Mires bundler plugin configured (`mires-env.d.ts` auto-generates on first build)"
                .to_owned()
        }
    } else {
        format!("package.json detected at {}", pkg_json_path.display())
    };

    Some(DoctorCheck {
        id: "project_js",
        category: "project",
        status: CheckStatus::Ok,
        summary: "JavaScript companion project looks healthy".to_owned(),
        detail: Some(detail),
        fix: None,
    })
}

fn json_has_dep(pkg: &serde_json::Value, name: &str) -> bool {
    ["dependencies", "devDependencies", "peerDependencies"]
        .into_iter()
        .any(|section| {
            pkg.get(section)
                .and_then(serde_json::Value::as_object)
                .is_some_and(|map| map.contains_key(name))
        })
}

fn dir_contains_cfg_mires(root: &Path) -> bool {
    if !root.is_dir() {
        return false;
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                if let Ok(src) = fs::read_to_string(&path) {
                    if src.contains("cfg(mires)") || src.contains("cfg(not(mires))") {
                        return true;
                    }
                }
            }
        }
    }
    false
}
