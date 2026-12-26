//! Project health checks, React/bindgen audits, and reachability-backed JS diagnostics.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::build_cmd;
use crate::cli::{
    BuildCliOptions, BuildOverrides, CargoSelection, DoctorCliOptions, SharedCompileOptions,
};
use crate::metadata::{self, JsRootDiscovery, JsRootQuery};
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

    check_project_health_with_options(&manifest_path, opts, checks);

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
    let cwd = env::current_dir().ok();
    let effective_js_dir = metadata::resolve_js_root(JsRootQuery {
        cli_js_dir: opts.js_dir.as_deref(),
        metadata_js_dir: artifacts.js_dir.as_deref(),
        manifest_dir: Some(&artifacts.manifest_dir),
        cwd: cwd.as_deref(),
        discovery: JsRootDiscovery::UpwardToGit,
    })
    .ok()
    .flatten()
    .map(|resolved| resolved.path);
    if let Some(react_check) = check_project_react_version_in(
        &artifacts.manifest_dir,
        effective_js_dir.as_deref(),
        &artifacts.external_imports,
    ) {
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

#[cfg(test)]
pub(super) fn check_project_react_version(
    manifest_dir: &Path,
    external_imports: &[String],
) -> Option<DoctorCheck> {
    check_project_react_version_in(manifest_dir, None, external_imports)
}

pub(super) fn check_project_react_version_in(
    manifest_dir: &Path,
    js_dir: Option<&Path>,
    external_imports: &[String],
) -> Option<DoctorCheck> {
    let mut candidate_dirs: Vec<PathBuf> = Vec::with_capacity(4);
    if let Some(dir) = js_dir {
        candidate_dirs.push(dir.to_path_buf());
    }
    if !candidate_dirs.iter().any(|d| d == manifest_dir) {
        candidate_dirs.push(manifest_dir.to_path_buf());
    }
    if let Some(discovered) = metadata::discover_js_project_root(manifest_dir) {
        if !candidate_dirs.iter().any(|d| d == &discovered) {
            candidate_dirs.push(discovered);
        }
    }
    if !manifest_dir.join(".git").exists() {
        if let Some(parent) = manifest_dir.parent() {
            if !candidate_dirs.iter().any(|d| d == parent) {
                candidate_dirs.push(parent.to_path_buf());
            }
        }
    }

    let pkg_json_path = candidate_dirs
        .into_iter()
        .map(|d| d.join("package.json"))
        .find(|p| p.is_file());

    let uses_react = external_imports
        .iter()
        .any(|imp| imp == "react" || imp.starts_with("react/"));

    if let Some(pkg_path) = pkg_json_path {
        if let Ok(raw) = fs::read_to_string(&pkg_path) {
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&raw) {
                let react_ver = json_dep_version(&parsed, "react");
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

pub(super) fn check_project_health_with_options(
    manifest_path: &Path,
    opts: &DoctorCliOptions,
    checks: &mut Vec<DoctorCheck>,
) {
    let cwd = env::current_dir().ok();
    check_project_health_in(
        manifest_path,
        opts.js_dir.as_deref(),
        opts.package.as_deref(),
        cwd.as_deref(),
        checks,
    );
}

fn check_project_health_in(
    manifest_path: &Path,
    cli_js_dir: Option<&Path>,
    package: Option<&str>,
    cwd: Option<&Path>,
    checks: &mut Vec<DoctorCheck>,
) {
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
    let loaded_meta = if package.is_some()
        || toml_src.contains("metadata.mires")
        || toml_src.contains("js-dir")
        || toml_src.contains("js_dir")
        || toml_src.contains("[workspace]")
    {
        metadata::try_load_bindgen_metadata(Some(manifest_path), package, cwd)
            .ok()
            .flatten()
    } else {
        None
    };

    let effective_project_dir = loaded_meta
        .as_ref()
        .map_or(project_dir, |m| m.manifest_dir.as_path());
    let metadata_js_dir = loaded_meta
        .as_ref()
        .and_then(|m| m.js_dir.clone())
        .or_else(|| extract_toml_metadata_js_dir(&toml_src).map(PathBuf::from));
    let has_bindgen_entries = loaded_meta.as_ref().map_or_else(
        || toml_has_bindgen_entries(&toml_src),
        |m| !m.entries.is_empty(),
    );

    let analysis = analyze_project_dir_with_js_dir(
        effective_project_dir,
        &toml_src,
        cli_js_dir,
        metadata_js_dir.as_deref(),
        has_bindgen_entries,
        cwd,
    );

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
    if let Some(ts_warn) = analysis.bindgen_ts_warning {
        checks.push(ts_warn);
    }
}

pub(super) struct ProjectAnalysis {
    pub(super) summary_detail: Option<String>,
    pub(super) check_cfg_warning: Option<DoctorCheck>,
    pub(super) js_project_check: Option<DoctorCheck>,
    pub(super) bindgen_ts_warning: Option<DoctorCheck>,
}

#[cfg(test)]
pub(super) fn analyze_project_dir(project_dir: &Path, cargo_toml: &str) -> ProjectAnalysis {
    let metadata_js_dir = extract_toml_metadata_js_dir(cargo_toml).map(PathBuf::from);
    let has_bindgen_entries = toml_has_bindgen_entries(cargo_toml);
    analyze_project_dir_with_js_dir(
        project_dir,
        cargo_toml,
        None,
        metadata_js_dir.as_deref(),
        has_bindgen_entries,
        None,
    )
}

pub(super) fn analyze_project_dir_with_js_dir(
    project_dir: &Path,
    cargo_toml: &str,
    cli_js_dir: Option<&Path>,
    metadata_js_dir: Option<&Path>,
    has_bindgen_entries: bool,
    cwd: Option<&Path>,
) -> ProjectAnalysis {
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

    let (js_project_check, bindgen_ts_warning) = analyze_js_companion(
        project_dir,
        cli_js_dir,
        metadata_js_dir,
        has_bindgen_entries,
        cwd,
    );

    let summary_detail = if uses_mires_crate {
        Some("Mires crate configuration detected".to_owned())
    } else {
        None
    };

    ProjectAnalysis {
        summary_detail,
        check_cfg_warning,
        js_project_check,
        bindgen_ts_warning,
    }
}

fn analyze_js_companion(
    project_dir: &Path,
    cli_js_dir: Option<&Path>,
    metadata_js_dir: Option<&Path>,
    has_bindgen_entries: bool,
    cwd: Option<&Path>,
) -> (Option<DoctorCheck>, Option<DoctorCheck>) {
    let resolved = match metadata::resolve_js_root(JsRootQuery {
        cli_js_dir,
        metadata_js_dir,
        manifest_dir: Some(project_dir),
        cwd,
        discovery: JsRootDiscovery::UpwardToGit,
    }) {
        Ok(Some(root)) => root,
        Ok(None) => return (None, None),
        Err(err) => {
            return (
                Some(DoctorCheck {
                    id: "project_js",
                    category: "project",
                    status: CheckStatus::Fail,
                    summary: "Configured JS project directory does not exist".to_owned(),
                    detail: Some(err.to_string()),
                    fix: Some(
                        "Update `[package.metadata.mires].js-dir` in Cargo.toml or pass a valid `--js-dir <DIR>`"
                            .to_owned(),
                    ),
                }),
                None,
            );
        }
    };

    let js_dir = &resolved.path;
    let pkg_json_path = js_dir.join("package.json");
    let raw = match fs::read_to_string(&pkg_json_path) {
        Ok(raw) => raw,
        Err(_) => {
            if resolved.is_explicit() {
                return (
                    Some(DoctorCheck {
                        id: "project_js",
                        category: "project",
                        status: CheckStatus::Warn,
                        summary: format!(
                            "No `package.json` found in configured JS directory `{}`",
                            js_dir.display()
                        ),
                        detail: None,
                        fix: Some(
                            "Verify `[package.metadata.mires].js-dir` or `--js-dir` points to your JS project root"
                                .to_owned(),
                        ),
                    }),
                    None,
                );
            }
            return (None, None);
        }
    };

    let parsed: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(val) => val,
        Err(err) => {
            return (
                Some(DoctorCheck {
                    id: "project_js",
                    category: "project",
                    status: CheckStatus::Fail,
                    summary: format!("Invalid JSON in {}", pkg_json_path.display()),
                    detail: Some(err.to_string()),
                    fix: Some("Fix syntax errors in package.json".to_owned()),
                }),
                None,
            );
        }
    };

    let bindgen_ts_warning =
        check_bindgen_typescript7(&parsed, &pkg_json_path, has_bindgen_entries);

    let has_plugin =
        json_has_dep(&parsed, "vite-plugin-mires") || json_has_dep(&parsed, "unplugin-mires");
    let has_deps = has_js_dependencies_installed(js_dir);

    if has_plugin && !has_deps {
        return (
            Some(DoctorCheck {
                id: "project_js",
                category: "project",
                status: CheckStatus::Warn,
                summary: "JS bundler plugin configured, but `node_modules/` is missing".to_owned(),
                detail: Some(format!("found {}", pkg_json_path.display())),
                fix: Some("npm install".to_owned()),
            }),
            bindgen_ts_warning,
        );
    }

    let shim_exists = js_dir.join("src").join("mires-env.d.ts").is_file()
        || js_dir.join("mires-env.d.ts").is_file();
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

    (
        Some(DoctorCheck {
            id: "project_js",
            category: "project",
            status: CheckStatus::Ok,
            summary: "JavaScript companion project looks healthy".to_owned(),
            detail: Some(detail),
            fix: None,
        }),
        bindgen_ts_warning,
    )
}

fn check_bindgen_typescript7(
    pkg: &serde_json::Value,
    pkg_json_path: &Path,
    has_bindgen_entries: bool,
) -> Option<DoctorCheck> {
    if !has_bindgen_entries {
        return None;
    }
    let ts_ver = json_dep_version(pkg, "typescript")?;
    let trimmed = ts_ver.trim();
    if trimmed.starts_with('<') {
        return None;
    }
    let major = parse_semver_major(trimmed)?;
    if major < 7 || json_has_dep(pkg, "@typescript/typescript6") {
        return None;
    }
    Some(DoctorCheck {
        id: "project_bindgen_ts7",
        category: "project",
        status: CheckStatus::Warn,
        summary: format!(
            "TypeScript `{ts_ver}` detected in {} without `@typescript/typescript6` (required for `cargo mires bindgen`)",
            pkg_json_path.display()
        ),
        detail: Some(
            "`[package.metadata.mires.bindgen]` entries are configured, and TypeScript 7+ does not ship the JS Compiler API used by `--ts-resolve`."
                .to_owned(),
        ),
        fix: Some(
            "Install `@typescript/typescript6` as a dev dependency (e.g. `npm install -D @typescript/typescript6`) or disable `ts-resolve`"
                .to_owned(),
        ),
    })
}

fn has_js_dependencies_installed(js_dir: &Path) -> bool {
    if dir_has_js_deps(js_dir) {
        return true;
    }
    let Some(ceiling) = find_js_deps_ancestor_ceiling(js_dir) else {
        return false;
    };
    for ancestor in js_dir.ancestors().skip(1) {
        if dir_has_js_deps(ancestor) {
            return true;
        }
        if ancestor == ceiling {
            break;
        }
    }
    false
}

fn dir_has_js_deps(dir: &Path) -> bool {
    dir.join("node_modules").is_dir()
        || dir.join(".pnp.cjs").is_file()
        || dir.join(".pnp.mjs").is_file()
}

fn find_js_deps_ancestor_ceiling(start: &Path) -> Option<PathBuf> {
    for ancestor in start.ancestors() {
        if ancestor.join(".git").exists() {
            return Some(ancestor.to_path_buf());
        }
        if ancestor != start && is_js_workspace_root(ancestor) {
            return Some(ancestor.to_path_buf());
        }
    }
    None
}

fn is_js_workspace_root(dir: &Path) -> bool {
    if dir.join("pnpm-workspace.yaml").is_file() || dir.join("lerna.json").is_file() {
        return true;
    }
    let pkg_path = dir.join("package.json");
    let Ok(raw) = fs::read_to_string(&pkg_path) else {
        return false;
    };
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    parsed.get("workspaces").is_some_and(|ws| {
        ws.as_array().is_some_and(|arr| !arr.is_empty())
            || ws
                .get("packages")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|arr| !arr.is_empty())
    })
}

fn extract_toml_metadata_js_dir(cargo_toml: &str) -> Option<String> {
    let mut in_mires_table = false;
    for raw_line in cargo_toml.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let header = line.trim_matches(|c| c == '[' || c == ']').trim();
            in_mires_table = header == "package.metadata.mires";
            continue;
        }
        if !in_mires_table {
            continue;
        }
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        if key != "js-dir" && key != "js_dir" {
            continue;
        }
        let val = val.trim();
        if let Some(unquoted) = val
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| val.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
        {
            if !unquoted.trim().is_empty() {
                return Some(unquoted.to_owned());
            }
        }
    }
    None
}

fn toml_has_bindgen_entries(cargo_toml: &str) -> bool {
    let mut in_bindgen_root = false;
    for raw_line in cargo_toml.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let header = line.trim_matches(|c| c == '[' || c == ']').trim();
            if header.starts_with("package.metadata.mires.bindgen.") {
                return true;
            }
            in_bindgen_root = header == "package.metadata.mires.bindgen";
            continue;
        }
        if in_bindgen_root && line.contains('=') {
            return true;
        }
    }
    false
}

fn json_dep_version<'a>(pkg: &'a serde_json::Value, name: &str) -> Option<&'a str> {
    ["dependencies", "peerDependencies", "devDependencies"]
        .into_iter()
        .find_map(|section| {
            pkg.get(section)
                .and_then(serde_json::Value::as_object)
                .and_then(|map| map.get(name))
                .and_then(serde_json::Value::as_str)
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

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "cargo-mires-doctor-proj-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn doctor_checks_sibling_js_dir_hoisted_deps_yarn_pnp_react_and_ts7_bindgen() {
        let repo = temp_dir("sibling-js-doctor");
        let rust_dir = repo.join("rust");
        let web_dir = repo.join("web");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(rust_dir.join("src")).unwrap();
        fs::create_dir_all(&web_dir).unwrap();

        let cargo_toml = r#"[package]
name = "demo"
version = "0.1.0"
edition = "2021"

[package.metadata.mires]
js-dir = "../web"

[package.metadata.mires.bindgen."src/bindings/ui.rs"]
package = "marked"
"#;

        // 1. Sibling `web/package.json` with React 18, TS 7 (no @typescript/typescript6), and missing node_modules.
        fs::write(
            web_dir.join("package.json"),
            r#"{
                "dependencies": { "react": "^18.3.1" },
                "devDependencies": { "unplugin-mires": "^0.2.2", "typescript": "^7.0.0" }
            }"#,
        )
        .unwrap();

        let analysis = analyze_project_dir(&rust_dir, cargo_toml);
        let js_check = analysis
            .js_project_check
            .expect("sibling js-dir should be analyzed");
        assert_eq!(js_check.status, CheckStatus::Warn);
        assert!(
            js_check.summary.contains("node_modules"),
            "{}",
            js_check.summary
        );

        let ts_warn = analysis
            .bindgen_ts_warning
            .expect("TS 7 without @typescript/typescript6 with bindgen entries must warn");
        assert_eq!(ts_warn.id, "project_bindgen_ts7");
        assert_eq!(ts_warn.status, CheckStatus::Warn);
        assert!(
            ts_warn
                .fix
                .as_deref()
                .unwrap()
                .contains("@typescript/typescript6"),
            "{:?}",
            ts_warn.fix
        );

        let react_warn =
            check_project_react_version_in(&rust_dir, Some(&web_dir), &["react".to_owned()])
                .expect("should inspect sibling web/package.json for react");
        assert_eq!(react_warn.status, CheckStatus::Warn);

        // 2. Hoisted `node_modules` at the `.git` monorepo root + `@typescript/typescript6` + React 19 pass cleanly.
        fs::create_dir_all(repo.join("node_modules")).unwrap();
        fs::write(
            web_dir.join("package.json"),
            r#"{
                "dependencies": { "react": "^19.1.0" },
                "devDependencies": {
                    "unplugin-mires": "^0.2.2",
                    "typescript": "^7.0.0",
                    "@typescript/typescript6": "^6.0.0"
                }
            }"#,
        )
        .unwrap();

        let hoisted_ok = analyze_project_dir(&rust_dir, cargo_toml);
        assert_eq!(
            hoisted_ok.js_project_check.expect("js check").status,
            CheckStatus::Ok
        );
        assert!(
            hoisted_ok.bindgen_ts_warning.is_none(),
            "installing @typescript/typescript6 must clear TS7 warning"
        );
        let react_ok =
            check_project_react_version_in(&rust_dir, Some(&web_dir), &["react".to_owned()])
                .expect("react 19 check");
        assert_eq!(react_ok.status, CheckStatus::Ok);

        // 3. Yarn PnP (`.pnp.cjs`) without `node_modules` is accepted.
        fs::remove_dir_all(repo.join("node_modules")).unwrap();
        fs::write(web_dir.join(".pnp.cjs"), "// yarn pnp\n").unwrap();
        let pnp_ok = analyze_project_dir(&rust_dir, cargo_toml);
        assert_eq!(
            pnp_ok.js_project_check.expect("pnp check").status,
            CheckStatus::Ok
        );

        // 4. Explicit CLI `--js-dir` overrides metadata `js-dir` and fails closed if missing.
        let cli_missing = analyze_project_dir_with_js_dir(
            &rust_dir,
            cargo_toml,
            Some(Path::new("does-not-exist")),
            Some(Path::new("../web")),
            true,
            Some(&repo),
        );
        assert_eq!(
            cli_missing
                .js_project_check
                .expect("missing cli js-dir")
                .status,
            CheckStatus::Fail
        );

        // 5. TS 7 without `[package.metadata.mires.bindgen]` entries does not emit a bindgen TS7 warning.
        fs::write(
            web_dir.join("package.json"),
            r#"{"devDependencies": {"unplugin-mires": "^0.2.2", "typescript": "^7.0.0"}}"#,
        )
        .unwrap();
        let no_bindgen = analyze_project_dir(
            &rust_dir,
            "[package]\nname = \"demo\"\n[package.metadata.mires]\njs-dir = \"../web\"\n",
        );
        assert!(no_bindgen.bindgen_ts_warning.is_none());

        let _ = fs::remove_dir_all(&repo);
    }
}
