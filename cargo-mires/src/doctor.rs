//! Environment and project health diagnostics for `cargo mires doctor`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

use crate::build;
use crate::cli::{
    BuildCliOptions, BuildOverrides, CargoSelection, DoctorCliOptions, SharedCompileOptions,
};
use crate::error::{MiresError, Result};
use crate::sysroot::{read_pinned_channel, scrub_cargo_env};
use crate::toolchain::{
    self, current_dylib_filename, current_host_triple, current_mires_link_filename,
    resolve_toolchain_source, ToolchainSource, DEFAULT_PINNED_CHANNEL,
};

const MIN_RECOMMENDED_NODE_MAJOR: u32 = 20;

/// Diagnostic severity for a single `cargo mires doctor` check.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckStatus {
    Ok,
    Warn,
    Fail,
}

impl CheckStatus {
    const fn badge(self) -> &'static str {
        match self {
            Self::Ok => "ok  ",
            Self::Warn => "warn",
            Self::Fail => "fail",
        }
    }
}

/// Single diagnostic check result emitted by `cargo mires doctor`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DoctorCheck {
    pub id: &'static str,
    pub category: &'static str,
    pub status: CheckStatus,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix: Option<String>,
}

/// Full report produced by `cargo mires doctor`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DoctorReport {
    pub version: String,
    pub host: String,
    pub ok_count: usize,
    pub warn_count: usize,
    pub fail_count: usize,
    pub checks: Vec<DoctorCheck>,
}

impl DoctorReport {
    fn from_checks(checks: Vec<DoctorCheck>) -> Self {
        let mut ok_count = 0;
        let mut warn_count = 0;
        let mut fail_count = 0;
        for check in &checks {
            match check.status {
                CheckStatus::Ok => ok_count += 1,
                CheckStatus::Warn => warn_count += 1,
                CheckStatus::Fail => fail_count += 1,
            }
        }
        Self {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            host: current_host_triple(),
            ok_count,
            warn_count,
            fail_count,
            checks,
        }
    }
}

/// Run `cargo mires doctor`, printing either human-readable diagnostics or JSON.
pub fn run_doctor(opts: &DoctorCliOptions) -> Result<()> {
    let report = collect_doctor_report(opts);
    if opts.json {
        let json = serde_json::to_string_pretty(&report)
            .expect("invariant: serializing DoctorReport to JSON cannot fail");
        println!("{json}");
    } else {
        print!("{}", format_human_report(&report));
    }

    if report.fail_count > 0 {
        return Err(MiresError::Toolchain(format!(
            "doctor found {} failing check(s); see suggested fixes above",
            report.fail_count
        )));
    }
    Ok(())
}

/// Collect all environment and project checks without printing.
pub fn collect_doctor_report(opts: &DoctorCliOptions) -> DoctorReport {
    let mut checks = Vec::new();

    let (source_opt, channel) =
        check_toolchain_and_binaries(opts.mires_root.as_deref(), &mut checks);
    check_pinned_nightly(&channel, &source_opt, &mut checks);
    check_stable_rust(&mut checks);
    check_sysroot_cache(source_opt.as_ref(), &mut checks);
    check_js_runtimes(&mut checks);

    if opts.project {
        run_project_audit(opts, &mut checks);
    } else if let Some(manifest_path) = locate_project_manifest(opts.manifest_path.as_deref()) {
        check_project_health(&manifest_path, &mut checks);
    }

    DoctorReport::from_checks(checks)
}

fn run_project_audit(opts: &DoctorCliOptions, checks: &mut Vec<DoctorCheck>) {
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
            manifest_path: Some(manifest_path.clone()),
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

    let artifacts = match build::build_artifacts_for_doctor(&build_opts) {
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

    if let Some(dts_path) = &artifacts.dts {
        let export_count = fs::read_to_string(dts_path)
            .map(|src| count_dts_exports(&src))
            .unwrap_or(0);
        if export_count > 0 {
            checks.push(DoctorCheck {
                id: "project_exports",
                category: "project",
                status: CheckStatus::Ok,
                summary: format!(
                    "{export_count} JavaScript export(s) with TypeScript declarations"
                ),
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
    } else {
        checks.push(DoctorCheck {
            id: "project_exports",
            category: "project",
            status: CheckStatus::Warn,
            summary: "No `.d.mts` declaration file was emitted".to_owned(),
            detail: None,
            fix: Some("Ensure `dts = true` (default) in `[package.metadata.mires]`".to_owned()),
        });
    }

    // Real whole-program reachability check: inspect linked JS outputs for `mires-std`
    // Unsupported stub messages that survived dead-code elimination.
    let mut js_paths = vec![artifacts.program.clone()];
    js_paths.extend(artifacts.chunk_programs.iter().cloned());
    let reachable_stubs = detect_reachable_unsupported_stubs(&js_paths);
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
        if let Some(wasm_js_check) = detect_wasm_interop_in_js(&js_paths) {
            checks.push(wasm_js_check);
        }
    }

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

struct ReachableStubHit {
    check_id: &'static str,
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

fn detect_reachable_unsupported_stubs(js_paths: &[PathBuf]) -> Vec<ReachableStubHit> {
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

fn count_dts_exports(dts: &str) -> usize {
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

fn check_project_react_version(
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

fn audit_generated_bindgen_files(src_dir: &Path) -> Option<DoctorCheck> {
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

fn check_toolchain_and_binaries(
    mires_root_override: Option<&Path>,
    checks: &mut Vec<DoctorCheck>,
) -> (Option<ToolchainSource>, String) {
    let source = match resolve_toolchain_source(mires_root_override) {
        Ok(src) => src,
        Err(err) => {
            checks.push(DoctorCheck {
                id: "toolchain_source",
                category: "toolchain",
                status: CheckStatus::Fail,
                summary: "Mires compiler toolchain not found".to_owned(),
                detail: Some(err.to_string()),
                fix: Some(
                    "cargo mires setup   # or pass `--mires-root <PATH>` for a local checkout"
                        .to_owned(),
                ),
            });
            return (None, DEFAULT_PINNED_CHANNEL.to_owned());
        }
    };

    let (channel, dylib_path, mires_link_path, is_checkout) = match &source {
        ToolchainSource::SourceCheckout(root) => {
            let channel = read_pinned_channel(root);
            checks.push(DoctorCheck {
                id: "toolchain_source",
                category: "toolchain",
                status: CheckStatus::Ok,
                summary: format!("Using local Mires source checkout at {}", root.display()),
                detail: Some(format!("pinned channel: {channel}")),
                fix: None,
            });
            let release_dir = root.join("target").join("release");
            (
                channel,
                release_dir.join(current_dylib_filename()),
                release_dir.join(current_mires_link_filename()),
                true,
            )
        }
        ToolchainSource::InstalledBundle { root, manifest } => {
            checks.push(DoctorCheck {
                id: "toolchain_source",
                category: "toolchain",
                status: CheckStatus::Ok,
                summary: format!(
                    "Using installed Mires toolchain v{} ({}) at {}",
                    manifest.version,
                    manifest.host,
                    root.display()
                ),
                detail: Some(format!(
                    "pinned channel: {} ({} prebuilt sysroot(s))",
                    manifest.channel,
                    manifest.prebuilt_sysroots.len()
                )),
                fix: None,
            });
            (
                manifest.channel.clone(),
                manifest.dylib.join_onto(root),
                manifest.mires_link.join_onto(root),
                false,
            )
        }
    };

    let dylib_ok = dylib_path.is_file();
    let link_ok = mires_link_path.is_file();
    if dylib_ok && link_ok {
        checks.push(DoctorCheck {
            id: "compiler_binaries",
            category: "toolchain",
            status: CheckStatus::Ok,
            summary: "Backend dylib and mires-link binaries are present".to_owned(),
            detail: Some(format!(
                "backend: {}, linker: {}",
                dylib_path.display(),
                mires_link_path.display()
            )),
            fix: None,
        });
    } else {
        let mut missing = Vec::new();
        if !dylib_ok {
            missing.push(format!("backend dylib ({})", dylib_path.display()));
        }
        if !link_ok {
            missing.push(format!("mires-link ({})", mires_link_path.display()));
        }
        let fix = if is_checkout {
            "unset CARGO_INCREMENTAL && bash scripts/build.sh --locked".to_owned()
        } else {
            "cargo mires setup --force".to_owned()
        };
        checks.push(DoctorCheck {
            id: "compiler_binaries",
            category: "toolchain",
            status: CheckStatus::Fail,
            summary: format!("Missing Mires compiler binary: {}", missing.join(", ")),
            detail: None,
            fix: Some(fix),
        });
    }

    (Some(source), channel)
}

fn check_pinned_nightly(
    channel: &str,
    source: &Option<ToolchainSource>,
    checks: &mut Vec<DoctorCheck>,
) {
    let mut cmd = Command::new("rustc");
    cmd.arg(format!("+{channel}")).arg("--version");
    scrub_cargo_env(&mut cmd);

    let rustc_ver = match cmd.output() {
        Ok(out) if out.status.success() => {
            Some(String::from_utf8_lossy(&out.stdout).trim().to_owned())
        }
        _ => None,
    };

    let Some(version_line) = rustc_ver else {
        checks.push(DoctorCheck {
            id: "pinned_nightly",
            category: "rust",
            status: CheckStatus::Fail,
            summary: format!("Pinned Rust nightly toolchain `{channel}` is not installed"),
            detail: None,
            fix: Some(format!(
                "rustup toolchain install {channel} --profile minimal"
            )),
        });
        return;
    };

    checks.push(DoctorCheck {
        id: "pinned_nightly",
        category: "rust",
        status: CheckStatus::Ok,
        summary: format!("Pinned nightly `{channel}` installed ({version_line})"),
        detail: None,
        fix: None,
    });

    let mut comp_cmd = Command::new("rustup");
    comp_cmd.args(["component", "list", "--toolchain", channel, "--installed"]);
    scrub_cargo_env(&mut comp_cmd);

    let Ok(out) = comp_cmd.output() else {
        checks.push(DoctorCheck {
            id: "rust_components",
            category: "rust",
            status: CheckStatus::Warn,
            summary: format!("Could not query rustup components for `{channel}`"),
            detail: Some("`rustup` was not found on PATH".to_owned()),
            fix: Some("Install rustup from https://rustup.rs/".to_owned()),
        });
        return;
    };

    if !out.status.success() {
        checks.push(DoctorCheck {
            id: "rust_components",
            category: "rust",
            status: CheckStatus::Warn,
            summary: format!("`rustup component list` failed for `{channel}`"),
            detail: None,
            fix: Some(format!(
                "rustup component add rust-src --toolchain {channel}"
            )),
        });
        return;
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let components = parse_installed_components(&stdout);
    let is_checkout = matches!(source, Some(ToolchainSource::SourceCheckout(_)));
    let has_prebuilt = matches!(
        source,
        Some(ToolchainSource::InstalledBundle { manifest, .. })
            if !manifest.prebuilt_sysroots.is_empty()
    );

    if !components.rust_src {
        let status = if has_prebuilt {
            CheckStatus::Warn
        } else {
            CheckStatus::Fail
        };
        checks.push(DoctorCheck {
            id: "rust_src",
            category: "rust",
            status,
            summary: format!("`rust-src` component missing for `{channel}`"),
            detail: Some(if has_prebuilt {
                "Prebuilt sysroots are present, but custom sysroot builds require `rust-src`."
                    .to_owned()
            } else {
                "Required to compile Mires core/alloc/std sysroots.".to_owned()
            }),
            fix: Some(format!(
                "rustup component add rust-src --toolchain {channel}"
            )),
        });
    } else {
        checks.push(DoctorCheck {
            id: "rust_src",
            category: "rust",
            status: CheckStatus::Ok,
            summary: format!("`rust-src` installed for `{channel}`"),
            detail: None,
            fix: None,
        });
    }

    if is_checkout && !components.rustc_dev {
        checks.push(DoctorCheck {
            id: "rustc_dev",
            category: "rust",
            status: CheckStatus::Warn,
            summary: format!("`rustc-dev` component missing for `{channel}`"),
            detail: Some("Needed when rebuilding `rustc_codegen_mires` from source.".to_owned()),
            fix: Some(format!(
                "rustup component add rustc-dev llvm-tools-preview --toolchain {channel}"
            )),
        });
    }
}

fn check_stable_rust(checks: &mut Vec<DoctorCheck>) {
    let mut cmd = Command::new("rustc");
    cmd.args(["+stable", "--version"]);
    scrub_cargo_env(&mut cmd);

    if let Ok(out) = cmd.output() {
        if out.status.success() {
            let ver = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            checks.push(DoctorCheck {
                id: "stable_rust",
                category: "rust",
                status: CheckStatus::Ok,
                summary: format!("Stable Rust host toolchain available ({ver})"),
                detail: None,
                fix: None,
            });
            return;
        }
    }

    checks.push(DoctorCheck {
        id: "stable_rust",
        category: "rust",
        status: CheckStatus::Warn,
        summary: "Stable Rust toolchain not installed (`rustc +stable` unavailable)".to_owned(),
        detail: Some(
            "Mires crates compile and run native unit tests on stable Rust (`cargo test`)."
                .to_owned(),
        ),
        fix: Some("rustup toolchain install stable".to_owned()),
    });
}

fn check_sysroot_cache(source: Option<&ToolchainSource>, checks: &mut Vec<DoctorCheck>) {
    if let Ok(val) = env::var("CARGO_INCREMENTAL") {
        if !val.trim().is_empty() && val.trim() != "0" {
            checks.push(DoctorCheck {
                id: "cargo_incremental_env",
                category: "sysroot",
                status: CheckStatus::Warn,
                summary: format!(
                    "`CARGO_INCREMENTAL={val}` is set in the environment"
                ),
                detail: Some(
                    "Incremental compilation disables rustc MIR inlining during sysroot builds and alters emitted JS."
                        .to_owned(),
                ),
                fix: Some("unset CARGO_INCREMENTAL".to_owned()),
            });
        }
    }

    let Some(src) = source else {
        return;
    };

    let sysroots_dir = match src {
        ToolchainSource::SourceCheckout(root) => root.join("build").join("sysroots"),
        ToolchainSource::InstalledBundle { root, .. } => root.join("sysroots"),
    };
    let total = match src {
        ToolchainSource::SourceCheckout(_) => count_cached_sysroots(&sysroots_dir),
        ToolchainSource::InstalledBundle { manifest, .. } => {
            // `sysroots/` holds both prebuilt and on-demand cached sysroots; avoid double-counting.
            let unique_prebuilt: std::collections::BTreeSet<&str> = manifest
                .prebuilt_sysroots
                .values()
                .map(|p| p.as_str())
                .collect();
            count_cached_sysroots(&sysroots_dir).max(unique_prebuilt.len())
        }
    };

    if total > 0 {
        checks.push(DoctorCheck {
            id: "sysroot_cache",
            category: "sysroot",
            status: CheckStatus::Ok,
            summary: format!("{total} cached/prebuilt sysroot(s) ready"),
            detail: Some(format!("cache dir: {}", sysroots_dir.display())),
            fix: None,
        });
    } else {
        checks.push(DoctorCheck {
            id: "sysroot_cache",
            category: "sysroot",
            status: CheckStatus::Warn,
            summary: "No cached sysroots built yet (first `cargo mires build` will build one)"
                .to_owned(),
            detail: Some(format!("cache dir: {}", sysroots_dir.display())),
            fix: Some("cargo mires sysroot --profile dev --panic abort".to_owned()),
        });
    }
}

fn check_js_runtimes(checks: &mut Vec<DoctorCheck>) {
    let node_out = Command::new("node").arg("--version").output();
    match node_out {
        Ok(out) if out.status.success() => {
            let raw = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            let major = parse_node_major_version(&raw);
            let bun_detail = probe_optional_cmd("bun", &["--version"])
                .map(|v| format!("bun {v} also available"));
            if major.is_some_and(|m| m < MIN_RECOMMENDED_NODE_MAJOR) {
                checks.push(DoctorCheck {
                    id: "js_runtime",
                    category: "javascript",
                    status: CheckStatus::Warn,
                    summary: format!(
                        "Node.js {raw} detected (Node {MIN_RECOMMENDED_NODE_MAJOR}+ recommended)"
                    ),
                    detail: bun_detail,
                    fix: Some("Upgrade Node.js to v20+ (v24 LTS recommended)".to_owned()),
                });
            } else {
                checks.push(DoctorCheck {
                    id: "js_runtime",
                    category: "javascript",
                    status: CheckStatus::Ok,
                    summary: format!("Node.js {raw} available"),
                    detail: bun_detail,
                    fix: None,
                });
            }
        }
        _ => {
            checks.push(DoctorCheck {
                id: "js_runtime",
                category: "javascript",
                status: CheckStatus::Fail,
                summary: "Node.js (`node`) not found on PATH".to_owned(),
                detail: Some(
                    "Required for `cargo mires test` and JS bundler integrations.".to_owned(),
                ),
                fix: Some("Install Node.js 20+ from https://nodejs.org/".to_owned()),
            });
        }
    }
}

fn locate_project_manifest(explicit: Option<&Path>) -> Option<PathBuf> {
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

fn check_project_health(manifest_path: &Path, checks: &mut Vec<DoctorCheck>) {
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

#[derive(Debug, serde::Deserialize)]
struct DoctorCargoMetadata {
    #[serde(default)]
    packages: Vec<DoctorMetadataPackage>,
    #[serde(default)]
    resolve: Option<DoctorMetadataResolve>,
}

#[derive(Debug, serde::Deserialize)]
struct DoctorMetadataPackage {
    id: String,
    name: String,
    #[serde(default)]
    version: String,
}

#[derive(Debug, serde::Deserialize)]
struct DoctorMetadataResolve {
    #[serde(default)]
    nodes: Vec<DoctorMetadataNode>,
}

#[derive(Debug, serde::Deserialize)]
struct DoctorMetadataNode {
    id: String,
    #[serde(default)]
    dependencies: Vec<String>,
    #[serde(default)]
    features: Vec<String>,
}

const WASM_INTEROP_CRATES: &[&str] = &["wasm-bindgen", "js-sys", "web-sys"];

fn check_wasm_interop_deps(manifest_path: &Path, toml_src: &str) -> Option<DoctorCheck> {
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

fn analyze_wasm_interop_metadata(meta: &DoctorCargoMetadata) -> Option<DoctorCheck> {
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

fn detect_wasm_interop_in_toml(toml_src: &str) -> Option<DoctorCheck> {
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

fn detect_wasm_interop_in_js(js_paths: &[PathBuf]) -> Option<DoctorCheck> {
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

struct ProjectAnalysis {
    summary_detail: Option<String>,
    check_cfg_warning: Option<DoctorCheck>,
    js_project_check: Option<DoctorCheck>,
}

fn analyze_project_dir(project_dir: &Path, cargo_toml: &str) -> ProjectAnalysis {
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

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct InstalledComponents {
    rust_src: bool,
    rustc_dev: bool,
}

fn parse_installed_components(stdout: &str) -> InstalledComponents {
    let mut out = InstalledComponents::default();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed == "rust-src" || trimmed.starts_with("rust-src-") {
            out.rust_src = true;
        }
        if trimmed == "rustc-dev" || trimmed.starts_with("rustc-dev-") {
            out.rustc_dev = true;
        }
    }
    out
}

fn parse_node_major_version(raw: &str) -> Option<u32> {
    let stripped = raw.trim().strip_prefix('v').unwrap_or(raw.trim());
    let major_str = stripped.split('.').next()?;
    major_str.parse::<u32>().ok()
}

fn probe_optional_cmd(bin: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(bin).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let trimmed = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!trimmed.is_empty()).then_some(trimmed)
}

fn count_cached_sysroots(sysroots_dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(sysroots_dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|entry| entry.path().join("lib").join("rustlib").is_dir())
        .count()
}

/// Format a [`DoctorReport`] for human-readable terminal display.
pub fn format_human_report(report: &DoctorReport) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    writeln!(
        out,
        "cargo-mires doctor (v{}, host: {})",
        report.version, report.host
    )
    .expect("invariant: fmt::Write for String is infallible");
    out.push('\n');

    for check in &report.checks {
        writeln!(out, "  [{}] {}", check.status.badge(), check.summary)
            .expect("invariant: fmt::Write for String is infallible");
        if let Some(detail) = &check.detail {
            writeln!(out, "         {detail}")
                .expect("invariant: fmt::Write for String is infallible");
        }
        if let Some(fix) = &check.fix {
            let mut lines = fix.lines();
            if let Some(first) = lines.next() {
                writeln!(out, "         fix: {first}")
                    .expect("invariant: fmt::Write for String is infallible");
                for cont in lines {
                    writeln!(out, "              {cont}")
                        .expect("invariant: fmt::Write for String is infallible");
                }
            }
        }
    }

    out.push('\n');
    writeln!(
        out,
        "Summary: {} ok, {} warning(s), {} failed",
        report.ok_count, report.warn_count, report.fail_count
    )
    .expect("invariant: fmt::Write for String is infallible");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "cargo-mires-doctor-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parses_node_versions_and_rustup_components() {
        assert_eq!(parse_node_major_version("v24.3.0"), Some(24));
        assert_eq!(parse_node_major_version("v18.19.1\n"), Some(18));
        assert_eq!(parse_node_major_version("22.0.0"), Some(22));
        assert_eq!(parse_node_major_version("invalid"), None);

        let comps = parse_installed_components(
            "cargo-aarch64-apple-darwin\nrust-src\nrustc-dev-aarch64-apple-darwin\n",
        );
        assert!(comps.rust_src);
        assert!(comps.rustc_dev);

        let minimal = parse_installed_components("rustc-x86_64-unknown-linux-gnu\n");
        assert!(!minimal.rust_src);
        assert!(!minimal.rustc_dev);
    }

    #[test]
    fn analyzes_project_cfg_mires_and_js_companion_health() {
        let dir = temp_dir("project-health");
        let src_dir = dir.join("src");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(
            src_dir.join("lib.rs"),
            "#[cfg(mires)]\npub fn js_only() {}\n",
        )
        .unwrap();
        fs::write(
            dir.join("package.json"),
            r#"{"devDependencies": {"unplugin-mires": "^0.1.0"}}"#,
        )
        .unwrap();

        let without_check_cfg = analyze_project_dir(&dir, "[package]\nname = \"demo\"\n");
        let warn = without_check_cfg
            .check_cfg_warning
            .expect("missing check-cfg should warn");
        assert_eq!(warn.status, CheckStatus::Warn);
        assert!(warn.fix.as_deref().unwrap().contains("cfg(mires)"));

        let js_warn = without_check_cfg
            .js_project_check
            .expect("missing node_modules should warn");
        assert_eq!(js_warn.status, CheckStatus::Warn);
        assert_eq!(js_warn.fix.as_deref(), Some("npm install"));

        // Adding check-cfg in Cargo.toml + node_modules resolves both warnings.
        fs::create_dir_all(dir.join("node_modules")).unwrap();
        let with_check_cfg = analyze_project_dir(
            &dir,
            "[lints.rust]\nunexpected_cfgs = { level = \"warn\", check-cfg = ['cfg(mires)'] }\n",
        );
        assert!(with_check_cfg.check_cfg_warning.is_none());
        assert_eq!(
            with_check_cfg.js_project_check.unwrap().status,
            CheckStatus::Ok
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn formats_human_and_json_reports_cleanly() {
        let report = DoctorReport::from_checks(vec![
            DoctorCheck {
                id: "a",
                category: "toolchain",
                status: CheckStatus::Ok,
                summary: "Everything ready".to_owned(),
                detail: None,
                fix: None,
            },
            DoctorCheck {
                id: "b",
                category: "rust",
                status: CheckStatus::Warn,
                summary: "Optional missing".to_owned(),
                detail: Some("Extra info".to_owned()),
                fix: Some("rustup toolchain install stable".to_owned()),
            },
        ]);
        assert_eq!(report.ok_count, 1);
        assert_eq!(report.warn_count, 1);
        assert_eq!(report.fail_count, 0);

        let text = format_human_report(&report);
        assert!(text.contains("[ok  ] Everything ready"));
        assert!(text.contains("[warn] Optional missing"));
        assert!(text.contains("fix: rustup toolchain install stable"));
        assert!(text.contains("Summary: 1 ok, 1 warning(s), 0 failed"));

        let json: serde_json::Value = serde_json::to_value(&report).unwrap();
        assert_eq!(json["ok_count"], 1);
        assert_eq!(json["warn_count"], 1);
        assert_eq!(json["fail_count"], 0);
    }

    #[test]
    fn project_audit_helpers_detect_reachable_stubs_exports_react_version_and_bindgen_fallbacks() {
        let dir = temp_dir("project-audit");
        let js_file = dir.join("app.mjs");
        fs::write(
            &js_file,
            r#"const msg = "filesystem operations are not supported on JavaScript targets";
const thr = "spawning threads is not supported on JavaScript targets";
"#,
        )
        .unwrap();
        let hits = detect_reachable_unsupported_stubs(&[js_file]);
        let ids: Vec<&str> = hits.iter().map(|h| h.check_id).collect();
        assert_eq!(
            ids,
            vec!["project_reachability_fs", "project_reachability_thread"]
        );

        let dts = "\
export declare function greet(name: string): string;
export declare class Counter {}
export default function App(): void;
export type Helper = string;
";
        assert_eq!(count_dts_exports(dts), 3);

        // React 18 warns; React 19 passes.
        fs::write(
            dir.join("package.json"),
            r#"{"dependencies": {"react": "^18.3.1"}}"#,
        )
        .unwrap();
        let warn = check_project_react_version(&dir, &["react".to_owned()]).unwrap();
        assert_eq!(warn.status, CheckStatus::Warn);

        fs::write(
            dir.join("package.json"),
            r#"{"dependencies": {"react": "^19.0.0"}}"#,
        )
        .unwrap();
        let ok = check_project_react_version(&dir, &["react".to_owned()]).unwrap();
        assert_eq!(ok.status, CheckStatus::Ok);

        // Generated bindgen file with JsValue fallbacks warns cleanly.
        let src_dir = dir.join("src");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(
            src_dir.join("ui.rs"),
            "//! Automatically generated by `mires-bindgen`.\npub fn f(x: JsValue, y: JsValue) {}\n",
        )
        .unwrap();
        let bindgen = audit_generated_bindgen_files(&src_dir).unwrap();
        assert_eq!(bindgen.status, CheckStatus::Warn);
        assert!(
            bindgen.summary.contains("2 `JsValue`"),
            "{}",
            bindgen.summary
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_wasm_bindgen_deps_and_emits_actionable_crate_recipes() {
        let meta = DoctorCargoMetadata {
            packages: vec![
                DoctorMetadataPackage {
                    id: "app#0.1.0".to_owned(),
                    name: "app".to_owned(),
                    version: "0.1.0".to_owned(),
                },
                DoctorMetadataPackage {
                    id: "uuid#1.16.0".to_owned(),
                    name: "uuid".to_owned(),
                    version: "1.16.0".to_owned(),
                },
                DoctorMetadataPackage {
                    id: "chrono#0.4.40".to_owned(),
                    name: "chrono".to_owned(),
                    version: "0.4.40".to_owned(),
                },
                DoctorMetadataPackage {
                    id: "getrandom#0.3.2".to_owned(),
                    name: "getrandom".to_owned(),
                    version: "0.3.2".to_owned(),
                },
                DoctorMetadataPackage {
                    id: "wasm-bindgen#0.2.100".to_owned(),
                    name: "wasm-bindgen".to_owned(),
                    version: "0.2.100".to_owned(),
                },
                DoctorMetadataPackage {
                    id: "js-sys#0.3.77".to_owned(),
                    name: "js-sys".to_owned(),
                    version: "0.3.77".to_owned(),
                },
            ],
            resolve: Some(DoctorMetadataResolve {
                nodes: vec![
                    DoctorMetadataNode {
                        id: "uuid#1.16.0".to_owned(),
                        dependencies: vec!["js-sys#0.3.77".to_owned()],
                        features: vec!["v4".to_owned(), "js".to_owned()],
                    },
                    DoctorMetadataNode {
                        id: "chrono#0.4.40".to_owned(),
                        dependencies: vec!["wasm-bindgen#0.2.100".to_owned()],
                        features: vec!["wasmbind".to_owned()],
                    },
                    DoctorMetadataNode {
                        id: "getrandom#0.3.2".to_owned(),
                        dependencies: vec!["wasm-bindgen#0.2.100".to_owned()],
                        features: vec!["wasm_js".to_owned()],
                    },
                ],
            }),
        };

        let check = analyze_wasm_interop_metadata(&meta).expect("should detect wasm interop");
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.summary.contains("wasm-bindgen"), "{}", check.summary);
        assert!(check.summary.contains("js-sys"), "{}", check.summary);
        let fix = check.fix.as_deref().unwrap();
        assert!(fix.contains("rng-getrandom"), "{fix}");
        assert!(fix.contains("features = [\"clock\", \"std\"]"), "{fix}");
        assert!(fix.contains("getrandom_backend=\"custom\""), "{fix}");

        // Clean metadata returns None.
        let clean = DoctorCargoMetadata {
            packages: vec![DoctorMetadataPackage {
                id: "app#0.1.0".to_owned(),
                name: "app".to_owned(),
                version: "0.1.0".to_owned(),
            }],
            resolve: Some(DoctorMetadataResolve { nodes: vec![] }),
        };
        assert!(analyze_wasm_interop_metadata(&clean).is_none());

        // Fallback TOML scan detects direct wasm-bindgen / uuid js / chrono wasmbind.
        let toml_hit = detect_wasm_interop_in_toml(
            r#"[dependencies]
uuid = { version = "1", features = ["v4", "js"] }
chrono = { version = "0.4", features = ["wasmbind"] }
web-sys = "0.3"
"#,
        )
        .expect("toml fallback should detect wasm crates/features");
        let toml_fix = toml_hit.fix.as_deref().unwrap();
        assert!(toml_fix.contains("rng-getrandom"), "{toml_fix}");
        assert!(toml_fix.contains("clock"), "{toml_fix}");
        assert!(toml_fix.contains("mires-web"), "{toml_fix}");

        // Emitted JS scan detects __wbindgen_ markers.
        let dir = temp_dir("wasm-js-scan");
        let js_file = dir.join("app.mjs");
        fs::write(
            &js_file,
            "export function f() { return __wbindgen_throw(); }\n",
        )
        .unwrap();
        let js_hit = detect_wasm_interop_in_js(&[js_file]).expect("should flag wasm-bindgen JS");
        assert_eq!(js_hit.status, CheckStatus::Warn);
        let _ = fs::remove_dir_all(&dir);
    }
}
