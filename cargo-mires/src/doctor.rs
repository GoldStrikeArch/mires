//! Environment and project health diagnostics for `cargo mires doctor`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

use crate::cli::DoctorCliOptions;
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

    if let Some(manifest_path) = locate_project_manifest(opts.manifest_path.as_deref()) {
        check_project_health(&manifest_path, &mut checks);
    }

    DoctorReport::from_checks(checks)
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
    let cached_count = count_cached_sysroots(&sysroots_dir);
    let prebuilt_count = match src {
        ToolchainSource::InstalledBundle { manifest, .. } => manifest.prebuilt_sysroots.len(),
        ToolchainSource::SourceCheckout(_) => 0,
    };
    let total = cached_count + prebuilt_count;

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
            fix: Some("cargo mires sysroot --profile release-speed".to_owned()),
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
    if let Some(js_check) = analysis.js_project_check {
        checks.push(js_check);
    }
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
}
