//! Toolchain, Rust nightly/stable, sysroot cache, and JS runtime environment checks.

use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

use crate::sysroot::{read_pinned_channel, scrub_cargo_env};
use crate::toolchain::{
    current_dylib_filename, current_mires_link_filename, resolve_toolchain_source, ToolchainSource,
    DEFAULT_PINNED_CHANNEL,
};

use super::{CheckStatus, DoctorCheck};

const MIN_RECOMMENDED_NODE_MAJOR: u32 = 20;

pub(super) fn check_toolchain_and_binaries(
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

pub(super) fn check_pinned_nightly(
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

pub(super) fn check_stable_rust(checks: &mut Vec<DoctorCheck>) {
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

pub(super) fn check_sysroot_cache(source: Option<&ToolchainSource>, checks: &mut Vec<DoctorCheck>) {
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

pub(super) fn check_js_runtimes(checks: &mut Vec<DoctorCheck>) {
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

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct InstalledComponents {
    pub(super) rust_src: bool,
    pub(super) rustc_dev: bool,
}

pub(super) fn parse_installed_components(stdout: &str) -> InstalledComponents {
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

pub(super) fn parse_node_major_version(raw: &str) -> Option<u32> {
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
