//! Environment and project diagnostics for `cargo mires doctor`.

mod env_checks;
mod project;
mod wasm_interop;

#[cfg(test)]
mod tests;

use serde::Serialize;

use crate::cli::DoctorCliOptions;
use crate::error::{MiresError, Result};
use crate::toolchain::current_host_triple;

use env_checks::{
    check_js_runtimes, check_pinned_nightly, check_stable_rust, check_sysroot_cache,
    check_toolchain_and_binaries,
};
use project::{check_project_health_with_options, locate_project_manifest, run_project_audit};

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
        check_project_health_with_options(&manifest_path, opts, &mut checks);
    }

    DoctorReport::from_checks(checks)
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
