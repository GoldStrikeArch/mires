//! `RUSTC_WRAPPER` engine for intercepting Cargo's `rustc` invocations.
//!
//! When `MIRES_RUSTC_WRAPPER=1` is set in the environment, `cargo-mires` runs as
//! `cargo-mires <rustc_path> <rustc_args...>` and classifies each call into:
//! - Cargo probe invocations (`-vV`, `--version`, `--print=...`),
//! - Host crate compilations (`build.rs`, proc-macros — no matching `--target`),
//! - Target crate compilations (matching `--target`, handled for `check` or `build`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use serde::{Deserialize, Serialize};

use crate::cli::{CfgSpec, PanicMode, Sha256Hex};
use crate::error::{MiresError, Result};
use crate::sysroot::TargetSpec;

pub const ENV_WRAPPER_ACTIVE: &str = "MIRES_RUSTC_WRAPPER";
pub const ENV_WRAPPER_CONFIG: &str = "MIRES_WRAPPER_CONFIG";
pub const ENV_LINK_WRAPPER: &str = "MIRES_LINK_WRAPPER";
pub const ENV_REAL_JSC_LINK: &str = "MIRES_REAL_JSC_LINK";
pub const ENV_TEST_CRATE_NAME: &str = "MIRES_TEST_CRATE_NAME";

/// Placeholder `js-root` resolved natively by `jsc-link --manifest <path> --test-main <crate>`
/// to the test binary's `main` JS symbol.
const TEST_MAIN_ROOT_SENTINEL: &str = "__MIRES_TEST_MAIN__";

/// Conflicting `-C <opt>` keys stripped from Cargo's arguments before injecting Mires flags.
const CONFLICTING_CODEGEN_KEYS: [&str; 6] = [
    "codegen-units",
    "debuginfo",
    "panic",
    "overflow-checks",
    "debug-assertions",
    "lto",
];

const fn default_codegen_units() -> u32 {
    1
}

/// Codegen and linking configuration active only in [`WrapperMode::Build`] and [`WrapperMode::Test`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CodegenConfig {
    pub backend: PathBuf,
    pub producer: Sha256Hex,
    #[serde(default)]
    pub overflow_checks: bool,
    #[serde(default)]
    pub debug_assertions: bool,
    #[serde(default = "default_codegen_units")]
    pub codegen_units: u32,
    #[serde(default)]
    pub emit_args: Vec<String>,
    #[serde(default)]
    pub link_args: Vec<String>,
    pub jsc_link: PathBuf,
}

/// Wrapper operating mode: `Check` runs typechecking without backend codegen, while `Build` and
/// `Test` carry the required [`CodegenConfig`] by construction.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WrapperMode {
    Check,
    Build {
        codegen: CodegenConfig,
        #[serde(default)]
        record_file: Option<PathBuf>,
    },
    Test {
        codegen: CodegenConfig,
    },
}

impl WrapperMode {
    /// Borrow the codegen/linking config for `Build` and `Test` modes (`None` for `Check`).
    pub const fn codegen(&self) -> Option<&CodegenConfig> {
        match self {
            Self::Check => None,
            Self::Build { codegen, .. } | Self::Test { codegen } => Some(codegen),
        }
    }

    #[cfg(test)]
    fn codegen_mut(&mut self) -> Option<&mut CodegenConfig> {
        match self {
            Self::Check => None,
            Self::Build { codegen, .. } | Self::Test { codegen } => Some(codegen),
        }
    }

    const fn kind_name(&self) -> &'static str {
        match self {
            Self::Check => "check",
            Self::Build { .. } => "build",
            Self::Test { .. } => "test",
        }
    }
}

/// Configuration passed from `cargo-mires` parent process to the wrapper via `MIRES_WRAPPER_CONFIG` JSON.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct WrapperConfig {
    pub mode: WrapperMode,
    pub target: TargetSpec,
    pub sysroot: PathBuf,
    pub panic: PanicMode,
    #[serde(default)]
    pub cfgs: Vec<CfgSpec>,
    #[serde(default)]
    pub verbose: bool,
}

/// High-level classification of a single `rustc` invocation made by Cargo.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InvocationKind {
    Probe {
        target_matches: bool,
        prints_cfg: bool,
    },
    Host,
    Target {
        is_program: bool,
    },
}

/// Predicted raw (`outputs.path(Exe)`) and Cargo-expected (`.wasm`) program output paths.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProgramOutputPaths {
    pub raw_output: PathBuf,
    pub cargo_expected: PathBuf,
}

/// Linker invocation mode for codegen actions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LinkMode {
    /// Invoke `jsc-link` directly via `JSC_LINK_BIN`.
    Direct { jsc_link: PathBuf },
    /// Route `JSC_LINK_BIN` through `cargo-mires`'s link-wrapper to append `--test-main`.
    TestWrapper {
        real_jsc_link: PathBuf,
        crate_name: Option<String>,
    },
}

/// Result of rewriting Cargo's `rustc` argument list.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RewrittenAction {
    /// Pass through without backend codegen or `JSC_LINK_BIN` (host crates, probes, `check`).
    Passthrough {
        kind: InvocationKind,
        args: Vec<String>,
    },
    /// Compile with `rustc_codegen_mires` and the resolved [`LinkMode`].
    Codegen {
        kind: InvocationKind,
        args: Vec<String>,
        link: LinkMode,
        program_output: Option<ProgramOutputPaths>,
    },
}

impl RewrittenAction {
    /// Classification of the intercepted `rustc` invocation.
    #[must_use]
    pub const fn kind(&self) -> InvocationKind {
        match self {
            Self::Passthrough { kind, .. } | Self::Codegen { kind, .. } => *kind,
        }
    }

    /// Rewritten argument list passed to `rustc`.
    #[must_use]
    pub fn args(&self) -> &[String] {
        match self {
            Self::Passthrough { args, .. } | Self::Codegen { args, .. } => args.as_slice(),
        }
    }
}

/// Entry point when invoked by Cargo via `RUSTC_WRAPPER`.
pub fn run() -> ExitCode {
    let mut raw = env::args_os();
    let _wrapper_exe = raw.next();
    let Some(rustc_exe) = raw.next() else {
        eprintln!("cargo-mires (wrapper): missing rustc path argument");
        return ExitCode::from(2);
    };
    let args: Vec<String> = raw.map(|arg| arg.to_string_lossy().into_owned()).collect();

    let cfg = match WrapperConfig::from_env() {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("cargo-mires (wrapper): {err}");
            return ExitCode::from(2);
        }
    };

    let rewritten = rewrite_args(&args, &cfg);

    if cfg.verbose {
        eprintln!(
            "cargo-mires (wrapper) [{:?}]: {} {}",
            rewritten.kind(),
            Path::new(&rustc_exe).display(),
            rewritten.args().join(" ")
        );
    }

    let mut cmd = Command::new(&rustc_exe);
    cmd.args(rewritten.args());
    cmd.env_remove(ENV_WRAPPER_ACTIVE)
        .env_remove(ENV_WRAPPER_CONFIG);
    if let RewrittenAction::Codegen { link, .. } = &rewritten {
        match link {
            LinkMode::Direct { jsc_link } => {
                cmd.env("JSC_LINK_BIN", jsc_link);
            }
            LinkMode::TestWrapper {
                real_jsc_link,
                crate_name,
            } => match env::current_exe() {
                Ok(self_exe) => {
                    cmd.env("JSC_LINK_BIN", &self_exe)
                        .env(ENV_LINK_WRAPPER, "1")
                        .env(ENV_REAL_JSC_LINK, real_jsc_link);
                    if let Some(crate_name) = crate_name {
                        cmd.env(ENV_TEST_CRATE_NAME, crate_name);
                    }
                }
                Err(err) => {
                    eprintln!("cargo-mires (wrapper): failed to locate self exe: {err}");
                    return ExitCode::FAILURE;
                }
            },
        }
    }

    let status = match cmd.status() {
        Ok(status) => status,
        Err(err) => {
            eprintln!(
                "cargo-mires (wrapper): failed to execute `{}`: {err}",
                Path::new(&rustc_exe).display()
            );
            return ExitCode::FAILURE;
        }
    };

    if status.success() {
        if let RewrittenAction::Codegen {
            program_output: Some(paths),
            ..
        } = &rewritten
        {
            let actual_raw = bridge_program_output(paths);
            if let (
                WrapperMode::Build {
                    record_file: Some(record_file),
                    ..
                },
                Some(raw_path),
            ) = (&cfg.mode, actual_raw)
            {
                let _ = fs::write(record_file, raw_path.to_string_lossy().as_bytes());
            }
        }
    }

    match status.code() {
        Some(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
        None => ExitCode::FAILURE,
    }
}

impl WrapperConfig {
    /// Serialize this wrapper configuration to a JSON string for `MIRES_WRAPPER_CONFIG`.
    pub fn to_env_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|err| {
            MiresError::Config(format!("failed to serialize `{ENV_WRAPPER_CONFIG}`: {err}"))
        })
    }

    /// Deserialize and validate a `WrapperConfig` from a `MIRES_WRAPPER_CONFIG` JSON string.
    pub fn from_env_json(raw: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(raw).map_err(|err| {
            MiresError::Config(format!("invalid `{ENV_WRAPPER_CONFIG}` JSON: {err}"))
        })?;
        if !cfg.target.is_valid() || cfg.sysroot.as_os_str().is_empty() {
            return Err(MiresError::Config(format!(
                "`{ENV_WRAPPER_CONFIG}` requires non-empty `target` and `sysroot`"
            )));
        }
        if let Some(codegen) = cfg.mode.codegen() {
            if codegen.backend.as_os_str().is_empty() || codegen.jsc_link.as_os_str().is_empty() {
                return Err(MiresError::Config(format!(
                    "`{ENV_WRAPPER_CONFIG}` requires non-empty `backend` and `jsc_link` for `{}` mode",
                    cfg.mode.kind_name()
                )));
            }
        }
        Ok(cfg)
    }

    /// Load `WrapperConfig` from the `MIRES_WRAPPER_CONFIG` environment variable.
    fn from_env() -> Result<Self> {
        let raw = env::var(ENV_WRAPPER_CONFIG).map_err(|_| {
            MiresError::Config(format!(
                "missing environment variable `{ENV_WRAPPER_CONFIG}`"
            ))
        })?;
        Self::from_env_json(&raw)
    }
}

/// Classify a `rustc` invocation as a Cargo probe, host crate build, or target crate build.
pub fn classify_invocation(args: &[String], cfg: &WrapperConfig) -> InvocationKind {
    let target_matches =
        extract_target(args).is_some_and(|target| cfg.target.matches_target_arg(target));

    let (is_probe, prints_cfg) = inspect_probe_flags(args);
    if is_probe {
        return InvocationKind::Probe {
            target_matches,
            prints_cfg,
        };
    }

    if !target_matches {
        return InvocationKind::Host;
    }

    let is_program = is_program_crate(args);
    InvocationKind::Target { is_program }
}

/// Rewrite Cargo's `rustc` argument list according to the wrapper rules.
pub fn rewrite_args(args: &[String], cfg: &WrapperConfig) -> RewrittenAction {
    let kind = classify_invocation(args, cfg);
    match kind {
        InvocationKind::Host => RewrittenAction::Passthrough {
            kind,
            args: args.to_vec(),
        },
        InvocationKind::Probe {
            target_matches,
            prints_cfg,
        } => {
            let mut out = args.to_vec();
            if target_matches {
                if cfg.target.is_json() && !has_unstable_options(&out) {
                    out.push("-Zunstable-options".to_owned());
                }
                if prints_cfg {
                    if !has_cfg(&out, "mires") {
                        out.push("--cfg".to_owned());
                        out.push("mires".to_owned());
                    }
                    for spec in &cfg.cfgs {
                        let rendered = spec.to_string();
                        if !has_cfg(&out, &rendered) {
                            out.push("--cfg".to_owned());
                            out.push(rendered);
                        }
                    }
                }
            }
            RewrittenAction::Passthrough { kind, args: out }
        }
        InvocationKind::Target { is_program } => match &cfg.mode {
            WrapperMode::Check => rewrite_check_target(args, cfg, kind),
            WrapperMode::Build { codegen, .. } => {
                rewrite_build_target(args, cfg, codegen, kind, is_program, false)
            }
            WrapperMode::Test { codegen } => {
                rewrite_build_target(args, cfg, codegen, kind, is_program, true)
            }
        },
    }
}

fn rewrite_check_target(
    args: &[String],
    cfg: &WrapperConfig,
    kind: InvocationKind,
) -> RewrittenAction {
    let mut out = filter_args(args, &["panic"]);
    if cfg.target.is_json() && !has_unstable_options(&out) {
        out.push("-Zunstable-options".to_owned());
    }
    out.push(format!("--sysroot={}", cfg.sysroot.display()));
    out.push(format!("-Cpanic={}", cfg.panic.as_str()));
    inject_cfgs(&mut out, &cfg.cfgs);
    sanitize_getrandom_wasm_js_feature(&mut out);
    RewrittenAction::Passthrough { kind, args: out }
}

fn rewrite_build_target(
    args: &[String],
    cfg: &WrapperConfig,
    codegen: &CodegenConfig,
    kind: InvocationKind,
    is_program: bool,
    is_test_mode: bool,
) -> RewrittenAction {
    let program_output = if is_program {
        predict_program_output(args)
    } else {
        None
    };

    let mut out = filter_args(args, &CONFLICTING_CODEGEN_KEYS);
    if cfg.target.is_json() && !has_unstable_options(&out) {
        out.push("-Zunstable-options".to_owned());
    }
    out.push(format!("-Zcodegen-backend={}", codegen.backend.display()));
    out.push(format!("--sysroot={}", cfg.sysroot.display()));
    out.push(format!("-Ccodegen-units={}", codegen.codegen_units.max(1)));
    out.push(format!("-Cpanic={}", cfg.panic.as_str()));
    out.push(format!(
        "-Coverflow-checks={}",
        if codegen.overflow_checks { "on" } else { "off" }
    ));
    out.push(format!(
        "-Cdebug-assertions={}",
        if codegen.debug_assertions {
            "on"
        } else {
            "off"
        }
    ));
    out.push("-Cdebuginfo=0".to_owned());

    inject_cfgs(&mut out, &cfg.cfgs);
    sanitize_getrandom_wasm_js_feature(&mut out);

    out.push(format!("-Cllvm-args=js-producer={}", codegen.producer));
    for emit_arg in &codegen.emit_args {
        out.push(format!("-Cllvm-args={emit_arg}"));
    }
    let is_test_harness = is_test_mode && has_test_flag(args);
    if is_program {
        for link_arg in &codegen.link_args {
            out.push(format!("-Cllvm-args={link_arg}"));
        }
        if is_test_harness {
            out.push(format!("-Cllvm-args=js-root={TEST_MAIN_ROOT_SENTINEL}"));
        }
    }

    let link = if is_test_harness {
        LinkMode::TestWrapper {
            real_jsc_link: codegen.jsc_link.clone(),
            crate_name: extract_crate_name(args).map(str::to_owned),
        }
    } else {
        LinkMode::Direct {
            jsc_link: codegen.jsc_link.clone(),
        }
    };

    RewrittenAction::Codegen {
        kind,
        args: out,
        link,
        program_output,
    }
}

fn extract_target(args: &[String]) -> Option<&str> {
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if let Some(value) = arg.strip_prefix("--target=") {
            return Some(value);
        }
        if arg == "--target" {
            return args.get(index + 1).map(String::as_str);
        }
        index += 1;
    }
    None
}

fn inspect_probe_flags(args: &[String]) -> (bool, bool) {
    let mut is_probe = false;
    let mut prints_cfg = false;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if matches!(arg, "-vV" | "--version") {
            is_probe = true;
        } else if let Some(what) = arg.strip_prefix("--print=") {
            is_probe = true;
            if what == "cfg" {
                prints_cfg = true;
            }
        } else if arg == "--print" {
            is_probe = true;
            if args.get(index + 1).map(String::as_str) == Some("cfg") {
                prints_cfg = true;
            }
            index += 1;
        }
        index += 1;
    }
    (is_probe, prints_cfg)
}

fn has_test_flag(args: &[String]) -> bool {
    args.iter().any(|arg| arg == "--test")
}

fn is_program_crate(args: &[String]) -> bool {
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "--test" {
            return true;
        }
        let kind = if let Some(value) = arg.strip_prefix("--crate-type=") {
            Some(value)
        } else if arg == "--crate-type" {
            index += 1;
            args.get(index).map(String::as_str)
        } else {
            None
        };
        if let Some(kinds) = kind {
            for item in kinds.split(',') {
                if matches!(item, "cdylib" | "bin" | "dylib") {
                    return true;
                }
            }
        }
        index += 1;
    }
    false
}

fn extract_crate_name(args: &[String]) -> Option<&str> {
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if let Some(name) = arg.strip_prefix("--crate-name=") {
            return Some(name);
        }
        if arg == "--crate-name" {
            return args.get(index + 1).map(String::as_str);
        }
        index += 1;
    }
    None
}

/// Entry point when `rustc_codegen_mires` invokes us as `JSC_LINK_BIN` for a test binary.
///
/// Forwards all linker arguments directly to the real `jsc-link` and appends
/// `--test-main <crate_name>` when `MIRES_TEST_CRATE_NAME` is set so `jsc-link` natively
/// discovers, roots, and exports `main()` on the emitted ESM module.
pub fn run_link_wrapper() -> ExitCode {
    let args: Vec<String> = env::args_os()
        .skip(1)
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    let Ok(real_jsc_link) = env::var(ENV_REAL_JSC_LINK) else {
        eprintln!("cargo-mires (link-wrapper): missing `{ENV_REAL_JSC_LINK}`");
        return ExitCode::from(2);
    };

    let crate_name = env::var(ENV_TEST_CRATE_NAME).ok();
    let forwarded = build_link_wrapper_args(&args, crate_name.as_deref());

    let mut cmd = Command::new(&real_jsc_link);
    cmd.args(&forwarded)
        .env_remove(ENV_LINK_WRAPPER)
        .env_remove(ENV_WRAPPER_ACTIVE)
        .env_remove(ENV_WRAPPER_CONFIG)
        .env_remove(ENV_TEST_CRATE_NAME);
    let status = match cmd.status() {
        Ok(status) => status,
        Err(err) => {
            eprintln!("cargo-mires (link-wrapper): failed to execute `{real_jsc_link}`: {err}");
            return ExitCode::FAILURE;
        }
    };

    match status.code() {
        Some(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
        None => ExitCode::FAILURE,
    }
}

/// Build the argument vector forwarded to the real `jsc-link` binary for test targets.
pub fn build_link_wrapper_args(args: &[String], test_crate_name: Option<&str>) -> Vec<String> {
    let mut forwarded = args.to_vec();
    if let Some(crate_name) = test_crate_name.filter(|name| !name.is_empty()) {
        if !forwarded
            .iter()
            .any(|arg| arg == "--test-main" || arg.starts_with("--test-main="))
        {
            forwarded.push("--test-main".to_owned());
            forwarded.push(crate_name.to_owned());
        }
    }
    forwarded
}

/// Remove conflicting `-C` flags (both `-Ckey=val` and `-C key=val`) and synthetic
/// Cargo fingerprint cfgs (`mires_build_fp=...`, `mires_link_fp=...`).
fn filter_args(args: &[String], blocked_cg_keys: &[&str]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "-C" {
            if let Some(next) = args.get(index + 1) {
                if is_blocked_cg_value(next, blocked_cg_keys) {
                    index += 2;
                    continue;
                }
            }
        } else if let Some(rest) = arg.strip_prefix("-C") {
            if !rest.is_empty() && is_blocked_cg_value(rest, blocked_cg_keys) {
                index += 1;
                continue;
            }
        } else if arg == "--cfg" {
            if let Some(next) = args.get(index + 1) {
                if is_synthetic_fingerprint_cfg(next) {
                    index += 2;
                    continue;
                }
            }
        } else if let Some(rest) = arg.strip_prefix("--cfg=") {
            if is_synthetic_fingerprint_cfg(rest) {
                index += 1;
                continue;
            }
        }

        out.push(args[index].clone());
        index += 1;
    }
    out
}

fn is_blocked_cg_value(value: &str, blocked_cg_keys: &[&str]) -> bool {
    let key = value.split_once('=').map_or(value, |(k, _)| k);
    blocked_cg_keys.contains(&key)
}

fn is_synthetic_fingerprint_cfg(value: &str) -> bool {
    value.starts_with("mires_build_fp=") || value.starts_with("mires_link_fp=")
}

fn has_unstable_options(args: &[String]) -> bool {
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "-Zunstable-options" {
            return true;
        }
        if arg == "-Z" && args.get(index + 1).map(String::as_str) == Some("unstable-options") {
            return true;
        }
        index += 1;
    }
    false
}

fn inject_cfgs(out: &mut Vec<String>, cfgs: &[CfgSpec]) {
    if !has_cfg(out, "mires") {
        out.push("--cfg".to_owned());
        out.push("mires".to_owned());
    }
    if !has_check_cfg(out, "cfg(mires)") {
        out.push("--check-cfg=cfg(mires)".to_owned());
    }
    for spec in cfgs {
        let rendered = spec.to_string();
        if !has_cfg(out, &rendered) {
            out.push("--cfg".to_owned());
            out.push(rendered);
        }
        let expr = spec.check_cfg_expr();
        if !has_check_cfg(out, &expr) {
            out.push(format!("--check-cfg={expr}"));
        }
    }
}

/// Strip `--cfg feature="wasm_js"` when compiling the `getrandom` crate under
/// `getrandom_backend="custom"`.
///
/// Upstream `getrandom` 0.4.x (`src/error.rs`) gates `Error::WEB_CRYPTO` only on
/// `feature = "wasm_js"` on `wasm32-unknown-unknown`, while defining the constant in
/// `src/backends/wasm_js.rs` (which is skipped when `getrandom_backend="custom"` is active).
/// Crates such as `ahash` 0.8.15 unconditionally enable `getrandom/wasm_js` on `wasm32`, so
/// clearing that feature on `getrandom` itself lets Mires's built-in custom CSPRNG backend
/// compile cleanly without requiring downstream lockfile overrides.
fn sanitize_getrandom_wasm_js_feature(args: &mut Vec<String>) {
    if extract_crate_name(args) != Some("getrandom")
        || !has_cfg(args, crate::build::DEFAULT_GETRANDOM_BACKEND_CFG)
    {
        return;
    }
    const FEATURE_WASM_JS: &str = "feature=\"wasm_js\"";
    let inline = format!("--cfg={FEATURE_WASM_JS}");
    let mut filtered = Vec::with_capacity(args.len());
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == inline {
            index += 1;
            continue;
        }
        if arg == "--cfg" && args.get(index + 1).map(String::as_str) == Some(FEATURE_WASM_JS) {
            index += 2;
            continue;
        }
        filtered.push(std::mem::take(&mut args[index]));
        index += 1;
    }
    *args = filtered;
}

fn has_cfg(args: &[String], spec: &str) -> bool {
    let inline = format!("--cfg={spec}");
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == inline {
            return true;
        }
        if arg == "--cfg" && args.get(index + 1).map(String::as_str) == Some(spec) {
            return true;
        }
        index += 1;
    }
    false
}

fn has_check_cfg(args: &[String], expr: &str) -> bool {
    let inline = format!("--check-cfg={expr}");
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == inline {
            return true;
        }
        if arg == "--check-cfg" && args.get(index + 1).map(String::as_str) == Some(expr) {
            return true;
        }
        index += 1;
    }
    false
}

/// Bridge `backend/src/link.rs`'s `outputs.path(OutputType::Exe)` (no `.wasm` suffix)
/// to Cargo's expected `<name>.wasm` filename when Cargo invoked `rustc --out-dir`.
fn bridge_program_output(paths: &ProgramOutputPaths) -> Option<PathBuf> {
    if paths.raw_output != paths.cargo_expected && paths.raw_output.is_file() {
        let _ = fs::copy(&paths.raw_output, &paths.cargo_expected);
        return Some(paths.raw_output.clone());
    }
    if paths.cargo_expected.is_file() {
        return Some(paths.cargo_expected.clone());
    }
    None
}

/// Predict the exact output paths rustc/jsc-link writes and Cargo expects for a program crate.
fn predict_program_output(args: &[String]) -> Option<ProgramOutputPaths> {
    let mut out_dir: Option<&str> = None;
    let mut crate_name: Option<&str> = None;
    let mut extra_filename: &str = "";

    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "-o" {
            let path = PathBuf::from(args.get(index + 1)?);
            return Some(ProgramOutputPaths {
                raw_output: path.clone(),
                cargo_expected: path,
            });
        }
        if let Some(path) = arg.strip_prefix("-o") {
            if !path.is_empty() {
                let path = PathBuf::from(path);
                return Some(ProgramOutputPaths {
                    raw_output: path.clone(),
                    cargo_expected: path,
                });
            }
        }
        if arg == "--out-dir" {
            out_dir = args.get(index + 1).map(String::as_str);
            index += 2;
            continue;
        }
        if let Some(dir) = arg.strip_prefix("--out-dir=") {
            out_dir = Some(dir);
        } else if arg == "--crate-name" {
            crate_name = args.get(index + 1).map(String::as_str);
            index += 2;
            continue;
        } else if let Some(name) = arg.strip_prefix("--crate-name=") {
            crate_name = Some(name);
        } else if arg == "-C" {
            if let Some(val) = args.get(index + 1) {
                if let Some(ext) = val.strip_prefix("extra-filename=") {
                    extra_filename = ext;
                }
            }
            index += 2;
            continue;
        } else if let Some(ext) = arg.strip_prefix("-Cextra-filename=") {
            extra_filename = ext;
        }
        index += 1;
    }

    let dir = Path::new(out_dir?);
    let name = crate_name?;
    Some(ProgramOutputPaths {
        raw_output: dir.join(format!("{name}{extra_filename}")),
        cargo_expected: dir.join(format!("{name}{extra_filename}.wasm")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_codegen() -> CodegenConfig {
        CodegenConfig {
            backend: PathBuf::from("/mires/target/release/librustc_codegen_mires.dylib"),
            producer: Sha256Hex::parse(&"0123456789abcdef".repeat(4)).unwrap(),
            overflow_checks: false,
            debug_assertions: false,
            codegen_units: 1,
            emit_args: vec![
                "js-profile=release-balanced".to_owned(),
                "js-cleanup=off".to_owned(),
            ],
            link_args: vec![
                "js-modules=esm".to_owned(),
                "js-runtime=inline".to_owned(),
                "js-dts=on".to_owned(),
                "js-source-map=on".to_owned(),
            ],
            jsc_link: PathBuf::from("/mires/target/release/jsc-link"),
        }
    }

    fn sample_config(mode: WrapperMode) -> WrapperConfig {
        WrapperConfig {
            mode,
            target: TargetSpec::Json {
                spec_path: PathBuf::from("/mires/targets/mires32-unwind.json"),
                name: "mires32-unwind".to_owned(),
            },
            sysroot: PathBuf::from("/mires/build/sysroots/abc123"),
            panic: PanicMode::Unwind,
            cfgs: Vec::new(),
            verbose: false,
        }
    }

    fn sample_build_config() -> WrapperConfig {
        sample_config(WrapperMode::Build {
            codegen: sample_codegen(),
            record_file: None,
        })
    }

    fn sample_test_config() -> WrapperConfig {
        sample_config(WrapperMode::Test {
            codegen: sample_codegen(),
        })
    }

    fn strs(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn host_probe_v_version_passes_through_without_backend() {
        let cfg = sample_build_config();
        let args = strs(&["-vV"]);
        let res = rewrite_args(&args, &cfg);
        assert_eq!(
            res,
            RewrittenAction::Passthrough {
                kind: InvocationKind::Probe {
                    target_matches: false,
                    prints_cfg: false
                },
                args,
            }
        );
    }

    #[test]
    fn target_probe_adds_cfg_mires_and_unstable_options_but_no_backend() {
        let cfg = sample_build_config();
        let args = strs(&[
            "-",
            "--crate-name",
            "___",
            "--print=file-names",
            "--target",
            "/mires/targets/mires32-unwind.json",
            "--print=sysroot",
            "--print=cfg",
        ]);
        let res = rewrite_args(&args, &cfg);
        assert!(matches!(
            res,
            RewrittenAction::Passthrough {
                kind: InvocationKind::Probe {
                    target_matches: true,
                    prints_cfg: true
                },
                ..
            }
        ));
        assert!(res.args().contains(&"-Zunstable-options".to_owned()));
        assert!(res.args().windows(2).any(|w| w == ["--cfg", "mires"]));
        assert!(!res
            .args()
            .iter()
            .any(|a| a.starts_with("-Zcodegen-backend=")));
        assert!(!res.args().iter().any(|a| a.starts_with("--sysroot")));
    }

    #[test]
    fn host_crate_and_proc_macro_compile_completely_unmodified() {
        let cfg = sample_build_config();
        let args = strs(&[
            "--crate-name",
            "serde_derive",
            "--crate-type",
            "proc-macro",
            "-C",
            "codegen-units=16",
            "-C",
            "debuginfo=2",
            "src/lib.rs",
        ]);
        let res = rewrite_args(&args, &cfg);
        assert_eq!(
            res,
            RewrittenAction::Passthrough {
                kind: InvocationKind::Host,
                args,
            }
        );
    }

    #[test]
    fn target_rlib_filters_conflicting_codegen_flags_and_omits_link_only_args() {
        let cfg = sample_build_config();
        let args = strs(&[
            "--crate-name",
            "my_dep",
            "--crate-type",
            "rlib",
            "--target",
            "/mires/targets/mires32-unwind.json",
            "-C",
            "codegen-units=16",
            "-Cdebuginfo=2",
            "-C",
            "panic=abort",
            "-Coverflow-checks=on",
            "-C",
            "debug-assertions=on",
            "-Clto=thin",
            "-C",
            "lto",
            "-C",
            "metadata=deadbeef",
            "--cfg",
            "mires_build_fp=\"1234\"",
            "src/lib.rs",
        ]);
        let res = rewrite_args(&args, &cfg);
        let RewrittenAction::Codegen {
            kind,
            args: out_args,
            link,
            program_output,
        } = res
        else {
            panic!("expected Codegen action");
        };
        assert_eq!(kind, InvocationKind::Target { is_program: false });
        assert_eq!(
            link,
            LinkMode::Direct {
                jsc_link: PathBuf::from("/mires/target/release/jsc-link")
            }
        );
        assert_eq!(program_output, None);

        // Conflicting Cargo flags were stripped
        assert!(!out_args.iter().any(|a| a == "codegen-units=16"));
        assert!(!out_args.iter().any(|a| a == "-Cdebuginfo=2"));
        assert!(!out_args.iter().any(|a| a == "panic=abort"));
        assert!(!out_args.iter().any(|a| a == "-Coverflow-checks=on"));
        assert!(!out_args.iter().any(|a| a == "debug-assertions=on"));
        assert!(!out_args.iter().any(|a| a.contains("lto")));
        assert!(!out_args.iter().any(|a| a.starts_with("mires_build_fp=")));

        // Non-conflicting Cargo metadata preserved
        assert!(out_args
            .windows(2)
            .any(|w| w == ["-C", "metadata=deadbeef"]));

        // Required Mires flags injected
        assert!(out_args.contains(
            &"-Zcodegen-backend=/mires/target/release/librustc_codegen_mires.dylib".to_owned()
        ));
        assert!(out_args.contains(&"--sysroot=/mires/build/sysroots/abc123".to_owned()));
        assert!(out_args.contains(&"-Ccodegen-units=1".to_owned()));
        assert!(out_args.contains(&"-Cpanic=unwind".to_owned()));
        assert!(out_args.contains(&"-Coverflow-checks=off".to_owned()));
        assert!(out_args.contains(&"-Cdebug-assertions=off".to_owned()));
        assert!(out_args.contains(&"-Cdebuginfo=0".to_owned()));
        assert!(out_args.contains(&"-Cllvm-args=js-profile=release-balanced".to_owned()));
        assert!(out_args.contains(&"-Cllvm-args=js-cleanup=off".to_owned()));

        // Link-only args NOT passed to rlib
        assert!(!out_args.contains(&"-Cllvm-args=js-modules=esm".to_owned()));
        assert!(!out_args.contains(&"-Cllvm-args=js-runtime=inline".to_owned()));
    }

    #[test]
    fn dev_mode_enables_overflow_checks_and_debug_assertions_while_release_disables_them() {
        let mut dev_cfg = sample_build_config();
        let dev_cg = dev_cfg.mode.codegen_mut().unwrap();
        dev_cg.overflow_checks = true;
        dev_cg.debug_assertions = true;
        let args = strs(&[
            "--crate-name",
            "my_app",
            "--crate-type",
            "cdylib",
            "--target",
            "/mires/targets/mires32-unwind.json",
            "-Coverflow-checks=off",
            "-C",
            "debug-assertions=off",
            "src/lib.rs",
        ]);
        let dev_res = rewrite_args(&args, &dev_cfg);
        assert!(dev_res.args().contains(&"-Coverflow-checks=on".to_owned()));
        assert!(dev_res.args().contains(&"-Cdebug-assertions=on".to_owned()));
        assert!(!dev_res.args().contains(&"-Coverflow-checks=off".to_owned()));
        assert!(!dev_res
            .args()
            .contains(&"-Cdebug-assertions=off".to_owned()));

        let mut rel_cfg = sample_build_config();
        let rel_cg = rel_cfg.mode.codegen_mut().unwrap();
        rel_cg.overflow_checks = false;
        rel_cg.debug_assertions = false;
        let rel_res = rewrite_args(&args, &rel_cfg);
        assert!(rel_res.args().contains(&"-Coverflow-checks=off".to_owned()));
        assert!(rel_res
            .args()
            .contains(&"-Cdebug-assertions=off".to_owned()));
        assert!(!rel_res.args().contains(&"-Coverflow-checks=on".to_owned()));
        assert!(!rel_res.args().contains(&"-Cdebug-assertions=on".to_owned()));
    }

    #[test]
    fn target_cdylib_receives_link_args_and_predicts_output_path() {
        let cfg = sample_build_config();
        let args = strs(&[
            "--crate-name",
            "my_app",
            "--crate-type",
            "cdylib",
            "--target",
            "/mires/targets/mires32-unwind.json",
            "--out-dir",
            "/ws/target/mires32-unwind/release/deps",
            "-C",
            "extra-filename=-99aa",
            "src/lib.rs",
        ]);
        let res = rewrite_args(&args, &cfg);
        let RewrittenAction::Codegen {
            kind,
            args: out_args,
            link,
            program_output,
        } = res
        else {
            panic!("expected Codegen action");
        };
        assert_eq!(kind, InvocationKind::Target { is_program: true });
        assert!(matches!(link, LinkMode::Direct { .. }));
        assert!(out_args.contains(&"-Cllvm-args=js-modules=esm".to_owned()));
        assert!(out_args.contains(&"-Cllvm-args=js-runtime=inline".to_owned()));
        assert!(out_args.contains(&"-Cllvm-args=js-dts=on".to_owned()));
        assert!(out_args.contains(&"-Cllvm-args=js-source-map=on".to_owned()));
        assert_eq!(
            program_output,
            Some(ProgramOutputPaths {
                raw_output: PathBuf::from("/ws/target/mires32-unwind/release/deps/my_app-99aa"),
                cargo_expected: PathBuf::from(
                    "/ws/target/mires32-unwind/release/deps/my_app-99aa.wasm"
                ),
            })
        );
    }

    #[test]
    fn test_mode_marks_dash_dash_test_as_program_and_injects_sentinel_root() {
        let cfg = sample_test_config();
        let args = strs(&[
            "--crate-name",
            "shared",
            "--test",
            "--target",
            "/mires/targets/mires32-unwind.json",
            "--out-dir",
            "/ws/target/mires32-unwind/debug/deps",
            "-C",
            "extra-filename=-1122",
            "src/lib.rs",
        ]);
        let res = rewrite_args(&args, &cfg);
        let RewrittenAction::Codegen {
            kind,
            args: out_args,
            link,
            ..
        } = res
        else {
            panic!("expected Codegen action");
        };
        assert_eq!(kind, InvocationKind::Target { is_program: true });
        assert_eq!(
            link,
            LinkMode::TestWrapper {
                real_jsc_link: PathBuf::from("/mires/target/release/jsc-link"),
                crate_name: Some("shared".to_owned()),
            }
        );
        assert!(out_args.contains(&format!("-Cllvm-args=js-root={TEST_MAIN_ROOT_SENTINEL}")));
    }

    #[test]
    fn link_wrapper_forwards_args_and_appends_test_main_flag() {
        let base = strs(&["--manifest", "/tmp/shared.manifest"]);
        assert_eq!(
            build_link_wrapper_args(&base, Some("shared")),
            strs(&[
                "--manifest",
                "/tmp/shared.manifest",
                "--test-main",
                "shared"
            ])
        );
        assert_eq!(build_link_wrapper_args(&base, None), base);
        assert_eq!(build_link_wrapper_args(&base, Some("")), base);

        let already_split = strs(&[
            "--manifest",
            "/tmp/shared.manifest",
            "--test-main",
            "existing",
        ]);
        assert_eq!(
            build_link_wrapper_args(&already_split, Some("shared")),
            already_split
        );

        let already_inline = strs(&["--manifest", "/tmp/shared.manifest", "--test-main=existing"]);
        assert_eq!(
            build_link_wrapper_args(&already_inline, Some("shared")),
            already_inline
        );
    }

    #[test]
    fn check_mode_omits_codegen_backend_and_keeps_sysroot_and_cfg_mires() {
        let cfg = sample_config(WrapperMode::Check);
        let args = strs(&[
            "--crate-name",
            "my_app",
            "--crate-type",
            "lib",
            "--emit=dep-info,metadata",
            "--target",
            "/mires/targets/mires32-unwind.json",
            "src/lib.rs",
        ]);
        let res = rewrite_args(&args, &cfg);
        assert!(matches!(
            res,
            RewrittenAction::Passthrough {
                kind: InvocationKind::Target { is_program: false },
                ..
            }
        ));
        assert!(!res
            .args()
            .iter()
            .any(|a| a.starts_with("-Zcodegen-backend=")));
        assert!(res
            .args()
            .contains(&"--sysroot=/mires/build/sysroots/abc123".to_owned()));
        assert!(res.args().contains(&"-Cpanic=unwind".to_owned()));
        assert!(res.args().windows(2).any(|w| w == ["--cfg", "mires"]));
        assert!(res.args().contains(&"--check-cfg=cfg(mires)".to_owned()));
    }

    #[test]
    fn custom_cfgs_forward_to_probes_check_and_build_without_duplication() {
        let mut cfg = sample_build_config();
        cfg.cfgs = vec![
            CfgSpec::parse("topcoat_client").unwrap(),
            CfgSpec::parse("mode=\"csr\"").unwrap(),
        ];

        let probe_args = strs(&[
            "-",
            "--target",
            "/mires/targets/mires32-unwind.json",
            "--print=cfg",
        ]);
        let probe_res = rewrite_args(&probe_args, &cfg);
        assert!(probe_res
            .args()
            .windows(2)
            .any(|w| w == ["--cfg", "topcoat_client"]));
        assert!(probe_res
            .args()
            .windows(2)
            .any(|w| w == ["--cfg", "mode=\"csr\""]));

        let target_args = strs(&[
            "--crate-name",
            "app",
            "--crate-type",
            "cdylib",
            "--target",
            "/mires/targets/mires32-unwind.json",
            "--cfg",
            "topcoat_client",
            "--check-cfg=cfg(topcoat_client)",
            "src/lib.rs",
        ]);
        let build_res = rewrite_args(&target_args, &cfg);
        assert_eq!(
            build_res
                .args()
                .windows(2)
                .filter(|w| *w == ["--cfg", "topcoat_client"])
                .count(),
            1
        );
        assert!(build_res
            .args()
            .windows(2)
            .any(|w| w == ["--cfg", "mode=\"csr\""]));
        assert!(build_res
            .args()
            .contains(&"--check-cfg=cfg(mode,values(any()))".to_owned()));

        cfg.mode = WrapperMode::Check;
        let check_res = rewrite_args(&target_args, &cfg);
        assert!(check_res
            .args()
            .windows(2)
            .any(|w| w == ["--cfg", "mode=\"csr\""]));
        assert!(check_res
            .args()
            .contains(&"--check-cfg=cfg(mode,values(any()))".to_owned()));
    }

    #[test]
    fn synthetic_link_and_build_fingerprint_cfgs_are_stripped_in_both_forms() {
        let cfg = sample_build_config();
        let args = strs(&[
            "--crate-name",
            "app",
            "--crate-type",
            "cdylib",
            "--target",
            "/mires/targets/mires32-unwind.json",
            "--cfg",
            "mires_build_fp=\"1111222233334444\"",
            "--cfg=mires_build_fp=\"5555666677778888\"",
            "--cfg",
            "mires_link_fp=\"aaaabbbbccccdddd\"",
            "--cfg=mires_link_fp=\"eeeeffff00001111\"",
            "--cfg",
            "user_feature",
            "src/lib.rs",
        ]);
        let res = rewrite_args(&args, &cfg);
        assert_eq!(res.kind(), InvocationKind::Target { is_program: true });
        assert!(
            !res.args()
                .iter()
                .any(|arg| arg.contains("mires_build_fp") || arg.contains("mires_link_fp")),
            "synthetic fingerprint cfgs must be stripped before invoking rustc: {:?}",
            res.args()
        );
        assert!(res
            .args()
            .windows(2)
            .any(|window| window == ["--cfg", "user_feature"]));
    }

    #[test]
    fn wrapper_config_json_round_trips_special_chars_and_validates_modes() {
        let mut cfg = sample_build_config();
        if let WrapperMode::Build {
            codegen,
            record_file,
        } = &mut cfg.mode
        {
            codegen.overflow_checks = true;
            codegen.debug_assertions = true;
            codegen
                .link_args
                .push("js-workspace-root=/tmp/ws\nline2".to_owned());
            *record_file = Some(PathBuf::from("/tmp/rec file.txt"));
        }
        cfg.sysroot = PathBuf::from("/tmp/path with spaces\nand newline/sysroot");
        cfg.cfgs = vec![
            CfgSpec::parse("client").unwrap(),
            CfgSpec::parse("mode=\"csr\"").unwrap(),
        ];
        cfg.verbose = true;

        let json = cfg.to_env_json().unwrap();
        let parsed = WrapperConfig::from_env_json(&json).unwrap();
        assert_eq!(parsed, cfg);

        // Check mode carries no backend/producer/jsc_link fields at all.
        let check_cfg = WrapperConfig {
            mode: WrapperMode::Check,
            target: TargetSpec::Builtin {
                name: "wasm32-unknown-unknown".to_owned(),
            },
            sysroot: PathBuf::from("/mires/sysroot"),
            panic: PanicMode::Abort,
            cfgs: vec![CfgSpec::parse("foo").unwrap()],
            verbose: false,
        };
        let check_json = check_cfg.to_env_json().unwrap();
        assert_eq!(
            WrapperConfig::from_env_json(&check_json).unwrap(),
            check_cfg
        );

        // Build mode rejects empty backend/jsc_link.
        let invalid_build = WrapperConfig {
            mode: WrapperMode::Build {
                codegen: CodegenConfig {
                    backend: PathBuf::new(),
                    producer: Sha256Hex::parse(&"0".repeat(64)).unwrap(),
                    overflow_checks: false,
                    debug_assertions: false,
                    codegen_units: 1,
                    emit_args: Vec::new(),
                    link_args: Vec::new(),
                    jsc_link: PathBuf::new(),
                },
                record_file: None,
            },
            ..check_cfg
        };
        let bad_json = invalid_build.to_env_json().unwrap();
        assert!(WrapperConfig::from_env_json(&bad_json).is_err());

        // Malformed JSON is rejected cleanly.
        assert!(WrapperConfig::from_env_json("not-json").is_err());
    }

    #[test]
    fn getrandom_wasm_js_feature_stripped_only_under_custom_backend() {
        let mut custom_cfg = sample_build_config();
        custom_cfg.cfgs =
            vec![CfgSpec::parse(crate::build::DEFAULT_GETRANDOM_BACKEND_CFG).unwrap()];

        let gr_args = strs(&[
            "--crate-name",
            "getrandom",
            "--crate-type",
            "lib",
            "--target",
            "/mires/targets/mires32-unwind.json",
            "--cfg",
            "feature=\"wasm_js\"",
            "--cfg=feature=\"std\"",
            "src/lib.rs",
        ]);
        let res = rewrite_args(&gr_args, &custom_cfg);
        assert!(
            !has_cfg(res.args(), "feature=\"wasm_js\""),
            "getrandom wasm_js feature must be stripped when getrandom_backend=\"custom\" is active: {:?}",
            res.args()
        );
        assert!(has_cfg(res.args(), "feature=\"std\""));
        assert!(has_cfg(
            res.args(),
            crate::build::DEFAULT_GETRANDOM_BACKEND_CFG
        ));

        // Explicit user opt-in to getrandom_backend="wasm_js" keeps feature="wasm_js".
        let mut wasm_js_cfg = sample_build_config();
        wasm_js_cfg.cfgs = vec![CfgSpec::parse("getrandom_backend=\"wasm_js\"").unwrap()];
        let res_opt_in = rewrite_args(&gr_args, &wasm_js_cfg);
        assert!(has_cfg(res_opt_in.args(), "feature=\"wasm_js\""));

        // Non-getrandom crates keep their own feature="wasm_js" untouched.
        let other_args = strs(&[
            "--crate-name",
            "ahash",
            "--crate-type",
            "lib",
            "--target",
            "/mires/targets/mires32-unwind.json",
            "--cfg",
            "feature=\"wasm_js\"",
            "src/lib.rs",
        ]);
        let res_other = rewrite_args(&other_args, &custom_cfg);
        assert!(has_cfg(res_other.args(), "feature=\"wasm_js\""));
    }

    #[test]
    fn codegen_units_is_emitted_from_config_and_clamped_to_at_least_one() {
        let args = strs(&[
            "--crate-name",
            "my_app",
            "--crate-type",
            "cdylib",
            "--target",
            "/mires/targets/mires32-unwind.json",
            "-C",
            "codegen-units=256",
            "src/lib.rs",
        ]);

        let mut dev_cfg = sample_build_config();
        dev_cfg.mode.codegen_mut().unwrap().codegen_units = 16;
        let dev_res = rewrite_args(&args, &dev_cfg);
        assert!(dev_res.args().contains(&"-Ccodegen-units=16".to_owned()));
        assert!(!dev_res.args().iter().any(|a| a == "codegen-units=256"));
        assert!(!dev_res.args().contains(&"-Ccodegen-units=1".to_owned()));

        let mut custom_cfg = sample_build_config();
        custom_cfg.mode.codegen_mut().unwrap().codegen_units = 8;
        let custom_res = rewrite_args(&args, &custom_cfg);
        assert!(custom_res.args().contains(&"-Ccodegen-units=8".to_owned()));

        let mut zero_cfg = sample_build_config();
        zero_cfg.mode.codegen_mut().unwrap().codegen_units = 0;
        let zero_res = rewrite_args(&args, &zero_cfg);
        assert!(zero_res.args().contains(&"-Ccodegen-units=1".to_owned()));
        assert!(!zero_res.args().contains(&"-Ccodegen-units=0".to_owned()));
    }

    #[test]
    fn codegen_config_json_defaults_missing_codegen_units_to_one() {
        let mut cfg = sample_build_config();
        cfg.mode.codegen_mut().unwrap().codegen_units = 16;
        let mut value: serde_json::Value = serde_json::to_value(&cfg).unwrap();
        assert_eq!(value["mode"]["build"]["codegen"]["codegen_units"], 16);

        value["mode"]["build"]["codegen"]
            .as_object_mut()
            .unwrap()
            .remove("codegen_units");
        let parsed = WrapperConfig::from_env_json(&value.to_string()).unwrap();
        assert_eq!(parsed.mode.codegen().unwrap().codegen_units, 1);
    }
}
