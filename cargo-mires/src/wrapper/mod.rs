//! `RUSTC_WRAPPER` engine for intercepting Cargo's `rustc` invocations.
//!
//! When `MIRES_RUSTC_WRAPPER=1` is set in the environment, `cargo-mires` runs as
//! `cargo-mires <rustc_path> <rustc_args...>` and classifies each call into:
//! - Cargo probe invocations (`-vV`, `--version`, `--print=...`),
//! - Host crate compilations (`build.rs`, proc-macros — no matching `--target`),
//! - Target crate compilations (matching `--target`, handled for `check` or `build`).

mod rewrite;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use serde::{Deserialize, Serialize};

use crate::cli::{CfgSpec, PanicMode, Sha256Hex};
use crate::error::{MiresError, Result};
use crate::sysroot::TargetSpec;
use crate::util::{generate_env_digest_salt, hash_env_entry};

use rewrite::{predict_dep_info_path, rewrite_args};

pub const ENV_WRAPPER_ACTIVE: &str = "MIRES_RUSTC_WRAPPER";
pub const ENV_WRAPPER_CONFIG: &str = "MIRES_WRAPPER_CONFIG";
pub const ENV_LEAF_PLAN_OUT: &str = "MIRES_LEAF_PLAN_OUT";
pub const ENV_LINK_WRAPPER: &str = "MIRES_LINK_WRAPPER";
pub const ENV_REAL_JSC_LINK: &str = "MIRES_REAL_JSC_LINK";
pub const ENV_TEST_CRATE_NAME: &str = "MIRES_TEST_CRATE_NAME";
pub const ENV_RUSTC_THREADS: &str = "MIRES_RUSTC_THREADS";

/// Raw program-crate `rustc` invocation captured by `wrapper::run()` on a successful build,
/// consumed by `build_cmd::leaf_replay` to persist a fail-closed `LeafCompilePlan`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub(crate) struct WrapperLeafCapture {
    pub(crate) rustc_bin: PathBuf,
    pub(crate) cwd: PathBuf,
    pub(crate) argv: Vec<String>,
    pub(crate) env: BTreeMap<String, String>,
    /// Keys in `env` that were injected or modified by Cargo relative to the parent `cargo-mires`
    /// environment (for example `[env]` entries in `.cargo/config.toml`).
    #[serde(default)]
    pub(crate) cargo_injected_keys: Vec<String>,
    pub(crate) raw_output_path: PathBuf,
    pub(crate) cargo_expected_path: PathBuf,
    pub(crate) dep_info_path: Option<PathBuf>,
}

/// Salted digest snapshot of the parent `cargo-mires` process environment passed into
/// [`WrapperConfig`] so the wrapper can detect variables injected or overridden by Cargo
/// (such as `[env]` in `.cargo/config.toml`) without serializing plaintext outer env values.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ParentEnvSnapshot {
    pub salt: String,
    pub entry_digests: Vec<String>,
}

impl ParentEnvSnapshot {
    /// Snapshot the current process environment overlaid with `cmd`'s explicit env mutations
    /// using a fresh per-build salt.
    #[must_use]
    pub fn capture_for_command(cmd: &Command) -> Self {
        let mut effective: BTreeMap<OsString, OsString> = env::vars_os().collect();
        for (raw_k, raw_v) in cmd.get_envs() {
            #[cfg(windows)]
            {
                let matching: Vec<OsString> = effective
                    .keys()
                    .filter(|existing| existing.eq_ignore_ascii_case(raw_k))
                    .cloned()
                    .collect();
                for old in matching {
                    effective.remove(&old);
                }
            }
            match raw_v {
                Some(v) => {
                    effective.insert(raw_k.to_os_string(), v.to_os_string());
                }
                None => {
                    effective.remove(raw_k);
                }
            }
        }
        Self::from_os_vars(generate_env_digest_salt(), effective)
    }

    /// Construct a salted digest snapshot from an explicit salt and `(key, value)` iterator.
    #[must_use]
    pub fn from_os_vars<I>(salt: String, vars: I) -> Self
    where
        I: IntoIterator<Item = (OsString, OsString)>,
    {
        let mut entry_digests: Vec<String> = vars
            .into_iter()
            .map(|(k, v)| hash_env_entry(&salt, &k, &v))
            .collect();
        entry_digests.sort();
        entry_digests.dedup();
        Self {
            salt,
            entry_digests,
        }
    }

    /// Returns `true` when `(key, value)` matches an entry in the parent snapshot.
    #[must_use]
    pub fn contains_os(&self, key: &OsStr, value: &OsStr) -> bool {
        let digest = hash_env_entry(&self.salt, key, value);
        self.entry_digests.binary_search(&digest).is_ok()
    }
}

/// Captured build-time and Cargo-injected environment variables for direct `rustc` leaf replay.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CapturedRustcEnv {
    pub(crate) env: BTreeMap<String, String>,
    pub(crate) cargo_injected_keys: Vec<String>,
}

/// Sibling marker created if more than one program target invocation occurs in a single build
/// (or if a program target output path cannot be predicted), telling `leaf_replay` to refuse
/// recording a leaf plan.
pub(crate) fn leaf_capture_multi_marker(capture_path: &Path) -> PathBuf {
    crate::util::append_ext(capture_path, ".multi")
}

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
    pub mires_link: PathBuf,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_env: Option<ParentEnvSnapshot>,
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
    /// Invoke `mires-link` directly via `MIRES_LINK_BIN`.
    Direct { mires_link: PathBuf },
    /// Route `MIRES_LINK_BIN` through `cargo-mires`'s link-wrapper to append `--test-main`.
    TestWrapper {
        real_mires_link: PathBuf,
        crate_name: Option<String>,
    },
}

/// Result of rewriting Cargo's `rustc` argument list.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RewrittenAction {
    /// Pass through without backend codegen or `MIRES_LINK_BIN` (host crates, probes, `check`).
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

    let leaf_plan_out = env::var_os(ENV_LEAF_PLAN_OUT)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);

    let mut cmd = Command::new(&rustc_exe);
    cmd.args(rewritten.args());
    cmd.env_remove(ENV_WRAPPER_ACTIVE)
        .env_remove(ENV_WRAPPER_CONFIG)
        .env_remove(ENV_LEAF_PLAN_OUT);
    if let RewrittenAction::Codegen { link, .. } = &rewritten {
        match link {
            LinkMode::Direct { mires_link } => {
                cmd.env("MIRES_LINK_BIN", mires_link);
            }
            LinkMode::TestWrapper {
                real_mires_link,
                crate_name,
            } => match env::current_exe() {
                Ok(self_exe) => {
                    cmd.env("MIRES_LINK_BIN", &self_exe)
                        .env(ENV_LINK_WRAPPER, "1")
                        .env(ENV_REAL_JSC_LINK, real_mires_link);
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

    let needs_post_work = matches!(
        rewritten,
        RewrittenAction::Codegen {
            kind: InvocationKind::Target { is_program: true },
            ..
        }
    );

    // Replace the wrapper process in-place on Unix whenever no post-rustc bridging or leaf-plan
    // recording is required (probes, host/proc-macro crates, check mode, and dependency rlibs).
    #[cfg(unix)]
    if !needs_post_work {
        use std::os::unix::process::CommandExt;
        let err = cmd.exec();
        eprintln!(
            "cargo-mires (wrapper): failed to execute `{}`: {err}",
            Path::new(&rustc_exe).display()
        );
        return ExitCode::FAILURE;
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

    if status.success() && needs_post_work {
        if let RewrittenAction::Codegen {
            args: rewritten_args,
            link,
            program_output,
            ..
        } = &rewritten
        {
            let actual_raw = program_output.as_ref().and_then(bridge_program_output);
            if let WrapperMode::Build { record_file, .. } = &cfg.mode {
                if let (Some(record_file), Some(raw_path)) = (record_file, actual_raw.as_ref()) {
                    if fs::write(record_file, raw_path.to_string_lossy().as_bytes()).is_err() {
                        // Best-effort sidecar path hint; publisher falls back to artifact scan.
                    }
                }
                if let Some(plan_out) = leaf_plan_out.as_deref() {
                    if let (LinkMode::Direct { mires_link }, Some(paths), Some(raw_path), Ok(cwd)) = (
                        link,
                        program_output.as_ref(),
                        actual_raw,
                        env::current_dir(),
                    ) {
                        if let Some(captured_env) =
                            collect_captured_rustc_env(mires_link, cfg.parent_env.as_ref())
                        {
                            let capture = WrapperLeafCapture {
                                rustc_bin: PathBuf::from(&rustc_exe),
                                cwd,
                                argv: rewritten_args.clone(),
                                env: captured_env.env,
                                cargo_injected_keys: captured_env.cargo_injected_keys,
                                raw_output_path: raw_path,
                                cargo_expected_path: paths.cargo_expected.clone(),
                                dep_info_path: predict_dep_info_path(rewritten_args, paths),
                            };
                            write_wrapper_leaf_capture(plan_out, &capture);
                        } else {
                            mark_multi_program_invocation(plan_out);
                        }
                    } else {
                        mark_multi_program_invocation(plan_out);
                    }
                }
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
            if codegen.backend.as_os_str().is_empty() || codegen.mires_link.as_os_str().is_empty() {
                return Err(MiresError::Config(format!(
                    "`{ENV_WRAPPER_CONFIG}` requires non-empty `backend` and `mires_link` for `{}` mode",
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

/// Entry point when `rustc_codegen_mires` invokes us as `MIRES_LINK_BIN` for a test binary.
///
/// Forwards all linker arguments directly to the real `mires-link` and appends
/// `--test-main <crate_name>` when `MIRES_TEST_CRATE_NAME` is set so `mires-link` natively
/// discovers, roots, and exports `main()` on the emitted ESM module.
pub fn run_link_wrapper() -> ExitCode {
    let args: Vec<String> = env::args_os()
        .skip(1)
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    let Ok(real_mires_link) = env::var(ENV_REAL_JSC_LINK) else {
        eprintln!("cargo-mires (link-wrapper): missing `{ENV_REAL_JSC_LINK}`");
        return ExitCode::from(2);
    };

    let crate_name = env::var(ENV_TEST_CRATE_NAME).ok();
    let forwarded = build_link_wrapper_args(&args, crate_name.as_deref());

    let mut cmd = Command::new(&real_mires_link);
    cmd.args(&forwarded)
        .env_remove(ENV_LINK_WRAPPER)
        .env_remove(ENV_WRAPPER_ACTIVE)
        .env_remove(ENV_WRAPPER_CONFIG)
        .env_remove(ENV_TEST_CRATE_NAME);
    let status = match cmd.status() {
        Ok(status) => status,
        Err(err) => {
            eprintln!("cargo-mires (link-wrapper): failed to execute `{real_mires_link}`: {err}");
            return ExitCode::FAILURE;
        }
    };

    match status.code() {
        Some(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
        None => ExitCode::FAILURE,
    }
}

/// Build the argument vector forwarded to the real `mires-link` binary for test targets.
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

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len()
        && s.is_char_boundary(prefix.len())
        && s[..prefix.len()].eq_ignore_ascii_case(prefix)
}

/// Returns `true` for Cargo credential, registry token, HTTP proxy, or network configuration
/// variables that may carry secrets and must never be persisted in leaf cache artifacts.
pub(crate) fn is_secret_cargo_env_key(key: &str) -> bool {
    key.eq_ignore_ascii_case("CARGO_REGISTRY_TOKEN")
        || key.eq_ignore_ascii_case("CARGO_TOKEN")
        || starts_with_ignore_ascii_case(key, "CARGO_REGISTRY_")
        || starts_with_ignore_ascii_case(key, "CARGO_REGISTRIES_")
        || starts_with_ignore_ascii_case(key, "CARGO_HTTP_")
        || starts_with_ignore_ascii_case(key, "CARGO_NET_")
        || starts_with_ignore_ascii_case(key, "CARGO_CREDENTIAL_")
}

fn is_excluded_control_env_key(key: &str) -> bool {
    matches!(
        key,
        "CARGO_MAKEFLAGS"
            | "RUSTC_WRAPPER"
            | "RUSTC_WORKSPACE_WRAPPER"
            | ENV_WRAPPER_ACTIVE
            | ENV_WRAPPER_CONFIG
            | ENV_LEAF_PLAN_OUT
            | ENV_LINK_WRAPPER
            | ENV_REAL_JSC_LINK
            | ENV_TEST_CRATE_NAME
            | "MIRES_LINK_BIN"
            | "MIRES_LEAF_FASTPATH"
            | "MIRES_NO_LEAF_FASTPATH"
    ) || key == crate::daemon_client::ENV_DAEMON_SOCK
}

/// Strict non-secret allowlist of Cargo, `rustc`, and Mires build-time environment variables
/// actually read by `rustc`, macros, the backend, or `mires-link`.
fn is_allowed_rustc_build_env_key(key: &str) -> bool {
    if is_excluded_control_env_key(key) || is_secret_cargo_env_key(key) {
        return false;
    }
    matches!(
        key,
        "CARGO"
            | "OUT_DIR"
            | "CARGO_CRATE_NAME"
            | "CARGO_BIN_NAME"
            | "CARGO_MANIFEST_DIR"
            | "CARGO_MANIFEST_PATH"
            | "CARGO_MANIFEST_LINKS"
            | "CARGO_PRIMARY_PACKAGE"
            | "CARGO_TARGET_TMPDIR"
            | "CARGO_RUSTC_CURRENT_DIR"
    ) || key.starts_with("CARGO_PKG_")
        || key.starts_with("CARGO_BIN_EXE_")
        || key.starts_with("CARGO_FEATURE_")
        || key.starts_with("CARGO_CFG_")
        || key.starts_with("CARGO_CDYLIB_FILE_")
        || key.starts_with("CARGO_STATICLIB_FILE_")
        || key.starts_with("RUSTC_")
        || key.starts_with("MIRES_")
}

/// Process/loader/toolchain variables that Cargo, rustup, or the OS mutate automatically when
/// spawning child processes rather than coming from `.cargo/config.toml` `[env]`.
fn is_excluded_injected_runtime_env_key(key: &str) -> bool {
    key.eq_ignore_ascii_case("PATH")
        || matches!(
            key,
            "LD_LIBRARY_PATH"
                | "DYLD_LIBRARY_PATH"
                | "DYLD_FALLBACK_LIBRARY_PATH"
                | "DYLD_FRAMEWORK_PATH"
                | "DYLD_FALLBACK_FRAMEWORK_PATH"
                | "LIBPATH"
                | "PWD"
                | "OLDPWD"
                | "SHLVL"
                | "_"
                | "RUSTUP_TOOLCHAIN"
                | "RUSTUP_HOME"
                | "RUSTC"
                | "CARGO_HOME"
                | "CARGO_INCREMENTAL"
                | "CARGO_TARGET_DIR"
                | "CARGO_BUILD_TARGET_DIR"
        )
        || (key.starts_with("CARGO_TARGET_") && key.ends_with("_RUSTFLAGS"))
}

fn collect_captured_rustc_env(
    mires_link: &Path,
    parent_env: Option<&ParentEnvSnapshot>,
) -> Option<CapturedRustcEnv> {
    collect_captured_rustc_env_from(mires_link, parent_env, env::vars_os())
}

pub(crate) fn collect_captured_rustc_env_from<I>(
    mires_link: &Path,
    parent_env: Option<&ParentEnvSnapshot>,
    vars: I,
) -> Option<CapturedRustcEnv>
where
    I: IntoIterator<Item = (OsString, OsString)>,
{
    let mut captured = BTreeMap::new();
    let mut cargo_injected_keys = Vec::new();
    for (raw_k, raw_v) in vars {
        let key_str = raw_k.to_str();
        if let Some(k) = key_str {
            if is_excluded_control_env_key(k) || is_secret_cargo_env_key(k) {
                continue;
            }
            if is_allowed_rustc_build_env_key(k) {
                let v = raw_v.to_str()?;
                captured.insert(k.to_owned(), v.to_owned());
                continue;
            }
            if is_excluded_injected_runtime_env_key(k) {
                continue;
            }
        }

        let was_injected_by_cargo =
            parent_env.is_some_and(|snap| !snap.contains_os(&raw_k, &raw_v));
        if was_injected_by_cargo {
            // Cargo injected or overrode this variable (for example `.cargo/config.toml` `[env]`).
            // Fail closed if either key or value is non-UTF-8 so replay never drops or corrupts it.
            let k = key_str?;
            let v = raw_v.to_str()?;
            captured.insert(k.to_owned(), v.to_owned());
            cargo_injected_keys.push(k.to_owned());
        }
    }
    cargo_injected_keys.sort();
    cargo_injected_keys.dedup();
    captured.insert("MIRES_LINK_BIN".to_owned(), mires_link.to_str()?.to_owned());
    Some(CapturedRustcEnv {
        env: captured,
        cargo_injected_keys,
    })
}

fn mark_multi_program_invocation(capture_path: &Path) {
    let marker = leaf_capture_multi_marker(capture_path);
    if fs::write(&marker, b"1").is_err() {
        // Best-effort marker; missing capture file also causes fail-closed refusal.
    }
}

pub(crate) fn write_wrapper_leaf_capture(capture_path: &Path, capture: &WrapperLeafCapture) {
    let Ok(bytes) = serde_json::to_vec(capture) else {
        mark_multi_program_invocation(capture_path);
        return;
    };
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(capture_path)
    {
        Ok(mut file) => {
            if file.write_all(&bytes).is_err() || file.flush().is_err() {
                drop(file);
                if fs::remove_file(capture_path).is_err() {
                    // Best-effort cleanup of partial capture file.
                }
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            mark_multi_program_invocation(capture_path);
        }
        Err(_) => {}
    }
}

/// Bridge `backend/src/link.rs`'s `outputs.path(OutputType::Exe)` (no `.wasm` suffix)
/// to Cargo's expected `<name>.wasm` filename when Cargo invoked `rustc --out-dir`.
///
/// Prefers an O(1) `fs::hard_link` and falls back cleanly to `fs::copy` across filesystems or
/// platforms that disallow hard-linking.
pub(crate) fn bridge_program_output(paths: &ProgramOutputPaths) -> Option<PathBuf> {
    if paths.raw_output != paths.cargo_expected && paths.raw_output.is_file() {
        if let Err(err) = fs::remove_file(&paths.cargo_expected) {
            if err.kind() != std::io::ErrorKind::NotFound {
                // Best-effort unlink before hard-linking; fallback copy handles overwrites.
            }
        }
        if fs::hard_link(&paths.raw_output, &paths.cargo_expected).is_err()
            && fs::copy(&paths.raw_output, &paths.cargo_expected).is_err()
        {
            // Best-effort bridge to Cargo's expected `.wasm` filename.
        }
        return Some(paths.raw_output.clone());
    }
    if paths.cargo_expected.is_file() {
        return Some(paths.cargo_expected.clone());
    }
    None
}
