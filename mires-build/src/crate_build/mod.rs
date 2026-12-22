//! High-level `build.rs` builders for compiling full Rust client crates ([`Crate`]) and
//! standalone `.rs` files ([`SingleFile`]) through `cargo-mires`.

use std::{
    env,
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use mires_config::CfgSpec;

use crate::{
    scrub, BuildError, ModuleFormat, PanicFmt, PanicMode, Profile, Result, RuntimeMode,
    AUTO_INSTALL_ENV, TOOLCHAIN_ROOT_ENV,
};

use toolchain::{
    env_var_enabled, locate_cargo_mires, parse_env_bool, resolve_toolchain_root,
    watched_toolchain_binaries, wrapper_contains, wrapper_matches, SkipEnv,
};

/// Typed outcome of a [`Crate`] or [`SingleFile`] build separating real compiled bundles from
/// compilable stub artifacts emitted when skipped or when the Mires toolchain is absent under
/// optional mode.
///
/// ```rust,no_run
/// use mires_build::{BuildOutcome, Crate};
///
/// match Crate::new("../client").optional(true).build_outcome().unwrap() {
///     BuildOutcome::Built(artifacts) => println!("built {}", artifacts.program.display()),
///     BuildOutcome::Stub(stub) => println!("using stub {}", stub.program.display()),
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuildOutcome<A> {
    /// Artifacts produced by a real `cargo-mires` compilation.
    Built(A),
    /// Minimal compilable stub artifacts emitted when builds are skipped (`MIRES_SKIP_BUILD`,
    /// `skip_on_clippy`, `skip_on_rust_analyzer`) or when the Mires toolchain is absent under
    /// `.optional(true)` / `.if_toolchain_available()`.
    Stub(A),
}

impl<A> BuildOutcome<A> {
    /// Returns `true` when this outcome is [`BuildOutcome::Built`].
    #[must_use]
    pub const fn is_built(&self) -> bool {
        matches!(self, Self::Built(_))
    }

    /// Returns `true` when this outcome is [`BuildOutcome::Stub`].
    #[must_use]
    pub const fn is_stub(&self) -> bool {
        matches!(self, Self::Stub(_))
    }

    /// Borrow the underlying artifacts regardless of whether they were built or stubbed.
    #[must_use]
    pub const fn artifacts(&self) -> &A {
        match self {
            Self::Built(artifacts) | Self::Stub(artifacts) => artifacts,
        }
    }

    /// Consume the outcome and return the underlying artifacts regardless of variant.
    #[must_use]
    pub fn into_artifacts(self) -> A {
        match self {
            Self::Built(artifacts) | Self::Stub(artifacts) => artifacts,
        }
    }

    /// Return `Some(artifacts)` for [`BuildOutcome::Built`] and `None` for [`BuildOutcome::Stub`].
    #[must_use]
    pub fn into_built(self) -> Option<A> {
        match self {
            Self::Built(artifacts) => Some(artifacts),
            Self::Stub(_) => None,
        }
    }

    /// Transform the contained artifacts while preserving whether the outcome was `Built` or `Stub`.
    #[must_use]
    pub fn map<B>(self, f: impl FnOnce(A) -> B) -> BuildOutcome<B> {
        match self {
            Self::Built(artifacts) => BuildOutcome::Built(f(artifacts)),
            Self::Stub(artifacts) => BuildOutcome::Stub(f(artifacts)),
        }
    }
}

/// Structured error code emitted on stderr by `cargo-mires` (`error[MIRES_NO_TOOLCHAIN]: ...`)
/// when no local checkout or installed toolchain bundle is available.
pub(super) const NO_TOOLCHAIN_ERROR_CODE: &str = "MIRES_NO_TOOLCHAIN";

/// Context describing an invocation of `cargo-mires` for shared error and optional-stub handling.
pub(super) struct InvocationContext<'a> {
    pub(super) toolchain_root: Option<&'a Path>,
    pub(super) target_label: &'a Path,
    pub(super) error_context: &'a str,
}

/// Result of attempting to locate and run `cargo-mires` under optional-fallback policy.
pub(super) enum CargoMiresRun {
    /// `cargo-mires` succeeded and produced this stdout JSON payload.
    Succeeded(String),
    /// `.optional(true)` recovered from a missing `cargo-mires` binary or uninstalled toolchain.
    Stubbed(&'static str),
}

/// Returns `true` if a `cargo-mires` executable can currently be located via the local checkout,
/// `MIRES_ROOT`, `CARGO_HOME/bin`, or `PATH`.
#[must_use]
pub fn is_toolchain_available() -> bool {
    let root = resolve_toolchain_root(None);
    locate_cargo_mires(root.as_deref()).is_ok()
}

/// Default nested Cargo target directory name placed at the enclosing Cargo
/// target root (`<target_root>/mires-target`, or `<out_dir>/mires-target` when
/// `out_dir` is outside a Cargo `build/<pkg>/out` layout). Keeping the nested
/// Cargo build in its own subdirectory isolates its `.cargo-lock` from the outer
/// Cargo's lock while staying stable across changing `OUT_DIR` hashes.
pub(super) const DEFAULT_TARGET_SUBDIR: &str = "mires-target";

/// Environment variable that skips invoking `cargo-mires` in [`Crate::build`]
/// and emits minimal stub artifacts (including a compilable Rust assets module
/// when [`Crate::emit_rust_module`] is configured) so host `cargo check`,
/// `cargo clippy`, and `rust-analyzer` stay fast.
///
/// Recognized truthy values (case-insensitive): `1`, `true`, `yes`, `on`.
/// Explicit falsy values (`0`, `false`, `no`, `off`) force a full build even
/// when [`Crate::skip_on_clippy`] or [`Crate::skip_on_rust_analyzer`] is enabled.
pub const SKIP_BUILD_ENV: &str = "MIRES_SKIP_BUILD";

/// Returns `true` when the enclosing Cargo build script is running for a Mires JS target build.
///
/// Always emits `cargo::rustc-check-cfg=cfg(mires)` so `#[cfg(mires)]` in the crate produces
/// zero `unexpected_cfgs` warnings. Call this at the top of `build.rs` in single-crate fullstack
/// packages (before [`Crate::current`]) to prevent recursive `cargo-mires` invocations:
///
/// ```rust,no_run
/// if mires_build::is_target_build() {
///     return;
/// }
/// mires_build::Crate::current()
///     .emit_rust_module("client_assets.rs")
///     .build()
///     .unwrap();
/// ```
#[must_use]
pub fn is_target_build() -> bool {
    println!("cargo::rustc-check-cfg=cfg(mires)");
    is_target_build_from(env::var_os("CARGO_CFG_MIRES").as_deref())
}

pub(super) fn is_target_build_from(cargo_cfg_mires: Option<&OsStr>) -> bool {
    cargo_cfg_mires.is_some()
}

/// Select a Mires [`Profile`] from Cargo's `PROFILE` build-script environment variable.
///
/// Maps `"release"` to [`Profile::ReleaseSpeed`] and any other value (including unset)
/// to [`Profile::Dev`].
#[must_use]
pub fn profile_from_cargo() -> Profile {
    profile_from_env(env::var("PROFILE").ok().as_deref())
}

pub(super) fn profile_from_env(profile: Option<&str>) -> Profile {
    match profile {
        Some("release") => Profile::ReleaseSpeed,
        _ => Profile::Dev,
    }
}

/// Environment-based build-skip triggers (`cargo clippy` / `rust-analyzer`).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SkipTriggers {
    pub(super) on_clippy: bool,
    pub(super) on_rust_analyzer: bool,
}

impl SkipTriggers {
    fn should_skip_build(self, skip_env: &SkipEnv) -> bool {
        if let Some(explicit) = parse_env_bool(skip_env.skip_build.as_deref()) {
            return explicit;
        }
        if self.on_clippy
            && (skip_env.cargo_cfg_clippy.is_some()
                || wrapper_matches(skip_env.rustc_workspace_wrapper.as_deref(), "clippy-driver")
                || wrapper_matches(skip_env.rustc_wrapper.as_deref(), "clippy-driver"))
        {
            return true;
        }
        if self.on_rust_analyzer
            && (env_var_enabled(skip_env.rust_analyzer_internals.as_deref())
                || env_var_enabled(skip_env.ra_proc_macro_client.as_deref())
                || wrapper_contains(skip_env.rustc_wrapper.as_deref(), "rust-analyzer")
                || wrapper_contains(skip_env.rustc_workspace_wrapper.as_deref(), "rust-analyzer"))
        {
            return true;
        }
        false
    }

    fn rerun_directives(self) -> Vec<String> {
        let mut directives = vec![format!("cargo:rerun-if-env-changed={SKIP_BUILD_ENV}")];
        if self.on_clippy {
            directives.push("cargo:rerun-if-env-changed=CARGO_CFG_CLIPPY".to_owned());
        }
        if self.on_rust_analyzer {
            directives.push("cargo:rerun-if-env-changed=RUST_ANALYZER_INTERNALS".to_owned());
            directives.push("cargo:rerun-if-env-changed=RA_PROC_MACRO_CLIENT".to_owned());
        }
        if self.on_clippy || self.on_rust_analyzer {
            directives.push("cargo:rerun-if-env-changed=RUSTC_WRAPPER".to_owned());
            directives.push("cargo:rerun-if-env-changed=RUSTC_WORKSPACE_WRAPPER".to_owned());
        }
        directives
    }
}

/// Shared configuration embedded by both [`Crate`] and [`SingleFile`].
#[derive(Debug, Clone)]
pub(super) struct CommonBuildSpec {
    pub(super) profile: Option<Profile>,
    pub(super) ecma_target: Option<crate::EcmaTarget>,
    pub(super) debug_names: bool,
    pub(super) format: ModuleFormat,
    pub(super) runtime: Option<RuntimeMode>,
    pub(super) dts: Option<bool>,
    pub(super) source_map: Option<bool>,
    pub(super) embed_source_map: Option<bool>,
    pub(super) boundary_checks: Option<bool>,
    pub(super) panic_mode: Option<PanicMode>,
    pub(super) panic_fmt: Option<PanicFmt>,
    pub(super) out_dir: Option<PathBuf>,
    pub(super) toolchain_root: Option<PathBuf>,
    pub(super) auto_install: bool,
    pub(super) optional: bool,
    pub(super) skip: SkipTriggers,
    pub(super) cfgs: Vec<String>,
    pub(super) shim_module: Option<String>,
    pub(super) extra_args: Vec<OsString>,
}

impl Default for CommonBuildSpec {
    fn default() -> Self {
        Self {
            profile: None,
            ecma_target: None,
            debug_names: false,
            format: ModuleFormat::Esm,
            runtime: None,
            dts: None,
            source_map: None,
            embed_source_map: None,
            boundary_checks: None,
            panic_mode: None,
            panic_fmt: None,
            out_dir: None,
            toolchain_root: None,
            auto_install: false,
            optional: false,
            skip: SkipTriggers::default(),
            cfgs: Vec::new(),
            shim_module: None,
            extra_args: Vec::new(),
        }
    }
}

impl CommonBuildSpec {
    pub(super) fn resolve_out_dir(&self) -> Result<PathBuf> {
        self.out_dir
            .clone()
            .or_else(|| env::var_os("OUT_DIR").map(PathBuf::from))
            .ok_or(BuildError::NoOutDir)
    }

    pub(super) fn resolve_profile(&self) -> Profile {
        self.profile.unwrap_or_else(profile_from_cargo)
    }

    pub(super) fn resolved_embed_source_map(&self, profile: Profile) -> bool {
        self.embed_source_map.unwrap_or(!profile.is_release())
    }

    fn should_skip_build(&self, skip_env: &SkipEnv) -> bool {
        self.skip.should_skip_build(skip_env)
    }

    pub(super) fn skip_env_rerun_directives(&self) -> Vec<String> {
        self.skip.rerun_directives()
    }

    pub(super) fn resolve_toolchain_root(&self) -> Option<PathBuf> {
        resolve_toolchain_root(self.toolchain_root.as_deref())
    }

    pub(super) fn check_cfg_directives(&self) -> Vec<String> {
        let mut directives = vec!["cargo::rustc-check-cfg=cfg(mires)".to_owned()];
        for spec in &self.cfgs {
            if let Ok(parsed) = CfgSpec::parse(spec) {
                let directive = format!("cargo::rustc-check-cfg={}", parsed.check_cfg_expr());
                if !directives.contains(&directive) {
                    directives.push(directive);
                }
            }
        }
        directives
    }

    pub(super) fn validate_cfgs(&self) -> Result<()> {
        for spec in &self.cfgs {
            CfgSpec::parse(spec).map_err(|err| BuildError::InvalidCfg {
                spec: spec.clone(),
                detail: err.to_string(),
            })?;
        }
        Ok(())
    }

    pub(super) fn validate_runtime_shim(&self, resolved_runtime: RuntimeMode) -> Result<()> {
        if let Some(specifier) = &self.shim_module {
            if specifier.trim().is_empty() {
                return Err(BuildError::InvalidConfig {
                    detail: "`.shim_module(...)` requires a non-empty module specifier".to_owned(),
                });
            }
            if resolved_runtime == RuntimeMode::Inline {
                return Err(BuildError::InvalidConfig {
                    detail: format!(
                        "`.shim_module({specifier:?})` conflicts with `RuntimeMode::Inline` \
                         (use `RuntimeMode::External` or omit `.shim_module(...)`)"
                    ),
                });
            }
        }
        Ok(())
    }

    pub(super) fn push_env_rerun_directives(directives: &mut Vec<String>) {
        directives.push(format!("cargo:rerun-if-env-changed={TOOLCHAIN_ROOT_ENV}"));
        directives.push("cargo:rerun-if-env-changed=PROFILE".to_owned());
    }

    pub(super) fn push_toolchain_binary_rerun_directives(
        toolchain_root: Option<&Path>,
        directives: &mut Vec<String>,
    ) {
        if let Some(root) = toolchain_root {
            for bin in watched_toolchain_binaries(root) {
                if bin.is_file() {
                    directives.push(format!("cargo:rerun-if-changed={}", bin.display()));
                }
            }
        }
    }

    pub(super) fn push_core_emit_args(
        &self,
        args: &mut Vec<OsString>,
        profile: Profile,
        runtime: RuntimeMode,
        dts: bool,
    ) {
        args.push(OsString::from("--profile"));
        args.push(OsString::from(profile.as_str()));

        if let Some(ecma) = self.ecma_target {
            args.push(OsString::from("--ecma-target"));
            args.push(OsString::from(ecma.as_str()));
        }

        if self.debug_names {
            args.push(OsString::from("--debug-names"));
        }

        args.push(OsString::from("--format"));
        args.push(OsString::from(self.format.as_str()));

        args.push(OsString::from("--runtime"));
        args.push(OsString::from(runtime.as_str()));

        if let Some(specifier) = &self.shim_module {
            args.push(OsString::from("--shim-module"));
            args.push(OsString::from(specifier));
        }

        args.push(OsString::from(if dts { "--dts" } else { "--no-dts" }));
        args.push(OsString::from(if self.source_map.unwrap_or(true) {
            "--source-map"
        } else {
            "--no-source-map"
        }));

        if let Some(boundary_checks) = self.boundary_checks {
            args.push(OsString::from(if boundary_checks {
                "--boundary-checks"
            } else {
                "--no-boundary-checks"
            }));
        }
    }

    /// Emit only explicitly configured overrides for `Crate::build` so `[package.metadata.mires]`
    /// inside the target crate's `Cargo.toml` is respected rather than silently clobbered.
    ///
    /// When host `PROFILE != "release"` and `.profile(...)` was not set explicitly, passes
    /// `--profile dev` so host `cargo check` / `cargo test` builds do not run slow release
    /// optimization passes configured in client crate metadata.
    pub(super) fn push_crate_emit_args(
        &self,
        args: &mut Vec<OsString>,
        resolved_profile: Profile,
        has_chunks: bool,
    ) {
        if let Some(profile) = self.profile {
            args.push(OsString::from("--profile"));
            args.push(OsString::from(profile.as_str()));
        } else if resolved_profile.is_release() {
            args.push(OsString::from("--release"));
        } else {
            args.push(OsString::from("--profile"));
            args.push(OsString::from(Profile::Dev.as_str()));
        }

        if let Some(ecma) = self.ecma_target {
            args.push(OsString::from("--ecma-target"));
            args.push(OsString::from(ecma.as_str()));
        }

        if self.debug_names {
            args.push(OsString::from("--debug-names"));
        }

        if let Some(runtime) = self.runtime {
            args.push(OsString::from("--runtime"));
            args.push(OsString::from(runtime.as_str()));
        } else if has_chunks || self.shim_module.is_some() {
            args.push(OsString::from("--runtime"));
            args.push(OsString::from(RuntimeMode::External.as_str()));
        }

        if let Some(specifier) = &self.shim_module {
            args.push(OsString::from("--shim-module"));
            args.push(OsString::from(specifier));
        }

        if let Some(dts) = self.dts {
            args.push(OsString::from(if dts { "--dts" } else { "--no-dts" }));
        }

        if let Some(source_map) = self.source_map {
            args.push(OsString::from(if source_map {
                "--source-map"
            } else {
                "--no-source-map"
            }));
        }

        if let Some(boundary_checks) = self.boundary_checks {
            args.push(OsString::from(if boundary_checks {
                "--boundary-checks"
            } else {
                "--no-boundary-checks"
            }));
        }
    }

    pub(super) fn push_extra_args(&self, args: &mut Vec<OsString>) {
        args.extend(self.extra_args.iter().cloned());
    }

    pub(super) fn is_missing_toolchain_error(err: &BuildError) -> bool {
        match err {
            BuildError::CargoMiresMissing { .. } => true,
            BuildError::CargoMires { stderr, .. } => {
                stderr.contains(&format!("error[{NO_TOOLCHAIN_ERROR_CODE}]:"))
                    || stderr.contains("Mires compiler toolchain not found")
                    || stderr.contains("run `cargo mires setup`")
                    || stderr.contains("no Mires toolchain installed")
                    || stderr.contains("no Mires toolchain found")
            }
            _ => false,
        }
    }

    /// Locate and execute `cargo-mires`, applying unified `.optional(true)` stub fallback and
    /// `cargo:warning` / `cargo::error` emission for both [`Crate`] and [`SingleFile`].
    pub(super) fn invoke_cargo_mires_or_stub<F, A, E>(
        &self,
        ctx: &InvocationContext<'_>,
        locate: F,
        build_args: A,
        emit: &mut E,
    ) -> Result<CargoMiresRun>
    where
        F: FnOnce(Option<&Path>) -> Result<PathBuf>,
        A: FnOnce() -> Vec<OsString>,
        E: FnMut(String),
    {
        let cargo_mires = match locate(ctx.toolchain_root) {
            Ok(bin) => bin,
            Err(BuildError::CargoMiresMissing { .. }) if self.optional => {
                emit("cargo:rerun-if-env-changed=PATH".to_owned());
                emit("cargo:rerun-if-env-changed=CARGO_HOME".to_owned());
                emit(format!(
                    "cargo:warning=mires-build: cargo-mires not found; emitting stub artifacts for \
                     {} (install `cargo-mires` or set {SKIP_BUILD_ENV}=1 to silence)",
                    ctx.target_label.display()
                ));
                return Ok(CargoMiresRun::Stubbed("cargo-mires not found"));
            }
            Err(err) => return Err(err),
        };

        let args = build_args();
        match self.run_cargo_mires(&cargo_mires, &args) {
            Ok(stdout) => Ok(CargoMiresRun::Succeeded(stdout)),
            Err(err) if self.optional && Self::is_missing_toolchain_error(&err) => {
                emit(format!(
                    "cargo:warning=mires-build: Mires toolchain not set up yet; emitting stub artifacts for \
                     {} (run `cargo mires setup` or set {SKIP_BUILD_ENV}=1 to silence)",
                    ctx.target_label.display()
                ));
                Ok(CargoMiresRun::Stubbed("Mires toolchain not set up"))
            }
            Err(err) => {
                if let BuildError::CargoMires { stderr, .. } = &err {
                    eprint!("{stderr}");
                    emit(format!(
                        "cargo::error=mires-build: {} {}",
                        ctx.error_context,
                        ctx.target_label.display()
                    ));
                }
                Err(err)
            }
        }
    }

    pub(super) fn push_panic_args(&self, args: &mut Vec<OsString>) {
        if let Some(panic) = self.panic_mode {
            args.push(OsString::from("--panic"));
            args.push(OsString::from(panic.as_str()));
        }

        if let Some(panic_fmt) = self.panic_fmt {
            args.push(OsString::from("--panic-fmt"));
            args.push(OsString::from(panic_fmt.as_str()));
        }
    }

    pub(super) fn push_cfg_args(&self, args: &mut Vec<OsString>) {
        for cfg in &self.cfgs {
            args.push(OsString::from("--cfg"));
            args.push(OsString::from(cfg));
        }
    }

    pub(super) fn push_mires_root_arg(args: &mut Vec<OsString>, toolchain_root: Option<&Path>) {
        if let Some(root) = toolchain_root {
            args.push(OsString::from("--mires-root"));
            args.push(root.as_os_str().to_os_string());
        }
    }

    pub(super) fn build_command(&self, cargo_mires: &Path, args: &[OsString]) -> Command {
        let mut command = Command::new(cargo_mires);
        command
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        scrub(&mut command);
        if self.auto_install {
            command.env(AUTO_INSTALL_ENV, "1");
        }
        command
    }

    pub(super) fn run_cargo_mires(&self, cargo_mires: &Path, args: &[OsString]) -> Result<String> {
        let mut command = self.build_command(cargo_mires, args);
        let output = command.output().map_err(|source| BuildError::Io {
            path: cargo_mires.to_path_buf(),
            source,
        })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
            return Err(BuildError::CargoMires {
                status: output.status,
                stderr,
            });
        }

        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    }
}

macro_rules! delegate_common_setters {
    () => {
        /// Override the compiler profile (`--profile`). Defaults to [`crate::profile_from_cargo()`].
        #[must_use]
        pub fn profile(mut self, profile: Profile) -> Self {
            self.common.profile = Some(profile);
            self
        }

        /// Build with the default release profile ([`Profile::ReleaseSpeed`]).
        #[must_use]
        pub fn release(mut self) -> Self {
            self.common.profile = Some(Profile::ReleaseSpeed);
            self
        }

        /// Build with the size-oriented release profile ([`Profile::ReleaseSize`]).
        #[must_use]
        pub fn release_size(mut self) -> Self {
            self.common.profile = Some(Profile::ReleaseSize);
            self
        }

        /// Preserve readable top-level item names in release builds (`--debug-names`).
        #[must_use]
        pub fn debug_names(mut self, on: bool) -> Self {
            self.common.debug_names = on;
            self
        }

        /// Select the compiler profile automatically from Cargo's `PROFILE` environment variable.
        #[must_use]
        pub fn profile_from_cargo(mut self) -> Self {
            self.common.profile = None;
            self
        }

        /// Select the output JavaScript module format (`--format`). Defaults to [`ModuleFormat::Esm`].
        #[must_use]
        pub fn format(mut self, format: ModuleFormat) -> Self {
            self.common.format = format;
            self
        }

        /// Override the emitted JavaScript syntax ceiling (`--ecma-target 2018|2020|latest`).
        #[must_use]
        pub fn ecma_target(mut self, target: crate::EcmaTarget) -> Self {
            self.common.ecma_target = Some(target);
            self
        }

        /// Control `.map` source map emission (`--source-map` / `--no-source-map`).
        #[must_use]
        pub fn source_map(mut self, on: bool) -> Self {
            self.common.source_map = Some(on);
            self
        }

        /// Control whether `.map` source maps are embedded into the generated Rust module's `FILES`
        /// slice (`SOURCE_MAP` remains available whenever source maps are emitted).
        ///
        /// Defaults to `true` for `dev` builds and `false` for release profiles so host release
        /// binaries do not embed large source maps unless explicitly requested.
        #[must_use]
        pub fn embed_source_map(mut self, on: bool) -> Self {
            self.common.embed_source_map = Some(on);
            self
        }

        /// Control runtime JS-boundary argument validation (`--boundary-checks` /
        /// `--no-boundary-checks`).
        #[must_use]
        pub fn boundary_checks(mut self, on: bool) -> Self {
            self.common.boundary_checks = Some(on);
            self
        }

        /// Skip invoking `cargo-mires` and emit minimal stub artifacts when running under
        /// `cargo clippy` (`CARGO_CFG_CLIPPY` or a `clippy-driver` rustc wrapper is detected).
        /// Defaults to `false`.
        ///
        /// Setting [`SKIP_BUILD_ENV`](crate::SKIP_BUILD_ENV) (`MIRES_SKIP_BUILD`) explicitly overrides this setting:
        /// `1`/`true` always skips, while `0`/`false` forces a full build.
        #[must_use]
        pub fn skip_on_clippy(mut self, on: bool) -> Self {
            self.common.skip.on_clippy = on;
            self
        }

        /// Skip invoking `cargo-mires` and emit minimal stub artifacts when running under
        /// `rust-analyzer` (`RUST_ANALYZER_INTERNALS`, `RA_PROC_MACRO_CLIENT`, or
        /// `RUSTC_WRAPPER`/`RUSTC_WORKSPACE_WRAPPER` containing `rust-analyzer`).
        /// Defaults to `false`.
        ///
        /// Setting [`SKIP_BUILD_ENV`](crate::SKIP_BUILD_ENV) (`MIRES_SKIP_BUILD`) explicitly overrides this setting:
        /// `1`/`true` always skips, while `0`/`false` forces a full build.
        #[must_use]
        pub fn skip_on_rust_analyzer(mut self, on: bool) -> Self {
            self.common.skip.on_rust_analyzer = on;
            self
        }

        /// Append an extra raw CLI argument passed through to `cargo-mires`. Calls accumulate in order.
        #[must_use]
        pub fn extra_arg(mut self, arg: impl Into<OsString>) -> Self {
            self.common.extra_args.push(arg.into());
            self
        }

        /// Select the target panic strategy (`--panic abort|unwind`). Defaults to `abort` for
        /// smaller browser bundles; pass [`PanicMode::Unwind`] (or [`panic_unwind`](Self::panic_unwind))
        /// when `std::panic::catch_unwind` is required.
        #[must_use]
        pub fn panic_mode(mut self, mode: PanicMode) -> Self {
            self.common.panic_mode = Some(mode);
            self
        }

        /// Compile with `--panic abort` (`wasm32-unknown-unknown`, the default), omitting unwind
        /// cleanup tables for smaller browser bundles.
        #[must_use]
        pub fn panic_abort(mut self) -> Self {
            self.common.panic_mode = Some(PanicMode::Abort);
            self
        }

        /// Compile with `--panic unwind` (`mires32-unwind`), enabling `std::panic::catch_unwind` and
        /// `Drop` unwinding on panics.
        #[must_use]
        pub fn panic_unwind(mut self) -> Self {
            self.common.panic_mode = Some(PanicMode::Unwind);
            self
        }

        /// Select the panic message formatting mode (`--panic-fmt minimal|full`).
        ///
        /// Release profiles default to [`PanicFmt::Minimal`] so `core::fmt::Formatter` is omitted
        /// from panic paths; pass [`PanicFmt::Full`] to keep formatted panic messages in release.
        #[must_use]
        pub fn panic_fmt(mut self, mode: PanicFmt) -> Self {
            self.common.panic_fmt = Some(mode);
            self
        }

        /// Override the artifact output directory (`--out-dir`). Defaults to `$OUT_DIR`.
        #[must_use]
        pub fn out_dir(mut self, dir: impl Into<PathBuf>) -> Self {
            self.common.out_dir = Some(dir.into());
            self
        }

        /// Override the Mires toolchain checkout or unpacked bundle root (`--mires-root`).
        #[must_use]
        pub fn toolchain_root(mut self, root: impl Into<PathBuf>) -> Self {
            self.common.toolchain_root = Some(root.into());
            self
        }

        /// Allow `cargo-mires` to automatically download a prebuilt toolchain bundle
        /// if missing (`MIRES_AUTO_INSTALL=1`). Defaults to `false`.
        #[must_use]
        pub fn auto_install(mut self, on: bool) -> Self {
            self.common.auto_install = on;
            self
        }

        /// Degrade cleanly to stub artifacts with a `cargo:warning` instead of failing the build
        /// script when `cargo-mires` is not installed on the host machine.
        ///
        /// Real compilation or configuration errors still fail loudly once `cargo-mires` is
        /// present. Defaults to `false`.
        #[must_use]
        pub fn optional(mut self, on: bool) -> Self {
            self.common.optional = on;
            self
        }

        /// Convenience shorthand for [`.optional(true)`](Self::optional): compile the JavaScript
        /// bundle when `cargo-mires` is available, or emit compilable stub artifacts with a
        /// `cargo:warning` when running on a machine without the Mires toolchain.
        #[must_use]
        pub fn if_toolchain_available(self) -> Self {
            self.optional(true)
        }

        /// Pass a target `--cfg <SPEC>` (e.g. `"client_mode"` or `"mode=\"csr\""`) to `cargo-mires`
        /// and emit the corresponding `cargo::rustc-check-cfg` directive. Calls accumulate in order.
        #[must_use]
        pub fn cfg(mut self, cfg: impl Into<String>) -> Self {
            self.common.cfgs.push(cfg.into());
            self
        }

        /// Override the external runtime module specifier (`--shim-module`), such as `"./runtime.mjs"`
        /// or a bare specifier like `"solid-js/web"` or `"@scope/runtime"`.
        #[must_use]
        pub fn shim_module(mut self, specifier: impl Into<String>) -> Self {
            self.common.shim_module = Some(specifier.into());
            self
        }
    };
}

mod crate_spec;
mod publish;
mod single_file;
#[cfg(test)]
mod tests;
mod toolchain;

pub use crate_spec::{
    ArtifactManifestFile, ChunkSpec, Crate, CrateArtifacts, CrateChunk, FeatureSelection,
};
pub use single_file::{SingleFile, SingleFileArtifacts};

#[cfg(test)]
mod missing_toolchain_tests {
    use super::*;
    use std::process::ExitStatus;

    #[cfg(unix)]
    fn failing_exit_status() -> ExitStatus {
        use std::os::unix::process::ExitStatusExt;
        ExitStatus::from_raw(1 << 8)
    }

    #[cfg(windows)]
    fn failing_exit_status() -> ExitStatus {
        use std::os::windows::process::ExitStatusExt;
        ExitStatus::from_raw(1)
    }

    #[test]
    fn detects_missing_toolchain_stderr_variants() {
        let missing_bin = BuildError::CargoMiresMissing {
            searched: vec![PathBuf::from("cargo-mires")],
        };
        assert!(CommonBuildSpec::is_missing_toolchain_error(&missing_bin));

        for stderr in [
            "error[MIRES_NO_TOOLCHAIN]: custom future wording without legacy phrase",
            "error[MIRES_NO_TOOLCHAIN]: no Mires toolchain found (checked `/home/user/.mires/toolchains/v0.2.0`)",
            "error: no Mires toolchain found (checked `/home/user/.mires/toolchains/v0.2.0`)",
            "no Mires toolchain found (checked `<MIRES_HOME>/toolchains`); run `cargo mires setup` to install v0.2.0",
            "Mires compiler toolchain not found",
            "run `cargo mires setup`",
            "no Mires toolchain installed",
        ] {
            let err = BuildError::CargoMires {
                status: failing_exit_status(),
                stderr: stderr.to_owned(),
            };
            assert!(
                CommonBuildSpec::is_missing_toolchain_error(&err),
                "expected missing-toolchain match for stderr: {stderr}"
            );
        }

        let compile_err = BuildError::CargoMires {
            status: failing_exit_status(),
            stderr: "error[E0425]: cannot find value `x` in this scope".to_owned(),
        };
        assert!(!CommonBuildSpec::is_missing_toolchain_error(&compile_err));
    }
}
