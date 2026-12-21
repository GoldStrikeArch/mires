//! Build & check orchestration, Cargo invocation, and artifact publishing.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use mires_config::{
    Artifact, ArtifactManifest, BuildJsonOutput, EnvKnob, JsonChunkInfo, ReactArtifactReport,
    SafeRelPath, Sha256Hex, IPC_JSON_SCHEMA,
};
use serde::Deserialize;

use crate::cli::{
    BuildCliOptions, CargoSelection, CfgSpec, CheckCliOptions, MessageFormat, OutputFormat,
    PanicMode, Profile, RuntimeDelivery,
};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::metadata::{
    self, BuildMode, CheckContext, ChunkPlan, PackageContext, ResolvedBuildConfig,
    ResolvedNpmConfig, SelectedTarget,
};
use crate::npm::{self, NpmChunkExport, NpmPackageInput};
use crate::sysroot::{self, SysrootRequest, ToolchainInfo};
use crate::util::{
    append_ext, collect_cargo_artifact_dirs,
    find_artifact_manifest as find_single_artifact_manifest, fingerprint, print_artifact_summary,
    target_rustflags_env_name, TempFileGuard,
};
use crate::wrapper::{self, CodegenConfig, WrapperConfig, WrapperMode};

#[derive(Debug, Deserialize)]
struct CargoMessage {
    reason: String,
    #[serde(default)]
    package_id: String,
    #[serde(default)]
    target: Option<CargoArtifactTarget>,
    #[serde(default)]
    filenames: Vec<PathBuf>,
    #[serde(default)]
    executable: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct CargoArtifactTarget {
    name: String,
    #[serde(default)]
    kind: Vec<String>,
}

#[derive(Clone, Debug)]
struct EmittedFile {
    path: PathBuf,
    relative_name: String,
    bytes: u64,
}

#[derive(Clone, Debug)]
struct PublishedArtifacts {
    emitted: Vec<EmittedFile>,
    program: PathBuf,
    source_map: Option<PathBuf>,
    dts: Option<PathBuf>,
    runtime_file: Option<PathBuf>,
    package_json: Option<PathBuf>,
    manifest: Option<PublishedManifest>,
    local_assets: Vec<PathBuf>,
    extra_files: Vec<PathBuf>,
}

/// Minimal artifact summary returned to `cargo mires types`.
pub(crate) struct TypesBuildArtifacts {
    pub manifest_dir: PathBuf,
    pub dts: Option<PathBuf>,
    pub chunks: Vec<JsonChunkInfo>,
}

/// Reachability-backed build artifacts returned to `cargo mires doctor --project`.
pub(crate) struct DoctorBuildArtifacts {
    pub package_name: String,
    pub manifest_dir: PathBuf,
    pub program: PathBuf,
    pub dts: Option<PathBuf>,
    pub chunk_programs: Vec<PathBuf>,
    pub external_imports: Vec<String>,
}

/// Resolved build plan produced from CLI options and Cargo package metadata.
///
/// Consumed by value in [`BuildPlan::compile`] so toolchain setup, `cargo rustc`, and
/// [`ArtifactPublisher::publish`] execute as a strict forward-only pipeline.
pub(crate) struct BuildPlan {
    cargo: CargoSelection,
    mires_root: Option<PathBuf>,
    react_report: bool,
    verbose: bool,
    ctx: PackageContext,
}

/// Output of a completed `cargo rustc` invocation, ready to be published into `out_dir`.
pub(crate) struct CompiledBuild {
    plan: BuildPlan,
    toolchain: ToolchainInfo,
    artifact_path: PathBuf,
    recorded_raw: Option<PathBuf>,
}

/// Published build outputs paired with their resolved [`BuildPlan`] for reporting or downstream
/// callers (`types`, `doctor --project`).
pub(crate) struct PublishedBuild {
    plan: BuildPlan,
    artifacts: PublishedArtifacts,
}

/// Resolved plan for `cargo mires check` (emit-only knobs are structurally absent).
struct CheckPlan {
    cargo: CargoSelection,
    mires_root: Option<PathBuf>,
    verbose: bool,
    ctx: CheckContext,
}

impl BuildPlan {
    /// Load Cargo metadata and resolve layered CLI + `[package.metadata.mires]` build settings.
    pub(crate) fn resolve(opts: &BuildCliOptions) -> Result<Self> {
        let ctx = metadata::load_package_context(opts)?;
        Ok(Self {
            cargo: opts.cargo.clone(),
            mires_root: opts.compile.mires_root.clone(),
            react_report: opts.emit.react_report,
            verbose: opts.compile.verbose,
            ctx,
        })
    }

    /// Override the resolved artifact output directory (used by `types` and `doctor --project`).
    pub(crate) fn with_out_dir(mut self, out_dir: PathBuf) -> Self {
        self.ctx.config.out_dir = out_dir;
        self
    }

    /// Borrow the resolved package and build configuration context.
    #[must_use]
    pub(crate) fn context(&self) -> &PackageContext {
        &self.ctx
    }

    /// Ensure the matching Mires sysroot and invoke `cargo rustc`, advancing this plan to a
    /// [`CompiledBuild`].
    pub(crate) fn compile(self) -> Result<CompiledBuild> {
        let toolchain = sysroot::ensure_sysroot(&SysrootRequest {
            mires_root_override: self.mires_root.as_deref(),
            profile: self.ctx.config.profile(),
            panic: self.ctx.config.panic,
            panic_fmt: self.ctx.config.panic_fmt,
            rust_opt_level: None,
            clean: false,
            verbose: self.verbose,
        })?;

        let emit_args = build_emit_args(&self.ctx.config);
        let link_args = build_link_args(&self.ctx);

        let record_file = TempFileGuard::new(temp_record_path(&self.ctx.package.name));
        let artifact_path = run_cargo_rustc(
            &self,
            &toolchain,
            &emit_args,
            &link_args,
            record_file.path(),
        )?;

        let recorded_raw = fs::read_to_string(record_file.path())
            .ok()
            .map(|s| PathBuf::from(s.trim()))
            .filter(|p| !p.as_os_str().is_empty());
        drop(record_file);

        Ok(CompiledBuild {
            plan: self,
            toolchain,
            artifact_path,
            recorded_raw,
        })
    }
}

impl PublishedBuild {
    /// Emit either human-readable summaries (plus optional `--react-report`) or machine-readable
    /// `BuildJsonOutput` according to the resolved `message_format`.
    fn report(self, elapsed_secs: f64) -> Result<()> {
        let ctx = self.plan.ctx;
        let published = self.artifacts;
        match ctx.config.message_format {
            MessageFormat::Human => {
                let external_imports = published
                    .manifest
                    .as_ref()
                    .map_or(&[][..], |m| m.external_imports.as_slice());
                print_build_summary(
                    &ctx,
                    &published.emitted,
                    external_imports,
                    self.plan.verbose,
                    elapsed_secs,
                );
                if self.plan.react_report {
                    let react = published
                        .manifest
                        .as_ref()
                        .and_then(|m| m.manifest.react.as_ref());
                    print_react_report(react, ctx.config.profile());
                }
            }
            MessageFormat::Json => {
                let base_deps = if ctx.dep_files.is_empty() {
                    metadata::collect_dep_files(&ctx, &self.plan.cargo)
                } else {
                    ctx.dep_files
                };
                let dep_files = merge_dep_files(base_deps, &published.local_assets);
                let (manifest_path, manifest, chunks, external_imports) = match published.manifest {
                    Some(m) => (
                        Some(m.manifest_path),
                        Some(m.manifest),
                        m.chunks,
                        m.external_imports,
                    ),
                    None => (None, None, Vec::new(), Vec::new()),
                };
                let output = BuildJsonOutput {
                    schema: IPC_JSON_SCHEMA,
                    package: ctx.package.name,
                    profile: ctx.config.profile(),
                    format: ctx.config.format,
                    runtime: ctx.config.runtime.mode(),
                    out_dir: ctx.config.out_dir,
                    program: published.program,
                    source_map: published.source_map,
                    dts: published.dts,
                    runtime_file: published.runtime_file,
                    package_json: published.package_json,
                    manifest_path,
                    manifest,
                    chunks,
                    external_imports,
                    extra_files: published.extra_files,
                    dep_files,
                    elapsed_secs,
                };
                let json = serde_json::to_string(&output).map_err(|err| {
                    MiresError::Build(format!("failed to serialize build JSON output: {err}"))
                })?;
                println!("{json}");
            }
        }
        Ok(())
    }
}

impl CheckPlan {
    fn resolve(opts: &CheckCliOptions) -> Result<Self> {
        let ctx = metadata::load_check_context(opts)?;
        Ok(Self {
            cargo: opts.cargo.clone(),
            mires_root: opts.compile.mires_root.clone(),
            verbose: opts.compile.verbose,
            ctx,
        })
    }

    fn execute(self) -> Result<()> {
        let toolchain = sysroot::ensure_sysroot(&SysrootRequest {
            mires_root_override: self.mires_root.as_deref(),
            profile: self.ctx.config.profile,
            panic: self.ctx.config.panic,
            panic_fmt: self.ctx.config.panic_fmt,
            rust_opt_level: None,
            clean: false,
            verbose: self.verbose,
        })?;

        let wrapper_exe = env::current_exe()
            .map_err(|err| io_err("failed to locate current `cargo-mires` executable", err))?;

        let rustflags_env = target_rustflags_env_name(toolchain.target.name());
        let existing_rustflags = env::var(&rustflags_env).ok();
        let global_rustflags = env::var("RUSTFLAGS").ok();
        let effective = effective_cfgs(
            &self.ctx.config.cfgs,
            existing_rustflags.as_deref(),
            global_rustflags.as_deref(),
        );
        let target_rustflags =
            build_target_rustflags(existing_rustflags.as_deref(), None, &effective);

        let wrapper_config_json = WrapperConfig {
            mode: WrapperMode::Check,
            target: toolchain.target.clone(),
            sysroot: toolchain.sysroot_dir.clone(),
            panic: self.ctx.config.panic,
            cfgs: effective,
            verbose: self.verbose,
        }
        .to_env_json()?;

        let mut cmd = Command::new("cargo");
        cmd.arg(format!("+{}", toolchain.channel)).arg("check");
        if toolchain.target.is_json() {
            cmd.arg("-Z").arg("json-target-spec");
        }
        cmd.arg("--target")
            .arg(toolchain.target.rustc_arg().as_ref())
            .arg("--manifest-path")
            .arg(&self.ctx.package.manifest_path)
            .arg("-p")
            .arg(&self.ctx.package.name);

        match &self.ctx.target {
            SelectedTarget::Lib { .. } => {
                cmd.arg("--lib");
            }
            SelectedTarget::Bin { name } => {
                cmd.arg("--bin").arg(name);
            }
        }

        append_common_cargo_flags(&mut cmd, &self.cargo, self.ctx.config.cargo_release);
        cmd.env_remove("RUSTUP_TOOLCHAIN")
            .env("RUSTC_WRAPPER", &wrapper_exe)
            .env(&rustflags_env, &target_rustflags)
            .env(wrapper::ENV_WRAPPER_ACTIVE, "1")
            .env(wrapper::ENV_WRAPPER_CONFIG, &wrapper_config_json)
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());

        let status = cmd
            .status()
            .map_err(|err| io_err("failed to invoke `cargo check`", err))?;
        if !status.success() {
            return Err(command_failed(
                "cargo check",
                format!("exited with {status}"),
            ));
        }
        Ok(())
    }
}

/// Build a crate with declarations enabled and return emitted `.d.mts` paths for `cargo mires types`.
pub(crate) fn build_artifacts_for_types(opts: &BuildCliOptions) -> Result<TypesBuildArtifacts> {
    let plan = BuildPlan::resolve(opts)?;
    let types_out_dir = plan
        .context()
        .target_directory
        .join("mires-types")
        .join(&plan.context().package.name);
    let published = ArtifactPublisher::publish(plan.with_out_dir(types_out_dir).compile()?)?;
    let ctx = published.plan.ctx;
    let mut chunks = published
        .artifacts
        .manifest
        .map(|m| m.chunks)
        .unwrap_or_default();
    let mut dts = published.artifacts.dts;

    // An explicit declaration destination can be a staged npm package. Copy only
    // declarations, preserving the entry/chunk layout and all existing JS.
    if let Some(out) = &opts.emit.out_dir {
        for path in dts
            .iter_mut()
            .chain(chunks.iter_mut().filter_map(|c| c.dts.as_mut()))
        {
            let rel = path
                .strip_prefix(&ctx.config.out_dir)
                .map_err(|err| MiresError::Build(err.to_string()))?;
            let dest = out.join(rel);
            if let Some(dir) = dest.parent() {
                fs::create_dir_all(dir)
                    .map_err(|err| io_err(format!("failed to create `{}`", dir.display()), err))?;
            }
            if !same_existing_file(path, &dest) {
                fs::copy(&*path, &dest).map_err(|err| {
                    io_err(
                        format!("failed to copy declarations to `{}`", dest.display()),
                        err,
                    )
                })?;
            }
            *path = dest;
        }
    }

    Ok(TypesBuildArtifacts {
        manifest_dir: ctx.package.manifest_dir,
        dts,
        chunks,
    })
}

/// Build a crate and return emitted JS + `.d.mts` paths for `cargo mires doctor --project`.
pub(crate) fn build_artifacts_for_doctor(opts: &BuildCliOptions) -> Result<DoctorBuildArtifacts> {
    let plan = BuildPlan::resolve(opts)?;
    let doctor_out_dir = plan
        .context()
        .target_directory
        .join("mires-doctor")
        .join(&plan.context().package.name);
    let published = ArtifactPublisher::publish(plan.with_out_dir(doctor_out_dir).compile()?)?;
    let ctx = published.plan.ctx;
    let (chunk_programs, external_imports) = match published.artifacts.manifest {
        Some(m) => (
            m.chunks.into_iter().map(|c| c.path).collect(),
            m.external_imports,
        ),
        None => (Vec::new(), Vec::new()),
    };

    Ok(DoctorBuildArtifacts {
        package_name: ctx.package.name,
        manifest_dir: ctx.package.manifest_dir,
        program: published.artifacts.program,
        dts: published.artifacts.dts,
        chunk_programs,
        external_imports,
    })
}

/// Run `cargo mires build`: resolve plan, ensure sysroot & compile, publish artifacts, and report.
pub fn run_build(opts: &BuildCliOptions) -> Result<()> {
    let started = Instant::now();
    let plan = BuildPlan::resolve(opts)?;
    let compiled = plan.compile()?;
    let published = ArtifactPublisher::publish(compiled)?;
    published.report(started.elapsed().as_secs_f64())
}

/// Run `cargo mires check`: resolve check plan, ensure sysroot, invoke `cargo check` with
/// `WrapperMode::Check`.
pub fn run_check(opts: &CheckCliOptions) -> Result<()> {
    CheckPlan::resolve(opts)?.execute()
}

fn build_emit_args(config: &ResolvedBuildConfig) -> Vec<String> {
    vec![format!("js-profile={}", config.profile().as_str())]
}

fn build_link_args(ctx: &PackageContext) -> Vec<String> {
    let config = &ctx.config;
    let mut args = vec![
        config.ecma_target.backend_arg().to_owned(),
        format!("js-modules={}", config.format.as_str()),
        format!("js-runtime={}", config.runtime.mode().as_str()),
        format!("js-dts={}", if config.dts { "on" } else { "off" }),
        format!(
            "js-source-map={}",
            if config.source_map { "on" } else { "off" }
        ),
        format!(
            "js-boundary-checks={}",
            if config.boundary_checks { "on" } else { "off" }
        ),
        format!("js-discover-chunks={}", config.chunks.discover().as_str()),
        format!("js-chunk-ext={}", config.format.extension()),
    ];

    match config.mode {
        BuildMode::Dev { dev_esm: true, .. } => {
            args.push("js-dev-modules=on".to_owned());
        }
        BuildMode::Dev { dev_esm: false, .. } => {}
        BuildMode::Release {
            debug_names: true, ..
        } => {
            args.push("js-minify=locals".to_owned());
        }
        BuildMode::Release {
            debug_names: false, ..
        } => {}
    }

    if let (OutputFormat::Esm, RuntimeDelivery::External { shim_module }) =
        (config.format, &config.runtime)
    {
        args.push(format!("js-shim-module={shim_module}"));
    }

    if let ChunkPlan::Enabled {
        chunks,
        shared_chunk,
        ..
    } = &config.chunks
    {
        for chunk in chunks {
            args.push(format!("js-chunk={}:{}", chunk.name, chunk.entry));
        }
        if let Some(shared) = shared_chunk {
            args.push(format!("js-chunk-shared={shared}"));
        }
    }

    for crate_name in &config.reexport {
        args.push(format!("js-reexport-crate={crate_name}"));
    }

    args
}

/// Default `getrandom` backend cfg automatically injected unless the user explicitly configures
/// `getrandom_backend` via `--cfg`, `[package.metadata.mires] cfgs`, `RUSTFLAGS`, or
/// `CARGO_TARGET_*_RUSTFLAGS`.
pub(crate) const DEFAULT_GETRANDOM_BACKEND_CFG: &str = "getrandom_backend=\"custom\"";

const GETRANDOM_BACKEND_KEY: &str = "getrandom_backend";

pub(crate) fn default_getrandom_backend_cfg() -> CfgSpec {
    CfgSpec::KeyValue {
        key: GETRANDOM_BACKEND_KEY.to_owned(),
        value: "\"custom\"".to_owned(),
    }
}

/// Extracts the identifier key from a raw `RUSTFLAGS` `--cfg` token (`"foo"` -> `"foo"`,
/// `"foo=\"bar\""` -> `"foo"`).
fn cfg_spec_key(spec: &str) -> &str {
    let trimmed = spec.trim();
    match trimmed.split_once('=') {
        Some((key, _)) => key.trim(),
        None => trimmed,
    }
}

/// Splits a `RUSTFLAGS`-formatted string into shell-like tokens, honoring single/double quotes
/// and backslash escapes.
fn split_rustflags_tokens(flags: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;

    for ch in flags.chars() {
        if escaped {
            current.push(ch);
            in_token = true;
            escaped = false;
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                current.push(ch);
            }
            in_token = true;
            continue;
        }
        if in_double {
            match ch {
                '\\' => escaped = true,
                '"' => in_double = false,
                _ => current.push(ch),
            }
            in_token = true;
            continue;
        }
        match ch {
            '\\' => {
                escaped = true;
                in_token = true;
            }
            '\'' => {
                in_single = true;
                in_token = true;
            }
            '"' => {
                in_double = true;
                in_token = true;
            }
            c if c.is_ascii_whitespace() => {
                if in_token {
                    tokens.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            _ => {
                current.push(ch);
                in_token = true;
            }
        }
    }
    if in_token {
        tokens.push(current);
    }
    tokens
}

/// Returns `true` when `flags` contains `--cfg <key>` / `--cfg <key>=...` or
/// `--cfg=<key>` / `--cfg=<key>=...`. Ignores `--check-cfg`.
pub(crate) fn rustflags_has_cfg(flags: &str, key: &str) -> bool {
    let tokens = split_rustflags_tokens(flags);
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "--cfg" {
            if let Some(next) = tokens.get(i + 1) {
                if cfg_spec_key(next) == key {
                    return true;
                }
            }
            i += 2;
            continue;
        }
        if let Some(rest) = tok.strip_prefix("--cfg=") {
            if cfg_spec_key(rest) == key {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Returns `cfgs` with [`DEFAULT_GETRANDOM_BACKEND_CFG`] appended unless `getrandom_backend`
/// is already supplied in `cfgs`, `target_rustflags` (`CARGO_TARGET_*_RUSTFLAGS`), or
/// `global_rustflags` (`RUSTFLAGS`).
pub(crate) fn effective_cfgs(
    cfgs: &[CfgSpec],
    target_rustflags: Option<&str>,
    global_rustflags: Option<&str>,
) -> Vec<CfgSpec> {
    let mut out = cfgs.to_vec();
    let user_specified = out.iter().any(|spec| spec.key() == GETRANDOM_BACKEND_KEY)
        || target_rustflags.is_some_and(|flags| rustflags_has_cfg(flags, GETRANDOM_BACKEND_KEY))
        || global_rustflags.is_some_and(|flags| rustflags_has_cfg(flags, GETRANDOM_BACKEND_KEY));
    if !user_specified {
        out.push(default_getrandom_backend_cfg());
    }
    out
}

pub(crate) fn build_target_rustflags(
    existing: Option<&str>,
    build_fp: Option<&str>,
    cfgs: &[CfgSpec],
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(existing) = existing.filter(|s| !s.trim().is_empty()) {
        parts.push(existing.to_owned());
    }
    parts.push("--cfg mires --check-cfg=cfg(mires)".to_owned());
    if let Some(fp) = build_fp {
        parts.push(format!("--cfg mires_build_fp=\"{fp}\""));
    }
    for spec in cfgs {
        parts.push(format!("--cfg {spec}"));
        parts.push(format!("--check-cfg={}", spec.check_cfg_expr()));
    }
    parts.join(" ")
}

pub(crate) const ENV_CODEGEN_UNITS: &str = "MIRES_CODEGEN_UNITS";
pub(crate) const ENV_CARGO_INCREMENTAL: &str = "CARGO_INCREMENTAL";
pub(crate) const ENV_CACHE_DIR: &str = EnvKnob::CacheDir.name();
pub(crate) const ENV_CACHE_DISABLE: &str = EnvKnob::CacheDisable.name();
pub(crate) const DEFAULT_DEV_CODEGEN_UNITS: u32 = 16;
pub(crate) const DEFAULT_RELEASE_CODEGEN_UNITS: u32 = 1;
const MAX_CODEGEN_UNITS: u32 = 256;
const DEFAULT_CACHE_DIR_NAME: &str = "mires-cache";

pub(crate) fn resolve_codegen_units(profile: Profile) -> u32 {
    resolve_codegen_units_with_override(profile, env::var(ENV_CODEGEN_UNITS).ok().as_deref())
}

pub(crate) fn resolve_codegen_units_with_override(
    profile: Profile,
    env_override: Option<&str>,
) -> u32 {
    if let Some(parsed) = env_override
        .map(str::trim)
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n > 0)
    {
        return parsed.clamp(1, MAX_CODEGEN_UNITS);
    }
    match profile {
        Profile::Dev | Profile::ReleaseFast => DEFAULT_DEV_CODEGEN_UNITS,
        Profile::ReleaseSpeed | Profile::ReleaseSize => DEFAULT_RELEASE_CODEGEN_UNITS,
    }
}

pub(crate) fn default_cargo_incremental(
    profile: Profile,
    existing: Option<&OsStr>,
) -> Option<&'static str> {
    match profile {
        Profile::Dev | Profile::ReleaseFast if existing.is_none() => Some("1"),
        Profile::Dev | Profile::ReleaseFast | Profile::ReleaseSpeed | Profile::ReleaseSize => None,
    }
}

pub(crate) fn resolve_default_cache_dir(
    target_dir: &Path,
    existing_cache_dir: Option<&OsStr>,
    cache_disable: Option<&OsStr>,
) -> Option<PathBuf> {
    if existing_cache_dir.is_some() || cache_disable.is_some_and(|v| v == OsStr::new("1")) {
        return None;
    }
    Some(target_dir.join(DEFAULT_CACHE_DIR_NAME))
}

pub(crate) fn apply_default_cargo_env(
    cmd: &mut Command,
    profile: Profile,
    target_dir: Option<&Path>,
) {
    if let Some(val) =
        default_cargo_incremental(profile, env::var_os(ENV_CARGO_INCREMENTAL).as_deref())
    {
        cmd.env(ENV_CARGO_INCREMENTAL, val);
    }
    if let Some(target_dir) = target_dir {
        if let Some(cache_dir) = resolve_default_cache_dir(
            target_dir,
            env::var_os(ENV_CACHE_DIR).as_deref(),
            env::var_os(ENV_CACHE_DISABLE).as_deref(),
        ) {
            // Cargo spawns `rustc` / `mires-link` in the workspace root rather than the caller's
            // CWD, so resolve relative `--target-dir` paths up front.
            let resolved = if cache_dir.is_relative() {
                env::current_dir()
                    .map(|cwd| cwd.join(&cache_dir))
                    .unwrap_or(cache_dir)
            } else {
                cache_dir
            };
            cmd.env(ENV_CACHE_DIR, resolved);
        }
    }
}

/// Collect currently set link-affecting environment overrides in deterministic order.
///
/// Derived from [`EnvKnob::ALL`] so `cargo-mires`'s link fingerprint (`mires_link_fp`) and
/// `cargo mires test`'s build fingerprint stay in lockstep with `mires-link` without invalidating
/// cached dependency `.rlib`s.
pub(crate) fn collect_link_env_overrides() -> Vec<(String, String)> {
    EnvKnob::ALL
        .iter()
        .copied()
        .filter(|knob| knob.affects_link_fingerprint())
        .filter_map(|knob| {
            let key = knob.name();
            env::var_os(key).map(|val| (key.to_owned(), val.to_string_lossy().into_owned()))
        })
        .collect()
}

/// Compute Cargo's dependency-wide build fingerprint (`--cfg mires_build_fp="..."`).
///
/// Intentionally hashes `dylib_sha256` (not `mires_link_sha256`) so rebuilding `mires-link`
/// or `runtime/shim.js` preserves cached dependency `.rlib`s and only relinks the program.
pub(crate) fn compute_build_fp(
    toolchain: &ToolchainInfo,
    panic: PanicMode,
    emit_args: &[String],
    cfgs: &[CfgSpec],
    codegen_units: u32,
) -> String {
    let sysroot = toolchain.sysroot_dir.to_string_lossy();
    let emit_joined = emit_args.join("\n");
    let cfgs_joined: String = cfgs
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    let cgu = format!("cgu={codegen_units}");
    fingerprint(&[
        toolchain.dylib_sha256.as_str(),
        sysroot.as_ref(),
        panic.as_str(),
        &emit_joined,
        &cfgs_joined,
        &cgu,
    ])
}

/// Compute Cargo's program-only link fingerprint (`--cfg mires_link_fp="..."`).
///
/// Hashes `mires_link_sha256` (which embeds `runtime/shim.js`), all linker args, and any
/// link-affecting environment overrides so Cargo never reuses stale `.artifacts.json` /
/// `.mjs` / `.d.mts` outputs when `mires-link` or the runtime shim changes.
pub(crate) fn compute_link_fp(
    toolchain: &ToolchainInfo,
    link_args: &[String],
    link_env_overrides: &[(String, String)],
) -> String {
    let link_joined = link_args.join("\n");
    let mut parts: Vec<String> = Vec::with_capacity(2 + link_env_overrides.len());
    parts.push(toolchain.mires_link_sha256.as_str().to_owned());
    parts.push(link_joined);
    for (key, value) in link_env_overrides {
        parts.push(format!("{key}={value}"));
    }
    let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
    fingerprint(&refs)
}

fn run_cargo_rustc(
    plan: &BuildPlan,
    toolchain: &ToolchainInfo,
    emit_args: &[String],
    link_args: &[String],
    record_file: &Path,
) -> Result<PathBuf> {
    let ctx = &plan.ctx;
    let wrapper_exe = env::current_exe()
        .map_err(|err| io_err("failed to locate current `cargo-mires` executable", err))?;

    let rustflags_env = target_rustflags_env_name(toolchain.target.name());
    let existing_rustflags = env::var(&rustflags_env).ok();
    let global_rustflags = env::var("RUSTFLAGS").ok();
    let effective = effective_cfgs(
        &ctx.config.cfgs,
        existing_rustflags.as_deref(),
        global_rustflags.as_deref(),
    );

    let profile = ctx.config.profile();
    let codegen_units = resolve_codegen_units(profile);
    let link_env_overrides = collect_link_env_overrides();
    let build_fp = compute_build_fp(
        toolchain,
        ctx.config.panic,
        emit_args,
        &effective,
        codegen_units,
    );
    let link_fp = compute_link_fp(toolchain, link_args, &link_env_overrides);

    let target_rustflags =
        build_target_rustflags(existing_rustflags.as_deref(), Some(&build_fp), &effective);

    let dev_checks = !ctx.config.mode.is_release();
    let wrapper_config_json = WrapperConfig {
        mode: WrapperMode::Build {
            codegen: CodegenConfig {
                backend: toolchain.dylib_path.clone(),
                producer: toolchain.dylib_sha256.clone(),
                overflow_checks: dev_checks,
                debug_assertions: dev_checks,
                codegen_units,
                emit_args: emit_args.to_vec(),
                link_args: link_args.to_vec(),
                mires_link: toolchain.mires_link_path.clone(),
            },
            record_file: Some(record_file.to_path_buf()),
        },
        target: toolchain.target.clone(),
        sysroot: toolchain.sysroot_dir.clone(),
        panic: ctx.config.panic,
        cfgs: effective,
        verbose: plan.verbose,
    }
    .to_env_json()?;

    let mut cmd = Command::new("cargo");
    cmd.arg(format!("+{}", toolchain.channel)).arg("rustc");
    if toolchain.target.is_json() {
        cmd.arg("-Z").arg("json-target-spec");
    }
    cmd.arg("--target")
        .arg(toolchain.target.rustc_arg().as_ref())
        .arg("--message-format=json-render-diagnostics")
        .arg("--manifest-path")
        .arg(&ctx.package.manifest_path)
        .arg("-p")
        .arg(&ctx.package.name);

    match &ctx.target {
        SelectedTarget::Lib { .. } => {
            cmd.arg("--lib").arg("--crate-type").arg("cdylib");
        }
        SelectedTarget::Bin { name } => {
            cmd.arg("--bin").arg(name);
        }
    }

    append_common_cargo_flags(&mut cmd, &plan.cargo, ctx.config.cargo_release());
    cmd.arg("--")
        .arg("--cfg")
        .arg(format!("mires_link_fp=\"{link_fp}\""));

    cmd.env_remove("RUSTUP_TOOLCHAIN")
        .env("RUSTC_WRAPPER", &wrapper_exe)
        .env(&rustflags_env, &target_rustflags)
        .env(wrapper::ENV_WRAPPER_ACTIVE, "1")
        .env(wrapper::ENV_WRAPPER_CONFIG, &wrapper_config_json)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    if plan.react_report && env::var_os("MIRES_REACT_REPORT").is_none() {
        cmd.env("MIRES_REACT_REPORT", "manifest");
    }

    let target_dir = plan
        .cargo
        .target_dir
        .as_deref()
        .unwrap_or(&ctx.target_directory);
    apply_default_cargo_env(&mut cmd, profile, Some(target_dir));

    let output = cmd
        .output()
        .map_err(|err| io_err("failed to invoke `cargo rustc`", err))?;

    if !output.status.success() {
        return Err(command_failed(
            "cargo rustc",
            format!("exited with {}", output.status),
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    extract_artifact_from_cargo_messages(&stdout, &ctx.package.id, &ctx.target).ok_or_else(|| {
        MiresError::Build(format!(
            "`cargo rustc` succeeded but no program artifact was reported for `{}` ({})",
            ctx.package.name,
            ctx.target.name()
        ))
    })
}

fn append_common_cargo_flags(cmd: &mut Command, cargo: &CargoSelection, cargo_release: bool) {
    if cargo_release {
        cmd.arg("--release");
    }
    if let Some(target_dir) = &cargo.target_dir {
        cmd.arg("--target-dir").arg(target_dir);
    }
    if cargo.no_default_features {
        cmd.arg("--no-default-features");
    }
    if cargo.all_features {
        cmd.arg("--all-features");
    }
    for feat in &cargo.features {
        cmd.arg("--features").arg(feat);
    }
}

/// Extract the primary compiled program artifact path from Cargo's JSON message stream.
pub fn extract_artifact_from_cargo_messages(
    stdout: &str,
    package_id: &str,
    target: &SelectedTarget,
) -> Option<PathBuf> {
    let mut fallback: Option<PathBuf> = None;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<CargoMessage>(trimmed) else {
            continue;
        };
        if msg.reason != "compiler-artifact" {
            continue;
        }

        let pkg_matches = msg.package_id == package_id
            || msg.target.as_ref().is_some_and(|t| t.name == target.name());
        if !pkg_matches {
            continue;
        }

        let target_matches = msg.target.as_ref().is_none_or(|t| match target {
            SelectedTarget::Lib { name } => {
                t.name == *name
                    && t.kind
                        .iter()
                        .any(|k| matches!(k.as_str(), "cdylib" | "dylib" | "lib"))
            }
            SelectedTarget::Bin { name } => t.name == *name && t.kind.iter().any(|k| k == "bin"),
        });

        let candidate = msg.executable.or_else(|| {
            msg.filenames
                .iter()
                .find(|p| is_program_artifact_file(p))
                .cloned()
        });

        if let Some(path) = candidate {
            if msg.package_id == package_id && target_matches {
                return Some(path);
            }
            fallback = Some(path);
        }
    }

    fallback
}

fn is_program_artifact_file(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("wasm" | "js" | "mjs")
    )
}

struct PrimaryJsOutput {
    out_js_path: PathBuf,
    out_js_name: String,
    out_map_name: String,
    out_dts_name: String,
    raw_artifact: PathBuf,
    prepended_use_client: bool,
    extra_files: Vec<PathBuf>,
}

/// Stateful publisher that stages compiled JS, dev-ESM `.parts/`, source maps, `.d.mts`,
/// external runtime shims, code-split chunks, crate-local JS assets, and `package.json`
/// into `ctx.config.out_dir`.
pub(crate) struct ArtifactPublisher<'a> {
    ctx: &'a PackageContext,
    toolchain: &'a ToolchainInfo,
    emitted: Vec<EmittedFile>,
    copied: BTreeSet<String>,
}

impl ArtifactPublisher<'_> {
    /// Publish a completed [`CompiledBuild`] into `out_dir`, consuming it by value.
    pub(crate) fn publish(compiled: CompiledBuild) -> Result<PublishedBuild> {
        let artifacts = ArtifactPublisher::publish_raw(
            &compiled.plan.ctx,
            &compiled.toolchain,
            &compiled.artifact_path,
            compiled.recorded_raw.as_deref(),
        )?;
        Ok(PublishedBuild {
            plan: compiled.plan,
            artifacts,
        })
    }
}

impl<'a> ArtifactPublisher<'a> {
    fn publish_raw(
        ctx: &'a PackageContext,
        toolchain: &'a ToolchainInfo,
        artifact_path: &Path,
        recorded_raw: Option<&Path>,
    ) -> Result<PublishedArtifacts> {
        let publisher = Self {
            ctx,
            toolchain,
            emitted: Vec::new(),
            copied: BTreeSet::new(),
        };
        publisher.publish_all(artifact_path, recorded_raw)
    }

    fn out_dir(&self) -> &Path {
        &self.ctx.config.out_dir
    }

    fn record_emitted(&mut self, path: PathBuf, relative_name: String, bytes: u64) {
        self.copied.insert(relative_name.clone());
        self.emitted.push(EmittedFile {
            path,
            relative_name,
            bytes,
        });
    }

    fn has_emitted(&self, relative_name: &str) -> bool {
        self.emitted
            .iter()
            .any(|f| f.relative_name == relative_name)
    }

    fn publish_all(
        mut self,
        artifact_path: &Path,
        recorded_raw: Option<&Path>,
    ) -> Result<PublishedArtifacts> {
        fs::create_dir_all(self.out_dir()).map_err(|err| {
            io_err(
                format!(
                    "failed to create output directory `{}`",
                    self.out_dir().display()
                ),
                err,
            )
        })?;

        let stem = artifact_path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                MiresError::Build(format!(
                    "artifact path `{}` has no valid UTF-8 file stem",
                    artifact_path.display()
                ))
            })?;

        let mut primary = self.publish_primary_js(artifact_path, recorded_raw, stem)?;
        let published_map = self.publish_primary_source_map(artifact_path, &primary)?;
        let (published_dts, emitted_dts_name) =
            self.publish_primary_dts(artifact_path, &primary)?;

        let manifest_src = find_artifact_manifest(&primary.raw_artifact, artifact_path);
        let (runtime_file, runtime_rel_name) =
            self.publish_external_runtime(&primary.raw_artifact, manifest_src.as_deref())?;

        // Always inspect the linker artifact manifest when present (even when no explicit
        // CLI/metadata chunks were configured) so auto-discovered `#[js_export(chunk = ...)]`
        // outputs and the deployment manifest itself are published to `out_dir`.
        let published_manifest = match manifest_src.as_deref() {
            Some(src_manifest) => Some(self.publish_manifest_and_chunks(
                src_manifest,
                &primary.raw_artifact,
                stem,
                runtime_rel_name.as_deref(),
            )?),
            None => None,
        };

        let (local_assets, local_asset_outputs) = if let Some(ref published) = published_manifest {
            self.publish_local_js_assets(&published.manifest)?
        } else {
            (Vec::new(), Vec::new())
        };
        primary.extra_files.extend(local_asset_outputs);
        primary.extra_files.sort();
        primary.extra_files.dedup();

        let package_json = if let Some(npm_config) = &self.ctx.config.npm {
            Some(self.publish_npm_package_json(
                npm_config,
                &primary.out_js_name,
                emitted_dts_name.as_deref(),
                published_manifest.as_ref(),
            )?)
        } else {
            None
        };

        Ok(PublishedArtifacts {
            emitted: self.emitted,
            program: primary.out_js_path,
            source_map: published_map,
            dts: published_dts,
            runtime_file,
            package_json,
            manifest: published_manifest,
            local_assets,
            extra_files: primary.extra_files,
        })
    }

    fn publish_primary_js(
        &mut self,
        artifact_path: &Path,
        recorded_raw: Option<&Path>,
        stem: &str,
    ) -> Result<PrimaryJsOutput> {
        let out_js_name = format!("{stem}.{}", self.ctx.config.format.extension());
        let out_map_name = format!("{out_js_name}.map");
        let out_dts_name = format!("{stem}.d.mts");

        let js_bytes = fs::read(artifact_path)
            .map_err(|err| io_err(format!("failed to read `{}`", artifact_path.display()), err))?;
        let raw_artifact = locate_raw_artifact(artifact_path, recorded_raw, &js_bytes);
        let src_parts_dir = find_parts_dir(&raw_artifact, artifact_path);
        let out_parts_name = format!("{stem}.parts");
        let rewrite_parts_from = src_parts_dir
            .as_deref()
            .and_then(|dir| dir.file_name().and_then(|n| n.to_str()))
            .filter(|src_name| *src_name != out_parts_name);

        let out_js_path = self.out_dir().join(&out_js_name);
        let mut prepended_use_client = false;
        let final_js_bytes = if self.ctx.config.source_map
            || self.ctx.config.use_client
            || rewrite_parts_from.is_some()
        {
            let mut js_text = String::from_utf8(js_bytes).map_err(|err| {
                MiresError::Build(format!(
                    "emitted JavaScript `{}` is not valid UTF-8: {err}",
                    artifact_path.display()
                ))
            })?;
            if let Some(from_dir) = rewrite_parts_from {
                js_text = rewrite_dev_parts_dir_imports(&js_text, from_dir, &out_parts_name);
            }
            if self.ctx.config.use_client
                && !js_imports_react_server(&js_text)
                && !js_text.starts_with("\"use client\"")
                && !js_text.starts_with("'use client'")
            {
                js_text = format!("\"use client\";\n{js_text}");
                prepended_use_client = true;
            }
            if self.ctx.config.source_map {
                js_text = rewrite_source_mapping_url(&js_text, &out_map_name);
            }
            js_text.into_bytes()
        } else {
            js_bytes
        };

        fs::write(&out_js_path, &final_js_bytes)
            .map_err(|err| io_err(format!("failed to write `{}`", out_js_path.display()), err))?;

        self.record_emitted(
            out_js_path.clone(),
            out_js_name.clone(),
            final_js_bytes.len() as u64,
        );

        let mut extra_files = Vec::new();
        if let Some(src_parts) = src_parts_dir {
            let out_parts_dir = self.out_dir().join(&out_parts_name);
            let (parts_bytes, part_paths) = publish_parts_dir(&src_parts, &out_parts_dir)?;
            extra_files.extend(part_paths);
            self.record_emitted(out_parts_dir, out_parts_name, parts_bytes);
        }

        Ok(PrimaryJsOutput {
            out_js_path,
            out_js_name,
            out_map_name,
            out_dts_name,
            raw_artifact,
            prepended_use_client,
            extra_files,
        })
    }

    fn publish_primary_source_map(
        &mut self,
        artifact_path: &Path,
        primary: &PrimaryJsOutput,
    ) -> Result<Option<PathBuf>> {
        if !self.ctx.config.source_map {
            return Ok(None);
        }
        let Some(src_map) = find_sidecar(&primary.raw_artifact, artifact_path, |p| {
            append_ext(p, ".map")
        }) else {
            return Ok(None);
        };
        let map_text = fs::read_to_string(&src_map).map_err(|err| {
            io_err(
                format!("failed to read source map `{}`", src_map.display()),
                err,
            )
        })?;
        let mut rewritten = rewrite_source_map_for_publish(
            &map_text,
            &primary.out_js_name,
            self.out_dir(),
            &self.ctx.workspace_root,
            self.ctx.config.npm.is_some(),
        )?;
        if primary.prepended_use_client {
            rewritten = shift_source_map_lines(&rewritten, 1)?;
        }
        let out_map_path = self.out_dir().join(&primary.out_map_name);
        fs::write(&out_map_path, rewritten.as_bytes()).map_err(|err| {
            io_err(
                format!("failed to write source map `{}`", out_map_path.display()),
                err,
            )
        })?;
        self.record_emitted(
            out_map_path.clone(),
            primary.out_map_name.clone(),
            rewritten.len() as u64,
        );
        Ok(Some(out_map_path))
    }

    fn publish_primary_dts(
        &mut self,
        artifact_path: &Path,
        primary: &PrimaryJsOutput,
    ) -> Result<(Option<PathBuf>, Option<String>)> {
        if !self.ctx.config.dts {
            return Ok((None, None));
        }
        let Some(src_dts) = find_sidecar(&primary.raw_artifact, artifact_path, |p| {
            p.with_extension("d.ts")
        }) else {
            return Ok((None, None));
        };
        let bytes = fs::read(&src_dts)
            .map_err(|err| io_err(format!("failed to read `{}`", src_dts.display()), err))?;
        let out_dts_path = self.out_dir().join(&primary.out_dts_name);
        fs::write(&out_dts_path, &bytes)
            .map_err(|err| io_err(format!("failed to write `{}`", out_dts_path.display()), err))?;
        self.record_emitted(
            out_dts_path.clone(),
            primary.out_dts_name.clone(),
            bytes.len() as u64,
        );
        Ok((Some(out_dts_path), Some(primary.out_dts_name.clone())))
    }

    fn publish_external_runtime(
        &mut self,
        raw_artifact: &Path,
        manifest_src: Option<&Path>,
    ) -> Result<(Option<PathBuf>, Option<String>)> {
        let Some(shim_rel) = external_shim_relative_path(&self.ctx.config) else {
            return Ok((None, None));
        };
        let manifest_path = manifest_src.ok_or_else(|| {
            MiresError::Build(format!(
                "external runtime requested, but no artifact manifest was found beside `{}`",
                raw_artifact.display()
            ))
        })?;
        let minify_shim = self.ctx.config.mode.is_release();
        let out_shim_path = publish_external_runtime_shim(
            &self.toolchain.mires_link_path,
            self.ctx.config.format,
            minify_shim,
            manifest_path,
            self.out_dir(),
            &shim_rel,
        )?;
        let shim_bytes = fs::metadata(&out_shim_path).map(|m| m.len()).unwrap_or(0);
        self.record_emitted(out_shim_path.clone(), shim_rel.clone(), shim_bytes);
        Ok((Some(out_shim_path), Some(shim_rel)))
    }

    fn publish_npm_package_json(
        &mut self,
        npm_config: &ResolvedNpmConfig,
        out_js_name: &str,
        emitted_dts_name: Option<&str>,
        manifest: Option<&PublishedManifest>,
    ) -> Result<PathBuf> {
        self.copy_npm_docs_and_license()?;
        let out_dir = self.out_dir();
        let chunks = manifest.map_or(&[][..], |m| m.chunks.as_slice());
        let external_imports = manifest.map_or(&[][..], |m| m.external_imports.as_slice());
        let rel_files: Vec<String> = self
            .emitted
            .iter()
            .filter(|f| !f.relative_name.ends_with(".artifacts.json"))
            .map(|f| f.relative_name.clone())
            .collect();
        let owned_chunks: Vec<(String, String, Option<String>)> = chunks
            .iter()
            .filter(|chunk| !chunk.kind.is_shared())
            .filter_map(|chunk| {
                let entry_file = chunk
                    .path
                    .strip_prefix(out_dir)
                    .ok()
                    .and_then(|p| p.to_str())?
                    .replace('\\', "/");
                let dts_file = chunk
                    .dts
                    .as_ref()
                    .and_then(|p| p.strip_prefix(out_dir).ok())
                    .and_then(|p| p.to_str())
                    .map(|s| s.replace('\\', "/"));
                Some((chunk.name.clone(), entry_file, dts_file))
            })
            .collect();
        let npm_chunks: Vec<NpmChunkExport<'_>> = owned_chunks
            .iter()
            .map(|(name, entry_file, dts_file)| NpmChunkExport {
                name: name.as_str(),
                entry_file: entry_file.as_str(),
                dts_file: dts_file.as_deref(),
            })
            .collect();
        let local_versions = npm::read_local_package_versions(&[
            &self.ctx.package.manifest_dir,
            &self.ctx.workspace_root,
        ]);
        let pkg_path = npm::write_package_json(
            out_dir,
            &NpmPackageInput {
                name: &self.ctx.package.name,
                version: &self.ctx.package.version,
                description: self.ctx.package.description.as_deref(),
                license: self.ctx.package.license.as_deref(),
                repository: self.ctx.package.repository.as_deref(),
                homepage: self.ctx.package.homepage.as_deref(),
                keywords: &self.ctx.package.keywords,
                format: self.ctx.config.format,
                entry_file: out_js_name,
                dts_file: emitted_dts_name,
                chunks: &npm_chunks,
                files: &rel_files,
                external_imports,
                npm_config: Some(npm_config),
                local_versions: (!local_versions.is_empty()).then_some(&local_versions),
            },
        )?;
        let pkg_bytes = fs::metadata(&pkg_path).map(|m| m.len()).unwrap_or(0);
        self.record_emitted(pkg_path.clone(), "package.json".to_owned(), pkg_bytes);
        Ok(pkg_path)
    }

    fn copy_npm_docs_and_license(&mut self) -> Result<()> {
        let mut readme_candidates = Vec::new();
        if let Some(readme) = &self.ctx.package.readme {
            let p = PathBuf::from(readme);
            readme_candidates.push(if p.is_absolute() {
                p
            } else {
                self.ctx.package.manifest_dir.join(p)
            });
        }
        readme_candidates.push(self.ctx.package.manifest_dir.join("README.md"));
        readme_candidates.push(self.ctx.workspace_root.join("README.md"));
        self.copy_first_npm_doc(&readme_candidates, "README.md")?;

        for license_name in ["LICENSE", "LICENSE.md", "LICENSE-MIT", "LICENSE-APACHE"] {
            let candidates = [
                self.ctx.package.manifest_dir.join(license_name),
                self.ctx.workspace_root.join(license_name),
            ];
            self.copy_first_npm_doc(&candidates, license_name)?;
        }
        Ok(())
    }

    fn copy_first_npm_doc(&mut self, candidates: &[PathBuf], dst_name: &str) -> Result<()> {
        if self.has_emitted(dst_name) {
            return Ok(());
        }
        let Some(src) = candidates.iter().find(|p| p.is_file()) else {
            return Ok(());
        };
        let dst = self.out_dir().join(dst_name);
        if !same_existing_file(src, &dst) {
            fs::copy(src, &dst).map_err(|err| {
                io_err(
                    format!("failed to copy `{}` to `{}`", src.display(), dst.display()),
                    err,
                )
            })?;
        }
        let bytes = fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
        self.record_emitted(dst, dst_name.to_owned(), bytes);
        Ok(())
    }

    fn publish_local_js_assets(
        &mut self,
        doc: &ArtifactManifest,
    ) -> Result<(Vec<PathBuf>, Vec<PathBuf>)> {
        let known_emitted: BTreeSet<String> = self
            .emitted
            .iter()
            .map(|file| file.relative_name.clone())
            .collect();
        let candidates = extract_local_asset_candidates(doc, &known_emitted);
        let mut local_assets = Vec::new();
        let mut published_outputs = Vec::new();

        for rel in candidates {
            let root_candidate = self.ctx.package.manifest_dir.join(&rel);
            let src = if root_candidate.is_file() {
                Some(root_candidate)
            } else {
                let src_candidate = self.ctx.package.manifest_dir.join("src").join(&rel);
                src_candidate.is_file().then_some(src_candidate)
            };
            let Some(src) = src else {
                continue;
            };

            let dst = self.out_dir().join(&rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).map_err(|err| {
                    io_err(format!("failed to create `{}`", parent.display()), err)
                })?;
            }
            if !same_existing_file(&src, &dst) {
                fs::copy(&src, &dst).map_err(|err| {
                    io_err(
                        format!(
                            "failed to copy crate-local JS asset `{}` to `{}`",
                            src.display(),
                            dst.display()
                        ),
                        err,
                    )
                })?;
            }
            let bytes = fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
            published_outputs.push(dst.clone());
            self.record_emitted(dst, rel, bytes);
            local_assets.push(src);
        }

        Ok((local_assets, published_outputs))
    }

    fn publish_manifest_and_chunks(
        &mut self,
        manifest_src: &Path,
        raw_artifact: &Path,
        stem: &str,
        runtime_rel_name: Option<&str>,
    ) -> Result<PublishedManifest> {
        let raw_bytes = fs::read(manifest_src)
            .map_err(|err| io_err(format!("failed to read `{}`", manifest_src.display()), err))?;
        let doc: ArtifactManifest = serde_json::from_slice(&raw_bytes).map_err(|err| {
            MiresError::Build(format!(
                "failed to decode artifact manifest `{}`: {err}",
                manifest_src.display()
            ))
        })?;
        let external_imports = extract_external_imports(&doc);

        let out_manifest_name = format!("{stem}.artifacts.json");
        let out_manifest_path = self.out_dir().join(&out_manifest_name);
        if !same_existing_file(manifest_src, &out_manifest_path) {
            fs::write(&out_manifest_path, &raw_bytes).map_err(|err| {
                io_err(
                    format!("failed to write manifest `{}`", out_manifest_path.display()),
                    err,
                )
            })?;
        }
        self.record_emitted(
            out_manifest_path.clone(),
            out_manifest_name,
            raw_bytes.len() as u64,
        );

        let Some(src_dir) = manifest_src.parent() else {
            return Ok(PublishedManifest {
                manifest_path: out_manifest_path,
                manifest: doc,
                chunks: Vec::new(),
                external_imports,
            });
        };

        let raw_name = raw_artifact.file_name().and_then(|n| n.to_str());
        let raw_map_name = raw_name.map(|n| format!("{n}.map"));
        let raw_dts_name = raw_artifact
            .with_extension("d.ts")
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_owned);

        let entry_name_by_program: BTreeMap<&str, &str> = doc
            .entries
            .iter()
            .map(|(entry_name, entry)| (entry.program.as_str(), entry_name.as_str()))
            .collect();

        let mut shifted_maps: BTreeSet<String> = BTreeSet::new();
        let mut rewritten_chunks: BTreeMap<String, (u64, Sha256Hex)> = BTreeMap::new();

        for (name, artifact_doc) in &doc.artifacts {
            if Some(name.as_str()) == raw_name
                || raw_map_name.as_deref() == Some(name.as_str())
                || raw_dts_name.as_deref() == Some(name.as_str())
                || runtime_rel_name == Some(name.as_str())
                || (!self.ctx.config.source_map && name.ends_with(".map"))
                || (!self.ctx.config.dts && (name.ends_with(".d.ts") || name.ends_with(".d.mts")))
            {
                continue;
            }
            let is_js_chunk = Path::new(name)
                .extension()
                .and_then(OsStr::to_str)
                .is_some_and(|ext| matches!(ext, "js" | "mjs"));

            if is_js_chunk {
                let chunk_name = entry_name_by_program.get(name.as_str()).copied();
                if let Some((prepended, bytes_len, sha)) =
                    self.publish_chunk_js_artifact(src_dir, name, chunk_name, artifact_doc)?
                {
                    if prepended {
                        if let Some(map_name) = artifact_doc.source_map.as_deref() {
                            shifted_maps.insert(map_name.to_owned());
                        }
                        rewritten_chunks.insert(name.clone(), (bytes_len, sha));
                    }
                }
            } else {
                self.copy_extra_artifact(src_dir, name)?;
            }

            if let Some(map_name) = artifact_doc.source_map.as_deref() {
                if self.ctx.config.source_map {
                    let shift_lines = usize::from(shifted_maps.contains(map_name));
                    self.publish_chunk_source_map(src_dir, map_name, name, shift_lines)?;
                }
            }
            if let Some(dts_name) = artifact_doc.declarations.as_deref() {
                if self.ctx.config.dts {
                    self.copy_extra_artifact(src_dir, dts_name)?;
                }
            }
        }

        let chunks = extract_published_chunks(
            &doc,
            raw_name,
            self.out_dir(),
            &rewritten_chunks,
            self.ctx.config.source_map,
            self.ctx.config.dts,
        )?;
        Ok(PublishedManifest {
            manifest_path: out_manifest_path,
            manifest: doc,
            chunks,
            external_imports,
        })
    }

    fn publish_chunk_js_artifact(
        &mut self,
        src_dir: &Path,
        rel_name: &str,
        chunk_name: Option<&str>,
        artifact_doc: &Artifact,
    ) -> Result<Option<(bool, u64, Sha256Hex)>> {
        if !self.copied.insert(rel_name.to_owned()) {
            return Ok(None);
        }
        let src = src_dir.join(rel_name);
        if !src.is_file() {
            return Ok(None);
        }
        let dst = self.out_dir().join(rel_name);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
        }
        let raw_bytes = fs::read(&src)
            .map_err(|err| io_err(format!("failed to read `{}`", src.display()), err))?;

        let mut prepended = false;
        let final_bytes = if self.ctx.config.use_client {
            if let Ok(mut text) = String::from_utf8(raw_bytes.clone()) {
                if chunk_should_emit_use_client(chunk_name, artifact_doc, &text)
                    && !text.starts_with("\"use client\"")
                    && !text.starts_with("'use client'")
                {
                    text = format!("\"use client\";\n{text}");
                    prepended = true;
                }
                text.into_bytes()
            } else {
                raw_bytes
            }
        } else {
            raw_bytes
        };

        if prepended || !same_existing_file(&src, &dst) {
            fs::write(&dst, &final_bytes)
                .map_err(|err| io_err(format!("failed to write `{}`", dst.display()), err))?;
        }
        let bytes_len = final_bytes.len() as u64;
        let sha = mires_config::sha256_bytes(&final_bytes);
        self.record_emitted(dst, rel_name.to_owned(), bytes_len);
        Ok(Some((prepended, bytes_len, sha)))
    }

    fn publish_chunk_source_map(
        &mut self,
        src_dir: &Path,
        map_rel_name: &str,
        chunk_js_name: &str,
        shift_lines: usize,
    ) -> Result<()> {
        if !self.copied.insert(map_rel_name.to_owned()) {
            return Ok(());
        }
        let src = src_dir.join(map_rel_name);
        if !src.is_file() {
            return Ok(());
        }
        let dst = self.out_dir().join(map_rel_name);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
        }
        let map_text = fs::read_to_string(&src).map_err(|err| {
            io_err(
                format!("failed to read source map `{}`", src.display()),
                err,
            )
        })?;
        let mut rewritten = rewrite_source_map_for_publish(
            &map_text,
            chunk_js_name,
            self.out_dir(),
            &self.ctx.workspace_root,
            self.ctx.config.npm.is_some(),
        )?;
        if shift_lines > 0 {
            rewritten = shift_source_map_lines(&rewritten, shift_lines)?;
        }
        fs::write(&dst, rewritten.as_bytes()).map_err(|err| {
            io_err(
                format!("failed to write source map `{}`", dst.display()),
                err,
            )
        })?;
        self.record_emitted(dst, map_rel_name.to_owned(), rewritten.len() as u64);
        Ok(())
    }

    fn copy_extra_artifact(&mut self, src_dir: &Path, rel_name: &str) -> Result<()> {
        if !self.copied.insert(rel_name.to_owned()) {
            return Ok(());
        }
        let src = src_dir.join(rel_name);
        if !src.is_file() {
            return Ok(());
        }
        let dst = self.out_dir().join(rel_name);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
        }
        let bytes = fs::read(&src)
            .map_err(|err| io_err(format!("failed to read `{}`", src.display()), err))?;
        if !same_existing_file(&src, &dst) {
            fs::write(&dst, &bytes)
                .map_err(|err| io_err(format!("failed to write `{}`", dst.display()), err))?;
        }
        self.record_emitted(dst, rel_name.to_owned(), bytes.len() as u64);
        Ok(())
    }
}

#[cfg(test)]
fn publish_artifacts(
    ctx: &PackageContext,
    toolchain: &ToolchainInfo,
    artifact_path: &Path,
    recorded_raw: Option<&Path>,
) -> Result<PublishedArtifacts> {
    ArtifactPublisher::publish_raw(ctx, toolchain, artifact_path, recorded_raw)
}

fn publish_external_runtime_shim(
    mires_link: &Path,
    format: OutputFormat,
    minify: bool,
    manifest_path: &Path,
    out_dir: &Path,
    shim_rel: &str,
) -> Result<PathBuf> {
    let manifest_dir = manifest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let staged_shim_path = manifest_dir.join(shim_rel);
    emit_external_runtime(mires_link, format, minify, manifest_path, &staged_shim_path)?;

    let out_shim_path = out_dir.join(shim_rel);
    if let Some(parent) = out_shim_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
    }
    if !same_existing_file(&staged_shim_path, &out_shim_path) {
        fs::copy(&staged_shim_path, &out_shim_path).map_err(|err| {
            io_err(
                format!(
                    "failed to copy emitted runtime `{}` to `{}`",
                    staged_shim_path.display(),
                    out_shim_path.display()
                ),
                err,
            )
        })?;
    }
    Ok(out_shim_path)
}

fn same_existing_file(a: &Path, b: &Path) -> bool {
    b.exists() && fs::canonicalize(a).ok() == fs::canonicalize(b).ok()
}

pub(crate) fn emit_external_runtime(
    mires_link: &Path,
    format: OutputFormat,
    minify: bool,
    manifest_path: &Path,
    out_shim_path: &Path,
) -> Result<()> {
    let _ = format;
    let mut cmd = Command::new(mires_link);
    cmd.arg("--emit-runtime").arg("--module");
    if minify {
        cmd.arg("--minify");
    }
    cmd.arg("--manifest")
        .arg(manifest_path)
        .arg(out_shim_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let output = cmd.output().map_err(|err| {
        io_err(
            format!(
                "failed to invoke `{}` for `--emit-runtime`",
                mires_link.display()
            ),
            err,
        )
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(command_failed(
            "mires-link --emit-runtime",
            format!(
                "({}) {}",
                output.status,
                if stderr.is_empty() {
                    "no diagnostic output"
                } else {
                    &stderr
                }
            ),
        ));
    }
    Ok(())
}

/// Returns the relative output path when `shim_module` refers to a safe local `./` file to emit.
///
/// Bare external specifiers (e.g. `solid-js/web`, `@scope/runtime`) and invalid or escaping relative
/// paths (empty, backslashes, `.`/`..`, or non-normal components) return `None` so local shim
/// emission is cleanly skipped.
fn external_shim_relative_path(config: &ResolvedBuildConfig) -> Option<String> {
    config
        .runtime
        .shim_module()
        .and_then(external_shim_relative_path_str)
}

pub(crate) fn external_shim_relative_path_str(shim_module: &str) -> Option<String> {
    SafeRelPath::parse_dot_slash(shim_module).map(SafeRelPath::into_string)
}

/// Locate the actual output path `rustc` / `mires-link` wrote (inside `deps/` or
/// Cargo 1.102+'s `build/<pkg>/<hash>/out/`), where `.map`, `.d.ts`, and `.artifacts.json`
/// sidecars reside.
fn locate_raw_artifact(
    uplifted: &Path,
    recorded_raw: Option<&Path>,
    uplifted_bytes: &[u8],
) -> PathBuf {
    if let Some(raw) = recorded_raw {
        if raw.is_file() {
            return raw.to_path_buf();
        }
    }

    if has_any_sidecar(uplifted) {
        return uplifted.to_path_buf();
    }

    let (Some(parent), Some(file_name)) = (uplifted.parent(), uplifted.file_name()) else {
        return uplifted.to_path_buf();
    };
    let stem = uplifted.file_stem().and_then(|s| s.to_str());
    let crate_stem = stem.map(|s| s.replace('-', "_"));
    let ext = uplifted.extension().and_then(|s| s.to_str());

    let mut best_match: Option<((u8, SystemTime), PathBuf)> = None;
    for dir in collect_cargo_artifact_dirs(parent) {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let candidate = entry.path();
            if !candidate.is_file() {
                continue;
            }
            let Some(name) = candidate.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let is_exact_bare =
                stem.is_some_and(|s| name == s) || crate_stem.as_deref().is_some_and(|s| name == s);
            let cand_ext = candidate.extension().and_then(|e| e.to_str());
            let cand_stem = candidate.file_stem().and_then(|s| s.to_str());
            let is_exact_ext = cand_ext == ext
                && (stem.is_some_and(|s| cand_stem == Some(s))
                    || crate_stem.as_deref().is_some_and(|s| cand_stem == Some(s)));
            let is_prefixed = stem.is_some_and(|s| {
                name.starts_with(s) && name.as_bytes().get(s.len()) == Some(&b'-')
            }) || crate_stem.as_deref().is_some_and(|s| {
                name.starts_with(s) && name.as_bytes().get(s.len()) == Some(&b'-')
            });
            let is_bare = is_exact_bare || cand_ext.is_none();
            let matches_name = is_exact_bare
                || is_exact_ext
                || (is_prefixed && (cand_ext.is_none() || cand_ext == ext));
            if !matches_name {
                continue;
            }
            if !fs::read(&candidate).is_ok_and(|bytes| bytes == uplifted_bytes) {
                continue;
            }
            let rank = match (has_any_sidecar(&candidate), is_bare) {
                (true, true) => 4,
                (true, false) => 3,
                (false, true) => 2,
                (false, false) => 1,
            };
            let modified = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(UNIX_EPOCH);
            let key = (rank, modified);
            if best_match
                .as_ref()
                .is_none_or(|(best_key, best_p)| (key, &candidate) > (*best_key, best_p))
            {
                best_match = Some((key, candidate));
            }
        }
    }

    if let Some((_, found)) = best_match {
        return found;
    }

    let deps_dir = parent.join("deps");
    if let Some(stem) = stem {
        let bare_candidates = [deps_dir.join(stem), deps_dir.join(stem.replace('-', "_"))];
        for candidate in bare_candidates {
            if candidate.is_file() && has_any_sidecar(&candidate) {
                return candidate;
            }
        }
    }
    let direct_dep = deps_dir.join(file_name);
    if direct_dep.is_file() {
        return direct_dep;
    }

    uplifted.to_path_buf()
}

fn has_any_sidecar(path: &Path) -> bool {
    append_ext(path, ".map").is_file()
        || path.with_extension("d.ts").is_file()
        || append_ext(path, ".artifacts.json").is_file()
        || parts_dir_for(path).is_some_and(|dir| dir.is_dir())
}

fn parts_dir_for(path: &Path) -> Option<PathBuf> {
    let parent = path.parent()?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())?;
    Some(parent.join(format!("{stem}.parts")))
}

fn find_parts_dir(raw: &Path, uplifted: &Path) -> Option<PathBuf> {
    if let Some(primary) = parts_dir_for(raw) {
        if primary.is_dir() {
            return Some(primary);
        }
    }
    if let Some(fallback) = parts_dir_for(uplifted) {
        if fallback.is_dir() {
            return Some(fallback);
        }
    }
    None
}

fn publish_parts_dir(src_dir: &Path, dst_dir: &Path) -> Result<(u64, Vec<PathBuf>)> {
    let mut src_files: BTreeMap<OsString, PathBuf> = BTreeMap::new();
    let entries = fs::read_dir(src_dir).map_err(|err| {
        io_err(
            format!("failed to read dev parts directory `{}`", src_dir.display()),
            err,
        )
    })?;
    for entry in entries {
        let entry = entry.map_err(|err| {
            io_err(
                format!(
                    "failed to iterate dev parts directory `{}`",
                    src_dir.display()
                ),
                err,
            )
        })?;
        let file_type = entry.file_type().map_err(|err| {
            io_err(
                format!("failed to inspect `{}`", entry.path().display()),
                err,
            )
        })?;
        if file_type.is_file() {
            src_files.insert(entry.file_name(), entry.path());
        }
    }

    if same_existing_file(src_dir, dst_dir) {
        let mut total_bytes = 0u64;
        let mut paths = Vec::with_capacity(src_files.len());
        for src_path in src_files.values() {
            total_bytes += fs::metadata(src_path).map(|m| m.len()).unwrap_or(0);
            paths.push(src_path.clone());
        }
        return Ok((total_bytes, paths));
    }

    fs::create_dir_all(dst_dir).map_err(|err| {
        io_err(
            format!(
                "failed to create dev parts directory `{}`",
                dst_dir.display()
            ),
            err,
        )
    })?;

    let mut total_bytes = 0u64;
    let mut published_paths = Vec::with_capacity(src_files.len());
    for (name, src_path) in &src_files {
        let dst_path = dst_dir.join(name);
        total_bytes += copy_if_changed_file(src_path, &dst_path)?;
        published_paths.push(dst_path);
    }

    let existing = fs::read_dir(dst_dir).map_err(|err| {
        io_err(
            format!("failed to read dev parts directory `{}`", dst_dir.display()),
            err,
        )
    })?;
    for entry in existing {
        let entry = entry.map_err(|err| {
            io_err(
                format!(
                    "failed to iterate dev parts directory `{}`",
                    dst_dir.display()
                ),
                err,
            )
        })?;
        if src_files.contains_key(&entry.file_name()) {
            continue;
        }
        let stale = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|err| io_err(format!("failed to inspect `{}`", stale.display()), err))?;
        if file_type.is_dir() {
            fs::remove_dir_all(&stale).map_err(|err| {
                io_err(
                    format!("failed to remove stale directory `{}`", stale.display()),
                    err,
                )
            })?;
        } else {
            fs::remove_file(&stale).map_err(|err| {
                io_err(
                    format!("failed to remove stale file `{}`", stale.display()),
                    err,
                )
            })?;
        }
    }

    Ok((total_bytes, published_paths))
}

fn copy_if_changed_file(src: &Path, dst: &Path) -> Result<u64> {
    let src_meta = fs::metadata(src)
        .map_err(|err| io_err(format!("failed to stat `{}`", src.display()), err))?;
    let src_len = src_meta.len();
    if let Ok(dst_meta) = fs::metadata(dst) {
        if dst_meta.is_file() && dst_meta.len() == src_len {
            if let (Ok(src_mtime), Ok(dst_mtime)) = (src_meta.modified(), dst_meta.modified()) {
                if dst_mtime > src_mtime {
                    return Ok(src_len);
                }
            }
            let src_bytes = fs::read(src)
                .map_err(|err| io_err(format!("failed to read `{}`", src.display()), err))?;
            let dst_bytes = fs::read(dst)
                .map_err(|err| io_err(format!("failed to read `{}`", dst.display()), err))?;
            if src_bytes == dst_bytes {
                return Ok(src_len);
            }
            fs::write(dst, &src_bytes)
                .map_err(|err| io_err(format!("failed to write `{}`", dst.display()), err))?;
            return Ok(src_len);
        }
    }
    fs::copy(src, dst).map_err(|err| {
        io_err(
            format!("failed to copy `{}` to `{}`", src.display(), dst.display()),
            err,
        )
    })?;
    Ok(src_len)
}

fn find_sidecar<F>(raw: &Path, uplifted: &Path, derive: F) -> Option<PathBuf>
where
    F: Fn(&Path) -> PathBuf,
{
    let primary = derive(raw);
    if primary.is_file() {
        return Some(primary);
    }
    let fallback = derive(uplifted);
    fallback.is_file().then_some(fallback)
}

fn find_artifact_manifest(raw: &Path, uplifted: &Path) -> Option<PathBuf> {
    find_single_artifact_manifest(raw).or_else(|| find_single_artifact_manifest(uplifted))
}

#[derive(Clone, Debug)]
struct PublishedManifest {
    manifest_path: PathBuf,
    manifest: ArtifactManifest,
    chunks: Vec<JsonChunkInfo>,
    external_imports: Vec<String>,
}

/// Extract unique external bare/non-local import specifiers from a linker `.artifacts.json`
/// manifest, sorted and deduplicated.
///
/// Inspects every artifact's `imports` map and collects specifiers whose mapped target is
/// `null`, excluding relative (`./` / `../`) chunk, runtime, and local asset imports.
pub fn extract_external_imports(doc: &ArtifactManifest) -> Vec<String> {
    let mut external = BTreeSet::new();
    for artifact in doc.artifacts.values() {
        for (specifier, target) in &artifact.imports {
            if target.is_none()
                && !specifier.is_empty()
                && !specifier.starts_with("./")
                && !specifier.starts_with("../")
            {
                external.insert(specifier.clone());
            }
        }
    }
    external.into_iter().collect()
}

/// Extract safe relative paths (e.g. `"helper.js"`, `"sub/util.mjs"`) for `./...` imports in
/// `manifest.artifacts[*].imports` that are not already known emitted files in `out_dir`.
pub fn extract_local_asset_candidates(
    doc: &ArtifactManifest,
    known_emitted: &BTreeSet<String>,
) -> Vec<String> {
    let mut candidates = BTreeSet::new();
    for artifact in doc.artifacts.values() {
        for (specifier, target) in &artifact.imports {
            if target.is_some() {
                continue;
            }
            let Some(rel) = external_shim_relative_path_str(specifier) else {
                continue;
            };
            if known_emitted.contains(&rel)
                || rel
                    .split('/')
                    .next()
                    .is_some_and(|first| known_emitted.contains(first))
                || doc.artifacts.contains_key(&rel)
            {
                continue;
            }
            candidates.insert(rel);
        }
    }
    candidates.into_iter().collect()
}

fn merge_dep_files(base: Vec<PathBuf>, local_assets: &[PathBuf]) -> Vec<PathBuf> {
    let mut merged: BTreeSet<PathBuf> = base.into_iter().collect();
    merged.extend(local_assets.iter().cloned());
    merged.into_iter().collect()
}

fn is_react_server_specifier(spec: &str) -> bool {
    spec == "react-dom/server"
        || spec.starts_with("react-dom/server.")
        || spec.starts_with("react-dom/server/")
}

fn is_react_client_specifier(spec: &str) -> bool {
    spec == "react"
        || spec.starts_with("react/")
        || spec == "react-dom"
        || spec == "react-dom/client"
}

fn js_imports_react_server(js_text: &str) -> bool {
    js_text.contains("\"react-dom/server") || js_text.contains("'react-dom/server")
}

/// Returns `true` if a code-split chunk should receive a `"use client";` directive when
/// `--use-client` is enabled: only chunks importing React client APIs, never `ssr` chunks.
pub(crate) fn chunk_should_emit_use_client(
    chunk_name: Option<&str>,
    artifact_doc: &Artifact,
    js_text: &str,
) -> bool {
    if chunk_name.is_some_and(|name| name.eq_ignore_ascii_case("ssr")) {
        return false;
    }
    if artifact_doc
        .imports
        .keys()
        .any(|spec| is_react_server_specifier(spec))
        || js_imports_react_server(js_text)
    {
        return false;
    }
    artifact_doc
        .imports
        .keys()
        .any(|spec| is_react_client_specifier(spec))
        || js_text.contains("\"react\"")
        || js_text.contains("'react'")
        || js_text.contains("\"react/")
        || js_text.contains("'react/")
        || js_text.contains("\"react-dom/client\"")
        || js_text.contains("'react-dom/client'")
}

fn extract_published_chunks(
    doc: &ArtifactManifest,
    raw_name: Option<&str>,
    out_dir: &Path,
    rewritten_chunks: &BTreeMap<String, (u64, Sha256Hex)>,
    include_source_map: bool,
    include_dts: bool,
) -> Result<Vec<JsonChunkInfo>> {
    let mut chunks = Vec::new();
    for (name, entry) in &doc.entries {
        let prog_rel = entry.program.as_str();
        if raw_name == Some(prog_rel) {
            continue;
        }
        let path = out_dir.join(prog_rel);
        if !path.is_file() {
            continue;
        }
        let kind = entry.kind;
        let art = doc.artifacts.get(prog_rel);

        let source_map = if include_source_map {
            art.and_then(|a| a.source_map.as_deref())
                .map(|rel| out_dir.join(rel))
                .filter(|p| p.is_file())
        } else {
            None
        };

        let dts = if include_dts {
            art.and_then(|a| a.declarations.as_deref())
                .map(|rel| out_dir.join(rel))
                .filter(|p| p.is_file())
        } else {
            None
        };

        let (bytes, sha256) = if let Some((b, h)) = rewritten_chunks.get(prog_rel) {
            (*b, h.clone())
        } else if let Some(a) = art {
            (a.bytes, a.sha256.clone())
        } else {
            let raw = fs::read(&path)
                .map_err(|err| io_err(format!("failed to read chunk `{}`", path.display()), err))?;
            (raw.len() as u64, mires_config::sha256_bytes(&raw))
        };

        chunks.push(JsonChunkInfo {
            name: name.clone(),
            kind,
            path,
            source_map,
            dts,
            sha256,
            bytes,
        });
    }
    Ok(chunks)
}

/// Rewrite `./<from_dir>/` specifiers inside a dev-ESM entry barrel to `./<to_dir>/`.
pub fn rewrite_dev_parts_dir_imports(js: &str, from_dir: &str, to_dir: &str) -> String {
    if from_dir == to_dir {
        return js.to_owned();
    }
    let dq_from = format!("\"./{from_dir}/");
    let dq_to = format!("\"./{to_dir}/");
    let sq_from = format!("'./{from_dir}/");
    let sq_to = format!("'./{to_dir}/");
    js.replace(&dq_from, &dq_to).replace(&sq_from, &sq_to)
}

/// Rewrite a trailing `//# sourceMappingURL=...` comment to point at `new_map_name`.
pub fn rewrite_source_mapping_url(js: &str, new_map_name: &str) -> String {
    const PREFIX: &str = "//# sourceMappingURL=";
    let trimmed = js.trim_end_matches(['\r', '\n']);
    let trailing_newlines = &js[trimmed.len()..];

    let Some(last_line_start) = trimmed.rfind('\n').map_or(Some(0), |pos| Some(pos + 1)) else {
        return js.to_owned();
    };
    let last_line = &trimmed[last_line_start..];
    if !last_line.starts_with(PREFIX) {
        return js.to_owned();
    }

    let mut out = String::with_capacity(js.len() + new_map_name.len());
    out.push_str(&trimmed[..last_line_start]);
    out.push_str(PREFIX);
    out.push_str(new_map_name);
    out.push_str(trailing_newlines);
    out
}

/// Rewrite a source map for publication into `out_dir`: updates `"file"`, resolves workspace
/// `"sources"` relative to `out_dir` (and redacts external absolute local paths), and optionally
/// strips `sourcesContent` for npm packages.
pub fn rewrite_source_map_for_publish(
    map_json: &str,
    new_js_file: &str,
    out_dir: &Path,
    workspace_root: &Path,
    strip_sources_content: bool,
) -> Result<String> {
    let mut value: serde_json::Value = serde_json::from_str(map_json)
        .map_err(|err| MiresError::Build(format!("failed to parse source map JSON: {err}")))?;
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "file".to_owned(),
            serde_json::Value::String(new_js_file.to_owned()),
        );
        if let Some(sources) = obj.get_mut("sources").and_then(|v| v.as_array_mut()) {
            for entry in sources.iter_mut() {
                if let Some(raw) = entry.as_str() {
                    let normalized = normalize_source_map_entry(raw, out_dir, workspace_root);
                    *entry = serde_json::Value::String(normalized);
                }
            }
        }
        if strip_sources_content {
            obj.remove("sourcesContent");
        }
    }
    serde_json::to_string(&value).map_err(|err| {
        MiresError::Build(format!(
            "failed to serialize updated source map JSON: {err}"
        ))
    })
}

fn shift_source_map_lines(map_json: &str, lines: usize) -> Result<String> {
    if lines == 0 {
        return Ok(map_json.to_owned());
    }
    let mut value: serde_json::Value = serde_json::from_str(map_json)
        .map_err(|err| MiresError::Build(format!("failed to parse source map JSON: {err}")))?;
    if let Some(mappings) = value
        .as_object()
        .and_then(|obj| obj.get("mappings"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
    {
        if let Some(obj) = value.as_object_mut() {
            obj.insert(
                "mappings".to_owned(),
                serde_json::Value::String(format!("{}{mappings}", ";".repeat(lines))),
            );
        }
    }
    serde_json::to_string(&value).map_err(|err| {
        MiresError::Build(format!(
            "failed to serialize updated source map JSON: {err}"
        ))
    })
}

fn normalize_source_map_entry(raw: &str, out_dir: &Path, workspace_root: &Path) -> String {
    if raw.starts_with('<') || raw.contains("://") {
        return raw.to_owned();
    }
    let posix_raw = raw.replace('\\', "/");
    let candidate = Path::new(raw);
    let looks_windows_abs = posix_raw.len() >= 3
        && posix_raw.as_bytes()[0].is_ascii_alphabetic()
        && posix_raw.as_bytes()[1] == b':'
        && posix_raw.as_bytes()[2] == b'/';
    let is_abs = candidate.is_absolute() || posix_raw.starts_with('/') || looks_windows_abs;
    let abs_path = if is_abs {
        candidate.to_path_buf()
    } else {
        workspace_root.join(candidate)
    };
    let canon_ws =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let canon_out = fs::canonicalize(out_dir).unwrap_or_else(|_| out_dir.to_path_buf());
    let canon_src = fs::canonicalize(&abs_path).unwrap_or(abs_path);

    if canon_src.starts_with(&canon_ws) {
        if let Some(rel) = relative_posix_path(&canon_out, &canon_src) {
            return rel;
        }
    }
    if is_abs {
        // Avoid leaking local user home directories / absolute filesystem paths.
        if let Some(marker_pos) = posix_raw.find("/registry/src/") {
            let tail = &posix_raw[marker_pos + "/registry/src/".len()..];
            if let Some((_, crate_rel)) = tail.split_once('/') {
                return format!("cargo://{crate_rel}");
            }
        }
        if let Some(marker_pos) = posix_raw.find("/library/") {
            return format!("rustc://{}", &posix_raw[marker_pos + 1..]);
        }
        if let Some(name) = posix_raw.rsplit('/').next().filter(|s| !s.is_empty()) {
            return format!("<external>/{name}");
        }
    }
    posix_raw
}

fn relative_posix_path(from_dir: &Path, to_file: &Path) -> Option<String> {
    use std::path::Component;

    let from_comps: Vec<Component<'_>> = from_dir.components().collect();
    let to_comps: Vec<Component<'_>> = to_file.components().collect();
    if from_comps.first() != to_comps.first() {
        return None;
    }
    let mut common = 0usize;
    while common < from_comps.len()
        && common < to_comps.len()
        && from_comps[common] == to_comps[common]
    {
        common += 1;
    }
    let mut parts: Vec<String> = Vec::new();
    for comp in &from_comps[common..] {
        if matches!(comp, Component::Normal(_)) {
            parts.push("..".to_owned());
        }
    }
    for comp in &to_comps[common..] {
        if let Component::Normal(seg) = comp {
            parts.push(seg.to_string_lossy().into_owned());
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

fn temp_record_path(package_name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let safe_name: String = package_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    env::temp_dir().join(format!(
        "cargo-mires-record-{safe_name}-{}-{nanos}.txt",
        std::process::id()
    ))
}

fn print_build_summary(
    ctx: &PackageContext,
    emitted: &[EmittedFile],
    external_imports: &[String],
    verbose: bool,
    elapsed_secs: f64,
) {
    let header = format!(
        "Built `{}` ({}, {} runtime, profile={}) in {elapsed_secs:.2}s:",
        ctx.package.name,
        ctx.config.format,
        ctx.config.runtime,
        ctx.config.profile()
    );
    let rows: Vec<(&Path, u64)> = emitted
        .iter()
        .map(|f| (f.path.as_path(), f.bytes))
        .collect();
    print_artifact_summary(&header, &rows);
    if verbose && !external_imports.is_empty() {
        println!("External imports: {}", external_imports.join(", "));
    }
}

fn print_react_report(report: Option<&ReactArtifactReport>, profile: Profile) {
    match report {
        Some(rep) => print!("{}", rep.format_table()),
        None if !profile.is_release() => {
            println!(
                "React optimization report: none (profile={profile} does not run React SSA optimization; rebuild with `--profile release` or `--profile release-size`)"
            );
        }
        None => {
            println!("React optimization report: none (no React components optimized)");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::DiscoverChunks;
    use crate::metadata::ReleaseProfile;
    use mires_config::{ArtifactKind, ChunkSpec, Entry, EntryKind, ARTIFACT_SCHEMA};

    fn zero_sha() -> Sha256Hex {
        Sha256Hex::parse(&"0".repeat(64)).unwrap()
    }

    fn test_artifact(kind: ArtifactKind, bytes: u64, sha256: Sha256Hex) -> Artifact {
        Artifact {
            kind,
            bytes,
            sha256,
            imports: BTreeMap::new(),
            source_map: None,
            declarations: None,
            items: BTreeSet::new(),
            exports: BTreeSet::new(),
            runtime: None,
        }
    }

    fn test_entry(kind: EntryKind, program: &str) -> Entry {
        Entry {
            kind,
            program: program.to_owned(),
            roots: BTreeMap::new(),
        }
    }

    fn test_manifest(
        entries: BTreeMap<String, Entry>,
        artifacts: BTreeMap<String, Artifact>,
    ) -> ArtifactManifest {
        ArtifactManifest {
            schema: ARTIFACT_SCHEMA,
            object_format: 1,
            jir_schema: 1,
            semantic_policy: "default".to_owned(),
            syntax_ceiling: "latest".to_owned(),
            entries,
            artifacts,
            react: None,
        }
    }

    #[test]
    fn rewrites_trailing_source_mapping_url_preserving_body_and_newline() {
        let js = "\
const msg = \"//# sourceMappingURL=literal_in_string.map\";
export function add(a, b) { return a + b; }
//# sourceMappingURL=my_crate.wasm.map
";
        let rewritten = rewrite_source_mapping_url(js, "my_crate.mjs.map");
        assert!(rewritten.contains("literal_in_string.map"));
        assert!(rewritten.ends_with("//# sourceMappingURL=my_crate.mjs.map\n"));
        assert!(!rewritten.contains("my_crate.wasm.map"));
    }

    #[test]
    fn rewrites_source_mapping_url_without_trailing_newline_and_leaves_absent_comment_alone() {
        let no_nl = "export const x = 1;\n//# sourceMappingURL=app-1234.wasm.map";
        assert_eq!(
            rewrite_source_mapping_url(no_nl, "app.mjs.map"),
            "export const x = 1;\n//# sourceMappingURL=app.mjs.map"
        );

        let no_comment = "export const x = 1;\n";
        assert_eq!(
            rewrite_source_mapping_url(no_comment, "app.mjs.map"),
            no_comment
        );
    }

    #[test]
    fn rewrites_file_field_inside_source_map_json() {
        let raw = r#"{"version":3,"file":"my_crate.wasm","sources":["src/lib.rs","/Users/dev/.cargo/registry/src/index/foo/src/lib.rs","C:\\Users\\dev\\.cargo\\registry\\src\\index\\bar\\src\\lib.rs"],"sourcesContent":["fn a() {}"],"mappings":"AAAA"}"#;
        let ws = PathBuf::from("ws");
        let out_dir = ws.join("target").join("mires");
        let updated =
            rewrite_source_map_for_publish(raw, "my_crate.mjs", &out_dir, &ws, true).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&updated).unwrap();
        assert_eq!(parsed["version"], 3);
        assert_eq!(parsed["file"], "my_crate.mjs");
        assert_eq!(
            parsed["sources"],
            serde_json::json!([
                "../../src/lib.rs",
                "cargo://foo/src/lib.rs",
                "cargo://bar/src/lib.rs"
            ])
        );
        assert!(parsed.get("sourcesContent").is_none());
        assert_eq!(parsed["mappings"], "AAAA");
    }

    #[test]
    fn extracts_cdylib_and_bin_artifacts_from_cargo_json_messages() {
        let stream = concat!(
            "{\"reason\":\"compiler-artifact\",\"package_id\":\"dep 0.1.0\",\"target\":{\"name\":\"dep\",\"kind\":[\"rlib\"]},\"filenames\":[\"/t/deps/libdep.rlib\"],\"executable\":null}\n",
            "{\"reason\":\"compiler-artifact\",\"package_id\":\"app 0.1.0\",\"target\":{\"name\":\"app\",\"kind\":[\"cdylib\"]},\"filenames\":[\"/t/mires32-unwind/release/app.wasm\"],\"executable\":null}\n",
            "{\"reason\":\"build-finished\",\"success\":true}\n"
        );

        let found = extract_artifact_from_cargo_messages(
            stream,
            "app 0.1.0",
            &SelectedTarget::Lib {
                name: "app".to_owned(),
            },
        );
        assert_eq!(
            found,
            Some(PathBuf::from("/t/mires32-unwind/release/app.wasm"))
        );

        let bin_stream = "{\"reason\":\"compiler-artifact\",\"package_id\":\"cli 0.1.0\",\"target\":{\"name\":\"my-cli\",\"kind\":[\"bin\"]},\"filenames\":[\"/t/my-cli.wasm\"],\"executable\":\"/t/my-cli.wasm\"}\n";
        let bin_found = extract_artifact_from_cargo_messages(
            bin_stream,
            "cli 0.1.0",
            &SelectedTarget::Bin {
                name: "my-cli".to_owned(),
            },
        );
        assert_eq!(bin_found, Some(PathBuf::from("/t/my-cli.wasm")));
    }

    #[test]
    fn computes_cargo_target_rustflags_env_var_name() {
        assert_eq!(
            target_rustflags_env_name("mires32-unwind"),
            "CARGO_TARGET_MIRES32_UNWIND_RUSTFLAGS"
        );
        assert_eq!(
            target_rustflags_env_name("wasm32-unknown-unknown"),
            "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS"
        );
    }

    #[test]
    fn locates_hyphenated_binary_raw_artifact_in_deps_on_cached_builds() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = env::temp_dir().join(format!("cargo-mires-raw-{}-{nanos}", std::process::id()));
        let deps = root.join("deps");
        fs::create_dir_all(&deps).unwrap();

        let body = b"export function main() {}\n";
        let uplifted = root.join("my-app.wasm");
        let bare_dep = deps.join("my_app-deadbeef");
        let wasm_dep = deps.join("my_app-deadbeef.wasm");
        fs::write(&uplifted, body).unwrap();
        fs::write(&bare_dep, body).unwrap();
        fs::write(deps.join("my_app-deadbeef.map"), "{}").unwrap();
        fs::write(&wasm_dep, body).unwrap();

        let located = locate_raw_artifact(&uplifted, None, body);
        assert_eq!(located, bare_dep);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn locates_raw_artifact_in_cargo_build_unit_out_dir_on_cached_builds() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = env::temp_dir().join(format!(
            "cargo-mires-raw-build-dir-{}-{nanos}",
            std::process::id()
        ));
        let stale_out = root
            .join("build")
            .join("my-app")
            .join("1111111111111111")
            .join("out");
        let active_out = root
            .join("build")
            .join("my-app")
            .join("2222222222222222")
            .join("out");
        fs::create_dir_all(&stale_out).unwrap();
        fs::create_dir_all(&active_out).unwrap();

        let body = b"export function main() { return 2; }\n";
        let stale_body = b"export function main() { return 1; }\n";
        let uplifted = root.join("my-app.wasm");
        let stale_raw = stale_out.join("my_app");
        let active_raw = active_out.join("my_app");
        let active_wasm = active_out.join("my_app.wasm");

        fs::write(&uplifted, body).unwrap();
        fs::write(&stale_raw, stale_body).unwrap();
        fs::write(stale_out.join("my_app.map"), "{}").unwrap();
        fs::write(&active_raw, body).unwrap();
        fs::write(active_out.join("my_app.map"), "{}").unwrap();
        fs::write(&active_wasm, body).unwrap();

        let located = locate_raw_artifact(&uplifted, None, body);
        assert_eq!(located, active_raw);

        let _ = fs::remove_dir_all(&root);
    }

    fn sample_context(out_dir: PathBuf) -> PackageContext {
        PackageContext {
            workspace_root: PathBuf::from("/ws"),
            target_directory: PathBuf::from("/ws/target"),
            package: metadata::PackageInfo {
                id: "demo 0.1.0".to_owned(),
                name: "demo".to_owned(),
                version: "0.1.0".to_owned(),
                description: None,
                license: None,
                repository: None,
                homepage: None,
                keywords: Vec::new(),
                readme: None,
                edition: "2021".to_owned(),
                manifest_path: PathBuf::from("/ws/demo/Cargo.toml"),
                manifest_dir: PathBuf::from("/ws/demo"),
            },
            target: SelectedTarget::Lib {
                name: "demo".to_owned(),
            },
            config: ResolvedBuildConfig {
                mode: BuildMode::Dev {
                    cargo_release: false,
                    dev_esm: false,
                },
                ecma_target: crate::cli::EcmaTarget::Latest,
                format: OutputFormat::Esm,
                runtime: RuntimeDelivery::Inline,
                dts: true,
                source_map: true,
                boundary_checks: true,
                use_client: false,
                npm: None,
                panic: PanicMode::Unwind,
                panic_fmt: crate::cli::PanicFmt::Full,
                out_dir,
                chunks: ChunkPlan::Enabled {
                    chunks: Vec::new(),
                    discover: DiscoverChunks::Auto,
                    shared_chunk: None,
                },
                cfgs: Vec::new(),
                reexport: Vec::new(),
                message_format: MessageFormat::Human,
            },
            dep_files: Vec::new(),
        }
    }

    #[test]
    fn build_link_args_emits_discover_chunks_roles_shared_and_shim_module() {
        let mut ctx = sample_context(PathBuf::from("/ws/dist"));
        ctx.config.runtime = RuntimeDelivery::External {
            shim_module: "custom-runtime".to_owned(),
        };
        ctx.config.chunks = ChunkPlan::Enabled {
            chunks: vec![
                ChunkSpec {
                    name: "app".to_owned(),
                    entry: "boot".to_owned(),
                },
                ChunkSpec {
                    name: "counter".to_owned(),
                    entry: "mount_counter".to_owned(),
                },
            ],
            discover: DiscoverChunks::On,
            shared_chunk: Some("common".to_owned()),
        };

        let args = build_link_args(&ctx);
        assert!(args.contains(&"js-discover-chunks=on".to_owned()));
        assert!(args.contains(&"js-shim-module=custom-runtime".to_owned()));
        assert!(args.contains(&"js-chunk=app:boot".to_owned()));
        assert!(args.contains(&"js-chunk=counter:mount_counter".to_owned()));
        assert!(args.contains(&"js-chunk-shared=common".to_owned()));

        ctx.config.chunks = ChunkPlan::Disabled;
        let disabled_args = build_link_args(&ctx);
        assert!(disabled_args.contains(&"js-discover-chunks=off".to_owned()));
        assert!(!disabled_args.iter().any(|a| a.starts_with("js-chunk=")));
        assert!(!disabled_args
            .iter()
            .any(|a| a.starts_with("js-chunk-shared=")));
    }

    #[test]
    fn build_link_args_emits_debug_names_only_on_release_builds() {
        let mut ctx = sample_context(PathBuf::from("/ws/dist"));
        ctx.config.mode = BuildMode::resolve(Profile::Dev, false, false, true);
        assert!(!build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));

        ctx.config.mode = BuildMode::Release {
            profile: ReleaseProfile::Speed,
            debug_names: false,
        };
        assert!(!build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));

        ctx.config.mode = BuildMode::Release {
            profile: ReleaseProfile::Speed,
            debug_names: true,
        };
        assert!(build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));

        ctx.config.mode = BuildMode::Release {
            profile: ReleaseProfile::Size,
            debug_names: true,
        };
        assert!(build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));

        ctx.config.mode = BuildMode::Release {
            profile: ReleaseProfile::Fast,
            debug_names: true,
        };
        assert!(build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));

        ctx.config.mode = BuildMode::Release {
            profile: ReleaseProfile::Fast,
            debug_names: false,
        };
        assert!(!build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));
    }

    #[test]
    fn build_link_args_emits_boundary_checks_by_config_and_reexport_crates() {
        let mut ctx = sample_context(PathBuf::from("/ws/dist"));
        ctx.config.mode = BuildMode::Dev {
            cargo_release: false,
            dev_esm: false,
        };
        ctx.config.reexport = vec!["shared_models".to_owned(), "ui_kit".to_owned()];

        let dev_args = build_link_args(&ctx);
        assert!(dev_args.contains(&"js-boundary-checks=on".to_owned()));
        assert!(!dev_args.contains(&"js-boundary-checks=off".to_owned()));
        assert!(dev_args.contains(&"js-reexport-crate=shared_models".to_owned()));
        assert!(dev_args.contains(&"js-reexport-crate=ui_kit".to_owned()));

        // Defaults to `on` in release profiles as well unless explicitly disabled.
        for profile in [
            ReleaseProfile::Fast,
            ReleaseProfile::Speed,
            ReleaseProfile::Size,
        ] {
            ctx.config.mode = BuildMode::Release {
                profile,
                debug_names: false,
            };
            let rel_args = build_link_args(&ctx);
            assert!(
                rel_args.contains(&"js-boundary-checks=on".to_owned()),
                "{:?}",
                profile
            );
            assert!(
                !rel_args.contains(&"js-boundary-checks=off".to_owned()),
                "{:?}",
                profile
            );
        }

        ctx.config.boundary_checks = false;
        let disabled_args = build_link_args(&ctx);
        assert!(disabled_args.contains(&"js-boundary-checks=off".to_owned()));
        assert!(!disabled_args.contains(&"js-boundary-checks=on".to_owned()));
    }

    #[test]
    fn target_rustflags_includes_custom_cfgs_and_check_cfgs() {
        let flags = build_target_rustflags(
            Some("-C opt-level=2"),
            Some("deadbeef"),
            &[
                CfgSpec::parse("web_client").unwrap(),
                CfgSpec::parse("mode=\"csr\"").unwrap(),
            ],
        );
        assert!(flags.starts_with("-C opt-level=2 "));
        assert!(flags.contains("--cfg mires --check-cfg=cfg(mires)"));
        assert!(flags.contains("--cfg mires_build_fp=\"deadbeef\""));
        assert!(flags.contains("--cfg web_client --check-cfg=cfg(web_client)"));
        assert!(flags.contains("--cfg mode=\"csr\" --check-cfg=cfg(mode,values(any()))"));
    }

    #[test]
    fn getrandom_backend_default_injection_and_opt_outs() {
        // Default injects `getrandom_backend="custom"`.
        let default_cfgs = effective_cfgs(&[], None, None);
        assert_eq!(default_cfgs, vec![default_getrandom_backend_cfg()]);
        let default_flags = build_target_rustflags(None, None, &default_cfgs);
        assert!(default_flags.contains("--cfg getrandom_backend=\"custom\""));
        assert!(default_flags.contains("--check-cfg=cfg(getrandom_backend,values(any()))"));

        // Opt-out via CLI / metadata `--cfg getrandom_backend="unsupported"`.
        let unsupported = CfgSpec::parse("getrandom_backend=\"unsupported\"").unwrap();
        let cli_opt_out = effective_cfgs(std::slice::from_ref(&unsupported), None, None);
        assert_eq!(cli_opt_out, vec![unsupported]);
        assert!(!cli_opt_out.contains(&default_getrandom_backend_cfg()));

        // Opt-out via global `RUSTFLAGS` (various quote and `=` forms).
        let client_cfg = CfgSpec::parse("client").unwrap();
        for rustflags in [
            "--cfg getrandom_backend=\"unsupported\"",
            "--cfg=getrandom_backend=\"wasm_js\"",
            "--cfg 'getrandom_backend=\"unsupported\"'",
            "-C opt-level=2 --cfg \"getrandom_backend=\\\"custom\\\"\"",
        ] {
            let cfgs = effective_cfgs(std::slice::from_ref(&client_cfg), None, Some(rustflags));
            assert_eq!(cfgs, vec![client_cfg.clone()], "RUSTFLAGS={rustflags}");
        }

        // Opt-out via `CARGO_TARGET_*_RUSTFLAGS`.
        let target_opt_out =
            effective_cfgs(&[], Some("--cfg getrandom_backend=\"unsupported\""), None);
        assert!(target_opt_out.is_empty());

        // `--check-cfg=cfg(getrandom_backend,values(any()))` alone is NOT an opt-out.
        let check_only = effective_cfgs(
            &[],
            None,
            Some("--check-cfg=cfg(getrandom_backend,values(any()))"),
        );
        assert_eq!(check_only, vec![default_getrandom_backend_cfg()]);
    }

    #[test]
    fn bare_external_shim_specifier_skips_local_shim_emission() {
        let mut ctx = sample_context(PathBuf::from("/ws/dist"));
        ctx.config.runtime = RuntimeDelivery::External {
            shim_module: "./runtime.mjs".to_owned(),
        };
        assert_eq!(
            external_shim_relative_path(&ctx.config).as_deref(),
            Some("runtime.mjs")
        );

        ctx.config.runtime = RuntimeDelivery::External {
            shim_module: "host-dom".to_owned(),
        };
        assert_eq!(external_shim_relative_path(&ctx.config), None);

        ctx.config.runtime = RuntimeDelivery::External {
            shim_module: "solid-js/web".to_owned(),
        };
        assert_eq!(external_shim_relative_path(&ctx.config), None);
    }

    #[test]
    fn external_shim_relative_path_validates_local_specifiers() {
        let mut ctx = sample_context(PathBuf::from("/ws/dist"));

        for (specifier, expected) in [
            ("./shim.mjs", Some("shim.mjs")),
            ("./sub/shim.mjs", Some("sub/shim.mjs")),
            ("./../escape.js", None),
            ("./sub/../escape.js", None),
            (r"./a\b.js", None),
            ("./", None),
            ("./.", None),
            ("././shim.mjs", None),
            ("./sub/./shim.mjs", None),
            (".//abs.js", None),
            ("./sub/", None),
        ] {
            ctx.config.runtime = RuntimeDelivery::External {
                shim_module: specifier.to_owned(),
            };
            assert_eq!(
                external_shim_relative_path(&ctx.config).as_deref(),
                expected,
                "specifier `{specifier}`"
            );
        }
    }

    #[test]
    fn publishes_auto_discovered_chunks_and_manifest_with_bare_external_shim() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = env::temp_dir().join(format!(
            "cargo-mires-publish-auto-{}-{nanos}",
            std::process::id()
        ));
        let deps = root.join("deps");
        let out_dir = root.join("dist");
        fs::create_dir_all(&deps).unwrap();

        let primary_js = b"export function main() {}\n//# sourceMappingURL=demo-1234.map\n";
        let raw_artifact = deps.join("demo-1234");
        let uplifted = root.join("demo.wasm");
        fs::write(&raw_artifact, primary_js).unwrap();
        fs::write(&uplifted, primary_js).unwrap();
        fs::write(
            deps.join("demo-1234.map"),
            r#"{"version":3,"file":"demo-1234","sources":[],"mappings":""}"#,
        )
        .unwrap();
        fs::write(
            deps.join("demo-1234.d.ts"),
            "export function main(): void;\n",
        )
        .unwrap();

        let island_bytes = b"export function __island_counter() {}\n";
        let shared_bytes = b"export const SHARED = 1;\n";
        fs::write(deps.join("counter.js"), island_bytes).unwrap();
        fs::write(deps.join("counter.js.map"), r#"{"version":3}"#).unwrap();
        fs::write(
            deps.join("counter.d.ts"),
            "export function __island_counter(): void;\n",
        )
        .unwrap();
        fs::write(deps.join("shared.js"), shared_bytes).unwrap();

        let island_sha = mires_config::sha256_bytes(island_bytes);
        let shared_sha = mires_config::sha256_bytes(shared_bytes);
        let mut counter_artifact = test_artifact(
            ArtifactKind::Program,
            island_bytes.len() as u64,
            island_sha.clone(),
        );
        counter_artifact.source_map = Some("counter.js.map".to_owned());
        counter_artifact.declarations = Some("counter.d.ts".to_owned());
        let manifest = test_manifest(
            BTreeMap::from([
                ("demo".to_owned(), test_entry(EntryKind::Entry, "demo-1234")),
                (
                    "counter".to_owned(),
                    test_entry(EntryKind::Entry, "counter.js"),
                ),
                (
                    "shared".to_owned(),
                    test_entry(EntryKind::Shared, "shared.js"),
                ),
            ]),
            BTreeMap::from([
                (
                    "demo-1234".to_owned(),
                    test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha()),
                ),
                (
                    "demo-1234.map".to_owned(),
                    test_artifact(ArtifactKind::SourceMap, 10, zero_sha()),
                ),
                (
                    "demo-1234.d.ts".to_owned(),
                    test_artifact(ArtifactKind::Declarations, 10, zero_sha()),
                ),
                ("counter.js".to_owned(), counter_artifact),
                (
                    "counter.js.map".to_owned(),
                    test_artifact(ArtifactKind::SourceMap, 13, zero_sha()),
                ),
                (
                    "counter.d.ts".to_owned(),
                    test_artifact(ArtifactKind::Declarations, 41, zero_sha()),
                ),
                (
                    "shared.js".to_owned(),
                    test_artifact(
                        ArtifactKind::Program,
                        shared_bytes.len() as u64,
                        shared_sha.clone(),
                    ),
                ),
            ]),
        );
        fs::write(
            deps.join("demo-1234.artifacts.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        // No explicit chunks configured; runtime is External with bare specifier (`host-dom`).
        let mut ctx = sample_context(out_dir.clone());
        ctx.config.runtime = RuntimeDelivery::External {
            shim_module: "host-dom".to_owned(),
        };
        let toolchain = ToolchainInfo {
            channel: "nightly".to_owned(),
            dylib_path: PathBuf::new(),
            dylib_sha256: Sha256Hex::parse(&"0".repeat(64)).unwrap(),
            mires_link_path: PathBuf::from("/nonexistent/mires-link"),
            mires_link_sha256: Sha256Hex::parse(&"0".repeat(64)).unwrap(),
            sysroot_dir: PathBuf::new(),
            target: sysroot::TargetSpec::Builtin {
                name: "mires32-unwind".to_owned(),
            },
        };

        let published =
            publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
        assert_eq!(published.program, out_dir.join("demo.mjs"));
        assert_eq!(published.source_map, Some(out_dir.join("demo.mjs.map")));
        assert_eq!(published.dts, Some(out_dir.join("demo.d.mts")));
        assert_eq!(published.runtime_file, None);
        let pub_manifest = published.manifest.as_ref().expect("published manifest");
        assert_eq!(
            pub_manifest.manifest_path,
            out_dir.join("demo.artifacts.json")
        );
        assert!(out_dir.join("demo.artifacts.json").is_file());
        assert!(out_dir.join("counter.js").is_file());
        assert!(out_dir.join("counter.js.map").is_file());
        assert!(out_dir.join("counter.d.ts").is_file());
        assert!(out_dir.join("shared.js").is_file());

        assert_eq!(
            pub_manifest.chunks,
            vec![
                JsonChunkInfo {
                    name: "counter".to_owned(),
                    kind: EntryKind::Entry,
                    path: out_dir.join("counter.js"),
                    source_map: Some(out_dir.join("counter.js.map")),
                    dts: Some(out_dir.join("counter.d.ts")),
                    sha256: island_sha,
                    bytes: island_bytes.len() as u64,
                },
                JsonChunkInfo {
                    name: "shared".to_owned(),
                    kind: EntryKind::Shared,
                    path: out_dir.join("shared.js"),
                    source_map: None,
                    dts: None,
                    sha256: shared_sha,
                    bytes: shared_bytes.len() as u64,
                },
            ]
        );

        let _ = fs::remove_dir_all(&root);
    }

    fn sample_toolchain(dylib_tag: &str, mires_link_tag: &str) -> ToolchainInfo {
        ToolchainInfo {
            channel: "nightly".to_owned(),
            dylib_path: PathBuf::from("/mires/target/release/librustc_codegen_mires.dylib"),
            dylib_sha256: mires_config::sha256_bytes(dylib_tag.as_bytes()),
            mires_link_path: PathBuf::from("/mires/target/release/mires-link"),
            mires_link_sha256: mires_config::sha256_bytes(mires_link_tag.as_bytes()),
            sysroot_dir: PathBuf::from("/mires/build/sysroots/abc"),
            target: sysroot::TargetSpec::Json {
                spec_path: PathBuf::from("/mires/targets/mires32-unwind.json"),
                name: "mires32-unwind".to_owned(),
            },
        }
    }

    #[test]
    fn link_fp_invalidates_on_mires_link_hash_without_changing_build_fp() {
        let tc1 = sample_toolchain("dylib-hash-1", "mires-link-hash-1");
        let tc2 = sample_toolchain("dylib-hash-1", "mires-link-hash-2");
        let emit_args = vec!["js-profile=dev".to_owned()];
        let link_args = vec![
            "js-modules=esm".to_owned(),
            "js-runtime=external".to_owned(),
            "js-shim-module=./shim.mjs".to_owned(),
        ];
        let cfgs = vec![CfgSpec::parse("client").unwrap()];

        let build1 = compute_build_fp(
            &tc1,
            PanicMode::Unwind,
            &emit_args,
            &cfgs,
            DEFAULT_DEV_CODEGEN_UNITS,
        );
        let build2 = compute_build_fp(
            &tc2,
            PanicMode::Unwind,
            &emit_args,
            &cfgs,
            DEFAULT_DEV_CODEGEN_UNITS,
        );
        assert_eq!(
            build1, build2,
            "changing only mires-link must preserve build_fp so Cargo keeps dep rlibs cached"
        );

        let link1 = compute_link_fp(&tc1, &link_args, &[]);
        let link2 = compute_link_fp(&tc2, &link_args, &[]);
        assert_ne!(
            link1, link2,
            "changing mires-link (or embedded runtime/shim.js) must invalidate link_fp"
        );
    }

    #[test]
    fn link_fp_invalidates_on_link_env_overrides_without_changing_build_fp() {
        let tc = sample_toolchain("dylib-hash-1", "mires-link-hash-1");
        let emit_args = vec!["js-profile=release-speed".to_owned()];
        let link_args = vec!["js-modules=esm".to_owned(), "js-runtime=inline".to_owned()];

        let base_build = compute_build_fp(
            &tc,
            PanicMode::Unwind,
            &emit_args,
            &[],
            DEFAULT_RELEASE_CODEGEN_UNITS,
        );
        let base_link = compute_link_fp(&tc, &link_args, &[]);

        let fat_str_env = vec![("MIRES_STR_PROVENANCE".to_owned(), "fat".to_owned())];
        let off_str_env = vec![("MIRES_STR_PROVENANCE".to_owned(), "off".to_owned())];
        let witness_env = vec![("MIRES_WITNESS_CHECK".to_owned(), "1".to_owned())];
        let passes_env = vec![("MIRES_JIR_PASSES".to_owned(), "constprop,dce".to_owned())];
        let disable_loop_env = vec![("MIRES_DISABLE_PASSES".to_owned(), "loop_opt".to_owned())];
        let disable_fn_env = vec![("MIRES_DISABLE_PASSES".to_owned(), "fn_opt".to_owned())];

        let fp_vars: Vec<&'static str> = EnvKnob::ALL
            .iter()
            .filter(|k| k.affects_link_fingerprint())
            .map(|k| k.name())
            .collect();
        for required in [
            "MIRES_DISABLE_PASSES",
            "MIRES_THIN_LTO",
            "MIRES_WORLD2_RAW",
            "MIRES_UTF16_STR",
            "MIRES_HOST_STR",
            "MIRES_DISABLE_RC_CELL",
            "MIRES_DYNAMIC_WITNESS",
            "MIRES_FAT_STR_REGION",
            "MIRES_WITNESS_STRICT",
            "MIRES_ASSERT_ZERO_WITNESS_FAILURES",
        ] {
            assert!(
                fp_vars.contains(&required),
                "{required} must be tracked in EnvKnob link-fingerprint vars"
            );
        }

        let fat_link = compute_link_fp(&tc, &link_args, &fat_str_env);
        let off_link = compute_link_fp(&tc, &link_args, &off_str_env);
        let witness_link = compute_link_fp(&tc, &link_args, &witness_env);
        let passes_link = compute_link_fp(&tc, &link_args, &passes_env);
        let disable_loop_link = compute_link_fp(&tc, &link_args, &disable_loop_env);
        let disable_fn_link = compute_link_fp(&tc, &link_args, &disable_fn_env);

        assert_ne!(base_link, fat_link);
        assert_ne!(base_link, off_link);
        assert_ne!(fat_link, off_link);
        assert_ne!(base_link, witness_link);
        assert_ne!(base_link, passes_link);
        assert_ne!(base_link, disable_loop_link);
        assert_ne!(base_link, disable_fn_link);
        assert_ne!(disable_loop_link, disable_fn_link);
        assert_eq!(
            base_build,
            compute_build_fp(
                &tc,
                PanicMode::Unwind,
                &emit_args,
                &[],
                DEFAULT_RELEASE_CODEGEN_UNITS,
            )
        );
    }

    #[test]
    fn build_fp_invalidates_on_dylib_sysroot_panic_emit_cfgs_and_codegen_units() {
        let tc = sample_toolchain("dylib-1", "mires-link-1");
        let emit = vec!["js-profile=dev".to_owned()];
        let base = compute_build_fp(&tc, PanicMode::Unwind, &emit, &[], 16);

        let tc_dylib = sample_toolchain("dylib-2", "mires-link-1");
        assert_ne!(
            base,
            compute_build_fp(&tc_dylib, PanicMode::Unwind, &emit, &[], 16)
        );

        let mut tc_sysroot = tc.clone();
        tc_sysroot.sysroot_dir = PathBuf::from("/mires/build/sysroots/xyz");
        assert_ne!(
            base,
            compute_build_fp(&tc_sysroot, PanicMode::Unwind, &emit, &[], 16)
        );

        assert_ne!(
            base,
            compute_build_fp(&tc, PanicMode::Abort, &emit, &[], 16)
        );
        assert_ne!(
            base,
            compute_build_fp(
                &tc,
                PanicMode::Unwind,
                &["js-profile=release-speed".to_owned()],
                &[],
                16,
            )
        );
        assert_ne!(
            base,
            compute_build_fp(
                &tc,
                PanicMode::Unwind,
                &emit,
                &[CfgSpec::parse("custom_cfg").unwrap()],
                16,
            )
        );
        assert_ne!(
            base,
            compute_build_fp(&tc, PanicMode::Unwind, &emit, &[], 1)
        );
        assert_ne!(
            base,
            compute_build_fp(&tc, PanicMode::Unwind, &emit, &[], 8)
        );
    }

    #[test]
    fn codegen_units_defaults_by_profile_and_honors_env_override() {
        assert_eq!(resolve_codegen_units_with_override(Profile::Dev, None), 16);
        assert_eq!(
            resolve_codegen_units_with_override(Profile::ReleaseFast, None),
            16
        );
        assert_eq!(
            resolve_codegen_units_with_override(Profile::ReleaseSpeed, None),
            1
        );
        assert_eq!(
            resolve_codegen_units_with_override(Profile::ReleaseSize, None),
            1
        );

        assert_eq!(
            resolve_codegen_units_with_override(Profile::Dev, Some("8")),
            8
        );
        assert_eq!(
            resolve_codegen_units_with_override(Profile::ReleaseFast, Some("4")),
            4
        );
        assert_eq!(
            resolve_codegen_units_with_override(Profile::ReleaseSpeed, Some(" 8 ")),
            8
        );
        assert_eq!(
            resolve_codegen_units_with_override(Profile::Dev, Some("1")),
            1
        );
        assert_eq!(
            resolve_codegen_units_with_override(Profile::Dev, Some("512")),
            256
        );

        for invalid in ["", "0", "-4", "abc"] {
            assert_eq!(
                resolve_codegen_units_with_override(Profile::Dev, Some(invalid)),
                16,
                "invalid override `{invalid}` should fall back to dev default"
            );
            assert_eq!(
                resolve_codegen_units_with_override(Profile::ReleaseFast, Some(invalid)),
                16,
                "invalid override `{invalid}` should fall back to release-fast multi-CGU default"
            );
            assert_eq!(
                resolve_codegen_units_with_override(Profile::ReleaseSpeed, Some(invalid)),
                1,
                "invalid override `{invalid}` should fall back to release default"
            );
        }
    }

    #[test]
    fn cargo_incremental_defaults_on_for_dev_and_release_fast_when_unset() {
        for profile in [Profile::Dev, Profile::ReleaseFast] {
            assert_eq!(default_cargo_incremental(profile, None), Some("1"));
            assert_eq!(
                default_cargo_incremental(profile, Some(OsStr::new("0"))),
                None
            );
            assert_eq!(
                default_cargo_incremental(profile, Some(OsStr::new("1"))),
                None
            );
            assert_eq!(
                default_cargo_incremental(profile, Some(OsStr::new(""))),
                None
            );
        }
        assert_eq!(default_cargo_incremental(Profile::ReleaseSpeed, None), None);
        assert_eq!(default_cargo_incremental(Profile::ReleaseSize, None), None);
    }

    #[test]
    fn default_cache_dir_uses_target_dir_mires_cache_and_respects_overrides() {
        let target_dir = PathBuf::from("workspace").join("target");
        let expected = target_dir.join("mires-cache");

        assert_eq!(
            resolve_default_cache_dir(&target_dir, None, None),
            Some(expected.clone())
        );
        assert_eq!(
            resolve_default_cache_dir(&target_dir, None, Some(OsStr::new("0"))),
            Some(expected)
        );
        assert_eq!(
            resolve_default_cache_dir(&target_dir, None, Some(OsStr::new("1"))),
            None
        );
        let custom = PathBuf::from("custom").join("cache");
        assert_eq!(
            resolve_default_cache_dir(&target_dir, Some(custom.as_os_str()), None),
            None
        );
        assert_eq!(
            resolve_default_cache_dir(&target_dir, Some(OsStr::new("")), None),
            None
        );
        assert!(
            !EnvKnob::CacheDir.affects_link_fingerprint(),
            "MIRES_CACHE_DIR must not invalidate link_fp"
        );
        assert!(
            !EnvKnob::CacheDisable.affects_link_fingerprint(),
            "MIRES_CACHE_DISABLE must not invalidate link_fp"
        );
        assert!(
            !EnvKnob::ALL
                .iter()
                .filter(|k| k.affects_link_fingerprint())
                .any(|k| k.name() == ENV_CACHE_DIR || k.name() == ENV_CACHE_DISABLE),
            "cache policy knobs must never appear in link_fp overrides"
        );
    }

    #[test]
    fn extracts_sorted_deduplicated_external_imports_from_artifact_manifest() {
        let mut demo = test_artifact(ArtifactKind::Program, 10, zero_sha());
        demo.imports = BTreeMap::from([
            ("./shim.mjs".to_owned(), None),
            ("./shared.mjs".to_owned(), Some("shared.mjs".to_owned())),
            ("react".to_owned(), None),
            ("node:crypto".to_owned(), None),
            ("@scope/ui/button".to_owned(), None),
        ]);
        let mut counter = test_artifact(ArtifactKind::Program, 10, zero_sha());
        counter.imports = BTreeMap::from([
            ("./shim.mjs".to_owned(), Some("shim.mjs".to_owned())),
            ("./shared.mjs".to_owned(), Some("shared.mjs".to_owned())),
            ("react".to_owned(), None),
            ("chart.js".to_owned(), None),
            ("host-dom".to_owned(), None),
        ]);
        let doc = test_manifest(
            BTreeMap::new(),
            BTreeMap::from([
                ("demo.mjs".to_owned(), demo),
                ("counter.mjs".to_owned(), counter),
                (
                    "demo.mjs.map".to_owned(),
                    test_artifact(ArtifactKind::SourceMap, 10, zero_sha()),
                ),
                (
                    "demo.d.mts".to_owned(),
                    test_artifact(ArtifactKind::Declarations, 10, zero_sha()),
                ),
            ]),
        );

        assert_eq!(
            extract_external_imports(&doc),
            vec![
                "@scope/ui/button".to_owned(),
                "chart.js".to_owned(),
                "host-dom".to_owned(),
                "node:crypto".to_owned(),
                "react".to_owned(),
            ]
        );
    }

    #[test]
    fn extract_external_imports_returns_empty_without_external_entries() {
        let empty_doc = test_manifest(BTreeMap::new(), BTreeMap::new());
        assert!(extract_external_imports(&empty_doc).is_empty());
        let mut app = test_artifact(ArtifactKind::Program, 10, zero_sha());
        app.imports = BTreeMap::from([
            ("./shim.mjs".to_owned(), None),
            ("./chunk.mjs".to_owned(), Some("chunk.mjs".to_owned())),
        ]);
        let local_only = test_manifest(
            BTreeMap::new(),
            BTreeMap::from([("app.mjs".to_owned(), app)]),
        );
        assert!(extract_external_imports(&local_only).is_empty());
    }

    #[test]
    fn publishes_rich_npm_package_json_and_external_imports() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = env::temp_dir().join(format!(
            "cargo-mires-publish-npm-{}-{nanos}",
            std::process::id()
        ));
        let deps = root.join("deps");
        let out_dir = root.join("dist");
        fs::create_dir_all(&deps).unwrap();

        let primary_js = b"import 'chart.js'; export function main() {}\n";
        let raw_artifact = deps.join("demo-5678");
        let uplifted = root.join("demo.wasm");
        fs::write(&raw_artifact, primary_js).unwrap();
        fs::write(&uplifted, primary_js).unwrap();

        let mut primary_artifact =
            test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
        primary_artifact.imports = BTreeMap::from([
            ("./shim.mjs".to_owned(), None),
            ("chart.js".to_owned(), None),
            ("@org/runtime".to_owned(), None),
        ]);
        let manifest = test_manifest(
            BTreeMap::from([("demo".to_owned(), test_entry(EntryKind::Entry, "demo-5678"))]),
            BTreeMap::from([("demo-5678".to_owned(), primary_artifact)]),
        );
        fs::write(
            deps.join("demo-5678.artifacts.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let mut ctx = sample_context(out_dir);
        ctx.config.source_map = false;
        ctx.config.dts = false;
        ctx.config.npm = Some(metadata::ResolvedNpmConfig {
            name: Some("@org/demo".to_owned()),
            dependencies: std::collections::BTreeMap::from([(
                "chart.js".to_owned(),
                "^4.4.0".to_owned(),
            )]),
            peer_dependencies: std::collections::BTreeMap::from([(
                "@org/runtime".to_owned(),
                "^1.0.0".to_owned(),
            )]),
            infer_peer_dependencies: true,
            side_effects: Some(false),
            keywords: vec!["mires".to_owned()],
            repository: Some("https://github.com/org/demo".to_owned()),
            ..Default::default()
        });

        let toolchain = sample_toolchain("dylib-1", "mires-link-1");
        let published =
            publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();

        let pub_manifest = published.manifest.expect("published manifest");
        assert_eq!(
            pub_manifest.external_imports,
            vec!["@org/runtime".to_owned(), "chart.js".to_owned()]
        );

        let pkg_path = published.package_json.as_ref().unwrap();
        let pkg: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(pkg_path).unwrap()).unwrap();
        assert_eq!(pkg["name"], "@org/demo");
        assert_eq!(pkg["sideEffects"], false);
        assert_eq!(pkg["keywords"], serde_json::json!(["mires"]));
        assert_eq!(pkg["repository"], "https://github.com/org/demo");
        assert_eq!(
            pkg["dependencies"],
            serde_json::json!({ "chart.js": "^4.4.0" })
        );
        assert_eq!(
            pkg["peerDependencies"],
            serde_json::json!({ "@org/runtime": "^1.0.0" })
        );

        let json_output = BuildJsonOutput {
            schema: IPC_JSON_SCHEMA,
            package: ctx.package.name,
            profile: ctx.config.profile(),
            format: ctx.config.format,
            runtime: ctx.config.runtime.mode(),
            out_dir: ctx.config.out_dir,
            program: published.program,
            source_map: published.source_map,
            dts: published.dts,
            runtime_file: published.runtime_file,
            package_json: published.package_json,
            manifest_path: Some(pub_manifest.manifest_path),
            manifest: Some(pub_manifest.manifest),
            chunks: pub_manifest.chunks,
            external_imports: pub_manifest.external_imports,
            extra_files: Vec::new(),
            dep_files: Vec::new(),
            elapsed_secs: 0.1,
        };
        let serialized: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&json_output).unwrap()).unwrap();
        assert_eq!(
            serialized["external_imports"],
            serde_json::json!(["@org/runtime", "chart.js"])
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn copies_crate_local_js_assets_rejects_traversal_and_tracks_dep_files() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = env::temp_dir().join(format!(
            "cargo-mires-local-assets-{}-{nanos}",
            std::process::id()
        ));
        let crate_dir = root.join("my_crate");
        let deps = root.join("deps");
        let out_dir = root.join("dist");
        fs::create_dir_all(crate_dir.join("src/sub")).unwrap();
        fs::create_dir_all(&deps).unwrap();

        // Crate-root helper takes precedence over src/helper.js; src/sub/util.mjs is resolved via src/ fallback.
        let root_helper = crate_dir.join("helper.js");
        let src_helper = crate_dir.join("src/helper.js");
        let src_util = crate_dir.join("src/sub/util.mjs");
        let outside_escape = root.join("escape.js");
        fs::write(&root_helper, "export const FROM = 'root';\n").unwrap();
        fs::write(&src_helper, "export const FROM = 'src';\n").unwrap();
        fs::write(&src_util, "export const UTIL = 42;\n").unwrap();
        fs::write(&outside_escape, "export const SECRET = true;\n").unwrap();

        let primary_js =
            b"import './helper.js'; import './sub/util.mjs'; export function main() {}\n";
        let raw_artifact = deps.join("demo-9999");
        let uplifted = root.join("demo.wasm");
        let chunk_js = b"export function __island_btn() {}\n";
        fs::write(&raw_artifact, primary_js).unwrap();
        fs::write(&uplifted, primary_js).unwrap();
        fs::write(deps.join("btn.mjs"), chunk_js).unwrap();
        // Put a crate-local btn.mjs to verify emitted linker chunks are NOT overwritten by local assets.
        fs::write(crate_dir.join("btn.mjs"), "export const WRONG = 1;\n").unwrap();

        let mut demo_artifact =
            test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
        demo_artifact.imports = BTreeMap::from([
            ("./helper.js".to_owned(), None),
            ("./sub/util.mjs".to_owned(), None),
            ("./missing.js".to_owned(), None),
            ("./../escape.js".to_owned(), None),
            ("../escape.js".to_owned(), None),
            ("./sub/../escape.js".to_owned(), None),
            ("./a\\b.js".to_owned(), None),
            ("./demo.mjs".to_owned(), None),
            ("./btn.mjs".to_owned(), Some("btn.mjs".to_owned())),
            ("react".to_owned(), None),
        ]);
        let mut btn_artifact = test_artifact(
            ArtifactKind::Program,
            chunk_js.len() as u64,
            mires_config::sha256_bytes(chunk_js),
        );
        btn_artifact.imports = BTreeMap::from([("./helper.js".to_owned(), None)]);
        let manifest = test_manifest(
            BTreeMap::from([
                ("demo".to_owned(), test_entry(EntryKind::Entry, "demo-9999")),
                ("btn".to_owned(), test_entry(EntryKind::Entry, "btn.mjs")),
            ]),
            BTreeMap::from([
                ("demo-9999".to_owned(), demo_artifact),
                ("btn.mjs".to_owned(), btn_artifact),
            ]),
        );
        fs::write(
            deps.join("demo-9999.artifacts.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let mut ctx = sample_context(out_dir.clone());
        ctx.package.manifest_dir = crate_dir.clone();
        ctx.config.source_map = false;
        ctx.config.dts = false;
        let toolchain = sample_toolchain("dylib-1", "mires-link-1");

        let published =
            publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();

        // Both crate-local JS assets were copied to out_dir with expected contents.
        assert_eq!(
            fs::read_to_string(out_dir.join("helper.js")).unwrap(),
            "export const FROM = 'root';\n"
        );
        assert_eq!(
            fs::read_to_string(out_dir.join("sub/util.mjs")).unwrap(),
            "export const UTIL = 42;\n"
        );
        // Emitted chunk was preserved, not overwritten by crate-local file.
        assert_eq!(fs::read(out_dir.join("btn.mjs")).unwrap(), chunk_js);
        // Missing and traversal paths were rejected / skipped.
        assert!(!out_dir.join("missing.js").exists());
        assert!(!out_dir.join("escape.js").exists());

        // Emitted list records copied local assets.
        let emitted_names: Vec<&str> = published
            .emitted
            .iter()
            .map(|f| f.relative_name.as_str())
            .collect();
        assert!(emitted_names.contains(&"helper.js"));
        assert!(emitted_names.contains(&"sub/util.mjs"));

        // Source paths are tracked in `local_assets` and merged into `dep_files`.
        assert_eq!(
            published.local_assets,
            vec![root_helper.clone(), src_util.clone()]
        );
        let dep_files = merge_dep_files(
            vec![crate_dir.join("Cargo.toml"), root_helper.clone()],
            &published.local_assets,
        );
        assert_eq!(
            dep_files,
            vec![crate_dir.join("Cargo.toml"), root_helper.clone(), src_util]
        );

        // Relative `./...` and `../...` imports are never reported as external npm packages.
        assert_eq!(
            published
                .manifest
                .as_ref()
                .expect("manifest")
                .external_imports,
            vec!["react".to_owned()]
        );

        // Same-file in-place out_dir does not truncate crate-local JS assets.
        let mut same_dir_ctx = sample_context(crate_dir.clone());
        same_dir_ctx.package.manifest_dir = crate_dir;
        same_dir_ctx.config.source_map = false;
        same_dir_ctx.config.dts = false;
        let in_place =
            publish_artifacts(&same_dir_ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
        assert_eq!(
            fs::read_to_string(&root_helper).unwrap(),
            "export const FROM = 'root';\n"
        );
        assert!(in_place.local_assets.contains(&root_helper));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn build_link_args_emits_dev_modules_only_for_dev_esm_and_updates_link_fp() {
        let mut ctx = sample_context(PathBuf::from("/ws/dist"));
        let toolchain = sample_toolchain("dylib-1", "mires-link-1");

        ctx.config.mode = BuildMode::Dev {
            cargo_release: false,
            dev_esm: false,
        };
        ctx.config.format = OutputFormat::Esm;
        let off_args = build_link_args(&ctx);
        assert!(!off_args.contains(&"js-dev-modules=on".to_owned()));
        let off_fp = compute_link_fp(&toolchain, &off_args, &[]);

        ctx.config.mode = BuildMode::Dev {
            cargo_release: false,
            dev_esm: true,
        };
        let on_args = build_link_args(&ctx);
        assert!(on_args.contains(&"js-dev-modules=on".to_owned()));
        let on_fp = compute_link_fp(&toolchain, &on_args, &[]);
        assert_ne!(off_fp, on_fp);

        // Ignored for non-Dev profiles.
        for profile in [
            Profile::ReleaseFast,
            Profile::ReleaseSpeed,
            Profile::ReleaseSize,
        ] {
            ctx.config.mode = BuildMode::resolve(profile, true, true, false);
            assert!(!build_link_args(&ctx).contains(&"js-dev-modules=on".to_owned()));
        }
    }

    #[test]
    fn build_link_args_emits_ecma_target_and_invalidates_only_link_fp() {
        let mut ctx = sample_context(PathBuf::from("/ws/dist"));
        let toolchain = sample_toolchain("dylib-1", "mires-link-1");
        ctx.config.mode = BuildMode::Release {
            profile: ReleaseProfile::Speed,
            debug_names: false,
        };

        let emit_args = build_emit_args(&ctx.config);
        let build_fp_before = compute_build_fp(&toolchain, ctx.config.panic, &emit_args, &[], 1);

        ctx.config.ecma_target = crate::cli::EcmaTarget::Es2020;
        let args_2020 = build_link_args(&ctx);
        assert!(args_2020.contains(&"js-ecma-target=2020".to_owned()));
        let link_fp_2020 = compute_link_fp(&toolchain, &args_2020, &[]);

        ctx.config.ecma_target = crate::cli::EcmaTarget::Es2018;
        let args_2018 = build_link_args(&ctx);
        assert!(args_2018.contains(&"js-ecma-target=2018".to_owned()));
        let link_fp_2018 = compute_link_fp(&toolchain, &args_2018, &[]);

        ctx.config.ecma_target = crate::cli::EcmaTarget::Latest;
        let args_latest = build_link_args(&ctx);
        assert!(args_latest.contains(&"js-ecma-target=latest".to_owned()));
        let link_fp_latest = compute_link_fp(&toolchain, &args_latest, &[]);

        let build_fp_after = compute_build_fp(
            &toolchain,
            ctx.config.panic,
            &build_emit_args(&ctx.config),
            &[],
            1,
        );
        assert_eq!(
            build_fp_before, build_fp_after,
            "switching --ecma-target must NOT invalidate build_fp / dependency .rlibs"
        );
        assert_ne!(link_fp_2020, link_fp_2018);
        assert_ne!(link_fp_2020, link_fp_latest);
        assert_ne!(link_fp_2018, link_fp_latest);
    }

    #[test]
    fn publish_artifacts_incrementally_copies_and_prunes_dev_parts_dir() {
        let root = env::temp_dir().join(format!(
            "cargo-mires-dev-parts-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let deps = root.join("deps");
        let out_dir = root.join("dist");
        let raw_parts = deps.join("demo-9999.parts");
        fs::create_dir_all(&raw_parts).unwrap();

        let barrel = concat!(
            "import * as __rt from \"./demo-9999.parts/runtime.mjs\";\n",
            "import { add } from \"./demo-9999.parts/p_demo_00.mjs\";\n",
            "export { add };\n",
        );
        let raw_artifact = deps.join("demo-9999");
        let uplifted = root.join("demo.wasm");
        fs::write(&raw_artifact, barrel).unwrap();
        fs::write(&uplifted, barrel).unwrap();
        fs::write(raw_parts.join("runtime.mjs"), "export const rt = 1;\n").unwrap();
        fs::write(
            raw_parts.join("p_demo_00.mjs"),
            "export function add(a, b) { return a + b; }\n",
        )
        .unwrap();
        fs::write(raw_parts.join("p_old_00.mjs"), "export function old() {}\n").unwrap();

        let mut ctx = sample_context(out_dir.clone());
        ctx.config.mode = BuildMode::Dev {
            cargo_release: false,
            dev_esm: true,
        };
        ctx.config.source_map = false;
        ctx.config.dts = false;
        let toolchain = sample_toolchain("dylib-1", "mires-link-1");

        let first = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
        let published_js = fs::read_to_string(out_dir.join("demo.mjs")).unwrap();
        assert!(published_js.contains("\"./demo.parts/runtime.mjs\""));
        assert!(published_js.contains("\"./demo.parts/p_demo_00.mjs\""));
        assert!(!published_js.contains("demo-9999.parts"));

        let out_parts = out_dir.join("demo.parts");
        assert!(out_parts.join("runtime.mjs").is_file());
        assert!(out_parts.join("p_demo_00.mjs").is_file());
        assert!(out_parts.join("p_old_00.mjs").is_file());
        assert!(first
            .emitted
            .iter()
            .any(|file| file.relative_name == "demo.parts" && file.path == out_parts));

        // Ensure subsequent mtime on a changed file is visibly distinct from unchanged files.
        let unchanged_dst = out_parts.join("runtime.mjs");
        let unchanged_mtime_before = fs::metadata(&unchanged_dst).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(25));

        fs::write(
            raw_parts.join("p_demo_00.mjs"),
            "export function add(a, b) { return a + b + 1; }\n",
        )
        .unwrap();
        fs::remove_file(raw_parts.join("p_old_00.mjs")).unwrap();
        fs::write(
            raw_parts.join("p_new_00.mjs"),
            "export function fresh() {}\n",
        )
        .unwrap();

        publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
        let unchanged_mtime_after = fs::metadata(&unchanged_dst).unwrap().modified().unwrap();
        assert_eq!(unchanged_mtime_before, unchanged_mtime_after);
        assert_eq!(
            fs::read_to_string(out_parts.join("p_demo_00.mjs")).unwrap(),
            "export function add(a, b) { return a + b + 1; }\n"
        );
        assert!(out_parts.join("p_new_00.mjs").is_file());
        assert!(!out_parts.join("p_old_00.mjs").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn decodes_and_formats_react_report_from_artifact_manifest() {
        let json = serde_json::json!({
            "schema": 3,
            "object_format": 1,
            "jir_schema": 1,
            "semantic_policy": "default",
            "syntax_ceiling": "latest",
            "entries": {},
            "artifacts": {},
            "react": {
                "schema": 1,
                "browser_dom_only": true,
                "templates_synthesized": 3,
                "custom_hooks_memoized": 1,
                "callbacks_stabilized": 2,
                "zero_copy_slots": 4,
                "scalar_states_unboxed": 1,
                "plugins": {
                    "ctx": false,
                    "portal": false,
                    "extra_hooks": false,
                    "child": true,
                    "svg": false,
                    "style": true,
                    "bool_attr": false,
                    "templates": true
                },
                "components": [
                    {
                        "name": "TradingTable",
                        "role": "exported-root",
                        "renderer": "direct-dom",
                        "memo_scopes": 2,
                        "keyed_lists": 1,
                        "templates": 1,
                        "callbacks_stabilized": 2,
                        "direct_hooks": true
                    },
                    {
                        "name": "InteropPanel",
                        "role": "exported-root",
                        "renderer": "react-vdom",
                        "reason": "forced-react-attr",
                        "memo_scopes": 1,
                        "keyed_lists": 0,
                        "templates": 0,
                        "callbacks_stabilized": 0,
                        "direct_hooks": false
                    }
                ]
            }
        });
        let doc: ArtifactManifest = serde_json::from_value(json).expect("decode manifest");
        let report = doc.react.as_ref().expect("react report present");
        let table = report.format_table();
        assert!(table.contains("browser_dom_only=true"), "{table}");
        assert!(
            table.contains("plugins=[child, style, templates]"),
            "{table}"
        );
        assert!(
            table.contains("TradingTable") && table.contains("direct-dom"),
            "{table}"
        );
        assert!(
            table.contains("InteropPanel") && table.contains("forced-react-attr"),
            "{table}"
        );
    }

    #[test]
    fn publishes_per_chunk_use_client_and_rewritten_npm_source_maps() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = env::temp_dir().join(format!(
            "cargo-mires-chunk-use-client-{}-{nanos}",
            std::process::id()
        ));
        let deps = root.join("deps");
        let out_dir = root.join("dist");
        fs::create_dir_all(&deps).unwrap();

        let primary_js = b"import { useState } from \"react\";\nexport function App() {}\n";
        let widget_js =
            b"import { jsx } from \"react/jsx-runtime\";\nexport function Widget() {}\n";
        let ssr_js =
            b"import { renderToString } from \"react-dom/server\";\nexport function render() {}\n";
        let util_js = b"export function add(a, b) { return a + b; }\n";

        let raw_artifact = deps.join("demo-7777");
        let uplifted = root.join("demo.wasm");
        fs::write(&raw_artifact, primary_js).unwrap();
        fs::write(&uplifted, primary_js).unwrap();
        fs::write(deps.join("widget.mjs"), widget_js).unwrap();
        fs::write(
            deps.join("widget.mjs.map"),
            r#"{"version":3,"file":"widget.wasm","sources":["/Users/alice/.cargo/registry/src/idx/foo-1.0/src/lib.rs"],"sourcesContent":["fn x() {}"],"mappings":"AAAA"}"#,
        )
        .unwrap();
        fs::write(deps.join("ssr.mjs"), ssr_js).unwrap();
        fs::write(
            deps.join("ssr.mjs.map"),
            r#"{"version":3,"file":"ssr.wasm","sources":["/Users/alice/secret/src/ssr.rs"],"sourcesContent":["fn ssr() {}"],"mappings":"AAAA"}"#,
        )
        .unwrap();
        fs::write(deps.join("util.mjs"), util_js).unwrap();

        let mut demo_art =
            test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
        demo_art.imports = BTreeMap::from([("react".to_owned(), None)]);
        let mut widget_art =
            test_artifact(ArtifactKind::Program, widget_js.len() as u64, zero_sha());
        widget_art.source_map = Some("widget.mjs.map".to_owned());
        widget_art.imports = BTreeMap::from([("react/jsx-runtime".to_owned(), None)]);
        let mut ssr_art = test_artifact(ArtifactKind::Program, ssr_js.len() as u64, zero_sha());
        ssr_art.source_map = Some("ssr.mjs.map".to_owned());
        ssr_art.imports = BTreeMap::from([
            ("react-dom/server".to_owned(), None),
            ("react".to_owned(), None),
        ]);
        let util_art = test_artifact(ArtifactKind::Program, util_js.len() as u64, zero_sha());
        let manifest = test_manifest(
            BTreeMap::from([
                ("demo".to_owned(), test_entry(EntryKind::Entry, "demo-7777")),
                (
                    "widget".to_owned(),
                    test_entry(EntryKind::Entry, "widget.mjs"),
                ),
                ("ssr".to_owned(), test_entry(EntryKind::Entry, "ssr.mjs")),
                ("util".to_owned(), test_entry(EntryKind::Entry, "util.mjs")),
            ]),
            BTreeMap::from([
                ("demo-7777".to_owned(), demo_art),
                ("widget.mjs".to_owned(), widget_art),
                ("ssr.mjs".to_owned(), ssr_art),
                ("util.mjs".to_owned(), util_art),
            ]),
        );
        fs::write(
            deps.join("demo-7777.artifacts.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let mut ctx = sample_context(out_dir.clone());
        ctx.workspace_root = root.clone();
        ctx.config.use_client = true;
        ctx.config.source_map = true;
        ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());
        let toolchain = sample_toolchain("dylib-1", "mires-link-1");

        let published =
            publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();

        // Primary and React client chunk get `"use client";\n`.
        assert!(fs::read_to_string(out_dir.join("demo.mjs"))
            .unwrap()
            .starts_with("\"use client\";\n"));
        assert!(fs::read_to_string(out_dir.join("widget.mjs"))
            .unwrap()
            .starts_with("\"use client\";\n"));

        // SSR chunk and non-React utility chunk must NOT get `"use client"`.
        assert!(!fs::read_to_string(out_dir.join("ssr.mjs"))
            .unwrap()
            .contains("use client"));
        assert!(!fs::read_to_string(out_dir.join("util.mjs"))
            .unwrap()
            .contains("use client"));

        // Chunk source maps are rewritten for publish (`file`, redacted paths, stripped sourcesContent)
        // and shifted by 1 line only when `"use client"` was prepended.
        let widget_map: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out_dir.join("widget.mjs.map")).unwrap())
                .unwrap();
        assert_eq!(widget_map["file"], "widget.mjs");
        assert_eq!(
            widget_map["sources"],
            serde_json::json!(["cargo://foo-1.0/src/lib.rs"])
        );
        assert!(widget_map.get("sourcesContent").is_none());
        assert_eq!(widget_map["mappings"], ";AAAA");

        let ssr_map: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out_dir.join("ssr.mjs.map")).unwrap())
                .unwrap();
        assert_eq!(ssr_map["file"], "ssr.mjs");
        assert_eq!(ssr_map["sources"], serde_json::json!(["<external>/ssr.rs"]));
        assert!(ssr_map.get("sourcesContent").is_none());
        assert_eq!(ssr_map["mappings"], "AAAA");

        // Chunk sha256 matches actual bytes written on disk.
        let widget_chunk = published
            .manifest
            .as_ref()
            .unwrap()
            .chunks
            .iter()
            .find(|c| c.name == "widget")
            .unwrap();
        let disk_bytes = fs::read(out_dir.join("widget.mjs")).unwrap();
        assert_eq!(widget_chunk.bytes, disk_bytes.len() as u64);
        assert_eq!(widget_chunk.sha256, mires_config::sha256_bytes(&disk_bytes));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn extract_published_chunks_does_not_revive_stale_sidecars_on_disk() {
        let dir = crate::util::TempDirGuard::create_unique(
            &env::temp_dir(),
            "cargo-mires-stale-sidecars",
        )
        .unwrap();
        let out_dir = dir.path().join("dist");
        let deps = dir.path().join("deps");
        fs::create_dir_all(&out_dir).unwrap();
        fs::create_dir_all(&deps).unwrap();

        let chunk_bytes = b"export function widget() { return 1; }\n";
        let chunk_sha = mires_config::sha256_bytes(chunk_bytes);
        fs::write(out_dir.join("widget.mjs"), chunk_bytes).unwrap();
        // Pre-existing stale sidecars in out_dir from an earlier build.
        fs::write(out_dir.join("widget.mjs.map"), r#"{"version":3}"#).unwrap();
        fs::write(
            out_dir.join("widget.d.mts"),
            "export function widget(): number;\n",
        )
        .unwrap();
        fs::write(
            out_dir.join("widget.d.ts"),
            "export function widget(): number;\n",
        )
        .unwrap();

        // 1. Manifest omits `source_map` and `declarations`: even with flags enabled, stale
        //    on-disk sidecars must NOT be picked up.
        let manifest_without_sidecars = test_manifest(
            BTreeMap::from([(
                "widget".to_owned(),
                test_entry(EntryKind::Entry, "widget.mjs"),
            )]),
            BTreeMap::from([(
                "widget.mjs".to_owned(),
                test_artifact(
                    ArtifactKind::Program,
                    chunk_bytes.len() as u64,
                    chunk_sha.clone(),
                ),
            )]),
        );
        let chunks = extract_published_chunks(
            &manifest_without_sidecars,
            None,
            &out_dir,
            &BTreeMap::new(),
            true,
            true,
        )
        .unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].source_map, None);
        assert_eq!(chunks[0].dts, None);

        // 2. Manifest lists sidecars, but build disabled them (`include_source_map = false`,
        //    `include_dts = false`): stale on-disk sidecars must still be excluded.
        let mut widget_with_sidecars = test_artifact(
            ArtifactKind::Program,
            chunk_bytes.len() as u64,
            chunk_sha.clone(),
        );
        widget_with_sidecars.source_map = Some("widget.mjs.map".to_owned());
        widget_with_sidecars.declarations = Some("widget.d.mts".to_owned());
        let manifest_with_sidecars = test_manifest(
            BTreeMap::from([(
                "widget".to_owned(),
                test_entry(EntryKind::Entry, "widget.mjs"),
            )]),
            BTreeMap::from([("widget.mjs".to_owned(), widget_with_sidecars)]),
        );
        let disabled = extract_published_chunks(
            &manifest_with_sidecars,
            None,
            &out_dir,
            &BTreeMap::new(),
            false,
            false,
        )
        .unwrap();
        assert_eq!(disabled.len(), 1);
        assert_eq!(disabled[0].source_map, None);
        assert_eq!(disabled[0].dts, None);

        // 3. When both flags and manifest declarations are present, the declared paths are returned.
        let enabled = extract_published_chunks(
            &manifest_with_sidecars,
            None,
            &out_dir,
            &BTreeMap::new(),
            true,
            true,
        )
        .unwrap();
        assert_eq!(enabled.len(), 1);
        assert_eq!(enabled[0].source_map, Some(out_dir.join("widget.mjs.map")));
        assert_eq!(enabled[0].dts, Some(out_dir.join("widget.d.mts")));

        // 4. End-to-end `publish_artifacts` into the same `out_dir` with `source_map = false` and
        //    `dts = false` must keep stale sidecars out of both `JsonChunkInfo` and `package.json`.
        let primary_js = b"export function main() {}\n";
        let raw_artifact = deps.join("demo-9999");
        let uplifted = dir.path().join("demo.wasm");
        fs::write(&raw_artifact, primary_js).unwrap();
        fs::write(&uplifted, primary_js).unwrap();
        fs::write(deps.join("widget.mjs"), chunk_bytes).unwrap();
        let e2e_manifest = test_manifest(
            BTreeMap::from([
                ("demo".to_owned(), test_entry(EntryKind::Entry, "demo-9999")),
                (
                    "widget".to_owned(),
                    test_entry(EntryKind::Entry, "widget.mjs"),
                ),
            ]),
            BTreeMap::from([
                (
                    "demo-9999".to_owned(),
                    test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha()),
                ),
                (
                    "widget.mjs".to_owned(),
                    test_artifact(ArtifactKind::Program, chunk_bytes.len() as u64, chunk_sha),
                ),
            ]),
        );
        fs::write(
            deps.join("demo-9999.artifacts.json"),
            serde_json::to_vec_pretty(&e2e_manifest).unwrap(),
        )
        .unwrap();

        let mut ctx = sample_context(out_dir);
        ctx.workspace_root = dir.path().to_path_buf();
        ctx.config.source_map = false;
        ctx.config.dts = false;
        ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());
        let toolchain = sample_toolchain("dylib-1", "mires-link-1");

        let published =
            publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
        let pub_chunks = &published.manifest.as_ref().unwrap().chunks;
        assert_eq!(pub_chunks.len(), 1);
        assert_eq!(pub_chunks[0].source_map, None);
        assert_eq!(pub_chunks[0].dts, None);

        let pkg: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(published.package_json.as_ref().unwrap()).unwrap(),
        )
        .unwrap();
        assert!(
            pkg["exports"]["./widget"].get("types").is_none(),
            "stale .d.mts/.d.ts must not be revived in package.json: {pkg}"
        );
    }
}
