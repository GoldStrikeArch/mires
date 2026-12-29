//! Resolved build/check plans, linker argument synthesis, and human/JSON build reporting.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Instant;

use mires_config::{BuildJsonOutput, JsonChunkInfo, ReactArtifactReport, IPC_JSON_SCHEMA};

use crate::cli::{
    BuildCliOptions, CargoSelection, CheckCliOptions, MessageFormat, OutputFormat, PackCliOptions,
    Profile, RuntimeDelivery,
};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::metadata::{
    self, BuildMode, CheckContext, ChunkPlan, PackageContext, ResolvedBuildConfig, SelectedTarget,
};
use crate::sysroot::{self, SysrootRequest, ToolchainInfo};
use crate::toolchain;
use crate::util::{print_artifact_summary, target_rustflags_env_name};
use crate::wrapper::{self, WrapperConfig, WrapperMode};

use super::compile::{append_common_cargo_flags, run_cargo_rustc};
use super::fingerprint::{build_target_rustflags, effective_cfgs};
use super::manifest::merge_dep_files;
use super::publish::{same_existing_file, ArtifactPublisher, EmittedFile, PublishedArtifacts};
use super::verify;

/// Minimal artifact summary returned to `cargo mires types`.
pub(crate) struct TypesBuildArtifacts {
    pub manifest_dir: PathBuf,
    pub js_dir: Option<PathBuf>,
    pub dts: Option<PathBuf>,
    pub chunks: Vec<JsonChunkInfo>,
}

/// Reachability-backed build artifacts returned to `cargo mires doctor --project`.
pub(crate) struct DoctorBuildArtifacts {
    pub package_name: String,
    pub manifest_dir: PathBuf,
    pub js_dir: Option<PathBuf>,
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
    pub(super) cargo: CargoSelection,
    pub(super) mires_root: Option<PathBuf>,
    pub(super) react_report: bool,
    pub(super) verify: bool,
    pub(super) verbose: bool,
    pub(super) ctx: PackageContext,
}

const PUBLISH_LOCK_FILE_NAME: &str = ".mires-publish-lock";

/// RAII exclusive advisory lock on `<target_dir>/<target_name>/<profile_dir>/.mires-publish-lock`
/// held across `cargo rustc` through [`ArtifactPublisher::publish`].
///
/// Cargo releases its own `.cargo-lock` when `cargo rustc` exits, leaving a race window where a
/// concurrent `cargo-mires` build with different `--features` sharing the same `target_dir` can
/// uplift its artifact over the shared top-level `target/<triple>/<profile>/<crate>.wasm` path
/// before the first build reads it during publish. Locking this sibling file (never `.cargo-lock`
/// itself) serializes `compile + publish` without conflicting with child `cargo rustc`.
pub(super) struct BuildPublishLock {
    file: fs::File,
}

impl BuildPublishLock {
    pub(super) fn acquire_for_build(
        target_dir: &Path,
        target_name: &str,
        cargo_release: bool,
    ) -> Result<Option<Self>> {
        let mut comps = Path::new(target_name).components();
        if target_name.is_empty()
            || !matches!(comps.next(), Some(std::path::Component::Normal(_)))
            || comps.next().is_some()
        {
            return Ok(None);
        }
        let profile_dir = if cargo_release { "release" } else { "debug" };
        let lock_dir = target_dir.join(target_name).join(profile_dir);
        Self::acquire(&lock_dir).map(Some)
    }

    pub(super) fn acquire(lock_dir: &Path) -> Result<Self> {
        fs::create_dir_all(lock_dir).map_err(|err| {
            io_err(
                format!("failed to create build lock dir `{}`", lock_dir.display()),
                err,
            )
        })?;
        let lock_path = lock_dir.join(PUBLISH_LOCK_FILE_NAME);
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|err| {
                io_err(
                    format!("failed to open build lock `{}`", lock_path.display()),
                    err,
                )
            })?;
        file.lock().map_err(|err| {
            io_err(
                format!("failed to acquire build lock `{}`", lock_path.display()),
                err,
            )
        })?;
        Ok(Self { file })
    }
}

impl Drop for BuildPublishLock {
    fn drop(&mut self) {
        if self.file.unlock().is_err() {
            // Closing the file handle also releases the lock on Unix and Windows.
        }
    }
}

/// Output of a completed `cargo rustc` invocation, ready to be published into `out_dir`.
pub(crate) struct CompiledBuild {
    pub(super) plan: BuildPlan,
    pub(super) toolchain: ToolchainInfo,
    pub(super) artifact_path: PathBuf,
    pub(super) recorded_raw: Option<PathBuf>,
    pub(super) publish_lock: Option<BuildPublishLock>,
}

/// Published build outputs paired with their resolved [`BuildPlan`] for reporting or downstream
/// callers (`types`, `doctor --project`).
pub(crate) struct PublishedBuild {
    pub(super) plan: BuildPlan,
    pub(super) artifacts: PublishedArtifacts,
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
        Self::from_context(opts, ctx)
    }

    /// Construct a [`BuildPlan`] from a preloaded [`PackageContext`] (used by `watch` to reuse
    /// metadata across warm source-only edits).
    pub(crate) fn from_context(opts: &BuildCliOptions, ctx: PackageContext) -> Result<Self> {
        if opts.emit.verify && ctx.config.npm.is_none() {
            return Err(MiresError::Cli(
                "`--verify` requires `--npm` (or `[package.metadata.mires.npm]` enabled in `Cargo.toml`)"
                    .to_owned(),
            ));
        }
        Ok(Self {
            cargo: opts.cargo.clone(),
            mires_root: opts.compile.mires_root.clone(),
            react_report: opts.emit.react_report,
            verify: opts.emit.verify,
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

    /// Ensure the matching Mires sysroot and invoke `cargo rustc` (or direct leaf replay),
    /// advancing this plan to a [`CompiledBuild`].
    pub(crate) fn compile(self) -> Result<CompiledBuild> {
        let toolchain = ensure_toolchain_for_plan(&self)?;
        self.compile_with_toolchain(toolchain)
    }

    /// Compile using a pre-validated [`ToolchainInfo`] (retained across `cargo mires watch`
    /// rebuilds to avoid re-hashing `mires-link` and the backend dylib on every edit).
    pub(crate) fn compile_with_toolchain(self, toolchain: ToolchainInfo) -> Result<CompiledBuild> {
        let target_dir = self
            .cargo
            .target_dir
            .as_deref()
            .unwrap_or(&self.ctx.target_directory);
        let publish_lock = BuildPublishLock::acquire_for_build(
            target_dir,
            toolchain.target.name(),
            self.ctx.config.cargo_release(),
        )?;
        let emit_args = build_emit_args(&self.ctx.config);
        let link_args = build_link_args(&self.ctx);
        let compiled = run_cargo_rustc(&self, &toolchain, &emit_args, &link_args)?;

        Ok(CompiledBuild {
            plan: self,
            toolchain,
            artifact_path: compiled.artifact_path,
            recorded_raw: compiled.recorded_raw,
            publish_lock,
        })
    }
}

/// Resolve and verify the matching [`ToolchainInfo`] / sysroot for a [`BuildPlan`].
pub(crate) fn ensure_toolchain_for_plan(plan: &BuildPlan) -> Result<ToolchainInfo> {
    sysroot::ensure_sysroot(&SysrootRequest {
        mires_root_override: plan.mires_root.as_deref(),
        profile: plan.ctx.config.profile(),
        panic: plan.ctx.config.panic,
        panic_fmt: plan.ctx.config.panic_fmt,
        rust_opt_level: None,
        clean: false,
        verbose: plan.verbose,
    })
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
                    js_dir: ctx.js_dir.map(|dir| dir.to_string_lossy().into_owned()),
                    use_client: Some(
                        match ctx.config.use_client {
                            crate::cli::UseClientMode::Always => "always",
                            crate::cli::UseClientMode::Auto => "auto",
                            crate::cli::UseClientMode::Off => "off",
                        }
                        .to_owned(),
                    ),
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
            parent_env: None,
        }
        .to_env_json()?;

        let mut cmd = toolchain::cargo_command_for_channel(&toolchain.channel);
        cmd.arg("check");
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
        cmd.env("RUSTC_WRAPPER", &wrapper_exe)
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
        js_dir: ctx.js_dir,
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
        js_dir: ctx.js_dir,
        program: published.artifacts.program,
        dts: published.artifacts.dts,
        chunk_programs,
        external_imports,
    })
}

/// Run `cargo mires build`: resolve plan, ensure sysroot & compile, publish artifacts, optionally
/// run full `--verify`, and report.
pub fn run_build(opts: &BuildCliOptions) -> Result<()> {
    let started = Instant::now();
    let plan = BuildPlan::resolve(opts)?;
    let toolchain = ensure_toolchain_for_plan(&plan)?;
    let _local_assets = run_build_with_plan(plan, toolchain, started)?;
    Ok(())
}

/// Run a resolved [`BuildPlan`] with a pre-validated [`ToolchainInfo`], publish artifacts,
/// optionally run full `--verify`, emit the build report, and return published local JS/TS/TSX
/// asset dependencies for `cargo mires watch`.
pub(crate) fn run_build_with_plan(
    plan: BuildPlan,
    toolchain: ToolchainInfo,
    started: Instant,
) -> Result<Vec<PathBuf>> {
    let verify_full = plan.verify;
    let require_declared_deps = plan
        .context()
        .config
        .npm
        .as_ref()
        .is_none_or(|cfg| cfg.infer_peer_dependencies);
    let out_dir = plan.context().config.out_dir.clone();
    let message_format = plan.context().config.message_format;
    let compiled = plan.compile_with_toolchain(toolchain)?;
    let published = ArtifactPublisher::publish(compiled)?;
    let local_assets = published.artifacts.local_assets.clone();
    let verify_report = if verify_full {
        Some(verify::verify_npm_package_full(
            &out_dir,
            require_declared_deps,
        )?)
    } else {
        None
    };
    published.report(started.elapsed().as_secs_f64())?;
    if let (MessageFormat::Human, Some(rep)) = (message_format, verify_report) {
        println!(
            "Verified npm package `{}` ({} file(s), {} JS syntax-checked, {} declaration(s)).",
            rep.package_name, rep.covered_files, rep.node_syntax_checked, rep.dts_files_checked
        );
    }
    Ok(local_assets)
}

/// Run `cargo mires pack [--verify] [build flags...]`: build with `--release --npm` defaults,
/// verify the npm package, pack a `.tgz` via `npm pack`, and with `--verify` extract and verify
/// the actual packed tarball contents.
pub fn run_pack(opts: &PackCliOptions) -> Result<()> {
    let started = Instant::now();
    let plan = BuildPlan::resolve(&opts.build)?;
    let verify_tarball = plan.verify;
    let require_declared_deps = plan
        .context()
        .config
        .npm
        .as_ref()
        .is_none_or(|cfg| cfg.infer_peer_dependencies);
    let out_dir = plan.context().config.out_dir.clone();
    let message_format = plan.context().config.message_format;
    let compiled = plan.compile()?;
    let published = ArtifactPublisher::publish(compiled)?;
    let tarball = verify::run_npm_pack(&out_dir)?;
    let verify_report = if verify_tarball {
        Some(verify::verify_packed_tarball(
            &tarball,
            require_declared_deps,
        )?)
    } else {
        None
    };
    let elapsed = started.elapsed().as_secs_f64();
    published.report(elapsed)?;
    if message_format == MessageFormat::Human {
        let tarball_bytes = fs::metadata(&tarball).map(|m| m.len()).unwrap_or(0);
        println!(
            "Packed npm tarball: {} ({})",
            tarball.display(),
            crate::util::format_size(tarball_bytes)
        );
        if let Some(rep) = verify_report {
            println!(
                "Verified packed tarball `{}` ({} file(s), {} JS syntax-checked, {} declaration(s)).",
                rep.package_name,
                rep.covered_files,
                rep.node_syntax_checked,
                rep.dts_files_checked
            );
        }
    }
    Ok(())
}

/// Run `cargo mires check`: resolve check plan, ensure sysroot, invoke `cargo check` with
/// `WrapperMode::Check`.
pub fn run_check(opts: &CheckCliOptions) -> Result<()> {
    CheckPlan::resolve(opts)?.execute()
}

pub(super) fn build_emit_args(config: &ResolvedBuildConfig) -> Vec<String> {
    vec![format!("js-profile={}", config.profile().as_str())]
}

pub(super) fn build_link_args(ctx: &PackageContext) -> Vec<String> {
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

pub(super) fn print_react_report(report: Option<&ReactArtifactReport>, profile: Profile) {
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
    use std::fs;
    use std::path::{Path, PathBuf};

    use mires_config::{BuildJsonOutput, Modules, Profile, RuntimeMode, IPC_JSON_SCHEMA};

    use crate::npm;

    #[test]
    fn build_json_output_serializes_optional_js_dir_and_local_versions_prefer_js_dir() {
        let out_without = BuildJsonOutput::<serde_json::Value> {
            schema: IPC_JSON_SCHEMA,
            package: "demo".to_owned(),
            profile: Profile::Dev,
            format: Modules::Esm,
            runtime: RuntimeMode::Inline,
            out_dir: PathBuf::from("dist"),
            program: PathBuf::from("dist/demo.mjs"),
            source_map: None,
            dts: None,
            runtime_file: None,
            package_json: None,
            manifest_path: None,
            manifest: None,
            chunks: Vec::new(),
            external_imports: Vec::new(),
            extra_files: Vec::new(),
            dep_files: Vec::new(),
            js_dir: None,
            use_client: None,
            elapsed_secs: 0.1,
        };
        let v_without: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&out_without).unwrap()).unwrap();
        assert!(v_without.get("js_dir").is_none());

        let mut out_with = out_without;
        out_with.js_dir = Some("../web".to_owned());
        let v_with: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&out_with).unwrap()).unwrap();
        assert_eq!(v_with["js_dir"], "../web");

        // Verify sibling js_dir takes precedence in `npm::read_local_package_versions`.
        let root =
            std::env::temp_dir().join(format!("cargo-mires-publish-js-dir-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let rust_dir = root.join("rust");
        let web_dir = root.join("web");
        fs::create_dir_all(&rust_dir).unwrap();
        fs::create_dir_all(&web_dir).unwrap();
        fs::write(
            web_dir.join("package.json"),
            r#"{"dependencies": {"react": "19.1.0", "lucide-react": "^0.511.0"}}"#,
        )
        .unwrap();
        fs::write(
            root.join("package.json"),
            r#"{"dependencies": {"react": "^18.0.0"}}"#,
        )
        .unwrap();

        let versions = npm::read_local_package_versions(&[
            web_dir.as_path(),
            rust_dir.as_path(),
            Path::new(&root),
        ]);
        assert_eq!(versions.get("react").map(String::as_str), Some("^19.1.0"));
        assert_eq!(
            versions.get("lucide-react").map(String::as_str),
            Some("^0.511.0")
        );

        let _ = fs::remove_dir_all(&root);
    }
}
