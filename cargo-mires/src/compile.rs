//! Standalone single-file Rust-to-JavaScript compilation (`cargo mires compile <input.rs>`).
//!
//! Pure-Rust driver that reuses `cargo-mires`'s toolchain/sysroot resolution and invokes
//! the pinned `rustc` + `rustc_codegen_mires` + `mires-link` directly on a single `.rs` file
//! (zero bash scripts, zero Node.js dependency, works on macOS, Linux, and Windows).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use mires_config::{CompileJsonOutput, IPC_JSON_SCHEMA};

use crate::build_cmd;
use crate::cli::{
    CfgSpec, CompileCliOptions, EcmaTarget, Edition, ExternArg, MessageFormat, OutputFormat,
    PanicFmt, PanicMode, Profile, ProfileSelection, RuntimeDelivery, RuntimeMode,
};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::metadata::BuildMode;
use crate::sysroot::{self, SysrootRequest, ToolchainInfo};
use crate::util::{
    append_ext, find_artifact_manifest, find_dts_sidecar, print_program_artifact_summary,
};

/// Fully resolved settings for a single-file compilation.
#[expect(
    clippy::struct_excessive_bools,
    reason = "resolved CLI config with orthogonal emit sidecar, boundary-check, and verbosity flags"
)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedCompileConfig {
    pub input: PathBuf,
    pub out: PathBuf,
    pub out_dir: PathBuf,
    pub crate_name: String,
    pub mode: BuildMode,
    pub ecma_target: EcmaTarget,
    pub format: OutputFormat,
    pub runtime: RuntimeDelivery,
    pub dts: bool,
    pub source_map: bool,
    pub boundary_checks: bool,
    pub panic: PanicMode,
    pub panic_fmt: PanicFmt,
    pub edition: Edition,
    pub externs: Vec<ExternArg>,
    pub search_dirs: Vec<PathBuf>,
    pub cfgs: Vec<CfgSpec>,
    pub message_format: MessageFormat,
    pub verbose: bool,
}

impl ResolvedCompileConfig {
    #[must_use]
    pub const fn profile(&self) -> Profile {
        self.mode.profile()
    }
}

/// Move-consumed proof that a [`ResolvedCompileConfig`]'s input source file exists on disk
/// and is ready to compile with `rustc`.
struct CompilePlan {
    cfg: ResolvedCompileConfig,
    mires_root: Option<PathBuf>,
}

/// Completed single-file compilation ready for sidecar discovery, external runtime emission,
/// and human/JSON reporting.
struct CompiledSingleFile {
    cfg: ResolvedCompileConfig,
    toolchain: ToolchainInfo,
}

impl CompilePlan {
    fn resolve(opts: &CompileCliOptions) -> Result<Self> {
        let cfg = resolve_compile_config(opts)?;
        if !cfg.input.is_file() {
            return Err(MiresError::Build(format!(
                "input source file `{}` does not exist",
                cfg.input.display()
            )));
        }
        Ok(Self {
            cfg,
            mires_root: opts.mires_root.clone(),
        })
    }

    fn compile(self) -> Result<CompiledSingleFile> {
        let cfg = &self.cfg;
        fs::create_dir_all(&cfg.out_dir).map_err(|err| {
            io_err(
                format!(
                    "failed to create output directory `{}`",
                    cfg.out_dir.display()
                ),
                err,
            )
        })?;

        let toolchain = sysroot::ensure_sysroot(&SysrootRequest {
            mires_root_override: self.mires_root.as_deref(),
            profile: cfg.profile(),
            panic: cfg.panic,
            panic_fmt: cfg.panic_fmt,
            rust_opt_level: None,
            clean: false,
            verbose: cfg.verbose,
        })?;

        let rustc_args = build_rustc_args(cfg, &toolchain);
        if cfg.verbose {
            eprintln!("cargo-mires (compile): rustc {}", rustc_args.join(" "));
        }

        if let Err(err) = fs::remove_file(&cfg.out) {
            if err.kind() != std::io::ErrorKind::NotFound {
                return Err(io_err(
                    format!("failed to remove stale output `{}`", cfg.out.display()),
                    err,
                ));
            }
        }

        let mut cmd = Command::new("rustc");
        cmd.args(&rustc_args);
        sysroot::scrub_cargo_env(&mut cmd);
        cmd.env("MIRES_LINK_BIN", &toolchain.mires_link_path)
            .stdout(match cfg.message_format {
                MessageFormat::Human => Stdio::inherit(),
                MessageFormat::Json => Stdio::null(),
            })
            .stderr(Stdio::inherit());

        let status = cmd
            .status()
            .map_err(|err| io_err("failed to invoke `rustc`", err))?;

        if !status.success() {
            let _ = fs::remove_file(&cfg.out);
            return Err(command_failed(
                "rustc",
                format!("compiling `{}` exited with {status}", cfg.input.display()),
            ));
        }

        if !cfg.out.is_file() {
            return Err(MiresError::Build(format!(
                "`rustc` succeeded but expected output `{}` was not created",
                cfg.out.display()
            )));
        }

        Ok(CompiledSingleFile {
            cfg: self.cfg,
            toolchain,
        })
    }
}

impl CompiledSingleFile {
    fn publish_and_report(self, elapsed_secs: f64) -> Result<()> {
        let cfg = self.cfg;
        let source_map = if cfg.source_map {
            let candidate = append_ext(&cfg.out, ".map");
            candidate.is_file().then_some(candidate)
        } else {
            None
        };

        let dts = if cfg.dts {
            find_dts_sidecar(&cfg.out)
        } else {
            None
        };

        let manifest_path = find_artifact_manifest(&cfg.out);

        let mut runtime_file: Option<PathBuf> = None;
        if let Some(shim_module) = cfg.runtime.shim_module() {
            if let Some(shim_rel) = build_cmd::external_shim_relative_path_str(shim_module) {
                let manifest = manifest_path.as_ref().ok_or_else(|| {
                    MiresError::Build(format!(
                        "external runtime requested, but no artifact manifest was found beside `{}`",
                        cfg.out.display()
                    ))
                })?;
                let out_shim_path = cfg.out_dir.join(&shim_rel);
                if let Some(parent) = out_shim_path.parent() {
                    fs::create_dir_all(parent).map_err(|err| {
                        io_err(format!("failed to create `{}`", parent.display()), err)
                    })?;
                }
                build_cmd::emit_external_runtime(
                    &self.toolchain.mires_link_path,
                    cfg.format,
                    cfg.mode.is_release(),
                    manifest,
                    &out_shim_path,
                )?;
                runtime_file = Some(out_shim_path);
            }
        }

        match cfg.message_format {
            MessageFormat::Human => {
                let header = format!(
                    "Compiled `{}` ({}, {} runtime, profile={}) in {elapsed_secs:.2}s:",
                    cfg.input.display(),
                    cfg.format,
                    cfg.runtime,
                    cfg.profile()
                );
                print_program_artifact_summary(
                    &header,
                    &cfg.out,
                    source_map.as_deref(),
                    dts.as_deref(),
                    runtime_file.as_deref(),
                );
            }
            MessageFormat::Json => {
                let profile = cfg.profile();
                let output = CompileJsonOutput {
                    schema: IPC_JSON_SCHEMA,
                    input: cfg.input,
                    crate_name: cfg.crate_name,
                    profile,
                    format: cfg.format,
                    runtime: cfg.runtime.mode(),
                    edition: cfg.edition,
                    out_dir: cfg.out_dir,
                    program: cfg.out,
                    source_map,
                    dts,
                    runtime_file,
                    manifest_path,
                    elapsed_secs,
                };
                let json = serde_json::to_string(&output).map_err(|err| {
                    MiresError::Build(format!("failed to serialize compile JSON output: {err}"))
                })?;
                println!("{json}");
            }
        }

        Ok(())
    }
}

/// Execute `cargo mires compile <input.rs>`.
pub fn run_compile(opts: &CompileCliOptions) -> Result<()> {
    let started = Instant::now();
    let compiled = CompilePlan::resolve(opts)?.compile()?;
    compiled.publish_and_report(started.elapsed().as_secs_f64())
}

/// Resolve defaults and output paths from raw `CompileCliOptions`.
pub fn resolve_compile_config(opts: &CompileCliOptions) -> Result<ResolvedCompileConfig> {
    let profile = ProfileSelection::resolve_with_default(opts.profile, Profile::Dev);
    let mode = BuildMode::resolve(profile, profile.is_release(), false, opts.debug_names);
    let ecma_target = opts
        .ecma_target
        .unwrap_or_else(|| EcmaTarget::default_for_profile(profile));
    let format = opts.format.unwrap_or(OutputFormat::Esm);
    let runtime = RuntimeDelivery::resolve_esm(
        opts.runtime.unwrap_or(RuntimeMode::Inline),
        opts.shim_module.clone(),
    );
    let dts = opts.dts.unwrap_or(true);
    let source_map = opts.source_map.unwrap_or(true);
    let boundary_checks = opts.boundary_checks.unwrap_or(true);
    let panic = opts.panic.unwrap_or(PanicMode::Abort);
    let panic_fmt = opts
        .panic_fmt
        .unwrap_or_else(|| PanicFmt::default_for_profile(profile));
    let edition = opts.edition.unwrap_or(Edition::E2021);
    let message_format = opts.message_format.unwrap_or(MessageFormat::Human);

    let stem = opts
        .input
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            MiresError::Cli(format!(
                "input path `{}` has no valid UTF-8 file stem",
                opts.input.display()
            ))
        })?;

    let out = opts
        .out
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("{stem}.{}", format.extension())));

    let out_dir = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    let crate_name = opts
        .crate_name
        .clone()
        .unwrap_or_else(|| derive_crate_name(stem));

    Ok(ResolvedCompileConfig {
        input: opts.input.clone(),
        out,
        out_dir,
        crate_name,
        mode,
        ecma_target,
        format,
        runtime,
        dts,
        source_map,
        boundary_checks,
        panic,
        panic_fmt,
        edition,
        externs: opts.externs.clone(),
        search_dirs: opts.search_dirs.clone(),
        cfgs: opts.cfgs.clone(),
        message_format,
        verbose: opts.verbose,
    })
}

/// Build the exact `rustc` CLI arguments for compiling a standalone `.rs` file with Mires.
pub fn build_rustc_args(cfg: &ResolvedCompileConfig, toolchain: &ToolchainInfo) -> Vec<String> {
    let profile = cfg.profile();
    let is_release = cfg.mode.is_release();
    let mut args = vec![
        format!("+{}", toolchain.channel),
        format!("-Zcodegen-backend={}", toolchain.dylib_path.display()),
        "--edition".to_owned(),
        cfg.edition.as_str().to_owned(),
        "--target".to_owned(),
        toolchain.target.rustc_arg().into_owned(),
    ];

    if toolchain.target.is_json() {
        args.push("-Zunstable-options".to_owned());
    }

    args.extend([
        "--sysroot".to_owned(),
        toolchain.sysroot_dir.display().to_string(),
        "--crate-type".to_owned(),
        "cdylib".to_owned(),
        "--crate-name".to_owned(),
        cfg.crate_name.clone(),
        "-Ccodegen-units=1".to_owned(),
        format!("-Cpanic={}", cfg.panic.as_str()),
        format!(
            "-Coverflow-checks={}",
            if is_release { "off" } else { "on" }
        ),
        format!(
            "-Cdebug-assertions={}",
            if is_release { "off" } else { "on" }
        ),
        "-Cdebuginfo=0".to_owned(),
    ]);

    if is_release {
        args.push("-Copt-level=3".to_owned());
    }

    args.push("--cfg".to_owned());
    args.push("mires".to_owned());
    args.push("--check-cfg=cfg(mires)".to_owned());

    let effective_cfgs = build_cmd::effective_cfgs(&cfg.cfgs, None, None);
    for spec in &effective_cfgs {
        args.push("--cfg".to_owned());
        args.push(spec.to_string());
        args.push(format!("--check-cfg={}", spec.check_cfg_expr()));
    }

    for ext in &cfg.externs {
        args.push("--extern".to_owned());
        args.push(ext.to_string());
    }

    for dir in &cfg.search_dirs {
        args.push("-L".to_owned());
        args.push(format!("dependency={}", dir.display()));
    }

    args.push(format!(
        "-Cllvm-args=js-producer={}",
        toolchain.dylib_sha256
    ));
    args.push(format!("-Cllvm-args=js-profile={}", profile.as_str()));
    args.push(format!("-Cllvm-args={}", cfg.ecma_target.backend_arg()));
    args.push(format!("-Cllvm-args=js-modules={}", cfg.format.as_str()));
    args.push(format!(
        "-Cllvm-args=js-runtime={}",
        cfg.runtime.mode().as_str()
    ));
    args.push(format!(
        "-Cllvm-args=js-dts={}",
        if cfg.dts { "on" } else { "off" }
    ));
    args.push(format!(
        "-Cllvm-args=js-source-map={}",
        if cfg.source_map { "on" } else { "off" }
    ));
    args.push(format!(
        "-Cllvm-args=js-boundary-checks={}",
        if cfg.boundary_checks { "on" } else { "off" }
    ));

    if cfg.mode.debug_names() {
        args.push("-Cllvm-args=js-minify=locals".to_owned());
    }

    if let (OutputFormat::Esm, RuntimeDelivery::External { shim_module }) =
        (cfg.format, &cfg.runtime)
    {
        args.push(format!("-Cllvm-args=js-shim-module={shim_module}"));
    }

    args.push("-o".to_owned());
    args.push(cfg.out.display().to_string());
    args.push(cfg.input.display().to_string());

    args
}

/// Derive a valid Rust crate identifier from a source file stem.
pub fn derive_crate_name(stem: &str) -> String {
    let mut name = String::with_capacity(stem.len());
    for ch in stem.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            name.push(ch);
        } else {
            name.push('_');
        }
    }
    if name.is_empty() || name.starts_with(|c: char| c.is_ascii_digit()) {
        name.insert(0, '_');
    }
    name
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::Sha256Hex;
    use crate::sysroot::TargetSpec;
    use crate::util::dts_sidecar_path;

    fn sample_toolchain(is_json_target: bool) -> ToolchainInfo {
        ToolchainInfo {
            channel: "nightly-2026-07-27".to_owned(),
            dylib_path: PathBuf::from("/mires/target/release/librustc_codegen_mires.dylib"),
            dylib_sha256: Sha256Hex::parse(&"0123456789abcdef".repeat(4)).unwrap(),
            mires_link_path: PathBuf::from("/mires/target/release/mires-link"),
            mires_link_sha256: Sha256Hex::parse(&"fedcba9876543210".repeat(4)).unwrap(),
            sysroot_dir: PathBuf::from("/mires/build/sysroots/abc123"),
            target: if is_json_target {
                TargetSpec::Json {
                    spec_path: PathBuf::from("/mires/targets/mires32-unwind.json"),
                    name: "mires32-unwind".to_owned(),
                }
            } else {
                TargetSpec::Builtin {
                    name: "wasm32-unknown-unknown".to_owned(),
                }
            },
        }
    }

    #[test]
    fn resolves_default_output_paths_and_sanitizes_crate_names() {
        let opts = CompileCliOptions {
            input: PathBuf::from("examples/hello-world.rs"),
            ..Default::default()
        };
        let cfg = resolve_compile_config(&opts).unwrap();
        assert_eq!(cfg.out, PathBuf::from("hello-world.mjs"));
        assert_eq!(cfg.out_dir, PathBuf::from("."));
        assert_eq!(cfg.crate_name, "hello_world");
        assert_eq!(cfg.profile(), Profile::Dev);
        assert_eq!(cfg.ecma_target, EcmaTarget::Latest);
        assert_eq!(cfg.format, OutputFormat::Esm);
        assert_eq!(cfg.runtime, RuntimeDelivery::Inline);
        assert!(cfg.dts);
        assert!(cfg.source_map);
        assert_eq!(cfg.panic, PanicMode::Abort);
        assert_eq!(cfg.panic_fmt, PanicFmt::Full);
        assert_eq!(cfg.edition, Edition::E2021);

        let ext_opts = CompileCliOptions {
            input: PathBuf::from("01_counter.rs"),
            format: Some(OutputFormat::Esm),
            runtime: Some(RuntimeMode::External),
            profile: Some(ProfileSelection::Release),
            ..Default::default()
        };
        let ext_cfg = resolve_compile_config(&ext_opts).unwrap();
        assert_eq!(ext_cfg.out, PathBuf::from("01_counter.mjs"));
        assert_eq!(ext_cfg.crate_name, "_01_counter");
        assert_eq!(ext_cfg.profile(), Profile::ReleaseSpeed);
        assert_eq!(ext_cfg.ecma_target, EcmaTarget::Es2020);
        assert_eq!(ext_cfg.panic, PanicMode::Abort);
        assert_eq!(ext_cfg.panic_fmt, PanicFmt::Minimal);
        assert!(ext_cfg.dts);
        assert_eq!(
            ext_cfg.runtime,
            RuntimeDelivery::External {
                shim_module: "./shim.mjs".to_owned()
            }
        );

        let override_opts = CompileCliOptions {
            input: PathBuf::from("02_full.rs"),
            profile: Some(ProfileSelection::Release),
            ecma_target: Some(EcmaTarget::Es2018),
            panic_fmt: Some(PanicFmt::Full),
            ..Default::default()
        };
        let override_cfg = resolve_compile_config(&override_opts).unwrap();
        assert_eq!(override_cfg.profile(), Profile::ReleaseSpeed);
        assert_eq!(override_cfg.ecma_target, EcmaTarget::Es2018);
        assert_eq!(override_cfg.panic_fmt, PanicFmt::Full);
    }

    #[test]
    fn builds_rustc_invocation_for_dev_unwind_and_release_external_script() {
        let dev_opts = CompileCliOptions {
            input: PathBuf::from("src/app.rs"),
            out: Some(PathBuf::from("dist/app.mjs")),
            debug_names: true,
            panic: Some(PanicMode::Unwind),
            externs: vec![ExternArg::parse("view_abi=deps/libview_abi.rlib").unwrap()],
            search_dirs: vec![PathBuf::from("deps")],
            cfgs: vec![
                CfgSpec::parse("client").unwrap(),
                CfgSpec::parse("mode=\"csr\"").unwrap(),
            ],
            ..Default::default()
        };
        let dev_cfg = resolve_compile_config(&dev_opts).unwrap();
        let dev_args = build_rustc_args(&dev_cfg, &sample_toolchain(true));

        assert_eq!(dev_args[0], "+nightly-2026-07-27");
        assert!(dev_args.contains(
            &"-Zcodegen-backend=/mires/target/release/librustc_codegen_mires.dylib".to_owned()
        ));
        assert!(dev_args.windows(2).any(|w| w == ["--edition", "2021"]));
        assert!(dev_args
            .windows(2)
            .any(|w| w == ["--target", "/mires/targets/mires32-unwind.json"]));
        assert!(dev_args.contains(&"-Zunstable-options".to_owned()));
        assert!(dev_args
            .windows(2)
            .any(|w| w == ["--sysroot", "/mires/build/sysroots/abc123"]));
        assert!(dev_args.windows(2).any(|w| w == ["--crate-type", "cdylib"]));
        assert!(dev_args.windows(2).any(|w| w == ["--crate-name", "app"]));
        assert!(dev_args.contains(&"-Cpanic=unwind".to_owned()));
        assert!(dev_args.contains(&"-Coverflow-checks=on".to_owned()));
        assert!(dev_args.contains(&"-Cdebug-assertions=on".to_owned()));
        assert!(!dev_args.contains(&"-Copt-level=3".to_owned()));
        assert!(!dev_args.contains(&"-Cllvm-args=js-minify=locals".to_owned()));
        assert!(dev_args.windows(2).any(|w| w == ["--cfg", "mires"]));
        assert!(dev_args.contains(&"--check-cfg=cfg(mires)".to_owned()));
        assert!(dev_args.windows(2).any(|w| w == ["--cfg", "client"]));
        assert!(dev_args.contains(&"--check-cfg=cfg(client)".to_owned()));
        assert!(dev_args.contains(&"--check-cfg=cfg(mode,values(any()))".to_owned()));
        assert!(dev_args
            .windows(2)
            .any(|w| w == ["--extern", "view_abi=deps/libview_abi.rlib"]));
        assert!(dev_args.windows(2).any(|w| w == ["-L", "dependency=deps"]));
        assert!(dev_args.contains(&"-Cllvm-args=js-profile=dev".to_owned()));
        assert!(dev_args.contains(&"-Cllvm-args=js-ecma-target=latest".to_owned()));
        assert!(dev_args.contains(&"-Cllvm-args=js-modules=esm".to_owned()));
        assert!(dev_args.contains(&"-Cllvm-args=js-runtime=inline".to_owned()));
        assert!(dev_args.contains(&"-Cllvm-args=js-dts=on".to_owned()));
        assert!(dev_args.contains(&"-Cllvm-args=js-source-map=on".to_owned()));
        assert!(dev_args.contains(&"-Cllvm-args=js-boundary-checks=on".to_owned()));
        assert_eq!(
            &dev_args[dev_args.len() - 3..],
            &["-o", "dist/app.mjs", "src/app.rs"]
        );

        let rel_opts = CompileCliOptions {
            input: PathBuf::from("src/app.rs"),
            out: Some(PathBuf::from("dist/app.mjs")),
            profile: Some(ProfileSelection::Explicit {
                profile: Profile::ReleaseSize,
                cargo_release: true,
            }),
            format: Some(OutputFormat::Esm),
            runtime: Some(RuntimeMode::External),
            shim_module: Some("./runtime.mjs".to_owned()),
            dts: Some(false),
            source_map: Some(false),
            debug_names: true,
            panic: Some(PanicMode::Abort),
            edition: Some(Edition::E2024),
            ..Default::default()
        };
        let rel_cfg = resolve_compile_config(&rel_opts).unwrap();
        let rel_args = build_rustc_args(&rel_cfg, &sample_toolchain(false));

        assert!(!rel_args.contains(&"-Zunstable-options".to_owned()));
        assert!(rel_args.windows(2).any(|w| w == ["--edition", "2024"]));
        assert!(rel_args.contains(&"-Cpanic=abort".to_owned()));
        assert!(rel_args.contains(&"-Coverflow-checks=off".to_owned()));
        assert!(rel_args.contains(&"-Cdebug-assertions=off".to_owned()));
        assert!(rel_args.contains(&"-Copt-level=3".to_owned()));
        assert!(rel_args.contains(&"-Cllvm-args=js-profile=release-size".to_owned()));
        assert!(rel_args.contains(&"-Cllvm-args=js-ecma-target=2018".to_owned()));
        assert!(rel_args.contains(&"-Cllvm-args=js-runtime=external".to_owned()));
        assert!(rel_args.contains(&"-Cllvm-args=js-shim-module=./runtime.mjs".to_owned()));
        assert!(rel_args.contains(&"-Cllvm-args=js-dts=off".to_owned()));
        assert!(rel_args.contains(&"-Cllvm-args=js-source-map=off".to_owned()));
        assert!(rel_args.contains(&"-Cllvm-args=js-boundary-checks=on".to_owned()));
        assert!(rel_args.contains(&"-Cllvm-args=js-minify=locals".to_owned()));
        assert!(rel_args
            .windows(2)
            .any(|w| w == ["--cfg", "getrandom_backend=\"custom\""]));

        let no_bc_opts = CompileCliOptions {
            boundary_checks: Some(false),
            ..rel_opts
        };
        let no_bc_cfg = resolve_compile_config(&no_bc_opts).unwrap();
        let no_bc_args = build_rustc_args(&no_bc_cfg, &sample_toolchain(false));
        assert!(no_bc_args.contains(&"-Cllvm-args=js-boundary-checks=off".to_owned()));
    }

    #[test]
    fn compile_injects_getrandom_backend_unless_user_opts_out() {
        let opt_out_opts = CompileCliOptions {
            input: PathBuf::from("src/app.rs"),
            cfgs: vec![CfgSpec::parse("getrandom_backend=\"unsupported\"").unwrap()],
            ..Default::default()
        };
        let cfg = resolve_compile_config(&opt_out_opts).unwrap();
        let args = build_rustc_args(&cfg, &sample_toolchain(false));
        assert!(args
            .windows(2)
            .any(|w| w == ["--cfg", "getrandom_backend=\"unsupported\""]));
        assert!(!args
            .windows(2)
            .any(|w| w == ["--cfg", "getrandom_backend=\"custom\""]));
    }

    #[test]
    fn derives_dts_sidecar_paths_for_esm_and_script() {
        assert_eq!(
            dts_sidecar_path(Path::new("dist/app.mjs")),
            PathBuf::from("dist/app.d.mts")
        );
        assert_eq!(
            dts_sidecar_path(Path::new("dist/app.js")),
            PathBuf::from("dist/app.d.ts")
        );
    }

    #[test]
    fn serializes_compile_json_output_schema() {
        let out = CompileJsonOutput {
            schema: IPC_JSON_SCHEMA,
            input: PathBuf::from("hello.rs"),
            crate_name: "hello".to_owned(),
            profile: Profile::Dev,
            format: OutputFormat::Esm,
            runtime: RuntimeMode::Inline,
            edition: Edition::E2021,
            out_dir: PathBuf::from("dist"),
            program: PathBuf::from("dist/hello.mjs"),
            source_map: Some(PathBuf::from("dist/hello.mjs.map")),
            dts: Some(PathBuf::from("dist/hello.d.mts")),
            runtime_file: None,
            manifest_path: Some(PathBuf::from("dist/hello.mjs.artifacts.json")),
            elapsed_secs: 0.25,
        };
        let value: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&out).unwrap()).unwrap();
        assert_eq!(value["schema"], IPC_JSON_SCHEMA);
        assert_eq!(value["program"], "dist/hello.mjs");
        assert_eq!(value["edition"], "2021");
        assert_eq!(value["dts"], "dist/hello.d.mts");
    }
}
