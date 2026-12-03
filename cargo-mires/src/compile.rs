//! Standalone single-file Rust-to-JavaScript compilation (`cargo mires compile <input.rs>`).
//!
//! Pure-Rust driver that reuses `cargo-mires`'s toolchain/sysroot resolution and invokes
//! the pinned `rustc` + `rustc_codegen_mires` + `jsc-link` directly on a single `.rs` file
//! (zero bash scripts, zero Node.js dependency, works on macOS, Linux, and Windows).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use serde::Serialize;

use crate::build;
use crate::cli::{
    check_cfg_expr, CompileCliOptions, Edition, MessageFormat, OutputFormat, PanicFmt, PanicMode,
    Profile, RuntimeMode,
};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::sysroot::{self, SysrootRequest, ToolchainInfo};

/// Fully resolved settings for a single-file compilation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedCompileConfig {
    pub input: PathBuf,
    pub out: PathBuf,
    pub out_dir: PathBuf,
    pub crate_name: String,
    pub profile: Profile,
    pub format: OutputFormat,
    pub runtime: RuntimeMode,
    pub shim_module: String,
    pub dts: bool,
    pub source_map: bool,
    pub debug_names: bool,
    pub panic: PanicMode,
    pub panic_fmt: PanicFmt,
    pub edition: Edition,
    pub externs: Vec<String>,
    pub search_dirs: Vec<PathBuf>,
    pub cfgs: Vec<String>,
    pub message_format: MessageFormat,
    pub verbose: bool,
}

#[derive(Clone, Debug, Serialize)]
struct CompileJsonOutput {
    schema: u32,
    input: PathBuf,
    crate_name: String,
    profile: String,
    format: String,
    runtime: String,
    edition: String,
    out_dir: PathBuf,
    program: PathBuf,
    source_map: Option<PathBuf>,
    dts: Option<PathBuf>,
    runtime_file: Option<PathBuf>,
    manifest_path: Option<PathBuf>,
    elapsed_secs: f64,
}

/// Execute `cargo mires compile <input.rs>`.
pub fn run_compile(opts: &CompileCliOptions) -> Result<()> {
    let started = Instant::now();
    let cfg = resolve_compile_config(opts)?;

    if !cfg.input.is_file() {
        return Err(MiresError::Build(format!(
            "input source file `{}` does not exist",
            cfg.input.display()
        )));
    }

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
        mires_root_override: opts.mires_root.as_deref(),
        profile: cfg.profile,
        panic: cfg.panic,
        panic_fmt: cfg.panic_fmt,
        clean: false,
        verbose: cfg.verbose,
    })?;

    let rustc_args = build_rustc_args(&cfg, &toolchain);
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
    cmd.env("JSC_LINK_BIN", &toolchain.jsc_link_path)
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
    if cfg.runtime == RuntimeMode::External {
        if let Some(shim_rel) = build::external_shim_relative_path_str(&cfg.shim_module) {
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
            build::emit_external_runtime(
                &toolchain.jsc_link_path,
                cfg.format,
                cfg.profile.is_release(),
                manifest,
                &out_shim_path,
            )?;
            runtime_file = Some(out_shim_path);
        }
    }

    let elapsed_secs = started.elapsed().as_secs_f64();
    match cfg.message_format {
        MessageFormat::Human => {
            print_compile_summary(
                &cfg,
                source_map.as_deref(),
                dts.as_deref(),
                runtime_file.as_deref(),
                elapsed_secs,
            );
        }
        MessageFormat::Json => {
            let output = CompileJsonOutput {
                schema: 1,
                input: cfg.input,
                crate_name: cfg.crate_name,
                profile: cfg.profile.as_str().to_owned(),
                format: cfg.format.as_str().to_owned(),
                runtime: cfg.runtime.as_str().to_owned(),
                edition: cfg.edition.as_str().to_owned(),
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

/// Resolve defaults and output paths from raw `CompileCliOptions`.
pub fn resolve_compile_config(opts: &CompileCliOptions) -> Result<ResolvedCompileConfig> {
    let profile = if let Some(explicit) = opts.profile {
        explicit
    } else if opts.release {
        Profile::ReleaseSpeed
    } else {
        Profile::Dev
    };
    let format = opts.format.unwrap_or(OutputFormat::Esm);
    let runtime = opts.runtime.unwrap_or(RuntimeMode::Inline);
    let dts = opts.dts.unwrap_or(format == OutputFormat::Esm);
    let source_map = opts.source_map.unwrap_or(true);
    let panic = opts.panic.unwrap_or(PanicMode::Abort);
    let panic_fmt = opts
        .panic_fmt
        .unwrap_or_else(|| PanicFmt::default_for_profile(profile));
    let edition = opts.edition.unwrap_or(Edition::E2021);
    let message_format = opts.message_format.unwrap_or(MessageFormat::Human);

    let shim_module = opts.shim_module.clone().unwrap_or_else(|| match format {
        OutputFormat::Esm => "./shim.mjs".to_owned(),
        OutputFormat::Script => "./shim.js".to_owned(),
    });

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
        profile,
        format,
        runtime,
        shim_module,
        dts,
        source_map,
        debug_names: opts.debug_names,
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
    let mut args = vec![
        format!("+{}", toolchain.channel),
        format!("-Zcodegen-backend={}", toolchain.dylib_path.display()),
        "--edition".to_owned(),
        cfg.edition.as_str().to_owned(),
        "--target".to_owned(),
        toolchain.target_arg.clone(),
    ];

    if toolchain.is_json_target {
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
            if cfg.profile.is_release() {
                "off"
            } else {
                "on"
            }
        ),
        format!(
            "-Cdebug-assertions={}",
            if cfg.profile.is_release() {
                "off"
            } else {
                "on"
            }
        ),
        "-Cdebuginfo=0".to_owned(),
    ]);

    if cfg.profile.is_release() {
        args.push("-Copt-level=3".to_owned());
    }

    args.push("--cfg".to_owned());
    args.push("mires".to_owned());
    args.push("--check-cfg=cfg(mires)".to_owned());

    let effective_cfgs = build::effective_cfgs(&cfg.cfgs, None, None);
    for spec in &effective_cfgs {
        args.push("--cfg".to_owned());
        args.push(spec.clone());
        if let Some(expr) = check_cfg_expr(spec) {
            args.push(format!("--check-cfg={expr}"));
        }
    }

    for ext in &cfg.externs {
        args.push("--extern".to_owned());
        args.push(ext.clone());
    }

    for dir in &cfg.search_dirs {
        args.push("-L".to_owned());
        args.push(format!("dependency={}", dir.display()));
    }

    args.push(format!(
        "-Cllvm-args=js-producer={}",
        toolchain.dylib_sha256
    ));
    args.push(format!("-Cllvm-args=js-profile={}", cfg.profile.as_str()));
    args.push(format!("-Cllvm-args=js-modules={}", cfg.format.as_str()));
    args.push(format!("-Cllvm-args=js-runtime={}", cfg.runtime.as_str()));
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
        if cfg.profile.is_release() {
            "off"
        } else {
            "on"
        }
    ));

    if cfg.debug_names && cfg.profile.is_release() {
        args.push("-Cllvm-args=js-minify=locals".to_owned());
    }

    if cfg.format == OutputFormat::Esm && cfg.runtime == RuntimeMode::External {
        args.push(format!("-Cllvm-args=js-shim-module={}", cfg.shim_module));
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

fn dts_sidecar_path(program_path: &Path) -> PathBuf {
    match program_path.extension().and_then(|e| e.to_str()) {
        Some("mjs") => program_path.with_extension("d.mts"),
        _ => program_path.with_extension("d.ts"),
    }
}

fn find_dts_sidecar(program_path: &Path) -> Option<PathBuf> {
    let primary = dts_sidecar_path(program_path);
    if primary.is_file() {
        return Some(primary);
    }
    let fallback = program_path.with_extension("d.ts");
    fallback.is_file().then_some(fallback)
}

fn find_artifact_manifest(program_path: &Path) -> Option<PathBuf> {
    [
        append_ext(program_path, ".artifacts.json"),
        append_ext(program_path, ".manifest.json"),
    ]
    .into_iter()
    .find(|candidate| candidate.is_file())
}

fn append_ext(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn print_compile_summary(
    cfg: &ResolvedCompileConfig,
    source_map: Option<&Path>,
    dts: Option<&Path>,
    runtime_file: Option<&Path>,
    elapsed_secs: f64,
) {
    println!(
        "Compiled `{}` ({}, {} runtime, profile={}) in {elapsed_secs:.2}s:",
        cfg.input.display(),
        cfg.format,
        cfg.runtime,
        cfg.profile
    );
    let mut emitted: Vec<(&Path, u64)> = Vec::new();
    let size_of = |p: &Path| fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    emitted.push((&cfg.out, size_of(&cfg.out)));
    if let Some(map) = source_map {
        emitted.push((map, size_of(map)));
    }
    if let Some(decl) = dts {
        emitted.push((decl, size_of(decl)));
    }
    if let Some(rt) = runtime_file {
        emitted.push((rt, size_of(rt)));
    }

    let max_width = emitted
        .iter()
        .map(|(p, _)| p.display().to_string().len())
        .max()
        .unwrap_or(0);
    for (path, bytes) in emitted {
        let display = path.display().to_string();
        println!("  {display:<max_width$}  {:>9}", build::format_size(bytes));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_toolchain(is_json_target: bool) -> ToolchainInfo {
        ToolchainInfo {
            channel: "nightly-2026-07-27".to_owned(),
            dylib_path: PathBuf::from("/mires/target/release/librustc_codegen_mires.dylib"),
            dylib_sha256: "0123456789abcdef".repeat(4),
            jsc_link_path: PathBuf::from("/mires/target/release/jsc-link"),
            jsc_link_sha256: "fedcba9876543210".repeat(4),
            sysroot_dir: PathBuf::from("/mires/build/sysroots/abc123"),
            target_arg: if is_json_target {
                "/mires/targets/mires32-unwind.json".to_owned()
            } else {
                "wasm32-unknown-unknown".to_owned()
            },
            target_name: if is_json_target {
                "mires32-unwind".to_owned()
            } else {
                "wasm32-unknown-unknown".to_owned()
            },
            is_json_target,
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
        assert_eq!(cfg.profile, Profile::Dev);
        assert_eq!(cfg.format, OutputFormat::Esm);
        assert_eq!(cfg.runtime, RuntimeMode::Inline);
        assert!(cfg.dts);
        assert!(cfg.source_map);
        assert_eq!(cfg.panic, PanicMode::Abort);
        assert_eq!(cfg.panic_fmt, PanicFmt::Full);
        assert_eq!(cfg.edition, Edition::E2021);
        assert_eq!(cfg.shim_module, "./shim.mjs");

        let script_opts = CompileCliOptions {
            input: PathBuf::from("01_counter.rs"),
            format: Some(OutputFormat::Script),
            release: true,
            ..Default::default()
        };
        let script_cfg = resolve_compile_config(&script_opts).unwrap();
        assert_eq!(script_cfg.out, PathBuf::from("01_counter.js"));
        assert_eq!(script_cfg.crate_name, "_01_counter");
        assert_eq!(script_cfg.profile, Profile::ReleaseSpeed);
        assert_eq!(script_cfg.panic, PanicMode::Abort);
        assert_eq!(script_cfg.panic_fmt, PanicFmt::Minimal);
        assert!(!script_cfg.dts);
        assert_eq!(script_cfg.shim_module, "./shim.js");

        let override_opts = CompileCliOptions {
            input: PathBuf::from("02_full.rs"),
            release: true,
            panic_fmt: Some(PanicFmt::Full),
            ..Default::default()
        };
        let override_cfg = resolve_compile_config(&override_opts).unwrap();
        assert_eq!(override_cfg.profile, Profile::ReleaseSpeed);
        assert_eq!(override_cfg.panic_fmt, PanicFmt::Full);
    }

    #[test]
    fn builds_rustc_invocation_for_dev_unwind_and_release_external_script() {
        let dev_opts = CompileCliOptions {
            input: PathBuf::from("src/app.rs"),
            out: Some(PathBuf::from("dist/app.mjs")),
            debug_names: true,
            panic: Some(PanicMode::Unwind),
            externs: vec!["view_abi=deps/libview_abi.rlib".to_owned()],
            search_dirs: vec![PathBuf::from("deps")],
            cfgs: vec!["client".to_owned(), "mode=\"csr\"".to_owned()],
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
            profile: Some(Profile::ReleaseSize),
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
        assert!(rel_args.contains(&"-Cllvm-args=js-runtime=external".to_owned()));
        assert!(rel_args.contains(&"-Cllvm-args=js-shim-module=./runtime.mjs".to_owned()));
        assert!(rel_args.contains(&"-Cllvm-args=js-dts=off".to_owned()));
        assert!(rel_args.contains(&"-Cllvm-args=js-source-map=off".to_owned()));
        assert!(rel_args.contains(&"-Cllvm-args=js-boundary-checks=off".to_owned()));
        assert!(rel_args.contains(&"-Cllvm-args=js-minify=locals".to_owned()));
        assert!(rel_args
            .windows(2)
            .any(|w| w == ["--cfg", "getrandom_backend=\"custom\""]));
    }

    #[test]
    fn compile_injects_getrandom_backend_unless_user_opts_out() {
        let opt_out_opts = CompileCliOptions {
            input: PathBuf::from("src/app.rs"),
            cfgs: vec!["getrandom_backend=\"unsupported\"".to_owned()],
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
            schema: 1,
            input: PathBuf::from("hello.rs"),
            crate_name: "hello".to_owned(),
            profile: "dev".to_owned(),
            format: "esm".to_owned(),
            runtime: "inline".to_owned(),
            edition: "2021".to_owned(),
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
        assert_eq!(value["schema"], 1);
        assert_eq!(value["program"], "dist/hello.mjs");
        assert_eq!(value["edition"], "2021");
        assert_eq!(value["dts"], "dist/hello.d.mts");
    }
}
