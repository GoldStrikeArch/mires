//! Direct artifact relinking (`cargo mires link`) via `jsc-link --link`.
//!
//! Relinks cached `.o` CGU objects and `.rlib` archives with new link-time options (`--format`,
//! `--runtime`, `--opt`, `--minify`, `--profile`, `--dts`, `--source-map`, `--chunk`, `--root`,
//! `--test-main`) without re-invoking `rustc` or rebuilding the sysroot.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use crate::build;
use crate::cli::{LinkCliOptions, LinkMinifyMode, OutputFormat, Profile, RuntimeMode};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::sysroot;
use crate::toolchain::{self, ToolchainSource};

/// Fully resolved settings for a `cargo mires link` invocation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedLinkConfig {
    pub out: PathBuf,
    pub out_dir: PathBuf,
    pub objects: Vec<PathBuf>,
    pub rlibs: Vec<PathBuf>,
    pub roots: Vec<String>,
    pub chunks: Vec<String>,
    pub format: OutputFormat,
    pub runtime: RuntimeMode,
    pub shim_module: Option<String>,
    pub profile: Option<Profile>,
    pub opt: bool,
    pub minify: LinkMinifyMode,
    pub dts: bool,
    pub source_map: bool,
    pub test_main: Option<String>,
    pub verbose: bool,
}

/// Execute `cargo mires link`.
pub fn run_link(opts: &LinkCliOptions) -> Result<()> {
    let started = Instant::now();
    let cfg = resolve_link_config(opts)?;
    validate_link_inputs(&cfg)?;

    fs::create_dir_all(&cfg.out_dir).map_err(|err| {
        io_err(
            format!(
                "failed to create output directory `{}`",
                cfg.out_dir.display()
            ),
            err,
        )
    })?;

    let jsc_link = resolve_jsc_link_bin(opts.mires_root.as_deref(), cfg.verbose)?;
    let args = build_jsc_link_args(&cfg);

    if cfg.verbose {
        eprintln!(
            "cargo-mires (link): {} {}",
            jsc_link.display(),
            args.join(" ")
        );
    }

    let status = Command::new(&jsc_link)
        .args(&args)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|err| {
            io_err(
                format!("failed to invoke `{}` for `--link`", jsc_link.display()),
                err,
            )
        })?;

    if !status.success() {
        return Err(command_failed(
            "jsc-link --link",
            format!("exited with {status}"),
        ));
    }

    if !cfg.out.is_file() {
        return Err(MiresError::Build(format!(
            "`jsc-link --link` succeeded but expected output `{}` was not created",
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
        if let Some(shim_spec) = cfg.shim_module.as_deref() {
            if let Some(shim_rel) = build::external_shim_relative_path_str(shim_spec) {
                if let Some(manifest) = manifest_path.as_deref() {
                    let out_shim_path = cfg.out_dir.join(&shim_rel);
                    if let Some(parent) = out_shim_path.parent() {
                        fs::create_dir_all(parent).map_err(|err| {
                            io_err(format!("failed to create `{}`", parent.display()), err)
                        })?;
                    }
                    build::emit_external_runtime(
                        &jsc_link,
                        cfg.format,
                        cfg.minify != LinkMinifyMode::Off,
                        manifest,
                        &out_shim_path,
                    )?;
                    runtime_file = Some(out_shim_path);
                }
            }
        }
    }

    print_link_summary(
        &cfg,
        source_map.as_deref(),
        dts.as_deref(),
        runtime_file.as_deref(),
        started.elapsed().as_secs_f64(),
    );
    Ok(())
}

/// Resolve defaults and cross-option invariants from raw [`LinkCliOptions`].
pub fn resolve_link_config(opts: &LinkCliOptions) -> Result<ResolvedLinkConfig> {
    if opts.objects.is_empty() && opts.rlibs.is_empty() {
        return Err(MiresError::Cli(
            "`link` requires at least one `--obj <path>` or `--rlib <path>` input".to_owned(),
        ));
    }

    let format = opts.format.unwrap_or(OutputFormat::Esm);
    let runtime = opts.runtime.unwrap_or(RuntimeMode::Inline);
    if !opts.chunks.is_empty() && format != OutputFormat::Esm {
        return Err(MiresError::Cli(
            "`--chunk` requires `--format esm`".to_owned(),
        ));
    }

    let profile = if let Some(explicit) = opts.profile {
        Some(explicit)
    } else if opts.release {
        Some(Profile::ReleaseSpeed)
    } else {
        None
    };

    let release_default = profile.is_some_and(Profile::is_release);
    let opt = opts.opt.unwrap_or(release_default);
    let minify = opts.minify.unwrap_or(if release_default {
        LinkMinifyMode::On
    } else {
        LinkMinifyMode::Off
    });
    let dts = opts.dts.unwrap_or(false);
    let source_map = opts.source_map.unwrap_or(false);

    let shim_module = opts.shim_module.clone().or_else(|| {
        (runtime == RuntimeMode::External).then(|| match format {
            OutputFormat::Esm => "./shim.mjs".to_owned(),
            OutputFormat::Script => "./shim.js".to_owned(),
        })
    });

    let out_dir = opts
        .out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    Ok(ResolvedLinkConfig {
        out: opts.out.clone(),
        out_dir,
        objects: opts.objects.clone(),
        rlibs: opts.rlibs.clone(),
        roots: opts.roots.clone(),
        chunks: opts.chunks.clone(),
        format,
        runtime,
        shim_module,
        profile,
        opt,
        minify,
        dts,
        source_map,
        test_main: opts.test_main.clone(),
        verbose: opts.verbose,
    })
}

/// Validate that every specified `.o` object and `.rlib` archive exists on disk.
pub fn validate_link_inputs(cfg: &ResolvedLinkConfig) -> Result<()> {
    for obj in &cfg.objects {
        if !obj.is_file() {
            return Err(MiresError::Build(format!(
                "object file `{}` does not exist",
                obj.display()
            )));
        }
    }
    for rlib in &cfg.rlibs {
        if !rlib.is_file() {
            return Err(MiresError::Build(format!(
                "rlib archive `{}` does not exist",
                rlib.display()
            )));
        }
    }
    Ok(())
}

/// Build the exact CLI arguments passed to `jsc-link --link ...`.
pub fn build_jsc_link_args(cfg: &ResolvedLinkConfig) -> Vec<String> {
    let mut args = vec![
        "--link".to_owned(),
        "--out".to_owned(),
        cfg.out.display().to_string(),
    ];

    for obj in &cfg.objects {
        args.push("--obj".to_owned());
        args.push(obj.display().to_string());
    }
    for rlib in &cfg.rlibs {
        args.push("--rlib".to_owned());
        args.push(rlib.display().to_string());
    }
    for root in &cfg.roots {
        args.push("--root".to_owned());
        args.push(root.clone());
    }
    for chunk in &cfg.chunks {
        args.push("--chunk".to_owned());
        args.push(chunk.clone());
    }
    if let Some(profile) = cfg.profile {
        args.push("--profile".to_owned());
        args.push(profile.as_str().to_owned());
    }

    args.push("--opt".to_owned());
    args.push(if cfg.opt { "on" } else { "off" }.to_owned());
    args.push("--minify".to_owned());
    args.push(cfg.minify.as_str().to_owned());
    args.push("--modules".to_owned());
    args.push(cfg.format.as_str().to_owned());
    args.push("--runtime".to_owned());
    args.push(cfg.runtime.as_str().to_owned());

    if let Some(shim) = &cfg.shim_module {
        if cfg.format == OutputFormat::Esm && cfg.runtime == RuntimeMode::External {
            args.push("--shim-module".to_owned());
            args.push(shim.clone());
        }
    }
    if cfg.dts {
        args.push("--dts".to_owned());
    }
    if cfg.source_map {
        args.push("--source-map".to_owned());
    }
    if let Some(crate_name) = &cfg.test_main {
        args.push("--test-main".to_owned());
        args.push(crate_name.clone());
    }

    args
}

/// Locate the `jsc-link` executable via `JSC_LINK_BIN` or the active Mires toolchain without
/// triggering a sysroot build.
pub fn resolve_jsc_link_bin(mires_root_override: Option<&Path>, verbose: bool) -> Result<PathBuf> {
    if let Some(env_bin) = env::var_os("JSC_LINK_BIN")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    {
        if env_bin.is_file() {
            return Ok(env_bin);
        }
    }
    let source = toolchain::resolve_toolchain_source(mires_root_override)?;
    resolve_jsc_link_from_source(&source, verbose)
}

fn resolve_jsc_link_from_source(source: &ToolchainSource, verbose: bool) -> Result<PathBuf> {
    match source {
        ToolchainSource::InstalledBundle { root, manifest } => {
            let candidate = root.join(&manifest.jsc_link);
            if !candidate.is_file() {
                return Err(MiresError::Toolchain(format!(
                    "installed toolchain at `{}` is missing linker `{}`",
                    root.display(),
                    manifest.jsc_link
                )));
            }
            Ok(candidate)
        }
        ToolchainSource::SourceCheckout(checkout_root) => {
            let release_bin = checkout_root
                .join("target/release")
                .join(toolchain::current_jsc_link_filename());
            if release_bin.is_file() {
                return Ok(release_bin);
            }
            let channel = sysroot::read_pinned_channel(checkout_root);
            let (_dylib, jsc_link) =
                toolchain::ensure_checkout_backend_built(checkout_root, &channel, verbose)?;
            Ok(jsc_link)
        }
    }
}

fn append_ext(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn find_dts_sidecar(program_path: &Path) -> Option<PathBuf> {
    let primary = match program_path.extension().and_then(|e| e.to_str()) {
        Some("mjs") => program_path.with_extension("d.mts"),
        _ => program_path.with_extension("d.ts"),
    };
    if primary.is_file() {
        return Some(primary);
    }
    let fallback = program_path.with_extension("d.ts");
    fallback.is_file().then_some(fallback)
}

fn find_artifact_manifest(program_path: &Path) -> Option<PathBuf> {
    let candidate = append_ext(program_path, ".artifacts.json");
    candidate.is_file().then_some(candidate)
}

fn print_link_summary(
    cfg: &ResolvedLinkConfig,
    source_map: Option<&Path>,
    dts: Option<&Path>,
    runtime_file: Option<&Path>,
    elapsed_secs: f64,
) {
    println!(
        "Linked {} object(s), {} rlib(s) ({}, {} runtime, opt={}, minify={}) in {elapsed_secs:.2}s:",
        cfg.objects.len(),
        cfg.rlibs.len(),
        cfg.format,
        cfg.runtime,
        if cfg.opt { "on" } else { "off" },
        cfg.minify,
    );
    let size_of = |p: &Path| fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    let mut emitted: Vec<(&Path, u64)> = vec![(&cfg.out, size_of(&cfg.out))];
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
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::toolchain::{ToolchainManifest, MANIFEST_SCHEMA_VERSION};

    use super::*;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "cargo_mires_link_{label}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn resolves_link_defaults_and_profile_overrides() {
        let base = LinkCliOptions {
            out: PathBuf::from("dist/app.mjs"),
            objects: vec![PathBuf::from("build/a.o")],
            ..Default::default()
        };
        let cfg = resolve_link_config(&base).unwrap();
        assert_eq!(cfg.out, PathBuf::from("dist/app.mjs"));
        assert_eq!(cfg.out_dir, PathBuf::from("dist"));
        assert_eq!(cfg.format, OutputFormat::Esm);
        assert_eq!(cfg.runtime, RuntimeMode::Inline);
        assert_eq!(cfg.shim_module, None);
        assert_eq!(cfg.profile, None);
        assert!(!cfg.opt);
        assert_eq!(cfg.minify, LinkMinifyMode::Off);
        assert!(!cfg.dts);
        assert!(!cfg.source_map);

        // `--release` turns on opt and minify by default.
        let rel = LinkCliOptions {
            release: true,
            ..base.clone()
        };
        let rel_cfg = resolve_link_config(&rel).unwrap();
        assert_eq!(rel_cfg.profile, Some(Profile::ReleaseSpeed));
        assert!(rel_cfg.opt);
        assert_eq!(rel_cfg.minify, LinkMinifyMode::On);

        // Explicit `--opt off` and `--minify locals` override `--profile release-size`.
        let overridden = LinkCliOptions {
            profile: Some(Profile::ReleaseSize),
            opt: Some(false),
            minify: Some(LinkMinifyMode::Locals),
            runtime: Some(RuntimeMode::External),
            ..base.clone()
        };
        let ov_cfg = resolve_link_config(&overridden).unwrap();
        assert_eq!(ov_cfg.profile, Some(Profile::ReleaseSize));
        assert!(!ov_cfg.opt);
        assert_eq!(ov_cfg.minify, LinkMinifyMode::Locals);
        assert_eq!(ov_cfg.shim_module.as_deref(), Some("./shim.mjs"));

        // Missing inputs and invalid chunk+script combinations are rejected.
        let empty = LinkCliOptions {
            out: PathBuf::from("dist/app.mjs"),
            ..Default::default()
        };
        assert!(resolve_link_config(&empty).is_err());

        let script_chunk = LinkCliOptions {
            format: Some(OutputFormat::Script),
            chunks: vec!["app:boot".to_owned()],
            ..base
        };
        assert!(resolve_link_config(&script_chunk).is_err());
    }

    #[test]
    fn builds_jsc_link_args_for_all_options() {
        let opts = LinkCliOptions {
            out: PathBuf::from("dist/app.mjs"),
            objects: vec![PathBuf::from("build/a.o"), PathBuf::from("build/b.o")],
            rlibs: vec![PathBuf::from("sysroot/libcore.rlib")],
            roots: vec!["boot".to_owned()],
            chunks: vec!["app:boot".to_owned()],
            format: Some(OutputFormat::Esm),
            runtime: Some(RuntimeMode::External),
            shim_module: Some("./rt.mjs".to_owned()),
            profile: Some(Profile::ReleaseSize),
            opt: Some(true),
            minify: Some(LinkMinifyMode::On),
            dts: Some(true),
            source_map: Some(true),
            test_main: Some("my_crate".to_owned()),
            ..Default::default()
        };
        let cfg = resolve_link_config(&opts).unwrap();
        let args = build_jsc_link_args(&cfg);

        assert_eq!(args[0], "--link");
        assert!(args.windows(2).any(|w| w == ["--out", "dist/app.mjs"]));
        assert!(args.windows(2).any(|w| w == ["--obj", "build/a.o"]));
        assert!(args.windows(2).any(|w| w == ["--obj", "build/b.o"]));
        assert!(args
            .windows(2)
            .any(|w| w == ["--rlib", "sysroot/libcore.rlib"]));
        assert!(args.windows(2).any(|w| w == ["--root", "boot"]));
        assert!(args.windows(2).any(|w| w == ["--chunk", "app:boot"]));
        assert!(args.windows(2).any(|w| w == ["--profile", "release-size"]));
        assert!(args.windows(2).any(|w| w == ["--opt", "on"]));
        assert!(args.windows(2).any(|w| w == ["--minify", "on"]));
        assert!(args.windows(2).any(|w| w == ["--modules", "esm"]));
        assert!(args.windows(2).any(|w| w == ["--runtime", "external"]));
        assert!(args.windows(2).any(|w| w == ["--shim-module", "./rt.mjs"]));
        assert!(args.contains(&"--dts".to_owned()));
        assert!(args.contains(&"--source-map".to_owned()));
        assert!(args.windows(2).any(|w| w == ["--test-main", "my_crate"]));
    }

    #[test]
    fn validates_input_files_and_resolves_bundle_jsc_link() {
        let dir = temp_dir("inputs");
        let obj = dir.join("unit.o");
        let rlib = dir.join("libcore.rlib");
        fs::write(&obj, b"obj").unwrap();
        fs::write(&rlib, b"rlib").unwrap();

        let valid = resolve_link_config(&LinkCliOptions {
            out: dir.join("out.mjs"),
            objects: vec![obj],
            rlibs: vec![rlib],
            ..Default::default()
        })
        .unwrap();
        assert!(validate_link_inputs(&valid).is_ok());

        let missing_obj = resolve_link_config(&LinkCliOptions {
            out: dir.join("out.mjs"),
            objects: vec![dir.join("missing.o")],
            ..Default::default()
        })
        .unwrap();
        assert!(validate_link_inputs(&missing_obj).is_err());

        let missing_rlib = resolve_link_config(&LinkCliOptions {
            out: dir.join("out.mjs"),
            rlibs: vec![dir.join("missing.rlib")],
            ..Default::default()
        })
        .unwrap();
        assert!(validate_link_inputs(&missing_rlib).is_err());

        let bin_dir = dir.join("bin");
        fs::create_dir_all(&bin_dir).unwrap();
        let fake_linker = bin_dir.join("jsc-link");
        fs::write(&fake_linker, b"#!/bin/sh\n").unwrap();
        let source = ToolchainSource::InstalledBundle {
            root: dir.clone(),
            manifest: ToolchainManifest {
                schema: MANIFEST_SCHEMA_VERSION,
                version: "0.1.0".to_owned(),
                channel: "nightly-2026-07-27".to_owned(),
                host: "aarch64-apple-darwin".to_owned(),
                dylib: "bin/librustc_codegen_mires.dylib".to_owned(),
                jsc_link: "bin/jsc-link".to_owned(),
                dylib_sha256: "0".repeat(64),
                target_spec: "targets/mires32-unwind.json".to_owned(),
                prebuilt_sysroots: BTreeMap::new(),
                has_sysroot_sources: false,
            },
        };
        assert_eq!(
            resolve_jsc_link_from_source(&source, false).unwrap(),
            fake_linker
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
