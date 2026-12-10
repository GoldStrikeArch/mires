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
use crate::cli::{
    ChunkArg, EcmaTarget, LinkCliOptions, MinifyMode, OutputFormat, Profile, ProfileSelection,
    ResolvedRuntime, RuntimeMode,
};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::sysroot;
use crate::toolchain::{self, ToolchainSource};
use crate::util::{
    append_ext, find_artifact_manifest, find_dts_sidecar, print_program_artifact_summary,
};

/// Non-empty set of linker inputs (at least one `.o` object or `.rlib` archive).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinkInputs {
    objects: Vec<PathBuf>,
    rlibs: Vec<PathBuf>,
}

impl LinkInputs {
    /// Construct a validated non-empty [`LinkInputs`] collection.
    pub fn new(objects: Vec<PathBuf>, rlibs: Vec<PathBuf>) -> Result<Self> {
        if objects.is_empty() && rlibs.is_empty() {
            return Err(MiresError::Cli(
                "`link` requires at least one `--obj <path>` or `--rlib <path>` input".to_owned(),
            ));
        }
        Ok(Self { objects, rlibs })
    }

    #[must_use]
    pub fn objects(&self) -> &[PathBuf] {
        &self.objects
    }

    #[must_use]
    pub fn rlibs(&self) -> &[PathBuf] {
        &self.rlibs
    }
}

/// Fully resolved settings for a `cargo mires link` invocation (before on-disk input validation).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedLinkConfig {
    pub out: PathBuf,
    pub out_dir: PathBuf,
    pub inputs: LinkInputs,
    pub roots: Vec<String>,
    pub chunks: Vec<ChunkArg>,
    pub format: OutputFormat,
    pub runtime: ResolvedRuntime,
    pub profile: Option<Profile>,
    pub ecma_target: EcmaTarget,
    pub opt: bool,
    pub minify: MinifyMode,
    pub dts: bool,
    pub source_map: bool,
    pub test_main: Option<String>,
    pub verbose: bool,
}

/// Move-consumed proof that every `.o` object and `.rlib` archive in a [`ResolvedLinkConfig`]
/// exists on disk and is ready to pass to `jsc-link --link`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReadyLinkPlan {
    config: ResolvedLinkConfig,
}

impl ResolvedLinkConfig {
    /// Validate that every specified `.o` object and `.rlib` archive exists on disk, advancing
    /// this resolved config into an executable [`ReadyLinkPlan`].
    pub fn validate_on_disk(self) -> Result<ReadyLinkPlan> {
        for obj in self.inputs.objects() {
            if !obj.is_file() {
                return Err(MiresError::Build(format!(
                    "object file `{}` does not exist",
                    obj.display()
                )));
            }
        }
        for rlib in self.inputs.rlibs() {
            if !rlib.is_file() {
                return Err(MiresError::Build(format!(
                    "rlib archive `{}` does not exist",
                    rlib.display()
                )));
            }
        }
        Ok(ReadyLinkPlan { config: self })
    }
}

impl ReadyLinkPlan {
    /// Borrow the underlying validated link configuration.
    #[cfg(test)]
    #[must_use]
    pub fn config(&self) -> &ResolvedLinkConfig {
        &self.config
    }

    /// Execute the validated link plan via `jsc-link --link`.
    pub fn execute(self, mires_root_override: Option<&Path>) -> Result<()> {
        let started = Instant::now();
        let cfg = &self.config;

        fs::create_dir_all(&cfg.out_dir).map_err(|err| {
            io_err(
                format!(
                    "failed to create output directory `{}`",
                    cfg.out_dir.display()
                ),
                err,
            )
        })?;

        let jsc_link = resolve_jsc_link_bin(mires_root_override, cfg.verbose)?;
        let args = build_jsc_link_args(cfg);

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
        if let Some(shim_spec) = cfg.runtime.shim_module() {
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
                        cfg.minify.is_enabled(),
                        manifest,
                        &out_shim_path,
                    )?;
                    runtime_file = Some(out_shim_path);
                }
            }
        }

        let elapsed_secs = started.elapsed().as_secs_f64();
        let header = format!(
            "Linked {} object(s), {} rlib(s) ({}, {} runtime, opt={}, minify={}) in {elapsed_secs:.2}s:",
            cfg.inputs.objects().len(),
            cfg.inputs.rlibs().len(),
            cfg.format,
            cfg.runtime,
            if cfg.opt { "on" } else { "off" },
            cfg.minify,
        );
        print_program_artifact_summary(
            &header,
            &cfg.out,
            source_map.as_deref(),
            dts.as_deref(),
            runtime_file.as_deref(),
        );
        Ok(())
    }
}

/// Execute `cargo mires link`.
pub fn run_link(opts: &LinkCliOptions) -> Result<()> {
    resolve_link_config(opts)?
        .validate_on_disk()?
        .execute(opts.mires_root.as_deref())
}

/// Resolve defaults and cross-option invariants from raw [`LinkCliOptions`].
pub fn resolve_link_config(opts: &LinkCliOptions) -> Result<ResolvedLinkConfig> {
    let inputs = LinkInputs::new(opts.objects.clone(), opts.rlibs.clone())?;

    let format = opts.format.unwrap_or(OutputFormat::Esm);
    let runtime = ResolvedRuntime::resolve(
        opts.runtime.unwrap_or(RuntimeMode::Inline),
        format,
        opts.shim_module.clone(),
    );
    if !opts.chunks.is_empty() && format != OutputFormat::Esm {
        return Err(MiresError::Cli(
            "`--chunk` requires `--format esm`".to_owned(),
        ));
    }

    let profile = ProfileSelection::resolve_optional(opts.profile);
    let ecma_target = opts
        .ecma_target
        .unwrap_or_else(|| profile.map_or(EcmaTarget::Latest, EcmaTarget::default_for_profile));
    let release_default = profile.is_some_and(Profile::is_release);
    let opt = opts.opt.unwrap_or(release_default);
    let minify = opts.minify.unwrap_or(match profile {
        Some(Profile::ReleaseSpeed | Profile::ReleaseSize) => MinifyMode::All,
        Some(Profile::ReleaseFast) => MinifyMode::Locals,
        Some(Profile::Dev) | None => MinifyMode::Off,
    });
    let dts = opts.dts.unwrap_or(false);
    let source_map = opts.source_map.unwrap_or(false);

    let out_dir = opts
        .out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    Ok(ResolvedLinkConfig {
        out: opts.out.clone(),
        out_dir,
        inputs,
        roots: opts.roots.clone(),
        chunks: opts.chunks.clone(),
        format,
        runtime,
        profile,
        ecma_target,
        opt,
        minify,
        dts,
        source_map,
        test_main: opts.test_main.clone(),
        verbose: opts.verbose,
    })
}

/// Build the exact CLI arguments passed to `jsc-link --link ...`.
pub fn build_jsc_link_args(cfg: &ResolvedLinkConfig) -> Vec<String> {
    let mut args = vec![
        "--link".to_owned(),
        "--out".to_owned(),
        cfg.out.display().to_string(),
    ];

    for obj in cfg.inputs.objects() {
        args.push("--obj".to_owned());
        args.push(obj.display().to_string());
    }
    for rlib in cfg.inputs.rlibs() {
        args.push("--rlib".to_owned());
        args.push(rlib.display().to_string());
    }
    for root in &cfg.roots {
        args.push("--root".to_owned());
        args.push(root.clone());
    }
    for chunk in &cfg.chunks {
        args.push("--chunk".to_owned());
        args.push(chunk.to_string());
    }
    if let Some(profile) = cfg.profile {
        args.push("--profile".to_owned());
        args.push(profile.as_str().to_owned());
    }

    args.push("--opt".to_owned());
    args.push(if cfg.opt { "on" } else { "off" }.to_owned());
    args.push("--minify".to_owned());
    args.push(cfg.minify.as_str().to_owned());
    args.push("--ecma-target".to_owned());
    args.push(cfg.ecma_target.as_str().to_owned());
    args.push("--modules".to_owned());
    args.push(cfg.format.as_str().to_owned());
    args.push("--runtime".to_owned());
    args.push(cfg.runtime.mode().as_str().to_owned());

    if let (OutputFormat::Esm, ResolvedRuntime::External { shim_module }) =
        (cfg.format, &cfg.runtime)
    {
        args.push("--shim-module".to_owned());
        args.push(shim_module.clone());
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
            let candidate = manifest.jsc_link.join_onto(root);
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    use mires_config::{SafeRelPath, Sha256Hex};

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
        assert_eq!(cfg.runtime, ResolvedRuntime::Inline);
        assert_eq!(cfg.profile, None);
        assert_eq!(cfg.ecma_target, EcmaTarget::Latest);
        assert!(!cfg.opt);
        assert_eq!(cfg.minify, MinifyMode::Off);
        assert!(!cfg.dts);
        assert!(!cfg.source_map);

        // `--release` turns on opt and minify by default.
        let rel = LinkCliOptions {
            profile: Some(ProfileSelection::Release),
            ..base.clone()
        };
        let rel_cfg = resolve_link_config(&rel).unwrap();
        assert_eq!(rel_cfg.profile, Some(Profile::ReleaseSpeed));
        assert_eq!(rel_cfg.ecma_target, EcmaTarget::Es2020);
        assert!(rel_cfg.opt);
        assert_eq!(rel_cfg.minify, MinifyMode::All);

        // `--profile release-fast` enables opt and locals-only minification by default.
        let fast = LinkCliOptions {
            profile: Some(ProfileSelection::Explicit {
                profile: Profile::ReleaseFast,
                cargo_release: true,
            }),
            ..base.clone()
        };
        let fast_cfg = resolve_link_config(&fast).unwrap();
        assert_eq!(fast_cfg.profile, Some(Profile::ReleaseFast));
        assert_eq!(fast_cfg.ecma_target, EcmaTarget::Es2020);
        assert!(fast_cfg.opt);
        assert_eq!(fast_cfg.minify, MinifyMode::Locals);

        // Explicit `--opt off` and `--minify locals` override `--profile release-size`.
        let overridden = LinkCliOptions {
            profile: Some(ProfileSelection::Explicit {
                profile: Profile::ReleaseSize,
                cargo_release: true,
            }),
            ecma_target: Some(EcmaTarget::Es2020),
            opt: Some(false),
            minify: Some(MinifyMode::Locals),
            runtime: Some(RuntimeMode::External),
            ..base.clone()
        };
        let ov_cfg = resolve_link_config(&overridden).unwrap();
        assert_eq!(ov_cfg.profile, Some(Profile::ReleaseSize));
        assert_eq!(ov_cfg.ecma_target, EcmaTarget::Es2020);
        assert!(!ov_cfg.opt);
        assert_eq!(ov_cfg.minify, MinifyMode::Locals);
        assert_eq!(
            ov_cfg.runtime,
            ResolvedRuntime::External {
                shim_module: "./shim.mjs".to_owned()
            }
        );

        // Missing inputs and invalid chunk+script combinations are rejected.
        let empty = LinkCliOptions {
            out: PathBuf::from("dist/app.mjs"),
            ..Default::default()
        };
        assert!(resolve_link_config(&empty).is_err());

        let script_chunk = LinkCliOptions {
            format: Some(OutputFormat::Script),
            chunks: vec![ChunkArg::parse_chunk("app:boot").unwrap()],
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
            chunks: vec![ChunkArg::parse_chunk("app:boot").unwrap()],
            format: Some(OutputFormat::Esm),
            runtime: Some(RuntimeMode::External),
            shim_module: Some("./rt.mjs".to_owned()),
            profile: Some(ProfileSelection::Explicit {
                profile: Profile::ReleaseSize,
                cargo_release: true,
            }),
            opt: Some(true),
            minify: Some(MinifyMode::All),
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
        assert!(args.windows(2).any(|w| w == ["--ecma-target", "2018"]));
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
        let plan = valid.validate_on_disk().unwrap();
        assert_eq!(plan.config().out, dir.join("out.mjs"));

        let missing_obj = resolve_link_config(&LinkCliOptions {
            out: dir.join("out.mjs"),
            objects: vec![dir.join("missing.o")],
            ..Default::default()
        })
        .unwrap();
        assert!(missing_obj.validate_on_disk().is_err());

        let missing_rlib = resolve_link_config(&LinkCliOptions {
            out: dir.join("out.mjs"),
            rlibs: vec![dir.join("missing.rlib")],
            ..Default::default()
        })
        .unwrap();
        assert!(missing_rlib.validate_on_disk().is_err());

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
                dylib: SafeRelPath::parse("bin/librustc_codegen_mires.dylib").unwrap(),
                jsc_link: SafeRelPath::parse("bin/jsc-link").unwrap(),
                dylib_sha256: Sha256Hex::parse(&"0".repeat(64)).unwrap(),
                target_spec: SafeRelPath::parse("targets/mires32-unwind.json").unwrap(),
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
