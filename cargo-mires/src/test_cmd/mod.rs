//! `cargo mires test` implementation: compile Rust test targets to JS, execute
//! them in Node.js, and optionally diff every test outcome against native `cargo test`.

mod parser;
mod runner;

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::env;
use std::ffi::OsStr;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

use serde::Deserialize;

use crate::cli::{
    CfgSpec, DiffMode, EcmaTarget, PackageScope, PanicFmt, PanicMode, Profile, ProfileSelection,
    TestCliOptions,
};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::metadata;
use crate::sysroot::{self, SysrootRequest, ToolchainInfo};
use crate::util::{fingerprint, target_rustflags_env_name};
use crate::wrapper::{self, CodegenConfig, WrapperConfig, WrapperMode};

use parser::{verify_differential_parity, StdoutComparison};
use runner::{execute_mires_binaries, execute_native_tests, resolve_fixture_roots};

/// Environment variable enabling/configuring the read-only fixture filesystem in `cargo mires test`.
pub const ENV_FIXTURE_FS: &str = "MIRES_FIXTURE_FS";

#[derive(Debug, Deserialize)]
struct CargoTestMessage {
    reason: String,
    #[serde(default)]
    package_id: String,
    #[serde(default)]
    manifest_path: Option<PathBuf>,
    #[serde(default)]
    target: Option<CargoTestTarget>,
    #[serde(default)]
    profile: Option<CargoTestProfile>,
    #[serde(default)]
    executable: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct CargoTestTarget {
    name: String,
    #[serde(default)]
    kind: Vec<String>,
    #[serde(default)]
    src_path: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct CargoTestProfile {
    #[serde(default)]
    test: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct CompiledTestBinary {
    pub(super) package_id: String,
    pub(super) manifest_path: Option<PathBuf>,
    pub(super) target_name: String,
    pub(super) target_kind: String,
    pub(super) src_path: Option<PathBuf>,
    pub(super) executable: PathBuf,
}

/// Execute `cargo mires test`.
pub fn run_test(opts: &TestCliOptions) -> Result<()> {
    let started = Instant::now();
    if !opts.fixture_fs.is_empty() {
        let cwd = env::current_dir()
            .map_err(|err| io_err("failed to determine current working directory", err))?;
        let _ = resolve_fixture_roots(&opts.fixture_fs, None, None, &cwd)?;
    }
    let settings = resolve_test_settings(opts)?;
    let toolchain = sysroot::ensure_sysroot(&SysrootRequest {
        mires_root_override: opts.mires_root.as_deref(),
        profile: settings.profile,
        panic: settings.panic,
        panic_fmt: settings.panic_fmt,
        rust_opt_level: None,
        clean: false,
        verbose: opts.verbose,
    })?;

    let binaries = compile_mires_tests(opts, &toolchain, &settings)?;

    if opts.no_run {
        println!(
            "Compiled {} test target(s) for `{}` (profile={}) in {:.2}s:",
            binaries.len(),
            toolchain.target.name(),
            settings.profile,
            started.elapsed().as_secs_f64()
        );
        for bin in &binaries {
            println!("  {} ({})", bin.target_name, bin.executable.display());
        }
        return Ok(());
    }

    if binaries.is_empty() {
        println!("running 0 tests");
        println!();
        println!("test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out");
        return Ok(());
    }

    let mires_res = execute_mires_binaries(opts, &binaries)?;

    match opts.diff_mode {
        DiffMode::None => {}
        DiffMode::Outcomes => {
            let native_res = execute_native_tests(opts, &toolchain.channel, settings.profile)?;
            verify_differential_parity(&native_res, &mires_res, StdoutComparison::Ignore)?;
        }
        DiffMode::OutcomesAndStdout => {
            let native_res = execute_native_tests(opts, &toolchain.channel, settings.profile)?;
            verify_differential_parity(&native_res, &mires_res, StdoutComparison::Exact)?;
        }
    }

    if !mires_res.succeeded {
        return Err(MiresError::Build(format!(
            "test failed ({} passed, {} failed, {} ignored)",
            mires_res.run.passed, mires_res.run.failed, mires_res.run.ignored
        )));
    }

    Ok(())
}

struct ResolvedTestSettings {
    profile: Profile,
    ecma_target: EcmaTarget,
    panic: PanicMode,
    panic_fmt: PanicFmt,
    meta_cfgs: Vec<CfgSpec>,
}

fn resolve_test_settings(opts: &TestCliOptions) -> Result<ResolvedTestSettings> {
    let (meta_profile, meta_ecma_target, meta_cfgs) = match &opts.scope {
        PackageScope::Workspace => {
            let members =
                metadata::try_load_workspace_member_metadata(opts.manifest_path.as_deref())?;
            merge_workspace_test_metadata(&members)
        }
        PackageScope::Default | PackageScope::Package(_) => {
            let meta = metadata::try_load_sysroot_metadata(
                opts.manifest_path.as_deref(),
                opts.scope.package_name(),
            )?;
            let meta_profile = meta.as_ref().and_then(|m| m.profile);
            let meta_ecma_target = meta.as_ref().and_then(|m| m.ecma_target);
            let meta_cfgs = meta.map(|m| m.cfgs).unwrap_or_default();
            (meta_profile, meta_ecma_target, meta_cfgs)
        }
    };

    let profile = match opts.profile {
        Some(ProfileSelection::Explicit { profile, .. }) => profile,
        Some(ProfileSelection::Release) => match meta_profile {
            Some(p) if p.is_release() => p,
            _ => Profile::ReleaseSpeed,
        },
        None => Profile::Dev,
    };

    let ecma_target = opts
        .ecma_target
        .or(meta_ecma_target)
        .unwrap_or_else(|| EcmaTarget::default_for_profile(profile));
    // Tests always default to `PanicMode::Unwind` even if `[package.metadata.mires]` sets
    // `panic = "abort"` for production builds, so `#[should_panic]` tests are never silently
    // broken unless `--panic abort` is explicitly passed on the CLI.
    let panic = opts.panic.unwrap_or(PanicMode::Unwind);
    // Test runs always default to `full` panic formatting (even with `--release`) so
    // `#[should_panic(expected = "...")]` assertions work unless `--panic-fmt minimal`
    // is explicitly requested on the CLI.
    let panic_fmt = opts.panic_fmt.unwrap_or(PanicFmt::Full);
    let combined_cfgs = metadata::merge_cfgs(&meta_cfgs, &opts.cfgs);
    Ok(ResolvedTestSettings {
        profile,
        ecma_target,
        panic,
        panic_fmt,
        meta_cfgs: combined_cfgs,
    })
}

fn merge_workspace_test_metadata(
    members: &[(String, metadata::MiresMetadata)],
) -> (Option<Profile>, Option<EcmaTarget>, Vec<CfgSpec>) {
    let mut release_profile: Option<Profile> = None;
    let mut ecma_target: Option<EcmaTarget> = None;
    let mut cfgs: Vec<CfgSpec> = Vec::new();
    let mut seen_cfgs: BTreeSet<String> = BTreeSet::new();

    for (_, meta) in members {
        if release_profile.is_none() {
            if let Some(p) = meta.profile.filter(|p| p.is_release()) {
                release_profile = Some(p);
            }
        }
        if let Some(target) = meta.ecma_target {
            ecma_target = Some(match ecma_target {
                None => target,
                Some(prev) => most_conservative_ecma_target(prev, target),
            });
        }
        for cfg in &meta.cfgs {
            let rendered = cfg.to_string();
            if seen_cfgs.insert(rendered) {
                cfgs.push(cfg.clone());
            }
        }
    }

    (release_profile, ecma_target, cfgs)
}

const fn ecma_target_rank(target: EcmaTarget) -> u8 {
    match target {
        EcmaTarget::Es2018 => 0,
        EcmaTarget::Es2020 => 1,
        EcmaTarget::Latest => 2,
    }
}

const fn most_conservative_ecma_target(a: EcmaTarget, b: EcmaTarget) -> EcmaTarget {
    if ecma_target_rank(a) <= ecma_target_rank(b) {
        a
    } else {
        b
    }
}

fn compute_test_build_fp(
    toolchain: &ToolchainInfo,
    panic: PanicMode,
    emit_args: &[String],
    link_args: &[&str],
    cfgs: &[CfgSpec],
    link_env_overrides: &[(String, String)],
    codegen_units: u32,
) -> String {
    let sysroot = toolchain.sysroot_dir.to_string_lossy();
    let emit_joined = emit_args.join("\n");
    let link_joined = link_args.join("\n");
    let cfgs_joined: String = cfgs
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    let mut parts: Vec<String> = Vec::with_capacity(9 + link_env_overrides.len());
    parts.push(toolchain.dylib_sha256.as_str().to_owned());
    parts.push(toolchain.mires_link_sha256.as_str().to_owned());
    parts.push(sysroot.into_owned());
    parts.push(panic.as_str().to_owned());
    parts.push(emit_joined);
    parts.push(link_joined);
    parts.push(cfgs_joined);
    parts.push(format!("cgu={codegen_units}"));
    for (key, value) in link_env_overrides {
        parts.push(format!("{key}={value}"));
    }
    parts.push("mode=test".to_owned());
    let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
    fingerprint(&refs)
}

fn resolve_test_target_dir(opts: &TestCliOptions) -> Option<PathBuf> {
    if let Some(dir) = &opts.target_dir {
        return Some(dir.clone());
    }
    if let Some(dir) = env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    metadata::try_load_target_directory(opts.manifest_path.as_deref())
}

fn compile_mires_tests(
    opts: &TestCliOptions,
    toolchain: &ToolchainInfo,
    settings: &ResolvedTestSettings,
) -> Result<Vec<CompiledTestBinary>> {
    let profile = settings.profile;
    let panic = settings.panic;
    let meta_cfgs = &settings.meta_cfgs;
    let wrapper_exe = env::current_exe()
        .map_err(|err| io_err("failed to locate current `cargo-mires` executable", err))?;

    let emit_args = vec![format!("js-profile={}", profile.as_str())];
    let link_args = [
        "js-modules=esm",
        "js-runtime=inline",
        "js-dts=off",
        "js-source-map=on",
        settings.ecma_target.backend_arg(),
    ];

    let rustflags_env = target_rustflags_env_name(toolchain.target.name());
    let existing_rustflags = env::var(&rustflags_env).ok();
    let global_rustflags = env::var("RUSTFLAGS").ok();
    let effective = crate::build_cmd::effective_cfgs(
        meta_cfgs,
        existing_rustflags.as_deref(),
        global_rustflags.as_deref(),
    );

    let codegen_units = crate::build_cmd::resolve_codegen_units(profile);
    let link_env_overrides = crate::build_cmd::collect_link_env_overrides();
    let build_fp = compute_test_build_fp(
        toolchain,
        panic,
        &emit_args,
        &link_args,
        &effective,
        &link_env_overrides,
        codegen_units,
    );

    let target_rustflags = crate::build_cmd::build_target_rustflags(
        existing_rustflags.as_deref(),
        Some(&build_fp),
        &effective,
    );

    let dev_checks = !profile.is_release();
    let wrapper_config_json = WrapperConfig {
        mode: WrapperMode::Test {
            codegen: CodegenConfig {
                backend: toolchain.dylib_path.clone(),
                producer: toolchain.dylib_sha256.clone(),
                overflow_checks: dev_checks,
                debug_assertions: dev_checks,
                codegen_units,
                emit_args,
                link_args: link_args.iter().map(|s| (*s).to_owned()).collect(),
                mires_link: toolchain.mires_link_path.clone(),
            },
        },
        target: toolchain.target.clone(),
        sysroot: toolchain.sysroot_dir.clone(),
        panic,
        cfgs: effective,
        verbose: opts.verbose,
        parent_env: None,
    }
    .to_env_json()?;

    let mut cmd = Command::new("cargo");
    cmd.arg(format!("+{}", toolchain.channel)).arg("test");
    if toolchain.target.is_json() {
        cmd.arg("-Z").arg("json-target-spec");
    }
    cmd.arg("--no-run")
        .arg("--target")
        .arg(toolchain.target.rustc_arg().as_ref())
        .arg("--message-format=json-render-diagnostics");

    append_test_cargo_flags(&mut cmd, opts, profile.is_release());

    cmd.env_remove("RUSTUP_TOOLCHAIN")
        .env("RUSTC_WRAPPER", &wrapper_exe)
        .env(&rustflags_env, &target_rustflags)
        .env(wrapper::ENV_WRAPPER_ACTIVE, "1")
        .env(wrapper::ENV_WRAPPER_CONFIG, &wrapper_config_json)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());

    let needs_cache_dir = env::var_os(crate::build_cmd::ENV_CACHE_DIR).is_none()
        && env::var_os(crate::build_cmd::ENV_CACHE_DISABLE).as_deref() != Some(OsStr::new("1"));
    let needs_daemon_dir = cfg!(unix)
        && !crate::daemon_client::is_daemon_disabled()
        && env::var_os(crate::daemon_client::ENV_DAEMON_SOCK).is_none_or(|v| v.is_empty());
    let resolved_target_dir = if needs_cache_dir || needs_daemon_dir {
        resolve_test_target_dir(opts)
    } else {
        None
    };
    let cache_target_dir = needs_cache_dir
        .then_some(resolved_target_dir.as_deref())
        .flatten();
    crate::build_cmd::apply_default_cargo_env(&mut cmd, profile, cache_target_dir);
    if let Some(target_dir) = resolved_target_dir.as_deref() {
        if let Some(daemon_sock) = crate::daemon_client::ensure_persistent_daemon(
            target_dir,
            &toolchain.mires_link_path,
            &toolchain.mires_link_sha256,
            opts.verbose,
        ) {
            cmd.env(crate::daemon_client::ENV_DAEMON_SOCK, daemon_sock);
        }
    }

    let output = cmd
        .output()
        .map_err(|err| io_err("failed to invoke `cargo test --no-run`", err))?;

    if !output.status.success() {
        return Err(command_failed(
            "cargo test --no-run",
            format!("exited with {}", output.status),
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    Ok(extract_test_binaries(&stdout))
}

pub(super) fn append_test_cargo_flags(cmd: &mut Command, opts: &TestCliOptions, release: bool) {
    if let Some(manifest) = &opts.manifest_path {
        cmd.arg("--manifest-path").arg(manifest);
    }
    match &opts.scope {
        PackageScope::Default => {}
        PackageScope::Workspace => {
            cmd.arg("--workspace");
        }
        PackageScope::Package(pkg) => {
            cmd.arg("-p").arg(pkg);
        }
    }
    if release {
        cmd.arg("--release");
    }
    if let Some(target_dir) = &opts.target_dir {
        cmd.arg("--target-dir").arg(target_dir);
    }
    if opts.no_default_features {
        cmd.arg("--no-default-features");
    }
    if opts.all_features {
        cmd.arg("--all-features");
    }
    for feat in &opts.features {
        cmd.arg("--features").arg(feat);
    }
    if opts.targets.lib {
        cmd.arg("--lib");
    }
    if opts.targets.tests {
        cmd.arg("--tests");
    }
    for name in &opts.targets.test_names {
        cmd.arg("--test").arg(name);
    }
    if opts.targets.bins {
        cmd.arg("--bins");
    }
    for name in &opts.targets.bin_names {
        cmd.arg("--bin").arg(name);
    }
}

fn extract_test_binaries(stdout: &str) -> Vec<CompiledTestBinary> {
    let mut binaries = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<CargoTestMessage>(trimmed) else {
            continue;
        };
        if msg.reason != "compiler-artifact" {
            continue;
        }
        let is_test = msg.profile.as_ref().is_some_and(|p| p.test);
        let Some(executable) = msg.executable else {
            continue;
        };
        if !is_test {
            continue;
        }
        let (target_name, target_kind, src_path) = match msg.target {
            Some(t) => (
                t.name,
                t.kind.first().cloned().unwrap_or_else(|| "test".to_owned()),
                t.src_path,
            ),
            None => ("test".to_owned(), "test".to_owned(), None),
        };
        binaries.push(CompiledTestBinary {
            package_id: msg.package_id,
            manifest_path: msg.manifest_path,
            target_name,
            target_kind,
            src_path,
            executable,
        });
    }
    binaries
}
