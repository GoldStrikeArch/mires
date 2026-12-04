//! Build & check orchestration, Cargo invocation, and artifact publishing.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cli::{
    check_cfg_expr, BuildCliOptions, DiscoverChunks, MessageFormat, OutputFormat, PanicMode,
    RuntimeMode,
};
use crate::error::{command_failed, io_err, MiresError, Result};
use crate::metadata::{self, PackageContext, ResolvedConfig, SelectedTarget};
use crate::npm::{self, NpmChunkExport, NpmPackageInput};
use crate::sysroot::{self, SysrootRequest, ToolchainInfo};
use crate::wrapper::{self, WrapperConfig, WrapperMode};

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

/// Structured chunk metadata emitted in `--message-format=json`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct JsonChunkInfo {
    pub name: String,
    pub role: String,
    pub path: PathBuf,
    pub source_map: Option<PathBuf>,
    pub dts: Option<PathBuf>,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
struct PublishedArtifacts {
    emitted: Vec<EmittedFile>,
    program: PathBuf,
    source_map: Option<PathBuf>,
    dts: Option<PathBuf>,
    runtime_file: Option<PathBuf>,
    package_json: Option<PathBuf>,
    manifest_path: Option<PathBuf>,
    manifest: Option<serde_json::Value>,
    chunks: Vec<JsonChunkInfo>,
    external_imports: Vec<String>,
    local_assets: Vec<PathBuf>,
}

#[derive(Clone, Debug, Serialize)]
struct BuildJsonOutput {
    schema: u32,
    package: String,
    profile: String,
    format: String,
    runtime: String,
    out_dir: PathBuf,
    program: PathBuf,
    source_map: Option<PathBuf>,
    dts: Option<PathBuf>,
    runtime_file: Option<PathBuf>,
    package_json: Option<PathBuf>,
    manifest_path: Option<PathBuf>,
    manifest: Option<serde_json::Value>,
    chunks: Vec<JsonChunkInfo>,
    external_imports: Vec<String>,
    dep_files: Vec<PathBuf>,
    elapsed_secs: f64,
}

/// Run `cargo mires build`: ensure sysroot, invoke `cargo rustc`, publish artifacts.
pub fn run_build(opts: &BuildCliOptions) -> Result<()> {
    let started = Instant::now();
    let ctx = metadata::load_package_context(opts)?;
    let toolchain = sysroot::ensure_sysroot(&SysrootRequest {
        mires_root_override: opts.mires_root.as_deref(),
        profile: ctx.config.profile,
        panic: ctx.config.panic,
        panic_fmt: ctx.config.panic_fmt,
        clean: false,
        verbose: opts.verbose,
    })?;

    let emit_args = build_emit_args(&ctx.config);
    let link_args = build_link_args(&ctx);

    let record_file = temp_record_path(&ctx.package.name);
    let artifact_path =
        run_cargo_rustc(opts, &ctx, &toolchain, &emit_args, &link_args, &record_file)?;

    let recorded_raw = fs::read_to_string(&record_file)
        .ok()
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| !p.as_os_str().is_empty());
    let _ = fs::remove_file(&record_file);

    let published = publish_artifacts(&ctx, &toolchain, &artifact_path, recorded_raw.as_deref())?;
    let elapsed_secs = started.elapsed().as_secs_f64();

    match ctx.config.message_format {
        MessageFormat::Human => print_build_summary(
            &ctx,
            &published.emitted,
            &published.external_imports,
            opts.verbose,
            elapsed_secs,
        ),
        MessageFormat::Json => {
            let dep_files = merge_dep_files(
                metadata::collect_dep_files(&ctx, opts),
                &published.local_assets,
            );
            let output = BuildJsonOutput {
                schema: 1,
                package: ctx.package.name,
                profile: ctx.config.profile.as_str().to_owned(),
                format: ctx.config.format.as_str().to_owned(),
                runtime: ctx.config.runtime.as_str().to_owned(),
                out_dir: ctx.config.out_dir,
                program: published.program,
                source_map: published.source_map,
                dts: published.dts,
                runtime_file: published.runtime_file,
                package_json: published.package_json,
                manifest_path: published.manifest_path,
                manifest: published.manifest,
                chunks: published.chunks,
                external_imports: published.external_imports,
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

/// Run `cargo mires check`: ensure sysroot, invoke `cargo check` with `WrapperMode::Check`.
pub fn run_check(opts: &BuildCliOptions) -> Result<()> {
    let ctx = metadata::load_package_context(opts)?;
    let toolchain = sysroot::ensure_sysroot(&SysrootRequest {
        mires_root_override: opts.mires_root.as_deref(),
        profile: ctx.config.profile,
        panic: ctx.config.panic,
        panic_fmt: ctx.config.panic_fmt,
        clean: false,
        verbose: opts.verbose,
    })?;

    let wrapper_exe = env::current_exe()
        .map_err(|err| io_err("failed to locate current `cargo-mires` executable", err))?;

    let rustflags_env = target_rustflags_env_name(&toolchain.target_name);
    let existing_rustflags = env::var(&rustflags_env).ok();
    let global_rustflags = env::var("RUSTFLAGS").ok();
    let effective = effective_cfgs(
        &ctx.config.cfgs,
        existing_rustflags.as_deref(),
        global_rustflags.as_deref(),
    );
    let target_rustflags = build_target_rustflags(existing_rustflags.as_deref(), None, &effective);

    let dev_checks = !ctx.config.profile.is_release();
    let wrapper_config_json = WrapperConfig {
        mode: WrapperMode::Check,
        target: toolchain.target_arg.clone(),
        target_name: toolchain.target_name.clone(),
        is_json_target: toolchain.is_json_target,
        sysroot: toolchain.sysroot_dir.clone(),
        backend: PathBuf::new(),
        producer: String::new(),
        panic: ctx.config.panic,
        overflow_checks: dev_checks,
        debug_assertions: dev_checks,
        emit_args: Vec::new(),
        link_args: Vec::new(),
        cfgs: effective,
        jsc_link: PathBuf::new(),
        record_file: None,
        verbose: opts.verbose,
    }
    .to_env_json()?;

    let mut cmd = Command::new("cargo");
    cmd.arg(format!("+{}", toolchain.channel)).arg("check");
    if toolchain.is_json_target {
        cmd.arg("-Z").arg("json-target-spec");
    }
    cmd.arg("--target")
        .arg(&toolchain.target_arg)
        .arg("--manifest-path")
        .arg(&ctx.package.manifest_path)
        .arg("-p")
        .arg(&ctx.package.name);

    match &ctx.target {
        SelectedTarget::Lib { .. } => {
            cmd.arg("--lib");
        }
        SelectedTarget::Bin { name } => {
            cmd.arg("--bin").arg(name);
        }
    }

    append_common_cargo_flags(&mut cmd, opts, &ctx.config);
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

fn build_emit_args(config: &ResolvedConfig) -> Vec<String> {
    vec![format!("js-profile={}", config.profile.as_str())]
}

fn build_link_args(ctx: &PackageContext) -> Vec<String> {
    let config = &ctx.config;
    let mut args = vec![
        format!("js-modules={}", config.format.as_str()),
        format!("js-runtime={}", config.runtime.as_str()),
        format!("js-dts={}", if config.dts { "on" } else { "off" }),
        format!(
            "js-source-map={}",
            if config.source_map { "on" } else { "off" }
        ),
        format!(
            "js-boundary-checks={}",
            if config.profile.is_release() {
                "off"
            } else {
                "on"
            }
        ),
        format!("js-workspace-root={}", ctx.workspace_root.display()),
        format!("js-discover-chunks={}", config.discover_chunks.as_str()),
        format!("js-chunk-ext={}", config.format.extension()),
    ];

    if config.debug_names && config.profile.is_release() {
        args.push("js-minify=locals".to_owned());
    }

    if config.format == OutputFormat::Esm && config.runtime == RuntimeMode::External {
        args.push(format!("js-shim-module={}", config.shim_module));
    }

    for chunk in &config.chunks {
        args.push(format!("js-chunk={}:{}", chunk.name, chunk.entry));
        if let Some(role) = &chunk.role {
            args.push(format!("js-chunk-role={}:{role}", chunk.name));
        }
    }
    if let Some(shared) = &config.shared_chunk {
        if !config.chunks.is_empty() || config.discover_chunks != DiscoverChunks::Off {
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

/// Extracts the identifier key from a `--cfg` specification (`"foo"` -> `"foo"`,
/// `"foo=\"bar\""` -> `"foo"`).
pub(crate) fn cfg_spec_key(spec: &str) -> &str {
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
    cfgs: &[String],
    target_rustflags: Option<&str>,
    global_rustflags: Option<&str>,
) -> Vec<String> {
    let mut out = cfgs.to_vec();
    let user_specified = out
        .iter()
        .any(|spec| cfg_spec_key(spec) == GETRANDOM_BACKEND_KEY)
        || target_rustflags.is_some_and(|flags| rustflags_has_cfg(flags, GETRANDOM_BACKEND_KEY))
        || global_rustflags.is_some_and(|flags| rustflags_has_cfg(flags, GETRANDOM_BACKEND_KEY));
    if !user_specified {
        out.push(DEFAULT_GETRANDOM_BACKEND_CFG.to_owned());
    }
    out
}

pub(crate) fn build_target_rustflags(
    existing: Option<&str>,
    build_fp: Option<&str>,
    cfgs: &[String],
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
        if let Some(expr) = check_cfg_expr(spec) {
            parts.push(format!("--check-cfg={expr}"));
        }
    }
    parts.join(" ")
}

/// Environment variables that alter `jsc-link`'s linked output or link-time checks.
///
/// Included in `link_fp` (and `cargo mires test`'s build fingerprint) so changing any of
/// these triggers a relink without invalidating cached dependency `.rlib`s.
const LINK_ENV_VARS: [&str; 7] = [
    "JSC_DISABLE_PASSES",
    "JSC_STR_PROVENANCE",
    "RCGJS_JIR_PASSES",
    "RCGJS_WITNESS_CHECK",
    "RCGJS_WITNESS_FAULT",
    "JSC_JIR_SELFCHECK",
    "JSC_JIR_ABI_FAULT",
];

/// Collect currently set link-affecting environment overrides in deterministic order.
pub(crate) fn collect_link_env_overrides() -> Vec<(String, String)> {
    LINK_ENV_VARS
        .iter()
        .filter_map(|&key| {
            env::var_os(key).map(|val| (key.to_owned(), val.to_string_lossy().into_owned()))
        })
        .collect()
}

/// Compute Cargo's dependency-wide build fingerprint (`--cfg mires_build_fp="..."`).
///
/// Intentionally hashes `dylib_sha256` (not `jsc_link_sha256`) so rebuilding `jsc-link`
/// or `runtime/shim.js` preserves cached dependency `.rlib`s and only relinks the program.
pub(crate) fn compute_build_fp(
    toolchain: &ToolchainInfo,
    panic: PanicMode,
    emit_args: &[String],
    cfgs: &[String],
) -> String {
    let sysroot = toolchain.sysroot_dir.to_string_lossy();
    let emit_joined = emit_args.join("\n");
    let cfgs_joined = cfgs.join("\n");
    fingerprint(&[
        &toolchain.dylib_sha256,
        sysroot.as_ref(),
        panic.as_str(),
        &emit_joined,
        &cfgs_joined,
    ])
}

/// Compute Cargo's program-only link fingerprint (`--cfg mires_link_fp="..."`).
///
/// Hashes `jsc_link_sha256` (which embeds `runtime/shim.js`), all linker args, and any
/// link-affecting environment overrides so Cargo never reuses stale `.artifacts.json` /
/// `.mjs` / `.d.mts` outputs when `jsc-link` or the runtime shim changes.
pub(crate) fn compute_link_fp(
    toolchain: &ToolchainInfo,
    link_args: &[String],
    link_env_overrides: &[(String, String)],
) -> String {
    let link_joined = link_args.join("\n");
    let mut parts: Vec<String> = Vec::with_capacity(2 + link_env_overrides.len());
    parts.push(toolchain.jsc_link_sha256.clone());
    parts.push(link_joined);
    for (key, value) in link_env_overrides {
        parts.push(format!("{key}={value}"));
    }
    let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
    fingerprint(&refs)
}

fn run_cargo_rustc(
    opts: &BuildCliOptions,
    ctx: &PackageContext,
    toolchain: &ToolchainInfo,
    emit_args: &[String],
    link_args: &[String],
    record_file: &Path,
) -> Result<PathBuf> {
    let wrapper_exe = env::current_exe()
        .map_err(|err| io_err("failed to locate current `cargo-mires` executable", err))?;

    let rustflags_env = target_rustflags_env_name(&toolchain.target_name);
    let existing_rustflags = env::var(&rustflags_env).ok();
    let global_rustflags = env::var("RUSTFLAGS").ok();
    let effective = effective_cfgs(
        &ctx.config.cfgs,
        existing_rustflags.as_deref(),
        global_rustflags.as_deref(),
    );

    let link_env_overrides = collect_link_env_overrides();
    let build_fp = compute_build_fp(toolchain, ctx.config.panic, emit_args, &effective);
    let link_fp = compute_link_fp(toolchain, link_args, &link_env_overrides);

    let target_rustflags =
        build_target_rustflags(existing_rustflags.as_deref(), Some(&build_fp), &effective);

    let dev_checks = !ctx.config.profile.is_release();
    let wrapper_config_json = WrapperConfig {
        mode: WrapperMode::Build,
        target: toolchain.target_arg.clone(),
        target_name: toolchain.target_name.clone(),
        is_json_target: toolchain.is_json_target,
        sysroot: toolchain.sysroot_dir.clone(),
        backend: toolchain.dylib_path.clone(),
        producer: toolchain.dylib_sha256.clone(),
        panic: ctx.config.panic,
        overflow_checks: dev_checks,
        debug_assertions: dev_checks,
        emit_args: emit_args.to_vec(),
        link_args: link_args.to_vec(),
        cfgs: effective,
        jsc_link: toolchain.jsc_link_path.clone(),
        record_file: Some(record_file.to_path_buf()),
        verbose: opts.verbose,
    }
    .to_env_json()?;

    let mut cmd = Command::new("cargo");
    cmd.arg(format!("+{}", toolchain.channel)).arg("rustc");
    if toolchain.is_json_target {
        cmd.arg("-Z").arg("json-target-spec");
    }
    cmd.arg("--target")
        .arg(&toolchain.target_arg)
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

    append_common_cargo_flags(&mut cmd, opts, &ctx.config);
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

    let output = cmd
        .output()
        .map_err(|err| io_err("failed to invoke `cargo rustc`", err))?;

    if !output.status.success() {
        let _ = fs::remove_file(record_file);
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

fn append_common_cargo_flags(cmd: &mut Command, opts: &BuildCliOptions, config: &ResolvedConfig) {
    if config.cargo_release {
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

fn publish_artifacts(
    ctx: &PackageContext,
    toolchain: &ToolchainInfo,
    artifact_path: &Path,
    recorded_raw: Option<&Path>,
) -> Result<PublishedArtifacts> {
    let out_dir = &ctx.config.out_dir;
    fs::create_dir_all(out_dir).map_err(|err| {
        io_err(
            format!("failed to create output directory `{}`", out_dir.display()),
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
    let out_js_name = format!("{stem}.{}", ctx.config.format.extension());
    let out_map_name = format!("{out_js_name}.map");
    let out_dts_name = match ctx.config.format {
        OutputFormat::Esm => format!("{stem}.d.mts"),
        OutputFormat::Script => format!("{stem}.d.ts"),
    };

    let js_bytes = fs::read(artifact_path)
        .map_err(|err| io_err(format!("failed to read `{}`", artifact_path.display()), err))?;
    let raw_artifact = locate_raw_artifact(artifact_path, recorded_raw, &js_bytes);

    let out_js_path = out_dir.join(&out_js_name);
    let final_js_bytes = if ctx.config.source_map {
        let js_text = String::from_utf8(js_bytes).map_err(|err| {
            MiresError::Build(format!(
                "emitted JavaScript `{}` is not valid UTF-8: {err}",
                artifact_path.display()
            ))
        })?;
        rewrite_source_mapping_url(&js_text, &out_map_name).into_bytes()
    } else {
        js_bytes
    };

    fs::write(&out_js_path, &final_js_bytes)
        .map_err(|err| io_err(format!("failed to write `{}`", out_js_path.display()), err))?;

    let mut emitted = vec![EmittedFile {
        path: out_js_path.clone(),
        relative_name: out_js_name.clone(),
        bytes: final_js_bytes.len() as u64,
    }];

    let mut published_map: Option<PathBuf> = None;
    if ctx.config.source_map {
        if let Some(src_map) = find_sidecar(&raw_artifact, artifact_path, |p| append_ext(p, ".map"))
        {
            let map_text = fs::read_to_string(&src_map).map_err(|err| {
                io_err(
                    format!("failed to read source map `{}`", src_map.display()),
                    err,
                )
            })?;
            let rewritten = rewrite_source_map_file(&map_text, &out_js_name)?;
            let out_map_path = out_dir.join(&out_map_name);
            fs::write(&out_map_path, rewritten.as_bytes()).map_err(|err| {
                io_err(
                    format!("failed to write source map `{}`", out_map_path.display()),
                    err,
                )
            })?;
            emitted.push(EmittedFile {
                path: out_map_path.clone(),
                relative_name: out_map_name,
                bytes: rewritten.len() as u64,
            });
            published_map = Some(out_map_path);
        }
    }

    let mut published_dts: Option<PathBuf> = None;
    let mut emitted_dts_name: Option<String> = None;
    if ctx.config.dts {
        if let Some(src_dts) =
            find_sidecar(&raw_artifact, artifact_path, |p| p.with_extension("d.ts"))
        {
            let bytes = fs::read(&src_dts)
                .map_err(|err| io_err(format!("failed to read `{}`", src_dts.display()), err))?;
            let out_dts_path = out_dir.join(&out_dts_name);
            fs::write(&out_dts_path, &bytes).map_err(|err| {
                io_err(format!("failed to write `{}`", out_dts_path.display()), err)
            })?;
            emitted.push(EmittedFile {
                path: out_dts_path.clone(),
                relative_name: out_dts_name.clone(),
                bytes: bytes.len() as u64,
            });
            published_dts = Some(out_dts_path);
            emitted_dts_name = Some(out_dts_name);
        }
    }

    let manifest_src = find_artifact_manifest(&raw_artifact, artifact_path);

    let mut runtime_file: Option<PathBuf> = None;
    let mut runtime_rel_name: Option<String> = None;
    if ctx.config.runtime == RuntimeMode::External {
        if let Some(shim_rel) = external_shim_relative_path(&ctx.config) {
            let manifest_path = manifest_src.as_ref().ok_or_else(|| {
                MiresError::Build(format!(
                    "external runtime requested, but no artifact manifest was found beside `{}`",
                    raw_artifact.display()
                ))
            })?;
            let minify_shim = ctx.config.profile.is_release();
            let out_shim_path = publish_external_runtime_shim(
                &toolchain.jsc_link_path,
                ctx.config.format,
                minify_shim,
                manifest_path,
                out_dir,
                &shim_rel,
            )?;
            let shim_bytes = fs::metadata(&out_shim_path).map(|m| m.len()).unwrap_or(0);
            emitted.push(EmittedFile {
                path: out_shim_path.clone(),
                relative_name: shim_rel.clone(),
                bytes: shim_bytes,
            });
            runtime_file = Some(out_shim_path);
            runtime_rel_name = Some(shim_rel);
        }
    }

    // Always inspect the linker artifact manifest when present (even when no explicit CLI/metadata
    // chunks were configured) so auto-discovered `#[js_export(chunk = ...)]` outputs and the
    // deployment manifest itself are published to `out_dir`.
    let published_manifest = if let Some(ref src_manifest) = manifest_src {
        publish_manifest_and_chunks(
            src_manifest,
            &raw_artifact,
            stem,
            out_dir,
            runtime_rel_name.as_deref(),
            &mut emitted,
        )?
    } else {
        PublishedManifest::default()
    };

    let local_assets = if let Some(ref manifest) = published_manifest.manifest {
        publish_local_js_assets(manifest, &ctx.package.manifest_dir, out_dir, &mut emitted)?
    } else {
        Vec::new()
    };

    let package_json = if ctx.config.npm {
        Some(publish_npm_package_json(
            ctx,
            out_dir,
            &out_js_name,
            emitted_dts_name.as_deref(),
            &published_manifest.chunks,
            &mut emitted,
        )?)
    } else {
        None
    };

    Ok(PublishedArtifacts {
        emitted,
        program: out_js_path,
        source_map: published_map,
        dts: published_dts,
        runtime_file,
        package_json,
        manifest_path: published_manifest.manifest_path,
        manifest: published_manifest.manifest,
        chunks: published_manifest.chunks,
        external_imports: published_manifest.external_imports,
        local_assets,
    })
}

fn publish_npm_package_json(
    ctx: &PackageContext,
    out_dir: &Path,
    out_js_name: &str,
    emitted_dts_name: Option<&str>,
    chunks: &[JsonChunkInfo],
    emitted: &mut Vec<EmittedFile>,
) -> Result<PathBuf> {
    let rel_files: Vec<String> = emitted.iter().map(|f| f.relative_name.clone()).collect();
    let owned_chunks: Vec<(String, String, Option<String>)> = chunks
        .iter()
        .filter(|chunk| chunk.role != "shared")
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
    let pkg_path = npm::write_package_json(
        out_dir,
        &NpmPackageInput {
            name: &ctx.package.name,
            version: &ctx.package.version,
            description: ctx.package.description.as_deref(),
            license: ctx.package.license.as_deref(),
            format: ctx.config.format,
            entry_file: out_js_name,
            dts_file: emitted_dts_name,
            chunks: &npm_chunks,
            files: &rel_files,
            npm_config: Some(&ctx.config.npm_config),
        },
    )?;
    let pkg_bytes = fs::metadata(&pkg_path).map(|m| m.len()).unwrap_or(0);
    emitted.push(EmittedFile {
        path: pkg_path.clone(),
        relative_name: "package.json".to_owned(),
        bytes: pkg_bytes,
    });
    Ok(pkg_path)
}

fn publish_external_runtime_shim(
    jsc_link: &Path,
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
    emit_external_runtime(jsc_link, format, minify, manifest_path, &staged_shim_path)?;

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
    jsc_link: &Path,
    format: OutputFormat,
    minify: bool,
    manifest_path: &Path,
    out_shim_path: &Path,
) -> Result<()> {
    let mut cmd = Command::new(jsc_link);
    cmd.arg("--emit-runtime");
    if format == OutputFormat::Esm {
        cmd.arg("--module");
    }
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
                jsc_link.display()
            ),
            err,
        )
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(command_failed(
            "jsc-link --emit-runtime",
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
fn external_shim_relative_path(config: &ResolvedConfig) -> Option<String> {
    external_shim_relative_path_str(&config.shim_module)
}

pub(crate) fn external_shim_relative_path_str(shim_module: &str) -> Option<String> {
    let rel = shim_module.strip_prefix("./")?;
    if rel.is_empty()
        || rel.contains('\\')
        || rel
            .split('/')
            .any(|segment| segment.is_empty() || segment == "." || segment == "..")
        || !Path::new(rel)
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)))
    {
        return None;
    }
    Some(rel.to_owned())
}

/// Locate the actual output path `rustc` / `jsc-link` wrote (usually inside `deps/`),
/// where `.map`, `.d.ts`, and `.artifacts.json` sidecars reside.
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

    if append_ext(uplifted, ".map").is_file()
        || uplifted.with_extension("d.ts").is_file()
        || append_ext(uplifted, ".artifacts.json").is_file()
        || append_ext(uplifted, ".manifest.json").is_file()
    {
        return uplifted.to_path_buf();
    }

    if let (Some(parent), Some(file_name)) = (uplifted.parent(), uplifted.file_name()) {
        let deps_dir = parent.join("deps");
        let stem = uplifted.file_stem().and_then(|s| s.to_str());

        // Prefer bare `<stem>` in `deps/` when it has sidecars or matches bytes
        // (`backend/src/link.rs` writes `outputs.path(Exe)` without `.wasm`).
        if let Some(stem) = stem {
            let bare_candidates = [deps_dir.join(stem), deps_dir.join(stem.replace('-', "_"))];
            for candidate in bare_candidates {
                if candidate.is_file()
                    && (has_any_sidecar(&candidate)
                        || fs::read(&candidate).is_ok_and(|bytes| bytes == uplifted_bytes))
                {
                    return candidate;
                }
            }
        }

        let direct_dep = deps_dir.join(file_name);
        if direct_dep.is_file() && has_any_sidecar(&direct_dep) {
            return direct_dep;
        }

        if let Some(stem) = stem {
            let ext = uplifted.extension().and_then(|s| s.to_str());
            let prefix = format!("{stem}-");
            let crate_prefix = format!("{}-", stem.replace('-', "_"));
            if let Ok(entries) = fs::read_dir(&deps_dir) {
                let mut fallback_match: Option<PathBuf> = None;
                for entry in entries.flatten() {
                    let candidate = entry.path();
                    let name = candidate.file_name().and_then(|n| n.to_str());
                    let matches_prefix = name
                        .is_some_and(|n| n.starts_with(&prefix) || n.starts_with(&crate_prefix));
                    if !matches_prefix {
                        continue;
                    }
                    let cand_ext = candidate.extension().and_then(|e| e.to_str());
                    let is_bare_or_matching_ext = cand_ext.is_none() || cand_ext == ext;
                    if !is_bare_or_matching_ext || !candidate.is_file() {
                        continue;
                    }
                    if fs::read(&candidate).is_ok_and(|bytes| bytes == uplifted_bytes) {
                        if has_any_sidecar(&candidate) {
                            return candidate;
                        }
                        if cand_ext.is_none() || fallback_match.is_none() {
                            fallback_match = Some(candidate);
                        }
                    }
                }
                if let Some(found) = fallback_match {
                    return found;
                }
            }
        }

        if direct_dep.is_file() {
            return direct_dep;
        }
    }

    uplifted.to_path_buf()
}

fn has_any_sidecar(path: &Path) -> bool {
    append_ext(path, ".map").is_file()
        || path.with_extension("d.ts").is_file()
        || append_ext(path, ".artifacts.json").is_file()
        || append_ext(path, ".manifest.json").is_file()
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
    [
        append_ext(raw, ".artifacts.json"),
        append_ext(raw, ".manifest.json"),
        append_ext(uplifted, ".artifacts.json"),
        append_ext(uplifted, ".manifest.json"),
    ]
    .into_iter()
    .find(|candidate| candidate.is_file())
}

#[derive(Default)]
struct PublishedManifest {
    manifest_path: Option<PathBuf>,
    manifest: Option<serde_json::Value>,
    chunks: Vec<JsonChunkInfo>,
    external_imports: Vec<String>,
}

/// Extract unique external bare/non-local import specifiers from a linker `.artifacts.json`
/// manifest, sorted and deduplicated.
///
/// Inspects every artifact's `imports` map and collects specifiers whose mapped target is
/// `null`, excluding relative (`./` / `../`) chunk, runtime, and local asset imports.
pub fn extract_external_imports(manifest: &serde_json::Value) -> Vec<String> {
    let Some(artifacts) = manifest.get("artifacts").and_then(|v| v.as_object()) else {
        return Vec::new();
    };
    let mut external = BTreeSet::new();
    for artifact in artifacts.values() {
        let Some(imports) = artifact.get("imports").and_then(|v| v.as_object()) else {
            continue;
        };
        for (specifier, target) in imports {
            if target.is_null()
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
    manifest: &serde_json::Value,
    known_emitted: &BTreeSet<String>,
) -> Vec<String> {
    let Some(artifacts) = manifest.get("artifacts").and_then(|v| v.as_object()) else {
        return Vec::new();
    };
    let mut candidates = BTreeSet::new();
    for artifact in artifacts.values() {
        let Some(imports) = artifact.get("imports").and_then(|v| v.as_object()) else {
            continue;
        };
        for (specifier, target) in imports {
            if !target.is_null() {
                continue;
            }
            let Some(rel) = external_shim_relative_path_str(specifier) else {
                continue;
            };
            if known_emitted.contains(&rel) || artifacts.contains_key(&rel) {
                continue;
            }
            candidates.insert(rel);
        }
    }
    candidates.into_iter().collect()
}

fn publish_local_js_assets(
    manifest: &serde_json::Value,
    manifest_dir: &Path,
    out_dir: &Path,
    emitted: &mut Vec<EmittedFile>,
) -> Result<Vec<PathBuf>> {
    let known_emitted: BTreeSet<String> = emitted
        .iter()
        .map(|file| file.relative_name.clone())
        .collect();
    let candidates = extract_local_asset_candidates(manifest, &known_emitted);
    let mut local_assets = Vec::new();

    for rel in candidates {
        let root_candidate = manifest_dir.join(&rel);
        let src = if root_candidate.is_file() {
            Some(root_candidate)
        } else {
            let src_candidate = manifest_dir.join("src").join(&rel);
            src_candidate.is_file().then_some(src_candidate)
        };
        let Some(src) = src else {
            continue;
        };

        let dst = out_dir.join(&rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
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
        emitted.push(EmittedFile {
            path: dst,
            relative_name: rel,
            bytes,
        });
        local_assets.push(src);
    }

    Ok(local_assets)
}

fn merge_dep_files(base: Vec<PathBuf>, local_assets: &[PathBuf]) -> Vec<PathBuf> {
    let mut merged: BTreeSet<PathBuf> = base.into_iter().collect();
    merged.extend(local_assets.iter().cloned());
    merged.into_iter().collect()
}

fn publish_manifest_and_chunks(
    manifest_src: &Path,
    raw_artifact: &Path,
    stem: &str,
    out_dir: &Path,
    runtime_rel_name: Option<&str>,
    emitted: &mut Vec<EmittedFile>,
) -> Result<PublishedManifest> {
    let raw_bytes = fs::read(manifest_src)
        .map_err(|err| io_err(format!("failed to read `{}`", manifest_src.display()), err))?;
    let parsed: serde_json::Value = serde_json::from_slice(&raw_bytes).map_err(|err| {
        MiresError::Build(format!(
            "failed to parse `{}`: {err}",
            manifest_src.display()
        ))
    })?;
    let external_imports = extract_external_imports(&parsed);

    let out_manifest_name = format!("{stem}.artifacts.json");
    let out_manifest_path = out_dir.join(&out_manifest_name);
    if !same_existing_file(manifest_src, &out_manifest_path) {
        fs::write(&out_manifest_path, &raw_bytes).map_err(|err| {
            io_err(
                format!("failed to write manifest `{}`", out_manifest_path.display()),
                err,
            )
        })?;
    }
    emitted.push(EmittedFile {
        path: out_manifest_path.clone(),
        relative_name: out_manifest_name,
        bytes: raw_bytes.len() as u64,
    });

    let Some(src_dir) = manifest_src.parent() else {
        return Ok(PublishedManifest {
            manifest_path: Some(out_manifest_path),
            manifest: Some(parsed),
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

    let mut copied: BTreeSet<String> = emitted.iter().map(|f| f.relative_name.clone()).collect();

    if let Some(artifacts) = parsed.get("artifacts").and_then(|v| v.as_object()) {
        for (name, artifact_val) in artifacts {
            if Some(name.as_str()) == raw_name
                || raw_map_name.as_deref() == Some(name.as_str())
                || raw_dts_name.as_deref() == Some(name.as_str())
                || runtime_rel_name == Some(name.as_str())
            {
                continue;
            }
            copy_extra_artifact(src_dir, out_dir, name, &mut copied, emitted)?;

            if let Some(map_name) = artifact_val.get("source_map").and_then(|v| v.as_str()) {
                copy_extra_artifact(src_dir, out_dir, map_name, &mut copied, emitted)?;
            }
            if let Some(dts_name) = artifact_val.get("declarations").and_then(|v| v.as_str()) {
                copy_extra_artifact(src_dir, out_dir, dts_name, &mut copied, emitted)?;
            }
        }
    }

    let chunks = extract_published_chunks(&parsed, raw_name, out_dir);
    Ok(PublishedManifest {
        manifest_path: Some(out_manifest_path),
        manifest: Some(parsed),
        chunks,
        external_imports,
    })
}

fn copy_extra_artifact(
    src_dir: &Path,
    out_dir: &Path,
    rel_name: &str,
    copied: &mut BTreeSet<String>,
    emitted: &mut Vec<EmittedFile>,
) -> Result<()> {
    if !copied.insert(rel_name.to_owned()) {
        return Ok(());
    }
    let src = src_dir.join(rel_name);
    if !src.is_file() {
        return Ok(());
    }
    let dst = out_dir.join(rel_name);
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| io_err(format!("failed to create `{}`", parent.display()), err))?;
    }
    let bytes =
        fs::read(&src).map_err(|err| io_err(format!("failed to read `{}`", src.display()), err))?;
    if !same_existing_file(&src, &dst) {
        fs::write(&dst, &bytes)
            .map_err(|err| io_err(format!("failed to write `{}`", dst.display()), err))?;
    }
    emitted.push(EmittedFile {
        path: dst,
        relative_name: rel_name.to_owned(),
        bytes: bytes.len() as u64,
    });
    Ok(())
}

fn extract_published_chunks(
    manifest: &serde_json::Value,
    raw_name: Option<&str>,
    out_dir: &Path,
) -> Vec<JsonChunkInfo> {
    let Some(entries) = manifest.get("entries").and_then(|v| v.as_object()) else {
        return Vec::new();
    };
    let artifacts = manifest.get("artifacts").and_then(|v| v.as_object());

    let mut chunks = Vec::new();
    for (name, entry_val) in entries {
        let Some(prog_rel) = entry_val.get("program").and_then(|v| v.as_str()) else {
            continue;
        };
        if raw_name == Some(prog_rel) {
            continue;
        }
        let path = out_dir.join(prog_rel);
        if !path.is_file() {
            continue;
        }
        let role = entry_val
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("main")
            .to_owned();
        let art = artifacts.and_then(|map| map.get(prog_rel));

        let source_map = art
            .and_then(|a| a.get("source_map"))
            .and_then(|v| v.as_str())
            .map(|rel| out_dir.join(rel))
            .filter(|p| p.is_file())
            .or_else(|| {
                let candidate = append_ext(&path, ".map");
                candidate.is_file().then_some(candidate)
            });

        let dts = art
            .and_then(|a| a.get("declarations"))
            .and_then(|v| v.as_str())
            .map(|rel| out_dir.join(rel))
            .filter(|p| p.is_file())
            .or_else(|| {
                let dmts = path.with_extension("d.mts");
                if dmts.is_file() {
                    return Some(dmts);
                }
                let dts = path.with_extension("d.ts");
                dts.is_file().then_some(dts)
            });

        let (bytes, sha256) = match (
            art.and_then(|a| a.get("bytes")).and_then(|v| v.as_u64()),
            art.and_then(|a| a.get("sha256")).and_then(|v| v.as_str()),
        ) {
            (Some(b), Some(h)) => (b, h.to_owned()),
            _ => match fs::read(&path) {
                Ok(raw) => (raw.len() as u64, format!("{:x}", Sha256::digest(&raw))),
                Err(_) => (0, String::new()),
            },
        };

        chunks.push(JsonChunkInfo {
            name: name.clone(),
            role,
            path,
            source_map,
            dts,
            sha256,
            bytes,
        });
    }
    chunks
}

fn append_ext(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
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

/// Rewrite the top-level `"file"` field in a source map JSON document to `new_js_file`.
pub fn rewrite_source_map_file(map_json: &str, new_js_file: &str) -> Result<String> {
    let mut value: serde_json::Value = serde_json::from_str(map_json)
        .map_err(|err| MiresError::Build(format!("failed to parse source map JSON: {err}")))?;
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "file".to_owned(),
            serde_json::Value::String(new_js_file.to_owned()),
        );
    }
    serde_json::to_string(&value).map_err(|err| {
        MiresError::Build(format!(
            "failed to serialize updated source map JSON: {err}"
        ))
    })
}

fn target_rustflags_env_name(target_name: &str) -> String {
    let upper: String = target_name
        .chars()
        .map(|c| match c {
            '-' | '.' => '_',
            other => other.to_ascii_uppercase(),
        })
        .collect();
    format!("CARGO_TARGET_{upper}_RUSTFLAGS")
}

fn fingerprint(parts: &[&str]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part.as_bytes());
        hasher.update([0u8]);
    }
    let hex = format!("{:x}", hasher.finalize());
    hex[..16].to_owned()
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
    println!(
        "Built `{}` ({}, {} runtime, profile={}) in {elapsed_secs:.2}s:",
        ctx.package.name, ctx.config.format, ctx.config.runtime, ctx.config.profile
    );
    let max_width = emitted
        .iter()
        .map(|f| f.path.display().to_string().len())
        .max()
        .unwrap_or(0);
    for file in emitted {
        let display = file.path.display().to_string();
        println!("  {display:<max_width$}  {:>9}", format_size(file.bytes));
    }
    if verbose && !external_imports.is_empty() {
        println!("External imports: {}", external_imports.join(", "));
    }
}

/// Format a byte count cleanly in KB (always readable at a glance).
pub fn format_size(bytes: u64) -> String {
    let kb = bytes as f64 / 1024.0;
    format!("{kb:.2} KB")
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let raw =
            r#"{"version":3,"file":"my_crate.wasm","sources":["src/lib.rs"],"mappings":"AAAA"}"#;
        let updated = rewrite_source_map_file(raw, "my_crate.mjs").unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&updated).unwrap();
        assert_eq!(parsed["version"], 3);
        assert_eq!(parsed["file"], "my_crate.mjs");
        assert_eq!(parsed["sources"], serde_json::json!(["src/lib.rs"]));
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
                edition: "2021".to_owned(),
                manifest_path: PathBuf::from("/ws/demo/Cargo.toml"),
                manifest_dir: PathBuf::from("/ws/demo"),
            },
            target: SelectedTarget::Lib {
                name: "demo".to_owned(),
            },
            config: ResolvedConfig {
                profile: crate::cli::Profile::Dev,
                cargo_release: false,
                debug_names: false,
                format: OutputFormat::Esm,
                runtime: RuntimeMode::Inline,
                dts: true,
                source_map: true,
                npm: false,
                npm_config: metadata::ResolvedNpmConfig::default(),
                panic: PanicMode::Unwind,
                panic_fmt: crate::cli::PanicFmt::Full,
                out_dir,
                shim_module: "./shim.mjs".to_owned(),
                chunks: Vec::new(),
                shared_chunk: None,
                discover_chunks: DiscoverChunks::Auto,
                cfgs: Vec::new(),
                reexport: Vec::new(),
                message_format: MessageFormat::Human,
            },
        }
    }

    #[test]
    fn build_link_args_emits_discover_chunks_roles_shared_and_shim_module() {
        let mut ctx = sample_context(PathBuf::from("/ws/dist"));
        ctx.config.runtime = RuntimeMode::External;
        ctx.config.shim_module = "topcoat-dom".to_owned();
        ctx.config.discover_chunks = DiscoverChunks::On;
        ctx.config.shared_chunk = Some("common".to_owned());
        ctx.config.chunks = vec![
            metadata::ChunkRequest {
                name: "app".to_owned(),
                entry: "boot".to_owned(),
                role: Some("main".to_owned()),
            },
            metadata::ChunkRequest {
                name: "counter".to_owned(),
                entry: "__island_counter".to_owned(),
                role: Some("island".to_owned()),
            },
        ];

        let args = build_link_args(&ctx);
        assert!(args.contains(&"js-discover-chunks=on".to_owned()));
        assert!(args.contains(&"js-shim-module=topcoat-dom".to_owned()));
        assert!(args.contains(&"js-chunk=app:boot".to_owned()));
        assert!(args.contains(&"js-chunk-role=app:main".to_owned()));
        assert!(args.contains(&"js-chunk=counter:__island_counter".to_owned()));
        assert!(args.contains(&"js-chunk-role=counter:island".to_owned()));
        assert!(args.contains(&"js-chunk-shared=common".to_owned()));
    }

    #[test]
    fn build_link_args_emits_debug_names_only_on_release_builds() {
        let mut ctx = sample_context(PathBuf::from("/ws/dist"));
        ctx.config.debug_names = true;
        ctx.config.profile = crate::cli::Profile::Dev;
        assert!(!build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));

        ctx.config.profile = crate::cli::Profile::ReleaseSpeed;
        ctx.config.debug_names = false;
        assert!(!build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));

        ctx.config.debug_names = true;
        assert!(build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));

        ctx.config.profile = crate::cli::Profile::ReleaseSize;
        assert!(build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));
    }

    #[test]
    fn build_link_args_emits_boundary_checks_by_profile_and_reexport_crates() {
        let mut ctx = sample_context(PathBuf::from("/ws/dist"));
        ctx.config.profile = crate::cli::Profile::Dev;
        ctx.config.reexport = vec!["shared_models".to_owned(), "ui_kit".to_owned()];

        let dev_args = build_link_args(&ctx);
        assert!(dev_args.contains(&"js-boundary-checks=on".to_owned()));
        assert!(!dev_args.contains(&"js-boundary-checks=off".to_owned()));
        assert!(dev_args.contains(&"js-reexport-crate=shared_models".to_owned()));
        assert!(dev_args.contains(&"js-reexport-crate=ui_kit".to_owned()));

        ctx.config.profile = crate::cli::Profile::ReleaseSpeed;
        let speed_args = build_link_args(&ctx);
        assert!(speed_args.contains(&"js-boundary-checks=off".to_owned()));
        assert!(!speed_args.contains(&"js-boundary-checks=on".to_owned()));

        ctx.config.profile = crate::cli::Profile::ReleaseSize;
        let size_args = build_link_args(&ctx);
        assert!(size_args.contains(&"js-boundary-checks=off".to_owned()));
        assert!(!size_args.contains(&"js-boundary-checks=on".to_owned()));
    }

    #[test]
    fn target_rustflags_includes_custom_cfgs_and_check_cfgs() {
        let flags = build_target_rustflags(
            Some("-C opt-level=2"),
            Some("deadbeef"),
            &["topcoat_client".to_owned(), "mode=\"csr\"".to_owned()],
        );
        assert!(flags.starts_with("-C opt-level=2 "));
        assert!(flags.contains("--cfg mires --check-cfg=cfg(mires)"));
        assert!(flags.contains("--cfg mires_build_fp=\"deadbeef\""));
        assert!(flags.contains("--cfg topcoat_client --check-cfg=cfg(topcoat_client)"));
        assert!(flags.contains("--cfg mode=\"csr\" --check-cfg=cfg(mode,values(any()))"));
    }

    #[test]
    fn getrandom_backend_default_injection_and_opt_outs() {
        // Default injects `getrandom_backend="custom"`.
        let default_cfgs = effective_cfgs(&[], None, None);
        assert_eq!(default_cfgs, vec![DEFAULT_GETRANDOM_BACKEND_CFG.to_owned()]);
        let default_flags = build_target_rustflags(None, None, &default_cfgs);
        assert!(default_flags.contains("--cfg getrandom_backend=\"custom\""));
        assert!(default_flags.contains("--check-cfg=cfg(getrandom_backend,values(any()))"));

        // Opt-out via CLI / metadata `--cfg getrandom_backend="unsupported"`.
        let cli_opt_out = effective_cfgs(
            &["getrandom_backend=\"unsupported\"".to_owned()],
            None,
            None,
        );
        assert_eq!(
            cli_opt_out,
            vec!["getrandom_backend=\"unsupported\"".to_owned()]
        );
        assert!(!cli_opt_out.contains(&DEFAULT_GETRANDOM_BACKEND_CFG.to_owned()));

        // Opt-out via global `RUSTFLAGS` (various quote and `=` forms).
        for rustflags in [
            "--cfg getrandom_backend=\"unsupported\"",
            "--cfg=getrandom_backend=\"wasm_js\"",
            "--cfg 'getrandom_backend=\"unsupported\"'",
            "-C opt-level=2 --cfg \"getrandom_backend=\\\"custom\\\"\"",
        ] {
            let cfgs = effective_cfgs(&["client".to_owned()], None, Some(rustflags));
            assert_eq!(cfgs, vec!["client".to_owned()], "RUSTFLAGS={rustflags}");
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
        assert_eq!(check_only, vec![DEFAULT_GETRANDOM_BACKEND_CFG.to_owned()]);
    }

    #[test]
    fn bare_external_shim_specifier_skips_local_shim_emission() {
        let mut ctx = sample_context(PathBuf::from("/ws/dist"));
        ctx.config.runtime = RuntimeMode::External;
        ctx.config.shim_module = "./runtime.mjs".to_owned();
        assert_eq!(
            external_shim_relative_path(&ctx.config).as_deref(),
            Some("runtime.mjs")
        );

        ctx.config.shim_module = "topcoat-dom".to_owned();
        assert_eq!(external_shim_relative_path(&ctx.config), None);

        ctx.config.format = OutputFormat::Script;
        ctx.config.shim_module = "solid-js/web".to_owned();
        assert_eq!(external_shim_relative_path(&ctx.config), None);
    }

    #[test]
    fn external_shim_relative_path_validates_local_specifiers() {
        let mut ctx = sample_context(PathBuf::from("/ws/dist"));
        ctx.config.runtime = RuntimeMode::External;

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
            ctx.config.shim_module = specifier.to_owned();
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

        let island_sha = format!("{:x}", Sha256::digest(island_bytes));
        let shared_sha = format!("{:x}", Sha256::digest(shared_bytes));
        let manifest_json = serde_json::json!({
            "schema": 2,
            "entries": {
                "demo": { "role": "main", "program": "demo-1234", "roots": {} },
                "counter": { "role": "island", "program": "counter.js", "roots": {} },
                "shared": { "role": "shared", "program": "shared.js", "roots": {} }
            },
            "artifacts": {
                "demo-1234": { "kind": "program", "bytes": primary_js.len(), "sha256": "0".repeat(64) },
                "demo-1234.map": { "kind": "source-map", "bytes": 10, "sha256": "0".repeat(64) },
                "demo-1234.d.ts": { "kind": "declarations", "bytes": 10, "sha256": "0".repeat(64) },
                "counter.js": {
                    "kind": "program",
                    "bytes": island_bytes.len(),
                    "sha256": island_sha,
                    "source_map": "counter.js.map",
                    "declarations": "counter.d.ts"
                },
                "counter.js.map": { "kind": "source-map", "bytes": 13, "sha256": "0".repeat(64) },
                "counter.d.ts": { "kind": "declarations", "bytes": 41, "sha256": "0".repeat(64) },
                "shared.js": {
                    "kind": "program",
                    "bytes": shared_bytes.len(),
                    "sha256": shared_sha
                }
            }
        });
        fs::write(
            deps.join("demo-1234.artifacts.json"),
            serde_json::to_vec_pretty(&manifest_json).unwrap(),
        )
        .unwrap();

        // No explicit chunks configured; runtime is External with bare specifier (`topcoat-dom`).
        let mut ctx = sample_context(out_dir.clone());
        ctx.config.runtime = RuntimeMode::External;
        ctx.config.shim_module = "topcoat-dom".to_owned();
        let toolchain = ToolchainInfo {
            channel: "nightly".to_owned(),
            dylib_path: PathBuf::new(),
            dylib_sha256: String::new(),
            jsc_link_path: PathBuf::from("/nonexistent/jsc-link"),
            jsc_link_sha256: String::new(),
            sysroot_dir: PathBuf::new(),
            target_arg: "mires32-unwind".to_owned(),
            target_name: "mires32-unwind".to_owned(),
            is_json_target: false,
        };

        let published =
            publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
        assert_eq!(published.program, out_dir.join("demo.mjs"));
        assert_eq!(published.source_map, Some(out_dir.join("demo.mjs.map")));
        assert_eq!(published.dts, Some(out_dir.join("demo.d.mts")));
        assert_eq!(published.runtime_file, None);
        assert_eq!(
            published.manifest_path,
            Some(out_dir.join("demo.artifacts.json"))
        );
        assert!(out_dir.join("demo.artifacts.json").is_file());
        assert!(out_dir.join("counter.js").is_file());
        assert!(out_dir.join("counter.js.map").is_file());
        assert!(out_dir.join("counter.d.ts").is_file());
        assert!(out_dir.join("shared.js").is_file());

        assert_eq!(
            published.chunks,
            vec![
                JsonChunkInfo {
                    name: "counter".to_owned(),
                    role: "island".to_owned(),
                    path: out_dir.join("counter.js"),
                    source_map: Some(out_dir.join("counter.js.map")),
                    dts: Some(out_dir.join("counter.d.ts")),
                    sha256: island_sha,
                    bytes: island_bytes.len() as u64,
                },
                JsonChunkInfo {
                    name: "shared".to_owned(),
                    role: "shared".to_owned(),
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

    fn sample_toolchain(dylib_sha: &str, jsc_link_sha: &str) -> ToolchainInfo {
        ToolchainInfo {
            channel: "nightly".to_owned(),
            dylib_path: PathBuf::from("/mires/target/release/librustc_codegen_mires.dylib"),
            dylib_sha256: dylib_sha.to_owned(),
            jsc_link_path: PathBuf::from("/mires/target/release/jsc-link"),
            jsc_link_sha256: jsc_link_sha.to_owned(),
            sysroot_dir: PathBuf::from("/mires/build/sysroots/abc"),
            target_arg: "mires32-unwind".to_owned(),
            target_name: "mires32-unwind".to_owned(),
            is_json_target: true,
        }
    }

    #[test]
    fn link_fp_invalidates_on_jsc_link_hash_without_changing_build_fp() {
        let tc1 = sample_toolchain("dylib-hash-1", "jsc-link-hash-1");
        let tc2 = sample_toolchain("dylib-hash-1", "jsc-link-hash-2");
        let emit_args = vec!["js-profile=dev".to_owned()];
        let link_args = vec![
            "js-modules=esm".to_owned(),
            "js-runtime=external".to_owned(),
            "js-shim-module=./shim.mjs".to_owned(),
        ];
        let cfgs = vec!["client".to_owned()];

        let build1 = compute_build_fp(&tc1, PanicMode::Unwind, &emit_args, &cfgs);
        let build2 = compute_build_fp(&tc2, PanicMode::Unwind, &emit_args, &cfgs);
        assert_eq!(
            build1, build2,
            "changing only jsc-link must preserve build_fp so Cargo keeps dep rlibs cached"
        );

        let link1 = compute_link_fp(&tc1, &link_args, &[]);
        let link2 = compute_link_fp(&tc2, &link_args, &[]);
        assert_ne!(
            link1, link2,
            "changing jsc-link (or embedded runtime/shim.js) must invalidate link_fp"
        );
    }

    #[test]
    fn link_fp_invalidates_on_link_env_overrides_without_changing_build_fp() {
        let tc = sample_toolchain("dylib-hash-1", "jsc-link-hash-1");
        let emit_args = vec!["js-profile=release-speed".to_owned()];
        let link_args = vec!["js-modules=esm".to_owned(), "js-runtime=inline".to_owned()];

        let base_build = compute_build_fp(&tc, PanicMode::Unwind, &emit_args, &[]);
        let base_link = compute_link_fp(&tc, &link_args, &[]);

        let fat_str_env = vec![("JSC_STR_PROVENANCE".to_owned(), "fat".to_owned())];
        let off_str_env = vec![("JSC_STR_PROVENANCE".to_owned(), "off".to_owned())];
        let witness_env = vec![("RCGJS_WITNESS_CHECK".to_owned(), "1".to_owned())];
        let passes_env = vec![("RCGJS_JIR_PASSES".to_owned(), "constprop,dce".to_owned())];
        let disable_loop_env = vec![("JSC_DISABLE_PASSES".to_owned(), "loop_opt".to_owned())];
        let disable_fn_env = vec![("JSC_DISABLE_PASSES".to_owned(), "fn_opt".to_owned())];

        assert!(
            LINK_ENV_VARS.contains(&"JSC_DISABLE_PASSES"),
            "JSC_DISABLE_PASSES must be tracked in LINK_ENV_VARS"
        );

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
            compute_build_fp(&tc, PanicMode::Unwind, &emit_args, &[])
        );
    }

    #[test]
    fn build_fp_invalidates_on_dylib_sysroot_panic_emit_and_cfgs() {
        let tc = sample_toolchain("dylib-1", "jsc-link-1");
        let emit = vec!["js-profile=dev".to_owned()];
        let base = compute_build_fp(&tc, PanicMode::Unwind, &emit, &[]);

        let tc_dylib = sample_toolchain("dylib-2", "jsc-link-1");
        assert_ne!(
            base,
            compute_build_fp(&tc_dylib, PanicMode::Unwind, &emit, &[])
        );

        let mut tc_sysroot = tc.clone();
        tc_sysroot.sysroot_dir = PathBuf::from("/mires/build/sysroots/xyz");
        assert_ne!(
            base,
            compute_build_fp(&tc_sysroot, PanicMode::Unwind, &emit, &[])
        );

        assert_ne!(base, compute_build_fp(&tc, PanicMode::Abort, &emit, &[]));
        assert_ne!(
            base,
            compute_build_fp(
                &tc,
                PanicMode::Unwind,
                &["js-profile=release-speed".to_owned()],
                &[],
            )
        );
        assert_ne!(
            base,
            compute_build_fp(&tc, PanicMode::Unwind, &emit, &["custom_cfg".to_owned()])
        );
    }

    #[test]
    fn extracts_sorted_deduplicated_external_imports_from_artifact_manifest() {
        let manifest = serde_json::json!({
            "schema": 2,
            "artifacts": {
                "demo.mjs": {
                    "kind": "program",
                    "imports": {
                        "./shim.mjs": null,
                        "./shared.mjs": "shared.mjs",
                        "react": null,
                        "node:crypto": null,
                        "@scope/ui/button": null
                    }
                },
                "counter.mjs": {
                    "kind": "program",
                    "imports": {
                        "./shim.mjs": "shim.mjs",
                        "./shared.mjs": "shared.mjs",
                        "react": null,
                        "chart.js": null,
                        "topcoat-dom": null
                    }
                },
                "demo.mjs.map": {
                    "kind": "source-map",
                    "imports": {}
                },
                "demo.d.mts": {
                    "kind": "declarations"
                }
            }
        });

        assert_eq!(
            extract_external_imports(&manifest),
            vec![
                "@scope/ui/button".to_owned(),
                "chart.js".to_owned(),
                "node:crypto".to_owned(),
                "react".to_owned(),
                "topcoat-dom".to_owned(),
            ]
        );
    }

    #[test]
    fn extract_external_imports_returns_empty_without_external_entries() {
        assert!(extract_external_imports(&serde_json::json!({})).is_empty());
        let local_only = serde_json::json!({
            "artifacts": {
                "app.mjs": {
                    "imports": {
                        "./shim.mjs": null,
                        "./chunk.mjs": "chunk.mjs"
                    }
                }
            }
        });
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

        let manifest_json = serde_json::json!({
            "schema": 2,
            "entries": {
                "demo": { "role": "main", "program": "demo-5678", "roots": {} }
            },
            "artifacts": {
                "demo-5678": {
                    "kind": "program",
                    "bytes": primary_js.len(),
                    "sha256": "0".repeat(64),
                    "imports": {
                        "./shim.mjs": null,
                        "chart.js": null,
                        "@org/runtime": null
                    }
                }
            }
        });
        fs::write(
            deps.join("demo-5678.artifacts.json"),
            serde_json::to_vec_pretty(&manifest_json).unwrap(),
        )
        .unwrap();

        let mut ctx = sample_context(out_dir);
        ctx.config.source_map = false;
        ctx.config.dts = false;
        ctx.config.npm = true;
        ctx.config.npm_config = metadata::ResolvedNpmConfig {
            name: Some("@org/demo".to_owned()),
            dependencies: std::collections::BTreeMap::from([(
                "chart.js".to_owned(),
                "^4.4.0".to_owned(),
            )]),
            peer_dependencies: std::collections::BTreeMap::from([(
                "@org/runtime".to_owned(),
                "^1.0.0".to_owned(),
            )]),
            side_effects: Some(false),
            keywords: vec!["mires".to_owned()],
            repository: Some("https://github.com/org/demo".to_owned()),
        };

        let toolchain = sample_toolchain("dylib-1", "jsc-link-1");
        let published =
            publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();

        assert_eq!(
            published.external_imports,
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
            schema: 1,
            package: ctx.package.name,
            profile: ctx.config.profile.as_str().to_owned(),
            format: ctx.config.format.as_str().to_owned(),
            runtime: ctx.config.runtime.as_str().to_owned(),
            out_dir: ctx.config.out_dir,
            program: published.program,
            source_map: published.source_map,
            dts: published.dts,
            runtime_file: published.runtime_file,
            package_json: published.package_json,
            manifest_path: published.manifest_path,
            manifest: published.manifest,
            chunks: published.chunks,
            external_imports: published.external_imports,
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

        let manifest_json = serde_json::json!({
            "schema": 2,
            "entries": {
                "demo": { "role": "main", "program": "demo-9999", "roots": {} },
                "btn": { "role": "island", "program": "btn.mjs", "roots": {} }
            },
            "artifacts": {
                "demo-9999": {
                    "kind": "program",
                    "bytes": primary_js.len(),
                    "sha256": "0".repeat(64),
                    "imports": {
                        "./helper.js": null,
                        "./sub/util.mjs": null,
                        "./missing.js": null,
                        "./../escape.js": null,
                        "../escape.js": null,
                        "./sub/../escape.js": null,
                        "./a\\b.js": null,
                        "./demo.mjs": null,
                        "./btn.mjs": "btn.mjs",
                        "react": null
                    }
                },
                "btn.mjs": {
                    "kind": "program",
                    "bytes": chunk_js.len(),
                    "sha256": format!("{:x}", Sha256::digest(chunk_js)),
                    "imports": {
                        "./helper.js": null
                    }
                }
            }
        });
        fs::write(
            deps.join("demo-9999.artifacts.json"),
            serde_json::to_vec_pretty(&manifest_json).unwrap(),
        )
        .unwrap();

        let mut ctx = sample_context(out_dir.clone());
        ctx.package.manifest_dir = crate_dir.clone();
        ctx.config.source_map = false;
        ctx.config.dts = false;
        let toolchain = sample_toolchain("dylib-1", "jsc-link-1");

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
        assert_eq!(published.external_imports, vec!["react".to_owned()]);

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
}
