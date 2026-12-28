//! Cargo metadata invocation, package/target selection, and CLI/metadata config merging.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;

use crate::cli::{
    BuildCliOptions, BuildOverrides, CargoSelection, CfgSpec, CheckCliOptions, ChunkSpec,
    DiscoverChunks, EcmaTarget, MessageFormat, OutputFormat, PanicFmt, PanicMode, ProfileSelection,
    RuntimeDelivery, RuntimeMode, SharedCompileOptions, TargetSelection,
};
use crate::error::{command_failed, io_err, MiresError, Result};

use super::cache::{load_or_run_cargo_metadata, MetadataCacheRequest};
use super::config::{
    parse_mires_metadata, BindgenMetadata, BuildMode, CheckContext, ChunkPlan, MiresMetadata,
    NpmMetadata, PackageContext, PackageInfo, ResolvedBuildConfig, ResolvedCheckConfig,
    ResolvedNpmConfig, SelectedTarget,
};
use super::deps::{
    collect_dep_files_from_metadata_json, collect_local_package_paths, collect_workspace_root_files,
};
use super::js_root::resolve_metadata_js_dir;

#[derive(Debug, Deserialize)]
struct CargoMetadata {
    packages: Vec<CargoPackage>,
    #[serde(default)]
    workspace_members: Vec<String>,
    #[serde(default)]
    workspace_default_members: Vec<String>,
    target_directory: PathBuf,
    workspace_root: PathBuf,
}

#[derive(Debug, Deserialize)]
struct CargoPackage {
    id: String,
    name: String,
    version: String,
    #[serde(default)]
    source: Option<String>,
    description: Option<String>,
    license: Option<String>,
    #[serde(default)]
    repository: Option<String>,
    #[serde(default)]
    homepage: Option<String>,
    #[serde(default)]
    keywords: Vec<String>,
    #[serde(default)]
    readme: Option<String>,
    edition: String,
    manifest_path: PathBuf,
    targets: Vec<CargoTarget>,
    #[serde(default)]
    metadata: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct CargoTarget {
    name: String,
    kind: Vec<String>,
    crate_types: Vec<String>,
}

fn invoke_cargo_metadata_raw(manifest_path: Option<&Path>, flags: &[String]) -> Result<Vec<u8>> {
    let mut cmd = Command::new("cargo");
    cmd.args(["metadata", "--format-version=1"]);
    cmd.args(flags);
    if let Some(manifest_path) = manifest_path {
        cmd.arg("--manifest-path").arg(manifest_path);
    }
    let output = cmd
        .output()
        .map_err(|err| io_err("failed to run `cargo metadata`", err))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(command_failed(
            "cargo metadata",
            if stderr.is_empty() {
                format!("exited with {}", output.status)
            } else {
                stderr
            },
        ));
    }
    Ok(output.stdout)
}

fn run_cached_no_deps_metadata(
    manifest_path: Option<&Path>,
    target_dir_override: Option<&Path>,
    allow_create_target_dir: bool,
) -> Result<Vec<u8>> {
    let flags = ["--no-deps".to_owned()];
    load_or_run_cargo_metadata(
        &MetadataCacheRequest {
            manifest_path,
            target_dir_override,
            flags: &flags,
            need_dep_graph: false,
            allow_create_target_dir,
        },
        || invoke_cargo_metadata_raw(manifest_path, &flags),
    )
}

pub(super) fn run_cargo_metadata(cargo: &CargoSelection, need_dep_graph: bool) -> Result<Vec<u8>> {
    let mut flags = Vec::new();
    if !need_dep_graph {
        flags.push("--no-deps".to_owned());
    } else {
        if cargo.no_default_features {
            flags.push("--no-default-features".to_owned());
        }
        if cargo.all_features {
            flags.push("--all-features".to_owned());
        }
        for feat in &cargo.features {
            flags.push("--features".to_owned());
            flags.push(feat.clone());
        }
    }
    load_or_run_cargo_metadata(
        &MetadataCacheRequest {
            manifest_path: cargo.manifest_path.as_deref(),
            target_dir_override: cargo.target_dir.as_deref(),
            flags: &flags,
            need_dep_graph,
            allow_create_target_dir: true,
        },
        || invoke_cargo_metadata_raw(cargo.manifest_path.as_deref(), &flags),
    )
}

/// Run `cargo metadata --format-version=1 --no-deps` and resolve package + check settings.
pub fn load_check_context(opts: &CheckCliOptions) -> Result<CheckContext> {
    let stdout = run_cargo_metadata(&opts.cargo, false)?;
    let cwd = std::env::current_dir().ok();
    parse_check_metadata_json(&stdout, opts, cwd.as_deref())
}

/// Run `cargo metadata --format-version=1` and resolve package + build settings.
///
/// When `--message-format=json` is active, fetches the full dependency graph in a single
/// invocation so `PackageContext::dep_files` is populated without a duplicate `cargo metadata` run.
pub fn load_package_context(opts: &BuildCliOptions) -> Result<PackageContext> {
    let need_dep_graph = opts.emit.message_format == Some(MessageFormat::Json);
    let stdout = run_cargo_metadata(&opts.cargo, need_dep_graph)?;
    let cwd = std::env::current_dir().ok();
    parse_metadata_json(&stdout, opts, cwd.as_deref(), need_dep_graph)
}

/// Load `[package.metadata.mires.bindgen]` entries, the package's `manifest_dir`, and its
/// resolved `[package.metadata.mires].js-dir` for `cargo mires bindgen`.
pub fn load_bindgen_metadata(
    manifest_path: Option<&Path>,
    package: Option<&str>,
) -> Result<BindgenMetadata> {
    let stdout = run_cached_no_deps_metadata(manifest_path, None, false)?;
    let meta: CargoMetadata = serde_json::from_slice(&stdout).map_err(|err| {
        MiresError::Config(format!("failed to parse `cargo metadata` JSON: {err}"))
    })?;
    let cwd = std::env::current_dir().ok();
    let pkg = select_package(&meta, package, manifest_path, cwd.as_deref())?;
    let mires_meta = MiresMetadata::parse_validated(&pkg.metadata)?;
    let manifest_dir = pkg
        .manifest_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let js_dir = mires_meta
        .js_dir
        .as_deref()
        .map(|raw| resolve_metadata_js_dir(&manifest_dir, raw));
    Ok(BindgenMetadata {
        manifest_dir,
        js_dir,
        entries: mires_meta.bindgen,
    })
}

/// Optional bindgen metadata lookup used by single-shot `cargo mires bindgen` and `doctor` when
/// invoked inside or near a Rust crate.
///
/// Returns `Ok(None)` when no Cargo package is selectable, while propagating `Err(...)` if the
/// selected package contains invalid `[package.metadata.mires]` fields.
pub fn try_load_bindgen_metadata(
    manifest_path: Option<&Path>,
    package: Option<&str>,
    cwd: Option<&Path>,
) -> Result<Option<BindgenMetadata>> {
    let mut cmd = Command::new("cargo");
    cmd.args(["metadata", "--format-version=1", "--no-deps"]);
    if let Some(path) = manifest_path {
        cmd.arg("--manifest-path").arg(path);
    }
    if let Some(dir) = cwd {
        if dir.is_dir() {
            cmd.current_dir(dir);
        }
    }
    let Ok(output) = cmd.output() else {
        return Ok(None);
    };
    if !output.status.success() {
        return Ok(None);
    }
    let Ok(meta) = serde_json::from_slice::<CargoMetadata>(&output.stdout) else {
        return Ok(None);
    };
    let effective_cwd = cwd
        .map(Path::to_path_buf)
        .or_else(|| std::env::current_dir().ok());
    let Ok(pkg) = select_package(&meta, package, manifest_path, effective_cwd.as_deref()) else {
        return Ok(None);
    };
    let mires_meta = MiresMetadata::parse_validated(&pkg.metadata)?;
    let manifest_dir = pkg
        .manifest_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let js_dir = mires_meta
        .js_dir
        .as_deref()
        .map(|raw| resolve_metadata_js_dir(&manifest_dir, raw));
    Ok(Some(BindgenMetadata {
        manifest_dir,
        js_dir,
        entries: mires_meta.bindgen,
    }))
}

fn workspace_metadata(manifest_path: Option<&Path>) -> Option<CargoMetadata> {
    let stdout = run_cached_no_deps_metadata(manifest_path, None, false).ok()?;
    serde_json::from_slice(&stdout).ok()
}

/// Resolve the Cargo workspace `target_directory` using the cached `--no-deps` metadata path.
pub fn try_load_target_directory(manifest_path: Option<&Path>) -> Option<PathBuf> {
    workspace_metadata(manifest_path).map(|meta| meta.target_directory)
}

pub fn workspace_member_dirs(manifest_path: &Path) -> Vec<PathBuf> {
    let Some(meta) = workspace_metadata(Some(manifest_path)) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = meta
        .packages
        .iter()
        .filter_map(|p| p.manifest_path.parent())
        .map(|dir| {
            dir.strip_prefix(&meta.workspace_root)
                .unwrap_or(dir)
                .to_path_buf()
        })
        .collect();
    dirs.sort();
    dirs.dedup();
    dirs
}

/// Load validated `[package.metadata.mires]` for every workspace member (used by
/// `cargo mires test --workspace` so member metadata such as `cfgs` / `panic-fmt` is respected).
pub fn try_load_workspace_member_metadata(
    manifest_path: Option<&Path>,
) -> Result<Vec<(String, MiresMetadata)>> {
    let Some(meta) = workspace_metadata(manifest_path) else {
        return Ok(Vec::new());
    };
    let member_ids: BTreeSet<&str> = meta.workspace_members.iter().map(String::as_str).collect();
    let mut out = Vec::new();
    for pkg in &meta.packages {
        if !member_ids.is_empty() && !member_ids.contains(pkg.id.as_str()) {
            continue;
        }
        let parsed = MiresMetadata::parse_validated(&pkg.metadata)?;
        out.push((pkg.name.clone(), parsed));
    }
    Ok(out)
}

/// Optional metadata lookup used by `cargo mires sysroot` and `cargo mires test` when invoked
/// inside a crate.
///
/// Returns `Ok(None)` when invoked outside a Cargo workspace or when no single package is
/// selectable, while propagating `Err(...)` if the selected package contains invalid
/// `[package.metadata.mires]` fields.
pub fn try_load_sysroot_metadata(
    manifest_path: Option<&Path>,
    package: Option<&str>,
) -> Result<Option<MiresMetadata>> {
    let Some(meta) = workspace_metadata(manifest_path) else {
        return Ok(None);
    };
    let cwd = std::env::current_dir().ok();
    let Ok(pkg) = select_package(&meta, package, manifest_path, cwd.as_deref()) else {
        return Ok(None);
    };
    MiresMetadata::parse_validated(&pkg.metadata).map(Some)
}

struct SelectedPackageMeta {
    workspace_root: PathBuf,
    target_directory: PathBuf,
    package: PackageInfo,
    target: SelectedTarget,
    mires_meta: MiresMetadata,
    workspace_package_dirs: Vec<PathBuf>,
}

fn parse_selected_package(
    bytes: &[u8],
    cargo: &CargoSelection,
    cwd: Option<&Path>,
) -> Result<SelectedPackageMeta> {
    let meta: CargoMetadata = serde_json::from_slice(bytes).map_err(|err| {
        MiresError::Config(format!("failed to parse `cargo metadata` JSON: {err}"))
    })?;

    let pkg = select_package(
        &meta,
        cargo.package.as_deref(),
        cargo.manifest_path.as_deref(),
        cwd,
    )?;

    let target = select_target(pkg, &cargo.target_selection)?;
    let mires_meta = parse_mires_metadata(&pkg.metadata)?;

    let manifest_dir = pkg
        .manifest_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    let effective_target_dir = cargo
        .target_dir
        .clone()
        .unwrap_or_else(|| meta.target_directory.clone());

    let has_build_script = pkg
        .targets
        .iter()
        .any(|t| t.kind.iter().any(|k| k == "custom-build"))
        || manifest_dir.join("build.rs").is_file();

    let package = PackageInfo {
        id: pkg.id.clone(),
        name: pkg.name.clone(),
        version: pkg.version.clone(),
        description: pkg.description.clone(),
        license: pkg.license.clone(),
        repository: pkg.repository.clone(),
        homepage: pkg.homepage.clone(),
        keywords: pkg.keywords.clone(),
        readme: pkg.readme.clone(),
        edition: pkg.edition.clone(),
        manifest_path: pkg.manifest_path.clone(),
        manifest_dir,
        has_build_script,
    };

    let mut workspace_package_dirs: Vec<PathBuf> = meta
        .packages
        .iter()
        .filter(|p| p.source.is_none())
        .filter_map(|p| p.manifest_path.parent().map(Path::to_path_buf))
        .collect();
    workspace_package_dirs.sort();
    workspace_package_dirs.dedup();

    Ok(SelectedPackageMeta {
        workspace_root: meta.workspace_root,
        target_directory: effective_target_dir,
        package,
        target,
        mires_meta,
        workspace_package_dirs,
    })
}

pub(super) fn parse_check_metadata_json(
    bytes: &[u8],
    opts: &CheckCliOptions,
    cwd: Option<&Path>,
) -> Result<CheckContext> {
    let selected = parse_selected_package(bytes, &opts.cargo, cwd)?;
    let config = merge_check_config(&opts.compile, &selected.mires_meta);
    Ok(CheckContext {
        workspace_root: selected.workspace_root,
        target_directory: selected.target_directory,
        package: selected.package,
        target: selected.target,
        config,
    })
}

pub(super) fn parse_metadata_json(
    bytes: &[u8],
    opts: &BuildCliOptions,
    cwd: Option<&Path>,
    collect_deps: bool,
) -> Result<PackageContext> {
    let selected = parse_selected_package(bytes, &opts.cargo, cwd)?;
    let config = merge_build_config(
        &opts.compile,
        &opts.emit,
        &selected.mires_meta,
        &selected.package.manifest_dir,
        &selected.target_directory,
    )?;

    let dep_files = if collect_deps {
        collect_dep_files_from_metadata_json(bytes, &selected.package.id)
            .ok()
            .filter(|files| !files.is_empty())
            .unwrap_or_else(|| {
                let mut fallback = BTreeSet::new();
                collect_local_package_paths(&selected.package.manifest_path, &[], &mut fallback);
                collect_workspace_root_files(&selected.workspace_root, &mut fallback);
                fallback.into_iter().collect()
            })
    } else {
        Vec::new()
    };

    let js_dir = selected
        .mires_meta
        .js_dir
        .as_deref()
        .map(|raw| resolve_metadata_js_dir(&selected.package.manifest_dir, raw));

    Ok(PackageContext {
        workspace_root: selected.workspace_root,
        target_directory: selected.target_directory,
        package: selected.package,
        target: selected.target,
        config,
        js_dir,
        dep_files,
        workspace_package_dirs: selected.workspace_package_dirs,
    })
}

fn select_package<'a>(
    meta: &'a CargoMetadata,
    package_name: Option<&str>,
    manifest_path: Option<&Path>,
    cwd: Option<&Path>,
) -> Result<&'a CargoPackage> {
    if let Some(name) = package_name {
        return meta
            .packages
            .iter()
            .find(|pkg| pkg.name == name)
            .ok_or_else(|| {
                let names: Vec<&str> = meta.packages.iter().map(|p| p.name.as_str()).collect();
                MiresError::Config(format!(
                    "package `{name}` not found in workspace (available: {})",
                    names.join(", ")
                ))
            });
    }

    if let Some(manifest) = manifest_path {
        let wanted = canonical_or_owned(manifest);
        if let Some(pkg) = meta
            .packages
            .iter()
            .find(|pkg| canonical_or_owned(&pkg.manifest_path) == wanted)
        {
            return Ok(pkg);
        }
    }

    if let Some(cwd) = cwd {
        let cwd_norm = canonical_or_owned(cwd);
        let mut best: Option<(&CargoPackage, usize)> = None;
        for pkg in &meta.packages {
            let Some(dir) = pkg.manifest_path.parent() else {
                continue;
            };
            let dir_norm = canonical_or_owned(dir);
            if cwd_norm.starts_with(&dir_norm) {
                let depth = dir_norm.components().count();
                if best.is_none_or(|(_, best_depth)| depth > best_depth) {
                    best = Some((pkg, depth));
                }
            }
        }
        if let Some((pkg, _)) = best {
            return Ok(pkg);
        }
    }

    if meta.workspace_default_members.len() == 1 {
        let default_id = &meta.workspace_default_members[0];
        if let Some(pkg) = meta.packages.iter().find(|pkg| &pkg.id == default_id) {
            return Ok(pkg);
        }
    }

    if meta.packages.len() == 1 {
        return Ok(&meta.packages[0]);
    }

    let names: Vec<&str> = meta.packages.iter().map(|p| p.name.as_str()).collect();
    Err(MiresError::Config(format!(
        "workspace contains multiple packages; pass `-p <name>` (available: {})",
        names.join(", ")
    )))
}

fn select_target(pkg: &CargoPackage, selection: &TargetSelection) -> Result<SelectedTarget> {
    let lib_target = pkg.targets.iter().find(|t| is_lib_target(t));
    let bin_targets: Vec<&CargoTarget> = pkg.targets.iter().filter(|t| is_bin_target(t)).collect();

    match selection {
        TargetSelection::Lib => {
            let target = lib_target.ok_or_else(|| {
                MiresError::Config(format!("package `{}` has no library target", pkg.name))
            })?;
            Ok(SelectedTarget::Lib {
                name: target.name.clone(),
            })
        }
        TargetSelection::Bin(bin_name) => {
            let target = bin_targets
                .iter()
                .find(|t| t.name == *bin_name)
                .ok_or_else(|| {
                    MiresError::Config(format!(
                        "package `{}` has no binary target `{bin_name}`",
                        pkg.name
                    ))
                })?;
            Ok(SelectedTarget::Bin {
                name: target.name.clone(),
            })
        }
        TargetSelection::Auto => {
            if let Some(lib) = lib_target {
                if lib.crate_types.iter().any(|ct| ct == "cdylib") {
                    return Ok(SelectedTarget::Lib {
                        name: lib.name.clone(),
                    });
                }
            }
            if bin_targets.len() == 1 {
                return Ok(SelectedTarget::Bin {
                    name: bin_targets[0].name.clone(),
                });
            }
            if let Some(lib) = lib_target {
                if bin_targets.is_empty() {
                    return Ok(SelectedTarget::Lib {
                        name: lib.name.clone(),
                    });
                }
            }
            if bin_targets.len() > 1 {
                let names: Vec<&str> = bin_targets.iter().map(|b| b.name.as_str()).collect();
                return Err(MiresError::Config(format!(
                    "package `{}` has multiple binary targets ({}); pass `--bin <name>` or `--lib`",
                    pkg.name,
                    names.join(", ")
                )));
            }
            Err(MiresError::Config(format!(
                "package `{}` has no library or binary target",
                pkg.name
            )))
        }
    }
}

fn is_lib_target(target: &CargoTarget) -> bool {
    target
        .kind
        .iter()
        .any(|k| matches!(k.as_str(), "lib" | "rlib" | "cdylib" | "dylib"))
}

fn is_bin_target(target: &CargoTarget) -> bool {
    target.kind.iter().any(|k| k == "bin")
}

/// Merge shared compile/check CLI options, `[package.metadata.mires]`, and defaults with strict
/// precedence: CLI > metadata > defaults.
#[must_use]
pub fn merge_check_config(
    compile: &SharedCompileOptions,
    meta: &MiresMetadata,
) -> ResolvedCheckConfig {
    let (profile, cargo_release) =
        ProfileSelection::resolve_with_metadata(compile.profile, meta.profile);
    let panic = compile.panic.or(meta.panic).unwrap_or(PanicMode::Abort);
    let panic_fmt = compile
        .panic_fmt
        .or(meta.panic_fmt)
        .unwrap_or_else(|| PanicFmt::default_for_profile(profile));
    let cfgs = merge_cfgs(&meta.cfgs, &compile.cfgs);

    ResolvedCheckConfig {
        profile,
        cargo_release,
        panic,
        panic_fmt,
        cfgs,
    }
}

/// Merge layered CLI options (`SharedCompileOptions` + `BuildOverrides`),
/// `[package.metadata.mires]`, and defaults with strict precedence: CLI > metadata > defaults.
pub fn merge_build_config(
    compile: &SharedCompileOptions,
    emit: &BuildOverrides,
    meta: &MiresMetadata,
    manifest_dir: &Path,
    target_dir: &Path,
) -> Result<ResolvedBuildConfig> {
    let check = merge_check_config(compile, meta);
    let raw_chunks = collect_chunks(emit, meta);
    let reexport = collect_reexports(emit, meta);
    let has_explicit_chunks = !raw_chunks.is_empty();

    let format = emit.format.or(meta.format).unwrap_or(OutputFormat::Esm);
    let dev_esm = emit.dev_esm.or(meta.dev_esm).unwrap_or(false);
    let mode = BuildMode::resolve(
        check.profile,
        check.cargo_release,
        dev_esm,
        emit.debug_names,
    );
    let runtime_mode = emit
        .runtime
        .or(meta.runtime)
        .unwrap_or(if has_explicit_chunks {
            RuntimeMode::External
        } else {
            RuntimeMode::Inline
        });
    let runtime = RuntimeDelivery::resolve_esm(
        runtime_mode,
        emit.shim_module
            .clone()
            .or_else(|| meta.shim_module.clone()),
    );
    let dts = emit.dts.or(meta.dts).unwrap_or(true);
    let npm = resolve_npm_config(emit.npm, meta.npm.as_ref())?;
    let source_map = emit.source_map.or(meta.source_map).unwrap_or(true);
    let boundary_checks = emit
        .boundary_checks
        .or(meta.boundary_checks)
        .unwrap_or(true);
    let use_client = emit
        .use_client
        .or(meta.use_client)
        .or(emit.use_client_default)
        .unwrap_or(crate::cli::UseClientMode::Off);
    let discover_chunks = emit
        .discover_chunks
        .or(meta.discover_chunks)
        .unwrap_or(DiscoverChunks::Auto);
    let shared_chunk = emit
        .shared_chunk
        .clone()
        .or_else(|| meta.shared_chunk.clone());
    let chunks = ChunkPlan::resolve(raw_chunks, discover_chunks, shared_chunk);

    let ecma_target = emit
        .ecma_target
        .or(meta.ecma_target)
        .unwrap_or_else(|| EcmaTarget::default_for_profile(mode.profile()));

    let out_dir = if let Some(dir) = &emit.out_dir {
        dir.clone()
    } else if let Some(dir) = &meta.out_dir {
        let path = PathBuf::from(dir);
        if path.is_absolute() {
            path
        } else {
            manifest_dir.join(path)
        }
    } else {
        target_dir.join("mires")
    };

    Ok(ResolvedBuildConfig {
        mode,
        ecma_target,
        format,
        runtime,
        dts,
        source_map,
        boundary_checks,
        use_client,
        npm,
        panic: check.panic,
        panic_fmt: check.panic_fmt,
        out_dir,
        chunks,
        cfgs: check.cfgs,
        reexport,
        message_format: emit.message_format.unwrap_or(MessageFormat::Human),
    })
}

/// Merge full [`BuildCliOptions`], `[package.metadata.mires]`, and defaults.
#[cfg(test)]
pub fn merge_config(
    cli: &BuildCliOptions,
    meta: &MiresMetadata,
    manifest_dir: &Path,
    target_dir: &Path,
) -> Result<ResolvedBuildConfig> {
    merge_build_config(&cli.compile, &cli.emit, meta, manifest_dir, target_dir)
}

fn resolve_npm_config(
    cli_npm: Option<bool>,
    meta_npm: Option<&NpmMetadata>,
) -> Result<Option<ResolvedNpmConfig>> {
    let (meta_enabled, config) = match meta_npm {
        None => (None, ResolvedNpmConfig::default()),
        Some(NpmMetadata::Enabled(enabled)) => (Some(*enabled), ResolvedNpmConfig::default()),
        Some(NpmMetadata::Table(table)) => {
            if let Some(name) = &table.name {
                if name.trim().is_empty() {
                    return Err(MiresError::Config(
                        "invalid `[package.metadata.mires.npm].name`: value must not be empty"
                            .to_owned(),
                    ));
                }
            }
            (
                Some(table.enabled.unwrap_or(true)),
                ResolvedNpmConfig {
                    name: table.name.clone(),
                    dependencies: table.dependencies.clone(),
                    peer_dependencies: table.peer_dependencies.clone(),
                    infer_peer_dependencies: table.infer_peer_dependencies.unwrap_or(true),
                    side_effects: table.side_effects,
                    keywords: table.keywords.clone(),
                    repository: table.repository.clone(),
                    publish_config: table.publish_config.clone(),
                    bin: table.bin.clone(),
                    engines: table.engines.clone(),
                },
            )
        }
    };
    let enabled = cli_npm.or(meta_enabled).unwrap_or(false);
    Ok(enabled.then_some(config))
}

fn collect_chunks(emit: &BuildOverrides, meta: &MiresMetadata) -> Vec<ChunkSpec> {
    let mut chunks = meta.chunks.clone();
    for item in &emit.chunks {
        upsert_chunk(&mut chunks, item.clone());
    }
    chunks
}

pub(super) fn upsert_chunk(chunks: &mut Vec<ChunkSpec>, req: ChunkSpec) {
    if let Some(existing) = chunks.iter_mut().find(|c| c.name == req.name) {
        *existing = req;
    } else {
        chunks.push(req);
    }
}

pub(crate) fn merge_cfgs(meta_cfgs: &[CfgSpec], cli_cfgs: &[CfgSpec]) -> Vec<CfgSpec> {
    let mut out = Vec::new();
    for spec in meta_cfgs {
        if !out.contains(spec) {
            out.push(spec.clone());
        }
    }
    let cli_override_keys: BTreeSet<&str> = cli_cfgs
        .iter()
        .filter_map(|spec| match spec {
            CfgSpec::KeyValue { key, .. } => Some(key.as_str()),
            CfgSpec::Flag(_) => None,
        })
        .collect();
    if !cli_override_keys.is_empty() {
        out.retain(|existing| match existing {
            CfgSpec::KeyValue { key, .. } => !cli_override_keys.contains(key.as_str()),
            CfgSpec::Flag(_) => true,
        });
    }
    for spec in cli_cfgs {
        if !out.contains(spec) {
            out.push(spec.clone());
        }
    }
    out
}

fn collect_reexports(emit: &BuildOverrides, meta: &MiresMetadata) -> Vec<String> {
    let mut out = Vec::new();
    for name in &meta.reexport {
        if !out.contains(name) {
            out.push(name.clone());
        }
    }
    for name in &emit.reexport {
        if !out.contains(name) {
            out.push(name.clone());
        }
    }
    out
}

pub(super) fn canonical_or_owned(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}
