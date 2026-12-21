//! Cargo metadata discovery and `[package.metadata.mires]` resolution.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use mires_config::SafeRelPath;
use serde::{Deserialize, Serialize};

use crate::cli::{
    normalize_reexport_crate, BuildCliOptions, BuildOverrides, CargoSelection, CfgSpec,
    CheckCliOptions, ChunkSpec, DiscoverChunks, EcmaTarget, MessageFormat, OutputFormat, PanicFmt,
    PanicMode, Profile, ProfileSelection, RuntimeDelivery, RuntimeMode, SharedCompileOptions,
    TargetSelection,
};
use crate::error::{command_failed, io_err, MiresError, Result};

/// Selected Cargo target to build or check.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SelectedTarget {
    Lib { name: String },
    Bin { name: String },
}

impl SelectedTarget {
    pub fn name(&self) -> &str {
        match self {
            Self::Lib { name } | Self::Bin { name } => name,
        }
    }
}

/// Package information extracted from `cargo metadata`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PackageInfo {
    pub id: String,
    pub name: String,
    pub version: String,
    pub description: Option<String>,
    pub license: Option<String>,
    pub repository: Option<String>,
    pub homepage: Option<String>,
    pub keywords: Vec<String>,
    pub readme: Option<String>,
    pub edition: String,
    pub manifest_path: PathBuf,
    pub manifest_dir: PathBuf,
}

/// Scalar value accepted in `[package.metadata.mires.npm.publish-config]`.
#[derive(Clone, Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(untagged)]
pub enum JsonScalar {
    String(String),
    Bool(bool),
    Int(i64),
}

/// Flexible `bin` entry in `[package.metadata.mires.npm]` (single executable path or map).
#[derive(Clone, Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(untagged)]
pub enum NpmBinMetadata {
    Single(String),
    Map(BTreeMap<String, String>),
}

/// Declarative bindgen target under `[package.metadata.mires.bindgen."<out_file>"]`.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
pub struct BindgenEntryMetadata {
    pub package: String,
    #[serde(default)]
    pub module: Option<String>,
    #[serde(default)]
    pub global: bool,
    #[serde(default)]
    pub react: bool,
    #[serde(default)]
    pub include: Vec<String>,
    #[serde(default, alias = "use_mires_web")]
    pub use_mires_web: bool,
    #[serde(default, alias = "ts_resolve")]
    pub ts_resolve: Option<bool>,
    #[serde(default, alias = "no_follow")]
    pub no_follow: bool,
    #[serde(default, alias = "no_header")]
    pub no_header: bool,
    #[serde(default)]
    pub strict: bool,
}

/// Resolved npm packaging metadata merged from `[package.metadata.mires.npm]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedNpmConfig {
    pub name: Option<String>,
    pub dependencies: BTreeMap<String, String>,
    pub peer_dependencies: BTreeMap<String, String>,
    pub infer_peer_dependencies: bool,
    pub side_effects: Option<bool>,
    pub keywords: Vec<String>,
    pub repository: Option<String>,
    pub publish_config: BTreeMap<String, JsonScalar>,
    pub bin: Option<NpmBinMetadata>,
    pub engines: BTreeMap<String, String>,
}

impl Default for ResolvedNpmConfig {
    fn default() -> Self {
        Self {
            name: None,
            dependencies: BTreeMap::new(),
            peer_dependencies: BTreeMap::new(),
            infer_peer_dependencies: true,
            side_effects: None,
            keywords: Vec::new(),
            repository: None,
            publish_config: BTreeMap::new(),
            bin: None,
            engines: BTreeMap::new(),
        }
    }
}

/// Release optimization tier selected when [`BuildMode::Release`] is active.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReleaseProfile {
    /// ThinLTO incremental release profile (`release-fast`).
    Fast,
    /// Speed-oriented release profile (`release-speed`, default for `--release`).
    Speed,
    /// Size-oriented release profile (`release-size`).
    Size,
}

impl ReleaseProfile {
    #[must_use]
    pub const fn as_profile(self) -> Profile {
        match self {
            Self::Fast => Profile::ReleaseFast,
            Self::Speed => Profile::ReleaseSpeed,
            Self::Size => Profile::ReleaseSize,
        }
    }
}

/// Resolved compilation mode unifying profile, Cargo release flag, dev-ESM partitioning,
/// and release debug-name preservation into valid-by-construction states.
///
/// `dev_esm` is only representable in [`BuildMode::Dev`], and `debug_names` (`js-minify=locals`)
/// is only representable in [`BuildMode::Release`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BuildMode {
    Dev {
        /// Whether Cargo itself runs with `--release` (e.g. `--release --profile dev`).
        cargo_release: bool,
        /// Emit incremental per-partition ES modules (`<stem>.parts/`).
        dev_esm: bool,
    },
    Release {
        profile: ReleaseProfile,
        /// Keep readable top-level item names (`js-minify=locals`, from `--debug-names`).
        debug_names: bool,
    },
}

impl BuildMode {
    #[must_use]
    pub const fn resolve(
        profile: Profile,
        cargo_release: bool,
        dev_esm: bool,
        debug_names: bool,
    ) -> Self {
        match profile {
            Profile::Dev => Self::Dev {
                cargo_release,
                dev_esm,
            },
            Profile::ReleaseFast => Self::Release {
                profile: ReleaseProfile::Fast,
                debug_names,
            },
            Profile::ReleaseSpeed => Self::Release {
                profile: ReleaseProfile::Speed,
                debug_names,
            },
            Profile::ReleaseSize => Self::Release {
                profile: ReleaseProfile::Size,
                debug_names,
            },
        }
    }

    #[must_use]
    pub const fn profile(self) -> Profile {
        match self {
            Self::Dev { .. } => Profile::Dev,
            Self::Release { profile, .. } => profile.as_profile(),
        }
    }

    #[must_use]
    pub const fn is_release(self) -> bool {
        matches!(self, Self::Release { .. })
    }

    #[must_use]
    pub const fn cargo_release(self) -> bool {
        match self {
            Self::Dev { cargo_release, .. } => cargo_release,
            Self::Release { .. } => true,
        }
    }

    #[must_use]
    pub const fn debug_names(self) -> bool {
        match self {
            Self::Dev { .. } => false,
            Self::Release { debug_names, .. } => debug_names,
        }
    }
}

/// Resolved code-splitting plan.
///
/// When no explicit chunks are requested and automatic discovery is [`DiscoverChunks::Off`],
/// chunking is [`ChunkPlan::Disabled`] so stray `shared_chunk` names are never carried or emitted.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChunkPlan {
    Disabled,
    Enabled {
        chunks: Vec<ChunkSpec>,
        discover: DiscoverChunks,
        shared_chunk: Option<String>,
    },
}

impl ChunkPlan {
    #[must_use]
    pub fn resolve(
        chunks: Vec<ChunkSpec>,
        discover: DiscoverChunks,
        shared_chunk: Option<String>,
    ) -> Self {
        if chunks.is_empty() && discover == DiscoverChunks::Off {
            Self::Disabled
        } else {
            Self::Enabled {
                chunks,
                discover,
                shared_chunk,
            }
        }
    }

    #[must_use]
    pub const fn discover(&self) -> DiscoverChunks {
        match self {
            Self::Disabled => DiscoverChunks::Off,
            Self::Enabled { discover, .. } => *discover,
        }
    }
}

/// Merged configuration for `cargo mires check` after applying `CLI > [package.metadata.mires] > defaults`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedCheckConfig {
    pub profile: Profile,
    pub cargo_release: bool,
    pub panic: PanicMode,
    pub panic_fmt: PanicFmt,
    pub cfgs: Vec<CfgSpec>,
}

/// Fully merged build configuration after applying `CLI > [package.metadata.mires] > defaults`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedBuildConfig {
    pub mode: BuildMode,
    pub ecma_target: EcmaTarget,
    pub format: OutputFormat,
    pub runtime: RuntimeDelivery,
    pub dts: bool,
    pub source_map: bool,
    pub boundary_checks: bool,
    pub use_client: bool,
    pub npm: Option<ResolvedNpmConfig>,
    pub panic: PanicMode,
    pub panic_fmt: PanicFmt,
    pub out_dir: PathBuf,
    pub chunks: ChunkPlan,
    pub cfgs: Vec<CfgSpec>,
    pub reexport: Vec<String>,
    pub message_format: MessageFormat,
}

impl ResolvedBuildConfig {
    #[must_use]
    pub const fn profile(&self) -> Profile {
        self.mode.profile()
    }

    #[must_use]
    pub const fn cargo_release(&self) -> bool {
        self.mode.cargo_release()
    }
}

/// Workspace + package + resolved check configuration context for `cargo mires check`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckContext {
    pub workspace_root: PathBuf,
    pub target_directory: PathBuf,
    pub package: PackageInfo,
    pub target: SelectedTarget,
    pub config: ResolvedCheckConfig,
}

/// Complete workspace + package + merged build configuration context for a command.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PackageContext {
    pub workspace_root: PathBuf,
    pub target_directory: PathBuf,
    pub package: PackageInfo,
    pub target: SelectedTarget,
    pub config: ResolvedBuildConfig,
    /// Transitive local dependency files captured when metadata was loaded with full graph
    /// (`--message-format=json`), avoiding a duplicate `cargo metadata` invocation.
    pub dep_files: Vec<PathBuf>,
}

/// Validated `[package.metadata.mires]` table parsed from `cargo metadata` JSON.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MiresMetadata {
    pub format: Option<OutputFormat>,
    pub dev_esm: Option<bool>,
    pub runtime: Option<RuntimeMode>,
    pub dts: Option<bool>,
    pub source_map: Option<bool>,
    pub boundary_checks: Option<bool>,
    pub use_client: Option<bool>,
    pub profile: Option<Profile>,
    pub ecma_target: Option<EcmaTarget>,
    pub out_dir: Option<String>,
    pub npm: Option<NpmMetadata>,
    pub shim_module: Option<String>,
    pub panic: Option<PanicMode>,
    pub panic_fmt: Option<PanicFmt>,
    pub chunks: Vec<ChunkSpec>,
    pub shared_chunk: Option<String>,
    pub discover_chunks: Option<DiscoverChunks>,
    pub cfgs: Vec<CfgSpec>,
    pub reexport: Vec<String>,
    pub bindgen: BTreeMap<String, BindgenEntryMetadata>,
}

/// Raw `[package.metadata.mires]` wire shape deserialized before validation.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
struct RawMiresMetadata {
    format: Option<String>,
    #[serde(alias = "dev_esm")]
    dev_esm: Option<bool>,
    runtime: Option<String>,
    dts: Option<bool>,
    #[serde(alias = "source_map")]
    source_map: Option<bool>,
    #[serde(alias = "boundary_checks")]
    boundary_checks: Option<bool>,
    #[serde(alias = "use_client")]
    use_client: Option<bool>,
    profile: Option<String>,
    #[serde(alias = "ecma_target")]
    ecma_target: Option<String>,
    #[serde(alias = "out_dir")]
    out_dir: Option<String>,
    npm: Option<NpmMetadata>,
    #[serde(alias = "shim_module")]
    shim_module: Option<String>,
    panic: Option<String>,
    #[serde(alias = "panic_fmt")]
    panic_fmt: Option<String>,
    chunks: Option<ChunksMetadata>,
    #[serde(alias = "shared_chunk")]
    shared_chunk: Option<String>,
    #[serde(alias = "discover_chunks")]
    discover_chunks: Option<String>,
    cfgs: Option<Vec<String>>,
    #[serde(default)]
    reexport: Vec<String>,
    #[serde(default)]
    bindgen: BTreeMap<String, BindgenEntryMetadata>,
}

/// Flexible npm packaging specification in `[package.metadata.mires]`.
///
/// Accepts either a boolean (`npm = true` / `npm = false`) or a rich table
/// (`[package.metadata.mires.npm]`).
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(untagged)]
pub enum NpmMetadata {
    Enabled(bool),
    Table(Box<NpmTableMetadata>),
}

/// Rich npm packaging options from `[package.metadata.mires.npm]`.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
pub struct NpmTableMetadata {
    pub enabled: Option<bool>,
    pub name: Option<String>,
    #[serde(default)]
    pub dependencies: BTreeMap<String, String>,
    #[serde(default, alias = "peer_dependencies")]
    pub peer_dependencies: BTreeMap<String, String>,
    #[serde(alias = "infer_peer_dependencies")]
    pub infer_peer_dependencies: Option<bool>,
    #[serde(alias = "side_effects")]
    pub side_effects: Option<bool>,
    #[serde(default)]
    pub keywords: Vec<String>,
    pub repository: Option<String>,
    #[serde(default, alias = "publish_config")]
    pub publish_config: BTreeMap<String, JsonScalar>,
    #[serde(default)]
    pub bin: Option<NpmBinMetadata>,
    #[serde(default)]
    pub engines: BTreeMap<String, String>,
}

/// Flexible chunk specification in `[package.metadata.mires]`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(untagged)]
pub enum ChunksMetadata {
    Map(BTreeMap<String, String>),
    List(Vec<String>),
}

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

fn run_cargo_metadata(cargo: &CargoSelection, need_dep_graph: bool) -> Result<Vec<u8>> {
    let mut cmd = Command::new("cargo");
    cmd.args(["metadata", "--format-version=1"]);
    if !need_dep_graph {
        cmd.arg("--no-deps");
    } else {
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
    if let Some(manifest_path) = &cargo.manifest_path {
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

/// Load `[package.metadata.mires.bindgen]` entries and the package's `manifest_dir` for
/// `cargo mires bindgen --sync`.
pub fn load_bindgen_metadata(
    manifest_path: Option<&Path>,
    package: Option<&str>,
) -> Result<(PathBuf, BTreeMap<String, BindgenEntryMetadata>)> {
    let mut cmd = Command::new("cargo");
    cmd.args(["metadata", "--format-version=1", "--no-deps"]);
    if let Some(path) = manifest_path {
        cmd.arg("--manifest-path").arg(path);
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
    let meta: CargoMetadata = serde_json::from_slice(&output.stdout).map_err(|err| {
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
    Ok((manifest_dir, mires_meta.bindgen))
}

fn workspace_metadata(manifest_path: Option<&Path>) -> Option<CargoMetadata> {
    let mut cmd = Command::new("cargo");
    cmd.args(["metadata", "--format-version=1", "--no-deps"]);
    if let Some(path) = manifest_path {
        cmd.arg("--manifest-path").arg(path);
    }
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    serde_json::from_slice(&output.stdout).ok()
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
    let mut cmd = Command::new("cargo");
    cmd.args(["metadata", "--format-version=1", "--no-deps"]);
    if let Some(path) = manifest_path {
        cmd.arg("--manifest-path").arg(path);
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
    };

    Ok(SelectedPackageMeta {
        workspace_root: meta.workspace_root,
        target_directory: effective_target_dir,
        package,
        target,
        mires_meta,
    })
}

fn parse_check_metadata_json(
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

fn parse_metadata_json(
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

    Ok(PackageContext {
        workspace_root: selected.workspace_root,
        target_directory: selected.target_directory,
        package: selected.package,
        target: selected.target,
        config,
        dep_files,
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

impl MiresMetadata {
    /// Extract and validate `[package.metadata.mires]` from the package's `metadata` JSON value.
    pub fn parse_validated(metadata: &serde_json::Value) -> Result<Self> {
        let Some(mires_val) = metadata.get("mires") else {
            return Ok(Self::default());
        };
        if mires_val.is_null() {
            return Ok(Self::default());
        }
        let raw: RawMiresMetadata = serde_json::from_value(mires_val.clone()).map_err(|err| {
            MiresError::Config(format!("invalid `[package.metadata.mires]`: {err}"))
        })?;
        raw.validate()
    }
}

impl RawMiresMetadata {
    fn validate(self) -> Result<MiresMetadata> {
        let format = parse_opt_field("format", self.format.as_deref(), OutputFormat::parse, "esm")?;
        let runtime = parse_opt_field(
            "runtime",
            self.runtime.as_deref(),
            RuntimeMode::parse,
            "inline`, `external`, or `none",
        )?;
        let profile = parse_opt_field(
            "profile",
            self.profile.as_deref(),
            Profile::parse,
            "dev`, `release`, `release-fast`, `release-speed`, or `release-size",
        )?;
        let ecma_target = parse_opt_field(
            "ecma-target",
            self.ecma_target.as_deref(),
            EcmaTarget::parse,
            "2018`, `2020`, or `latest",
        )?;
        let panic = parse_opt_field(
            "panic",
            self.panic.as_deref(),
            PanicMode::parse,
            "unwind` or `abort",
        )?;
        let panic_fmt = parse_opt_field(
            "panic-fmt",
            self.panic_fmt.as_deref(),
            PanicFmt::parse,
            "minimal` or `full",
        )?;
        let discover_chunks = parse_opt_field(
            "discover-chunks",
            self.discover_chunks.as_deref(),
            DiscoverChunks::parse,
            "auto`, `on`, or `off",
        )?;

        if let Some(NpmMetadata::Table(table)) = &self.npm {
            if let Some(name) = &table.name {
                if name.trim().is_empty() {
                    return Err(MiresError::Config(
                        "invalid `[package.metadata.mires.npm].name`: value must not be empty"
                            .to_owned(),
                    ));
                }
            }
        }

        let chunks = parse_metadata_chunks(self.chunks.as_ref())?;

        let mut cfgs = Vec::new();
        if let Some(raw_cfgs) = self.cfgs {
            for raw in raw_cfgs {
                let parsed = CfgSpec::parse(&raw).map_err(|_| {
                    MiresError::Config(format!(
                        "invalid `[package.metadata.mires].cfgs` entry `{raw}` \
                         (expected `<ident>` or `<ident>=\"<value>\"`)"
                    ))
                })?;
                if !cfgs.contains(&parsed) {
                    cfgs.push(parsed);
                }
            }
        }

        let mut reexport = Vec::new();
        for raw in self.reexport {
            let normalized = normalize_reexport_crate(&raw).ok_or_else(|| {
                MiresError::Config(format!(
                    "invalid `[package.metadata.mires].reexport` crate name `{raw}`"
                ))
            })?;
            if !reexport.contains(&normalized) {
                reexport.push(normalized);
            }
        }

        for (out_rel, entry) in &self.bindgen {
            if SafeRelPath::parse(out_rel).is_err() {
                return Err(MiresError::Config(format!(
                    "invalid `[package.metadata.mires.bindgen]` output path `{out_rel}` \
                     (expected a safe relative file path inside the crate)"
                )));
            }
            if entry.package.trim().is_empty() {
                return Err(MiresError::Config(format!(
                    "invalid `[package.metadata.mires.bindgen.{out_rel}].package`: value must not be empty"
                )));
            }
            if entry.global && entry.module.is_some() {
                return Err(MiresError::Config(format!(
                    "invalid `[package.metadata.mires.bindgen.{out_rel}]`: `global = true` cannot be combined with `module`"
                )));
            }
        }

        Ok(MiresMetadata {
            format,
            dev_esm: self.dev_esm,
            runtime,
            dts: self.dts,
            source_map: self.source_map,
            boundary_checks: self.boundary_checks,
            use_client: self.use_client,
            profile,
            ecma_target,
            out_dir: self.out_dir,
            npm: self.npm,
            shim_module: self.shim_module,
            panic,
            panic_fmt,
            chunks,
            shared_chunk: self.shared_chunk,
            discover_chunks,
            cfgs,
            reexport,
            bindgen: self.bindgen,
        })
    }
}

/// Extract and validate `[package.metadata.mires]` from the package's `metadata` JSON value.
pub fn parse_mires_metadata(metadata: &serde_json::Value) -> Result<MiresMetadata> {
    MiresMetadata::parse_validated(metadata)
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
    let use_client = emit.use_client.or(meta.use_client).unwrap_or(false);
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

fn parse_metadata_chunks(meta_chunks: Option<&ChunksMetadata>) -> Result<Vec<ChunkSpec>> {
    let mut chunks = Vec::new();
    if let Some(spec) = meta_chunks {
        match spec {
            ChunksMetadata::Map(map) => {
                for (name, entry) in map {
                    if name.is_empty() || entry.is_empty() {
                        return Err(MiresError::Config(
                            "invalid `[package.metadata.mires].chunks` entry: empty name or entry"
                                .to_owned(),
                        ));
                    }
                    upsert_chunk(
                        &mut chunks,
                        ChunkSpec {
                            name: name.clone(),
                            entry: entry.clone(),
                        },
                    );
                }
            }
            ChunksMetadata::List(list) => {
                for item in list {
                    let (name, entry) = item.split_once(':').ok_or_else(|| {
                        MiresError::Config(format!(
                            "invalid `[package.metadata.mires].chunks` entry `{item}` \
                             (expected `<name>:<entry>`)"
                        ))
                    })?;
                    if name.is_empty() || entry.is_empty() {
                        return Err(MiresError::Config(format!(
                            "invalid `[package.metadata.mires].chunks` entry `{item}`"
                        )));
                    }
                    upsert_chunk(
                        &mut chunks,
                        ChunkSpec {
                            name: name.to_owned(),
                            entry: entry.to_owned(),
                        },
                    );
                }
            }
        }
    }
    Ok(chunks)
}

fn collect_chunks(emit: &BuildOverrides, meta: &MiresMetadata) -> Vec<ChunkSpec> {
    let mut chunks = meta.chunks.clone();
    for item in &emit.chunks {
        upsert_chunk(&mut chunks, item.clone());
    }
    chunks
}

fn upsert_chunk(chunks: &mut Vec<ChunkSpec>, req: ChunkSpec) {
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

#[derive(Debug, Deserialize)]
struct CargoDepMetadata {
    packages: Vec<CargoDepPackage>,
    resolve: Option<CargoDepResolve>,
    workspace_root: PathBuf,
}

#[derive(Debug, Deserialize)]
struct CargoDepPackage {
    id: String,
    source: Option<String>,
    manifest_path: PathBuf,
    #[serde(default)]
    targets: Vec<CargoDepTarget>,
}

#[derive(Debug, Deserialize)]
struct CargoDepTarget {
    #[serde(default)]
    src_path: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct CargoDepResolve {
    #[serde(default)]
    nodes: Vec<CargoDepNode>,
}

#[derive(Debug, Deserialize)]
struct CargoDepNode {
    id: String,
    #[serde(default)]
    dependencies: Vec<String>,
}

/// Collect manifests, source directories, and `.rs` files for the target crate and every
/// transitive local path/workspace dependency so downstream build scripts (`mires-build`)
/// emit complete `cargo:rerun-if-changed` directives.
pub fn collect_dep_files(ctx: &PackageContext, cargo: &CargoSelection) -> Vec<PathBuf> {
    let mut cmd = Command::new("cargo");
    cmd.args(["metadata", "--format-version=1"]);
    cmd.arg("--manifest-path").arg(&ctx.package.manifest_path);
    if cargo.no_default_features {
        cmd.arg("--no-default-features");
    }
    if cargo.all_features {
        cmd.arg("--all-features");
    }
    for feat in &cargo.features {
        cmd.arg("--features").arg(feat);
    }

    if let Ok(output) = cmd.output() {
        if output.status.success() {
            if let Ok(files) = collect_dep_files_from_metadata_json(&output.stdout, &ctx.package.id)
            {
                if !files.is_empty() {
                    return files;
                }
            }
        }
    }

    let mut fallback = BTreeSet::new();
    collect_local_package_paths(&ctx.package.manifest_path, &[], &mut fallback);
    collect_workspace_root_files(&ctx.workspace_root, &mut fallback);
    fallback.into_iter().collect()
}

/// Parse `cargo metadata --format-version=1` JSON and collect watched files/directories for
/// `root_pkg_id` and every transitive local path dependency (`source == null`).
pub fn collect_dep_files_from_metadata_json(
    bytes: &[u8],
    root_pkg_id: &str,
) -> Result<Vec<PathBuf>> {
    let meta: CargoDepMetadata = serde_json::from_slice(bytes).map_err(|err| {
        MiresError::Config(format!(
            "failed to parse `cargo metadata` dependency graph: {err}"
        ))
    })?;

    let pkg_by_id: BTreeMap<&str, &CargoDepPackage> = meta
        .packages
        .iter()
        .map(|pkg| (pkg.id.as_str(), pkg))
        .collect();
    let deps_by_id: BTreeMap<&str, &[String]> = meta
        .resolve
        .as_ref()
        .map(|resolve| {
            resolve
                .nodes
                .iter()
                .map(|node| (node.id.as_str(), node.dependencies.as_slice()))
                .collect()
        })
        .unwrap_or_default();

    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    queue.push_back(root_pkg_id);
    visited.insert(root_pkg_id);

    let mut watched = BTreeSet::new();
    while let Some(id) = queue.pop_front() {
        if let Some(pkg) = pkg_by_id.get(id) {
            if pkg.source.is_none() {
                let target_srcs: Vec<&Path> = pkg
                    .targets
                    .iter()
                    .filter_map(|t| t.src_path.as_deref())
                    .collect();
                collect_local_package_paths(&pkg.manifest_path, &target_srcs, &mut watched);
            }
        }
        if let Some(deps) = deps_by_id.get(id) {
            for dep in *deps {
                if visited.insert(dep.as_str()) {
                    queue.push_back(dep.as_str());
                }
            }
        }
    }

    collect_workspace_root_files(&meta.workspace_root, &mut watched);
    Ok(watched.into_iter().collect())
}

fn collect_local_package_paths(
    manifest_path: &Path,
    target_srcs: &[&Path],
    out: &mut BTreeSet<PathBuf>,
) {
    out.insert(manifest_path.to_path_buf());
    if let Some(pkg_dir) = manifest_path.parent() {
        let src_dir = pkg_dir.join("src");
        if src_dir.is_dir() {
            collect_source_tree(&src_dir, out);
        }
        let build_rs = pkg_dir.join("build.rs");
        if build_rs.is_file() {
            out.insert(build_rs);
        }
    }
    for src in target_srcs {
        if src.is_file() {
            out.insert((*src).to_path_buf());
        }
    }
}

fn collect_source_tree(dir: &Path, out: &mut BTreeSet<PathBuf>) {
    out.insert(dir.to_path_buf());
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if path.is_dir() {
            if name != "target" && !name.starts_with('.') {
                collect_source_tree(&path, out);
            }
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.insert(path);
        }
    }
}

fn collect_workspace_root_files(workspace_root: &Path, out: &mut BTreeSet<PathBuf>) {
    let ws_manifest = workspace_root.join("Cargo.toml");
    if ws_manifest.is_file() {
        out.insert(ws_manifest);
    }
    let ws_lock = workspace_root.join("Cargo.lock");
    if ws_lock.is_file() {
        out.insert(ws_lock);
    }
}

fn parse_opt_field<T>(
    field: &str,
    raw: Option<&str>,
    parser: fn(&str) -> Option<T>,
    expected: &str,
) -> Result<Option<T>> {
    let Some(value) = raw else {
        return Ok(None);
    };
    parser(value).map(Some).ok_or_else(|| {
        MiresError::Config(format!(
            "invalid `[package.metadata.mires].{field}` value `{value}` (expected `{expected}`)"
        ))
    })
}

fn canonical_or_owned(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::parse_chunk_spec;

    #[test]
    fn defaults_match_specification() {
        let cli = BuildCliOptions::default();
        let meta = MiresMetadata::default();
        let cfg = merge_config(
            &cli,
            &meta,
            Path::new("/ws/crate-a"),
            Path::new("/ws/target"),
        )
        .unwrap();

        assert_eq!(
            cfg.mode,
            BuildMode::Dev {
                cargo_release: false,
                dev_esm: false,
            }
        );
        assert_eq!(cfg.profile(), Profile::Dev);
        assert_eq!(cfg.ecma_target, EcmaTarget::Latest);
        assert!(!cfg.cargo_release());
        assert!(!cfg.mode.debug_names());
        assert_eq!(cfg.format, OutputFormat::Esm);
        assert_eq!(cfg.runtime, RuntimeDelivery::Inline);
        assert!(cfg.dts);
        assert!(cfg.source_map);
        assert!(cfg.boundary_checks);
        assert_eq!(cfg.npm, None);
        assert_eq!(cfg.panic, PanicMode::Abort);
        assert_eq!(cfg.panic_fmt, PanicFmt::Full);
        assert_eq!(cfg.out_dir, PathBuf::from("/ws/target/mires"));
        assert_eq!(
            cfg.chunks,
            ChunkPlan::Enabled {
                chunks: Vec::new(),
                discover: DiscoverChunks::Auto,
                shared_chunk: None,
            }
        );
        assert!(cfg.reexport.is_empty());
    }

    #[test]
    fn metadata_overrides_defaults_and_cli_overrides_metadata() {
        let meta = MiresMetadata {
            format: Some(OutputFormat::Esm),
            dev_esm: Some(true),
            runtime: Some(RuntimeMode::External),
            dts: Some(true),
            source_map: Some(false),
            boundary_checks: Some(false),
            use_client: Some(true),
            profile: Some(Profile::ReleaseSize),
            ecma_target: Some(EcmaTarget::Es2020),
            out_dir: Some("dist".to_owned()),
            npm: Some(NpmMetadata::Enabled(true)),
            shim_module: Some("./runtime/rt.mjs".to_owned()),
            panic: Some(PanicMode::Unwind),
            panic_fmt: Some(PanicFmt::Full),
            chunks: Vec::new(),
            shared_chunk: None,
            discover_chunks: Some(DiscoverChunks::Off),
            cfgs: Vec::new(),
            reexport: vec!["shared_models".to_owned(), "ui_kit".to_owned()],
            bindgen: BTreeMap::new(),
        };

        // Metadata beats defaults; dev_esm is inactive in Release mode and ChunkPlan is Disabled
        // when chunks are empty and discover-chunks is Off.
        let cli_empty = BuildCliOptions::default();
        let cfg = merge_config(
            &cli_empty,
            &meta,
            Path::new("/ws/my-pkg"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg.format, OutputFormat::Esm);
        assert_eq!(
            cfg.mode,
            BuildMode::Release {
                profile: ReleaseProfile::Size,
                debug_names: false,
            }
        );
        assert_eq!(
            cfg.runtime,
            RuntimeDelivery::External {
                shim_module: "./runtime/rt.mjs".to_owned()
            }
        );
        assert!(cfg.dts);
        assert!(!cfg.source_map);
        assert_eq!(cfg.profile(), Profile::ReleaseSize);
        assert_eq!(cfg.ecma_target, EcmaTarget::Es2020);
        assert!(cfg.cargo_release());
        assert_eq!(cfg.out_dir, PathBuf::from("/ws/my-pkg/dist"));
        assert_eq!(cfg.npm, Some(ResolvedNpmConfig::default()));
        assert_eq!(cfg.panic, PanicMode::Unwind);
        assert_eq!(cfg.panic_fmt, PanicFmt::Full);
        assert_eq!(cfg.chunks, ChunkPlan::Disabled);
        assert_eq!(cfg.chunks.discover(), DiscoverChunks::Off);
        assert_eq!(
            cfg.reexport,
            vec!["shared_models".to_owned(), "ui_kit".to_owned()]
        );

        // CLI beats metadata (and merges + deduplicates reexports); dev_esm from metadata becomes
        // active when CLI switches to Dev, while debug_names is ignored in Dev.
        let cli_override = BuildCliOptions {
            compile: SharedCompileOptions {
                profile: Some(ProfileSelection::Explicit {
                    profile: Profile::Dev,
                    cargo_release: false,
                }),
                panic: Some(PanicMode::Abort),
                panic_fmt: Some(PanicFmt::Minimal),
                cfgs: vec![CfgSpec::parse("web_client").unwrap()],
                ..Default::default()
            },
            emit: BuildOverrides {
                format: Some(OutputFormat::Esm),
                runtime: Some(RuntimeMode::None),
                dts: Some(false),
                source_map: Some(true),
                ecma_target: Some(EcmaTarget::Es2018),
                debug_names: true,
                out_dir: Some(PathBuf::from("override-out")),
                npm: Some(false),
                discover_chunks: Some(DiscoverChunks::On),
                shim_module: Some("host-dom".to_owned()),
                shared_chunk: Some("common".to_owned()),
                message_format: Some(MessageFormat::Json),
                reexport: vec!["shared_models".to_owned(), "extra_api".to_owned()],
                ..Default::default()
            },
            ..Default::default()
        };
        let cfg2 = merge_config(
            &cli_override,
            &meta,
            Path::new("/ws/my-pkg"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg2.format, OutputFormat::Esm);
        assert_eq!(cfg2.runtime, RuntimeDelivery::None);
        assert!(!cfg2.dts);
        assert!(cfg2.source_map);
        assert_eq!(
            cfg2.mode,
            BuildMode::Dev {
                cargo_release: false,
                dev_esm: true,
            }
        );
        assert_eq!(cfg2.profile(), Profile::Dev);
        assert_eq!(cfg2.ecma_target, EcmaTarget::Es2018);
        assert!(!cfg2.cargo_release());
        assert!(!cfg2.mode.debug_names());
        assert_eq!(cfg2.out_dir, PathBuf::from("override-out"));
        assert_eq!(cfg2.npm, None);
        assert_eq!(cfg2.panic, PanicMode::Abort);
        assert_eq!(cfg2.panic_fmt, PanicFmt::Minimal);
        assert_eq!(
            cfg2.chunks,
            ChunkPlan::Enabled {
                chunks: Vec::new(),
                discover: DiscoverChunks::On,
                shared_chunk: Some("common".to_owned()),
            }
        );
        assert_eq!(cfg2.message_format, MessageFormat::Json);
        assert_eq!(cfg2.cfgs, vec![CfgSpec::parse("web_client").unwrap()]);
        assert_eq!(
            cfg2.reexport,
            vec![
                "shared_models".to_owned(),
                "ui_kit".to_owned(),
                "extra_api".to_owned(),
            ]
        );

        // CLI `--debug-names` is preserved in Release mode.
        let cli_rel_debug = BuildCliOptions {
            emit: BuildOverrides {
                debug_names: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let cfg_rel_debug = merge_config(
            &cli_rel_debug,
            &meta,
            Path::new("/ws/my-pkg"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(
            cfg_rel_debug.mode,
            BuildMode::Release {
                profile: ReleaseProfile::Size,
                debug_names: true,
            }
        );

        // CLI `--shim-module` applies when runtime is External.
        let cli_ext = BuildCliOptions {
            emit: BuildOverrides {
                runtime: Some(RuntimeMode::External),
                shim_module: Some("host-dom".to_owned()),
                ..Default::default()
            },
            ..Default::default()
        };
        let cfg_ext = merge_config(
            &cli_ext,
            &meta,
            Path::new("/ws/my-pkg"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(
            cfg_ext.runtime,
            RuntimeDelivery::External {
                shim_module: "host-dom".to_owned()
            }
        );
    }

    #[test]
    fn release_flag_and_script_dts_and_chunking_defaults() {
        // --release upgrades default dev to release-speed
        let cli_release = BuildCliOptions {
            compile: SharedCompileOptions {
                profile: Some(ProfileSelection::Release),
                ..Default::default()
            },
            ..Default::default()
        };
        let cfg = merge_config(
            &cli_release,
            &MiresMetadata::default(),
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg.profile(), Profile::ReleaseSpeed);
        assert_eq!(cfg.ecma_target, EcmaTarget::Es2020);
        assert!(cfg.cargo_release());
        assert_eq!(cfg.panic_fmt, PanicFmt::Minimal);

        // --release respects release-size from metadata
        let meta_size = MiresMetadata {
            profile: Some(Profile::ReleaseSize),
            ..Default::default()
        };
        let cfg_size = merge_config(
            &cli_release,
            &meta_size,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg_size.profile(), Profile::ReleaseSize);
        assert_eq!(cfg_size.ecma_target, EcmaTarget::Es2018);

        // chunking defaults runtime to external
        let meta_chunks = parse_mires_metadata(&serde_json::json!({
            "mires": {
                "chunks": ["counter:mount_counter", "search:search_init"]
            }
        }))
        .unwrap();
        let cfg_chunks = merge_config(
            &BuildCliOptions::default(),
            &meta_chunks,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(
            cfg_chunks.runtime,
            RuntimeDelivery::External {
                shim_module: "./shim.mjs".to_owned()
            }
        );
        assert_eq!(
            cfg_chunks.chunks,
            ChunkPlan::Enabled {
                chunks: vec![
                    ChunkSpec {
                        name: "counter".to_owned(),
                        entry: "mount_counter".to_owned(),
                    },
                    ChunkSpec {
                        name: "search".to_owned(),
                        entry: "search_init".to_owned(),
                    },
                ],
                discover: DiscoverChunks::Auto,
                shared_chunk: None,
            }
        );

        // CLI --chunk overrides matching metadata chunk names
        let cli_chunks = BuildCliOptions {
            emit: BuildOverrides {
                chunks: vec![
                    parse_chunk_spec("app:boot").unwrap(),
                    parse_chunk_spec("counter:custom_counter").unwrap(),
                    parse_chunk_spec("modal:open_modal").unwrap(),
                ],
                ..Default::default()
            },
            ..Default::default()
        };
        let cfg_cli_chunks = merge_config(
            &cli_chunks,
            &meta_chunks,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(
            cfg_cli_chunks.chunks,
            ChunkPlan::Enabled {
                chunks: vec![
                    ChunkSpec {
                        name: "counter".to_owned(),
                        entry: "custom_counter".to_owned(),
                    },
                    ChunkSpec {
                        name: "search".to_owned(),
                        entry: "search_init".to_owned(),
                    },
                    ChunkSpec {
                        name: "app".to_owned(),
                        entry: "boot".to_owned(),
                    },
                    ChunkSpec {
                        name: "modal".to_owned(),
                        entry: "open_modal".to_owned(),
                    },
                ],
                discover: DiscoverChunks::Auto,
                shared_chunk: None,
            }
        );

        // Disabled chunk plan drops stray shared_chunk.
        let disabled_chunks = merge_config(
            &BuildCliOptions {
                emit: BuildOverrides {
                    discover_chunks: Some(DiscoverChunks::Off),
                    shared_chunk: Some("common".to_owned()),
                    ..Default::default()
                },
                ..Default::default()
            },
            &MiresMetadata::default(),
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(disabled_chunks.chunks, ChunkPlan::Disabled);
    }

    #[test]
    fn merge_check_config_resolves_only_check_relevant_settings() {
        let meta = MiresMetadata {
            profile: Some(Profile::ReleaseSize),
            panic: Some(PanicMode::Unwind),
            panic_fmt: Some(PanicFmt::Full),
            cfgs: vec![CfgSpec::parse("mode=\"ssr\"").unwrap()],
            ..Default::default()
        };
        let check_default = merge_check_config(&SharedCompileOptions::default(), &meta);
        assert_eq!(check_default.profile, Profile::ReleaseSize);
        assert!(check_default.cargo_release);
        assert_eq!(check_default.panic, PanicMode::Unwind);
        assert_eq!(check_default.panic_fmt, PanicFmt::Full);
        assert_eq!(
            check_default.cfgs,
            vec![CfgSpec::parse("mode=\"ssr\"").unwrap()]
        );

        let check_override = merge_check_config(
            &SharedCompileOptions {
                profile: Some(ProfileSelection::Explicit {
                    profile: Profile::Dev,
                    cargo_release: false,
                }),
                panic: Some(PanicMode::Abort),
                panic_fmt: Some(PanicFmt::Minimal),
                cfgs: vec![CfgSpec::parse("mode=\"csr\"").unwrap()],
                ..Default::default()
            },
            &meta,
        );
        assert_eq!(check_override.profile, Profile::Dev);
        assert!(!check_override.cargo_release);
        assert_eq!(check_override.panic, PanicMode::Abort);
        assert_eq!(check_override.panic_fmt, PanicFmt::Minimal);
        assert_eq!(
            check_override.cfgs,
            vec![CfgSpec::parse("mode=\"csr\"").unwrap()]
        );
    }

    #[test]
    fn parses_cargo_metadata_json_and_selects_targets() {
        let json = serde_json::json!({
            "packages": [
                {
                    "id": "demo-lib 0.2.0 (path+file:///ws/demo-lib)",
                    "name": "demo-lib",
                    "version": "0.2.0",
                    "description": "Demo library",
                    "license": "MIT",
                    "edition": "2021",
                    "manifest_path": "/ws/demo-lib/Cargo.toml",
                    "targets": [
                        {
                            "name": "demo_lib",
                            "kind": ["cdylib", "rlib"],
                            "crate_types": ["cdylib", "rlib"]
                        }
                    ],
                    "metadata": {
                        "mires": {
                            "format": "esm",
                            "runtime": "external",
                            "out-dir": "dist",
                            "shim-module": "./rt.mjs",
                            "npm": true,
                            "reexport": ["shared-models", "ui_kit"]
                        }
                    }
                }
            ],
            "workspace_default_members": ["demo-lib 0.2.0 (path+file:///ws/demo-lib)"],
            "target_directory": "/ws/target",
            "workspace_root": "/ws"
        });

        let ctx = parse_metadata_json(
            json.to_string().as_bytes(),
            &BuildCliOptions::default(),
            Some(Path::new("/ws")),
            false,
        )
        .unwrap();

        assert_eq!(ctx.package.name, "demo-lib");
        assert_eq!(ctx.package.version, "0.2.0");
        assert_eq!(ctx.package.description.as_deref(), Some("Demo library"));
        assert_eq!(ctx.package.license.as_deref(), Some("MIT"));
        assert_eq!(
            ctx.target,
            SelectedTarget::Lib {
                name: "demo_lib".to_owned()
            }
        );
        assert_eq!(
            ctx.config.runtime,
            RuntimeDelivery::External {
                shim_module: "./rt.mjs".to_owned()
            }
        );
        assert_eq!(ctx.config.out_dir, PathBuf::from("/ws/demo-lib/dist"));
        assert_eq!(ctx.config.npm, Some(ResolvedNpmConfig::default()));
        assert_eq!(
            ctx.config.reexport,
            vec!["shared_models".to_owned(), "ui_kit".to_owned()]
        );
    }

    #[test]
    fn parses_npm_boolean_backward_compat() {
        let meta_true = parse_mires_metadata(&serde_json::json!({
            "mires": { "npm": true }
        }))
        .unwrap();
        assert_eq!(meta_true.npm, Some(NpmMetadata::Enabled(true)));

        let cfg_true = merge_config(
            &BuildCliOptions::default(),
            &meta_true,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg_true.npm, Some(ResolvedNpmConfig::default()));

        let meta_false = parse_mires_metadata(&serde_json::json!({
            "mires": { "npm": false }
        }))
        .unwrap();
        assert_eq!(meta_false.npm, Some(NpmMetadata::Enabled(false)));

        let cfg_false = merge_config(
            &BuildCliOptions::default(),
            &meta_false,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg_false.npm, None);

        let cfg_cli_enable = merge_config(
            &BuildCliOptions {
                emit: BuildOverrides {
                    npm: Some(true),
                    ..Default::default()
                },
                ..Default::default()
            },
            &meta_false,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg_cli_enable.npm, Some(ResolvedNpmConfig::default()));
    }

    #[test]
    fn parses_npm_table_metadata_with_scoped_name_and_all_fields() {
        let meta = parse_mires_metadata(&serde_json::json!({
            "mires": {
                "npm": {
                    "name": "@myorg/pkg",
                    "dependencies": {
                        "lodash-es": "^4.17.21"
                    },
                    "peer-dependencies": {
                        "react": ">=18",
                        "react-dom": ">=18"
                    },
                    "side-effects": false,
                    "keywords": ["rust", "mires", "esm"],
                    "repository": "https://github.com/myorg/pkg"
                }
            }
        }))
        .unwrap();

        let cfg = merge_config(
            &BuildCliOptions::default(),
            &meta,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();

        // Presence of `[package.metadata.mires.npm]` defaults `enabled` to `true`.
        let npm_cfg = cfg.npm.as_ref().expect("npm enabled");
        assert_eq!(npm_cfg.name.as_deref(), Some("@myorg/pkg"));
        assert_eq!(
            npm_cfg.dependencies,
            BTreeMap::from([("lodash-es".to_owned(), "^4.17.21".to_owned())])
        );
        assert_eq!(
            npm_cfg.peer_dependencies,
            BTreeMap::from([
                ("react".to_owned(), ">=18".to_owned()),
                ("react-dom".to_owned(), ">=18".to_owned()),
            ])
        );
        assert_eq!(npm_cfg.side_effects, Some(false));
        assert_eq!(npm_cfg.keywords, vec!["rust", "mires", "esm"]);
        assert_eq!(
            npm_cfg.repository.as_deref(),
            Some("https://github.com/myorg/pkg")
        );

        // CLI `--no-npm` disables npm emission cleanly (`None`).
        let cfg_disabled = merge_config(
            &BuildCliOptions {
                emit: BuildOverrides {
                    npm: Some(false),
                    ..Default::default()
                },
                ..Default::default()
            },
            &meta,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg_disabled.npm, None);
    }

    #[test]
    fn npm_table_empty_defaults_enabled_and_explicit_false_respects_cli_override() {
        let empty_table = parse_mires_metadata(&serde_json::json!({
            "mires": { "npm": {} }
        }))
        .unwrap();
        let cfg_empty = merge_config(
            &BuildCliOptions::default(),
            &empty_table,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg_empty.npm, Some(ResolvedNpmConfig::default()));

        let disabled_table = parse_mires_metadata(&serde_json::json!({
            "mires": {
                "npm": {
                    "enabled": false,
                    "name": "@org/disabled"
                }
            }
        }))
        .unwrap();
        let cfg_disabled = merge_config(
            &BuildCliOptions::default(),
            &disabled_table,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg_disabled.npm, None);

        let cfg_reenabled = merge_config(
            &BuildCliOptions {
                emit: BuildOverrides {
                    npm: Some(true),
                    ..Default::default()
                },
                ..Default::default()
            },
            &disabled_table,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(
            cfg_reenabled.npm.as_ref().and_then(|c| c.name.as_deref()),
            Some("@org/disabled")
        );
    }

    #[test]
    fn rejects_invalid_npm_metadata() {
        assert!(parse_mires_metadata(&serde_json::json!({
            "mires": { "npm": "yes" }
        }))
        .is_err());

        assert!(parse_mires_metadata(&serde_json::json!({
            "mires": { "npm": { "name": "   " } }
        }))
        .is_err());
    }

    #[test]
    fn rejects_invalid_metadata_values() {
        for raw in [
            serde_json::json!({ "mires": { "format": "amd" } }),
            serde_json::json!({ "mires": { "runtime": "cdn" } }),
            serde_json::json!({ "mires": { "discover-chunks": "never" } }),
            serde_json::json!({ "mires": { "profile": "report" } }),
            serde_json::json!({ "mires": { "panic": "catch" } }),
            serde_json::json!({ "mires": { "reexport": ["123bad"] } }),
            serde_json::json!({ "mires": { "panic-fmt": "compact" } }),
            serde_json::json!({ "mires": { "ecma-target": "2021" } }),
        ] {
            assert!(
                MiresMetadata::parse_validated(&raw).is_err(),
                "expected invalid metadata to be rejected: {raw}"
            );
        }
    }

    #[test]
    fn parses_panic_fmt_metadata_kebab_and_snake_case_with_precedence() {
        let meta_kebab = parse_mires_metadata(&serde_json::json!({
            "mires": { "panic-fmt": "full" }
        }))
        .unwrap();
        assert_eq!(meta_kebab.panic_fmt, Some(PanicFmt::Full));

        let meta_snake = parse_mires_metadata(&serde_json::json!({
            "mires": { "panic_fmt": "full" }
        }))
        .unwrap();
        assert_eq!(meta_snake.panic_fmt, Some(PanicFmt::Full));

        // Release profile defaults to Minimal, metadata overrides to Full, CLI overrides metadata.
        let cli_release = BuildCliOptions {
            compile: SharedCompileOptions {
                profile: Some(ProfileSelection::Release),
                ..Default::default()
            },
            ..Default::default()
        };
        let cfg_meta = merge_config(
            &cli_release,
            &meta_snake,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg_meta.profile(), Profile::ReleaseSpeed);
        assert_eq!(cfg_meta.panic_fmt, PanicFmt::Full);

        let cli_override = BuildCliOptions {
            compile: SharedCompileOptions {
                profile: Some(ProfileSelection::Release),
                panic_fmt: Some(PanicFmt::Minimal),
                ..Default::default()
            },
            ..Default::default()
        };
        let cfg_cli = merge_config(
            &cli_override,
            &meta_snake,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg_cli.panic_fmt, PanicFmt::Minimal);
    }

    #[test]
    fn parses_ecma_target_metadata_kebab_and_snake_case_with_precedence() {
        let meta_kebab = parse_mires_metadata(&serde_json::json!({
            "mires": { "ecma-target": "2018" }
        }))
        .unwrap();
        assert_eq!(meta_kebab.ecma_target, Some(EcmaTarget::Es2018));

        let meta_snake = parse_mires_metadata(&serde_json::json!({
            "mires": { "ecma_target": "es2020" }
        }))
        .unwrap();
        assert_eq!(meta_snake.ecma_target, Some(EcmaTarget::Es2020));

        // Profile defaults when neither CLI nor metadata sets `ecma-target`.
        for (profile, expected) in [
            (Profile::Dev, EcmaTarget::Latest),
            (Profile::ReleaseFast, EcmaTarget::Es2020),
            (Profile::ReleaseSpeed, EcmaTarget::Es2020),
            (Profile::ReleaseSize, EcmaTarget::Es2018),
        ] {
            let cli = BuildCliOptions {
                compile: SharedCompileOptions {
                    profile: Some(ProfileSelection::Explicit {
                        profile,
                        cargo_release: profile.is_release(),
                    }),
                    ..Default::default()
                },
                ..Default::default()
            };
            let cfg = merge_config(
                &cli,
                &MiresMetadata::default(),
                Path::new("/ws"),
                Path::new("/ws/target"),
            )
            .unwrap();
            assert_eq!(cfg.ecma_target, expected, "{profile}");
        }

        // Metadata overrides profile default (`release-speed` default Es2020 -> Es2018).
        let cli_release = BuildCliOptions {
            compile: SharedCompileOptions {
                profile: Some(ProfileSelection::Release),
                ..Default::default()
            },
            ..Default::default()
        };
        let cfg_meta = merge_config(
            &cli_release,
            &meta_kebab,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg_meta.profile(), Profile::ReleaseSpeed);
        assert_eq!(cfg_meta.ecma_target, EcmaTarget::Es2018);

        // CLI overrides metadata (`meta=2018`, `cli=latest` -> `Latest`).
        let cli_override = BuildCliOptions {
            compile: SharedCompileOptions {
                profile: Some(ProfileSelection::Release),
                ..Default::default()
            },
            emit: BuildOverrides {
                ecma_target: Some(EcmaTarget::Latest),
                ..Default::default()
            },
            ..Default::default()
        };
        let cfg_cli = merge_config(
            &cli_override,
            &meta_kebab,
            Path::new("/ws"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(cfg_cli.ecma_target, EcmaTarget::Latest);
    }

    #[test]
    fn collects_dep_files_across_transitive_local_path_dependencies_only() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let ws =
            std::env::temp_dir().join(format!("cargo-mires-deps-{}-{nanos}", std::process::id()));
        let client = ws.join("client");
        let shared = ws.join("shared");
        let unused = ws.join("server");
        fs::create_dir_all(client.join("src")).unwrap();
        fs::create_dir_all(shared.join("src/nested")).unwrap();
        fs::create_dir_all(unused.join("src")).unwrap();

        fs::write(ws.join("Cargo.toml"), "[workspace]\n").unwrap();
        fs::write(ws.join("Cargo.lock"), "# lock\n").unwrap();
        fs::write(client.join("Cargo.toml"), "[package]\nname = \"client\"\n").unwrap();
        fs::write(client.join("src/lib.rs"), "").unwrap();
        fs::write(shared.join("Cargo.toml"), "[package]\nname = \"shared\"\n").unwrap();
        fs::write(shared.join("src/lib.rs"), "").unwrap();
        fs::write(shared.join("src/nested/model.rs"), "").unwrap();
        fs::write(unused.join("Cargo.toml"), "[package]\nname = \"server\"\n").unwrap();
        fs::write(unused.join("src/main.rs"), "").unwrap();

        let json = serde_json::json!({
            "packages": [
                {
                    "id": "client 0.1.0",
                    "source": null,
                    "manifest_path": client.join("Cargo.toml"),
                    "targets": [{ "src_path": client.join("src/lib.rs") }]
                },
                {
                    "id": "shared 0.1.0",
                    "source": null,
                    "manifest_path": shared.join("Cargo.toml"),
                    "targets": [{ "src_path": shared.join("src/lib.rs") }]
                },
                {
                    "id": "server 0.1.0",
                    "source": null,
                    "manifest_path": unused.join("Cargo.toml"),
                    "targets": [{ "src_path": unused.join("src/main.rs") }]
                },
                {
                    "id": "serde 1.0.0",
                    "source": "registry+https://github.com/rust-lang/crates.io-index",
                    "manifest_path": "/registry/serde/Cargo.toml",
                    "targets": []
                }
            ],
            "resolve": {
                "nodes": [
                    { "id": "client 0.1.0", "dependencies": ["shared 0.1.0", "serde 1.0.0"] },
                    { "id": "shared 0.1.0", "dependencies": [] },
                    { "id": "server 0.1.0", "dependencies": ["shared 0.1.0"] },
                    { "id": "serde 1.0.0", "dependencies": [] }
                ]
            },
            "workspace_root": ws
        });

        let dep_files =
            collect_dep_files_from_metadata_json(json.to_string().as_bytes(), "client 0.1.0")
                .unwrap();

        assert!(dep_files.contains(&ws.join("Cargo.toml")));
        assert!(dep_files.contains(&ws.join("Cargo.lock")));
        assert!(dep_files.contains(&client.join("Cargo.toml")));
        assert!(dep_files.contains(&client.join("src")));
        assert!(dep_files.contains(&client.join("src/lib.rs")));
        assert!(dep_files.contains(&shared.join("Cargo.toml")));
        assert!(dep_files.contains(&shared.join("src")));
        assert!(dep_files.contains(&shared.join("src/lib.rs")));
        assert!(dep_files.contains(&shared.join("src/nested")));
        assert!(dep_files.contains(&shared.join("src/nested/model.rs")));
        assert!(!dep_files.contains(&unused.join("Cargo.toml")));
        assert!(!dep_files.iter().any(|p| p.starts_with("/registry")));

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn metadata_cfgs_parse_merge_and_allow_cli_key_override() {
        let raw = serde_json::json!({
            "mires": {
                "cfgs": [
                    "web_client",
                    "getrandom_backend=\"unsupported\"",
                    "mode=\"ssr\""
                ]
            }
        });
        let meta = parse_mires_metadata(&raw).unwrap();
        assert_eq!(
            meta.cfgs,
            vec![
                CfgSpec::parse("web_client").unwrap(),
                CfgSpec::parse("getrandom_backend=\"unsupported\"").unwrap(),
                CfgSpec::parse("mode=\"ssr\"").unwrap(),
            ]
        );

        let cli = BuildCliOptions {
            compile: SharedCompileOptions {
                cfgs: vec![
                    CfgSpec::parse("mode=\"csr\"").unwrap(),
                    CfgSpec::parse("extra_flag").unwrap(),
                    CfgSpec::parse("web_client").unwrap(),
                ],
                ..Default::default()
            },
            ..Default::default()
        };
        let resolved =
            merge_config(&cli, &meta, Path::new("/ws/app"), Path::new("/ws/target")).unwrap();
        assert_eq!(
            resolved.cfgs,
            vec![
                CfgSpec::parse("web_client").unwrap(),
                CfgSpec::parse("getrandom_backend=\"unsupported\"").unwrap(),
                CfgSpec::parse("mode=\"csr\"").unwrap(),
                CfgSpec::parse("extra_flag").unwrap(),
            ]
        );

        // Repeated CLI values for the same key are both preserved while overriding metadata.
        let cli_repeated = BuildCliOptions {
            compile: SharedCompileOptions {
                cfgs: vec![
                    CfgSpec::parse("mode=\"a\"").unwrap(),
                    CfgSpec::parse("mode=\"b\"").unwrap(),
                ],
                ..Default::default()
            },
            ..Default::default()
        };
        let resolved_repeated = merge_config(
            &cli_repeated,
            &meta,
            Path::new("/ws/app"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(
            resolved_repeated.cfgs,
            vec![
                CfgSpec::parse("web_client").unwrap(),
                CfgSpec::parse("getrandom_backend=\"unsupported\"").unwrap(),
                CfgSpec::parse("mode=\"a\"").unwrap(),
                CfgSpec::parse("mode=\"b\"").unwrap(),
            ]
        );

        // Invalid cfg entry in `[package.metadata.mires].cfgs` fails with a config error.
        let err = parse_mires_metadata(&serde_json::json!({
            "mires": { "cfgs": ["not-valid-ident"] }
        }))
        .unwrap_err();
        assert!(
            err.to_string().contains("[package.metadata.mires].cfgs"),
            "{err}"
        );
    }

    #[test]
    fn try_load_sysroot_metadata_propagates_invalid_mires_metadata() {
        let dir =
            crate::util::TempDirGuard::create_unique(&std::env::temp_dir(), "bad-meta").unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/lib.rs"), "").unwrap();
        let manifest = dir.path().join("Cargo.toml");
        fs::write(
            &manifest,
            r#"[package]
name = "bad_meta_pkg"
version = "0.1.0"
edition = "2021"

[package.metadata.mires]
panic = "bogus"
"#,
        )
        .unwrap();

        let err = try_load_sysroot_metadata(Some(&manifest), None).unwrap_err();
        assert!(
            err.to_string().contains("[package.metadata.mires].panic"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn parses_and_merges_dev_esm_metadata_and_cli_overrides() {
        let snake = parse_mires_metadata(&serde_json::json!({
            "mires": { "dev_esm": true }
        }))
        .unwrap();
        assert_eq!(snake.dev_esm, Some(true));

        let kebab = parse_mires_metadata(&serde_json::json!({
            "mires": { "dev-esm": true }
        }))
        .unwrap();
        assert_eq!(kebab.dev_esm, Some(true));

        let from_meta = merge_config(
            &BuildCliOptions::default(),
            &snake,
            Path::new("/ws/app"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(
            from_meta.mode,
            BuildMode::Dev {
                cargo_release: false,
                dev_esm: true,
            }
        );

        let cli_disable = BuildCliOptions {
            emit: BuildOverrides {
                dev_esm: Some(false),
                ..Default::default()
            },
            ..Default::default()
        };
        let disabled = merge_config(
            &cli_disable,
            &snake,
            Path::new("/ws/app"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(
            disabled.mode,
            BuildMode::Dev {
                cargo_release: false,
                dev_esm: false,
            }
        );

        let cli_enable = BuildCliOptions {
            emit: BuildOverrides {
                dev_esm: Some(true),
                ..Default::default()
            },
            ..Default::default()
        };
        let enabled = merge_config(
            &cli_enable,
            &MiresMetadata::default(),
            Path::new("/ws/app"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert_eq!(
            enabled.mode,
            BuildMode::Dev {
                cargo_release: false,
                dev_esm: true,
            }
        );
    }

    #[test]
    fn boundary_checks_defaults_true_in_release_and_npm_keeps_source_map_default_true() {
        let cli_rel_npm = BuildCliOptions {
            compile: SharedCompileOptions {
                profile: Some(ProfileSelection::Release),
                ..Default::default()
            },
            emit: BuildOverrides {
                npm: Some(true),
                ..Default::default()
            },
            ..Default::default()
        };
        let cfg = merge_config(
            &cli_rel_npm,
            &MiresMetadata::default(),
            Path::new("/ws/app"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert!(
            cfg.boundary_checks,
            "boundary_checks must default true in release"
        );
        assert!(cfg.source_map, "--npm must default source_map to true");

        let meta = parse_mires_metadata(&serde_json::json!({
            "mires": {
                "boundary-checks": false,
                "npm": {
                    "publish-config": { "access": "public", "provenance": true },
                    "bin": { "my-cli": "./cli.mjs" },
                    "engines": { "node": ">=18" }
                },
                "bindgen": {
                    "src/bindings/marked.rs": {
                        "package": "marked",
                        "include": ["marked"],
                        "react": false,
                        "use-mires-web": true,
                        "ts-resolve": true
                    }
                }
            }
        }))
        .unwrap();
        assert_eq!(meta.boundary_checks, Some(false));
        let cfg2 = merge_config(
            &BuildCliOptions::default(),
            &meta,
            Path::new("/ws/app"),
            Path::new("/ws/target"),
        )
        .unwrap();
        assert!(!cfg2.boundary_checks);
        let npm_cfg = cfg2.npm.as_ref().expect("npm enabled");
        assert_eq!(
            npm_cfg.publish_config.get("access"),
            Some(&JsonScalar::String("public".to_owned()))
        );
        assert_eq!(
            npm_cfg.publish_config.get("provenance"),
            Some(&JsonScalar::Bool(true))
        );
        assert_eq!(
            npm_cfg.bin,
            Some(NpmBinMetadata::Map(BTreeMap::from([(
                "my-cli".to_owned(),
                "./cli.mjs".to_owned()
            )])))
        );
        assert_eq!(
            npm_cfg.engines,
            BTreeMap::from([("node".to_owned(), ">=18".to_owned())])
        );
        let bg = meta
            .bindgen
            .get("src/bindings/marked.rs")
            .expect("bindgen entry");
        assert_eq!(bg.package, "marked");
        assert_eq!(bg.include, vec!["marked".to_owned()]);
        assert!(bg.use_mires_web);
        assert_eq!(bg.ts_resolve, Some(true));

        // Invalid bindgen entries are rejected.
        assert!(parse_mires_metadata(&serde_json::json!({
            "mires": { "bindgen": { "../escape.rs": { "package": "marked" } } }
        }))
        .is_err());
        assert!(parse_mires_metadata(&serde_json::json!({
            "mires": { "bindgen": { "src/a.rs": { "package": "" } } }
        }))
        .is_err());
    }
}
