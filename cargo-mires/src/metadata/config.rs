//! Validated `[package.metadata.mires]` schema and resolved build/check configuration types.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use mires_config::SafeRelPath;
use serde::{Deserialize, Serialize};

use crate::cli::{
    normalize_reexport_crate, CfgSpec, ChunkSpec, DiscoverChunks, EcmaTarget, MessageFormat,
    OutputFormat, PanicFmt, PanicMode, Profile, RuntimeDelivery, RuntimeMode, UseClientMode,
};
use crate::error::{MiresError, Result};

use super::resolve::upsert_chunk;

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
    /// True when the package declares a Cargo `custom-build` target (`build.rs` or explicit
    /// `package.build`) or has a `build.rs` file in `manifest_dir`.
    pub has_build_script: bool,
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
#[expect(
    clippy::struct_excessive_bools,
    reason = "Cargo.toml metadata serde schema with orthogonal bindgen boolean flags"
)]
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
pub struct BindgenEntryMetadata {
    pub package: String,
    #[serde(default)]
    pub module: Option<String>,
    #[serde(default, alias = "js_dir")]
    pub js_dir: Option<String>,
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

/// Package metadata required by `cargo mires bindgen` (both single-shot and `--sync`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BindgenMetadata {
    pub manifest_dir: PathBuf,
    /// Optional JS/TS project root resolved from `[package.metadata.mires].js-dir`.
    pub js_dir: Option<PathBuf>,
    pub entries: BTreeMap<String, BindgenEntryMetadata>,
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
    pub use_client: UseClientMode,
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
    /// Optional JS/TS project root resolved from `[package.metadata.mires].js-dir`.
    pub js_dir: Option<PathBuf>,
    /// Transitive local dependency files captured when metadata was loaded with full graph
    /// (`--message-format=json`), avoiding a duplicate `cargo metadata` invocation.
    pub dep_files: Vec<PathBuf>,
    /// Manifest directories of all local packages reported by `cargo metadata`, used to detect
    /// nested Cargo packages residing inside another crate's directory.
    pub workspace_package_dirs: Vec<PathBuf>,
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
    pub use_client: Option<UseClientMode>,
    pub profile: Option<Profile>,
    pub ecma_target: Option<EcmaTarget>,
    pub out_dir: Option<String>,
    pub js_dir: Option<String>,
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
    use_client: Option<RawUseClientMetadata>,
    profile: Option<String>,
    #[serde(alias = "ecma_target")]
    ecma_target: Option<String>,
    #[serde(alias = "out_dir")]
    out_dir: Option<String>,
    #[serde(alias = "js_dir")]
    js_dir: Option<String>,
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

/// Flexible `use-client` specification in `[package.metadata.mires]`.
///
/// Accepts either a boolean (`use-client = true` / `false`) or a mode string
/// (`use-client = "auto"` / `"always"` / `"off"`).
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(untagged)]
enum RawUseClientMetadata {
    Bool(bool),
    Mode(String),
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

        if let Some(js_dir) = &self.js_dir {
            if js_dir.trim().is_empty() {
                return Err(MiresError::Config(
                    "invalid `[package.metadata.mires].js-dir`: value must not be empty".to_owned(),
                ));
            }
        }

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
            if let Some(js_dir) = &entry.js_dir {
                if js_dir.trim().is_empty() {
                    return Err(MiresError::Config(format!(
                        "invalid `[package.metadata.mires.bindgen.{out_rel}].js-dir`: value must not be empty"
                    )));
                }
            }
        }

        let use_client = match self.use_client {
            None => None,
            Some(RawUseClientMetadata::Bool(true)) => Some(UseClientMode::Always),
            Some(RawUseClientMetadata::Bool(false)) => Some(UseClientMode::Off),
            Some(RawUseClientMetadata::Mode(raw)) => {
                let parsed = UseClientMode::parse(&raw).ok_or_else(|| {
                    MiresError::Config(format!(
                        "invalid `[package.metadata.mires].use-client` value `{raw}` \
                         (expected `true`, `false`, `\"auto\"`, `\"always\"`, or `\"off\"`)"
                    ))
                })?;
                Some(parsed)
            }
        };

        Ok(MiresMetadata {
            format,
            dev_esm: self.dev_esm,
            runtime,
            dts: self.dts,
            source_map: self.source_map,
            boundary_checks: self.boundary_checks,
            use_client,
            profile,
            ecma_target,
            out_dir: self.out_dir,
            js_dir: self.js_dir,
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

/// Resolve a relative directory against `base` using native path joins and normalize `.` / `..`
/// segments lexically without requiring the target directory to exist.
#[must_use]
pub(crate) fn resolve_relative_dir(base: &Path, raw: &Path) -> PathBuf {
    let combined = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        base.join(raw)
    };
    normalize_lexical_path(&combined)
}

/// Normalize `.` and `..` segments lexically for both absolute and relative paths.
#[must_use]
pub(crate) fn normalize_lexical_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                Some(Component::ParentDir | Component::CurDir) | None => {
                    out.push(comp.as_os_str());
                }
            },
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

/// Extract and validate `[package.metadata.mires]` from the package's `metadata` JSON value.
pub fn parse_mires_metadata(metadata: &serde_json::Value) -> Result<MiresMetadata> {
    MiresMetadata::parse_validated(metadata)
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
