//! CLI option structs, typed option enums, and argument value parsers.

use std::fmt;
use std::path::PathBuf;

use mires_config::{
    is_valid_cfg_ident, CfgSpec, ChunkSpec, DiscoverChunks, EcmaTarget, Edition, MinifyMode,
    Modules as OutputFormat, PanicFmt, PanicMode, Profile, RuntimeMode, Sha256Hex,
};

use crate::error::{MiresError, Result};

/// Output message format for `cargo mires build`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MessageFormat {
    #[default]
    Human,
    Json,
}

impl MessageFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::Json => "json",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "human" => Some(Self::Human),
            "json" => Some(Self::Json),
            _ => None,
        }
    }
}

impl fmt::Display for MessageFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Combined `--release` / `--profile <PROFILE>` CLI selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProfileSelection {
    /// `--release` passed without an explicit `--profile`.
    Release,
    /// Explicit `--profile <PROFILE>` (with `cargo_release = true` when `--release` was also
    /// passed or `profile.is_release()`).
    Explicit {
        profile: Profile,
        cargo_release: bool,
    },
}

impl ProfileSelection {
    /// Record `--release` into a CLI profile selection slot.
    pub fn merge_release(slot: &mut Option<Self>) {
        *slot = Some(match *slot {
            None | Some(Self::Release) => Self::Release,
            Some(Self::Explicit { profile, .. }) => Self::Explicit {
                profile,
                cargo_release: true,
            },
        });
    }

    /// Record `--profile <profile>` into a CLI profile selection slot.
    pub fn merge_profile(slot: &mut Option<Self>, profile: Profile) {
        let had_release = matches!(
            *slot,
            Some(
                Self::Release
                    | Self::Explicit {
                        cargo_release: true,
                        ..
                    }
            )
        );
        *slot = Some(Self::Explicit {
            profile,
            cargo_release: had_release || profile.is_release(),
        });
    }

    /// Resolve `(effective_profile, cargo_release)` against optional `[package.metadata.mires]`
    /// profile metadata.
    #[must_use]
    pub fn resolve_with_metadata(
        selection: Option<Self>,
        meta_profile: Option<Profile>,
    ) -> (Profile, bool) {
        match selection {
            Some(Self::Explicit {
                profile,
                cargo_release,
            }) => (profile, cargo_release || profile.is_release()),
            Some(Self::Release) => {
                let profile = match meta_profile {
                    Some(p) if p.is_release() => p,
                    _ => Profile::ReleaseSpeed,
                };
                (profile, true)
            }
            None => {
                let profile = meta_profile.unwrap_or(Profile::Dev);
                (profile, profile.is_release())
            }
        }
    }

    /// Resolve a concrete profile with a default fallback when neither `--release` nor `--profile`
    /// was supplied (used by `compile`).
    #[must_use]
    pub fn resolve_with_default(selection: Option<Self>, default: Profile) -> Profile {
        match selection {
            Some(Self::Explicit { profile, .. }) => profile,
            Some(Self::Release) => Profile::ReleaseSpeed,
            None => default,
        }
    }

    /// Resolve an optional profile override (used by `link`).
    #[must_use]
    pub fn resolve_optional(selection: Option<Self>) -> Option<Profile> {
        match selection {
            Some(Self::Explicit { profile, .. }) => Some(profile),
            Some(Self::Release) => Some(Profile::ReleaseSpeed),
            None => None,
        }
    }
}

/// Parse a strict `--chunk <name>:<entry>` CLI specification into [`ChunkSpec`].
pub fn parse_chunk_spec(raw: &str) -> Result<ChunkSpec> {
    ChunkSpec::parse_pair(raw).ok_or_else(|| {
        MiresError::Cli(format!(
            "invalid value `{raw}` for `--chunk` (expected `<name>:<entry>`)"
        ))
    })
}

/// Parsed `--extern <name>=<path>` argument for `cargo mires compile`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExternArg {
    pub name: String,
    pub path: PathBuf,
}

impl ExternArg {
    /// Parse and validate `<name>=<path>`.
    pub fn parse(raw: &str) -> Result<Self> {
        let Some((name, path)) = raw.split_once('=') else {
            return Err(MiresError::Cli(format!(
                "invalid value `{raw}` for `--extern` (expected `<name>=<path>`)"
            )));
        };
        if !is_valid_cfg_ident(name.trim()) || path.trim().is_empty() {
            return Err(MiresError::Cli(format!(
                "invalid value `{raw}` for `--extern` (expected `<name>=<path>`)"
            )));
        }
        Ok(Self {
            name: name.trim().to_owned(),
            path: PathBuf::from(path),
        })
    }
}

impl fmt::Display for ExternArg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}={}", self.name, self.path.display())
    }
}

/// Validate and parse a `--cfg <SPEC>` value (e.g. `client_mode` or `foo="bar"`) into [`CfgSpec`].
pub fn parse_cfg_spec(raw: &str) -> Result<CfgSpec> {
    CfgSpec::parse(raw).map_err(|err| MiresError::Cli(format!("option `--cfg`: {err}")))
}

/// Validate and normalize a `--reexport <CRATE>` / `[package.metadata.mires].reexport` crate name.
///
/// Accepts Cargo package or crate names (e.g. `shared-models` or `shared_models`) and normalizes
/// hyphens (`-`) to underscores (`_`) to match Rust crate identifiers.
pub fn normalize_reexport_crate(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('-') || trimmed.ends_with('-') {
        return None;
    }
    let normalized = trimmed.replace('-', "_");
    is_valid_cfg_ident(&normalized).then_some(normalized)
}

/// Explicit Cargo target selection from CLI flags.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum TargetSelection {
    #[default]
    Auto,
    Lib,
    Bin(String),
}

/// Package selection scope for `cargo mires test` (makes `--workspace` + `-p` unrepresentable).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum PackageScope {
    #[default]
    Default,
    Package(String),
    Workspace,
}

impl PackageScope {
    pub fn package_name(&self) -> Option<&str> {
        match self {
            Self::Package(name) => Some(name.as_str()),
            Self::Default | Self::Workspace => None,
        }
    }
}

/// Differential parity testing mode for `cargo mires test` (makes `--compare-stdout` imply `--diff`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DiffMode {
    #[default]
    None,
    Outcomes,
    OutcomesAndStdout,
}

/// Source for `cargo mires setup` (makes `--from-archive` + `--url` unrepresentable).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SetupSource {
    Download { url: Option<String> },
    LocalArchive(PathBuf),
}

impl Default for SetupSource {
    fn default() -> Self {
        Self::Download { url: None }
    }
}

/// Cleanup scope for `cargo mires toolchain clean` (makes `--all` + `--version` unrepresentable).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum CleanScope {
    #[default]
    TempOnly,
    All,
    Version(String),
}

/// Binding target scope for `cargo mires bindgen` (makes `--global` + `--module` unrepresentable).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum BindgenTarget {
    #[default]
    Auto,
    Global,
    Module(String),
}

/// JavaScript runtime engine for executing tests in `cargo mires test`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TestJsRuntime {
    #[default]
    Node,
    Bun,
    Deno,
}

impl TestJsRuntime {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Node => "node",
            Self::Bun => "bun",
            Self::Deno => "deno",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "node" => Some(Self::Node),
            "bun" => Some(Self::Bun),
            "deno" => Some(Self::Deno),
            _ => None,
        }
    }
}

impl fmt::Display for TestJsRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Cargo workspace, package, target, and feature selection flags shared by Cargo-backed commands.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CargoSelection {
    pub package: Option<String>,
    pub manifest_path: Option<PathBuf>,
    pub target_selection: TargetSelection,
    pub features: Vec<String>,
    pub all_features: bool,
    pub no_default_features: bool,
    pub target_dir: Option<PathBuf>,
}

/// Shared compiler and toolchain flags accepted by `check`, `build`, and `watch`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SharedCompileOptions {
    pub profile: Option<ProfileSelection>,
    pub panic: Option<PanicMode>,
    pub panic_fmt: Option<PanicFmt>,
    pub cfgs: Vec<CfgSpec>,
    pub mires_root: Option<PathBuf>,
    pub verbose: bool,
}

/// CLI options for `cargo mires check`.
///
/// Build/emit-only options (`--out-dir`, `--dts`, `--source-map`, `--runtime`, `--chunk`,
/// `--npm`, etc.) are structurally unrepresentable in `check` mode.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CheckCliOptions {
    pub cargo: CargoSelection,
    pub compile: SharedCompileOptions,
}

/// Controls automatic `"use client";` directive emission and RSC client/server splitting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum UseClientMode {
    /// Disabled (`--no-use-client`, `--use-client=false`, `use-client = false`).
    #[default]
    Off,
    /// Auto-detect client boundaries (`--use-client=auto`, `use-client = "auto"`):
    /// runs `MIRES_RSC_SPLIT=1` and tags only modules with client boundaries or React client
    /// imports, keeping pure-Rust crates as Server Components.
    Auto,
    /// Always tag single-entry builds (`--use-client`, `--use-client=always`, `--use-client=true`,
    /// `use-client = true`): runs `MIRES_RSC_SPLIT=1` and unconditionally emits `"use client";`
    /// on single-entry builds (unless importing `react-dom/server` or already split).
    Always,
}

impl UseClientMode {
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "always" | "true" | "on" | "1" => Some(Self::Always),
            "auto" => Some(Self::Auto),
            "off" | "false" | "0" => Some(Self::Off),
            _ => None,
        }
    }
}

/// Raw CLI overrides specific to JavaScript emission and artifact publication (`build`, `watch`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BuildOverrides {
    pub ecma_target: Option<EcmaTarget>,
    pub debug_names: bool,
    pub format: Option<OutputFormat>,
    pub dev_esm: Option<bool>,
    pub runtime: Option<RuntimeMode>,
    pub shim_module: Option<String>,
    pub out_dir: Option<PathBuf>,
    pub dts: Option<bool>,
    pub source_map: Option<bool>,
    pub boundary_checks: Option<bool>,
    pub use_client: Option<UseClientMode>,
    pub use_client_default: Option<UseClientMode>,
    pub npm: Option<bool>,
    pub reexport: Vec<String>,
    pub chunks: Vec<ChunkSpec>,
    pub shared_chunk: Option<String>,
    pub discover_chunks: Option<DiscoverChunks>,
    pub message_format: Option<MessageFormat>,
    pub react_report: bool,
    pub verify: bool,
}

/// CLI options for `cargo mires build` and `cargo mires watch`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BuildCliOptions {
    pub cargo: CargoSelection,
    pub compile: SharedCompileOptions,
    pub emit: BuildOverrides,
}

/// CLI options for `cargo mires pack [--verify] [build flags...]`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PackCliOptions {
    pub build: BuildCliOptions,
}

/// Explicit Cargo test target selection flags for `cargo mires test`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TestTargetFilter {
    pub lib: bool,
    pub tests: bool,
    pub bins: bool,
    pub test_names: Vec<String>,
    pub bin_names: Vec<String>,
}

/// CLI options for `cargo mires test`.
#[expect(
    clippy::struct_excessive_bools,
    reason = "CLI flag struct with orthogonal Cargo feature, execution, DOM, and verbosity toggles"
)]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TestCliOptions {
    pub scope: PackageScope,
    pub manifest_path: Option<PathBuf>,
    pub profile: Option<ProfileSelection>,
    pub ecma_target: Option<EcmaTarget>,
    pub panic: Option<PanicMode>,
    pub panic_fmt: Option<PanicFmt>,
    pub mires_root: Option<PathBuf>,
    pub features: Vec<String>,
    pub all_features: bool,
    pub no_default_features: bool,
    pub target_dir: Option<PathBuf>,
    pub cfgs: Vec<CfgSpec>,
    pub targets: TestTargetFilter,
    pub no_run: bool,
    pub diff_mode: DiffMode,
    pub runtime: TestJsRuntime,
    pub dom: bool,
    pub fixture_fs: Vec<PathBuf>,
    pub verbose: bool,
    pub filters: Vec<String>,
    pub harness_args: Vec<String>,
}

/// CLI options for `cargo mires sysroot`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SysrootCliOptions {
    pub clean: bool,
    pub print_path: bool,
    pub profile: Option<ProfileSelection>,
    pub panic: Option<PanicMode>,
    pub panic_fmt: Option<PanicFmt>,
    pub rust_opt_level: Option<mires_config::RustOptLevel>,
    pub mires_root: Option<PathBuf>,
    pub manifest_path: Option<PathBuf>,
    pub package: Option<String>,
    pub verbose: bool,
}

/// CLI options for `cargo mires setup`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SetupCliOptions {
    pub version: Option<String>,
    pub source: SetupSource,
    pub sha256: Option<Sha256Hex>,
    pub no_rustup: bool,
    pub force: bool,
    pub verbose: bool,
}

/// CLI options for `cargo mires toolchain path`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ToolchainPathOptions {
    pub mires_root: Option<PathBuf>,
}

/// CLI options for `cargo mires toolchain clean`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ToolchainCleanOptions {
    pub scope: CleanScope,
}

/// CLI options for `cargo mires toolchain package`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolchainPackageOptions {
    pub out: PathBuf,
    pub mires_root: Option<PathBuf>,
    pub version: Option<String>,
    pub host: Option<String>,
    pub include_cli: bool,
    pub no_sysroots: bool,
    pub verbose: bool,
}

/// Subcommands under `cargo mires toolchain`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ToolchainCliCommand {
    List,
    Path(ToolchainPathOptions),
    Clean(ToolchainCleanOptions),
    Package(ToolchainPackageOptions),
}

/// CLI options for `cargo mires compile <input.rs>`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CompileCliOptions {
    pub input: PathBuf,
    pub out: Option<PathBuf>,
    pub profile: Option<ProfileSelection>,
    pub ecma_target: Option<EcmaTarget>,
    pub format: Option<OutputFormat>,
    pub runtime: Option<RuntimeMode>,
    pub shim_module: Option<String>,
    pub dts: Option<bool>,
    pub source_map: Option<bool>,
    pub boundary_checks: Option<bool>,
    pub debug_names: bool,
    pub panic: Option<PanicMode>,
    pub panic_fmt: Option<PanicFmt>,
    pub externs: Vec<ExternArg>,
    pub search_dirs: Vec<PathBuf>,
    pub edition: Option<Edition>,
    pub cfgs: Vec<CfgSpec>,
    pub crate_name: Option<String>,
    pub mires_root: Option<PathBuf>,
    pub message_format: Option<MessageFormat>,
    pub verbose: bool,
}

/// CLI options for `cargo mires link` (direct relinking of `.o` / `.rlib` artifacts).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LinkCliOptions {
    pub out: PathBuf,
    pub objects: Vec<PathBuf>,
    pub rlibs: Vec<PathBuf>,
    pub roots: Vec<String>,
    pub chunks: Vec<ChunkSpec>,
    pub format: Option<OutputFormat>,
    pub runtime: Option<RuntimeMode>,
    pub shim_module: Option<String>,
    pub profile: Option<ProfileSelection>,
    pub ecma_target: Option<EcmaTarget>,
    pub opt: Option<bool>,
    pub minify: Option<MinifyMode>,
    pub dts: Option<bool>,
    pub source_map: Option<bool>,
    pub test_main: Option<String>,
    pub mires_root: Option<PathBuf>,
    pub verbose: bool,
}

/// Project template supported by `cargo mires new` and `cargo mires init`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ScaffoldTemplate {
    #[default]
    Lib,
    ViteReact,
    Fullstack,
    Nextjs,
    Esbuild,
}

impl ScaffoldTemplate {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lib => "lib",
            Self::ViteReact => "vite-react",
            Self::Fullstack => "fullstack",
            Self::Nextjs => "nextjs",
            Self::Esbuild => "esbuild",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "lib" => Some(Self::Lib),
            "vite-react" | "react" => Some(Self::ViteReact),
            "fullstack" => Some(Self::Fullstack),
            "nextjs" | "next" => Some(Self::Nextjs),
            "esbuild" => Some(Self::Esbuild),
            _ => None,
        }
    }
}

impl fmt::Display for ScaffoldTemplate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Scaffolding mode distinguishing `cargo mires new` from `cargo mires init`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScaffoldMode {
    New,
    Init,
}

/// CLI options for `cargo mires new` and `cargo mires init`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScaffoldCliOptions {
    pub mode: ScaffoldMode,
    pub path: PathBuf,
    pub name: Option<String>,
    pub template: ScaffoldTemplate,
    pub mires_path: Option<PathBuf>,
    pub ssr: bool,
    pub force: bool,
}

/// CLI options for `cargo mires bindgen` (TypeScript `.d.ts` → `js_bindings!` generator).
#[expect(
    clippy::struct_excessive_bools,
    reason = "CLI flag struct with orthogonal bindgen emission, resolution, and mode toggles"
)]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BindgenCliOptions {
    pub input: String,
    pub output: Option<PathBuf>,
    pub target: BindgenTarget,
    pub include: Vec<String>,
    pub use_mires_web: bool,
    pub use_mires_react: bool,
    pub ts_resolve: Option<bool>,
    pub no_follow: bool,
    pub no_header: bool,
    pub strict: bool,
    pub check: bool,
    pub sync: bool,
    pub save: bool,
    pub manifest_path: Option<PathBuf>,
    pub package: Option<String>,
    pub js_dir: Option<PathBuf>,
}

/// Configuration for `cargo mires add --init-rust` (makes `--name` and `--example`
/// unrepresentable without `--init-rust`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AddInitRustOptions {
    pub name: Option<String>,
    pub example: bool,
}

/// CLI options for `cargo mires add` (integrate Mires into an existing project).
#[expect(
    clippy::struct_excessive_bools,
    reason = "CLI flag struct with orthogonal framework, bundler, and dry-run toggles"
)]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AddCliOptions {
    pub path: PathBuf,
    pub js_dir: Option<PathBuf>,
    pub init_rust: Option<AddInitRustOptions>,
    pub react: bool,
    pub vite: bool,
    pub nextjs: bool,
    pub esbuild: bool,
    pub mires_path: Option<PathBuf>,
    pub dry_run: bool,
}

/// Ambient `mires-env.d.ts` shim destination override for `cargo mires types`
/// (makes `--out` + `--js-dir` unrepresentable).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum TypesShimTarget {
    /// Resolve from `[package.metadata.mires].js-dir` or upward JS/TS project discovery.
    #[default]
    Auto,
    /// Explicit shim file path (`-o` / `--out <PATH>`).
    Out(PathBuf),
    /// Explicit JS/TS project directory (`--js-dir <DIR>`).
    JsDir(PathBuf),
}

/// CLI options for `cargo mires types` (emit `.d.mts` and `mires-env.d.ts` without a bundler run).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TypesCliOptions {
    pub cargo: CargoSelection,
    pub shim_target: TypesShimTarget,
    pub no_shim: bool,
    pub virtual_id: String,
    pub out_dir: Option<PathBuf>,
    pub mires_root: Option<PathBuf>,
    pub profile: Option<ProfileSelection>,
    pub cfgs: Vec<CfgSpec>,
    pub reexport: Vec<String>,
    pub verbose: bool,
}

impl Default for TypesCliOptions {
    fn default() -> Self {
        Self {
            cargo: CargoSelection::default(),
            shim_target: TypesShimTarget::Auto,
            no_shim: false,
            virtual_id: "virtual:mires".to_owned(),
            out_dir: None,
            mires_root: None,
            profile: None,
            cfgs: Vec::new(),
            reexport: Vec::new(),
            verbose: false,
        }
    }
}

/// CLI options for `cargo mires doctor`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DoctorCliOptions {
    pub manifest_path: Option<PathBuf>,
    pub package: Option<String>,
    pub js_dir: Option<PathBuf>,
    pub mires_root: Option<PathBuf>,
    pub project: bool,
    pub json: bool,
}

/// Parsed top-level command.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Command {
    Build(BuildCliOptions),
    Pack(PackCliOptions),
    Check(CheckCliOptions),
    Compile(CompileCliOptions),
    Link(LinkCliOptions),
    Test(TestCliOptions),
    Watch(BuildCliOptions),
    Sysroot(SysrootCliOptions),
    Setup(SetupCliOptions),
    Toolchain(ToolchainCliCommand),
    Bindgen(BindgenCliOptions),
    Scaffold(ScaffoldCliOptions),
    Add(AddCliOptions),
    Types(TypesCliOptions),
    Doctor(DoctorCliOptions),
    Help(Option<String>),
    Version,
}
