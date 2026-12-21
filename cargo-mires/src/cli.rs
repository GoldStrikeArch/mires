//! Command-line argument parsing and core configuration types for `cargo-mires`.

use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;

pub use mires_config::{
    is_valid_cfg_ident, CfgSpec, ChunkSpec, DiscoverChunks, EcmaTarget, Edition, MinifyMode,
    Modules as OutputFormat, PanicFmt, PanicMode, Profile, RuntimeDelivery, RuntimeMode, Sha256Hex,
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
    pub use_client: Option<bool>,
    pub npm: Option<bool>,
    pub reexport: Vec<String>,
    pub chunks: Vec<ChunkSpec>,
    pub shared_chunk: Option<String>,
    pub discover_chunks: Option<DiscoverChunks>,
    pub message_format: Option<MessageFormat>,
    pub react_report: bool,
}

/// CLI options for `cargo mires build` and `cargo mires watch`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BuildCliOptions {
    pub cargo: CargoSelection,
    pub compile: SharedCompileOptions,
    pub emit: BuildOverrides,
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
    pub manifest_path: Option<PathBuf>,
    pub package: Option<String>,
}

/// CLI options for `cargo mires add` (integrate Mires into an existing project).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AddCliOptions {
    pub path: PathBuf,
    pub react: bool,
    pub vite: bool,
    pub nextjs: bool,
    pub esbuild: bool,
    pub mires_path: Option<PathBuf>,
    pub dry_run: bool,
}

impl Default for AddCliOptions {
    fn default() -> Self {
        Self {
            path: PathBuf::from("."),
            react: false,
            vite: false,
            nextjs: false,
            esbuild: false,
            mires_path: None,
            dry_run: false,
        }
    }
}

/// CLI options for `cargo mires types` (emit `.d.mts` and `mires-env.d.ts` without a bundler run).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TypesCliOptions {
    pub package: Option<String>,
    pub manifest_path: Option<PathBuf>,
    pub target_selection: TargetSelection,
    pub out: Option<PathBuf>,
    pub no_shim: bool,
    pub virtual_id: String,
    pub out_dir: Option<PathBuf>,
    pub target_dir: Option<PathBuf>,
    pub mires_root: Option<PathBuf>,
    pub profile: Option<ProfileSelection>,
    pub features: Vec<String>,
    pub all_features: bool,
    pub no_default_features: bool,
    pub cfgs: Vec<CfgSpec>,
    pub reexport: Vec<String>,
    pub verbose: bool,
}

impl Default for TypesCliOptions {
    fn default() -> Self {
        Self {
            package: None,
            manifest_path: None,
            target_selection: TargetSelection::Auto,
            out: None,
            no_shim: false,
            virtual_id: "virtual:mires".to_owned(),
            out_dir: None,
            target_dir: None,
            mires_root: None,
            profile: None,
            features: Vec::new(),
            all_features: false,
            no_default_features: false,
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
    pub mires_root: Option<PathBuf>,
    pub project: bool,
    pub json: bool,
}

/// Parsed top-level command.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Command {
    Build(BuildCliOptions),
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

/// Parse process arguments (including `argv[0]` and an optional Cargo `mires` subcommand token).
pub fn parse_args<I, T>(args: I) -> Result<Command>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString>,
{
    let raw: Vec<String> = args
        .into_iter()
        .skip(1)
        .map(|arg| arg.into().to_string_lossy().into_owned())
        .collect();

    let slice = match raw.first().map(String::as_str) {
        Some("mires") => &raw[1..],
        _ => &raw[..],
    };

    let Some((first, rest)) = slice.split_first() else {
        return Ok(Command::Help(None));
    };

    match first.as_str() {
        "-h" | "--help" => Ok(Command::Help(None)),
        "help" => Ok(Command::Help(rest.first().cloned())),
        "-V" | "--version" => Ok(Command::Version),
        "build" => finish_subcommand(
            "build",
            parse_build_or_watch("build", true, rest),
            Command::Build,
        ),
        "check" => finish_subcommand("check", parse_check(rest), Command::Check),
        "compile" => finish_subcommand("compile", parse_compile(rest), Command::Compile),
        "link" => finish_subcommand("link", parse_link(rest), Command::Link),
        "test" => finish_subcommand("test", parse_test(rest), Command::Test),
        "watch" => finish_subcommand(
            "watch",
            parse_build_or_watch("watch", false, rest),
            Command::Watch,
        ),
        "sysroot" => finish_subcommand("sysroot", parse_sysroot(rest), Command::Sysroot),
        "setup" => finish_subcommand("setup", parse_setup(rest), Command::Setup),
        "toolchain" => finish_subcommand("toolchain", parse_toolchain(rest), Command::Toolchain),
        "bindgen" => finish_subcommand("bindgen", parse_bindgen(rest), Command::Bindgen),
        "new" => finish_subcommand(
            "new",
            parse_scaffold(ScaffoldMode::New, rest),
            Command::Scaffold,
        ),
        "init" => finish_subcommand(
            "init",
            parse_scaffold(ScaffoldMode::Init, rest),
            Command::Scaffold,
        ),
        "add" => finish_subcommand("add", parse_add(rest), Command::Add),
        "types" => finish_subcommand("types", parse_types(rest), Command::Types),
        "doctor" => finish_subcommand("doctor", parse_doctor(rest), Command::Doctor),
        other => Err(MiresError::Cli(format!(
            "unknown subcommand `{other}` (expected `new`, `init`, `add`, `build`, `check`, `types`, `compile`, `link`, `test`, `watch`, `sysroot`, `setup`, `toolchain`, `bindgen`, or `doctor`)"
        ))),
    }
}

enum ParsedSubcommand<T> {
    Help,
    Opts(T),
}

fn finish_subcommand<T>(
    topic: &'static str,
    parsed: Result<ParsedSubcommand<T>>,
    wrap: fn(T) -> Command,
) -> Result<Command> {
    parsed.map(|p| match p {
        ParsedSubcommand::Help => Command::Help(Some(topic.to_owned())),
        ParsedSubcommand::Opts(opts) => wrap(opts),
    })
}

/// Cursor over a subcommand's CLI arguments with typed value extraction helpers.
struct ArgParser<'a> {
    args: &'a [String],
    index: usize,
}

impl<'a> ArgParser<'a> {
    const fn new(args: &'a [String]) -> Self {
        Self { args, index: 0 }
    }

    fn next_arg(&mut self) -> Option<&'a str> {
        let arg = self.args.get(self.index)?;
        self.index += 1;
        Some(arg.as_str())
    }

    fn remaining(&self) -> &'a [String] {
        &self.args[self.index..]
    }

    fn take_value(&mut self, flag: &str, inline_value: Option<&str>) -> Result<String> {
        if let Some(value) = inline_value {
            if value.is_empty() {
                return Err(MiresError::Cli(format!(
                    "option `{flag}` requires a non-empty value"
                )));
            }
            return Ok(value.to_owned());
        }
        let Some(value) = self.args.get(self.index) else {
            return Err(MiresError::Cli(format!("option `{flag}` requires a value")));
        };
        self.index += 1;
        Ok(value.clone())
    }

    fn take_path(&mut self, flag: &str, inline_value: Option<&str>) -> Result<PathBuf> {
        Ok(PathBuf::from(self.take_value(flag, inline_value)?))
    }

    fn take_non_empty(
        &mut self,
        flag: &str,
        inline_value: Option<&str>,
        what: &str,
    ) -> Result<String> {
        let raw = self.take_value(flag, inline_value)?;
        if raw.trim().is_empty() {
            return Err(MiresError::Cli(format!(
                "option `{flag}` requires a non-empty {what}"
            )));
        }
        Ok(raw)
    }

    fn take_enum<T>(
        &mut self,
        flag: &str,
        inline_value: Option<&str>,
        parse: fn(&str) -> Option<T>,
        expected: &str,
    ) -> Result<T> {
        let raw = self.take_value(flag, inline_value)?;
        parse(&raw).ok_or_else(|| {
            MiresError::Cli(format!(
                "invalid value `{raw}` for `{flag}` (expected {expected})"
            ))
        })
    }
}

/// Mutable slot bindings for CLI flags shared across `build`/`check`/`watch`, `compile`, `link`,
/// `test`, and `sysroot`.
///
/// Only slots populated with `Some(...)` are accepted for the active subcommand; any other flag
/// returns `Ok(false)` so the subcommand parser handles it or reports an unknown option.
#[derive(Default)]
struct CommonBuildFlags<'a> {
    package: Option<&'a mut Option<String>>,
    manifest_path: Option<&'a mut Option<PathBuf>>,
    profile: Option<&'a mut Option<ProfileSelection>>,
    ecma_target: Option<&'a mut Option<EcmaTarget>>,
    debug_names: Option<&'a mut bool>,
    format: Option<&'a mut Option<OutputFormat>>,
    runtime: Option<&'a mut Option<RuntimeMode>>,
    shim_module: Option<&'a mut Option<String>>,
    dts: Option<&'a mut Option<bool>>,
    source_map: Option<&'a mut Option<bool>>,
    boundary_checks: Option<&'a mut Option<bool>>,
    panic: Option<&'a mut Option<PanicMode>>,
    panic_fmt: Option<&'a mut Option<PanicFmt>>,
    mires_root: Option<&'a mut Option<PathBuf>>,
    features: Option<&'a mut Vec<String>>,
    all_features: Option<&'a mut bool>,
    no_default_features: Option<&'a mut bool>,
    target_dir: Option<&'a mut Option<PathBuf>>,
    cfgs: Option<&'a mut Vec<CfgSpec>>,
    chunks: Option<&'a mut Vec<ChunkSpec>>,
    message_format: Option<&'a mut Option<MessageFormat>>,
    verbose: Option<&'a mut bool>,
}

impl CommonBuildFlags<'_> {
    fn try_parse(
        self,
        parser: &mut ArgParser<'_>,
        flag: &str,
        inline_value: Option<&str>,
    ) -> Result<bool> {
        match flag {
            "-p" | "--package" => {
                let Some(slot) = self.package else {
                    return Ok(false);
                };
                *slot = Some(parser.take_value(flag, inline_value)?);
            }
            "--manifest-path" => {
                let Some(slot) = self.manifest_path else {
                    return Ok(false);
                };
                *slot = Some(parser.take_path(flag, inline_value)?);
            }
            "--release" => {
                let Some(slot) = self.profile else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                ProfileSelection::merge_release(slot);
            }
            "--profile" => {
                let Some(slot) = self.profile else {
                    return Ok(false);
                };
                let parsed = parser.take_enum(
                    flag,
                    inline_value,
                    Profile::parse,
                    "`dev`, `release`, `release-fast`, `release-speed`, or `release-size`",
                )?;
                ProfileSelection::merge_profile(slot, parsed);
            }
            "--ecma-target" => {
                let Some(slot) = self.ecma_target else {
                    return Ok(false);
                };
                *slot = Some(parser.take_enum(
                    flag,
                    inline_value,
                    EcmaTarget::parse,
                    "`2018`, `2020`, or `latest`",
                )?);
            }
            "--debug-names" => {
                let Some(slot) = self.debug_names else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = true;
            }
            "--format" => {
                let Some(slot) = self.format else {
                    return Ok(false);
                };
                *slot = Some(parser.take_enum(
                    flag,
                    inline_value,
                    OutputFormat::parse,
                    "`esm` (script mode was retired)",
                )?);
            }
            "--runtime" => {
                let Some(slot) = self.runtime else {
                    return Ok(false);
                };
                *slot = Some(parser.take_enum(
                    flag,
                    inline_value,
                    RuntimeMode::parse,
                    "`inline`, `external`, or `none`",
                )?);
            }
            "--shim-module" => {
                let Some(slot) = self.shim_module else {
                    return Ok(false);
                };
                *slot = Some(parser.take_non_empty(flag, inline_value, "module specifier")?);
            }
            "--dts" => {
                let Some(slot) = self.dts else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = Some(true);
            }
            "--no-dts" => {
                let Some(slot) = self.dts else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = Some(false);
            }
            "--source-map" => {
                let Some(slot) = self.source_map else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = Some(true);
            }
            "--no-source-map" => {
                let Some(slot) = self.source_map else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = Some(false);
            }
            "--boundary-checks" => {
                let Some(slot) = self.boundary_checks else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = Some(true);
            }
            "--no-boundary-checks" => {
                let Some(slot) = self.boundary_checks else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = Some(false);
            }
            "--panic" => {
                let Some(slot) = self.panic else {
                    return Ok(false);
                };
                *slot = Some(parser.take_enum(
                    flag,
                    inline_value,
                    PanicMode::parse,
                    "`unwind` or `abort`",
                )?);
            }
            "--panic-fmt" => {
                let Some(slot) = self.panic_fmt else {
                    return Ok(false);
                };
                *slot = Some(parser.take_enum(
                    flag,
                    inline_value,
                    PanicFmt::parse,
                    "`minimal` or `full`",
                )?);
            }
            "--mires-root" => {
                let Some(slot) = self.mires_root else {
                    return Ok(false);
                };
                *slot = Some(parser.take_path(flag, inline_value)?);
            }
            "-F" | "--features" => {
                let Some(slot) = self.features else {
                    return Ok(false);
                };
                slot.push(parser.take_value(flag, inline_value)?);
            }
            "--all-features" => {
                let Some(slot) = self.all_features else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = true;
            }
            "--no-default-features" => {
                let Some(slot) = self.no_default_features else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = true;
            }
            "--target-dir" => {
                let Some(slot) = self.target_dir else {
                    return Ok(false);
                };
                *slot = Some(parser.take_path(flag, inline_value)?);
            }
            "--cfg" => {
                let Some(slot) = self.cfgs else {
                    return Ok(false);
                };
                let raw = parser.take_value(flag, inline_value)?;
                slot.push(parse_cfg_spec(&raw)?);
            }
            "--chunk" => {
                let Some(slot) = self.chunks else {
                    return Ok(false);
                };
                let raw = parser.take_value(flag, inline_value)?;
                slot.push(parse_chunk_spec(&raw)?);
            }
            "--message-format" => {
                let Some(slot) = self.message_format else {
                    return Ok(false);
                };
                *slot = Some(parser.take_enum(
                    flag,
                    inline_value,
                    MessageFormat::parse,
                    "`human` or `json`",
                )?);
            }
            "-v" | "--verbose" => {
                let Some(slot) = self.verbose else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = true;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// Exhaustive catalog of build/emit-only CLI flags accepted by `build` (and `watch`, except
/// `MessageFormat`), and rejected with a dedicated diagnostic by `check`.
///
/// Keeping one typed enum guarantees the `build` parser and `check` rejection path cannot drift.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EmitFlag {
    EcmaTarget,
    DebugNames,
    Format,
    DevEsm(bool),
    Runtime,
    ShimModule,
    OutDir,
    Dts(bool),
    SourceMap(bool),
    BoundaryChecks(bool),
    UseClient(bool),
    Npm(bool),
    Reexport,
    Chunk,
    SharedChunk,
    DiscoverChunks,
    MessageFormat,
    ReactReport,
}

impl EmitFlag {
    fn from_flag(flag: &str) -> Option<Self> {
        match flag {
            "--ecma-target" => Some(Self::EcmaTarget),
            "--debug-names" => Some(Self::DebugNames),
            "--format" => Some(Self::Format),
            "--dev-esm" => Some(Self::DevEsm(true)),
            "--no-dev-esm" => Some(Self::DevEsm(false)),
            "--runtime" => Some(Self::Runtime),
            "--shim-module" => Some(Self::ShimModule),
            "--out-dir" => Some(Self::OutDir),
            "--dts" => Some(Self::Dts(true)),
            "--no-dts" => Some(Self::Dts(false)),
            "--source-map" => Some(Self::SourceMap(true)),
            "--no-source-map" => Some(Self::SourceMap(false)),
            "--boundary-checks" => Some(Self::BoundaryChecks(true)),
            "--no-boundary-checks" => Some(Self::BoundaryChecks(false)),
            "--use-client" => Some(Self::UseClient(true)),
            "--no-use-client" => Some(Self::UseClient(false)),
            "--npm" => Some(Self::Npm(true)),
            "--no-npm" => Some(Self::Npm(false)),
            "--reexport" => Some(Self::Reexport),
            "--chunk" => Some(Self::Chunk),
            "--shared-chunk" => Some(Self::SharedChunk),
            "--discover-chunks" => Some(Self::DiscoverChunks),
            "--message-format" => Some(Self::MessageFormat),
            "--react-report" => Some(Self::ReactReport),
            _ => None,
        }
    }

    fn apply(
        self,
        emit: &mut BuildOverrides,
        parser: &mut ArgParser<'_>,
        flag: &str,
        inline_value: Option<&str>,
    ) -> Result<()> {
        match self {
            Self::EcmaTarget => {
                emit.ecma_target = Some(parser.take_enum(
                    flag,
                    inline_value,
                    EcmaTarget::parse,
                    "`2018`, `2020`, or `latest`",
                )?);
            }
            Self::DebugNames => {
                reject_value(flag, inline_value)?;
                emit.debug_names = true;
            }
            Self::Format => {
                emit.format = Some(parser.take_enum(
                    flag,
                    inline_value,
                    OutputFormat::parse,
                    "`esm` (script mode was retired)",
                )?);
            }
            Self::DevEsm(on) => {
                reject_value(flag, inline_value)?;
                emit.dev_esm = Some(on);
            }
            Self::Runtime => {
                emit.runtime = Some(parser.take_enum(
                    flag,
                    inline_value,
                    RuntimeMode::parse,
                    "`inline`, `external`, or `none`",
                )?);
            }
            Self::ShimModule => {
                emit.shim_module =
                    Some(parser.take_non_empty(flag, inline_value, "module specifier")?);
            }
            Self::OutDir => {
                emit.out_dir = Some(parser.take_path(flag, inline_value)?);
            }
            Self::Dts(on) => {
                reject_value(flag, inline_value)?;
                emit.dts = Some(on);
            }
            Self::SourceMap(on) => {
                reject_value(flag, inline_value)?;
                emit.source_map = Some(on);
            }
            Self::BoundaryChecks(on) => {
                reject_value(flag, inline_value)?;
                emit.boundary_checks = Some(on);
            }
            Self::UseClient(on) => {
                reject_value(flag, inline_value)?;
                emit.use_client = Some(on);
            }
            Self::Npm(on) => {
                reject_value(flag, inline_value)?;
                emit.npm = Some(on);
            }
            Self::Reexport => {
                let raw = parser.take_value(flag, inline_value)?;
                let normalized = normalize_reexport_crate(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--reexport` (expected a valid Rust crate name)"
                    ))
                })?;
                emit.reexport.push(normalized);
            }
            Self::Chunk => {
                let raw = parser.take_value(flag, inline_value)?;
                emit.chunks.push(parse_chunk_spec(&raw)?);
            }
            Self::SharedChunk => {
                emit.shared_chunk =
                    Some(parser.take_non_empty(flag, inline_value, "chunk name")?);
            }
            Self::DiscoverChunks => {
                emit.discover_chunks = Some(parser.take_enum(
                    flag,
                    inline_value,
                    DiscoverChunks::parse,
                    "`auto`, `on`, or `off`",
                )?);
            }
            Self::MessageFormat => {
                emit.message_format = Some(parser.take_enum(
                    flag,
                    inline_value,
                    MessageFormat::parse,
                    "`human` or `json`",
                )?);
            }
            Self::ReactReport => {
                reject_value(flag, inline_value)?;
                emit.react_report = true;
            }
        }
        Ok(())
    }
}

fn try_parse_cargo_compile_flag(
    cargo: &mut CargoSelection,
    compile: &mut SharedCompileOptions,
    parser: &mut ArgParser<'_>,
    flag: &str,
    inline_value: Option<&str>,
) -> Result<bool> {
    if (CommonBuildFlags {
        package: Some(&mut cargo.package),
        manifest_path: Some(&mut cargo.manifest_path),
        profile: Some(&mut compile.profile),
        panic: Some(&mut compile.panic),
        panic_fmt: Some(&mut compile.panic_fmt),
        mires_root: Some(&mut compile.mires_root),
        features: Some(&mut cargo.features),
        all_features: Some(&mut cargo.all_features),
        no_default_features: Some(&mut cargo.no_default_features),
        target_dir: Some(&mut cargo.target_dir),
        cfgs: Some(&mut compile.cfgs),
        verbose: Some(&mut compile.verbose),
        ..Default::default()
    })
    .try_parse(parser, flag, inline_value)?
    {
        return Ok(true);
    }

    match flag {
        "--lib" => {
            reject_value(flag, inline_value)?;
            if matches!(cargo.target_selection, TargetSelection::Bin(_)) {
                return Err(MiresError::Cli(
                    "cannot pass both `--lib` and `--bin`".to_owned(),
                ));
            }
            cargo.target_selection = TargetSelection::Lib;
            Ok(true)
        }
        "--bin" => {
            let name = parser.take_value(flag, inline_value)?;
            if cargo.target_selection == TargetSelection::Lib {
                return Err(MiresError::Cli(
                    "cannot pass both `--lib` and `--bin`".to_owned(),
                ));
            }
            cargo.target_selection = TargetSelection::Bin(name);
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn parse_check(args: &[String]) -> Result<ParsedSubcommand<CheckCliOptions>> {
    let mut opts = CheckCliOptions::default();
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        if try_parse_cargo_compile_flag(
            &mut opts.cargo,
            &mut opts.compile,
            &mut parser,
            flag,
            inline_value,
        )? {
            continue;
        }
        if EmitFlag::from_flag(flag).is_some() {
            return Err(MiresError::Cli(format!(
                "option `{flag}` is not supported by `check` (build/emit-only option; use `cargo mires build`)"
            )));
        }
        return Err(MiresError::Cli(format!(
            "unknown option `{flag}` for `check`"
        )));
    }

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_build_or_watch(
    subcmd: &'static str,
    allow_message_format: bool,
    args: &[String],
) -> Result<ParsedSubcommand<BuildCliOptions>> {
    let mut opts = BuildCliOptions::default();
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        if try_parse_cargo_compile_flag(
            &mut opts.cargo,
            &mut opts.compile,
            &mut parser,
            flag,
            inline_value,
        )? {
            continue;
        }
        if let Some(emit_flag) = EmitFlag::from_flag(flag) {
            if !allow_message_format && emit_flag == EmitFlag::MessageFormat {
                return Err(MiresError::Cli(
                    "option `--message-format` is not supported by `watch` (use `cargo mires build`)"
                        .to_owned(),
                ));
            }
            emit_flag.apply(&mut opts.emit, &mut parser, flag, inline_value)?;
            continue;
        }
        return Err(MiresError::Cli(format!(
            "unknown option `{flag}` for `{subcmd}`"
        )));
    }

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_compile(args: &[String]) -> Result<ParsedSubcommand<CompileCliOptions>> {
    let mut opts = CompileCliOptions::default();
    let mut input: Option<PathBuf> = None;
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        if (CommonBuildFlags {
            profile: Some(&mut opts.profile),
            ecma_target: Some(&mut opts.ecma_target),
            debug_names: Some(&mut opts.debug_names),
            format: Some(&mut opts.format),
            runtime: Some(&mut opts.runtime),
            shim_module: Some(&mut opts.shim_module),
            dts: Some(&mut opts.dts),
            source_map: Some(&mut opts.source_map),
            boundary_checks: Some(&mut opts.boundary_checks),
            panic: Some(&mut opts.panic),
            panic_fmt: Some(&mut opts.panic_fmt),
            cfgs: Some(&mut opts.cfgs),
            mires_root: Some(&mut opts.mires_root),
            message_format: Some(&mut opts.message_format),
            verbose: Some(&mut opts.verbose),
            ..Default::default()
        })
        .try_parse(&mut parser, flag, inline_value)?
        {
            continue;
        }

        match flag {
            "-o" | "--out" => {
                opts.out = Some(parser.take_path(flag, inline_value)?);
            }
            "--extern" => {
                let raw = parser.take_value(flag, inline_value)?;
                opts.externs.push(ExternArg::parse(&raw)?);
            }
            "--search" => {
                let raw = parser.take_non_empty(flag, inline_value, "directory path")?;
                opts.search_dirs.push(PathBuf::from(raw));
            }
            "--edition" => {
                opts.edition = Some(parser.take_enum(
                    flag,
                    inline_value,
                    Edition::parse,
                    "`2021` or `2024`",
                )?);
            }
            "--crate-name" => {
                let raw = parser.take_value(flag, inline_value)?;
                if !is_valid_cfg_ident(&raw) {
                    return Err(MiresError::Cli(format!(
                        "invalid value `{raw}` for `--crate-name` (expected a valid Rust identifier)"
                    )));
                }
                opts.crate_name = Some(raw);
            }
            other if other.starts_with('-') => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `compile`"
                )));
            }
            positional => {
                if input.is_some() {
                    return Err(MiresError::Cli(format!(
                        "unexpected extra input argument `{positional}` for `compile`"
                    )));
                }
                input = Some(PathBuf::from(positional));
            }
        }
    }

    opts.input = input
        .ok_or_else(|| MiresError::Cli("`compile` requires an input `.rs` file path".to_owned()))?;

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_link(args: &[String]) -> Result<ParsedSubcommand<LinkCliOptions>> {
    let mut opts = LinkCliOptions::default();
    let mut out: Option<PathBuf> = None;
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        if (CommonBuildFlags {
            chunks: Some(&mut opts.chunks),
            format: Some(&mut opts.format),
            runtime: Some(&mut opts.runtime),
            shim_module: Some(&mut opts.shim_module),
            profile: Some(&mut opts.profile),
            ecma_target: Some(&mut opts.ecma_target),
            dts: Some(&mut opts.dts),
            source_map: Some(&mut opts.source_map),
            mires_root: Some(&mut opts.mires_root),
            verbose: Some(&mut opts.verbose),
            ..Default::default()
        })
        .try_parse(&mut parser, flag, inline_value)?
        {
            continue;
        }

        match flag {
            "-o" | "--out" => {
                out = Some(parser.take_path(flag, inline_value)?);
            }
            "--obj" => {
                opts.objects.push(parser.take_path(flag, inline_value)?);
            }
            "--rlib" => {
                opts.rlibs.push(parser.take_path(flag, inline_value)?);
            }
            "--root" => {
                opts.roots
                    .push(parser.take_non_empty(flag, inline_value, "symbol name")?);
            }
            "--opt" => {
                opts.opt = Some(parser.take_enum(
                    flag,
                    inline_value,
                    |raw| match raw {
                        "on" => Some(true),
                        "off" => Some(false),
                        _ => None,
                    },
                    "`on` or `off`",
                )?);
            }
            "--minify" => {
                opts.minify = Some(parser.take_enum(
                    flag,
                    inline_value,
                    MinifyMode::parse,
                    "`on`, `locals`, or `off`",
                )?);
            }
            "--test-main" => {
                opts.test_main = Some(parser.take_non_empty(flag, inline_value, "crate name")?);
            }
            other => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `link`"
                )));
            }
        }
    }

    opts.out = out.ok_or_else(|| {
        MiresError::Cli("`link` requires `--out <path>` (or `-o <path>`)".to_owned())
    })?;

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_test(args: &[String]) -> Result<ParsedSubcommand<TestCliOptions>> {
    let mut opts = TestCliOptions::default();
    let mut package: Option<String> = None;
    let mut workspace = false;
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if arg == "--" {
            opts.harness_args.extend(parser.remaining().iter().cloned());
            break;
        }
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        if (CommonBuildFlags {
            package: Some(&mut package),
            manifest_path: Some(&mut opts.manifest_path),
            profile: Some(&mut opts.profile),
            ecma_target: Some(&mut opts.ecma_target),
            panic: Some(&mut opts.panic),
            panic_fmt: Some(&mut opts.panic_fmt),
            mires_root: Some(&mut opts.mires_root),
            features: Some(&mut opts.features),
            all_features: Some(&mut opts.all_features),
            no_default_features: Some(&mut opts.no_default_features),
            target_dir: Some(&mut opts.target_dir),
            cfgs: Some(&mut opts.cfgs),
            verbose: Some(&mut opts.verbose),
            ..Default::default()
        })
        .try_parse(&mut parser, flag, inline_value)?
        {
            continue;
        }

        match flag {
            "--workspace" => {
                reject_value(flag, inline_value)?;
                workspace = true;
            }
            "--lib" => {
                reject_value(flag, inline_value)?;
                opts.targets.lib = true;
            }
            "--tests" => {
                reject_value(flag, inline_value)?;
                opts.targets.tests = true;
            }
            "--test" => {
                opts.targets
                    .test_names
                    .push(parser.take_value(flag, inline_value)?);
            }
            "--bins" => {
                reject_value(flag, inline_value)?;
                opts.targets.bins = true;
            }
            "--bin" => {
                opts.targets
                    .bin_names
                    .push(parser.take_value(flag, inline_value)?);
            }
            "--no-run" => {
                reject_value(flag, inline_value)?;
                opts.no_run = true;
            }
            "--diff" => {
                reject_value(flag, inline_value)?;
                if opts.diff_mode == DiffMode::None {
                    opts.diff_mode = DiffMode::Outcomes;
                }
            }
            "--compare-stdout" => {
                reject_value(flag, inline_value)?;
                opts.diff_mode = DiffMode::OutcomesAndStdout;
            }
            "--runtime" => {
                opts.runtime = parser.take_enum(
                    flag,
                    inline_value,
                    TestJsRuntime::parse,
                    "`node`, `bun`, or `deno`",
                )?;
            }
            "--dom" => {
                reject_value(flag, inline_value)?;
                opts.dom = true;
            }
            "--fixture-fs" => {
                opts.fixture_fs.push(parser.take_path(flag, inline_value)?);
            }
            other if other.starts_with('-') => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `test`"
                )));
            }
            positional => {
                opts.filters.push(positional.to_owned());
            }
        }
    }

    opts.scope = match (workspace, package) {
        (true, Some(_)) => {
            return Err(MiresError::Cli(
                "cannot pass both `--workspace` and `--package` to `test`".to_owned(),
            ));
        }
        (true, None) => PackageScope::Workspace,
        (false, Some(pkg)) => PackageScope::Package(pkg),
        (false, None) => PackageScope::Default,
    };

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_sysroot(args: &[String]) -> Result<ParsedSubcommand<SysrootCliOptions>> {
    let mut opts = SysrootCliOptions::default();
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        if (CommonBuildFlags {
            profile: Some(&mut opts.profile),
            panic: Some(&mut opts.panic),
            panic_fmt: Some(&mut opts.panic_fmt),
            mires_root: Some(&mut opts.mires_root),
            manifest_path: Some(&mut opts.manifest_path),
            package: Some(&mut opts.package),
            verbose: Some(&mut opts.verbose),
            ..Default::default()
        })
        .try_parse(&mut parser, flag, inline_value)?
        {
            continue;
        }

        match flag {
            "--clean" => {
                reject_value(flag, inline_value)?;
                opts.clean = true;
            }
            "--print-path" => {
                reject_value(flag, inline_value)?;
                opts.print_path = true;
            }
            "--rust-opt-level" => {
                let raw = parser.take_value(flag, inline_value)?;
                let parsed = mires_config::RustOptLevel::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--rust-opt-level` (expected 0|1|2|3|s|z)"
                    ))
                })?;
                opts.rust_opt_level = Some(parsed);
            }
            other => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `sysroot`"
                )));
            }
        }
    }

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_setup(args: &[String]) -> Result<ParsedSubcommand<SetupCliOptions>> {
    let mut opts = SetupCliOptions::default();
    let mut from_archive: Option<PathBuf> = None;
    let mut url: Option<String> = None;
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        match flag {
            "--version" => {
                opts.version = Some(parser.take_value(flag, inline_value)?);
            }
            "--from-archive" => {
                from_archive = Some(parser.take_path(flag, inline_value)?);
            }
            "--url" => {
                url = Some(parser.take_value(flag, inline_value)?);
            }
            "--sha256" => {
                let raw = parser.take_value(flag, inline_value)?;
                let digest = Sha256Hex::parse_normalized(&raw).map_err(|_| {
                    MiresError::Cli(format!(
                        "invalid `--sha256` value `{}` (expected 64 hex characters)",
                        raw.trim()
                    ))
                })?;
                opts.sha256 = Some(digest);
            }
            "--no-rustup" => {
                reject_value(flag, inline_value)?;
                opts.no_rustup = true;
            }
            "--force" => {
                reject_value(flag, inline_value)?;
                opts.force = true;
            }
            "-v" | "--verbose" => {
                reject_value(flag, inline_value)?;
                opts.verbose = true;
            }
            other => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `setup`"
                )));
            }
        }
    }

    opts.source = match (from_archive, url) {
        (Some(_), Some(_)) => {
            return Err(MiresError::Cli(
                "cannot pass both `--from-archive` and `--url` to `setup`".to_owned(),
            ));
        }
        (Some(archive), None) => SetupSource::LocalArchive(archive),
        (None, url) => SetupSource::Download { url },
    };

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_toolchain(args: &[String]) -> Result<ParsedSubcommand<ToolchainCliCommand>> {
    let Some((sub, rest)) = args.split_first() else {
        return Ok(ParsedSubcommand::Help);
    };

    match sub.as_str() {
        "-h" | "--help" | "help" => Ok(ParsedSubcommand::Help),
        "list" => parse_toolchain_list(rest),
        "path" => parse_toolchain_path(rest),
        "clean" => parse_toolchain_clean(rest),
        "package" => parse_toolchain_package(rest),
        other => Err(MiresError::Cli(format!(
            "unknown `toolchain` subcommand `{other}` (expected `list`, `path`, `clean`, or `package`)"
        ))),
    }
}

fn parse_toolchain_list(args: &[String]) -> Result<ParsedSubcommand<ToolchainCliCommand>> {
    if let Some(arg) = args.first() {
        if matches!(arg.as_str(), "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        return Err(MiresError::Cli(format!(
            "unknown option `{arg}` for `toolchain list`"
        )));
    }
    Ok(ParsedSubcommand::Opts(ToolchainCliCommand::List))
}

fn parse_toolchain_path(args: &[String]) -> Result<ParsedSubcommand<ToolchainCliCommand>> {
    let mut opts = ToolchainPathOptions::default();
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "--mires-root" => {
                opts.mires_root = Some(parser.take_path(flag, inline_value)?);
            }
            other => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `toolchain path`"
                )));
            }
        }
    }

    Ok(ParsedSubcommand::Opts(ToolchainCliCommand::Path(opts)))
}

fn parse_toolchain_clean(args: &[String]) -> Result<ParsedSubcommand<ToolchainCliCommand>> {
    let mut all = false;
    let mut version: Option<String> = None;
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "--all" => {
                reject_value(flag, inline_value)?;
                all = true;
            }
            "--version" => {
                version = Some(parser.take_value(flag, inline_value)?);
            }
            other => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `toolchain clean`"
                )));
            }
        }
    }

    let scope = match (all, version) {
        (true, Some(_)) => {
            return Err(MiresError::Cli(
                "cannot pass both `--all` and `--version` to `toolchain clean`".to_owned(),
            ));
        }
        (true, None) => CleanScope::All,
        (false, Some(ver)) => CleanScope::Version(ver),
        (false, None) => CleanScope::TempOnly,
    };

    Ok(ParsedSubcommand::Opts(ToolchainCliCommand::Clean(
        ToolchainCleanOptions { scope },
    )))
}

fn parse_toolchain_package(args: &[String]) -> Result<ParsedSubcommand<ToolchainCliCommand>> {
    let mut out: Option<PathBuf> = None;
    let mut mires_root: Option<PathBuf> = None;
    let mut version: Option<String> = None;
    let mut host: Option<String> = None;
    let mut include_cli = false;
    let mut no_sysroots = false;
    let mut verbose = false;
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "--out" => {
                out = Some(parser.take_path(flag, inline_value)?);
            }
            "--mires-root" => {
                mires_root = Some(parser.take_path(flag, inline_value)?);
            }
            "--version" => {
                version = Some(parser.take_value(flag, inline_value)?);
            }
            "--host" => {
                host = Some(parser.take_value(flag, inline_value)?);
            }
            "--include-cli" => {
                reject_value(flag, inline_value)?;
                include_cli = true;
            }
            "--no-sysroots" => {
                reject_value(flag, inline_value)?;
                no_sysroots = true;
            }
            "-v" | "--verbose" => {
                reject_value(flag, inline_value)?;
                verbose = true;
            }
            other => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `toolchain package`"
                )));
            }
        }
    }

    let out = out.ok_or_else(|| {
        MiresError::Cli("`toolchain package` requires `--out <archive.tar.gz>`".to_owned())
    })?;

    Ok(ParsedSubcommand::Opts(ToolchainCliCommand::Package(
        ToolchainPackageOptions {
            out,
            mires_root,
            version,
            host,
            include_cli,
            no_sysroots,
            verbose,
        },
    )))
}

fn parse_bindgen(args: &[String]) -> Result<ParsedSubcommand<BindgenCliOptions>> {
    let mut input: Option<String> = None;
    let mut module: Option<String> = None;
    let mut global = false;
    let mut opts = BindgenCliOptions::default();
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "-o" | "--out" => {
                opts.output = Some(parser.take_path(flag, inline_value)?);
            }
            "--module" => {
                module = Some(parser.take_non_empty(flag, inline_value, "ES module specifier")?);
            }
            "--global" => {
                reject_value(flag, inline_value)?;
                global = true;
            }
            "--include" => {
                let value = parser.take_value(flag, inline_value)?;
                for item in value.split(',') {
                    let trimmed = item.trim();
                    if !trimmed.is_empty() {
                        opts.include.push(trimmed.to_owned());
                    }
                }
            }
            "--use-mires-web" => {
                reject_value(flag, inline_value)?;
                opts.use_mires_web = true;
            }
            "--react" => {
                reject_value(flag, inline_value)?;
                opts.use_mires_react = true;
            }
            "--ts-resolve" => {
                reject_value(flag, inline_value)?;
                opts.ts_resolve = Some(true);
            }
            "--no-ts-resolve" => {
                reject_value(flag, inline_value)?;
                opts.ts_resolve = Some(false);
            }
            "--no-follow" => {
                reject_value(flag, inline_value)?;
                opts.no_follow = true;
            }
            "--no-header" => {
                reject_value(flag, inline_value)?;
                opts.no_header = true;
            }
            "--strict" => {
                reject_value(flag, inline_value)?;
                opts.strict = true;
            }
            "--check" => {
                reject_value(flag, inline_value)?;
                opts.check = true;
            }
            "--sync" => {
                reject_value(flag, inline_value)?;
                opts.sync = true;
            }
            "--manifest-path" => {
                opts.manifest_path = Some(parser.take_path(flag, inline_value)?);
            }
            "-p" | "--package" => {
                opts.package = Some(parser.take_value(flag, inline_value)?);
            }
            other if other.starts_with('-') => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `bindgen`"
                )));
            }
            positional => {
                if input.is_some() {
                    return Err(MiresError::Cli(format!(
                        "unexpected extra input `{positional}` for `bindgen` (expected one `.d.ts` path, package directory, or npm package specifier)"
                    )));
                }
                input = Some(positional.to_owned());
            }
        }
    }

    opts.target = match (global, module) {
        (true, Some(_)) => {
            return Err(MiresError::Cli(
                "`--global` cannot be combined with `--module`".to_owned(),
            ));
        }
        (true, None) => BindgenTarget::Global,
        (false, Some(spec)) => BindgenTarget::Module(spec),
        (false, None) => BindgenTarget::Auto,
    };

    if opts.sync {
        if input.is_some() {
            return Err(MiresError::Cli(
                "`bindgen --sync` reads targets from `[package.metadata.mires.bindgen]` and does not take a positional `<INPUT>`"
                    .to_owned(),
            ));
        }
        if opts.output.is_some() {
            return Err(MiresError::Cli(
                "`bindgen --sync` cannot be combined with `-o` / `--out`".to_owned(),
            ));
        }
    } else {
        opts.input = input.ok_or_else(|| {
            MiresError::Cli(
                "`bindgen` requires an `<INPUT>` (`.d.ts` file, package directory, or npm package specifier) or `--sync`"
                    .to_owned(),
            )
        })?;
    }

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_scaffold(
    mode: ScaffoldMode,
    args: &[String],
) -> Result<ParsedSubcommand<ScaffoldCliOptions>> {
    let subcmd = match mode {
        ScaffoldMode::New => "new",
        ScaffoldMode::Init => "init",
    };
    let mut path: Option<PathBuf> = None;
    let mut name: Option<String> = None;
    let mut template = ScaffoldTemplate::default();
    let mut mires_path: Option<PathBuf> = None;
    let mut ssr = false;
    let mut force = false;
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "-t" | "--template" => {
                template = parser.take_enum(
                    flag,
                    inline_value,
                    ScaffoldTemplate::parse,
                    "`lib`, `vite-react` (or `react`), `fullstack`, `nextjs` (or `next`), or `esbuild`",
                )?;
            }
            "--name" => {
                name = Some(parser.take_non_empty(flag, inline_value, "package name")?);
            }
            "--mires-path" => {
                mires_path = Some(parser.take_path(flag, inline_value)?);
            }
            "--ssr" => {
                reject_value(flag, inline_value)?;
                ssr = true;
            }
            "--force" => {
                reject_value(flag, inline_value)?;
                force = true;
            }
            other if other.starts_with('-') => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `{subcmd}`"
                )));
            }
            positional => {
                if path.is_some() {
                    return Err(MiresError::Cli(format!(
                        "unexpected extra path `{positional}` for `{subcmd}` (expected at most one target directory)"
                    )));
                }
                path = Some(PathBuf::from(positional));
            }
        }
    }

    let resolved_path = match (mode, path) {
        (ScaffoldMode::New, None) => {
            return Err(MiresError::Cli(
                "`new` requires a target `<PATH>` (e.g. `cargo mires new my-app`)".to_owned(),
            ));
        }
        (ScaffoldMode::Init, None) => PathBuf::from("."),
        (_, Some(dir)) => dir,
    };

    Ok(ParsedSubcommand::Opts(ScaffoldCliOptions {
        mode,
        path: resolved_path,
        name,
        template,
        mires_path,
        ssr,
        force,
    }))
}

fn parse_add(args: &[String]) -> Result<ParsedSubcommand<AddCliOptions>> {
    let mut opts = AddCliOptions::default();
    let mut parser = ArgParser::new(args);
    let mut saw_path = false;

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "--react" => {
                reject_value(flag, inline_value)?;
                opts.react = true;
            }
            "--vite" => {
                reject_value(flag, inline_value)?;
                opts.vite = true;
            }
            "--nextjs" => {
                reject_value(flag, inline_value)?;
                opts.nextjs = true;
            }
            "--esbuild" => {
                reject_value(flag, inline_value)?;
                opts.esbuild = true;
            }
            "--mires-path" => {
                opts.mires_path = Some(parser.take_path(flag, inline_value)?);
            }
            "--dry-run" => {
                reject_value(flag, inline_value)?;
                opts.dry_run = true;
            }
            other if !other.starts_with('-') => {
                if saw_path {
                    return Err(MiresError::Cli(format!(
                        "unexpected extra positional argument `{other}` for `add`"
                    )));
                }
                opts.path = PathBuf::from(other);
                saw_path = true;
            }
            other => {
                return Err(MiresError::Cli(format!(
                    "unknown argument `{other}` for `add`"
                )));
            }
        }
    }

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_types(args: &[String]) -> Result<ParsedSubcommand<TypesCliOptions>> {
    let mut opts = TypesCliOptions::default();
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "-p" | "--package" => {
                opts.package = Some(parser.take_value(flag, inline_value)?);
            }
            "--manifest-path" => {
                opts.manifest_path = Some(parser.take_path(flag, inline_value)?);
            }
            "--lib" => {
                reject_value(flag, inline_value)?;
                if matches!(opts.target_selection, TargetSelection::Bin(_)) {
                    return Err(MiresError::Cli(
                        "cannot pass both `--lib` and `--bin`".to_owned(),
                    ));
                }
                opts.target_selection = TargetSelection::Lib;
            }
            "--bin" => {
                let name = parser.take_value(flag, inline_value)?;
                if opts.target_selection == TargetSelection::Lib {
                    return Err(MiresError::Cli(
                        "cannot pass both `--lib` and `--bin`".to_owned(),
                    ));
                }
                opts.target_selection = TargetSelection::Bin(name);
            }
            "-o" | "--out" => {
                opts.out = Some(parser.take_path(flag, inline_value)?);
            }
            "--no-shim" => {
                reject_value(flag, inline_value)?;
                opts.no_shim = true;
            }
            "--virtual-id" => {
                opts.virtual_id = parser.take_value(flag, inline_value)?;
            }
            "--out-dir" => {
                opts.out_dir = Some(parser.take_path(flag, inline_value)?);
            }
            "--target-dir" => {
                opts.target_dir = Some(parser.take_path(flag, inline_value)?);
            }
            "--mires-root" => {
                opts.mires_root = Some(parser.take_path(flag, inline_value)?);
            }
            "--release" => {
                reject_value(flag, inline_value)?;
                ProfileSelection::merge_release(&mut opts.profile);
            }
            "--profile" => {
                let raw = parser.take_value(flag, inline_value)?;
                let parsed = Profile::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--profile` (expected `dev`, `release`, `release-fast`, `release-speed`, or `release-size`)"
                    ))
                })?;
                ProfileSelection::merge_profile(&mut opts.profile, parsed);
            }
            "-F" | "--features" => {
                opts.features.push(parser.take_value(flag, inline_value)?);
            }
            "--all-features" => {
                reject_value(flag, inline_value)?;
                opts.all_features = true;
            }
            "--no-default-features" => {
                reject_value(flag, inline_value)?;
                opts.no_default_features = true;
            }
            "--cfg" => {
                let raw = parser.take_value(flag, inline_value)?;
                opts.cfgs.push(CfgSpec::parse(&raw).map_err(|err| {
                    MiresError::Cli(format!("invalid value `{raw}` for `--cfg`: {err}"))
                })?);
            }
            "--reexport" => {
                let raw = parser.take_value(flag, inline_value)?;
                let normalized = normalize_reexport_crate(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--reexport` (expected a valid Rust crate name)"
                    ))
                })?;
                opts.reexport.push(normalized);
            }
            "-v" | "--verbose" => {
                reject_value(flag, inline_value)?;
                opts.verbose = true;
            }
            other => {
                return Err(MiresError::Cli(format!(
                    "unknown argument `{other}` for `types`"
                )));
            }
        }
    }

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_doctor(args: &[String]) -> Result<ParsedSubcommand<DoctorCliOptions>> {
    let mut opts = DoctorCliOptions::default();
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "--manifest-path" => {
                opts.manifest_path = Some(parser.take_path(flag, inline_value)?);
            }
            "-p" | "--package" => {
                opts.package = Some(parser.take_value(flag, inline_value)?);
            }
            "--mires-root" => {
                opts.mires_root = Some(parser.take_path(flag, inline_value)?);
            }
            "--project" => {
                reject_value(flag, inline_value)?;
                opts.project = true;
            }
            "--json" => {
                reject_value(flag, inline_value)?;
                opts.json = true;
            }
            other => {
                return Err(MiresError::Cli(format!(
                    "unknown argument `{other}` for `doctor`"
                )));
            }
        }
    }

    Ok(ParsedSubcommand::Opts(opts))
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    if let Some((flag, value)) = arg.split_once('=') {
        if flag.starts_with('-') {
            return (flag, Some(value));
        }
    }
    (arg, None)
}

fn reject_value(flag: &str, inline_value: Option<&str>) -> Result<()> {
    if inline_value.is_some() {
        return Err(MiresError::Cli(format!(
            "flag `{flag}` does not take a value"
        )));
    }
    Ok(())
}

const HELP_NEW: &str = "\
Create a new Mires project in a new directory

Usage: cargo mires new <PATH> [OPTIONS]

Arguments:
  <PATH>                      Directory to create for the new project

Options:
  -t, --template <TEMPLATE>   Project template: lib (default), vite-react (alias: react), fullstack, nextjs (alias: next), or esbuild
      --name <NAME>           Set the Cargo package name (default: directory name)
      --mires-path <DIR>      Use local path dependencies from a Mires checkout instead of registry versions
      --ssr                   Include sample `render_to_string` SSR export in the `vite-react` starter
      --force                 Allow scaffolding into a non-empty directory and overwrite existing files
  -h, --help                  Print help
";

const HELP_INIT: &str = "\
Initialize a Mires project in an existing directory (skipping existing files unless --force)

Usage: cargo mires init [PATH] [OPTIONS]

Arguments:
  [PATH]                      Directory to initialize (default: `.`)

Options:
  -t, --template <TEMPLATE>   Project template: lib (default), vite-react (alias: react), fullstack, nextjs (alias: next), or esbuild
      --name <NAME>           Set the Cargo package name (default: directory name)
      --mires-path <DIR>      Use local path dependencies from a Mires checkout instead of registry versions
      --ssr                   Include sample `render_to_string` SSR export in the `vite-react` starter
      --force                 Overwrite existing files
  -h, --help                  Print help
";

const HELP_ADD: &str = "\
Safely integrate Mires into an existing Rust and/or Vite/React/Next.js/esbuild project

Usage: cargo mires add [PATH] [OPTIONS]

Arguments:
  [PATH]                      Existing crate directory (default: `.`)

Options:
      --react                 Add `mires-react` and `mires-web` (plus React setup with `--vite`)
      --vite                  Add `unplugin-mires` to `package.json` and wire `vite.config.*`
      --nextjs                Add `unplugin-mires` to `package.json` and wire `next.config.*`
      --esbuild               Add `unplugin-mires` to `package.json` and scaffold/wire esbuild config
      --mires-path <DIR>      Use local path dependencies from a Mires checkout instead of registry versions
      --dry-run               Print planned edits without modifying any files
  -h, --help                  Print help
";

const HELP_TYPES: &str = "\
Generate TypeScript `.d.mts` declarations and an ambient `mires-env.d.ts` shim for `virtual:mires`

Usage: cargo mires types [OPTIONS]

Options:
  -p, --package <NAME>        Package to generate declarations for
      --manifest-path <PATH>  Path to Cargo.toml
      --lib                   Generate declarations for the library target
      --bin <NAME>            Generate declarations for the named binary target
  -o, --out <PATH>            Output path for the ambient shim (default: `src/mires-env.d.ts` or `mires-env.d.ts`)
      --no-shim               Emit only `.d.mts` files in `--out-dir` without writing `mires-env.d.ts`
      --virtual-id <ID>       Virtual module specifier (default: `virtual:mires`)
      --out-dir <DIR>         Declaration directory (default: `<target_dir>/mires-types/<package>`)
      --target-dir <DIR>      Override Cargo target directory
      --mires-root <DIR>      Path to a local Mires checkout or installed toolchain bundle
      --release               Build with release optimizations
      --profile <PROFILE>     Profile: dev|release|release-fast|release-speed|release-size
  -F, --features <LIST>       Space or comma separated Cargo features
      --all-features          Activate all available features
      --no-default-features   Do not activate the `default` feature
      --cfg <SPEC>            Add target `--cfg <SPEC>` (repeatable)
      --reexport <CRATE>      Re-export `#[js_export]` items from a dependency crate (repeatable)
  -v, --verbose               Print verbose compiler/wrapper logs
  -h, --help                  Print help
";

const HELP_DOCTOR: &str = "\
Check Mires toolchain, Rust nightlies, cached sysroots, JS runtimes, and project configuration

Usage: cargo mires doctor [OPTIONS]

Options:
      --project               Run reachability-backed compatibility audit on the current Rust project
  -p, --package <SPEC>        Package to inspect when running `--project` in a workspace
      --manifest-path <PATH>  Path to project Cargo.toml to inspect (default: auto-detect)
      --mires-root <DIR>      Path to a local Mires checkout or installed toolchain bundle
      --json                  Emit machine-readable JSON diagnostics
  -h, --help                  Print help
";

const HELP_SETUP: &str = "\
Download and install a prebuilt Mires compiler toolchain bundle

Usage: cargo mires setup [OPTIONS]

Options:
      --version <VER>         Toolchain version to install (default: current cargo-mires version)
      --from-archive <PATH>   Install from a local `.tar.gz` toolchain archive instead of downloading
      --url <BASE_URL>        Override release download base URL (env: MIRES_RELEASE_URL)
      --sha256 <HEX>          Verify archive against an explicit SHA-256 hex digest
      --no-rustup             Skip automatic `rustup toolchain install` check for pinned nightly
      --force                 Reinstall even if this version is already cached
  -v, --verbose               Print verbose download and setup logs
  -h, --help                  Print help
";

const HELP_TOOLCHAIN: &str = "\
Inspect, clean, or package Mires compiler toolchain bundles

Usage: cargo mires toolchain <SUBCOMMAND> [OPTIONS]

Subcommands:
  list      List installed managed Mires toolchains in MIRES_HOME
  path      Print the active resolved Mires toolchain root directory
            Options: [--mires-root <PATH>]
  clean     Remove temporary files or installed toolchains
            Options: [--all | --version <VER>]
  package   Package a Mires source checkout into a release `.tar.gz` bundle + `.sha256`
            Options: --out <ARCHIVE.tar.gz> [--mires-root <DIR>] [--version <VER>]
                     [--host <TRIPLE>] [--include-cli] [--no-sysroots] [--verbose]
";

const HELP_BINDGEN: &str = "\
Generate idiomatic Mires `js_bindings!` and `#[js_interface]` Rust code from TypeScript `.d.ts` declarations

Usage:
  cargo mires bindgen <INPUT> [OPTIONS]
  cargo mires bindgen --sync [OPTIONS]

Arguments:
  <INPUT>                     Path to a `.d.ts` file, package directory, or bare npm package (e.g. `marked`)

Options:
  -o, --out <PATH>            Write generated Rust to <PATH> (default: stdout)
      --sync                  Regenerate all bindings declared under `[package.metadata.mires.bindgen]`
  -p, --package <NAME>        Package whose `[package.metadata.mires.bindgen]` to sync
      --manifest-path <PATH>  Path to Cargo.toml (with `--sync`)
      --module <SPEC>         ES module specifier (default: inferred from node_modules/package.json)
      --global                Emit host global bindings instead of an ES module import
      --include <NAMES>       Comma-separated exported names to include (+ transitive deps; repeatable)
      --use-mires-web         Map standard DOM/Web types (`HTMLElement`, `Document`, ...) to `mires_web::*`
      --react                 Emit `mires_react::extern_components!` and `mires_react::*` types for React `.d.ts`
      --ts-resolve / --no-ts-resolve
                              Require or skip the TypeScript compiler API (default: auto, TypeScript 7 needs @typescript/typescript6)
      --no-follow             Do not follow relative `import` / `export ... from` across `.d.ts` files
      --no-header             Omit top-level `#![allow(...)]` and `use mires::prelude::*;` header
      --strict                Fail if warnings, 0 declarations, or `JsValue` degradations occur
      --check                 Verify output file(s) match generated bindings without writing
  -h, --help                  Print help
";

const HELP_SYSROOT: &str = "\
Build or refresh the cached Mires sysroot

Usage: cargo mires sysroot [OPTIONS]

Options:
      --clean                   Delete and rebuild the matching sysroot cache entry
      --print-path              Print the resolved sysroot path without building
      --release                 Target the `release-speed` profile
      --profile <PROFILE>       Profile: dev|release|release-fast|release-speed|release-size
      --panic <MODE>            Panic strategy: abort|unwind (default: abort)
      --panic-fmt <MODE>        Panic message formatting: minimal|full (default: full in dev, minimal in release)
      --rust-opt-level <LEVEL>  Rust `-Copt-level` for sysroot crates: 0|1|2|3|s|z (or MIRES_RUST_OPT_LEVEL)
      --mires-root <PATH>       Path to the Mires toolchain checkout or installed bundle
      --manifest-path <P>       Path to Cargo.toml
  -p, --package <NAME>          Package whose `[package.metadata.mires]` to read
  -v, --verbose                 Print verbose command logs
  -h, --help                    Print help
";

const HELP_TEST: &str = "\
Compile and run Rust `#[test]` suites in a JavaScript runtime via Mires

Usage: cargo mires test [OPTIONS] [TESTNAME]... [-- <HARNESS_ARGS>...]

Options:
  -p, --package <NAME>        Package to test
      --workspace             Test all packages in the workspace
      --manifest-path <PATH>  Path to Cargo.toml
      --lib                   Test only the package's library unit tests
      --tests                 Test all integration test targets
      --test <NAME>           Test only the named integration test target (repeatable)
      --bins                  Test all binary targets
      --bin <NAME>            Test only the named binary target (repeatable)
      --release               Compile tests with release optimizations (release-speed)
      --profile <PROFILE>     Profile: dev|release|release-fast|release-speed|release-size
      --ecma-target <VER>     JS syntax ceiling: 2018|2020|latest (default by profile)
      --panic <MODE>          Panic strategy: unwind|abort (default: unwind)
      --panic-fmt <MODE>      Panic message formatting: minimal|full (default: full)
      --cfg <SPEC>            Add target `--cfg <SPEC>` (repeatable)
      --runtime <ENGINE>      JS test runtime: node|bun|deno (default: node)
      --dom                   Bootstrap a lightweight DOM environment (happy-dom or jsdom)
      --mires-root <PATH>     Path to the Mires toolchain checkout or installed bundle
  -F, --features <LIST>       Space or comma separated Cargo features
      --all-features          Activate all available features
      --no-default-features   Do not activate the `default` feature
      --target-dir <DIR>      Override Cargo target directory
      --no-run                Compile test binaries to JS without executing them
      --diff                  Also run native `cargo test` and verify identical outcomes
      --compare-stdout        Capture and diff per-test stdout against native `cargo test` (implies `--diff`)
      --fixture-fs <DIR>      Mount read-only fixture directory for `std::fs` reads (repeatable; or set `MIRES_FIXTURE_FS`)
  -v, --verbose               Print verbose compiler/wrapper logs
  -h, --help                  Print help
";

const HELP_LINK: &str = "\
Relink cached `.o` object files and `.rlib` archives directly via `mires-link`

Usage: cargo mires link --out <PATH> [OPTIONS]

Options:
  -o, --out <PATH>            Output JS path (required)
      --obj <PATH>            Input CGU `.o` object file (repeatable)
      --rlib <PATH>           Input dependency `.rlib` archive (repeatable)
      --root <NAME>           Extra DCE root symbol name (repeatable)
      --chunk <NAME:ENTRY>    Emit a named code-split chunk (repeatable; requires `--format esm`)
      --format <FORMAT>       Output module format: esm (default: esm)
      --runtime <MODE>        Runtime shim mode: inline|external|none (default: inline)
      --shim-module <SPEC>    External runtime specifier (default: ./shim.mjs or ./shim.js)
      --release               Enable release defaults (release-speed: `--opt on --minify on`)
      --profile <PROFILE>     Profile defaults: dev|release|release-fast|release-speed|release-size
      --ecma-target <VER>     JS syntax ceiling: 2018|2020|latest (overrides profile default)
      --opt <on|off>          Whole-program optimizer mode (overrides profile default)
      --minify <on|locals|off>
                              JavaScript minification level (overrides profile default)
      --dts / --no-dts        Emit TypeScript declarations sidecar (default: off)
      --source-map / --no-source-map
                              Emit source map `.map` sidecar (default: off)
      --test-main <CRATE>     Discover and export the crate's test harness `main()`
      --mires-root <PATH>     Path to the Mires toolchain checkout or installed bundle
  -v, --verbose               Print verbose linker command logs
  -h, --help                  Print help
";

const HELP_COMPILE: &str = "\
Compile a standalone Rust source file directly to JavaScript via Mires

Usage: cargo mires compile <INPUT.rs> [OPTIONS]

Options:
  -o, --out <PATH>            Output JS path (default: <stem>.mjs for esm, <stem>.js for script)
      --release               Build with release optimizations (default profile: release-speed)
      --profile <PROFILE>     Profile: dev|release|release-fast|release-speed|release-size
      --ecma-target <VER>     JS syntax ceiling: 2018|2020|latest (default by profile)
      --format <FORMAT>       Output module format: esm (default: esm)
      --runtime <MODE>        Runtime shim mode: inline|external|none (default: inline)
      --shim-module <SPEC>    External runtime specifier (default: ./shim.mjs or ./shim.js)
      --dts / --no-dts        Emit TypeScript declarations (default: on for esm)
      --source-map / --no-source-map
                              Emit source map .map file (default: on)
      --boundary-checks / --no-boundary-checks
                              Validate JS arguments at exported boundaries (default: on)
      --debug-names           Keep readable top-level item names in release builds (js-minify=locals)
      --panic <MODE>          Panic strategy: abort|unwind (default: abort)
      --panic-fmt <MODE>      Panic message formatting: minimal|full (default: full in dev, minimal in release)
      --extern <NAME=PATH>    Link an external crate rlib (repeatable)
      --search <DIR>          Add a dependency library search directory (repeatable; -L dependency=<DIR>)
      --edition <YEAR>        Rust edition: 2021|2024 (default: 2021)
      --cfg <SPEC>            Add target `--cfg <SPEC>` (repeatable)
      --crate-name <NAME>     Override derived Rust crate name
      --mires-root <PATH>     Path to the Mires toolchain checkout or installed bundle
      --message-format <FMT>  Output format: human|json (default: human)
  -v, --verbose               Print verbose compiler command logs
  -h, --help                  Print help
";

const HELP_CHECK: &str = "\
Typecheck a Cargo crate against the Mires sysroot without JS codegen or linking

Usage: cargo mires check [OPTIONS]

Options:
  -p, --package <NAME>        Package to check
      --manifest-path <PATH>  Path to Cargo.toml
      --release               Check with release profile settings
      --profile <PROFILE>     Profile: dev|release|release-fast|release-speed|release-size
      --panic <MODE>          Panic strategy: abort|unwind (default: abort)
      --panic-fmt <MODE>      Panic message formatting: minimal|full (default: full in dev, minimal in release)
      --cfg <SPEC>            Add target `--cfg <SPEC>` (repeatable; e.g. `client_mode`)
      --mires-root <PATH>     Path to the Mires toolchain checkout or installed bundle
  -F, --features <LIST>       Space or comma separated Cargo features
      --all-features          Activate all available features
      --no-default-features   Do not activate the `default` feature
      --target-dir <DIR>      Override Cargo target directory
      --lib                   Check only the package's library target
      --bin <NAME>            Check only the named binary target
  -v, --verbose               Print verbose compiler/wrapper logs
  -h, --help                  Print help
";

const HELP_BUILD: &str = "\
Compile or watch a Cargo crate targeting JavaScript via Mires

Usage: cargo mires <build|watch> [OPTIONS]

Options:
  -p, --package <NAME>        Package to compile
      --manifest-path <PATH>  Path to Cargo.toml
      --release               Build with release optimizations (default profile: release-speed)
      --profile <PROFILE>     Profile: dev|release|release-fast|release-speed|release-size
      --ecma-target <VER>     JS syntax ceiling: 2018|2020|latest (default: 2020 in release-speed/fast, 2018 in release-size, latest in dev)
      --debug-names           Keep readable top-level item names in release builds (js-minify=locals)
      --format <FORMAT>       Output module format: esm (default: esm)
      --dev-esm / --no-dev-esm
                              Emit incremental per-partition ES modules in dev builds (`<stem>.parts/`)
      --runtime <MODE>        Runtime shim mode: inline|external|none (default: inline)
      --shim-module <SPEC>    External runtime specifier (e.g. `./runtime.mjs` or `solid-js/web`)
      --out-dir <DIR>         Output directory (default: <target_dir>/mires)
      --dts / --no-dts        Emit TypeScript .d.ts declarations (default: on for esm)
      --source-map / --no-source-map
                              Emit source map .map files (default: on)
      --boundary-checks / --no-boundary-checks
                              Validate JS arguments at exported boundaries (default: on)
      --use-client / --no-use-client
                              Prepend `\"use client\";` to emitted client React modules (default: off)
      --npm / --no-npm        Emit package.json in --out-dir
      --panic <MODE>          Panic strategy: abort|unwind (default: abort)
      --panic-fmt <MODE>      Panic message formatting: minimal|full (default: full in dev, minimal in release)
      --cfg <SPEC>            Add target `--cfg <SPEC>` (repeatable; e.g. `client_mode`)
      --reexport <CRATE>      Re-export `#[js_export]` items from a dependency crate (repeatable)
      --chunk <NAME:ENTRY>    Emit a named code-split chunk (repeatable)
      --shared-chunk <NAME>   Name for the shared chunk holding common items
      --discover-chunks <M>   Auto-discover `#[js_export(chunk = ...)]`: auto|on|off (default: auto)
      --message-format <FMT>  Build output format: human|json (default: human; `build` only)
      --react-report          Print React renderer, memoization, and template diagnostics
      --mires-root <PATH>     Path to the Mires toolchain checkout or installed bundle
  -F, --features <LIST>       Space or comma separated Cargo features
      --all-features          Activate all available features
      --no-default-features   Do not activate the `default` feature
      --target-dir <DIR>      Override Cargo target directory
      --lib                   Build only the package's library target
      --bin <NAME>            Build only the named binary target
  -v, --verbose               Print verbose compiler/wrapper logs
  -h, --help                  Print help
";

const HELP_ROOT: &str = "\
Cargo subcommand for compiling Rust crates to JavaScript with Mires

Usage: cargo mires <COMMAND> [OPTIONS]

Commands:
  new        Create a new Mires project (lib, vite-react, fullstack, nextjs, or esbuild)
  init       Initialize a Mires project in an existing directory
  add        Safely integrate Mires into an existing Rust and/or Vite/React project
  build      Compile a crate to JavaScript and publish artifacts
  check      Typecheck a crate against the Mires sysroot without codegen
  types      Generate `.d.mts` declarations and ambient `mires-env.d.ts` without a bundler run
  compile    Compile a standalone `.rs` file directly to JavaScript
  link       Relink cached `.o` / `.rlib` artifacts directly via `mires-link`
  test       Compile and run Rust `#[test]` suites in Node.js (with optional `--diff`)
  watch      Rebuild automatically whenever Rust sources or Cargo.toml change
  sysroot    Ensure or rebuild the cached Mires sysroot
  setup      Download and install a prebuilt Mires toolchain bundle
  toolchain  Inspect, clean, or package Mires toolchain bundles
  bindgen    Generate Rust `js_bindings!` / `#[js_interface]` from a TypeScript `.d.ts` file
  doctor     Diagnose Mires toolchain, Rust, sysroot, JS runtime, and project setup
  help       Print this message or help for a subcommand

Options:
  -h, --help     Print help
  -V, --version  Print version
";

/// Format top-level or subcommand usage help.
pub fn help_text(topic: Option<&str>) -> &'static str {
    match topic {
        Some("new") => HELP_NEW,
        Some("init") => HELP_INIT,
        Some("add") => HELP_ADD,
        Some("types") => HELP_TYPES,
        Some("doctor") => HELP_DOCTOR,
        Some("setup") => HELP_SETUP,
        Some("toolchain") => HELP_TOOLCHAIN,
        Some("bindgen") => HELP_BINDGEN,
        Some("sysroot") => HELP_SYSROOT,
        Some("test") => HELP_TEST,
        Some("link") => HELP_LINK,
        Some("compile") => HELP_COMPILE,
        Some("check") => HELP_CHECK,
        Some("build" | "watch") => HELP_BUILD,
        _ => HELP_ROOT,
    }
}

pub fn version_text() -> String {
    format!("cargo-mires {}", env!("CARGO_PKG_VERSION"))
}

#[cfg(test)]
mod tests {
    use mires_config::check_cfg_expr;

    use super::*;

    #[test]
    fn strips_cargo_subcommand_mires_prefix() {
        let direct = parse_args(["cargo-mires", "build", "--release", "--format", "esm"]).unwrap();
        let via_cargo =
            parse_args(["cargo-mires", "mires", "build", "--release", "--format=esm"]).unwrap();
        assert_eq!(direct, via_cargo);

        let Command::Build(opts) = via_cargo else {
            panic!("expected Build command");
        };
        assert_eq!(opts.compile.profile, Some(ProfileSelection::Release));
        assert_eq!(opts.emit.format, Some(OutputFormat::Esm));
    }

    #[test]
    fn parses_all_build_flags() {
        let cmd = parse_args([
            "cargo-mires",
            "mires",
            "build",
            "-p",
            "demo-app",
            "--manifest-path",
            "crates/demo/Cargo.toml",
            "--release",
            "--profile",
            "release-size",
            "--debug-names",
            "--format",
            "esm",
            "--runtime=external",
            "--out-dir",
            "dist/js",
            "--no-dts",
            "--no-source-map",
            "--npm",
            "--panic",
            "abort",
            "--mires-root=/opt/mires",
            "--features",
            "a,b",
            "--all-features",
            "--no-default-features",
            "--target-dir",
            "custom-target",
            "--bin",
            "main-app",
            "--verbose",
        ])
        .unwrap();

        let Command::Build(opts) = cmd else {
            panic!("expected Build");
        };
        assert_eq!(opts.cargo.package.as_deref(), Some("demo-app"));
        assert_eq!(
            opts.cargo.manifest_path,
            Some(PathBuf::from("crates/demo/Cargo.toml"))
        );
        assert_eq!(
            opts.compile.profile,
            Some(ProfileSelection::Explicit {
                profile: Profile::ReleaseSize,
                cargo_release: true,
            })
        );
        assert!(opts.emit.debug_names);
        assert_eq!(opts.emit.format, Some(OutputFormat::Esm));
        assert_eq!(opts.emit.runtime, Some(RuntimeMode::External));
        assert_eq!(opts.emit.out_dir, Some(PathBuf::from("dist/js")));
        assert_eq!(opts.emit.dts, Some(false));
        assert_eq!(opts.emit.source_map, Some(false));
        assert_eq!(opts.emit.npm, Some(true));
        assert_eq!(opts.compile.panic, Some(PanicMode::Abort));
        assert_eq!(opts.compile.mires_root, Some(PathBuf::from("/opt/mires")));
        assert_eq!(opts.cargo.features, vec!["a,b".to_owned()]);
        assert!(opts.cargo.all_features);
        assert!(opts.cargo.no_default_features);
        assert_eq!(opts.cargo.target_dir, Some(PathBuf::from("custom-target")));
        assert_eq!(
            opts.cargo.target_selection,
            TargetSelection::Bin("main-app".to_owned())
        );
        assert!(opts.compile.verbose);
    }

    #[test]
    fn parses_check_watch_sysroot_help_version() {
        assert!(matches!(
            parse_args(["cargo-mires", "mires", "check", "--lib"]).unwrap(),
            Command::Check(CheckCliOptions {
                cargo: CargoSelection {
                    target_selection: TargetSelection::Lib,
                    ..
                },
                ..
            })
        ));
        assert!(matches!(
            parse_args(["cargo-mires", "watch", "--dts", "--source-map"]).unwrap(),
            Command::Watch(BuildCliOptions {
                emit: BuildOverrides {
                    dts: Some(true),
                    source_map: Some(true),
                    ..
                },
                ..
            })
        ));
        assert_eq!(
            parse_args([
                "cargo-mires",
                "mires",
                "sysroot",
                "--clean",
                "--panic=abort"
            ])
            .unwrap(),
            Command::Sysroot(SysrootCliOptions {
                clean: true,
                panic: Some(PanicMode::Abort),
                ..Default::default()
            })
        );
        assert_eq!(
            parse_args(["cargo-mires", "mires", "--version"]).unwrap(),
            Command::Version
        );
        assert_eq!(
            parse_args(["cargo-mires", "mires", "--help"]).unwrap(),
            Command::Help(None)
        );
        assert_eq!(
            parse_args(["cargo-mires", "build", "--help"]).unwrap(),
            Command::Help(Some("build".to_owned()))
        );
    }

    #[test]
    fn parses_setup_and_toolchain_subcommands() {
        let valid_sha = "0123456789abcdef".repeat(4);
        let upper_sha = valid_sha.to_ascii_uppercase();
        assert_eq!(
            parse_args([
                "cargo-mires",
                "mires",
                "setup",
                "--version",
                "0.2.0",
                "--from-archive=/tmp/tc.tar.gz",
                "--sha256",
                upper_sha.as_str(),
                "--no-rustup",
                "--force",
                "--verbose",
            ])
            .unwrap(),
            Command::Setup(SetupCliOptions {
                version: Some("0.2.0".to_owned()),
                source: SetupSource::LocalArchive(PathBuf::from("/tmp/tc.tar.gz")),
                sha256: Some(Sha256Hex::parse(&valid_sha).unwrap()),
                no_rustup: true,
                force: true,
                verbose: true,
            })
        );
        assert_eq!(
            parse_args([
                "cargo-mires",
                "setup",
                "--url",
                "https://example.invalid/releases",
            ])
            .unwrap(),
            Command::Setup(SetupCliOptions {
                source: SetupSource::Download {
                    url: Some("https://example.invalid/releases".to_owned()),
                },
                ..Default::default()
            })
        );
        assert!(parse_args([
            "cargo-mires",
            "setup",
            "--from-archive",
            "/tmp/tc.tar.gz",
            "--url",
            "https://example.invalid/releases",
        ])
        .is_err());
        assert!(parse_args(["cargo-mires", "setup", "--sha256", "deadbeef"]).is_err());

        assert_eq!(
            parse_args(["cargo-mires", "mires", "toolchain", "list"]).unwrap(),
            Command::Toolchain(ToolchainCliCommand::List)
        );
        assert_eq!(
            parse_args([
                "cargo-mires",
                "toolchain",
                "path",
                "--mires-root",
                "/opt/mires"
            ])
            .unwrap(),
            Command::Toolchain(ToolchainCliCommand::Path(ToolchainPathOptions {
                mires_root: Some(PathBuf::from("/opt/mires")),
            }))
        );
        assert_eq!(
            parse_args(["cargo-mires", "toolchain", "clean", "--all"]).unwrap(),
            Command::Toolchain(ToolchainCliCommand::Clean(ToolchainCleanOptions {
                scope: CleanScope::All,
            }))
        );
        assert_eq!(
            parse_args(["cargo-mires", "toolchain", "clean", "--version=0.1.0"]).unwrap(),
            Command::Toolchain(ToolchainCliCommand::Clean(ToolchainCleanOptions {
                scope: CleanScope::Version("0.1.0".to_owned()),
            }))
        );
        assert_eq!(
            parse_args([
                "cargo-mires",
                "toolchain",
                "package",
                "--out",
                "dist/mires.tar.gz",
                "--mires-root=/src/mires",
                "--version",
                "0.1.0",
                "--host",
                "aarch64-apple-darwin",
                "--include-cli",
                "--no-sysroots",
                "-v",
            ])
            .unwrap(),
            Command::Toolchain(ToolchainCliCommand::Package(ToolchainPackageOptions {
                out: PathBuf::from("dist/mires.tar.gz"),
                mires_root: Some(PathBuf::from("/src/mires")),
                version: Some("0.1.0".to_owned()),
                host: Some("aarch64-apple-darwin".to_owned()),
                include_cli: true,
                no_sysroots: true,
                verbose: true,
            }))
        );
        assert_eq!(
            parse_args(["cargo-mires", "setup", "--help"]).unwrap(),
            Command::Help(Some("setup".to_owned()))
        );
        assert_eq!(
            parse_args(["cargo-mires", "toolchain", "--help"]).unwrap(),
            Command::Help(Some("toolchain".to_owned()))
        );
    }

    #[test]
    fn parses_test_subcommand_flags_filters_and_harness_args() {
        let cmd = parse_args([
            "cargo-mires",
            "mires",
            "test",
            "-p",
            "shared",
            "--manifest-path",
            "examples/fullstack-workspace/Cargo.toml",
            "--lib",
            "--test",
            "integ_a",
            "--tests",
            "--bin",
            "cli",
            "--release",
            "--profile",
            "release-speed",
            "--features",
            "extra",
            "--all-features",
            "--no-default-features",
            "--target-dir",
            "tmp/t",
            "--no-run",
            "--diff",
            "--compare-stdout",
            "-v",
            "my_filter",
            "--",
            "--exact",
            "--ignored",
        ])
        .unwrap();

        let Command::Test(opts) = cmd else {
            panic!("expected Test command");
        };
        assert_eq!(opts.scope, PackageScope::Package("shared".to_owned()));
        assert_eq!(
            opts.manifest_path,
            Some(PathBuf::from("examples/fullstack-workspace/Cargo.toml"))
        );
        assert!(opts.targets.lib);
        assert!(opts.targets.tests);
        assert_eq!(opts.targets.test_names, vec!["integ_a".to_owned()]);
        assert_eq!(opts.targets.bin_names, vec!["cli".to_owned()]);
        assert_eq!(
            opts.profile,
            Some(ProfileSelection::Explicit {
                profile: Profile::ReleaseSpeed,
                cargo_release: true,
            })
        );
        assert_eq!(opts.features, vec!["extra".to_owned()]);
        assert!(opts.all_features);
        assert!(opts.no_default_features);
        assert_eq!(opts.target_dir, Some(PathBuf::from("tmp/t")));
        assert!(opts.no_run);
        assert_eq!(opts.diff_mode, DiffMode::OutcomesAndStdout);
        assert!(opts.verbose);
        assert_eq!(opts.filters, vec!["my_filter".to_owned()]);
        assert_eq!(
            opts.harness_args,
            vec!["--exact".to_owned(), "--ignored".to_owned()]
        );

        let Command::Test(default_opts) = parse_args(["cargo-mires", "test"]).unwrap() else {
            panic!("expected Test command");
        };
        assert_eq!(default_opts.diff_mode, DiffMode::None);
        assert!(parse_args(["cargo-mires", "test", "--compare-stdout=yes"]).is_err());

        assert_eq!(
            parse_args(["cargo-mires", "test", "--help"]).unwrap(),
            Command::Help(Some("test".to_owned()))
        );
        assert!(parse_args(["cargo-mires", "test", "--workspace", "-p", "foo"]).is_err());

        let fixtures_a = PathBuf::from("tests").join("fixtures");
        let fixtures_b = PathBuf::from("data").join("extra");
        let fixtures_b_flag = format!("--fixture-fs={}", fixtures_b.display());
        let Command::Test(fs_opts) = parse_args([
            "cargo-mires",
            "test",
            "--fixture-fs",
            fixtures_a.to_str().unwrap(),
            &fixtures_b_flag,
        ])
        .unwrap() else {
            panic!("expected Test command");
        };
        assert_eq!(fs_opts.fixture_fs, vec![fixtures_a, fixtures_b]);
        assert!(parse_args(["cargo-mires", "test", "--fixture-fs"]).is_err());
    }

    #[test]
    fn rejects_invalid_and_conflicting_flags() {
        assert!(parse_args(["cargo-mires", "build", "--lib", "--bin", "foo"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--profile", "bogus"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--profile", "report"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--debug-names=true"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--format", "cjs"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--runtime", "weird"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--panic", "trap"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--out-dir"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--release=true"]).is_err());
        assert!(parse_args([
            "cargo-mires",
            "toolchain",
            "clean",
            "--all",
            "--version",
            "0.1.0"
        ])
        .is_err());
        assert!(parse_args(["cargo-mires", "toolchain", "package"]).is_err());
        assert!(parse_args(["cargo-mires", "toolchain", "bogus"]).is_err());
        assert!(parse_args(["cargo-mires", "bogus"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--discover-chunks", "maybe"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--message-format", "xml"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--chunk", "missing_colon"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--cfg", "123bad"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--reexport", ""]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--reexport", "123bad"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--reexport", "-leading"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--shim-module", ""]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--shared-chunk", ""]).is_err());
    }

    #[test]
    fn parses_framework_cfg_chunk_and_message_format_flags() {
        let cmd = parse_args([
            "cargo-mires",
            "mires",
            "build",
            "--cfg",
            "client_mode",
            "--cfg=mode=\"hydrate\"",
            "--reexport",
            "shared-models",
            "--reexport=ui_kit",
            "--chunk",
            "app:boot",
            "--chunk=search:init_search",
            "--shared-chunk",
            "common",
            "--discover-chunks=on",
            "--shim-module",
            "custom-runtime",
            "--message-format=json",
            "--react-report",
        ])
        .unwrap();

        let Command::Build(opts) = cmd else {
            panic!("expected Build");
        };
        assert!(opts.emit.react_report);
        assert_eq!(
            opts.compile.cfgs,
            vec![
                CfgSpec::Flag("client_mode".to_owned()),
                CfgSpec::KeyValue {
                    key: "mode".to_owned(),
                    value: "\"hydrate\"".to_owned(),
                },
            ]
        );
        assert_eq!(
            opts.emit.reexport,
            vec!["shared_models".to_owned(), "ui_kit".to_owned()]
        );
        assert_eq!(
            opts.emit.chunks,
            vec![
                ChunkSpec {
                    name: "app".to_owned(),
                    entry: "boot".to_owned(),
                },
                ChunkSpec {
                    name: "search".to_owned(),
                    entry: "init_search".to_owned(),
                },
            ]
        );
        assert_eq!(opts.emit.shared_chunk.as_deref(), Some("common"));
        assert_eq!(opts.emit.discover_chunks, Some(DiscoverChunks::On));
        assert_eq!(opts.emit.shim_module.as_deref(), Some("custom-runtime"));
        assert_eq!(opts.emit.message_format, Some(MessageFormat::Json));

        assert_eq!(
            check_cfg_expr("client_mode").as_deref(),
            Some("cfg(client_mode)")
        );
        assert_eq!(
            check_cfg_expr("mode=\"hydrate\"").as_deref(),
            Some("cfg(mode,values(any()))")
        );
    }

    #[test]
    fn parses_profiles_and_deprecated_release_aliases() {
        assert_eq!(Profile::parse("dev"), Some(Profile::Dev));
        assert_eq!(Profile::parse("release-fast"), Some(Profile::ReleaseFast));
        assert_eq!(Profile::parse("fast-release"), None);
        assert_eq!(Profile::parse("release"), Some(Profile::ReleaseSpeed));
        assert_eq!(Profile::parse("release-speed"), Some(Profile::ReleaseSpeed));
        assert_eq!(Profile::parse("release-balanced"), None);
        assert_eq!(Profile::parse("release-size"), Some(Profile::ReleaseSize));
        assert_eq!(Profile::parse("report"), None);

        assert_eq!(Profile::Dev.as_str(), "dev");
        assert_eq!(Profile::ReleaseFast.as_str(), "release-fast");
        assert_eq!(Profile::ReleaseSpeed.as_str(), "release-speed");
        assert_eq!(Profile::ReleaseSize.as_str(), "release-size");
        assert!(!Profile::Dev.is_release());
        assert!(Profile::ReleaseFast.is_release());
        assert!(Profile::ReleaseSpeed.is_release());
        assert!(Profile::ReleaseSize.is_release());

        assert_eq!(
            serde_json::to_string(&Profile::ReleaseFast).unwrap(),
            "\"release-fast\""
        );
        assert_eq!(
            serde_json::from_str::<Profile>("\"release-fast\"").unwrap(),
            Profile::ReleaseFast
        );
        assert!(serde_json::from_str::<Profile>("\"fast-release\"").is_err());

        let Command::Build(opts) =
            parse_args(["cargo-mires", "build", "--profile=release-fast"]).unwrap()
        else {
            panic!("expected Build command for --profile=release-fast");
        };
        assert_eq!(
            opts.compile.profile,
            Some(ProfileSelection::Explicit {
                profile: Profile::ReleaseFast,
                cargo_release: true,
            }),
        );
        assert!(parse_args(["cargo-mires", "build", "--profile=fast-release"]).is_err());
    }

    #[test]
    fn parses_compile_subcommand_flags_and_positional_input() {
        let cmd = parse_args([
            "cargo-mires",
            "mires",
            "compile",
            "src/hello.rs",
            "-o",
            "dist/hello.mjs",
            "--release",
            "--profile=release-size",
            "--format",
            "esm",
            "--runtime=external",
            "--shim-module",
            "./rt.js",
            "--no-dts",
            "--no-source-map",
            "--debug-names",
            "--panic",
            "abort",
            "--extern",
            "foo=deps/libfoo.rlib",
            "--extern=bar=deps/libbar.rlib",
            "--search",
            "deps",
            "--search=more_deps",
            "--edition",
            "2024",
            "--cfg",
            "client_mode",
            "--crate-name",
            "hello_mod",
            "--mires-root=/opt/mires",
            "--message-format=json",
            "-v",
        ])
        .unwrap();

        let Command::Compile(opts) = cmd else {
            panic!("expected Compile command");
        };
        assert_eq!(opts.input, PathBuf::from("src/hello.rs"));
        assert_eq!(opts.out, Some(PathBuf::from("dist/hello.mjs")));
        assert_eq!(
            opts.profile,
            Some(ProfileSelection::Explicit {
                profile: Profile::ReleaseSize,
                cargo_release: true,
            })
        );
        assert_eq!(opts.format, Some(OutputFormat::Esm));
        assert_eq!(opts.runtime, Some(RuntimeMode::External));
        assert_eq!(opts.shim_module.as_deref(), Some("./rt.js"));
        assert_eq!(opts.dts, Some(false));
        assert_eq!(opts.source_map, Some(false));
        assert!(opts.debug_names);
        assert_eq!(opts.panic, Some(PanicMode::Abort));
        assert_eq!(
            opts.externs,
            vec![
                ExternArg {
                    name: "foo".to_owned(),
                    path: PathBuf::from("deps/libfoo.rlib"),
                },
                ExternArg {
                    name: "bar".to_owned(),
                    path: PathBuf::from("deps/libbar.rlib"),
                },
            ]
        );
        assert_eq!(
            opts.search_dirs,
            vec![PathBuf::from("deps"), PathBuf::from("more_deps")]
        );
        assert_eq!(opts.edition, Some(Edition::E2024));
        assert_eq!(opts.cfgs, vec![CfgSpec::Flag("client_mode".to_owned())]);
        assert_eq!(opts.crate_name.as_deref(), Some("hello_mod"));
        assert_eq!(opts.mires_root, Some(PathBuf::from("/opt/mires")));
        assert_eq!(opts.message_format, Some(MessageFormat::Json));
        assert!(opts.verbose);

        // Minimal positional invocation with `--out` before input also works.
        let minimal = parse_args(["cargo-mires", "compile", "--out=out.mjs", "app.rs"]).unwrap();
        let Command::Compile(min_opts) = minimal else {
            panic!("expected Compile");
        };
        assert_eq!(min_opts.input, PathBuf::from("app.rs"));
        assert_eq!(min_opts.out, Some(PathBuf::from("out.mjs")));
        assert_eq!(min_opts.edition, None);
        assert_eq!(
            parse_args(["cargo-mires", "compile", "--help"]).unwrap(),
            Command::Help(Some("compile".to_owned()))
        );
    }

    #[test]
    fn rejects_invalid_compile_flags_and_missing_or_extra_inputs() {
        assert!(parse_args(["cargo-mires", "compile"]).is_err());
        assert!(parse_args(["cargo-mires", "compile", "a.rs", "b.rs"]).is_err());
        assert!(parse_args(["cargo-mires", "compile", "a.rs", "--edition", "2018"]).is_err());
        assert!(parse_args(["cargo-mires", "compile", "a.rs", "--extern", "no_equals"]).is_err());
        assert!(parse_args(["cargo-mires", "compile", "a.rs", "--extern", "1bad=x.rlib"]).is_err());
        assert!(parse_args(["cargo-mires", "compile", "a.rs", "--extern", "ok="]).is_err());
        assert!(parse_args(["cargo-mires", "compile", "a.rs", "--search", ""]).is_err());
        assert!(
            parse_args(["cargo-mires", "compile", "a.rs", "--crate-name", "bad-name"]).is_err()
        );
        assert!(parse_args(["cargo-mires", "compile", "a.rs", "--format", "cjs"]).is_err());
        assert!(parse_args(["cargo-mires", "compile", "a.rs", "--runtime", "bad"]).is_err());
        assert!(parse_args(["cargo-mires", "compile", "a.rs", "--panic", "bad"]).is_err());
        assert!(
            parse_args(["cargo-mires", "compile", "a.rs", "--message-format", "yaml"]).is_err()
        );
        assert!(parse_args(["cargo-mires", "compile", "a.rs", "--bogus"]).is_err());
    }

    #[test]
    fn parses_link_subcommand_flags() {
        let cmd = parse_args([
            "cargo-mires",
            "mires",
            "link",
            "-o",
            "dist/app.mjs",
            "--obj",
            "build/a.o",
            "--obj=build/b.o",
            "--rlib",
            "sysroot/libcore.rlib",
            "--rlib=deps/libfoo.rlib",
            "--root",
            "entry",
            "--chunk",
            "app:entry",
            "--format",
            "esm",
            "--runtime=external",
            "--shim-module",
            "./rt.mjs",
            "--release",
            "--profile=release-size",
            "--opt",
            "off",
            "--minify",
            "locals",
            "--dts",
            "--source-map",
            "--test-main",
            "my_crate",
            "--mires-root=/opt/mires",
            "-v",
        ])
        .unwrap();

        let Command::Link(opts) = cmd else {
            panic!("expected Link command");
        };
        assert_eq!(opts.out, PathBuf::from("dist/app.mjs"));
        assert_eq!(
            opts.objects,
            vec![PathBuf::from("build/a.o"), PathBuf::from("build/b.o")]
        );
        assert_eq!(
            opts.rlibs,
            vec![
                PathBuf::from("sysroot/libcore.rlib"),
                PathBuf::from("deps/libfoo.rlib"),
            ]
        );
        assert_eq!(opts.roots, vec!["entry".to_owned()]);
        assert_eq!(
            opts.chunks,
            vec![ChunkSpec {
                name: "app".to_owned(),
                entry: "entry".to_owned(),
            }]
        );
        assert_eq!(opts.format, Some(OutputFormat::Esm));
        assert_eq!(opts.runtime, Some(RuntimeMode::External));
        assert_eq!(opts.shim_module.as_deref(), Some("./rt.mjs"));
        assert_eq!(
            opts.profile,
            Some(ProfileSelection::Explicit {
                profile: Profile::ReleaseSize,
                cargo_release: true,
            })
        );
        assert_eq!(opts.opt, Some(false));
        assert_eq!(opts.minify, Some(MinifyMode::Locals));
        assert_eq!(opts.dts, Some(true));
        assert_eq!(opts.source_map, Some(true));
        assert_eq!(opts.test_main.as_deref(), Some("my_crate"));
        assert_eq!(opts.mires_root, Some(PathBuf::from("/opt/mires")));
        assert!(opts.verbose);

        let neg = parse_args([
            "cargo-mires",
            "link",
            "--out=out.js",
            "--obj",
            "a.o",
            "--no-dts",
            "--no-source-map",
        ])
        .unwrap();
        let Command::Link(neg_opts) = neg else {
            panic!("expected Link");
        };
        assert_eq!(neg_opts.dts, Some(false));
        assert_eq!(neg_opts.source_map, Some(false));

        assert_eq!(
            parse_args(["cargo-mires", "link", "--help"]).unwrap(),
            Command::Help(Some("link".to_owned()))
        );
    }

    #[test]
    fn parses_panic_fmt_flag_and_profile_defaults() {
        assert_eq!(PanicFmt::parse("minimal"), Some(PanicFmt::Minimal));
        assert_eq!(PanicFmt::parse("full"), Some(PanicFmt::Full));
        assert_eq!(PanicFmt::parse("other"), None);
        assert_eq!(PanicFmt::Minimal.as_str(), "minimal");
        assert_eq!(PanicFmt::Full.as_str(), "full");
        assert_eq!(PanicFmt::default_for_profile(Profile::Dev), PanicFmt::Full);
        assert_eq!(
            PanicFmt::default_for_profile(Profile::ReleaseFast),
            PanicFmt::Minimal
        );
        assert_eq!(
            PanicFmt::default_for_profile(Profile::ReleaseSpeed),
            PanicFmt::Minimal
        );
        assert_eq!(
            PanicFmt::default_for_profile(Profile::ReleaseSize),
            PanicFmt::Minimal
        );

        let Command::Build(b) =
            parse_args(["cargo-mires", "build", "--panic-fmt", "full"]).unwrap()
        else {
            panic!("expected Build");
        };
        assert_eq!(b.compile.panic_fmt, Some(PanicFmt::Full));

        let Command::Compile(c) =
            parse_args(["cargo-mires", "compile", "a.rs", "--panic-fmt=minimal"]).unwrap()
        else {
            panic!("expected Compile");
        };
        assert_eq!(c.panic_fmt, Some(PanicFmt::Minimal));

        let Command::Test(t) =
            parse_args(["cargo-mires", "test", "--panic-fmt", "minimal"]).unwrap()
        else {
            panic!("expected Test");
        };
        assert_eq!(t.panic_fmt, Some(PanicFmt::Minimal));

        let Command::Sysroot(s) =
            parse_args(["cargo-mires", "sysroot", "--panic-fmt=minimal"]).unwrap()
        else {
            panic!("expected Sysroot");
        };
        assert_eq!(s.panic_fmt, Some(PanicFmt::Minimal));

        assert!(parse_args(["cargo-mires", "build", "--panic-fmt", "bogus"]).is_err());
        assert!(parse_args(["cargo-mires", "compile", "a.rs", "--panic-fmt", "bogus"]).is_err());
        assert!(parse_args(["cargo-mires", "test", "--panic-fmt", "bogus"]).is_err());
        assert!(parse_args(["cargo-mires", "sysroot", "--panic-fmt", "bogus"]).is_err());
    }

    #[test]
    fn parses_bindgen_subcommand_and_validates_flags() {
        let Command::Bindgen(opts) = parse_args([
            "cargo-mires",
            "bindgen",
            "node_modules/chart.js/dist/index.d.ts",
            "--module",
            "chart.js",
            "-o",
            "src/chart.rs",
            "--include",
            "Chart,ChartOptions",
            "--include=Plugin",
            "--use-mires-web",
            "--react",
            "--no-follow",
            "--no-header",
            "--strict",
            "--check",
        ])
        .unwrap() else {
            panic!("expected Bindgen command");
        };
        assert_eq!(opts.input, "node_modules/chart.js/dist/index.d.ts");
        assert_eq!(opts.target, BindgenTarget::Module("chart.js".to_owned()));
        assert_eq!(opts.output, Some(PathBuf::from("src/chart.rs")));
        assert_eq!(opts.include, vec!["Chart", "ChartOptions", "Plugin"]);
        assert!(opts.use_mires_web);
        assert!(opts.use_mires_react);
        assert!(opts.no_follow);
        assert!(opts.no_header);
        assert!(opts.strict);
        assert!(opts.check);

        assert_eq!(
            parse_args(["cargo-mires", "bindgen", "--help"]).unwrap(),
            Command::Help(Some("bindgen".to_owned()))
        );
        assert!(parse_args(["cargo-mires", "bindgen"]).is_err());
        assert!(parse_args(["cargo-mires", "bindgen", "a.d.ts", "b.d.ts"]).is_err());
        assert!(parse_args([
            "cargo-mires",
            "bindgen",
            "a.d.ts",
            "--global",
            "--module",
            "x"
        ])
        .is_err());
        assert!(parse_args(["cargo-mires", "bindgen", "a.d.ts", "--no-follow=1"]).is_err());
        assert!(parse_args(["cargo-mires", "bindgen", "a.d.ts", "--react=1"]).is_err());
        assert!(parse_args(["cargo-mires", "bindgen", "a.d.ts", "--bogus"]).is_err());
    }

    #[test]
    fn parses_bindgen_bare_package_specifier() {
        let Command::Bindgen(opts) =
            parse_args(["cargo-mires", "bindgen", "@scope/pkg", "-o", "src/pkg.rs"]).unwrap()
        else {
            panic!("expected Bindgen command");
        };
        assert_eq!(opts.input, "@scope/pkg");
        assert_eq!(opts.output, Some(PathBuf::from("src/pkg.rs")));
        assert!(!opts.no_follow);
        assert_eq!(opts.target, BindgenTarget::Auto);
    }

    #[test]
    fn rejects_invalid_link_flags_and_missing_out() {
        assert!(parse_args(["cargo-mires", "link", "--obj", "a.o"]).is_err());
        assert!(parse_args(["cargo-mires", "link", "-o", "a.mjs", "--opt", "maybe"]).is_err());
        assert!(parse_args(["cargo-mires", "link", "-o", "a.mjs", "--minify", "ultra"]).is_err());
        assert!(parse_args(["cargo-mires", "link", "-o", "a.mjs", "--format", "cjs"]).is_err());
        assert!(parse_args(["cargo-mires", "link", "-o", "a.mjs", "--runtime", "bad"]).is_err());
        assert!(parse_args(["cargo-mires", "link", "-o", "a.mjs", "--chunk", "nocolon"]).is_err());
        assert!(parse_args(["cargo-mires", "link", "-o", "a.mjs", "--root", ""]).is_err());
        assert!(parse_args(["cargo-mires", "link", "-o", "a.mjs", "--bogus"]).is_err());
    }

    #[test]
    fn parses_dev_esm_flags_for_build_and_watch() {
        let Command::Build(build_on) = parse_args(["cargo-mires", "build", "--dev-esm"]).unwrap()
        else {
            panic!("expected Build command");
        };
        assert_eq!(build_on.emit.dev_esm, Some(true));

        let Command::Build(build_off) =
            parse_args(["cargo-mires", "build", "--no-dev-esm"]).unwrap()
        else {
            panic!("expected Build command");
        };
        assert_eq!(build_off.emit.dev_esm, Some(false));

        let Command::Watch(watch_on) = parse_args(["cargo-mires", "watch", "--dev-esm"]).unwrap()
        else {
            panic!("expected Watch command");
        };
        assert_eq!(watch_on.emit.dev_esm, Some(true));

        assert!(parse_args(["cargo-mires", "build", "--dev-esm=true"]).is_err());
        assert!(parse_args(["cargo-mires", "watch", "--no-dev-esm=false"]).is_err());
    }

    #[test]
    fn parses_ecma_target_flag_across_subcommands() {
        let Command::Build(b) =
            parse_args(["cargo-mires", "build", "--ecma-target", "2020"]).unwrap()
        else {
            panic!("expected Build");
        };
        assert_eq!(b.emit.ecma_target, Some(EcmaTarget::Es2020));

        let Command::Watch(w) = parse_args(["cargo-mires", "watch", "--ecma-target=2018"]).unwrap()
        else {
            panic!("expected Watch");
        };
        assert_eq!(w.emit.ecma_target, Some(EcmaTarget::Es2018));

        let Command::Compile(c) =
            parse_args(["cargo-mires", "compile", "a.rs", "--ecma-target=latest"]).unwrap()
        else {
            panic!("expected Compile");
        };
        assert_eq!(c.ecma_target, Some(EcmaTarget::Latest));

        let Command::Link(l) = parse_args([
            "cargo-mires",
            "link",
            "-o",
            "out.mjs",
            "--ecma-target",
            "es2020",
        ])
        .unwrap() else {
            panic!("expected Link");
        };
        assert_eq!(l.ecma_target, Some(EcmaTarget::Es2020));

        let Command::Test(t) = parse_args(["cargo-mires", "test", "--ecma-target=2018"]).unwrap()
        else {
            panic!("expected Test");
        };
        assert_eq!(t.ecma_target, Some(EcmaTarget::Es2018));

        assert!(parse_args(["cargo-mires", "build", "--ecma-target", "2021"]).is_err());
        assert!(parse_args(["cargo-mires", "compile", "a.rs", "--ecma-target=2021"]).is_err());
        assert!(
            parse_args(["cargo-mires", "link", "-o", "a.mjs", "--ecma-target", "bad"]).is_err()
        );
        assert!(parse_args(["cargo-mires", "test", "--ecma-target", ""]).is_err());
        assert!(parse_args(["cargo-mires", "sysroot", "--ecma-target", "2020"]).is_err());

        assert_eq!(
            serde_json::to_string(&EcmaTarget::Es2018).unwrap(),
            "\"2018\""
        );
        assert_eq!(
            serde_json::to_string(&EcmaTarget::Es2020).unwrap(),
            "\"2020\""
        );
        assert_eq!(
            serde_json::to_string(&EcmaTarget::Latest).unwrap(),
            "\"latest\""
        );
        assert_eq!(
            serde_json::from_str::<EcmaTarget>("\"2020\"").unwrap(),
            EcmaTarget::Es2020
        );
        assert_eq!(
            serde_json::from_str::<EcmaTarget>("\"es2020\"").unwrap(),
            EcmaTarget::Es2020
        );
    }

    #[test]
    fn parses_new_and_init_subcommands() {
        assert_eq!(
            parse_args(["cargo-mires", "mires", "new", "my-lib"]).unwrap(),
            Command::Scaffold(ScaffoldCliOptions {
                mode: ScaffoldMode::New,
                path: PathBuf::from("my-lib"),
                name: None,
                template: ScaffoldTemplate::Lib,
                mires_path: None,
                ssr: false,
                force: false,
            })
        );

        assert_eq!(
            parse_args([
                "cargo-mires",
                "new",
                "apps/web",
                "-t",
                "vite-react",
                "--name",
                "web-app",
                "--mires-path=/opt/mires",
                "--ssr",
                "--force",
            ])
            .unwrap(),
            Command::Scaffold(ScaffoldCliOptions {
                mode: ScaffoldMode::New,
                path: PathBuf::from("apps/web"),
                name: Some("web-app".to_owned()),
                template: ScaffoldTemplate::ViteReact,
                mires_path: Some(PathBuf::from("/opt/mires")),
                ssr: true,
                force: true,
            })
        );

        assert_eq!(
            parse_args(["cargo-mires", "init", "--template=react"]).unwrap(),
            Command::Scaffold(ScaffoldCliOptions {
                mode: ScaffoldMode::Init,
                path: PathBuf::from("."),
                name: None,
                template: ScaffoldTemplate::ViteReact,
                mires_path: None,
                ssr: false,
                force: false,
            })
        );

        assert_eq!(
            parse_args(["cargo-mires", "init", "ws", "-t", "fullstack"]).unwrap(),
            Command::Scaffold(ScaffoldCliOptions {
                mode: ScaffoldMode::Init,
                path: PathBuf::from("ws"),
                name: None,
                template: ScaffoldTemplate::Fullstack,
                mires_path: None,
                ssr: false,
                force: false,
            })
        );

        assert_eq!(
            parse_args(["cargo-mires", "new", "web-next", "-t", "next"]).unwrap(),
            Command::Scaffold(ScaffoldCliOptions {
                mode: ScaffoldMode::New,
                path: PathBuf::from("web-next"),
                name: None,
                template: ScaffoldTemplate::Nextjs,
                mires_path: None,
                ssr: false,
                force: false,
            })
        );

        assert_eq!(
            parse_args(["cargo-mires", "new", "bundle-app", "--template=esbuild"]).unwrap(),
            Command::Scaffold(ScaffoldCliOptions {
                mode: ScaffoldMode::New,
                path: PathBuf::from("bundle-app"),
                name: None,
                template: ScaffoldTemplate::Esbuild,
                mires_path: None,
                ssr: false,
                force: false,
            })
        );

        assert_eq!(
            parse_args(["cargo-mires", "new", "--help"]).unwrap(),
            Command::Help(Some("new".to_owned()))
        );
        assert_eq!(
            parse_args(["cargo-mires", "init", "-h"]).unwrap(),
            Command::Help(Some("init".to_owned()))
        );

        assert!(parse_args(["cargo-mires", "new"]).is_err());
        assert!(parse_args(["cargo-mires", "new", "a", "b"]).is_err());
        assert!(parse_args(["cargo-mires", "new", "a", "--template", "unknown"]).is_err());
        assert!(parse_args(["cargo-mires", "init", "--force=true"]).is_err());
    }

    #[test]
    fn parses_doctor_subcommand() {
        assert_eq!(
            parse_args(["cargo-mires", "mires", "doctor"]).unwrap(),
            Command::Doctor(DoctorCliOptions::default())
        );
        assert_eq!(
            parse_args([
                "cargo-mires",
                "doctor",
                "--json",
                "--mires-root",
                "/opt/mires",
                "--manifest-path=app/Cargo.toml",
                "--project",
                "-p",
                "demo",
            ])
            .unwrap(),
            Command::Doctor(DoctorCliOptions {
                manifest_path: Some(PathBuf::from("app/Cargo.toml")),
                package: Some("demo".to_owned()),
                mires_root: Some(PathBuf::from("/opt/mires")),
                project: true,
                json: true,
            })
        );
        assert_eq!(
            parse_args(["cargo-mires", "doctor", "--help"]).unwrap(),
            Command::Help(Some("doctor".to_owned()))
        );
        assert!(parse_args(["cargo-mires", "doctor", "--unknown"]).is_err());
        assert!(parse_args(["cargo-mires", "doctor", "--json=1"]).is_err());
    }

    #[test]
    fn rejects_build_only_flags_on_check_and_message_format_on_watch() {
        for flag in [
            "--out-dir",
            "--npm",
            "--no-npm",
            "--dev-esm",
            "--no-dev-esm",
            "--chunk",
            "--shared-chunk",
            "--discover-chunks",
            "--use-client",
            "--no-use-client",
            "--dts",
            "--no-dts",
            "--source-map",
            "--no-source-map",
            "--boundary-checks",
            "--no-boundary-checks",
            "--format",
            "--runtime",
            "--shim-module",
            "--ecma-target",
            "--debug-names",
            "--reexport",
            "--message-format",
            "--react-report",
        ] {
            let err = parse_args(["cargo-mires", "check", flag]).unwrap_err();
            assert_eq!(
                err.to_string(),
                format!(
                    "option `{flag}` is not supported by `check` (build/emit-only option; use `cargo mires build`)"
                ),
                "unexpected error for `check {flag}`"
            );
        }

        let watch_err = parse_args(["cargo-mires", "watch", "--message-format", "json"])
            .unwrap_err()
            .to_string();
        assert_eq!(
            watch_err,
            "option `--message-format` is not supported by `watch` (use `cargo mires build`)"
        );

        // Valid check flags produce a typed `CheckCliOptions`.
        let Command::Check(checked) = parse_args([
            "cargo-mires",
            "check",
            "-p",
            "demo",
            "--release",
            "--panic",
            "unwind",
            "--cfg",
            "web",
            "--lib",
        ])
        .unwrap() else {
            panic!("expected Check command");
        };
        assert_eq!(checked.cargo.package.as_deref(), Some("demo"));
        assert_eq!(checked.cargo.target_selection, TargetSelection::Lib);
        assert_eq!(checked.compile.profile, Some(ProfileSelection::Release));
        assert_eq!(checked.compile.panic, Some(PanicMode::Unwind));
        assert_eq!(checked.compile.cfgs, vec![CfgSpec::Flag("web".to_owned())]);

        // Help text for `build` documents `--use-client` and `--no-boundary-checks`.
        let build_help = help_text(Some("build"));
        assert!(build_help.contains("--use-client"), "{build_help}");
        assert!(build_help.contains("--no-boundary-checks"), "{build_help}");
    }

    #[test]
    fn parses_boundary_checks_types_target_test_extras_bindgen_sync_and_add_bundlers() {
        let Command::Build(b) =
            parse_args(["cargo-mires", "build", "--no-boundary-checks"]).unwrap()
        else {
            panic!("expected Build");
        };
        assert_eq!(b.emit.boundary_checks, Some(false));

        let Command::Compile(c) =
            parse_args(["cargo-mires", "compile", "a.rs", "--boundary-checks"]).unwrap()
        else {
            panic!("expected Compile");
        };
        assert_eq!(c.boundary_checks, Some(true));

        let Command::Types(t) = parse_args(["cargo-mires", "types", "--lib"]).unwrap() else {
            panic!("expected Types");
        };
        assert_eq!(t.target_selection, TargetSelection::Lib);
        let Command::Types(t_bin) = parse_args(["cargo-mires", "types", "--bin", "app"]).unwrap()
        else {
            panic!("expected Types");
        };
        assert_eq!(
            t_bin.target_selection,
            TargetSelection::Bin("app".to_owned())
        );
        assert!(parse_args(["cargo-mires", "types", "--lib", "--bin", "app"]).is_err());

        let Command::Test(test_opts) = parse_args([
            "cargo-mires",
            "test",
            "--cfg",
            "client_mode",
            "--runtime",
            "bun",
            "--dom",
        ])
        .unwrap() else {
            panic!("expected Test");
        };
        assert_eq!(
            test_opts.cfgs,
            vec![CfgSpec::Flag("client_mode".to_owned())]
        );
        assert_eq!(test_opts.runtime, TestJsRuntime::Bun);
        assert!(test_opts.dom);
        assert!(parse_args(["cargo-mires", "test", "--runtime", "v8"]).is_err());

        let Command::Bindgen(bg_sync) = parse_args([
            "cargo-mires",
            "bindgen",
            "--sync",
            "--check",
            "--ts-resolve",
            "-p",
            "web",
        ])
        .unwrap() else {
            panic!("expected Bindgen");
        };
        assert!(bg_sync.sync);
        assert!(bg_sync.check);
        assert_eq!(bg_sync.ts_resolve, Some(true));
        assert_eq!(bg_sync.package.as_deref(), Some("web"));
        assert!(parse_args(["cargo-mires", "bindgen", "--sync", "marked"]).is_err());
        assert!(parse_args(["cargo-mires", "bindgen", "--sync", "-o", "src/a.rs"]).is_err());

        let Command::Add(add_opts) =
            parse_args(["cargo-mires", "add", "--nextjs", "--esbuild", "--react"]).unwrap()
        else {
            panic!("expected Add");
        };
        assert!(add_opts.nextjs);
        assert!(add_opts.esbuild);
        assert!(add_opts.react);
    }
}
