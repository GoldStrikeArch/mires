//! Command-line argument parsing and core configuration types for `cargo-mires`.

use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;

pub use mires_config::{
    check_cfg_expr, is_valid_cfg_ident, DiscoverChunks, Modules as OutputFormat, PanicMode,
    Profile, RuntimeMode,
};

use crate::error::{MiresError, Result};

/// Panic message formatting mode (`--panic-fmt minimal|full`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PanicFmt {
    /// Strip `core::fmt::Formatter` from stdlib panic paths (`--cfg mires_panic_fmt_minimal`).
    Minimal,
    /// Format dynamic panic messages (e.g. `panic!("{x}")`, `Result::unwrap` Debug payloads).
    Full,
}

impl PanicFmt {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Full => "full",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "minimal" => Some(Self::Minimal),
            "full" => Some(Self::Full),
            _ => None,
        }
    }

    /// Profile default: `Full` in `dev`, `Minimal` in release profiles.
    pub const fn default_for_profile(profile: Profile) -> Self {
        match profile {
            Profile::Dev => Self::Full,
            Profile::ReleaseSpeed | Profile::ReleaseSize => Self::Minimal,
        }
    }
}

impl fmt::Display for PanicFmt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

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

/// Rust edition for single-file compilation (`cargo mires compile --edition`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Edition {
    #[default]
    E2021,
    E2024,
}

impl Edition {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::E2021 => "2021",
            Self::E2024 => "2024",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "2021" => Some(Self::E2021),
            "2024" => Some(Self::E2024),
            _ => None,
        }
    }
}

impl fmt::Display for Edition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Minification mode for `cargo mires link --minify`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LinkMinifyMode {
    #[default]
    Off,
    Locals,
    On,
}

impl LinkMinifyMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Locals => "locals",
            Self::On => "on",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "off" => Some(Self::Off),
            "locals" => Some(Self::Locals),
            "on" => Some(Self::On),
            _ => None,
        }
    }
}

impl fmt::Display for LinkMinifyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validate and normalize a `--cfg <SPEC>` value (e.g. `client_mode` or `foo="bar"`).
pub fn normalize_cfg_spec(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(MiresError::Cli(
            "option `--cfg` requires a non-empty cfg specification".to_owned(),
        ));
    }
    if let Some((key, value)) = trimmed.split_once('=') {
        let key = key.trim();
        let value = value.trim();
        if !is_valid_cfg_ident(key) || value.is_empty() {
            return Err(MiresError::Cli(format!(
                "invalid value `{raw}` for `--cfg` (expected `<ident>` or `<ident>=\"<value>\"`)"
            )));
        }
        if value.chars().any(char::is_whitespace) {
            return Err(MiresError::Cli(format!(
                "invalid value `{raw}` for `--cfg`: whitespace inside cfg value is not supported"
            )));
        }
        Ok(format!("{key}={value}"))
    } else if is_valid_cfg_ident(trimmed) {
        Ok(trimmed.to_owned())
    } else {
        Err(MiresError::Cli(format!(
            "invalid value `{raw}` for `--cfg` (expected `<ident>` or `<ident>=\"<value>\"`)"
        )))
    }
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

/// CLI options shared by `build`, `check`, and `watch`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BuildCliOptions {
    pub package: Option<String>,
    pub manifest_path: Option<PathBuf>,
    pub release: bool,
    pub profile: Option<Profile>,
    pub debug_names: bool,
    pub format: Option<OutputFormat>,
    pub runtime: Option<RuntimeMode>,
    pub out_dir: Option<PathBuf>,
    pub dts: Option<bool>,
    pub source_map: Option<bool>,
    pub npm: Option<bool>,
    pub panic: Option<PanicMode>,
    pub panic_fmt: Option<PanicFmt>,
    pub mires_root: Option<PathBuf>,
    pub features: Vec<String>,
    pub all_features: bool,
    pub no_default_features: bool,
    pub target_dir: Option<PathBuf>,
    pub target_selection: TargetSelection,
    pub cfgs: Vec<String>,
    pub reexport: Vec<String>,
    pub chunks: Vec<String>,
    pub islands: Vec<String>,
    pub shared_chunk: Option<String>,
    pub discover_chunks: Option<DiscoverChunks>,
    pub shim_module: Option<String>,
    pub message_format: Option<MessageFormat>,
    pub verbose: bool,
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
    pub package: Option<String>,
    pub workspace: bool,
    pub manifest_path: Option<PathBuf>,
    pub release: bool,
    pub profile: Option<Profile>,
    pub panic: Option<PanicMode>,
    pub panic_fmt: Option<PanicFmt>,
    pub mires_root: Option<PathBuf>,
    pub features: Vec<String>,
    pub all_features: bool,
    pub no_default_features: bool,
    pub target_dir: Option<PathBuf>,
    pub targets: TestTargetFilter,
    pub no_run: bool,
    pub diff: bool,
    pub compare_stdout: bool,
    pub verbose: bool,
    pub filters: Vec<String>,
    pub harness_args: Vec<String>,
}

/// CLI options for `cargo mires sysroot`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SysrootCliOptions {
    pub clean: bool,
    pub release: bool,
    pub profile: Option<Profile>,
    pub panic: Option<PanicMode>,
    pub panic_fmt: Option<PanicFmt>,
    pub mires_root: Option<PathBuf>,
    pub manifest_path: Option<PathBuf>,
    pub package: Option<String>,
    pub verbose: bool,
}

/// CLI options for `cargo mires setup`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SetupCliOptions {
    pub version: Option<String>,
    pub from_archive: Option<PathBuf>,
    pub url: Option<String>,
    pub sha256: Option<String>,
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
    pub all: bool,
    pub version: Option<String>,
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
    pub release: bool,
    pub profile: Option<Profile>,
    pub format: Option<OutputFormat>,
    pub runtime: Option<RuntimeMode>,
    pub shim_module: Option<String>,
    pub dts: Option<bool>,
    pub source_map: Option<bool>,
    pub debug_names: bool,
    pub panic: Option<PanicMode>,
    pub panic_fmt: Option<PanicFmt>,
    pub externs: Vec<String>,
    pub search_dirs: Vec<PathBuf>,
    pub edition: Option<Edition>,
    pub cfgs: Vec<String>,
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
    pub chunks: Vec<String>,
    pub format: Option<OutputFormat>,
    pub runtime: Option<RuntimeMode>,
    pub shim_module: Option<String>,
    pub release: bool,
    pub profile: Option<Profile>,
    pub opt: Option<bool>,
    pub minify: Option<LinkMinifyMode>,
    pub dts: Option<bool>,
    pub source_map: Option<bool>,
    pub test_main: Option<String>,
    pub mires_root: Option<PathBuf>,
    pub verbose: bool,
}

/// CLI options for `cargo mires bindgen` (TypeScript `.d.ts` → `js_bindings!` generator).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BindgenCliOptions {
    pub input: String,
    pub output: Option<PathBuf>,
    pub module: Option<String>,
    pub global: bool,
    pub include: Vec<String>,
    pub use_mires_web: bool,
    pub no_follow: bool,
    pub no_header: bool,
}

/// Parsed top-level command.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Command {
    Build(BuildCliOptions),
    Check(BuildCliOptions),
    Compile(CompileCliOptions),
    Link(LinkCliOptions),
    Test(TestCliOptions),
    Watch(BuildCliOptions),
    Sysroot(SysrootCliOptions),
    Setup(SetupCliOptions),
    Toolchain(ToolchainCliCommand),
    Bindgen(BindgenCliOptions),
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
        "build" => parse_build_like(rest).map(|parsed| match parsed {
            ParsedSubcommand::Help => Command::Help(Some("build".to_owned())),
            ParsedSubcommand::Opts(opts) => Command::Build(opts),
        }),
        "check" => parse_build_like(rest).map(|parsed| match parsed {
            ParsedSubcommand::Help => Command::Help(Some("check".to_owned())),
            ParsedSubcommand::Opts(opts) => Command::Check(opts),
        }),
        "compile" => parse_compile(rest).map(|parsed| match parsed {
            ParsedSubcommand::Help => Command::Help(Some("compile".to_owned())),
            ParsedSubcommand::Opts(opts) => Command::Compile(opts),
        }),
        "link" => parse_link(rest).map(|parsed| match parsed {
            ParsedSubcommand::Help => Command::Help(Some("link".to_owned())),
            ParsedSubcommand::Opts(opts) => Command::Link(opts),
        }),
        "test" => parse_test(rest).map(|parsed| match parsed {
            ParsedSubcommand::Help => Command::Help(Some("test".to_owned())),
            ParsedSubcommand::Opts(opts) => Command::Test(opts),
        }),
        "watch" => parse_build_like(rest).map(|parsed| match parsed {
            ParsedSubcommand::Help => Command::Help(Some("watch".to_owned())),
            ParsedSubcommand::Opts(opts) => Command::Watch(opts),
        }),
        "sysroot" => parse_sysroot(rest).map(|parsed| match parsed {
            ParsedSubcommand::Help => Command::Help(Some("sysroot".to_owned())),
            ParsedSubcommand::Opts(opts) => Command::Sysroot(opts),
        }),
        "setup" => parse_setup(rest).map(|parsed| match parsed {
            ParsedSubcommand::Help => Command::Help(Some("setup".to_owned())),
            ParsedSubcommand::Opts(opts) => Command::Setup(opts),
        }),
        "toolchain" => parse_toolchain(rest).map(|parsed| match parsed {
            ParsedSubcommand::Help => Command::Help(Some("toolchain".to_owned())),
            ParsedSubcommand::Opts(cmd) => Command::Toolchain(cmd),
        }),
        "bindgen" => parse_bindgen(rest).map(|parsed| match parsed {
            ParsedSubcommand::Help => Command::Help(Some("bindgen".to_owned())),
            ParsedSubcommand::Opts(opts) => Command::Bindgen(opts),
        }),
        other => Err(MiresError::Cli(format!(
            "unknown subcommand `{other}` (expected `build`, `check`, `compile`, `link`, `test`, `watch`, `sysroot`, `setup`, `toolchain`, or `bindgen`)"
        ))),
    }
}

enum ParsedSubcommand<T> {
    Help,
    Opts(T),
}

fn parse_build_like(args: &[String]) -> Result<ParsedSubcommand<BuildCliOptions>> {
    let mut opts = BuildCliOptions::default();
    let mut index = 0;

    while index < args.len() {
        let arg = &args[index];
        if matches!(arg.as_str(), "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        match flag {
            "-p" | "--package" => {
                opts.package = Some(take_value(args, &mut index, flag, inline_value)?);
            }
            "--manifest-path" => {
                opts.manifest_path = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "--release" => {
                reject_value(flag, inline_value)?;
                opts.release = true;
            }
            "--profile" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let profile = Profile::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--profile` \
                         (expected `dev`, `release`, `release-speed`, or `release-size`)"
                    ))
                })?;
                opts.profile = Some(profile);
            }
            "--debug-names" => {
                reject_value(flag, inline_value)?;
                opts.debug_names = true;
            }
            "--format" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let format = OutputFormat::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--format` (expected `esm` or `script`)"
                    ))
                })?;
                opts.format = Some(format);
            }
            "--runtime" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let runtime = RuntimeMode::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--runtime` (expected `inline`, `external`, or `none`)"
                    ))
                })?;
                opts.runtime = Some(runtime);
            }
            "--out-dir" => {
                opts.out_dir = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "--dts" => {
                reject_value(flag, inline_value)?;
                opts.dts = Some(true);
            }
            "--no-dts" => {
                reject_value(flag, inline_value)?;
                opts.dts = Some(false);
            }
            "--source-map" => {
                reject_value(flag, inline_value)?;
                opts.source_map = Some(true);
            }
            "--no-source-map" => {
                reject_value(flag, inline_value)?;
                opts.source_map = Some(false);
            }
            "--npm" => {
                reject_value(flag, inline_value)?;
                opts.npm = Some(true);
            }
            "--no-npm" => {
                reject_value(flag, inline_value)?;
                opts.npm = Some(false);
            }
            "--panic" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let panic = PanicMode::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--panic` (expected `unwind` or `abort`)"
                    ))
                })?;
                opts.panic = Some(panic);
            }
            "--panic-fmt" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let panic_fmt = PanicFmt::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--panic-fmt` (expected `minimal` or `full`)"
                    ))
                })?;
                opts.panic_fmt = Some(panic_fmt);
            }
            "--mires-root" => {
                opts.mires_root = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "-F" | "--features" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                opts.features.push(raw);
            }
            "--all-features" => {
                reject_value(flag, inline_value)?;
                opts.all_features = true;
            }
            "--no-default-features" => {
                reject_value(flag, inline_value)?;
                opts.no_default_features = true;
            }
            "--target-dir" => {
                opts.target_dir = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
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
                let name = take_value(args, &mut index, flag, inline_value)?;
                if opts.target_selection == TargetSelection::Lib {
                    return Err(MiresError::Cli(
                        "cannot pass both `--lib` and `--bin`".to_owned(),
                    ));
                }
                opts.target_selection = TargetSelection::Bin(name);
            }
            "--cfg" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                opts.cfgs.push(normalize_cfg_spec(&raw)?);
            }
            "--reexport" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                if normalize_reexport_crate(&raw).is_none() {
                    return Err(MiresError::Cli(format!(
                        "invalid value `{raw}` for `--reexport` (expected a valid Rust crate name)"
                    )));
                }
                opts.reexport.push(raw.trim().to_owned());
            }
            "--chunk" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                validate_chunk_arg(&raw)?;
                opts.chunks.push(raw);
            }
            "--island" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                validate_island_arg(&raw)?;
                opts.islands.push(raw);
            }
            "--shared-chunk" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                if raw.trim().is_empty() {
                    return Err(MiresError::Cli(
                        "option `--shared-chunk` requires a non-empty chunk name".to_owned(),
                    ));
                }
                opts.shared_chunk = Some(raw);
            }
            "--discover-chunks" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let mode = DiscoverChunks::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--discover-chunks` (expected `auto`, `on`, or `off`)"
                    ))
                })?;
                opts.discover_chunks = Some(mode);
            }
            "--shim-module" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                if raw.trim().is_empty() {
                    return Err(MiresError::Cli(
                        "option `--shim-module` requires a non-empty module specifier".to_owned(),
                    ));
                }
                opts.shim_module = Some(raw);
            }
            "--message-format" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let format = MessageFormat::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--message-format` (expected `human` or `json`)"
                    ))
                })?;
                opts.message_format = Some(format);
            }
            "-v" | "--verbose" => {
                reject_value(flag, inline_value)?;
                opts.verbose = true;
            }
            other => {
                return Err(MiresError::Cli(format!("unknown option `{other}`")));
            }
        }
        index += 1;
    }

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_compile(args: &[String]) -> Result<ParsedSubcommand<CompileCliOptions>> {
    let mut opts = CompileCliOptions::default();
    let mut input: Option<PathBuf> = None;
    let mut index = 0;

    while index < args.len() {
        let arg = &args[index];
        if matches!(arg.as_str(), "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        match flag {
            "-o" | "--out" => {
                opts.out = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "--release" => {
                reject_value(flag, inline_value)?;
                opts.release = true;
            }
            "--profile" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let profile = Profile::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--profile` \
                         (expected `dev`, `release`, `release-speed`, or `release-size`)"
                    ))
                })?;
                opts.profile = Some(profile);
            }
            "--format" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let format = OutputFormat::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--format` (expected `esm` or `script`)"
                    ))
                })?;
                opts.format = Some(format);
            }
            "--runtime" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let runtime = RuntimeMode::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--runtime` (expected `inline`, `external`, or `none`)"
                    ))
                })?;
                opts.runtime = Some(runtime);
            }
            "--shim-module" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                if raw.trim().is_empty() {
                    return Err(MiresError::Cli(
                        "option `--shim-module` requires a non-empty module specifier".to_owned(),
                    ));
                }
                opts.shim_module = Some(raw);
            }
            "--dts" => {
                reject_value(flag, inline_value)?;
                opts.dts = Some(true);
            }
            "--no-dts" => {
                reject_value(flag, inline_value)?;
                opts.dts = Some(false);
            }
            "--source-map" => {
                reject_value(flag, inline_value)?;
                opts.source_map = Some(true);
            }
            "--no-source-map" => {
                reject_value(flag, inline_value)?;
                opts.source_map = Some(false);
            }
            "--debug-names" => {
                reject_value(flag, inline_value)?;
                opts.debug_names = true;
            }
            "--panic" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let panic = PanicMode::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--panic` (expected `unwind` or `abort`)"
                    ))
                })?;
                opts.panic = Some(panic);
            }
            "--panic-fmt" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let panic_fmt = PanicFmt::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--panic-fmt` (expected `minimal` or `full`)"
                    ))
                })?;
                opts.panic_fmt = Some(panic_fmt);
            }
            "--extern" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                validate_extern_arg(&raw)?;
                opts.externs.push(raw);
            }
            "--search" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                if raw.trim().is_empty() {
                    return Err(MiresError::Cli(
                        "option `--search` requires a non-empty directory path".to_owned(),
                    ));
                }
                opts.search_dirs.push(PathBuf::from(raw));
            }
            "--edition" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let edition = Edition::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--edition` (expected `2021` or `2024`)"
                    ))
                })?;
                opts.edition = Some(edition);
            }
            "--cfg" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                opts.cfgs.push(normalize_cfg_spec(&raw)?);
            }
            "--crate-name" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                if !is_valid_cfg_ident(&raw) {
                    return Err(MiresError::Cli(format!(
                        "invalid value `{raw}` for `--crate-name` (expected a valid Rust identifier)"
                    )));
                }
                opts.crate_name = Some(raw);
            }
            "--mires-root" => {
                opts.mires_root = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "--message-format" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let format = MessageFormat::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--message-format` (expected `human` or `json`)"
                    ))
                })?;
                opts.message_format = Some(format);
            }
            "-v" | "--verbose" => {
                reject_value(flag, inline_value)?;
                opts.verbose = true;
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
        index += 1;
    }

    opts.input = input
        .ok_or_else(|| MiresError::Cli("`compile` requires an input `.rs` file path".to_owned()))?;

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_link(args: &[String]) -> Result<ParsedSubcommand<LinkCliOptions>> {
    let mut opts = LinkCliOptions::default();
    let mut out: Option<PathBuf> = None;
    let mut index = 0;

    while index < args.len() {
        let arg = &args[index];
        if matches!(arg.as_str(), "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        match flag {
            "-o" | "--out" => {
                out = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "--obj" => {
                opts.objects.push(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "--rlib" => {
                opts.rlibs.push(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "--root" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                if raw.trim().is_empty() {
                    return Err(MiresError::Cli(
                        "option `--root` requires a non-empty symbol name".to_owned(),
                    ));
                }
                opts.roots.push(raw);
            }
            "--chunk" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                validate_chunk_arg(&raw)?;
                opts.chunks.push(raw);
            }
            "--format" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let format = OutputFormat::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--format` (expected `esm` or `script`)"
                    ))
                })?;
                opts.format = Some(format);
            }
            "--runtime" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let runtime = RuntimeMode::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--runtime` (expected `inline`, `external`, or `none`)"
                    ))
                })?;
                opts.runtime = Some(runtime);
            }
            "--shim-module" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                if raw.trim().is_empty() {
                    return Err(MiresError::Cli(
                        "option `--shim-module` requires a non-empty module specifier".to_owned(),
                    ));
                }
                opts.shim_module = Some(raw);
            }
            "--release" => {
                reject_value(flag, inline_value)?;
                opts.release = true;
            }
            "--profile" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let profile = Profile::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--profile` \
                         (expected `dev`, `release`, `release-speed`, or `release-size`)"
                    ))
                })?;
                opts.profile = Some(profile);
            }
            "--opt" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let opt = match raw.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => {
                        return Err(MiresError::Cli(format!(
                            "invalid value `{raw}` for `--opt` (expected `on` or `off`)"
                        )));
                    }
                };
                opts.opt = Some(opt);
            }
            "--minify" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let minify = LinkMinifyMode::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--minify` (expected `on`, `locals`, or `off`)"
                    ))
                })?;
                opts.minify = Some(minify);
            }
            "--dts" => {
                reject_value(flag, inline_value)?;
                opts.dts = Some(true);
            }
            "--no-dts" => {
                reject_value(flag, inline_value)?;
                opts.dts = Some(false);
            }
            "--source-map" => {
                reject_value(flag, inline_value)?;
                opts.source_map = Some(true);
            }
            "--no-source-map" => {
                reject_value(flag, inline_value)?;
                opts.source_map = Some(false);
            }
            "--test-main" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                if raw.trim().is_empty() {
                    return Err(MiresError::Cli(
                        "option `--test-main` requires a non-empty crate name".to_owned(),
                    ));
                }
                opts.test_main = Some(raw);
            }
            "--mires-root" => {
                opts.mires_root = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "-v" | "--verbose" => {
                reject_value(flag, inline_value)?;
                opts.verbose = true;
            }
            other => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `link`"
                )));
            }
        }
        index += 1;
    }

    opts.out = out.ok_or_else(|| {
        MiresError::Cli("`link` requires `--out <path>` (or `-o <path>`)".to_owned())
    })?;

    Ok(ParsedSubcommand::Opts(opts))
}

fn validate_extern_arg(raw: &str) -> Result<()> {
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
    Ok(())
}

fn validate_chunk_arg(raw: &str) -> Result<()> {
    let Some((name, entry)) = raw.split_once(':') else {
        return Err(MiresError::Cli(format!(
            "invalid value `{raw}` for `--chunk` (expected `<name>:<entry>`)"
        )));
    };
    if name.trim().is_empty() || entry.trim().is_empty() {
        return Err(MiresError::Cli(format!(
            "invalid value `{raw}` for `--chunk` (expected `<name>:<entry>`)"
        )));
    }
    Ok(())
}

fn validate_island_arg(raw: &str) -> Result<()> {
    match raw.split_once(':') {
        Some((name, entry)) => {
            if name.trim().is_empty() || entry.trim().is_empty() {
                return Err(MiresError::Cli(format!(
                    "invalid value `{raw}` for `--island` (expected `<name>` or `<name>:<entry>`)"
                )));
            }
        }
        None => {
            if raw.trim().is_empty() {
                return Err(MiresError::Cli(
                    "option `--island` requires a non-empty island name (`<name>` or `<name>:<entry>`)"
                        .to_owned(),
                ));
            }
        }
    }
    Ok(())
}

fn parse_test(args: &[String]) -> Result<ParsedSubcommand<TestCliOptions>> {
    let mut opts = TestCliOptions::default();
    let mut index = 0;

    while index < args.len() {
        let arg = &args[index];
        if arg == "--" {
            opts.harness_args.extend(args[index + 1..].iter().cloned());
            break;
        }
        if matches!(arg.as_str(), "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        match flag {
            "-p" | "--package" => {
                opts.package = Some(take_value(args, &mut index, flag, inline_value)?);
            }
            "--workspace" => {
                reject_value(flag, inline_value)?;
                opts.workspace = true;
            }
            "--manifest-path" => {
                opts.manifest_path = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "--release" => {
                reject_value(flag, inline_value)?;
                opts.release = true;
            }
            "--profile" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let profile = Profile::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--profile` \
                         (expected `dev`, `release`, `release-speed`, or `release-size`)"
                    ))
                })?;
                opts.profile = Some(profile);
            }
            "--panic" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let panic = PanicMode::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--panic` (expected `unwind` or `abort`)"
                    ))
                })?;
                opts.panic = Some(panic);
            }
            "--panic-fmt" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let panic_fmt = PanicFmt::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--panic-fmt` (expected `minimal` or `full`)"
                    ))
                })?;
                opts.panic_fmt = Some(panic_fmt);
            }
            "--mires-root" => {
                opts.mires_root = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "-F" | "--features" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                opts.features.push(raw);
            }
            "--all-features" => {
                reject_value(flag, inline_value)?;
                opts.all_features = true;
            }
            "--no-default-features" => {
                reject_value(flag, inline_value)?;
                opts.no_default_features = true;
            }
            "--target-dir" => {
                opts.target_dir = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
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
                let name = take_value(args, &mut index, flag, inline_value)?;
                opts.targets.test_names.push(name);
            }
            "--bins" => {
                reject_value(flag, inline_value)?;
                opts.targets.bins = true;
            }
            "--bin" => {
                let name = take_value(args, &mut index, flag, inline_value)?;
                opts.targets.bin_names.push(name);
            }
            "--no-run" => {
                reject_value(flag, inline_value)?;
                opts.no_run = true;
            }
            "--diff" => {
                reject_value(flag, inline_value)?;
                opts.diff = true;
            }
            "--compare-stdout" => {
                reject_value(flag, inline_value)?;
                opts.compare_stdout = true;
            }
            "-v" | "--verbose" => {
                reject_value(flag, inline_value)?;
                opts.verbose = true;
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
        index += 1;
    }

    if opts.workspace && opts.package.is_some() {
        return Err(MiresError::Cli(
            "cannot pass both `--workspace` and `--package` to `test`".to_owned(),
        ));
    }

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_sysroot(args: &[String]) -> Result<ParsedSubcommand<SysrootCliOptions>> {
    let mut opts = SysrootCliOptions::default();
    let mut index = 0;

    while index < args.len() {
        let arg = &args[index];
        if matches!(arg.as_str(), "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        match flag {
            "--clean" => {
                reject_value(flag, inline_value)?;
                opts.clean = true;
            }
            "--release" => {
                reject_value(flag, inline_value)?;
                opts.release = true;
            }
            "--profile" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let profile = Profile::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--profile` \
                         (expected `dev`, `release`, `release-speed`, or `release-size`)"
                    ))
                })?;
                opts.profile = Some(profile);
            }
            "--panic" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let panic = PanicMode::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--panic` (expected `unwind` or `abort`)"
                    ))
                })?;
                opts.panic = Some(panic);
            }
            "--panic-fmt" => {
                let raw = take_value(args, &mut index, flag, inline_value)?;
                let panic_fmt = PanicFmt::parse(&raw).ok_or_else(|| {
                    MiresError::Cli(format!(
                        "invalid value `{raw}` for `--panic-fmt` (expected `minimal` or `full`)"
                    ))
                })?;
                opts.panic_fmt = Some(panic_fmt);
            }
            "--mires-root" => {
                opts.mires_root = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "--manifest-path" => {
                opts.manifest_path = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "-p" | "--package" => {
                opts.package = Some(take_value(args, &mut index, flag, inline_value)?);
            }
            "-v" | "--verbose" => {
                reject_value(flag, inline_value)?;
                opts.verbose = true;
            }
            other => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `sysroot`"
                )));
            }
        }
        index += 1;
    }

    Ok(ParsedSubcommand::Opts(opts))
}

fn parse_setup(args: &[String]) -> Result<ParsedSubcommand<SetupCliOptions>> {
    let mut opts = SetupCliOptions::default();
    let mut index = 0;

    while index < args.len() {
        let arg = &args[index];
        if matches!(arg.as_str(), "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        match flag {
            "--version" => {
                opts.version = Some(take_value(args, &mut index, flag, inline_value)?);
            }
            "--from-archive" => {
                opts.from_archive = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "--url" => {
                opts.url = Some(take_value(args, &mut index, flag, inline_value)?);
            }
            "--sha256" => {
                opts.sha256 = Some(take_value(args, &mut index, flag, inline_value)?);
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
        index += 1;
    }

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
    let mut index = 0;

    while index < args.len() {
        let arg = &args[index];
        if matches!(arg.as_str(), "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "--mires-root" => {
                opts.mires_root = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            other => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `toolchain path`"
                )));
            }
        }
        index += 1;
    }

    Ok(ParsedSubcommand::Opts(ToolchainCliCommand::Path(opts)))
}

fn parse_toolchain_clean(args: &[String]) -> Result<ParsedSubcommand<ToolchainCliCommand>> {
    let mut opts = ToolchainCleanOptions::default();
    let mut index = 0;

    while index < args.len() {
        let arg = &args[index];
        if matches!(arg.as_str(), "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "--all" => {
                reject_value(flag, inline_value)?;
                opts.all = true;
            }
            "--version" => {
                opts.version = Some(take_value(args, &mut index, flag, inline_value)?);
            }
            other => {
                return Err(MiresError::Cli(format!(
                    "unknown option `{other}` for `toolchain clean`"
                )));
            }
        }
        index += 1;
    }

    if opts.all && opts.version.is_some() {
        return Err(MiresError::Cli(
            "cannot pass both `--all` and `--version` to `toolchain clean`".to_owned(),
        ));
    }

    Ok(ParsedSubcommand::Opts(ToolchainCliCommand::Clean(opts)))
}

fn parse_toolchain_package(args: &[String]) -> Result<ParsedSubcommand<ToolchainCliCommand>> {
    let mut out: Option<PathBuf> = None;
    let mut mires_root: Option<PathBuf> = None;
    let mut version: Option<String> = None;
    let mut host: Option<String> = None;
    let mut include_cli = false;
    let mut no_sysroots = false;
    let mut verbose = false;
    let mut index = 0;

    while index < args.len() {
        let arg = &args[index];
        if matches!(arg.as_str(), "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "--out" => {
                out = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "--mires-root" => {
                mires_root = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "--version" => {
                version = Some(take_value(args, &mut index, flag, inline_value)?);
            }
            "--host" => {
                host = Some(take_value(args, &mut index, flag, inline_value)?);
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
        index += 1;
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
    let mut opts = BindgenCliOptions::default();
    let mut index = 0;

    while index < args.len() {
        let arg = &args[index];
        if matches!(arg.as_str(), "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "-o" | "--out" => {
                opts.output = Some(PathBuf::from(take_value(
                    args,
                    &mut index,
                    flag,
                    inline_value,
                )?));
            }
            "--module" => {
                let value = take_value(args, &mut index, flag, inline_value)?;
                if value.trim().is_empty() {
                    return Err(MiresError::Cli(
                        "`--module` requires a non-empty ES module specifier".to_owned(),
                    ));
                }
                opts.module = Some(value);
            }
            "--global" => {
                reject_value(flag, inline_value)?;
                opts.global = true;
            }
            "--include" => {
                let value = take_value(args, &mut index, flag, inline_value)?;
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
            "--no-follow" => {
                reject_value(flag, inline_value)?;
                opts.no_follow = true;
            }
            "--no-header" => {
                reject_value(flag, inline_value)?;
                opts.no_header = true;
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
        index += 1;
    }

    if opts.global && opts.module.is_some() {
        return Err(MiresError::Cli(
            "`--global` cannot be combined with `--module`".to_owned(),
        ));
    }

    opts.input = input.ok_or_else(|| {
        MiresError::Cli(
            "`bindgen` requires an `<INPUT>` (`.d.ts` file, package directory, or npm package specifier)"
                .to_owned(),
        )
    })?;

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

fn take_value(
    args: &[String],
    index: &mut usize,
    flag: &str,
    inline_value: Option<&str>,
) -> Result<String> {
    if let Some(value) = inline_value {
        if value.is_empty() {
            return Err(MiresError::Cli(format!(
                "option `{flag}` requires a non-empty value"
            )));
        }
        return Ok(value.to_owned());
    }
    let next = *index + 1;
    let Some(value) = args.get(next) else {
        return Err(MiresError::Cli(format!("option `{flag}` requires a value")));
    };
    *index = next;
    Ok(value.clone())
}

fn reject_value(flag: &str, inline_value: Option<&str>) -> Result<()> {
    if inline_value.is_some() {
        return Err(MiresError::Cli(format!(
            "flag `{flag}` does not take a value"
        )));
    }
    Ok(())
}

/// Format top-level or subcommand usage help.
pub fn help_text(topic: Option<&str>) -> &'static str {
    match topic {
        Some("setup") => {
            "\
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
"
        }
        Some("toolchain") => {
            "\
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
"
        }
        Some("bindgen") => {
            "\
Generate idiomatic Mires `js_bindings!` and `#[js_interface]` Rust code from TypeScript `.d.ts` declarations

Usage: cargo mires bindgen <INPUT> [OPTIONS]

Arguments:
  <INPUT>                     Path to a `.d.ts` file, package directory, or bare npm package (e.g. `marked`)

Options:
  -o, --out <PATH>            Write generated Rust to <PATH> (default: stdout)
      --module <SPEC>         ES module specifier (default: inferred from node_modules/package.json)
      --global                Emit host global bindings instead of an ES module import
      --include <NAMES>       Comma-separated exported names to include (+ transitive deps; repeatable)
      --use-mires-web         Map standard DOM/Web types (`HTMLElement`, `Document`, ...) to `mires_web::*`
      --no-follow             Do not follow relative `import` / `export ... from` across `.d.ts` files
      --no-header             Omit top-level `#![allow(...)]` and `use mires::prelude::*;` header
  -h, --help                  Print help
"
        }
        Some("sysroot") => {
            "\
Build or refresh the cached Mires sysroot

Usage: cargo mires sysroot [OPTIONS]

Options:
      --clean               Delete and rebuild the matching sysroot cache entry
      --release             Target the `release-speed` profile
      --profile <PROFILE>   Profile: dev|release|release-speed|release-size
      --panic <MODE>        Panic strategy: abort|unwind (default: abort)
      --panic-fmt <MODE>    Panic message formatting: minimal|full (default: full in dev, minimal in release)
      --mires-root <PATH>   Path to the Mires toolchain checkout or installed bundle
      --manifest-path <P>   Path to Cargo.toml
  -p, --package <NAME>      Package whose `[package.metadata.mires]` to read
  -v, --verbose             Print verbose command logs
  -h, --help                Print help
"
        }
        Some("test") => {
            "\
Compile and run Rust `#[test]` suites in Node.js via Mires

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
      --profile <PROFILE>     Profile: dev|release|release-speed|release-size
      --panic <MODE>          Panic strategy: unwind|abort (default: unwind)
      --panic-fmt <MODE>      Panic message formatting: minimal|full (default: full)
      --mires-root <PATH>     Path to the Mires toolchain checkout or installed bundle
  -F, --features <LIST>       Space or comma separated Cargo features
      --all-features          Activate all available features
      --no-default-features   Do not activate the `default` feature
      --target-dir <DIR>      Override Cargo target directory
      --no-run                Compile test binaries to JS without executing them
      --diff                  Also run native `cargo test` and verify identical outcomes
      --compare-stdout        Capture and diff per-test stdout against native `cargo test` (implies `--diff`)
  -v, --verbose               Print verbose compiler/wrapper logs
  -h, --help                  Print help
"
        }
        Some("link") => {
            "\
Relink cached `.o` object files and `.rlib` archives directly via `jsc-link`

Usage: cargo mires link --out <PATH> [OPTIONS]

Options:
  -o, --out <PATH>            Output JS path (required)
      --obj <PATH>            Input CGU `.o` object file (repeatable)
      --rlib <PATH>           Input dependency `.rlib` archive (repeatable)
      --root <NAME>           Extra DCE root symbol name (repeatable)
      --chunk <NAME:ENTRY>    Emit a named code-split chunk (repeatable; requires `--format esm`)
      --format <FORMAT>       Output module format: esm|script (default: esm)
      --runtime <MODE>        Runtime shim mode: inline|external|none (default: inline)
      --shim-module <SPEC>    External runtime specifier (default: ./shim.mjs or ./shim.js)
      --release               Enable release defaults (release-speed: `--opt on --minify on`)
      --profile <PROFILE>     Profile defaults: dev|release|release-speed|release-size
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
"
        }
        Some("compile") => {
            "\
Compile a standalone Rust source file directly to JavaScript via Mires

Usage: cargo mires compile <INPUT.rs> [OPTIONS]

Options:
  -o, --out <PATH>            Output JS path (default: <stem>.mjs for esm, <stem>.js for script)
      --release               Build with release optimizations (default profile: release-speed)
      --profile <PROFILE>     Profile: dev|release|release-speed|release-size
      --format <FORMAT>       Output module format: esm|script (default: esm)
      --runtime <MODE>        Runtime shim mode: inline|external|none (default: inline)
      --shim-module <SPEC>    External runtime specifier (default: ./shim.mjs or ./shim.js)
      --dts / --no-dts        Emit TypeScript declarations (default: on for esm)
      --source-map / --no-source-map
                              Emit source map .map file (default: on)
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
"
        }
        Some("build" | "check" | "watch") => {
            "\
Compile, typecheck, or watch a Cargo crate targeting JavaScript via Mires

Usage: cargo mires <build|check|watch> [OPTIONS]

Options:
  -p, --package <NAME>        Package to compile
      --manifest-path <PATH>  Path to Cargo.toml
      --release               Build with release optimizations (default profile: release-speed)
      --profile <PROFILE>     Profile: dev|release|release-speed|release-size
      --debug-names           Keep readable top-level item names in release builds (js-minify=locals)
      --format <FORMAT>       Output module format: esm|script (default: esm)
      --runtime <MODE>        Runtime shim mode: inline|external|none (default: inline)
      --shim-module <SPEC>    External runtime specifier (e.g. `./runtime.mjs` or `solid-js/web`)
      --out-dir <DIR>         Output directory (default: <target_dir>/mires)
      --dts / --no-dts        Emit TypeScript .d.ts declarations (default: on for esm)
      --source-map / --no-source-map
                              Emit source map .map files (default: on)
      --npm / --no-npm        Emit package.json in --out-dir
      --panic <MODE>          Panic strategy: abort|unwind (default: abort)
      --panic-fmt <MODE>      Panic message formatting: minimal|full (default: full in dev, minimal in release)
      --cfg <SPEC>            Add target `--cfg <SPEC>` (repeatable; e.g. `client_mode`)
      --reexport <CRATE>      Re-export `#[js_export]` items from a dependency crate (repeatable)
      --chunk <NAME:ENTRY>    Emit a named code-split chunk (repeatable; role=main)
      --island <NAME[:ENTRY]> Emit an island chunk (repeatable; default entry `__island_<NAME>`)
      --shared-chunk <NAME>   Name for the shared chunk holding common items
      --discover-chunks <M>   Auto-discover `#[js_export(chunk = ...)]`: auto|on|off (default: auto)
      --message-format <FMT>  Build output format: human|json (default: human)
      --mires-root <PATH>     Path to the Mires toolchain checkout or installed bundle
  -F, --features <LIST>       Space or comma separated Cargo features
      --all-features          Activate all available features
      --no-default-features   Do not activate the `default` feature
      --target-dir <DIR>      Override Cargo target directory
      --lib                   Build only the package's library target
      --bin <NAME>            Build only the named binary target
  -v, --verbose               Print verbose compiler/wrapper logs
  -h, --help                  Print help
"
        }
        _ => {
            "\
Cargo subcommand for compiling Rust crates to JavaScript with Mires

Usage: cargo mires <COMMAND> [OPTIONS]

Commands:
  build      Compile a crate to JavaScript and publish artifacts
  check      Typecheck a crate against the Mires sysroot without codegen
  compile    Compile a standalone `.rs` file directly to JavaScript
  link       Relink cached `.o` / `.rlib` artifacts directly via `jsc-link`
  test       Compile and run Rust `#[test]` suites in Node.js (with optional `--diff`)
  watch      Rebuild automatically whenever Rust sources or Cargo.toml change
  sysroot    Ensure or rebuild the cached Mires sysroot
  setup      Download and install a prebuilt Mires toolchain bundle
  toolchain  Inspect, clean, or package Mires toolchain bundles
  bindgen    Generate Rust `js_bindings!` / `#[js_interface]` from a TypeScript `.d.ts` file
  help       Print this message or help for a subcommand

Options:
  -h, --help     Print help
  -V, --version  Print version
"
        }
    }
}

pub fn version_text() -> String {
    format!("cargo-mires {}", env!("CARGO_PKG_VERSION"))
}

#[cfg(test)]
mod tests {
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
        assert!(opts.release);
        assert_eq!(opts.format, Some(OutputFormat::Esm));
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
            "script",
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
        assert_eq!(opts.package.as_deref(), Some("demo-app"));
        assert_eq!(
            opts.manifest_path,
            Some(PathBuf::from("crates/demo/Cargo.toml"))
        );
        assert!(opts.release);
        assert_eq!(opts.profile, Some(Profile::ReleaseSize));
        assert!(opts.debug_names);
        assert_eq!(opts.format, Some(OutputFormat::Script));
        assert_eq!(opts.runtime, Some(RuntimeMode::External));
        assert_eq!(opts.out_dir, Some(PathBuf::from("dist/js")));
        assert_eq!(opts.dts, Some(false));
        assert_eq!(opts.source_map, Some(false));
        assert_eq!(opts.npm, Some(true));
        assert_eq!(opts.panic, Some(PanicMode::Abort));
        assert_eq!(opts.mires_root, Some(PathBuf::from("/opt/mires")));
        assert_eq!(opts.features, vec!["a,b".to_owned()]);
        assert!(opts.all_features);
        assert!(opts.no_default_features);
        assert_eq!(opts.target_dir, Some(PathBuf::from("custom-target")));
        assert_eq!(
            opts.target_selection,
            TargetSelection::Bin("main-app".to_owned())
        );
        assert!(opts.verbose);
    }

    #[test]
    fn parses_check_watch_sysroot_help_version() {
        assert!(matches!(
            parse_args(["cargo-mires", "mires", "check", "--lib"]).unwrap(),
            Command::Check(BuildCliOptions {
                target_selection: TargetSelection::Lib,
                ..
            })
        ));
        assert!(matches!(
            parse_args(["cargo-mires", "watch", "--dts", "--source-map"]).unwrap(),
            Command::Watch(BuildCliOptions {
                dts: Some(true),
                source_map: Some(true),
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
        assert_eq!(
            parse_args([
                "cargo-mires",
                "mires",
                "setup",
                "--version",
                "0.2.0",
                "--from-archive=/tmp/tc.tar.gz",
                "--url",
                "https://example.invalid/releases",
                "--sha256",
                "deadbeef",
                "--no-rustup",
                "--force",
                "--verbose",
            ])
            .unwrap(),
            Command::Setup(SetupCliOptions {
                version: Some("0.2.0".to_owned()),
                from_archive: Some(PathBuf::from("/tmp/tc.tar.gz")),
                url: Some("https://example.invalid/releases".to_owned()),
                sha256: Some("deadbeef".to_owned()),
                no_rustup: true,
                force: true,
                verbose: true,
            })
        );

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
                all: true,
                version: None,
            }))
        );
        assert_eq!(
            parse_args(["cargo-mires", "toolchain", "clean", "--version=0.1.0"]).unwrap(),
            Command::Toolchain(ToolchainCliCommand::Clean(ToolchainCleanOptions {
                all: false,
                version: Some("0.1.0".to_owned()),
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
            "release-balanced",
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
        assert_eq!(opts.package.as_deref(), Some("shared"));
        assert_eq!(
            opts.manifest_path,
            Some(PathBuf::from("examples/fullstack-workspace/Cargo.toml"))
        );
        assert!(opts.targets.lib);
        assert!(opts.targets.tests);
        assert_eq!(opts.targets.test_names, vec!["integ_a".to_owned()]);
        assert_eq!(opts.targets.bin_names, vec!["cli".to_owned()]);
        assert!(opts.release);
        assert_eq!(opts.profile, Some(Profile::ReleaseSpeed));
        assert_eq!(opts.features, vec!["extra".to_owned()]);
        assert!(opts.all_features);
        assert!(opts.no_default_features);
        assert_eq!(opts.target_dir, Some(PathBuf::from("tmp/t")));
        assert!(opts.no_run);
        assert!(opts.diff);
        assert!(opts.compare_stdout);
        assert!(opts.verbose);
        assert_eq!(opts.filters, vec!["my_filter".to_owned()]);
        assert_eq!(
            opts.harness_args,
            vec!["--exact".to_owned(), "--ignored".to_owned()]
        );

        let Command::Test(default_opts) = parse_args(["cargo-mires", "test"]).unwrap() else {
            panic!("expected Test command");
        };
        assert!(!default_opts.compare_stdout);
        assert!(parse_args(["cargo-mires", "test", "--compare-stdout=yes"]).is_err());

        assert_eq!(
            parse_args(["cargo-mires", "test", "--help"]).unwrap(),
            Command::Help(Some("test".to_owned()))
        );
        assert!(parse_args(["cargo-mires", "test", "--workspace", "-p", "foo"]).is_err());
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
        assert!(parse_args(["cargo-mires", "build", "--island", "bad:"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--cfg", "123bad"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--reexport", ""]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--reexport", "123bad"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--reexport", "-leading"]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--shim-module", ""]).is_err());
        assert!(parse_args(["cargo-mires", "build", "--shared-chunk", ""]).is_err());
    }

    #[test]
    fn parses_framework_cfg_chunk_island_and_message_format_flags() {
        let cmd = parse_args([
            "cargo-mires",
            "mires",
            "build",
            "--cfg",
            "topcoat_client",
            "--cfg=mode=\"hydrate\"",
            "--reexport",
            "shared-models",
            "--reexport=ui_kit",
            "--chunk",
            "app:boot",
            "--island",
            "counter",
            "--island=search:init_search",
            "--shared-chunk",
            "common",
            "--discover-chunks=on",
            "--shim-module",
            "topcoat-dom",
            "--message-format=json",
        ])
        .unwrap();

        let Command::Build(opts) = cmd else {
            panic!("expected Build");
        };
        assert_eq!(
            opts.cfgs,
            vec!["topcoat_client".to_owned(), "mode=\"hydrate\"".to_owned()]
        );
        assert_eq!(
            opts.reexport,
            vec!["shared-models".to_owned(), "ui_kit".to_owned()]
        );
        assert_eq!(opts.chunks, vec!["app:boot".to_owned()]);
        assert_eq!(
            opts.islands,
            vec!["counter".to_owned(), "search:init_search".to_owned()]
        );
        assert_eq!(opts.shared_chunk.as_deref(), Some("common"));
        assert_eq!(opts.discover_chunks, Some(DiscoverChunks::On));
        assert_eq!(opts.shim_module.as_deref(), Some("topcoat-dom"));
        assert_eq!(opts.message_format, Some(MessageFormat::Json));

        assert_eq!(
            check_cfg_expr("topcoat_client").as_deref(),
            Some("cfg(topcoat_client)")
        );
        assert_eq!(
            check_cfg_expr("mode=\"hydrate\"").as_deref(),
            Some("cfg(mode,values(any()))")
        );
    }

    #[test]
    fn parses_profiles_and_deprecated_release_aliases() {
        assert_eq!(Profile::parse("dev"), Some(Profile::Dev));
        assert_eq!(Profile::parse("release"), Some(Profile::ReleaseSpeed));
        assert_eq!(Profile::parse("release-speed"), Some(Profile::ReleaseSpeed));
        assert_eq!(
            Profile::parse("release-balanced"),
            Some(Profile::ReleaseSpeed)
        );
        assert_eq!(Profile::parse("release-size"), Some(Profile::ReleaseSize));
        assert_eq!(Profile::parse("report"), None);

        assert_eq!(Profile::Dev.as_str(), "dev");
        assert_eq!(Profile::ReleaseSpeed.as_str(), "release-speed");
        assert_eq!(Profile::ReleaseSize.as_str(), "release-size");
        assert!(!Profile::Dev.is_release());
        assert!(Profile::ReleaseSpeed.is_release());
        assert!(Profile::ReleaseSize.is_release());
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
            "script",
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
        assert!(opts.release);
        assert_eq!(opts.profile, Some(Profile::ReleaseSize));
        assert_eq!(opts.format, Some(OutputFormat::Script));
        assert_eq!(opts.runtime, Some(RuntimeMode::External));
        assert_eq!(opts.shim_module.as_deref(), Some("./rt.js"));
        assert_eq!(opts.dts, Some(false));
        assert_eq!(opts.source_map, Some(false));
        assert!(opts.debug_names);
        assert_eq!(opts.panic, Some(PanicMode::Abort));
        assert_eq!(
            opts.externs,
            vec![
                "foo=deps/libfoo.rlib".to_owned(),
                "bar=deps/libbar.rlib".to_owned(),
            ]
        );
        assert_eq!(
            opts.search_dirs,
            vec![PathBuf::from("deps"), PathBuf::from("more_deps")]
        );
        assert_eq!(opts.edition, Some(Edition::E2024));
        assert_eq!(opts.cfgs, vec!["client_mode".to_owned()]);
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
        assert_eq!(opts.chunks, vec!["app:entry".to_owned()]);
        assert_eq!(opts.format, Some(OutputFormat::Esm));
        assert_eq!(opts.runtime, Some(RuntimeMode::External));
        assert_eq!(opts.shim_module.as_deref(), Some("./rt.mjs"));
        assert!(opts.release);
        assert_eq!(opts.profile, Some(Profile::ReleaseSize));
        assert_eq!(opts.opt, Some(false));
        assert_eq!(opts.minify, Some(LinkMinifyMode::Locals));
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
        assert_eq!(b.panic_fmt, Some(PanicFmt::Full));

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
            "--no-follow",
            "--no-header",
        ])
        .unwrap() else {
            panic!("expected Bindgen command");
        };
        assert_eq!(opts.input, "node_modules/chart.js/dist/index.d.ts");
        assert_eq!(opts.module.as_deref(), Some("chart.js"));
        assert_eq!(opts.output, Some(PathBuf::from("src/chart.rs")));
        assert_eq!(opts.include, vec!["Chart", "ChartOptions", "Plugin"]);
        assert!(opts.use_mires_web);
        assert!(opts.no_follow);
        assert!(opts.no_header);
        assert!(!opts.global);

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
        assert!(!opts.global);
        assert!(opts.module.is_none());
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
}
