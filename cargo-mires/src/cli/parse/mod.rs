//! Top-level CLI argument dispatcher and shared flag parsers.

mod build;
mod commands;

use std::ffi::OsString;
use std::path::PathBuf;

use mires_config::{
    CfgSpec, ChunkSpec, DiscoverChunks, EcmaTarget, Modules as OutputFormat, PanicFmt, PanicMode,
    Profile, RuntimeMode,
};

use crate::error::{MiresError, Result};

use super::types::{
    normalize_reexport_crate, parse_cfg_spec, parse_chunk_spec, BuildOverrides, CargoSelection,
    Command, MessageFormat, ProfileSelection, ScaffoldMode, SharedCompileOptions, TargetSelection,
    UseClientMode,
};
use build::{
    parse_build_or_watch, parse_check, parse_compile, parse_link, parse_pack, parse_sysroot,
    parse_test,
};
use commands::{
    parse_add, parse_bindgen, parse_doctor, parse_scaffold, parse_setup, parse_toolchain,
    parse_types,
};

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
        "pack" => finish_subcommand("pack", parse_pack(rest), Command::Pack),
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
            "unknown subcommand `{other}` (expected `new`, `init`, `add`, `build`, `pack`, `check`, `types`, `compile`, `link`, `test`, `watch`, `sysroot`, `setup`, `toolchain`, `bindgen`, or `doctor`)"
        ))),
    }
}

pub(super) enum ParsedSubcommand<T> {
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
pub(super) struct ArgParser<'a> {
    args: &'a [String],
    index: usize,
}

impl<'a> ArgParser<'a> {
    pub(super) const fn new(args: &'a [String]) -> Self {
        Self { args, index: 0 }
    }

    pub(super) fn next_arg(&mut self) -> Option<&'a str> {
        let arg = self.args.get(self.index)?;
        self.index += 1;
        Some(arg.as_str())
    }

    pub(super) fn remaining(&self) -> &'a [String] {
        &self.args[self.index..]
    }

    pub(super) fn take_value(&mut self, flag: &str, inline_value: Option<&str>) -> Result<String> {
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

    pub(super) fn take_path(&mut self, flag: &str, inline_value: Option<&str>) -> Result<PathBuf> {
        Ok(PathBuf::from(self.take_value(flag, inline_value)?))
    }

    pub(super) fn take_non_empty(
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

    pub(super) fn take_enum<T>(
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
pub(super) struct CommonBuildFlags<'a> {
    pub(super) package: Option<&'a mut Option<String>>,
    pub(super) manifest_path: Option<&'a mut Option<PathBuf>>,
    pub(super) profile: Option<&'a mut Option<ProfileSelection>>,
    pub(super) ecma_target: Option<&'a mut Option<EcmaTarget>>,
    pub(super) debug_names: Option<&'a mut bool>,
    pub(super) format: Option<&'a mut Option<OutputFormat>>,
    pub(super) runtime: Option<&'a mut Option<RuntimeMode>>,
    pub(super) shim_module: Option<&'a mut Option<String>>,
    pub(super) dts: Option<&'a mut Option<bool>>,
    pub(super) source_map: Option<&'a mut Option<bool>>,
    pub(super) boundary_checks: Option<&'a mut Option<bool>>,
    pub(super) panic: Option<&'a mut Option<PanicMode>>,
    pub(super) panic_fmt: Option<&'a mut Option<PanicFmt>>,
    pub(super) mires_root: Option<&'a mut Option<PathBuf>>,
    pub(super) features: Option<&'a mut Vec<String>>,
    pub(super) all_features: Option<&'a mut bool>,
    pub(super) no_default_features: Option<&'a mut bool>,
    pub(super) target_dir: Option<&'a mut Option<PathBuf>>,
    pub(super) cfgs: Option<&'a mut Vec<CfgSpec>>,
    pub(super) chunks: Option<&'a mut Vec<ChunkSpec>>,
    pub(super) message_format: Option<&'a mut Option<MessageFormat>>,
    pub(super) verbose: Option<&'a mut bool>,
}

impl CommonBuildFlags<'_> {
    pub(super) fn try_parse(
        mut self,
        parser: &mut ArgParser<'_>,
        flag: &str,
        inline_value: Option<&str>,
    ) -> Result<bool> {
        if self.try_parse_cargo_flag(parser, flag, inline_value)? {
            return Ok(true);
        }
        if self.try_parse_compile_flag(parser, flag, inline_value)? {
            return Ok(true);
        }
        self.try_parse_emit_flag(parser, flag, inline_value)
    }

    fn try_parse_cargo_flag(
        &mut self,
        parser: &mut ArgParser<'_>,
        flag: &str,
        inline_value: Option<&str>,
    ) -> Result<bool> {
        match flag {
            "-p" | "--package" => {
                let Some(slot) = self.package.as_deref_mut() else {
                    return Ok(false);
                };
                *slot = Some(parser.take_value(flag, inline_value)?);
            }
            "--manifest-path" => {
                let Some(slot) = self.manifest_path.as_deref_mut() else {
                    return Ok(false);
                };
                *slot = Some(parser.take_path(flag, inline_value)?);
            }
            "-F" | "--features" => {
                let Some(slot) = self.features.as_deref_mut() else {
                    return Ok(false);
                };
                slot.push(parser.take_value(flag, inline_value)?);
            }
            "--all-features" => {
                let Some(slot) = self.all_features.as_deref_mut() else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = true;
            }
            "--no-default-features" => {
                let Some(slot) = self.no_default_features.as_deref_mut() else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = true;
            }
            "--target-dir" => {
                let Some(slot) = self.target_dir.as_deref_mut() else {
                    return Ok(false);
                };
                *slot = Some(parser.take_path(flag, inline_value)?);
            }
            "--mires-root" => {
                let Some(slot) = self.mires_root.as_deref_mut() else {
                    return Ok(false);
                };
                *slot = Some(parser.take_path(flag, inline_value)?);
            }
            "-v" | "--verbose" => {
                let Some(slot) = self.verbose.as_deref_mut() else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = true;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn try_parse_compile_flag(
        &mut self,
        parser: &mut ArgParser<'_>,
        flag: &str,
        inline_value: Option<&str>,
    ) -> Result<bool> {
        match flag {
            "--release" => {
                let Some(slot) = self.profile.as_deref_mut() else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                ProfileSelection::merge_release(slot);
            }
            "--profile" => {
                let Some(slot) = self.profile.as_deref_mut() else {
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
            "--panic" => {
                let Some(slot) = self.panic.as_deref_mut() else {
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
                let Some(slot) = self.panic_fmt.as_deref_mut() else {
                    return Ok(false);
                };
                *slot = Some(parser.take_enum(
                    flag,
                    inline_value,
                    PanicFmt::parse,
                    "`minimal` or `full`",
                )?);
            }
            "--cfg" => {
                let Some(slot) = self.cfgs.as_deref_mut() else {
                    return Ok(false);
                };
                let raw = parser.take_value(flag, inline_value)?;
                slot.push(parse_cfg_spec(&raw)?);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn try_parse_emit_flag(
        &mut self,
        parser: &mut ArgParser<'_>,
        flag: &str,
        inline_value: Option<&str>,
    ) -> Result<bool> {
        match flag {
            "--ecma-target" => {
                let Some(slot) = self.ecma_target.as_deref_mut() else {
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
                let Some(slot) = self.debug_names.as_deref_mut() else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = true;
            }
            "--format" => {
                let Some(slot) = self.format.as_deref_mut() else {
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
                let Some(slot) = self.runtime.as_deref_mut() else {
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
                let Some(slot) = self.shim_module.as_deref_mut() else {
                    return Ok(false);
                };
                *slot = Some(parser.take_non_empty(flag, inline_value, "module specifier")?);
            }
            "--dts" | "--no-dts" => {
                let Some(slot) = self.dts.as_deref_mut() else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = Some(flag == "--dts");
            }
            "--source-map" | "--no-source-map" => {
                let Some(slot) = self.source_map.as_deref_mut() else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = Some(flag == "--source-map");
            }
            "--boundary-checks" | "--no-boundary-checks" => {
                let Some(slot) = self.boundary_checks.as_deref_mut() else {
                    return Ok(false);
                };
                reject_value(flag, inline_value)?;
                *slot = Some(flag == "--boundary-checks");
            }
            "--chunk" => {
                let Some(slot) = self.chunks.as_deref_mut() else {
                    return Ok(false);
                };
                let raw = parser.take_value(flag, inline_value)?;
                slot.push(parse_chunk_spec(&raw)?);
            }
            "--message-format" => {
                let Some(slot) = self.message_format.as_deref_mut() else {
                    return Ok(false);
                };
                *slot = Some(parser.take_enum(
                    flag,
                    inline_value,
                    MessageFormat::parse,
                    "`human` or `json`",
                )?);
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
pub(super) enum EmitFlag {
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
    UseClient,
    UseClientDefault,
    NoUseClient,
    Npm(bool),
    Reexport,
    Chunk,
    SharedChunk,
    DiscoverChunks,
    MessageFormat,
    ReactReport,
    Verify,
}

impl EmitFlag {
    pub(super) fn from_flag(flag: &str) -> Option<Self> {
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
            "--use-client" => Some(Self::UseClient),
            "--use-client-default" => Some(Self::UseClientDefault),
            "--no-use-client" => Some(Self::NoUseClient),
            "--npm" => Some(Self::Npm(true)),
            "--no-npm" => Some(Self::Npm(false)),
            "--reexport" => Some(Self::Reexport),
            "--chunk" => Some(Self::Chunk),
            "--shared-chunk" => Some(Self::SharedChunk),
            "--discover-chunks" => Some(Self::DiscoverChunks),
            "--message-format" => Some(Self::MessageFormat),
            "--react-report" => Some(Self::ReactReport),
            "--verify" => Some(Self::Verify),
            _ => None,
        }
    }

    pub(super) fn apply(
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
            Self::UseClient => {
                let mode = match inline_value {
                    None => UseClientMode::Always,
                    Some(raw) => UseClientMode::parse(raw).ok_or_else(|| {
                        MiresError::Cli(format!(
                            "invalid value `{raw}` for `{flag}` (expected `auto`, `always`, `true`, `false`, or `off`)"
                        ))
                    })?,
                };
                emit.use_client = Some(mode);
            }
            Self::UseClientDefault => {
                emit.use_client_default = Some(parser.take_enum(
                    flag,
                    inline_value,
                    UseClientMode::parse,
                    "`auto`, `always`, `true`, `false`, or `off`",
                )?);
            }
            Self::NoUseClient => {
                reject_value(flag, inline_value)?;
                emit.use_client = Some(UseClientMode::Off);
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
            Self::Verify => {
                reject_value(flag, inline_value)?;
                emit.verify = true;
            }
        }
        Ok(())
    }
}

pub(super) fn try_parse_cargo_compile_flag(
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

pub(super) fn split_flag(arg: &str) -> (&str, Option<&str>) {
    if let Some((flag, value)) = arg.split_once('=') {
        if flag.starts_with('-') {
            return (flag, Some(value));
        }
    }
    (arg, None)
}

pub(super) fn reject_value(flag: &str, inline_value: Option<&str>) -> Result<()> {
    if inline_value.is_some() {
        return Err(MiresError::Cli(format!(
            "flag `{flag}` does not take a value"
        )));
    }
    Ok(())
}
