//! Argument parsers for `check`, `build`, `watch`, `compile`, `link`, `test`, and `sysroot`.

use std::path::PathBuf;

use mires_config::{is_valid_cfg_ident, Edition, MinifyMode};

use crate::error::{MiresError, Result};

use super::super::types::{
    BuildCliOptions, CheckCliOptions, CompileCliOptions, DiffMode, ExternArg, LinkCliOptions,
    PackCliOptions, PackageScope, ProfileSelection, SysrootCliOptions, TestCliOptions,
    TestJsRuntime,
};
use super::{
    reject_value, split_flag, try_parse_cargo_compile_flag, ArgParser, CommonBuildFlags, EmitFlag,
    ParsedSubcommand,
};

pub(super) fn parse_check(args: &[String]) -> Result<ParsedSubcommand<CheckCliOptions>> {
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

pub(super) fn parse_build_or_watch(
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
            if !allow_message_format
                && matches!(emit_flag, EmitFlag::MessageFormat | EmitFlag::Verify)
            {
                return Err(MiresError::Cli(format!(
                    "option `{flag}` is not supported by `watch` (use `cargo mires build`)"
                )));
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

pub(super) fn parse_pack(args: &[String]) -> Result<ParsedSubcommand<PackCliOptions>> {
    let mut build = BuildCliOptions::default();
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }

        let (flag, inline_value) = split_flag(arg);
        if try_parse_cargo_compile_flag(
            &mut build.cargo,
            &mut build.compile,
            &mut parser,
            flag,
            inline_value,
        )? {
            continue;
        }
        if let Some(emit_flag) = EmitFlag::from_flag(flag) {
            if emit_flag == EmitFlag::Npm(false) {
                return Err(MiresError::Cli(
                    "option `--no-npm` is not supported by `pack` (always emits an npm package)"
                        .to_owned(),
                ));
            }
            emit_flag.apply(&mut build.emit, &mut parser, flag, inline_value)?;
            continue;
        }
        return Err(MiresError::Cli(format!(
            "unknown option `{flag}` for `pack`"
        )));
    }

    if build.compile.profile.is_none() {
        build.compile.profile = Some(ProfileSelection::Release);
    }
    build.emit.npm = Some(true);

    Ok(ParsedSubcommand::Opts(PackCliOptions { build }))
}

pub(super) fn parse_compile(args: &[String]) -> Result<ParsedSubcommand<CompileCliOptions>> {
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

pub(super) fn parse_link(args: &[String]) -> Result<ParsedSubcommand<LinkCliOptions>> {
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

pub(super) fn parse_test(args: &[String]) -> Result<ParsedSubcommand<TestCliOptions>> {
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

pub(super) fn parse_sysroot(args: &[String]) -> Result<ParsedSubcommand<SysrootCliOptions>> {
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
