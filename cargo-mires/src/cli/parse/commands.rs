//! Argument parsers for `setup`, `toolchain`, `bindgen`, `new`/`init`, `add`, `types`, and `doctor`.

use std::path::PathBuf;

use mires_config::{CfgSpec, Profile, Sha256Hex};

use crate::error::{MiresError, Result};

use super::super::types::{
    normalize_reexport_crate, AddCliOptions, AddInitRustOptions, BindgenCliOptions, BindgenTarget,
    CleanScope, DoctorCliOptions, ProfileSelection, ScaffoldCliOptions, ScaffoldMode,
    ScaffoldTemplate, SetupCliOptions, SetupSource, TargetSelection, ToolchainCleanOptions,
    ToolchainCliCommand, ToolchainPackageOptions, ToolchainPathOptions, TypesCliOptions,
    TypesShimTarget,
};
use super::{reject_value, split_flag, ArgParser, ParsedSubcommand};

pub(super) fn parse_setup(args: &[String]) -> Result<ParsedSubcommand<SetupCliOptions>> {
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

pub(super) fn parse_toolchain(args: &[String]) -> Result<ParsedSubcommand<ToolchainCliCommand>> {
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

pub(super) fn parse_bindgen(args: &[String]) -> Result<ParsedSubcommand<BindgenCliOptions>> {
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
            "--save" => {
                reject_value(flag, inline_value)?;
                opts.save = true;
            }
            "--manifest-path" => {
                opts.manifest_path = Some(parser.take_path(flag, inline_value)?);
            }
            "-p" | "--package" => {
                opts.package = Some(parser.take_value(flag, inline_value)?);
            }
            "--js-dir" => {
                let raw = parser.take_non_empty(flag, inline_value, "directory path")?;
                opts.js_dir = Some(PathBuf::from(raw));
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
        if opts.save {
            return Err(MiresError::Cli(
                "`bindgen --save` cannot be combined with `--sync`".to_owned(),
            ));
        }
    } else {
        opts.input = input.ok_or_else(|| {
            MiresError::Cli(
                "`bindgen` requires an `<INPUT>` (`.d.ts` file, package directory, or npm package specifier) or `--sync`"
                    .to_owned(),
            )
        })?;
        if opts.save {
            if opts.check {
                return Err(MiresError::Cli(
                    "`bindgen --save` cannot be combined with `--check`".to_owned(),
                ));
            }
            if opts.output.is_none() {
                return Err(MiresError::Cli(
                    "`bindgen --save` requires `-o` / `--out <PATH>` so the target path can be saved to `Cargo.toml`"
                        .to_owned(),
                ));
            }
        }
    }

    Ok(ParsedSubcommand::Opts(opts))
}

pub(super) fn parse_scaffold(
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

pub(super) fn parse_add(args: &[String]) -> Result<ParsedSubcommand<AddCliOptions>> {
    let mut opts = AddCliOptions::default();
    let mut parser = ArgParser::new(args);
    let mut saw_path = false;
    let mut init_rust = false;
    let mut init_name: Option<String> = None;
    let mut init_example = false;

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "--init-rust" => {
                reject_value(flag, inline_value)?;
                init_rust = true;
            }
            "--name" => {
                init_name = Some(parser.take_non_empty(flag, inline_value, "package name")?);
            }
            "--example" => {
                reject_value(flag, inline_value)?;
                init_example = true;
            }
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
            "--js-dir" => {
                let raw = parser.take_non_empty(flag, inline_value, "directory path")?;
                opts.js_dir = Some(PathBuf::from(raw));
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
                if other.trim().is_empty() {
                    return Err(MiresError::Cli(
                        "crate directory path must not be empty".to_owned(),
                    ));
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

    if init_rust {
        opts.init_rust = Some(AddInitRustOptions {
            name: init_name,
            example: init_example,
        });
    } else {
        if init_name.is_some() {
            return Err(MiresError::Cli(
                "`--name` requires `--init-rust`".to_owned(),
            ));
        }
        if init_example {
            return Err(MiresError::Cli(
                "`--example` requires `--init-rust`".to_owned(),
            ));
        }
    }

    Ok(ParsedSubcommand::Opts(opts))
}

pub(super) fn parse_types(args: &[String]) -> Result<ParsedSubcommand<TypesCliOptions>> {
    let mut opts = TypesCliOptions::default();
    let mut out: Option<PathBuf> = None;
    let mut js_dir: Option<PathBuf> = None;
    let mut parser = ArgParser::new(args);

    while let Some(arg) = parser.next_arg() {
        if matches!(arg, "-h" | "--help") {
            return Ok(ParsedSubcommand::Help);
        }
        let (flag, inline_value) = split_flag(arg);
        match flag {
            "-p" | "--package" => {
                opts.cargo.package = Some(parser.take_value(flag, inline_value)?);
            }
            "--manifest-path" => {
                opts.cargo.manifest_path = Some(parser.take_path(flag, inline_value)?);
            }
            "--lib" => {
                reject_value(flag, inline_value)?;
                if matches!(opts.cargo.target_selection, TargetSelection::Bin(_)) {
                    return Err(MiresError::Cli(
                        "cannot pass both `--lib` and `--bin`".to_owned(),
                    ));
                }
                opts.cargo.target_selection = TargetSelection::Lib;
            }
            "--bin" => {
                let name = parser.take_value(flag, inline_value)?;
                if opts.cargo.target_selection == TargetSelection::Lib {
                    return Err(MiresError::Cli(
                        "cannot pass both `--lib` and `--bin`".to_owned(),
                    ));
                }
                opts.cargo.target_selection = TargetSelection::Bin(name);
            }
            "-o" | "--out" => {
                out = Some(parser.take_path(flag, inline_value)?);
            }
            "--js-dir" => {
                let raw = parser.take_non_empty(flag, inline_value, "directory path")?;
                js_dir = Some(PathBuf::from(raw));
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
                opts.cargo.target_dir = Some(parser.take_path(flag, inline_value)?);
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
                opts.cargo
                    .features
                    .push(parser.take_value(flag, inline_value)?);
            }
            "--all-features" => {
                reject_value(flag, inline_value)?;
                opts.cargo.all_features = true;
            }
            "--no-default-features" => {
                reject_value(flag, inline_value)?;
                opts.cargo.no_default_features = true;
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

    opts.shim_target = match (out, js_dir) {
        (Some(_), Some(_)) => {
            return Err(MiresError::Cli(
                "cannot pass both `--out` and `--js-dir` to `types`".to_owned(),
            ));
        }
        (Some(path), None) => TypesShimTarget::Out(path),
        (None, Some(dir)) => TypesShimTarget::JsDir(dir),
        (None, None) => TypesShimTarget::Auto,
    };

    Ok(ParsedSubcommand::Opts(opts))
}

pub(super) fn parse_doctor(args: &[String]) -> Result<ParsedSubcommand<DoctorCliOptions>> {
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
            "--js-dir" => {
                let raw = parser.take_non_empty(flag, inline_value, "directory path")?;
                opts.js_dir = Some(PathBuf::from(raw));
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
