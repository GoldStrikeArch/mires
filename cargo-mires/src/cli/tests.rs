use std::path::PathBuf;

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
    assert!(parse_args(["cargo-mires", "compile", "a.rs", "--crate-name", "bad-name"]).is_err());
    assert!(parse_args(["cargo-mires", "compile", "a.rs", "--format", "cjs"]).is_err());
    assert!(parse_args(["cargo-mires", "compile", "a.rs", "--runtime", "bad"]).is_err());
    assert!(parse_args(["cargo-mires", "compile", "a.rs", "--panic", "bad"]).is_err());
    assert!(parse_args(["cargo-mires", "compile", "a.rs", "--message-format", "yaml"]).is_err());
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

    let Command::Build(b) = parse_args(["cargo-mires", "build", "--panic-fmt", "full"]).unwrap()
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

    let Command::Test(t) = parse_args(["cargo-mires", "test", "--panic-fmt", "minimal"]).unwrap()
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
    assert_eq!(opts.js_dir, None);

    let Command::Bindgen(with_js_dir) =
        parse_args(["cargo-mires", "bindgen", "marked", "--js-dir", "../web"]).unwrap()
    else {
        panic!("expected Bindgen command with --js-dir");
    };
    assert_eq!(with_js_dir.js_dir, Some(PathBuf::from("../web")));

    let Command::Bindgen(sync_js_dir) =
        parse_args(["cargo-mires", "bindgen", "--sync", "--js-dir=../shop ui"]).unwrap()
    else {
        panic!("expected Bindgen --sync with --js-dir");
    };
    assert!(sync_js_dir.sync);
    assert_eq!(sync_js_dir.js_dir, Some(PathBuf::from("../shop ui")));
    assert!(parse_args(["cargo-mires", "bindgen", "marked", "--js-dir"]).is_err());
    assert!(parse_args(["cargo-mires", "bindgen", "marked", "--js-dir="]).is_err());
    assert!(help_text(Some("bindgen")).contains("--js-dir <DIR>"));
    assert!(help_text(Some("bindgen")).contains("--save"));

    let Command::Bindgen(saved) = parse_args([
        "cargo-mires",
        "bindgen",
        "src/bridge.tsx",
        "--react",
        "--strict",
        "-o",
        "src/bridge.rs",
        "--save",
    ])
    .unwrap() else {
        panic!("expected Bindgen command with --save");
    };
    assert!(saved.save);
    assert!(saved.use_mires_react);
    assert!(saved.strict);
    assert_eq!(saved.output, Some(PathBuf::from("src/bridge.rs")));

    assert!(parse_args(["cargo-mires", "bindgen", "src/bridge.tsx", "--save"]).is_err());
    assert!(parse_args(["cargo-mires", "bindgen", "--sync", "--save"]).is_err());
    assert!(parse_args([
        "cargo-mires",
        "bindgen",
        "src/bridge.tsx",
        "-o",
        "src/bridge.rs",
        "--check",
        "--save"
    ])
    .is_err());
    assert!(parse_args([
        "cargo-mires",
        "bindgen",
        "src/bridge.tsx",
        "-o",
        "src/bridge.rs",
        "--save=1"
    ])
    .is_err());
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

    let Command::Build(build_off) = parse_args(["cargo-mires", "build", "--no-dev-esm"]).unwrap()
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
    let Command::Build(b) = parse_args(["cargo-mires", "build", "--ecma-target", "2020"]).unwrap()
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
    assert!(parse_args(["cargo-mires", "link", "-o", "a.mjs", "--ecma-target", "bad"]).is_err());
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
            "--js-dir",
            "../web",
            "--project",
            "-p",
            "demo",
        ])
        .unwrap(),
        Command::Doctor(DoctorCliOptions {
            manifest_path: Some(PathBuf::from("app/Cargo.toml")),
            package: Some("demo".to_owned()),
            js_dir: Some(PathBuf::from("../web")),
            mires_root: Some(PathBuf::from("/opt/mires")),
            project: true,
            json: true,
        })
    );
    let Command::Doctor(doc_js_eq) =
        parse_args(["cargo-mires", "doctor", "--js-dir=../frontend"]).unwrap()
    else {
        panic!("expected Doctor with --js-dir=");
    };
    assert_eq!(doc_js_eq.js_dir, Some(PathBuf::from("../frontend")));
    assert!(parse_args(["cargo-mires", "doctor", "--js-dir"]).is_err());
    assert!(parse_args(["cargo-mires", "doctor", "--js-dir="]).is_err());
    assert!(help_text(Some("doctor")).contains("--js-dir <DIR>"));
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
        "--verify",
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

    // Help text for `build` documents `--use-client`, `--no-boundary-checks`, and `--verify`.
    let build_help = help_text(Some("build"));
    assert!(build_help.contains("--use-client"), "{build_help}");
    assert!(build_help.contains("--no-boundary-checks"), "{build_help}");
    assert!(build_help.contains("--verify"), "{build_help}");
}

#[test]
fn parses_build_verify_and_pack_subcommand() {
    let Command::Build(b) = parse_args(["cargo-mires", "build", "--npm", "--verify"]).unwrap()
    else {
        panic!("expected Build command");
    };
    assert_eq!(b.emit.npm, Some(true));
    assert!(b.emit.verify);
    assert!(parse_args(["cargo-mires", "build", "--verify=true"]).is_err());

    let watch_verify_err = parse_args(["cargo-mires", "watch", "--verify"])
        .unwrap_err()
        .to_string();
    assert_eq!(
        watch_verify_err,
        "option `--verify` is not supported by `watch` (use `cargo mires build`)"
    );

    // `cargo mires pack` defaults to `--release --npm`.
    let Command::Pack(pack_default) = parse_args(["cargo-mires", "mires", "pack"]).unwrap() else {
        panic!("expected Pack command");
    };
    assert_eq!(
        pack_default.build.compile.profile,
        Some(ProfileSelection::Release)
    );
    assert_eq!(pack_default.build.emit.npm, Some(true));
    assert!(!pack_default.build.emit.verify);

    // `cargo mires pack --verify` forwards build flags and enables tarball verification.
    let Command::Pack(pack_full) = parse_args([
        "cargo-mires",
        "pack",
        "--verify",
        "--profile",
        "release-size",
        "--out-dir",
        "dist/pkg",
        "--use-client",
        "-p",
        "ui-kit",
    ])
    .unwrap() else {
        panic!("expected Pack command");
    };
    assert!(pack_full.build.emit.verify);
    assert_eq!(pack_full.build.emit.npm, Some(true));
    assert_eq!(
        pack_full.build.compile.profile,
        Some(ProfileSelection::Explicit {
            profile: Profile::ReleaseSize,
            cargo_release: true,
        })
    );
    assert_eq!(
        pack_full.build.emit.out_dir,
        Some(PathBuf::from("dist/pkg"))
    );
    assert_eq!(pack_full.build.emit.use_client, Some(UseClientMode::Always));
    assert_eq!(pack_full.build.cargo.package.as_deref(), Some("ui-kit"));

    // `--use-client` supports 3-state modes (`auto`, `always`/`true`, `off`/`false`) via `=`
    // without swallowing subsequent flags or positional arguments.
    let Command::Build(b_auto) =
        parse_args(["cargo-mires", "build", "--use-client=auto", "-p", "web-app"]).unwrap()
    else {
        panic!("expected Build command");
    };
    assert_eq!(b_auto.emit.use_client, Some(UseClientMode::Auto));
    assert_eq!(b_auto.cargo.package.as_deref(), Some("web-app"));

    let Command::Build(b_always) =
        parse_args(["cargo-mires", "build", "--use-client=always"]).unwrap()
    else {
        panic!("expected Build command");
    };
    assert_eq!(b_always.emit.use_client, Some(UseClientMode::Always));

    let Command::Build(b_true) = parse_args(["cargo-mires", "build", "--use-client=true"]).unwrap()
    else {
        panic!("expected Build command");
    };
    assert_eq!(b_true.emit.use_client, Some(UseClientMode::Always));

    let Command::Build(b_false) =
        parse_args(["cargo-mires", "build", "--use-client=false"]).unwrap()
    else {
        panic!("expected Build command");
    };
    assert_eq!(b_false.emit.use_client, Some(UseClientMode::Off));

    let Command::Build(b_no) = parse_args(["cargo-mires", "build", "--no-use-client"]).unwrap()
    else {
        panic!("expected Build command");
    };
    assert_eq!(b_no.emit.use_client, Some(UseClientMode::Off));

    assert!(parse_args(["cargo-mires", "build", "--use-client=invalid"]).is_err());
    assert!(parse_args(["cargo-mires", "build", "--no-use-client=true"]).is_err());
    // Bare `--use-client` must NOT swallow a following unrecognized token as its value.
    assert!(parse_args(["cargo-mires", "build", "--use-client", "auto"]).is_err());

    // `--no-npm` is rejected on `pack`.
    let no_npm_err = parse_args(["cargo-mires", "pack", "--no-npm"])
        .unwrap_err()
        .to_string();
    assert!(no_npm_err.contains("--no-npm"), "{no_npm_err}");
    assert!(parse_args(["cargo-mires", "pack", "--verify=1"]).is_err());

    assert_eq!(
        parse_args(["cargo-mires", "pack", "--help"]).unwrap(),
        Command::Help(Some("pack".to_owned()))
    );
    let pack_help = help_text(Some("pack"));
    assert!(pack_help.contains("--verify"), "{pack_help}");
    assert!(help_text(None).contains("pack"), "{}", help_text(None));
}

#[test]
fn parses_boundary_checks_types_target_test_extras_bindgen_sync_and_add_bundlers() {
    let Command::Build(b) = parse_args(["cargo-mires", "build", "--no-boundary-checks"]).unwrap()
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
    assert_eq!(t.cargo.target_selection, TargetSelection::Lib);
    let Command::Types(t_bin) = parse_args(["cargo-mires", "types", "--bin", "app"]).unwrap()
    else {
        panic!("expected Types");
    };
    assert_eq!(
        t_bin.cargo.target_selection,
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
    assert_eq!(add_opts.js_dir, None);

    let Command::Add(add_js_dir) =
        parse_args(["cargo-mires", "add", ".", "--vite", "--js-dir", "web"]).unwrap()
    else {
        panic!("expected Add with --js-dir");
    };
    assert!(add_js_dir.vite);
    assert_eq!(add_js_dir.js_dir, Some(PathBuf::from("web")));

    let Command::Add(add_js_dir_eq) =
        parse_args(["cargo-mires", "add", "--vite", "--js-dir=../frontend"]).unwrap()
    else {
        panic!("expected Add with --js-dir=");
    };
    assert_eq!(add_js_dir_eq.js_dir, Some(PathBuf::from("../frontend")));

    assert!(parse_args(["cargo-mires", "add", "--vite", "--js-dir"]).is_err());
    assert!(parse_args(["cargo-mires", "add", "--vite", "--js-dir="]).is_err());
    assert!(parse_args(["cargo-mires", "add", "--vite", "--js-dir", ""]).is_err());

    let Command::Add(add_init) = parse_args([
        "cargo-mires",
        "add",
        "--init-rust",
        "--name",
        "my-ui",
        "--example",
        "--react",
        "--vite",
        "--dry-run",
    ])
    .unwrap() else {
        panic!("expected Add with --init-rust");
    };
    assert!(add_init.path.as_os_str().is_empty());
    assert_eq!(
        add_init.init_rust,
        Some(AddInitRustOptions {
            name: Some("my-ui".to_owned()),
            example: true,
        })
    );
    assert!(add_init.react);
    assert!(add_init.vite);
    assert!(add_init.dry_run);

    let Command::Add(add_init_dot) = parse_args([
        "cargo-mires",
        "add",
        ".",
        "--init-rust",
        "--name=demo_pkg",
        "--react",
        "--nextjs",
    ])
    .unwrap() else {
        panic!("expected Add . with --init-rust");
    };
    assert_eq!(add_init_dot.path, PathBuf::from("."));
    assert_eq!(
        add_init_dot.init_rust,
        Some(AddInitRustOptions {
            name: Some("demo_pkg".to_owned()),
            example: false,
        })
    );
    assert!(add_init_dot.nextjs);

    assert!(parse_args(["cargo-mires", "add", "--name", "demo"]).is_err());
    assert!(parse_args(["cargo-mires", "add", "--example"]).is_err());
    assert!(parse_args(["cargo-mires", "add", "--init-rust=1"]).is_err());
    assert!(parse_args(["cargo-mires", "add", "--init-rust", "--example=1"]).is_err());
    assert!(parse_args(["cargo-mires", "add", "--init-rust", "--name="]).is_err());
    assert!(parse_args(["cargo-mires", "add", ""]).is_err());

    let add_help = help_text(Some("add"));
    assert!(add_help.contains("--js-dir <DIR>"), "{add_help}");
    assert!(add_help.contains("--init-rust"), "{add_help}");
    assert!(add_help.contains("--name <PKG>"), "{add_help}");
    assert!(add_help.contains("--example"), "{add_help}");

    let Command::Types(types_default) = parse_args(["cargo-mires", "types"]).unwrap() else {
        panic!("expected Types");
    };
    assert_eq!(types_default.shim_target, TypesShimTarget::Auto);

    let Command::Types(types_out) =
        parse_args(["cargo-mires", "types", "-o", "custom/mires-env.d.ts"]).unwrap()
    else {
        panic!("expected Types with -o");
    };
    assert_eq!(
        types_out.shim_target,
        TypesShimTarget::Out(PathBuf::from("custom").join("mires-env.d.ts"))
    );

    let Command::Types(types_js_dir) =
        parse_args(["cargo-mires", "types", "--js-dir", "../shop ui"]).unwrap()
    else {
        panic!("expected Types with --js-dir");
    };
    assert_eq!(
        types_js_dir.shim_target,
        TypesShimTarget::JsDir(PathBuf::from("..").join("shop ui"))
    );

    let Command::Types(types_js_dir_eq) =
        parse_args(["cargo-mires", "types", "--js-dir=web"]).unwrap()
    else {
        panic!("expected Types with --js-dir=");
    };
    assert_eq!(
        types_js_dir_eq.shim_target,
        TypesShimTarget::JsDir(PathBuf::from("web"))
    );

    assert!(parse_args(["cargo-mires", "types", "--out", "a.d.ts", "--js-dir", "web"]).is_err());
    assert!(parse_args(["cargo-mires", "types", "--js-dir", "web", "-o", "a.d.ts"]).is_err());
    assert!(parse_args(["cargo-mires", "types", "--js-dir"]).is_err());
    assert!(parse_args(["cargo-mires", "types", "--js-dir="]).is_err());
    assert!(parse_args(["cargo-mires", "types", "--js-dir", ""]).is_err());

    let types_help = help_text(Some("types"));
    assert!(types_help.contains("--js-dir <DIR>"), "{types_help}");
}

#[test]
fn parses_hidden_use_client_default_flag() {
    let Command::Build(b_auto) =
        parse_args(["cargo-mires", "build", "--use-client-default=auto"]).unwrap()
    else {
        panic!("expected Build");
    };
    assert_eq!(b_auto.emit.use_client, None);
    assert_eq!(b_auto.emit.use_client_default, Some(UseClientMode::Auto));

    let Command::Build(b_always) =
        parse_args(["cargo-mires", "build", "--use-client-default", "always"]).unwrap()
    else {
        panic!("expected Build");
    };
    assert_eq!(
        b_always.emit.use_client_default,
        Some(UseClientMode::Always)
    );

    let Command::Build(b_off) =
        parse_args(["cargo-mires", "build", "--use-client-default=off"]).unwrap()
    else {
        panic!("expected Build");
    };
    assert_eq!(b_off.emit.use_client_default, Some(UseClientMode::Off));

    assert!(parse_args(["cargo-mires", "build", "--use-client-default=bogus"]).is_err());
    assert!(parse_args(["cargo-mires", "build", "--use-client-default"]).is_err());
}
