use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::cli::{
    parse_chunk_spec, BuildCliOptions, BuildOverrides, CfgSpec, ChunkSpec, DiscoverChunks,
    EcmaTarget, MessageFormat, OutputFormat, PanicFmt, PanicMode, Profile, ProfileSelection,
    RuntimeDelivery, RuntimeMode, SharedCompileOptions,
};

use super::deps::collect_dep_files_from_metadata_json;
use super::resolve::{merge_check_config, merge_config, parse_metadata_json};
use super::*;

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
        use_client: Some(crate::cli::UseClientMode::Always),
        profile: Some(Profile::ReleaseSize),
        ecma_target: Some(EcmaTarget::Es2020),
        out_dir: Some("dist".to_owned()),
        js_dir: None,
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
    let ws = std::env::temp_dir().join(format!("cargo-mires-deps-{}-{nanos}", std::process::id()));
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
        collect_dep_files_from_metadata_json(json.to_string().as_bytes(), "client 0.1.0").unwrap();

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
    let dir = crate::util::TempDirGuard::create_unique(&std::env::temp_dir(), "bad-meta").unwrap();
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

#[test]
fn parses_and_resolves_js_dir_metadata_kebab_and_snake_case() {
    let kebab = parse_mires_metadata(&serde_json::json!({
        "mires": { "js-dir": "../shop ui" }
    }))
    .unwrap();
    assert_eq!(kebab.js_dir.as_deref(), Some("../shop ui"));

    let snake = parse_mires_metadata(&serde_json::json!({
        "mires": { "js_dir": "apps/shop ui" }
    }))
    .unwrap();
    assert_eq!(snake.js_dir.as_deref(), Some("apps/shop ui"));

    for bad in [
        serde_json::json!({ "mires": { "js-dir": "" } }),
        serde_json::json!({ "mires": { "js-dir": "   " } }),
        serde_json::json!({ "mires": { "js_dir": "\t\n" } }),
    ] {
        let err = parse_mires_metadata(&bad).unwrap_err();
        assert!(
            err.to_string().contains("[package.metadata.mires].js-dir"),
            "unexpected error for {bad}: {err}"
        );
    }

    let manifest_path = PathBuf::from("/ws")
        .join("crates")
        .join("core")
        .join("Cargo.toml");
    let json = serde_json::json!({
        "packages": [
            {
                "id": "core 0.1.0 (path+file:///ws/crates/core)",
                "name": "core",
                "version": "0.1.0",
                "edition": "2021",
                "manifest_path": manifest_path,
                "targets": [
                    {
                        "name": "core",
                        "kind": ["cdylib", "rlib"],
                        "crate_types": ["cdylib", "rlib"]
                    }
                ],
                "metadata": {
                    "mires": {
                        "js-dir": "../../shop ui"
                    }
                }
            }
        ],
        "workspace_default_members": ["core 0.1.0 (path+file:///ws/crates/core)"],
        "target_directory": PathBuf::from("/ws").join("target"),
        "workspace_root": PathBuf::from("/ws")
    });

    let ctx = parse_metadata_json(
        json.to_string().as_bytes(),
        &BuildCliOptions::default(),
        Some(Path::new("/ws")),
        false,
    )
    .unwrap();
    assert_eq!(ctx.js_dir, Some(PathBuf::from("/ws").join("shop ui")));
}

#[test]
fn parses_three_state_use_client_metadata() {
    use crate::cli::UseClientMode;

    let m_true = parse_mires_metadata(&serde_json::json!({
        "mires": { "use-client": true }
    }))
    .unwrap();
    assert_eq!(m_true.use_client, Some(UseClientMode::Always));

    let m_false = parse_mires_metadata(&serde_json::json!({
        "mires": { "use-client": false }
    }))
    .unwrap();
    assert_eq!(m_false.use_client, Some(UseClientMode::Off));

    let m_auto = parse_mires_metadata(&serde_json::json!({
        "mires": { "use-client": "auto" }
    }))
    .unwrap();
    assert_eq!(m_auto.use_client, Some(UseClientMode::Auto));

    let m_always = parse_mires_metadata(&serde_json::json!({
        "mires": { "use_client": "always" }
    }))
    .unwrap();
    assert_eq!(m_always.use_client, Some(UseClientMode::Always));

    let m_off = parse_mires_metadata(&serde_json::json!({
        "mires": { "use-client": "off" }
    }))
    .unwrap();
    assert_eq!(m_off.use_client, Some(UseClientMode::Off));

    let err = parse_mires_metadata(&serde_json::json!({
        "mires": { "use-client": "sometimes" }
    }))
    .unwrap_err()
    .to_string();
    assert!(err.contains("use-client"), "{err}");
}

#[test]
fn use_client_resolution_precedence_honors_explicit_cli_over_metadata_over_default() {
    use crate::cli::UseClientMode;

    let manifest = Path::new("/ws/crate");
    let target = Path::new("/ws/target");

    let meta_true = MiresMetadata {
        use_client: Some(UseClientMode::Always),
        ..Default::default()
    };
    let meta_none = MiresMetadata::default();
    let meta_off = MiresMetadata {
        use_client: Some(UseClientMode::Off),
        ..Default::default()
    };

    // 1. `--use-client-default=auto` (Next.js plugin default) yields to `Cargo.toml` `use-client = true`.
    let cli_default_auto = BuildCliOptions {
        emit: BuildOverrides {
            use_client_default: Some(UseClientMode::Auto),
            ..Default::default()
        },
        ..Default::default()
    };
    let resolved = merge_config(&cli_default_auto, &meta_true, manifest, target).unwrap();
    assert_eq!(resolved.use_client, UseClientMode::Always);

    // 2. `--use-client-default=auto` yields to `Cargo.toml` `use-client = false`.
    let resolved_off = merge_config(&cli_default_auto, &meta_off, manifest, target).unwrap();
    assert_eq!(resolved_off.use_client, UseClientMode::Off);

    // 3. `--use-client-default=auto` activates `Auto` when `Cargo.toml` omits `use-client`.
    let resolved_auto = merge_config(&cli_default_auto, &meta_none, manifest, target).unwrap();
    assert_eq!(resolved_auto.use_client, UseClientMode::Auto);

    // 4. Explicit CLI `--no-use-client` / `--use-client=auto` overrides `Cargo.toml` `use-client = true`.
    let cli_explicit_off = BuildCliOptions {
        emit: BuildOverrides {
            use_client: Some(UseClientMode::Off),
            use_client_default: Some(UseClientMode::Auto),
            ..Default::default()
        },
        ..Default::default()
    };
    let resolved_cli_off = merge_config(&cli_explicit_off, &meta_true, manifest, target).unwrap();
    assert_eq!(resolved_cli_off.use_client, UseClientMode::Off);

    let cli_explicit_auto = BuildCliOptions {
        emit: BuildOverrides {
            use_client: Some(UseClientMode::Auto),
            ..Default::default()
        },
        ..Default::default()
    };
    let resolved_cli_auto = merge_config(&cli_explicit_auto, &meta_true, manifest, target).unwrap();
    assert_eq!(resolved_cli_auto.use_client, UseClientMode::Auto);

    // 5. Neither CLI, metadata, nor default -> `Off`.
    let resolved_none =
        merge_config(&BuildCliOptions::default(), &meta_none, manifest, target).unwrap();
    assert_eq!(resolved_none.use_client, UseClientMode::Off);
}

#[test]
fn metadata_cache_hits_and_invalidates_on_manifest_lock_target_dir_and_flag_changes() {
    use std::time::{Duration, SystemTime};

    use super::cache::{load_or_run_cargo_metadata_with, MetadataCacheRequest};

    let guard =
        crate::util::TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-meta-cache")
            .unwrap();
    let ws = guard.path();
    let app_dir = ws.join("crates").join("app");
    let app_src = app_dir.join("src");
    fs::create_dir_all(&app_src).unwrap();

    let root_toml = ws.join("Cargo.toml");
    let app_toml = app_dir.join("Cargo.toml");
    fs::write(
        &root_toml,
        "[workspace]\nmembers = [\"crates/app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        &app_toml,
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(app_src.join("lib.rs"), "pub fn hi() {}\n").unwrap();

    let target_dir = ws.join("target");
    let make_json = |tag: &str| {
        serde_json::json!({
            "packages": [
                {
                    "id": format!("app 0.1.0 ({tag})"),
                    "name": "app",
                    "version": "0.1.0",
                    "edition": "2021",
                    "manifest_path": app_toml,
                    "targets": [{ "name": "app", "kind": ["lib"], "crate_types": ["lib"] }],
                    "metadata": {}
                }
            ],
            "workspace_members": [format!("app 0.1.0 ({tag})")],
            "workspace_default_members": [format!("app 0.1.0 ({tag})")],
            "target_directory": target_dir,
            "workspace_root": ws
        })
        .to_string()
        .into_bytes()
    };

    let no_env: std::collections::BTreeMap<std::ffi::OsString, std::ffi::OsString> =
        std::collections::BTreeMap::new();
    let default_home = guard.path().join("default-cargo-home");
    let flags_no_deps = vec!["--no-deps".to_owned()];
    let req = MetadataCacheRequest {
        manifest_path: Some(&app_toml),
        target_dir_override: None,
        flags: &flags_no_deps,
        need_dep_graph: false,
        allow_create_target_dir: true,
    };

    // 1. Cold miss populates `<target_dir>/mires-meta-cache/`.
    let mut invocations = 0usize;
    let t0 = SystemTime::now();
    let first =
        load_or_run_cargo_metadata_with(&req, Some(ws), &no_env, Some(&default_home), t0, || {
            invocations += 1;
            Ok(make_json("v1"))
        })
        .unwrap();
    assert_eq!(invocations, 1);
    assert!(target_dir.join("mires-meta-cache").is_dir());

    // 2. Immediate repeat hits cache (even within racy window via racy sha256/entries).
    let second = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            invocations += 1;
            Ok(make_json("should-not-run"))
        },
    )
    .unwrap();
    assert_eq!(invocations, 1);
    assert_eq!(second, first);

    // 3. Same-length immediate edit to member `Cargo.toml` invalidates cache (fail-closed!).
    fs::write(
        &app_toml,
        "[package]\nname = \"app\"\nversion = \"0.2.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let third = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            invocations += 1;
            Ok(make_json("v2"))
        },
    )
    .unwrap();
    assert_eq!(invocations, 2);
    assert!(String::from_utf8(third).unwrap().contains("v2"));

    // 4. Settled cache hit works with zero file reads.
    let settled = SystemTime::now() + Duration::from_secs(10);
    let _populated_settled = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        settled,
        || {
            invocations += 1;
            Ok(make_json("v3-settled"))
        },
    )
    .unwrap();
    let before_hit = invocations;
    let hit = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        settled,
        || {
            invocations += 1;
            Ok(make_json("should-not-run"))
        },
    )
    .unwrap();
    assert_eq!(invocations, before_hit);
    assert!(String::from_utf8(hit).unwrap().contains("v2") || before_hit == 3);

    // 5. Creating `Cargo.lock` invalidates cache.
    fs::write(ws.join("Cargo.lock"), "# lock\n").unwrap();
    let after_lock = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            invocations += 1;
            Ok(make_json("v4-lock"))
        },
    )
    .unwrap();
    assert!(String::from_utf8(after_lock).unwrap().contains("v4-lock"));
    let count_after_lock = invocations;

    // 6. Creating `src/bin/tool.rs` (target auto-discovery change) invalidates cache.
    fs::create_dir_all(app_src.join("bin")).unwrap();
    fs::write(app_src.join("bin").join("tool.rs"), "fn main() {}\n").unwrap();
    let after_bin = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            invocations += 1;
            Ok(make_json("v5-bin"))
        },
    )
    .unwrap();
    assert_eq!(invocations, count_after_lock + 1);
    assert!(String::from_utf8(after_bin).unwrap().contains("v5-bin"));

    // 7. Distinct flags (`--offline`, `--features`, etc.) use a distinct cache key.
    let flags_offline = vec!["--no-deps".to_owned(), "--offline".to_owned()];
    let req_offline = MetadataCacheRequest {
        flags: &flags_offline,
        ..req
    };
    let offline_res = load_or_run_cargo_metadata_with(
        &req_offline,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            invocations += 1;
            Ok(make_json("v6-offline"))
        },
    )
    .unwrap();
    assert_eq!(invocations, count_after_lock + 2);
    assert!(String::from_utf8(offline_res)
        .unwrap()
        .contains("v6-offline"));

    // 8. Corrupt cache files fail closed and recover cleanly.
    for entry in fs::read_dir(target_dir.join("mires-meta-cache"))
        .unwrap()
        .flatten()
    {
        fs::write(entry.path(), b"not-valid-json").unwrap();
    }
    let recovered = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            invocations += 1;
            Ok(make_json("v7-recovered"))
        },
    )
    .unwrap();
    assert_eq!(invocations, count_after_lock + 3);
    assert!(String::from_utf8(recovered)
        .unwrap()
        .contains("v7-recovered"));
}

#[test]
fn metadata_cache_invalidates_on_cwd_default_cargo_home_sub_targets_and_env() {
    use std::time::SystemTime;

    use super::cache::{load_or_run_cargo_metadata_with, MetadataCacheRequest};

    let guard = crate::util::TempDirGuard::create_unique(
        &std::env::temp_dir(),
        "cargo-mires-meta-cache-extra",
    )
    .unwrap();
    let ws = guard.path();
    let app_dir = ws.join("crates").join("app");
    let test_sub = app_dir.join("tests").join("sub");
    fs::create_dir_all(app_dir.join("src")).unwrap();
    fs::create_dir_all(&test_sub).unwrap();
    let app_toml = app_dir.join("Cargo.toml");
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        &app_toml,
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(app_dir.join("src").join("lib.rs"), "pub fn hi() {}\n").unwrap();

    let target_dir = ws.join("target");
    let make_json = |tag: &str| {
        serde_json::json!({
            "packages": [{
                "id": format!("app 0.1.0 ({tag})"),
                "name": "app",
                "version": "0.1.0",
                "edition": "2021",
                "manifest_path": app_toml,
                "targets": [{ "name": "app", "kind": ["lib"], "crate_types": ["lib"] }],
                "metadata": {}
            }],
            "workspace_members": [format!("app 0.1.0 ({tag})")],
            "workspace_default_members": [format!("app 0.1.0 ({tag})")],
            "target_directory": target_dir,
            "workspace_root": ws
        })
        .to_string()
        .into_bytes()
    };

    let no_env = std::collections::BTreeMap::new();
    let default_home = guard.path().join("default-cargo-home");
    let flags = vec!["--no-deps".to_owned()];
    let req = MetadataCacheRequest {
        manifest_path: Some(&app_toml),
        target_dir_override: None,
        flags: &flags,
        need_dep_graph: false,
        allow_create_target_dir: true,
    };

    let mut calls = 0usize;
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v1"))
        },
    )
    .unwrap();
    assert_eq!(calls, 1);

    // Adding `tests/sub/main.rs` inside an existing `tests/sub/` subdirectory invalidates cache.
    fs::write(test_sub.join("main.rs"), "fn main() {}\n").unwrap();
    let res = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v2-test-sub"))
        },
    )
    .unwrap();
    assert_eq!(calls, 2);
    assert!(String::from_utf8(res).unwrap().contains("v2-test-sub"));

    // Editing default `$HOME/.cargo/config.toml` invalidates cache.
    fs::create_dir_all(&default_home).unwrap();
    fs::write(default_home.join("config.toml"), "[net]\noffline = true\n").unwrap();
    let res = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v3-home-cfg"))
        },
    )
    .unwrap();
    assert_eq!(calls, 3);
    assert!(String::from_utf8(res).unwrap().contains("v3-home-cfg"));

    // Distinct `cwd` and arbitrary `RUSTUP_TOOLCHAIN` / `CARGO_*` env overrides get distinct keys.
    let other_cwd = guard.path().join("other-cwd");
    fs::create_dir_all(&other_cwd).unwrap();
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(&other_cwd),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v4-cwd"))
        },
    )
    .unwrap();
    assert_eq!(calls, 4);

    let mut env_with_tc = no_env;
    env_with_tc.insert(
        std::ffi::OsString::from("RUSTUP_TOOLCHAIN"),
        std::ffi::OsString::from("nightly"),
    );
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &env_with_tc,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v5-tc"))
        },
    )
    .unwrap();
    assert_eq!(calls, 5);
}

#[test]
fn metadata_cache_survives_atomic_saves_in_src_and_invalidates_on_auto_target_changes() {
    use std::time::{Duration, SystemTime};

    use super::cache::{load_or_run_cargo_metadata_with, MetadataCacheRequest};

    let guard = crate::util::TempDirGuard::create_unique(
        &std::env::temp_dir(),
        "cargo-mires-meta-atomic-save",
    )
    .unwrap();
    let ws = guard.path();
    let app_dir = ws.join("app");
    let app_src = app_dir.join("src");
    fs::create_dir_all(&app_src).unwrap();

    let app_toml = app_dir.join("Cargo.toml");
    let lib_rs = app_src.join("lib.rs");
    let components_rs = app_src.join("components.rs");
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        &app_toml,
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(&lib_rs, "pub mod components;\n").unwrap();
    fs::write(&components_rs, "pub fn view() -> i32 { 1 }\n").unwrap();

    let target_dir = ws.join("target");
    let make_json = |tag: &str| {
        serde_json::json!({
            "packages": [{
                "id": format!("app 0.1.0 ({tag})"),
                "name": "app",
                "version": "0.1.0",
                "edition": "2021",
                "manifest_path": app_toml,
                "targets": [{ "name": "app", "kind": ["lib"], "crate_types": ["lib"] }],
                "metadata": {}
            }],
            "workspace_members": [format!("app 0.1.0 ({tag})")],
            "workspace_default_members": [format!("app 0.1.0 ({tag})")],
            "target_directory": target_dir,
            "workspace_root": ws
        })
        .to_string()
        .into_bytes()
    };

    let no_env = std::collections::BTreeMap::new();
    let default_home = guard.path().join("cargo-home");
    let flags = vec!["--no-deps".to_owned()];
    let req = MetadataCacheRequest {
        manifest_path: Some(&app_toml),
        target_dir_override: None,
        flags: &flags,
        need_dep_graph: false,
        allow_create_target_dir: true,
    };

    let mut calls = 0usize;
    let t0 = SystemTime::now();
    let v1 =
        load_or_run_cargo_metadata_with(&req, Some(ws), &no_env, Some(&default_home), t0, || {
            calls += 1;
            Ok(make_json("v1"))
        })
        .unwrap();
    assert_eq!(calls, 1);

    // Simulate real-editor atomic save of `src/lib.rs` and `src/components.rs`
    // (create temp file in `src/` -> rename over target, bumping `src/` directory mtime!).
    let src_mtime_before = fs::metadata(&app_src).unwrap().modified().unwrap();
    std::thread::sleep(Duration::from_millis(30));
    let tmp_lib = app_src.join(".lib.rs.tmp");
    fs::write(&tmp_lib, "pub mod components;\npub fn v2() -> i32 { 2 }\n").unwrap();
    fs::rename(&tmp_lib, &lib_rs).unwrap();
    let tmp_comp = app_src.join(".components.rs.tmp");
    fs::write(&tmp_comp, "pub fn view() -> i32 { 99 }\n").unwrap();
    fs::rename(&tmp_comp, &components_rs).unwrap();
    let src_mtime_after = fs::metadata(&app_src).unwrap().modified().unwrap();
    assert_ne!(
        src_mtime_before, src_mtime_after,
        "atomic save in src/ should advance src/ directory mtime"
    );

    // Cache MUST STILL HIT despite `src/` mtime change!
    let hit = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("should-not-run"))
        },
    )
    .unwrap();
    assert_eq!(
        calls, 1,
        "atomic save in src/ must not thrash metadata cache"
    );
    assert_eq!(hit, v1);

    // Creating `src/main.rs` MUST invalidate immediately!
    let main_rs = app_src.join("main.rs");
    fs::write(&main_rs, "fn main() {}\n").unwrap();
    let after_main = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v2-main"))
        },
    )
    .unwrap();
    assert_eq!(calls, 2);
    assert!(String::from_utf8(after_main).unwrap().contains("v2-main"));

    // Creating `src/bin/foo.rs` MUST invalidate immediately!
    fs::create_dir_all(app_src.join("bin")).unwrap();
    let foo_bin = app_src.join("bin").join("foo.rs");
    fs::write(&foo_bin, "fn main() {}\n").unwrap();
    let after_bin = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v3-bin"))
        },
    )
    .unwrap();
    assert_eq!(calls, 3);
    assert!(String::from_utf8(after_bin).unwrap().contains("v3-bin"));

    // Atomic save of `src/bin/foo.rs` MUST STILL HIT!
    std::thread::sleep(Duration::from_millis(30));
    let tmp_bin = app_src.join("bin").join(".foo.rs.tmp");
    fs::write(&tmp_bin, "fn main() { println!(\"hi\"); }\n").unwrap();
    fs::rename(&tmp_bin, &foo_bin).unwrap();
    let hit_after_bin_edit = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("should-not-run"))
        },
    )
    .unwrap();
    assert_eq!(calls, 3);
    assert!(String::from_utf8(hit_after_bin_edit)
        .unwrap()
        .contains("v3-bin"));

    // Creating `src/bin/sub/main.rs` MUST invalidate immediately!
    fs::create_dir_all(app_src.join("bin").join("sub")).unwrap();
    fs::write(
        app_src.join("bin").join("sub").join("main.rs"),
        "fn main() {}\n",
    )
    .unwrap();
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v4-sub-bin"))
        },
    )
    .unwrap();
    assert_eq!(calls, 4);

    // Deleting `src/lib.rs` MUST invalidate immediately!
    fs::remove_file(&lib_rs).unwrap();
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v5-no-lib"))
        },
    )
    .unwrap();
    assert_eq!(calls, 5);
}

#[cfg(unix)]
#[test]
fn metadata_cache_handles_non_utf8_env_vars_without_panicking() {
    use std::ffi::{OsStr, OsString};
    use std::os::unix::ffi::OsStrExt;
    use std::time::SystemTime;

    use super::cache::{
        collect_metadata_env_from, load_or_run_cargo_metadata_with, MetadataCacheRequest,
    };

    let bad_val = OsStr::from_bytes(b"val-\xff-non-utf8").to_os_string();
    let bad_key = OsStr::from_bytes(b"UNRELATED_\xfe").to_os_string();
    let non_utf8_cargo_val = OsStr::from_bytes(b"/tmp/cargo-\xff").to_os_string();

    let collected = collect_metadata_env_from([
        (OsString::from("BAD_VAR"), bad_val),
        (bad_key, OsString::from("ignored")),
        (
            OsString::from("CARGO_CUSTOM_RAW"),
            non_utf8_cargo_val.clone(),
        ),
        (
            OsString::from("RUSTUP_TOOLCHAIN"),
            OsString::from("nightly"),
        ),
    ]);
    assert!(
        !collected.contains_key(OsStr::new("BAD_VAR")),
        "unrelated non-UTF-8 env vars must be ignored without panicking"
    );
    assert_eq!(
        collected.get(OsStr::new("CARGO_CUSTOM_RAW")),
        Some(&non_utf8_cargo_val)
    );
    assert_eq!(
        collected.get(OsStr::new("RUSTUP_TOOLCHAIN")),
        Some(&OsString::from("nightly"))
    );

    let guard = crate::util::TempDirGuard::create_unique(
        &std::env::temp_dir(),
        "cargo-mires-meta-non-utf8",
    )
    .unwrap();
    let ws = guard.path();
    fs::create_dir_all(ws.join("src")).unwrap();
    let toml = ws.join("Cargo.toml");
    fs::write(
        &toml,
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ws.join("src").join("lib.rs"), "pub fn hi() {}\n").unwrap();
    let target_dir = ws.join("target");
    let make_json = |tag: &str| {
        serde_json::json!({
            "packages": [{
                "id": format!("app 0.1.0 ({tag})"),
                "name": "app",
                "version": "0.1.0",
                "edition": "2021",
                "manifest_path": toml,
                "targets": [{ "name": "app", "kind": ["lib"], "crate_types": ["lib"] }],
                "metadata": {}
            }],
            "workspace_members": [format!("app 0.1.0 ({tag})")],
            "workspace_default_members": [format!("app 0.1.0 ({tag})")],
            "target_directory": target_dir,
            "workspace_root": ws
        })
        .to_string()
        .into_bytes()
    };

    let flags = vec!["--no-deps".to_owned()];
    let req = MetadataCacheRequest {
        manifest_path: Some(&toml),
        target_dir_override: None,
        flags: &flags,
        need_dep_graph: false,
        allow_create_target_dir: true,
    };

    let mut calls = 0usize;
    let first = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &collected,
        None,
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v1"))
        },
    )
    .unwrap();
    assert_eq!(calls, 1);

    // Identical non-UTF-8 env hits cache.
    let second = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &collected,
        None,
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("should-not-run"))
        },
    )
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(first, second);

    // Distinct non-UTF-8 bytes in CARGO_* produce a distinct cache key.
    let mut mutated = collected;
    mutated.insert(
        OsString::from("CARGO_CUSTOM_RAW"),
        OsStr::from_bytes(b"/tmp/cargo-\xfe").to_os_string(),
    );
    let third =
        load_or_run_cargo_metadata_with(&req, Some(ws), &mutated, None, SystemTime::now(), || {
            calls += 1;
            Ok(make_json("v2"))
        })
        .unwrap();
    assert_eq!(calls, 2);
    assert!(String::from_utf8(third).unwrap().contains("v2"));
}

#[test]
fn metadata_cache_tracks_recursive_cargo_config_includes_and_fails_closed() {
    use std::time::SystemTime;

    use crate::cargo_config::MAX_CARGO_CONFIG_INCLUDE_DEPTH;

    use super::cache::{load_or_run_cargo_metadata_with, MetadataCacheRequest};

    let guard = crate::util::TempDirGuard::create_unique(
        &std::env::temp_dir(),
        "cargo-mires-meta-cfg-includes",
    )
    .unwrap();
    let ws = guard.path();
    let app_dir = ws.join("app");
    let cargo_dir = ws.join(".cargo");
    let nested_dir = cargo_dir.join("sub");
    fs::create_dir_all(app_dir.join("src")).unwrap();
    fs::create_dir_all(&nested_dir).unwrap();

    let app_toml = app_dir.join("Cargo.toml");
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        &app_toml,
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(app_dir.join("src").join("lib.rs"), "pub fn hi() {}\n").unwrap();

    let root_cfg = cargo_dir.join("config.toml");
    let mid_cfg = nested_dir.join("mid.toml");
    let leaf_cfg = nested_dir.join("leaf.toml");
    let opt_cfg = ws.join("optional-extra.toml");

    fs::write(
        &root_cfg,
        "include = [\n  \"sub/mid.toml\",\n  { path = \"../optional-extra.toml\", optional = true },\n]\n",
    )
    .unwrap();
    fs::write(&mid_cfg, "[[include]]\npath = \"leaf.toml\"\n").unwrap();
    fs::write(&leaf_cfg, "[net]\noffline = false\n").unwrap();

    let target_dir = ws.join("target");
    let make_json = |tag: &str| {
        serde_json::json!({
            "packages": [{
                "id": format!("app 0.1.0 ({tag})"),
                "name": "app",
                "version": "0.1.0",
                "edition": "2021",
                "manifest_path": app_toml,
                "targets": [{ "name": "app", "kind": ["lib"], "crate_types": ["lib"] }],
                "metadata": {}
            }],
            "workspace_members": [format!("app 0.1.0 ({tag})")],
            "workspace_default_members": [format!("app 0.1.0 ({tag})")],
            "target_directory": target_dir,
            "workspace_root": ws
        })
        .to_string()
        .into_bytes()
    };

    let no_env = std::collections::BTreeMap::new();
    let default_home = guard.path().join("cargo-home");
    let flags = vec!["--no-deps".to_owned()];
    let req = MetadataCacheRequest {
        manifest_path: Some(&app_toml),
        target_dir_override: None,
        flags: &flags,
        need_dep_graph: false,
        allow_create_target_dir: true,
    };

    let mut calls = 0usize;
    let v1 = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v1"))
        },
    )
    .unwrap();
    assert_eq!(calls, 1);

    // Unchanged hits cache.
    let v1_hit = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("should-not-run"))
        },
    )
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(v1_hit, v1);

    // 1. Editing deeply nested included file invalidates cache immediately.
    fs::write(&leaf_cfg, "[net]\noffline = true\n").unwrap();
    let v2 = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v2-leaf-edit"))
        },
    )
    .unwrap();
    assert_eq!(calls, 2);
    assert!(String::from_utf8(v2).unwrap().contains("v2-leaf-edit"));

    // 2. Creating previously absent `optional = true` include target invalidates cache.
    fs::write(&opt_cfg, "[env]\nEXTRA = \"1\"\n").unwrap();
    let v3 = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v3-opt-created"))
        },
    )
    .unwrap();
    assert_eq!(calls, 3);
    assert!(String::from_utf8(v3).unwrap().contains("v3-opt-created"));

    // 3. Deleting the optional include target invalidates cache again.
    fs::remove_file(&opt_cfg).unwrap();
    let v4 = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        SystemTime::now(),
        || {
            calls += 1;
            Ok(make_json("v4-opt-removed"))
        },
    )
    .unwrap();
    assert_eq!(calls, 4);
    assert!(String::from_utf8(v4).unwrap().contains("v4-opt-removed"));

    // Clear existing cache entry before testing fail-closed refusal cases.
    let cache_dir = target_dir.join("mires-meta-cache");
    let clear_cache = || {
        if cache_dir.is_dir() {
            for entry in fs::read_dir(&cache_dir).unwrap().flatten() {
                fs::remove_file(entry.path()).unwrap();
            }
        }
    };

    // 4. Malformed config refuses to cache (two consecutive runs both invoke `run_fn`).
    clear_cache();
    fs::write(&root_cfg, "include = [\"unclosed\n").unwrap();
    let before_bad = calls;
    for _ in 0..2 {
        let _ = load_or_run_cargo_metadata_with(
            &req,
            Some(ws),
            &no_env,
            Some(&default_home),
            SystemTime::now(),
            || {
                calls += 1;
                Ok(make_json("bad-toml"))
            },
        )
        .unwrap();
    }
    assert_eq!(
        calls,
        before_bad + 2,
        "malformed .cargo/config.toml must refuse caching (fail closed)"
    );

    // 5. Cyclic includes refuse to cache.
    clear_cache();
    fs::write(&root_cfg, "include = \"sub/mid.toml\"\n").unwrap();
    fs::write(&mid_cfg, "include = \"../config.toml\"\n").unwrap();
    let before_cycle = calls;
    for _ in 0..2 {
        let _ = load_or_run_cargo_metadata_with(
            &req,
            Some(ws),
            &no_env,
            Some(&default_home),
            SystemTime::now(),
            || {
                calls += 1;
                Ok(make_json("cyclic"))
            },
        )
        .unwrap();
    }
    assert_eq!(
        calls,
        before_cycle + 2,
        "cyclic .cargo/config.toml includes must refuse caching (fail closed)"
    );

    // 6. Excessive include nesting depth refuses to cache.
    clear_cache();
    let chain_dir = cargo_dir.join("chain");
    fs::create_dir_all(&chain_dir).unwrap();
    fs::write(&root_cfg, "include = \"chain/c1.toml\"\n").unwrap();
    for lvl in 1..=MAX_CARGO_CONFIG_INCLUDE_DEPTH {
        fs::write(
            chain_dir.join(format!("c{lvl}.toml")),
            format!("include = \"c{}.toml\"\n", lvl + 1),
        )
        .unwrap();
    }
    fs::write(
        chain_dir.join(format!("c{}.toml", MAX_CARGO_CONFIG_INCLUDE_DEPTH + 1)),
        "[net]\noffline = false\n",
    )
    .unwrap();
    let before_deep = calls;
    for _ in 0..2 {
        let _ = load_or_run_cargo_metadata_with(
            &req,
            Some(ws),
            &no_env,
            Some(&default_home),
            SystemTime::now(),
            || {
                calls += 1;
                Ok(make_json("too-deep"))
            },
        )
        .unwrap();
    }
    assert_eq!(
        calls,
        before_deep + 2,
        "overly deep .cargo/config.toml include chain must refuse caching (fail closed)"
    );
}

#[cfg(unix)]
#[test]
fn metadata_cache_invalidates_on_same_size_edit_symlink_retarget_nested_glob_and_mid_run_race() {
    use crate::metadata::cache::{load_or_run_cargo_metadata_with, MetadataCacheRequest};
    use std::os::unix::fs::symlink;
    use std::time::{Duration, SystemTime};

    let guard =
        crate::util::TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-meta-regs")
            .unwrap();
    let ws = guard.path();
    let crate_a = ws.join("crates").join("a").join("sub");
    let crate_b_parent = ws.join("crates").join("b");
    let cargo_dir = ws.join(".cargo");
    fs::create_dir_all(crate_a.join("src")).unwrap();
    fs::create_dir_all(&crate_b_parent).unwrap();
    fs::create_dir_all(&cargo_dir).unwrap();

    let ws_toml = ws.join("Cargo.toml");
    let app_toml = crate_a.join("Cargo.toml");
    fs::write(
        &ws_toml,
        "[workspace]\nmembers = [\"crates/*/sub\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    let toml_v1 = "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
    let toml_v2 = "[package]\nname = \"app\"\nversion = \"0.2.0\"\nedition = \"2021\"\n";
    assert_eq!(toml_v1.len(), toml_v2.len());
    fs::write(&app_toml, toml_v1).unwrap();
    fs::write(crate_a.join("src").join("lib.rs"), "pub fn hi() {}\n").unwrap();

    let cfg_one = cargo_dir.join("cfg_one.toml");
    let cfg_two = cargo_dir.join("cfg_two.toml");
    fs::write(&cfg_one, "[net]\noffline = false\n").unwrap();
    fs::write(&cfg_two, "[net]\noffline = false\n").unwrap();
    let cfg_link = cargo_dir.join("config.toml");
    symlink(&cfg_one, &cfg_link).unwrap();

    let target_dir = ws.join("target");
    let make_json = |tag: &str| {
        serde_json::json!({
            "packages": [{
                "id": format!("app 0.1.0 ({tag})"),
                "name": "app",
                "version": "0.1.0",
                "edition": "2021",
                "manifest_path": app_toml,
                "targets": [{ "name": "app", "kind": ["lib"], "crate_types": ["lib"] }],
                "metadata": {}
            }],
            "workspace_members": [format!("app 0.1.0 ({tag})")],
            "workspace_default_members": [format!("app 0.1.0 ({tag})")],
            "target_directory": target_dir,
            "workspace_root": ws
        })
        .to_string()
        .into_bytes()
    };

    let no_env = std::collections::BTreeMap::new();
    let default_home = guard.path().join("cargo-home");
    let flags = vec!["--no-deps".to_owned()];
    let req = MetadataCacheRequest {
        manifest_path: Some(&app_toml),
        target_dir_override: None,
        flags: &flags,
        need_dep_graph: false,
        allow_create_target_dir: true,
    };

    // Seed cache with settled mtimes so tests are deterministic.
    let mut calls = 0usize;
    let future_now = SystemTime::now() + Duration::from_secs(10);
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        future_now,
        || {
            calls += 1;
            Ok(make_json("v1"))
        },
    )
    .unwrap();
    assert_eq!(calls, 1);

    // 1. Retargeting symlink `.cargo/config.toml` from `cfg_one.toml` to identical-content
    //    `cfg_two.toml` MUST invalidate because `canonical_path` changed!
    fs::remove_file(&cfg_link).unwrap();
    symlink(&cfg_two, &cfg_link).unwrap();
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        future_now + Duration::from_secs(5),
        || {
            calls += 1;
            Ok(make_json("v2-symlink"))
        },
    )
    .unwrap();
    assert_eq!(
        calls, 2,
        "retargeting symlinked config.toml must miss cache"
    );

    // 2. Same-length edit to `Cargo.toml` MUST invalidate via SHA-256 even if mtime matches!
    let orig_meta = fs::metadata(&app_toml).unwrap();
    let orig_mtime = orig_meta.modified().unwrap();
    fs::write(&app_toml, toml_v2).unwrap();
    fs::File::options()
        .write(true)
        .open(&app_toml)
        .unwrap()
        .set_modified(orig_mtime)
        .unwrap();
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        future_now + Duration::from_secs(10),
        || {
            calls += 1;
            Ok(make_json("v3-sha"))
        },
    )
    .unwrap();
    assert_eq!(
        calls, 3,
        "same-size same-mtime Cargo.toml edit must invalidate via SHA-256"
    );

    // 3. Adding a new crate matching nested glob `crates/*/sub` inside already-existing
    //    `crates/b` MUST invalidate!
    let crate_b_sub = crate_b_parent.join("sub");
    fs::create_dir_all(crate_b_sub.join("src")).unwrap();
    fs::write(
        crate_b_sub.join("Cargo.toml"),
        "[package]\nname = \"b_sub\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(crate_b_sub.join("src").join("lib.rs"), "pub fn b() {}\n").unwrap();
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        future_now + Duration::from_secs(15),
        || {
            calls += 1;
            Ok(make_json("v4-glob"))
        },
    )
    .unwrap();
    assert_eq!(
        calls, 4,
        "creating a new crate under nested glob crates/*/sub must invalidate cache"
    );

    // 4. Mid-run mutation (replacing `Cargo.toml` while `run_fn` executes, even preserving an
    //    older mtime as `mv` does!) MUST refuse to persist the stale metadata entry!
    let staged_toml = ws.join("staged.toml");
    fs::write(&staged_toml, toml_v1).unwrap();
    let older_time = SystemTime::now() - Duration::from_secs(3600);
    fs::File::options()
        .write(true)
        .open(&staged_toml)
        .unwrap()
        .set_modified(older_time)
        .unwrap();
    // Force a cache miss first by clearing cache dir.
    let cache_dir = target_dir.join("mires-meta-cache");
    if cache_dir.is_dir() {
        for entry in fs::read_dir(&cache_dir).unwrap().flatten() {
            fs::remove_file(entry.path()).unwrap();
        }
    }
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        future_now + Duration::from_secs(20),
        || {
            calls += 1;
            // Simulate concurrent `mv staged.toml crates/a/sub/Cargo.toml` mid-run!
            fs::rename(&staged_toml, &app_toml).unwrap();
            Ok(make_json("v5-racy-stale"))
        },
    )
    .unwrap();
    assert_eq!(calls, 5);
    // Next call MUST NOT serve `v5-racy-stale` from cache!
    let next_out = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        future_now + Duration::from_secs(25),
        || {
            calls += 1;
            Ok(make_json("v6-fresh"))
        },
    )
    .unwrap();
    assert_eq!(calls, 6, "mid-run mv race must not poison metadata cache");
    assert!(String::from_utf8(next_out).unwrap().contains("v6-fresh"));
}

#[cfg(unix)]
#[test]
fn metadata_cache_handles_quoted_toml_workspace_members_symlinked_manifest_and_dir_race() {
    use crate::metadata::cache::{load_or_run_cargo_metadata_with, MetadataCacheRequest};
    use std::os::unix::fs::symlink;
    use std::time::{Duration, SystemTime};

    let guard =
        crate::util::TempDirGuard::create_unique(&std::env::temp_dir(), "cargo-mires-meta-layout")
            .unwrap();
    let ws = guard.path();
    let crate_a = ws.join("crates").join("a");
    let crate_b = ws.join("crates").join("b");
    let real_manifest_dir = ws.join("shared_manifests");
    fs::create_dir_all(crate_a.join("src")).unwrap();
    fs::create_dir_all(&real_manifest_dir).unwrap();

    // Workspace manifest with:
    //  - multiline string decoy containing `[workspace]`
    //  - quoted `"members"` key and spaces around `=`
    let ws_toml = ws.join("Cargo.toml");
    fs::write(
        &ws_toml,
        concat!(
            "[package.metadata]\n",
            "note = \"\"\"\n",
            "[workspace]\n",
            "members = [\"decoy/*\"]\n",
            "\"\"\"\n",
            "\n",
            "[workspace]\n",
            "\"members\" = [\"crates/*\"]\n",
            "resolver = \"2\"\n",
        ),
    )
    .unwrap();

    // Symlinked package Cargo.toml whose logical parent `crates/a` holds `src/`.
    let real_a_toml = real_manifest_dir.join("a.toml");
    fs::write(
        &real_a_toml,
        "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let app_toml = crate_a.join("Cargo.toml");
    symlink(&real_a_toml, &app_toml).unwrap();
    fs::write(crate_a.join("src").join("lib.rs"), "pub fn a() {}\n").unwrap();

    let target_dir = ws.join("target");
    let make_json = |tag: &str| {
        serde_json::json!({
            "packages": [{
                "id": format!("a 0.1.0 ({tag})"),
                "name": "a",
                "version": "0.1.0",
                "edition": "2021",
                "manifest_path": app_toml,
                "targets": [{ "name": "a", "kind": ["lib"], "crate_types": ["lib"] }],
                "metadata": {}
            }],
            "workspace_members": [format!("a 0.1.0 ({tag})")],
            "workspace_default_members": [format!("a 0.1.0 ({tag})")],
            "target_directory": target_dir,
            "workspace_root": ws
        })
        .to_string()
        .into_bytes()
    };

    let no_env = std::collections::BTreeMap::new();
    let default_home = guard.path().join("cargo-home");
    let flags = vec!["--no-deps".to_owned()];
    let req = MetadataCacheRequest {
        manifest_path: Some(&app_toml),
        target_dir_override: None,
        flags: &flags,
        need_dep_graph: false,
        allow_create_target_dir: true,
    };

    let mut calls = 0usize;
    let future_now = SystemTime::now() + Duration::from_secs(10);
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        future_now,
        || {
            calls += 1;
            Ok(make_json("v1"))
        },
    )
    .unwrap();
    assert_eq!(calls, 1);

    // 1. Adding a new crate under `crates/*` (parsed from quoted `"members"` after multiline
    //    `[workspace]` decoy) MUST invalidate!
    fs::create_dir_all(crate_b.join("src")).unwrap();
    fs::write(
        crate_b.join("Cargo.toml"),
        "[package]\nname = \"b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(crate_b.join("src").join("lib.rs"), "pub fn b() {}\n").unwrap();
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        future_now + Duration::from_secs(5),
        || {
            calls += 1;
            Ok(make_json("v2-quoted-glob"))
        },
    )
    .unwrap();
    assert_eq!(
        calls, 2,
        "creating a new crate under quoted [workspace] \"members\" must invalidate cache"
    );

    // 2. Adding `crates/a/src/bin/extra.rs` next to the SYMLINKED `crates/a/Cargo.toml` MUST
    //    invalidate (logical parent, not `shared_manifests/`)!
    let bin_dir = crate_a.join("src").join("bin");
    fs::create_dir_all(&bin_dir).unwrap();
    fs::write(bin_dir.join("extra.rs"), "fn main() {}\n").unwrap();
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        future_now + Duration::from_secs(10),
        || {
            calls += 1;
            Ok(make_json("v3-symlink-bin"))
        },
    )
    .unwrap();
    assert_eq!(
        calls, 3,
        "adding src/bin/extra.rs under symlinked Cargo.toml logical parent must invalidate cache"
    );

    // 3. Mid-run creation of `src/bin/racy.rs` while `run_fn` executes MUST refuse to cache!
    let cache_dir = target_dir.join("mires-meta-cache");
    if cache_dir.is_dir() {
        for entry in fs::read_dir(&cache_dir).unwrap().flatten() {
            fs::remove_file(entry.path()).unwrap();
        }
    }
    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        future_now + Duration::from_secs(15),
        || {
            calls += 1;
            fs::write(bin_dir.join("racy.rs"), "fn main() {}\n").unwrap();
            Ok(make_json("v4-racy-dir"))
        },
    )
    .unwrap();
    assert_eq!(calls, 4);
    let next_out = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        future_now + Duration::from_secs(20),
        || {
            calls += 1;
            Ok(make_json("v5-fresh-after-dir-race"))
        },
    )
    .unwrap();
    assert_eq!(
        calls, 5,
        "mid-run creation of src/bin/racy.rs must refuse to persist stale metadata"
    );
    assert!(String::from_utf8(next_out)
        .unwrap()
        .contains("v5-fresh-after-dir-race"));
}

#[test]
fn metadata_cache_tracks_src_workspace_member_and_glob_edge_cases() {
    use crate::metadata::cache::{load_or_run_cargo_metadata_with, MetadataCacheRequest};
    use std::time::{Duration, SystemTime};

    // 1. Workspace member nested inside `src/` (`members = ["src/common"]`) must still track
    //    auto-target discovery in the root package's `src/bin/`.
    {
        let guard = crate::util::TempDirGuard::create_unique(
            &std::env::temp_dir(),
            "cargo-mires-meta-src-member",
        )
        .unwrap();
        let ws = guard.path();
        let common_dir = ws.join("src").join("common");
        fs::create_dir_all(ws.join("src").join("bin")).unwrap();
        fs::create_dir_all(common_dir.join("src")).unwrap();
        let ws_toml = ws.join("Cargo.toml");
        let common_toml = common_dir.join("Cargo.toml");
        fs::write(
            &ws_toml,
            "[package]\nname = \"alpha\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[workspace]\nresolver = \"2\"\nmembers = [\"src/common\"]\n",
        )
        .unwrap();
        fs::write(
            &common_toml,
            "[package]\nname = \"common\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(ws.join("src").join("lib.rs"), "pub fn a() {}\n").unwrap();
        fs::write(common_dir.join("src").join("lib.rs"), "pub fn c() {}\n").unwrap();

        let target_dir = ws.join("target");
        let make_json = |tag: &str| {
            serde_json::json!({
                "packages": [
                    {
                        "id": format!("alpha 0.1.0 ({tag})"),
                        "name": "alpha",
                        "version": "0.1.0",
                        "edition": "2021",
                        "manifest_path": ws_toml,
                        "targets": [{ "name": "alpha", "kind": ["lib"], "crate_types": ["lib"] }],
                        "metadata": {}
                    },
                    {
                        "id": format!("common 0.1.0 ({tag})"),
                        "name": "common",
                        "version": "0.1.0",
                        "edition": "2021",
                        "manifest_path": common_toml,
                        "targets": [{ "name": "common", "kind": ["lib"], "crate_types": ["lib"] }],
                        "metadata": {}
                    }
                ],
                "workspace_members": [format!("alpha 0.1.0 ({tag})"), format!("common 0.1.0 ({tag})")],
                "workspace_default_members": [format!("alpha 0.1.0 ({tag})")],
                "target_directory": target_dir,
                "workspace_root": ws
            })
            .to_string()
            .into_bytes()
        };

        let no_env = std::collections::BTreeMap::new();
        let default_home = guard.path().join("cargo-home");
        let flags = vec!["--no-deps".to_owned()];
        let req = MetadataCacheRequest {
            manifest_path: Some(&ws_toml),
            target_dir_override: None,
            flags: &flags,
            need_dep_graph: false,
            allow_create_target_dir: true,
        };
        let mut calls = 0usize;
        let t0 = SystemTime::now() + Duration::from_secs(10);
        let _ = load_or_run_cargo_metadata_with(
            &req,
            Some(ws),
            &no_env,
            Some(&default_home),
            t0,
            || {
                calls += 1;
                Ok(make_json("v1"))
            },
        )
        .unwrap();
        assert_eq!(calls, 1);

        // Creating `src/bin/extra.rs` MUST invalidate even though `src/common` is a workspace member!
        fs::write(
            ws.join("src").join("bin").join("extra.rs"),
            "fn main() {}\n",
        )
        .unwrap();
        let _ = load_or_run_cargo_metadata_with(
            &req,
            Some(ws),
            &no_env,
            Some(&default_home),
            t0 + Duration::from_secs(5),
            || {
                calls += 1;
                Ok(make_json("v2-extra-bin"))
            },
        )
        .unwrap();
        assert_eq!(
            calls, 2,
            "adding src/bin/extra.rs when src/common is a workspace member must invalidate cache"
        );
    }

    // 2. Glob edge cases: caret character class (`crates/[^ab]/sub`), recursive `**` over a plain
    //    `target/` directory without `CACHEDIR.TAG` (`crates/**/sub` -> `crates/target/b/sub`),
    //    and leading whitespace in member pattern (` crates/*/sub`).
    for (label, pattern, rootdir, pending) in [
        ("caret", "crates/[^ab]/sub", "crates", "b"),
        ("recursive-target", "crates/**/sub", "crates", "target/b"),
        ("leading-space", " crates/*/sub", " crates", "b"),
    ] {
        let guard = crate::util::TempDirGuard::create_unique(
            &std::env::temp_dir(),
            &format!("cargo-mires-meta-glob-{label}"),
        )
        .unwrap();
        let ws = guard.path();
        let alpha_dir = ws.join(rootdir).join("a").join("sub");
        let pending_dir = pending
            .split('/')
            .fold(ws.join(rootdir), |acc, seg| acc.join(seg));
        fs::create_dir_all(alpha_dir.join("src")).unwrap();
        fs::create_dir_all(&pending_dir).unwrap();

        let ws_toml = ws.join("Cargo.toml");
        let alpha_toml = alpha_dir.join("Cargo.toml");
        fs::write(
            &ws_toml,
            format!("[workspace]\nresolver = \"2\"\nmembers = [\"{pattern}\"]\n"),
        )
        .unwrap();
        fs::write(
            &alpha_toml,
            "[package]\nname = \"alpha\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(alpha_dir.join("src").join("lib.rs"), "pub fn a() {}\n").unwrap();

        let target_dir = ws.join("target");
        let make_json = |tag: &str| {
            serde_json::json!({
                "packages": [{
                    "id": format!("alpha 0.1.0 ({tag})"),
                    "name": "alpha",
                    "version": "0.1.0",
                    "edition": "2021",
                    "manifest_path": alpha_toml,
                    "targets": [{ "name": "alpha", "kind": ["lib"], "crate_types": ["lib"] }],
                    "metadata": {}
                }],
                "workspace_members": [format!("alpha 0.1.0 ({tag})")],
                "workspace_default_members": [format!("alpha 0.1.0 ({tag})")],
                "target_directory": target_dir,
                "workspace_root": ws
            })
            .to_string()
            .into_bytes()
        };

        let no_env = std::collections::BTreeMap::new();
        let default_home = guard.path().join("cargo-home");
        let flags = vec!["--no-deps".to_owned()];
        let req = MetadataCacheRequest {
            manifest_path: Some(&ws_toml),
            target_dir_override: None,
            flags: &flags,
            need_dep_graph: false,
            allow_create_target_dir: true,
        };
        let mut calls = 0usize;
        let t0 = SystemTime::now() + Duration::from_secs(10);
        let _ = load_or_run_cargo_metadata_with(
            &req,
            Some(ws),
            &no_env,
            Some(&default_home),
            t0,
            || {
                calls += 1;
                Ok(make_json("v1"))
            },
        )
        .unwrap();
        assert_eq!(calls, 1, "{label}: initial populate");

        let beta_dir = pending_dir.join("sub");
        fs::create_dir_all(beta_dir.join("src")).unwrap();
        fs::write(
            beta_dir.join("Cargo.toml"),
            "[package]\nname = \"beta\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(beta_dir.join("src").join("lib.rs"), "pub fn b() {}\n").unwrap();

        let _ = load_or_run_cargo_metadata_with(
            &req,
            Some(ws),
            &no_env,
            Some(&default_home),
            t0 + Duration::from_secs(5),
            || {
                calls += 1;
                Ok(make_json("v2-beta"))
            },
        )
        .unwrap();
        assert_eq!(
            calls, 2,
            "{label}: adding new workspace member matching `{pattern}` must invalidate cache"
        );
    }
}

#[test]
fn metadata_cache_invalidates_nested_target_dir_with_cachedir_tag() {
    use super::cache::{load_or_run_cargo_metadata_with, MetadataCacheRequest};
    use std::time::{Duration, SystemTime};

    let guard = crate::util::TempDirGuard::create_unique(
        &std::env::temp_dir(),
        "cargo-mires-meta-nested-target-cachedir-tag",
    )
    .unwrap();
    let ws = guard.path();
    let ws_toml = ws.join("Cargo.toml");
    fs::write(
        &ws_toml,
        "[workspace]\nresolver = \"2\"\nmembers = [\"packages/**/component\"]\n",
    )
    .unwrap();
    let a_dir = ws.join("packages").join("a").join("component");
    let a_toml = a_dir.join("Cargo.toml");
    fs::create_dir_all(a_dir.join("src")).unwrap();
    fs::write(
        &a_toml,
        "[package]\nname = \"alpha\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(a_dir.join("src").join("lib.rs"), "pub fn a() {}\n").unwrap();

    // A nested `packages/target` directory containing `CACHEDIR.TAG` is NOT the workspace root's
    // Cargo target directory; Cargo's `**` glob still discovers workspace members inside it.
    let nested_target = ws.join("packages").join("target");
    let pending_parent = nested_target.join("cache").join("work");
    fs::create_dir_all(&pending_parent).unwrap();
    fs::write(
        nested_target.join("CACHEDIR.TAG"),
        "Signature: 8a477f597d28d172789f06886806bc55\n",
    )
    .unwrap();

    let target_dir = ws.join("target");
    let make_json = |tag: &str| {
        serde_json::json!({
            "packages": [{
                "id": format!("alpha 0.1.0 ({tag})"),
                "name": "alpha",
                "version": "0.1.0",
                "edition": "2021",
                "manifest_path": a_toml,
                "targets": [{ "name": "alpha", "kind": ["lib"], "crate_types": ["lib"] }],
                "metadata": {}
            }],
            "workspace_members": [format!("alpha 0.1.0 ({tag})")],
            "workspace_default_members": [format!("alpha 0.1.0 ({tag})")],
            "target_directory": target_dir,
            "workspace_root": ws
        })
        .to_string()
        .into_bytes()
    };

    let no_env = std::collections::BTreeMap::new();
    let default_home = guard.path().join("cargo-home");
    let flags = vec!["--no-deps".to_owned()];
    let req = MetadataCacheRequest {
        manifest_path: Some(&ws_toml),
        target_dir_override: None,
        flags: &flags,
        need_dep_graph: false,
        allow_create_target_dir: true,
    };
    let mut calls = 0usize;
    let t0 = SystemTime::now() + Duration::from_secs(10);
    let _ =
        load_or_run_cargo_metadata_with(&req, Some(ws), &no_env, Some(&default_home), t0, || {
            calls += 1;
            Ok(make_json("v1"))
        })
        .unwrap();
    assert_eq!(calls, 1);

    let beta_dir = pending_parent.join("component");
    fs::create_dir_all(beta_dir.join("src")).unwrap();
    fs::write(
        beta_dir.join("Cargo.toml"),
        "[package]\nname = \"beta\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(beta_dir.join("src").join("lib.rs"), "pub fn b() {}\n").unwrap();

    let _ = load_or_run_cargo_metadata_with(
        &req,
        Some(ws),
        &no_env,
        Some(&default_home),
        t0 + Duration::from_secs(5),
        || {
            calls += 1;
            Ok(make_json("v2-beta"))
        },
    )
    .unwrap();
    assert_eq!(
        calls, 2,
        "adding a workspace member under `packages/target/` with CACHEDIR.TAG must invalidate cache"
    );
}
