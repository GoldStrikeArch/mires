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
