use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use mires_config::{
    Artifact, ArtifactManifest, BuildJsonOutput, EnvKnob, JsonChunkInfo, Sha256Hex, IPC_JSON_SCHEMA,
};

use crate::cli::{CfgSpec, MessageFormat, OutputFormat, PanicMode, Profile, RuntimeDelivery};
use crate::metadata::{
    self, BuildMode, ChunkPlan, PackageContext, ResolvedBuildConfig, SelectedTarget,
};
use crate::sysroot::{self, ToolchainInfo};
use crate::util::target_rustflags_env_name;

use super::compile::extract_artifact_from_cargo_messages;
use super::fingerprint::{
    compute_build_fp, compute_link_fp, default_cargo_incremental, default_getrandom_backend_cfg,
    resolve_codegen_units_with_override, resolve_default_cache_dir, DEFAULT_DEV_CODEGEN_UNITS,
    DEFAULT_RELEASE_CODEGEN_UNITS,
};
use super::manifest::{
    extract_external_imports, extract_published_chunks, locate_raw_artifact, merge_dep_files,
    publish_parts_dir,
};
use super::plan::{build_emit_args, build_link_args};
use super::publish::{external_shim_relative_path, publish_artifacts};
use super::source_map::{rewrite_source_map_for_publish, rewrite_source_mapping_url};
use super::*;
use crate::cli::DiscoverChunks;
use crate::metadata::ReleaseProfile;
use mires_config::{ArtifactKind, ChunkSpec, Entry, EntryKind, ARTIFACT_SCHEMA};

fn zero_sha() -> Sha256Hex {
    Sha256Hex::parse(&"0".repeat(64)).unwrap()
}

fn test_artifact(kind: ArtifactKind, bytes: u64, sha256: Sha256Hex) -> Artifact {
    Artifact {
        kind,
        bytes,
        sha256,
        imports: BTreeMap::new(),
        source_map: None,
        declarations: None,
        items: BTreeSet::new(),
        exports: BTreeSet::new(),
        runtime: None,
    }
}

fn test_entry(kind: EntryKind, program: &str) -> Entry {
    Entry {
        kind,
        program: program.to_owned(),
        roots: BTreeMap::new(),
    }
}

fn test_manifest(
    entries: BTreeMap<String, Entry>,
    artifacts: BTreeMap<String, Artifact>,
) -> ArtifactManifest {
    ArtifactManifest {
        schema: ARTIFACT_SCHEMA,
        object_format: 1,
        jir_schema: 1,
        semantic_policy: "default".to_owned(),
        syntax_ceiling: "latest".to_owned(),
        entries,
        artifacts,
        react: None,
    }
}

#[test]
fn rewrites_trailing_source_mapping_url_preserving_body_and_newline() {
    let js = "\
const msg = \"//# sourceMappingURL=literal_in_string.map\";
export function add(a, b) { return a + b; }
//# sourceMappingURL=my_crate.wasm.map
";
    let rewritten = rewrite_source_mapping_url(js, "my_crate.mjs.map");
    assert!(rewritten.contains("literal_in_string.map"));
    assert!(rewritten.ends_with("//# sourceMappingURL=my_crate.mjs.map\n"));
    assert!(!rewritten.contains("my_crate.wasm.map"));
}

#[test]
fn rewrites_source_mapping_url_without_trailing_newline_and_leaves_absent_comment_alone() {
    let no_nl = "export const x = 1;\n//# sourceMappingURL=app-1234.wasm.map";
    assert_eq!(
        rewrite_source_mapping_url(no_nl, "app.mjs.map"),
        "export const x = 1;\n//# sourceMappingURL=app.mjs.map"
    );

    let no_comment = "export const x = 1;\n";
    assert_eq!(
        rewrite_source_mapping_url(no_comment, "app.mjs.map"),
        no_comment
    );
}

#[test]
fn rewrites_file_field_inside_source_map_json() {
    let raw = r#"{"version":3,"file":"my_crate.wasm","sources":["src/lib.rs","/Users/dev/.cargo/registry/src/index/foo/src/lib.rs","C:\\Users\\dev\\.cargo\\registry\\src\\index\\bar\\src\\lib.rs"],"sourcesContent":["fn a() {}"],"mappings":"AAAA"}"#;
    let ws = PathBuf::from("ws");
    let out_dir = ws.join("target").join("mires");
    let updated = rewrite_source_map_for_publish(raw, "my_crate.mjs", &out_dir, &ws, true).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&updated).unwrap();
    assert_eq!(parsed["version"], 3);
    assert_eq!(parsed["file"], "my_crate.mjs");
    assert_eq!(
        parsed["sources"],
        serde_json::json!([
            "../../src/lib.rs",
            "cargo://foo/src/lib.rs",
            "cargo://bar/src/lib.rs"
        ])
    );
    assert!(parsed.get("sourcesContent").is_none());
    assert_eq!(parsed["mappings"], "AAAA");
}

#[test]
fn extracts_cdylib_and_bin_artifacts_from_cargo_json_messages() {
    let stream = concat!(
        "{\"reason\":\"compiler-artifact\",\"package_id\":\"dep 0.1.0\",\"target\":{\"name\":\"dep\",\"kind\":[\"rlib\"]},\"filenames\":[\"/t/deps/libdep.rlib\"],\"executable\":null}\n",
        "{\"reason\":\"compiler-artifact\",\"package_id\":\"app 0.1.0\",\"target\":{\"name\":\"app\",\"kind\":[\"cdylib\"]},\"filenames\":[\"/t/mires32-unwind/release/app.wasm\"],\"executable\":null}\n",
        "{\"reason\":\"build-finished\",\"success\":true}\n"
    );

    let found = extract_artifact_from_cargo_messages(
        stream,
        "app 0.1.0",
        &SelectedTarget::Lib {
            name: "app".to_owned(),
        },
    );
    assert_eq!(
        found,
        Some(PathBuf::from("/t/mires32-unwind/release/app.wasm"))
    );

    let bin_stream = "{\"reason\":\"compiler-artifact\",\"package_id\":\"cli 0.1.0\",\"target\":{\"name\":\"my-cli\",\"kind\":[\"bin\"]},\"filenames\":[\"/t/my-cli.wasm\"],\"executable\":\"/t/my-cli.wasm\"}\n";
    let bin_found = extract_artifact_from_cargo_messages(
        bin_stream,
        "cli 0.1.0",
        &SelectedTarget::Bin {
            name: "my-cli".to_owned(),
        },
    );
    assert_eq!(bin_found, Some(PathBuf::from("/t/my-cli.wasm")));
}

#[test]
fn computes_cargo_target_rustflags_env_var_name() {
    assert_eq!(
        target_rustflags_env_name("mires32-unwind"),
        "CARGO_TARGET_MIRES32_UNWIND_RUSTFLAGS"
    );
    assert_eq!(
        target_rustflags_env_name("wasm32-unknown-unknown"),
        "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS"
    );
}

#[test]
fn locates_hyphenated_binary_raw_artifact_in_deps_on_cached_builds() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let root = env::temp_dir().join(format!("cargo-mires-raw-{}-{nanos}", std::process::id()));
    let deps = root.join("deps");
    fs::create_dir_all(&deps).unwrap();

    let body = b"export function main() {}\n";
    let uplifted = root.join("my-app.wasm");
    let bare_dep = deps.join("my_app-deadbeef");
    let wasm_dep = deps.join("my_app-deadbeef.wasm");
    fs::write(&uplifted, body).unwrap();
    fs::write(&bare_dep, body).unwrap();
    fs::write(deps.join("my_app-deadbeef.map"), "{}").unwrap();
    fs::write(&wasm_dep, body).unwrap();

    let located = locate_raw_artifact(&uplifted, None, body);
    assert_eq!(located, bare_dep);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn locates_raw_artifact_in_cargo_build_unit_out_dir_on_cached_builds() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let root = env::temp_dir().join(format!(
        "cargo-mires-raw-build-dir-{}-{nanos}",
        std::process::id()
    ));
    let stale_out = root
        .join("build")
        .join("my-app")
        .join("1111111111111111")
        .join("out");
    let active_out = root
        .join("build")
        .join("my-app")
        .join("2222222222222222")
        .join("out");
    fs::create_dir_all(&stale_out).unwrap();
    fs::create_dir_all(&active_out).unwrap();

    let body = b"export function main() { return 2; }\n";
    let stale_body = b"export function main() { return 1; }\n";
    let uplifted = root.join("my-app.wasm");
    let stale_raw = stale_out.join("my_app");
    let active_raw = active_out.join("my_app");
    let active_wasm = active_out.join("my_app.wasm");

    fs::write(&uplifted, body).unwrap();
    fs::write(&stale_raw, stale_body).unwrap();
    fs::write(stale_out.join("my_app.map"), "{}").unwrap();
    fs::write(&active_raw, body).unwrap();
    fs::write(active_out.join("my_app.map"), "{}").unwrap();
    fs::write(&active_wasm, body).unwrap();

    let located = locate_raw_artifact(&uplifted, None, body);
    assert_eq!(located, active_raw);

    let _ = fs::remove_dir_all(&root);
}

fn sample_context(out_dir: PathBuf) -> PackageContext {
    PackageContext {
        workspace_root: PathBuf::from("/ws"),
        target_directory: PathBuf::from("/ws/target"),
        package: metadata::PackageInfo {
            id: "demo 0.1.0".to_owned(),
            name: "demo".to_owned(),
            version: "0.1.0".to_owned(),
            description: None,
            license: None,
            repository: None,
            homepage: None,
            keywords: Vec::new(),
            readme: None,
            edition: "2021".to_owned(),
            manifest_path: PathBuf::from("/ws/demo/Cargo.toml"),
            manifest_dir: PathBuf::from("/ws/demo"),
            has_build_script: false,
        },
        target: SelectedTarget::Lib {
            name: "demo".to_owned(),
        },
        config: ResolvedBuildConfig {
            mode: BuildMode::Dev {
                cargo_release: false,
                dev_esm: false,
            },
            ecma_target: crate::cli::EcmaTarget::Latest,
            format: OutputFormat::Esm,
            runtime: RuntimeDelivery::Inline,
            dts: true,
            source_map: true,
            boundary_checks: true,
            use_client: crate::cli::UseClientMode::Off,
            npm: None,
            panic: PanicMode::Unwind,
            panic_fmt: crate::cli::PanicFmt::Full,
            out_dir,
            chunks: ChunkPlan::Enabled {
                chunks: Vec::new(),
                discover: DiscoverChunks::Auto,
                shared_chunk: None,
            },
            cfgs: Vec::new(),
            reexport: Vec::new(),
            message_format: MessageFormat::Human,
        },
        js_dir: None,
        dep_files: Vec::new(),
        workspace_package_dirs: Vec::new(),
    }
}

#[test]
fn build_link_args_emits_discover_chunks_roles_shared_and_shim_module() {
    let mut ctx = sample_context(PathBuf::from("/ws/dist"));
    ctx.config.runtime = RuntimeDelivery::External {
        shim_module: "custom-runtime".to_owned(),
    };
    ctx.config.chunks = ChunkPlan::Enabled {
        chunks: vec![
            ChunkSpec {
                name: "app".to_owned(),
                entry: "boot".to_owned(),
            },
            ChunkSpec {
                name: "counter".to_owned(),
                entry: "mount_counter".to_owned(),
            },
        ],
        discover: DiscoverChunks::On,
        shared_chunk: Some("common".to_owned()),
    };

    let args = build_link_args(&ctx);
    assert!(args.contains(&"js-discover-chunks=on".to_owned()));
    assert!(args.contains(&"js-shim-module=custom-runtime".to_owned()));
    assert!(args.contains(&"js-chunk=app:boot".to_owned()));
    assert!(args.contains(&"js-chunk=counter:mount_counter".to_owned()));
    assert!(args.contains(&"js-chunk-shared=common".to_owned()));

    ctx.config.chunks = ChunkPlan::Disabled;
    let disabled_args = build_link_args(&ctx);
    assert!(disabled_args.contains(&"js-discover-chunks=off".to_owned()));
    assert!(!disabled_args.iter().any(|a| a.starts_with("js-chunk=")));
    assert!(!disabled_args
        .iter()
        .any(|a| a.starts_with("js-chunk-shared=")));
}

#[test]
fn build_link_args_emits_debug_names_only_on_release_builds() {
    let mut ctx = sample_context(PathBuf::from("/ws/dist"));
    ctx.config.mode = BuildMode::resolve(Profile::Dev, false, false, true);
    assert!(!build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));

    ctx.config.mode = BuildMode::Release {
        profile: ReleaseProfile::Speed,
        debug_names: false,
    };
    assert!(!build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));

    ctx.config.mode = BuildMode::Release {
        profile: ReleaseProfile::Speed,
        debug_names: true,
    };
    assert!(build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));

    ctx.config.mode = BuildMode::Release {
        profile: ReleaseProfile::Size,
        debug_names: true,
    };
    assert!(build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));

    ctx.config.mode = BuildMode::Release {
        profile: ReleaseProfile::Fast,
        debug_names: true,
    };
    assert!(build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));

    ctx.config.mode = BuildMode::Release {
        profile: ReleaseProfile::Fast,
        debug_names: false,
    };
    assert!(!build_link_args(&ctx).contains(&"js-minify=locals".to_owned()));
}

#[test]
fn build_link_args_emits_boundary_checks_by_config_and_reexport_crates() {
    let mut ctx = sample_context(PathBuf::from("/ws/dist"));
    ctx.config.mode = BuildMode::Dev {
        cargo_release: false,
        dev_esm: false,
    };
    ctx.config.reexport = vec!["shared_models".to_owned(), "ui_kit".to_owned()];

    let dev_args = build_link_args(&ctx);
    assert!(dev_args.contains(&"js-boundary-checks=on".to_owned()));
    assert!(!dev_args.contains(&"js-boundary-checks=off".to_owned()));
    assert!(dev_args.contains(&"js-reexport-crate=shared_models".to_owned()));
    assert!(dev_args.contains(&"js-reexport-crate=ui_kit".to_owned()));

    // Defaults to `on` in release profiles as well unless explicitly disabled.
    for profile in [
        ReleaseProfile::Fast,
        ReleaseProfile::Speed,
        ReleaseProfile::Size,
    ] {
        ctx.config.mode = BuildMode::Release {
            profile,
            debug_names: false,
        };
        let rel_args = build_link_args(&ctx);
        assert!(
            rel_args.contains(&"js-boundary-checks=on".to_owned()),
            "{:?}",
            profile
        );
        assert!(
            !rel_args.contains(&"js-boundary-checks=off".to_owned()),
            "{:?}",
            profile
        );
    }

    ctx.config.boundary_checks = false;
    let disabled_args = build_link_args(&ctx);
    assert!(disabled_args.contains(&"js-boundary-checks=off".to_owned()));
    assert!(!disabled_args.contains(&"js-boundary-checks=on".to_owned()));
}

#[test]
fn target_rustflags_includes_custom_cfgs_and_check_cfgs() {
    let flags = build_target_rustflags(
        Some("-C opt-level=2"),
        Some("deadbeef"),
        &[
            CfgSpec::parse("web_client").unwrap(),
            CfgSpec::parse("mode=\"csr\"").unwrap(),
        ],
    );
    assert!(flags.starts_with("-C opt-level=2 "));
    assert!(flags.contains("--cfg mires --check-cfg=cfg(mires)"));
    assert!(flags.contains("--cfg mires_build_fp=\"deadbeef\""));
    assert!(flags.contains("--cfg web_client --check-cfg=cfg(web_client)"));
    assert!(flags.contains("--cfg mode=\"csr\" --check-cfg=cfg(mode,values(any()))"));
}

#[test]
fn getrandom_backend_default_injection_and_opt_outs() {
    // Default injects `getrandom_backend="custom"`.
    let default_cfgs = effective_cfgs(&[], None, None);
    assert_eq!(default_cfgs, vec![default_getrandom_backend_cfg()]);
    let default_flags = build_target_rustflags(None, None, &default_cfgs);
    assert!(default_flags.contains("--cfg getrandom_backend=\"custom\""));
    assert!(default_flags.contains("--check-cfg=cfg(getrandom_backend,values(any()))"));

    // Opt-out via CLI / metadata `--cfg getrandom_backend="unsupported"`.
    let unsupported = CfgSpec::parse("getrandom_backend=\"unsupported\"").unwrap();
    let cli_opt_out = effective_cfgs(std::slice::from_ref(&unsupported), None, None);
    assert_eq!(cli_opt_out, vec![unsupported]);
    assert!(!cli_opt_out.contains(&default_getrandom_backend_cfg()));

    // Opt-out via global `RUSTFLAGS` (various quote and `=` forms).
    let client_cfg = CfgSpec::parse("client").unwrap();
    for rustflags in [
        "--cfg getrandom_backend=\"unsupported\"",
        "--cfg=getrandom_backend=\"wasm_js\"",
        "--cfg 'getrandom_backend=\"unsupported\"'",
        "-C opt-level=2 --cfg \"getrandom_backend=\\\"custom\\\"\"",
    ] {
        let cfgs = effective_cfgs(std::slice::from_ref(&client_cfg), None, Some(rustflags));
        assert_eq!(cfgs, vec![client_cfg.clone()], "RUSTFLAGS={rustflags}");
    }

    // Opt-out via `CARGO_TARGET_*_RUSTFLAGS`.
    let target_opt_out = effective_cfgs(&[], Some("--cfg getrandom_backend=\"unsupported\""), None);
    assert!(target_opt_out.is_empty());

    // `--check-cfg=cfg(getrandom_backend,values(any()))` alone is NOT an opt-out.
    let check_only = effective_cfgs(
        &[],
        None,
        Some("--check-cfg=cfg(getrandom_backend,values(any()))"),
    );
    assert_eq!(check_only, vec![default_getrandom_backend_cfg()]);
}

#[test]
fn bare_external_shim_specifier_skips_local_shim_emission() {
    let mut ctx = sample_context(PathBuf::from("/ws/dist"));
    ctx.config.runtime = RuntimeDelivery::External {
        shim_module: "./runtime.mjs".to_owned(),
    };
    assert_eq!(
        external_shim_relative_path(&ctx.config).as_deref(),
        Some("runtime.mjs")
    );

    ctx.config.runtime = RuntimeDelivery::External {
        shim_module: "host-dom".to_owned(),
    };
    assert_eq!(external_shim_relative_path(&ctx.config), None);

    ctx.config.runtime = RuntimeDelivery::External {
        shim_module: "solid-js/web".to_owned(),
    };
    assert_eq!(external_shim_relative_path(&ctx.config), None);
}

#[test]
fn external_shim_relative_path_validates_local_specifiers() {
    let mut ctx = sample_context(PathBuf::from("/ws/dist"));

    for (specifier, expected) in [
        ("./shim.mjs", Some("shim.mjs")),
        ("./sub/shim.mjs", Some("sub/shim.mjs")),
        ("./../escape.js", None),
        ("./sub/../escape.js", None),
        (r"./a\b.js", None),
        ("./", None),
        ("./.", None),
        ("././shim.mjs", None),
        ("./sub/./shim.mjs", None),
        (".//abs.js", None),
        ("./sub/", None),
    ] {
        ctx.config.runtime = RuntimeDelivery::External {
            shim_module: specifier.to_owned(),
        };
        assert_eq!(
            external_shim_relative_path(&ctx.config).as_deref(),
            expected,
            "specifier `{specifier}`"
        );
    }
}

#[test]
fn publishes_auto_discovered_chunks_and_manifest_with_bare_external_shim() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let root = env::temp_dir().join(format!(
        "cargo-mires-publish-auto-{}-{nanos}",
        std::process::id()
    ));
    let deps = root.join("deps");
    let out_dir = root.join("dist");
    fs::create_dir_all(&deps).unwrap();

    let primary_js = b"export function main() {}\n//# sourceMappingURL=demo-1234.map\n";
    let raw_artifact = deps.join("demo-1234");
    let uplifted = root.join("demo.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();
    fs::write(
        deps.join("demo-1234.map"),
        r#"{"version":3,"file":"demo-1234","sources":[],"mappings":""}"#,
    )
    .unwrap();
    fs::write(
        deps.join("demo-1234.d.ts"),
        "export function main(): void;\n",
    )
    .unwrap();

    let island_bytes = b"export function __island_counter() {}\n";
    let shared_bytes = b"export const SHARED = 1;\n";
    fs::write(deps.join("counter.js"), island_bytes).unwrap();
    fs::write(deps.join("counter.js.map"), r#"{"version":3}"#).unwrap();
    fs::write(
        deps.join("counter.d.ts"),
        "export function __island_counter(): void;\n",
    )
    .unwrap();
    fs::write(deps.join("shared.js"), shared_bytes).unwrap();

    let island_sha = mires_config::sha256_bytes(island_bytes);
    let shared_sha = mires_config::sha256_bytes(shared_bytes);
    let mut counter_artifact = test_artifact(
        ArtifactKind::Program,
        island_bytes.len() as u64,
        island_sha.clone(),
    );
    counter_artifact.source_map = Some("counter.js.map".to_owned());
    counter_artifact.declarations = Some("counter.d.ts".to_owned());
    let manifest = test_manifest(
        BTreeMap::from([
            ("demo".to_owned(), test_entry(EntryKind::Entry, "demo-1234")),
            (
                "counter".to_owned(),
                test_entry(EntryKind::Entry, "counter.js"),
            ),
            (
                "shared".to_owned(),
                test_entry(EntryKind::Shared, "shared.js"),
            ),
        ]),
        BTreeMap::from([
            (
                "demo-1234".to_owned(),
                test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha()),
            ),
            (
                "demo-1234.map".to_owned(),
                test_artifact(ArtifactKind::SourceMap, 10, zero_sha()),
            ),
            (
                "demo-1234.d.ts".to_owned(),
                test_artifact(ArtifactKind::Declarations, 10, zero_sha()),
            ),
            ("counter.js".to_owned(), counter_artifact),
            (
                "counter.js.map".to_owned(),
                test_artifact(ArtifactKind::SourceMap, 13, zero_sha()),
            ),
            (
                "counter.d.ts".to_owned(),
                test_artifact(ArtifactKind::Declarations, 41, zero_sha()),
            ),
            (
                "shared.js".to_owned(),
                test_artifact(
                    ArtifactKind::Program,
                    shared_bytes.len() as u64,
                    shared_sha.clone(),
                ),
            ),
        ]),
    );
    fs::write(
        deps.join("demo-1234.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    // No explicit chunks configured; runtime is External with bare specifier (`host-dom`).
    let mut ctx = sample_context(out_dir.clone());
    ctx.config.runtime = RuntimeDelivery::External {
        shim_module: "host-dom".to_owned(),
    };
    let toolchain = ToolchainInfo {
        channel: "nightly".to_owned(),
        dylib_path: PathBuf::new(),
        dylib_sha256: Sha256Hex::parse(&"0".repeat(64)).unwrap(),
        mires_link_path: PathBuf::from("/nonexistent/mires-link"),
        mires_link_sha256: Sha256Hex::parse(&"0".repeat(64)).unwrap(),
        sysroot_dir: PathBuf::new(),
        target: sysroot::TargetSpec::Builtin {
            name: "mires32-unwind".to_owned(),
        },
    };

    let published = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
    assert_eq!(published.program, out_dir.join("demo.mjs"));
    assert_eq!(published.source_map, Some(out_dir.join("demo.mjs.map")));
    assert_eq!(published.dts, Some(out_dir.join("demo.d.mts")));
    assert_eq!(published.runtime_file, None);
    let pub_manifest = published.manifest.as_ref().expect("published manifest");
    assert_eq!(
        pub_manifest.manifest_path,
        out_dir.join("demo.artifacts.json")
    );
    assert!(out_dir.join("demo.artifacts.json").is_file());
    assert!(out_dir.join("counter.js").is_file());
    assert!(out_dir.join("counter.js.map").is_file());
    assert!(out_dir.join("counter.d.ts").is_file());
    assert!(out_dir.join("shared.js").is_file());

    assert_eq!(
        pub_manifest.chunks,
        vec![
            JsonChunkInfo {
                name: "counter".to_owned(),
                kind: EntryKind::Entry,
                path: out_dir.join("counter.js"),
                source_map: Some(out_dir.join("counter.js.map")),
                dts: Some(out_dir.join("counter.d.ts")),
                sha256: island_sha,
                bytes: island_bytes.len() as u64,
            },
            JsonChunkInfo {
                name: "shared".to_owned(),
                kind: EntryKind::Shared,
                path: out_dir.join("shared.js"),
                source_map: None,
                dts: None,
                sha256: shared_sha,
                bytes: shared_bytes.len() as u64,
            },
        ]
    );

    let _ = fs::remove_dir_all(&root);
}

fn sample_toolchain(dylib_tag: &str, mires_link_tag: &str) -> ToolchainInfo {
    ToolchainInfo {
        channel: "nightly".to_owned(),
        dylib_path: PathBuf::from("/mires/target/release/librustc_codegen_mires.dylib"),
        dylib_sha256: mires_config::sha256_bytes(dylib_tag.as_bytes()),
        mires_link_path: PathBuf::from("/mires/target/release/mires-link"),
        mires_link_sha256: mires_config::sha256_bytes(mires_link_tag.as_bytes()),
        sysroot_dir: PathBuf::from("/mires/build/sysroots/abc"),
        target: sysroot::TargetSpec::Json {
            spec_path: PathBuf::from("/mires/targets/mires32-unwind.json"),
            name: "mires32-unwind".to_owned(),
        },
    }
}

#[test]
fn link_fp_invalidates_on_mires_link_hash_without_changing_build_fp() {
    let tc1 = sample_toolchain("dylib-hash-1", "mires-link-hash-1");
    let tc2 = sample_toolchain("dylib-hash-1", "mires-link-hash-2");
    let emit_args = vec!["js-profile=dev".to_owned()];
    let link_args = vec![
        "js-modules=esm".to_owned(),
        "js-runtime=external".to_owned(),
        "js-shim-module=./shim.mjs".to_owned(),
    ];
    let cfgs = vec![CfgSpec::parse("client").unwrap()];

    let build1 = compute_build_fp(
        &tc1,
        PanicMode::Unwind,
        &emit_args,
        &cfgs,
        DEFAULT_DEV_CODEGEN_UNITS,
    );
    let build2 = compute_build_fp(
        &tc2,
        PanicMode::Unwind,
        &emit_args,
        &cfgs,
        DEFAULT_DEV_CODEGEN_UNITS,
    );
    assert_eq!(
        build1, build2,
        "changing only mires-link must preserve build_fp so Cargo keeps dep rlibs cached"
    );

    let link1 = compute_link_fp(&tc1, &link_args, &[]);
    let link2 = compute_link_fp(&tc2, &link_args, &[]);
    assert_ne!(
        link1, link2,
        "changing mires-link (or embedded runtime/shim.js) must invalidate link_fp"
    );
}

#[test]
fn link_fp_invalidates_on_link_env_overrides_without_changing_build_fp() {
    let tc = sample_toolchain("dylib-hash-1", "mires-link-hash-1");
    let emit_args = vec!["js-profile=release-speed".to_owned()];
    let link_args = vec!["js-modules=esm".to_owned(), "js-runtime=inline".to_owned()];

    let base_build = compute_build_fp(
        &tc,
        PanicMode::Unwind,
        &emit_args,
        &[],
        DEFAULT_RELEASE_CODEGEN_UNITS,
    );
    let base_link = compute_link_fp(&tc, &link_args, &[]);

    let fat_str_env = vec![("MIRES_STR_PROVENANCE".to_owned(), "fat".to_owned())];
    let off_str_env = vec![("MIRES_STR_PROVENANCE".to_owned(), "off".to_owned())];
    let witness_env = vec![("MIRES_WITNESS_CHECK".to_owned(), "1".to_owned())];
    let passes_env = vec![("MIRES_JIR_PASSES".to_owned(), "constprop,dce".to_owned())];
    let disable_loop_env = vec![("MIRES_DISABLE_PASSES".to_owned(), "loop_opt".to_owned())];
    let disable_fn_env = vec![("MIRES_DISABLE_PASSES".to_owned(), "fn_opt".to_owned())];

    let fp_vars: Vec<&'static str> = EnvKnob::ALL
        .iter()
        .filter(|k| k.affects_link_fingerprint())
        .map(|k| k.name())
        .collect();
    for required in [
        "MIRES_DISABLE_PASSES",
        "MIRES_THIN_LTO",
        "MIRES_WORLD2_RAW",
        "MIRES_UTF16_STR",
        "MIRES_HOST_STR",
        "MIRES_FAST_DEV",
        "MIRES_NATIVE_VEC",
        "MIRES_NATIVE_STRING",
        "MIRES_UNBOXED_BOX",
        "MIRES_BISECT",
        "MIRES_EMI_SEED",
        "MIRES_DISABLE_RC_CELL",
        "MIRES_DYNAMIC_WITNESS",
        "MIRES_FAT_STR_REGION",
        "MIRES_WITNESS_STRICT",
        "MIRES_ASSERT_ZERO_WITNESS_FAILURES",
    ] {
        assert!(
            fp_vars.contains(&required),
            "{required} must be tracked in EnvKnob link-fingerprint vars"
        );
    }

    let fat_link = compute_link_fp(&tc, &link_args, &fat_str_env);
    let off_link = compute_link_fp(&tc, &link_args, &off_str_env);
    let witness_link = compute_link_fp(&tc, &link_args, &witness_env);
    let passes_link = compute_link_fp(&tc, &link_args, &passes_env);
    let disable_loop_link = compute_link_fp(&tc, &link_args, &disable_loop_env);
    let disable_fn_link = compute_link_fp(&tc, &link_args, &disable_fn_env);

    assert_ne!(base_link, fat_link);
    assert_ne!(base_link, off_link);
    assert_ne!(fat_link, off_link);
    assert_ne!(base_link, witness_link);
    assert_ne!(base_link, passes_link);
    assert_ne!(base_link, disable_loop_link);
    assert_ne!(base_link, disable_fn_link);
    assert_ne!(disable_loop_link, disable_fn_link);
    assert_eq!(
        base_build,
        compute_build_fp(
            &tc,
            PanicMode::Unwind,
            &emit_args,
            &[],
            DEFAULT_RELEASE_CODEGEN_UNITS,
        )
    );
}

#[test]
fn build_fp_invalidates_on_dylib_sysroot_panic_emit_cfgs_and_codegen_units() {
    let tc = sample_toolchain("dylib-1", "mires-link-1");
    let emit = vec!["js-profile=dev".to_owned()];
    let base = compute_build_fp(&tc, PanicMode::Unwind, &emit, &[], 16);

    let tc_dylib = sample_toolchain("dylib-2", "mires-link-1");
    assert_ne!(
        base,
        compute_build_fp(&tc_dylib, PanicMode::Unwind, &emit, &[], 16)
    );

    let mut tc_sysroot = tc.clone();
    tc_sysroot.sysroot_dir = PathBuf::from("/mires/build/sysroots/xyz");
    assert_ne!(
        base,
        compute_build_fp(&tc_sysroot, PanicMode::Unwind, &emit, &[], 16)
    );

    assert_ne!(
        base,
        compute_build_fp(&tc, PanicMode::Abort, &emit, &[], 16)
    );
    assert_ne!(
        base,
        compute_build_fp(
            &tc,
            PanicMode::Unwind,
            &["js-profile=release-speed".to_owned()],
            &[],
            16,
        )
    );
    assert_ne!(
        base,
        compute_build_fp(
            &tc,
            PanicMode::Unwind,
            &emit,
            &[CfgSpec::parse("custom_cfg").unwrap()],
            16,
        )
    );
    assert_ne!(
        base,
        compute_build_fp(&tc, PanicMode::Unwind, &emit, &[], 1)
    );
    assert_ne!(
        base,
        compute_build_fp(&tc, PanicMode::Unwind, &emit, &[], 8)
    );
}

#[test]
fn codegen_units_defaults_by_profile_and_honors_env_override() {
    assert_eq!(resolve_codegen_units_with_override(Profile::Dev, None), 16);
    assert_eq!(
        resolve_codegen_units_with_override(Profile::ReleaseFast, None),
        16
    );
    assert_eq!(
        resolve_codegen_units_with_override(Profile::ReleaseSpeed, None),
        DEFAULT_RELEASE_CODEGEN_UNITS
    );
    assert_eq!(DEFAULT_RELEASE_CODEGEN_UNITS, 1);
    assert_eq!(
        resolve_codegen_units_with_override(Profile::ReleaseSize, None),
        1
    );

    assert_eq!(
        resolve_codegen_units_with_override(Profile::Dev, Some("8")),
        8
    );
    assert_eq!(
        resolve_codegen_units_with_override(Profile::ReleaseFast, Some("4")),
        4
    );
    assert_eq!(
        resolve_codegen_units_with_override(Profile::ReleaseSpeed, Some(" 8 ")),
        8
    );
    assert_eq!(
        resolve_codegen_units_with_override(Profile::ReleaseSize, Some("4")),
        4
    );
    assert_eq!(
        resolve_codegen_units_with_override(Profile::Dev, Some("1")),
        1
    );
    assert_eq!(
        resolve_codegen_units_with_override(Profile::Dev, Some("512")),
        256
    );

    for invalid in ["", "0", "-4", "abc"] {
        assert_eq!(
            resolve_codegen_units_with_override(Profile::Dev, Some(invalid)),
            16,
            "invalid override `{invalid}` should fall back to dev default"
        );
        assert_eq!(
            resolve_codegen_units_with_override(Profile::ReleaseFast, Some(invalid)),
            16,
            "invalid override `{invalid}` should fall back to release-fast multi-CGU default"
        );
        assert_eq!(
            resolve_codegen_units_with_override(Profile::ReleaseSpeed, Some(invalid)),
            1,
            "invalid override `{invalid}` should fall back to release single-CGU default"
        );
        assert_eq!(
            resolve_codegen_units_with_override(Profile::ReleaseSize, Some(invalid)),
            1,
            "invalid override `{invalid}` should fall back to release-size single-CGU default"
        );
    }
}

#[test]
fn cargo_incremental_defaults_on_for_dev_and_release_fast_when_unset() {
    for profile in [Profile::Dev, Profile::ReleaseFast] {
        assert_eq!(default_cargo_incremental(profile, None), Some("1"));
        assert_eq!(
            default_cargo_incremental(profile, Some(OsStr::new("0"))),
            None
        );
        assert_eq!(
            default_cargo_incremental(profile, Some(OsStr::new("1"))),
            None
        );
        assert_eq!(
            default_cargo_incremental(profile, Some(OsStr::new(""))),
            None
        );
    }
    assert_eq!(default_cargo_incremental(Profile::ReleaseSpeed, None), None);
    assert_eq!(default_cargo_incremental(Profile::ReleaseSize, None), None);
}

#[test]
fn default_cache_dir_uses_target_dir_mires_cache_and_respects_overrides() {
    let target_dir = PathBuf::from("workspace").join("target");
    let expected = target_dir.join("mires-cache");

    assert_eq!(
        resolve_default_cache_dir(&target_dir, None, None),
        Some(expected.clone())
    );
    assert_eq!(
        resolve_default_cache_dir(&target_dir, None, Some(OsStr::new("0"))),
        Some(expected)
    );
    assert_eq!(
        resolve_default_cache_dir(&target_dir, None, Some(OsStr::new("1"))),
        None
    );
    let custom = PathBuf::from("custom").join("cache");
    assert_eq!(
        resolve_default_cache_dir(&target_dir, Some(custom.as_os_str()), None),
        None
    );
    assert_eq!(
        resolve_default_cache_dir(&target_dir, Some(OsStr::new("")), None),
        None
    );
    assert!(
        !EnvKnob::CacheDir.affects_link_fingerprint(),
        "MIRES_CACHE_DIR must not invalidate link_fp"
    );
    assert!(
        !EnvKnob::CacheDisable.affects_link_fingerprint(),
        "MIRES_CACHE_DISABLE must not invalidate link_fp"
    );
    assert!(
        !EnvKnob::ALL
            .iter()
            .filter(|k| k.affects_link_fingerprint())
            .any(|k| k.name() == ENV_CACHE_DIR || k.name() == ENV_CACHE_DISABLE),
        "cache policy knobs must never appear in link_fp overrides"
    );
}

#[test]
fn extracts_sorted_deduplicated_external_imports_from_artifact_manifest() {
    let mut demo = test_artifact(ArtifactKind::Program, 10, zero_sha());
    demo.imports = BTreeMap::from([
        ("./shim.mjs".to_owned(), None),
        ("./shared.mjs".to_owned(), Some("shared.mjs".to_owned())),
        ("react".to_owned(), None),
        ("node:crypto".to_owned(), None),
        ("@scope/ui/button".to_owned(), None),
    ]);
    let mut counter = test_artifact(ArtifactKind::Program, 10, zero_sha());
    counter.imports = BTreeMap::from([
        ("./shim.mjs".to_owned(), Some("shim.mjs".to_owned())),
        ("./shared.mjs".to_owned(), Some("shared.mjs".to_owned())),
        ("react".to_owned(), None),
        ("chart.js".to_owned(), None),
        ("host-dom".to_owned(), None),
    ]);
    let doc = test_manifest(
        BTreeMap::new(),
        BTreeMap::from([
            ("demo.mjs".to_owned(), demo),
            ("counter.mjs".to_owned(), counter),
            (
                "demo.mjs.map".to_owned(),
                test_artifact(ArtifactKind::SourceMap, 10, zero_sha()),
            ),
            (
                "demo.d.mts".to_owned(),
                test_artifact(ArtifactKind::Declarations, 10, zero_sha()),
            ),
        ]),
    );

    assert_eq!(
        extract_external_imports(&doc),
        vec![
            "@scope/ui/button".to_owned(),
            "chart.js".to_owned(),
            "host-dom".to_owned(),
            "node:crypto".to_owned(),
            "react".to_owned(),
        ]
    );
}

#[test]
fn extract_external_imports_returns_empty_without_external_entries() {
    let empty_doc = test_manifest(BTreeMap::new(), BTreeMap::new());
    assert!(extract_external_imports(&empty_doc).is_empty());
    let mut app = test_artifact(ArtifactKind::Program, 10, zero_sha());
    app.imports = BTreeMap::from([
        ("./shim.mjs".to_owned(), None),
        ("./chunk.mjs".to_owned(), Some("chunk.mjs".to_owned())),
    ]);
    let local_only = test_manifest(
        BTreeMap::new(),
        BTreeMap::from([("app.mjs".to_owned(), app)]),
    );
    assert!(extract_external_imports(&local_only).is_empty());
}

#[test]
fn publishes_rich_npm_package_json_and_external_imports() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let root = env::temp_dir().join(format!(
        "cargo-mires-publish-npm-{}-{nanos}",
        std::process::id()
    ));
    let crate_dir = root.join("crate");
    let deps = root.join("deps");
    let out_dir = root.join("dist");
    fs::create_dir_all(&crate_dir).unwrap();
    fs::create_dir_all(&deps).unwrap();
    fs::write(crate_dir.join("shim.mjs"), "export const shim = 1;\n").unwrap();

    let primary_js = b"import 'chart.js'; export function main() {}\n";
    let raw_artifact = deps.join("demo-5678");
    let uplifted = root.join("demo.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();

    let mut primary_artifact =
        test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    primary_artifact.imports = BTreeMap::from([
        ("./shim.mjs".to_owned(), None),
        ("chart.js".to_owned(), None),
        ("@org/runtime".to_owned(), None),
    ]);
    let manifest = test_manifest(
        BTreeMap::from([("demo".to_owned(), test_entry(EntryKind::Entry, "demo-5678"))]),
        BTreeMap::from([("demo-5678".to_owned(), primary_artifact)]),
    );
    fs::write(
        deps.join("demo-5678.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir);
    ctx.package.manifest_dir = crate_dir;
    ctx.config.source_map = false;
    ctx.config.dts = false;
    ctx.config.npm = Some(metadata::ResolvedNpmConfig {
        name: Some("@org/demo".to_owned()),
        dependencies: std::collections::BTreeMap::from([(
            "chart.js".to_owned(),
            "^4.4.0".to_owned(),
        )]),
        peer_dependencies: std::collections::BTreeMap::from([(
            "@org/runtime".to_owned(),
            "^1.0.0".to_owned(),
        )]),
        infer_peer_dependencies: true,
        side_effects: Some(false),
        keywords: vec!["mires".to_owned()],
        repository: Some("https://github.com/org/demo".to_owned()),
        ..Default::default()
    });

    let toolchain = sample_toolchain("dylib-1", "mires-link-1");
    let published = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();

    let pub_manifest = published.manifest.expect("published manifest");
    assert_eq!(
        pub_manifest.external_imports,
        vec!["@org/runtime".to_owned(), "chart.js".to_owned()]
    );

    let pkg_path = published.package_json.as_ref().unwrap();
    let pkg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(pkg_path).unwrap()).unwrap();
    assert_eq!(pkg["name"], "@org/demo");
    assert_eq!(pkg["sideEffects"], false);
    assert_eq!(pkg["keywords"], serde_json::json!(["mires"]));
    assert_eq!(pkg["repository"], "https://github.com/org/demo");
    assert_eq!(
        pkg["dependencies"],
        serde_json::json!({ "chart.js": "^4.4.0" })
    );
    assert_eq!(
        pkg["peerDependencies"],
        serde_json::json!({ "@org/runtime": "^1.0.0" })
    );

    let json_output = BuildJsonOutput {
        schema: IPC_JSON_SCHEMA,
        package: ctx.package.name,
        profile: ctx.config.profile(),
        format: ctx.config.format,
        runtime: ctx.config.runtime.mode(),
        out_dir: ctx.config.out_dir,
        program: published.program,
        source_map: published.source_map,
        dts: published.dts,
        runtime_file: published.runtime_file,
        package_json: published.package_json,
        manifest_path: Some(pub_manifest.manifest_path),
        manifest: Some(pub_manifest.manifest),
        chunks: pub_manifest.chunks,
        external_imports: pub_manifest.external_imports,
        extra_files: Vec::new(),
        dep_files: Vec::new(),
        js_dir: None,
        use_client: None,
        elapsed_secs: 0.1,
    };
    let serialized: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&json_output).unwrap()).unwrap();
    assert_eq!(
        serialized["external_imports"],
        serde_json::json!(["@org/runtime", "chart.js"])
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn copies_crate_local_js_assets_rejects_traversal_and_tracks_dep_files() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let root = env::temp_dir().join(format!(
        "cargo-mires-local-assets-{}-{nanos}",
        std::process::id()
    ));
    let crate_dir = root.join("my_crate");
    let deps = root.join("deps");
    let out_dir = root.join("dist");
    fs::create_dir_all(crate_dir.join("src/sub")).unwrap();
    fs::create_dir_all(&deps).unwrap();

    // Crate-root helper takes precedence over src/helper.js; src/sub/util.mjs is resolved via src/ fallback.
    let root_helper = crate_dir.join("helper.js");
    let src_helper = crate_dir.join("src/helper.js");
    let src_util = crate_dir.join("src/sub/util.mjs");
    let outside_escape = root.join("escape.js");
    fs::write(&root_helper, "export const FROM = 'root';\n").unwrap();
    fs::write(&src_helper, "export const FROM = 'src';\n").unwrap();
    fs::write(&src_util, "export const UTIL = 42;\n").unwrap();
    fs::write(&outside_escape, "export const SECRET = true;\n").unwrap();

    let primary_js = b"import './helper.js'; import './sub/util.mjs'; export function main() {}\n";
    let raw_artifact = deps.join("demo-9999");
    let uplifted = root.join("demo.wasm");
    let chunk_js = b"export function __island_btn() {}\n";
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();
    fs::write(deps.join("btn.mjs"), chunk_js).unwrap();
    // Put a crate-local btn.mjs to verify emitted linker chunks are NOT overwritten by local assets.
    fs::write(crate_dir.join("btn.mjs"), "export const WRONG = 1;\n").unwrap();

    let mut demo_artifact =
        test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    demo_artifact.imports = BTreeMap::from([
        ("./helper.js".to_owned(), None),
        ("./sub/util.mjs".to_owned(), None),
        ("./missing.js".to_owned(), None),
        ("./../escape.js".to_owned(), None),
        ("../escape.js".to_owned(), None),
        ("./sub/../escape.js".to_owned(), None),
        ("./a\\b.js".to_owned(), None),
        ("./demo.mjs".to_owned(), None),
        ("./btn.mjs".to_owned(), Some("btn.mjs".to_owned())),
        ("react".to_owned(), None),
    ]);
    let mut btn_artifact = test_artifact(
        ArtifactKind::Program,
        chunk_js.len() as u64,
        mires_config::sha256_bytes(chunk_js),
    );
    btn_artifact.imports = BTreeMap::from([("./helper.js".to_owned(), None)]);
    let manifest = test_manifest(
        BTreeMap::from([
            ("demo".to_owned(), test_entry(EntryKind::Entry, "demo-9999")),
            ("btn".to_owned(), test_entry(EntryKind::Entry, "btn.mjs")),
        ]),
        BTreeMap::from([
            ("demo-9999".to_owned(), demo_artifact),
            ("btn.mjs".to_owned(), btn_artifact),
        ]),
    );
    fs::write(
        deps.join("demo-9999.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir.clone());
    ctx.package.manifest_dir = crate_dir.clone();
    ctx.config.source_map = false;
    ctx.config.dts = false;
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    let published = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();

    // Both crate-local JS assets were copied to out_dir with expected contents.
    assert_eq!(
        fs::read_to_string(out_dir.join("helper.js")).unwrap(),
        "export const FROM = 'root';\n"
    );
    assert_eq!(
        fs::read_to_string(out_dir.join("sub/util.mjs")).unwrap(),
        "export const UTIL = 42;\n"
    );
    // Emitted chunk was preserved, not overwritten by crate-local file.
    assert_eq!(fs::read(out_dir.join("btn.mjs")).unwrap(), chunk_js);
    // Missing and traversal paths were rejected / skipped.
    assert!(!out_dir.join("missing.js").exists());
    assert!(!out_dir.join("escape.js").exists());

    // Emitted list records copied local assets.
    let emitted_names: Vec<&str> = published
        .emitted
        .iter()
        .map(|f| f.relative_name.as_str())
        .collect();
    assert!(emitted_names.contains(&"helper.js"));
    assert!(emitted_names.contains(&"sub/util.mjs"));

    // Source paths are tracked in `local_assets` and merged into `dep_files`.
    assert_eq!(
        published.local_assets,
        vec![root_helper.clone(), src_util.clone()]
    );
    let dep_files = merge_dep_files(
        vec![crate_dir.join("Cargo.toml"), root_helper.clone()],
        &published.local_assets,
    );
    assert_eq!(
        dep_files,
        vec![crate_dir.join("Cargo.toml"), root_helper.clone(), src_util]
    );

    // Relative `./...` and `../...` imports are never reported as external npm packages.
    assert_eq!(
        published
            .manifest
            .as_ref()
            .expect("manifest")
            .external_imports,
        vec!["react".to_owned()]
    );

    // Same-file in-place out_dir does not truncate crate-local JS assets.
    let mut same_dir_ctx = sample_context(crate_dir.clone());
    same_dir_ctx.package.manifest_dir = crate_dir;
    same_dir_ctx.config.source_map = false;
    same_dir_ctx.config.dts = false;
    let in_place =
        publish_artifacts(&same_dir_ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
    assert_eq!(
        fs::read_to_string(&root_helper).unwrap(),
        "export const FROM = 'root';\n"
    );
    assert!(in_place.local_assets.contains(&root_helper));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn build_link_args_emits_dev_modules_only_for_dev_esm_and_updates_link_fp() {
    let mut ctx = sample_context(PathBuf::from("/ws/dist"));
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    ctx.config.mode = BuildMode::Dev {
        cargo_release: false,
        dev_esm: false,
    };
    ctx.config.format = OutputFormat::Esm;
    let off_args = build_link_args(&ctx);
    assert!(!off_args.contains(&"js-dev-modules=on".to_owned()));
    let off_fp = compute_link_fp(&toolchain, &off_args, &[]);

    ctx.config.mode = BuildMode::Dev {
        cargo_release: false,
        dev_esm: true,
    };
    let on_args = build_link_args(&ctx);
    assert!(on_args.contains(&"js-dev-modules=on".to_owned()));
    let on_fp = compute_link_fp(&toolchain, &on_args, &[]);
    assert_ne!(off_fp, on_fp);

    // Ignored for non-Dev profiles.
    for profile in [
        Profile::ReleaseFast,
        Profile::ReleaseSpeed,
        Profile::ReleaseSize,
    ] {
        ctx.config.mode = BuildMode::resolve(profile, true, true, false);
        assert!(!build_link_args(&ctx).contains(&"js-dev-modules=on".to_owned()));
    }
}

#[test]
fn build_link_args_emits_ecma_target_and_invalidates_only_link_fp() {
    let mut ctx = sample_context(PathBuf::from("/ws/dist"));
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");
    ctx.config.mode = BuildMode::Release {
        profile: ReleaseProfile::Speed,
        debug_names: false,
    };

    let emit_args = build_emit_args(&ctx.config);
    let build_fp_before = compute_build_fp(&toolchain, ctx.config.panic, &emit_args, &[], 1);

    ctx.config.ecma_target = crate::cli::EcmaTarget::Es2020;
    let args_2020 = build_link_args(&ctx);
    assert!(args_2020.contains(&"js-ecma-target=2020".to_owned()));
    let link_fp_2020 = compute_link_fp(&toolchain, &args_2020, &[]);

    ctx.config.ecma_target = crate::cli::EcmaTarget::Es2018;
    let args_2018 = build_link_args(&ctx);
    assert!(args_2018.contains(&"js-ecma-target=2018".to_owned()));
    let link_fp_2018 = compute_link_fp(&toolchain, &args_2018, &[]);

    ctx.config.ecma_target = crate::cli::EcmaTarget::Latest;
    let args_latest = build_link_args(&ctx);
    assert!(args_latest.contains(&"js-ecma-target=latest".to_owned()));
    let link_fp_latest = compute_link_fp(&toolchain, &args_latest, &[]);

    let build_fp_after = compute_build_fp(
        &toolchain,
        ctx.config.panic,
        &build_emit_args(&ctx.config),
        &[],
        1,
    );
    assert_eq!(
        build_fp_before, build_fp_after,
        "switching --ecma-target must NOT invalidate build_fp / dependency .rlibs"
    );
    assert_ne!(link_fp_2020, link_fp_2018);
    assert_ne!(link_fp_2020, link_fp_latest);
    assert_ne!(link_fp_2018, link_fp_latest);
}

#[test]
fn publish_artifacts_incrementally_copies_and_prunes_dev_parts_dir() {
    let root = env::temp_dir().join(format!(
        "cargo-mires-dev-parts-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let deps = root.join("deps");
    let out_dir = root.join("dist");
    let raw_parts = deps.join("demo-9999.parts");
    fs::create_dir_all(&raw_parts).unwrap();

    let barrel = concat!(
        "import * as __rt from \"./demo-9999.parts/runtime.mjs\";\n",
        "import { add } from \"./demo-9999.parts/p_demo_00.mjs\";\n",
        "export { add };\n",
    );
    let raw_artifact = deps.join("demo-9999");
    let uplifted = root.join("demo.wasm");
    fs::write(&raw_artifact, barrel).unwrap();
    fs::write(&uplifted, barrel).unwrap();
    fs::write(raw_parts.join("runtime.mjs"), "export const rt = 1;\n").unwrap();
    fs::write(
        raw_parts.join("p_demo_00.mjs"),
        "export function add(a, b) { return a + b; }\n",
    )
    .unwrap();
    fs::write(raw_parts.join("p_old_00.mjs"), "export function old() {}\n").unwrap();

    let mut ctx = sample_context(out_dir.clone());
    ctx.config.mode = BuildMode::Dev {
        cargo_release: false,
        dev_esm: true,
    };
    ctx.config.source_map = false;
    ctx.config.dts = false;
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    let first = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
    let published_js = fs::read_to_string(out_dir.join("demo.mjs")).unwrap();
    assert!(published_js.contains("\"./demo.parts/runtime.mjs\""));
    assert!(published_js.contains("\"./demo.parts/p_demo_00.mjs\""));
    assert!(!published_js.contains("demo-9999.parts"));

    let out_parts = out_dir.join("demo.parts");
    assert!(out_parts.join("runtime.mjs").is_file());
    assert!(out_parts.join("p_demo_00.mjs").is_file());
    assert!(out_parts.join("p_old_00.mjs").is_file());
    assert!(first
        .emitted
        .iter()
        .any(|file| file.relative_name == "demo.parts" && file.path == out_parts));

    // Ensure subsequent mtime on a changed file is visibly distinct from unchanged files.
    let unchanged_dst = out_parts.join("runtime.mjs");
    let unchanged_mtime_before = fs::metadata(&unchanged_dst).unwrap().modified().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(25));

    fs::write(
        raw_parts.join("p_demo_00.mjs"),
        "export function add(a, b) { return a + b + 1; }\n",
    )
    .unwrap();
    fs::remove_file(raw_parts.join("p_old_00.mjs")).unwrap();
    fs::write(
        raw_parts.join("p_new_00.mjs"),
        "export function fresh() {}\n",
    )
    .unwrap();

    publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
    let unchanged_mtime_after = fs::metadata(&unchanged_dst).unwrap().modified().unwrap();
    assert_eq!(unchanged_mtime_before, unchanged_mtime_after);
    assert_eq!(
        fs::read_to_string(out_parts.join("p_demo_00.mjs")).unwrap(),
        "export function add(a, b) { return a + b + 1; }\n"
    );
    assert!(out_parts.join("p_new_00.mjs").is_file());
    assert!(!out_parts.join("p_old_00.mjs").exists());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn decodes_and_formats_react_report_from_artifact_manifest() {
    let json = serde_json::json!({
        "schema": 3,
        "object_format": 1,
        "jir_schema": 1,
        "semantic_policy": "default",
        "syntax_ceiling": "latest",
        "entries": {},
        "artifacts": {},
        "react": {
            "schema": 1,
            "browser_dom_only": true,
            "templates_synthesized": 3,
            "custom_hooks_memoized": 1,
            "callbacks_stabilized": 2,
            "zero_copy_slots": 4,
            "scalar_states_unboxed": 1,
            "plugins": {
                "ctx": false,
                "portal": false,
                "extra_hooks": false,
                "child": true,
                "svg": false,
                "style": true,
                "bool_attr": false,
                "templates": true
            },
            "components": [
                {
                    "name": "TradingTable",
                    "role": "exported-root",
                    "renderer": "direct-dom",
                    "memo_scopes": 2,
                    "keyed_lists": 1,
                    "templates": 1,
                    "callbacks_stabilized": 2,
                    "direct_hooks": true
                },
                {
                    "name": "InteropPanel",
                    "role": "exported-root",
                    "renderer": "react-vdom",
                    "reason": "forced-react-attr",
                    "memo_scopes": 1,
                    "keyed_lists": 0,
                    "templates": 0,
                    "callbacks_stabilized": 0,
                    "direct_hooks": false
                }
            ]
        }
    });
    let doc: ArtifactManifest = serde_json::from_value(json).expect("decode manifest");
    let report = doc.react.as_ref().expect("react report present");
    let table = report.format_table();
    assert!(table.contains("browser_dom_only=true"), "{table}");
    assert!(
        table.contains("plugins=[child, style, templates]"),
        "{table}"
    );
    assert!(
        table.contains("TradingTable") && table.contains("direct-dom"),
        "{table}"
    );
    assert!(
        table.contains("InteropPanel") && table.contains("forced-react-attr"),
        "{table}"
    );
}

#[test]
fn publishes_per_chunk_use_client_and_rewritten_npm_source_maps() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let root = env::temp_dir().join(format!(
        "cargo-mires-chunk-use-client-{}-{nanos}",
        std::process::id()
    ));
    let deps = root.join("deps");
    let out_dir = root.join("dist");
    fs::create_dir_all(&deps).unwrap();

    let primary_js = b"import { useState } from \"react\";\nexport function App() {}\n";
    let widget_js = b"import { jsx } from \"react/jsx-runtime\";\nexport function Widget() {}\n";
    let ssr_js =
        b"import { renderToString } from \"react-dom/server\";\nexport function render() {}\n";
    let util_js = b"export function add(a, b) { return a + b; }\n";

    let raw_artifact = deps.join("demo-7777");
    let uplifted = root.join("demo.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();
    fs::write(deps.join("widget.mjs"), widget_js).unwrap();
    fs::write(
        deps.join("widget.mjs.map"),
        r#"{"version":3,"file":"widget.wasm","sources":["/Users/alice/.cargo/registry/src/idx/foo-1.0/src/lib.rs"],"sourcesContent":["fn x() {}"],"mappings":"AAAA"}"#,
    )
    .unwrap();
    fs::write(deps.join("ssr.mjs"), ssr_js).unwrap();
    fs::write(
        deps.join("ssr.mjs.map"),
        r#"{"version":3,"file":"ssr.wasm","sources":["/Users/alice/secret/src/ssr.rs"],"sourcesContent":["fn ssr() {}"],"mappings":"AAAA"}"#,
    )
    .unwrap();
    fs::write(deps.join("util.mjs"), util_js).unwrap();

    let mut demo_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    demo_art.imports = BTreeMap::from([("react".to_owned(), None)]);
    let mut widget_art = test_artifact(ArtifactKind::Program, widget_js.len() as u64, zero_sha());
    widget_art.source_map = Some("widget.mjs.map".to_owned());
    widget_art.imports = BTreeMap::from([("react/jsx-runtime".to_owned(), None)]);
    let mut ssr_art = test_artifact(ArtifactKind::Program, ssr_js.len() as u64, zero_sha());
    ssr_art.source_map = Some("ssr.mjs.map".to_owned());
    ssr_art.imports = BTreeMap::from([
        ("react-dom/server".to_owned(), None),
        ("react".to_owned(), None),
    ]);
    let util_art = test_artifact(ArtifactKind::Program, util_js.len() as u64, zero_sha());
    let manifest = test_manifest(
        BTreeMap::from([
            ("demo".to_owned(), test_entry(EntryKind::Entry, "demo-7777")),
            (
                "widget".to_owned(),
                test_entry(EntryKind::Entry, "widget.mjs"),
            ),
            ("ssr".to_owned(), test_entry(EntryKind::Entry, "ssr.mjs")),
            ("util".to_owned(), test_entry(EntryKind::Entry, "util.mjs")),
        ]),
        BTreeMap::from([
            ("demo-7777".to_owned(), demo_art),
            ("widget.mjs".to_owned(), widget_art),
            ("ssr.mjs".to_owned(), ssr_art),
            ("util.mjs".to_owned(), util_art),
        ]),
    );
    fs::write(
        deps.join("demo-7777.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir.clone());
    ctx.workspace_root = root.clone();
    ctx.config.use_client = crate::cli::UseClientMode::Always;
    ctx.config.source_map = true;
    ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    let published = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();

    // Primary and React client chunk get `"use client";\n`.
    assert!(fs::read_to_string(out_dir.join("demo.mjs"))
        .unwrap()
        .starts_with("\"use client\";\n"));
    assert!(fs::read_to_string(out_dir.join("widget.mjs"))
        .unwrap()
        .starts_with("\"use client\";\n"));

    // SSR chunk and non-React utility chunk must NOT get `"use client"`.
    assert!(!fs::read_to_string(out_dir.join("ssr.mjs"))
        .unwrap()
        .contains("use client"));
    assert!(!fs::read_to_string(out_dir.join("util.mjs"))
        .unwrap()
        .contains("use client"));

    // Chunk source maps are rewritten for publish (`file`, redacted paths, stripped sourcesContent)
    // and shifted by 1 line only when `"use client"` was prepended.
    let widget_map: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("widget.mjs.map")).unwrap()).unwrap();
    assert_eq!(widget_map["file"], "widget.mjs");
    assert_eq!(
        widget_map["sources"],
        serde_json::json!(["cargo://foo-1.0/src/lib.rs"])
    );
    assert!(widget_map.get("sourcesContent").is_none());
    assert_eq!(widget_map["mappings"], ";AAAA");

    let ssr_map: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("ssr.mjs.map")).unwrap()).unwrap();
    assert_eq!(ssr_map["file"], "ssr.mjs");
    assert_eq!(ssr_map["sources"], serde_json::json!(["<external>/ssr.rs"]));
    assert!(ssr_map.get("sourcesContent").is_none());
    assert_eq!(ssr_map["mappings"], "AAAA");

    // Chunk sha256 matches actual bytes written on disk.
    let widget_chunk = published
        .manifest
        .as_ref()
        .unwrap()
        .chunks
        .iter()
        .find(|c| c.name == "widget")
        .unwrap();
    let disk_bytes = fs::read(out_dir.join("widget.mjs")).unwrap();
    assert_eq!(widget_chunk.bytes, disk_bytes.len() as u64);
    assert_eq!(widget_chunk.sha256, mires_config::sha256_bytes(&disk_bytes));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn extract_published_chunks_does_not_revive_stale_sidecars_on_disk() {
    let dir =
        crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-stale-sidecars")
            .unwrap();
    let out_dir = dir.path().join("dist");
    let deps = dir.path().join("deps");
    fs::create_dir_all(&out_dir).unwrap();
    fs::create_dir_all(&deps).unwrap();

    let chunk_bytes = b"export function widget() { return 1; }\n";
    let chunk_sha = mires_config::sha256_bytes(chunk_bytes);
    fs::write(out_dir.join("widget.mjs"), chunk_bytes).unwrap();
    // Pre-existing stale sidecars in out_dir from an earlier build.
    fs::write(out_dir.join("widget.mjs.map"), r#"{"version":3}"#).unwrap();
    fs::write(
        out_dir.join("widget.d.mts"),
        "export function widget(): number;\n",
    )
    .unwrap();
    fs::write(
        out_dir.join("widget.d.ts"),
        "export function widget(): number;\n",
    )
    .unwrap();

    // 1. Manifest omits `source_map` and `declarations`: even with flags enabled, stale
    //    on-disk sidecars must NOT be picked up.
    let manifest_without_sidecars = test_manifest(
        BTreeMap::from([(
            "widget".to_owned(),
            test_entry(EntryKind::Entry, "widget.mjs"),
        )]),
        BTreeMap::from([(
            "widget.mjs".to_owned(),
            test_artifact(
                ArtifactKind::Program,
                chunk_bytes.len() as u64,
                chunk_sha.clone(),
            ),
        )]),
    );
    let chunks = extract_published_chunks(
        &manifest_without_sidecars,
        None,
        &out_dir,
        &BTreeMap::new(),
        true,
        true,
    )
    .unwrap();
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].source_map, None);
    assert_eq!(chunks[0].dts, None);

    // 2. Manifest lists sidecars, but build disabled them (`include_source_map = false`,
    //    `include_dts = false`): stale on-disk sidecars must still be excluded.
    let mut widget_with_sidecars = test_artifact(
        ArtifactKind::Program,
        chunk_bytes.len() as u64,
        chunk_sha.clone(),
    );
    widget_with_sidecars.source_map = Some("widget.mjs.map".to_owned());
    widget_with_sidecars.declarations = Some("widget.d.mts".to_owned());
    let manifest_with_sidecars = test_manifest(
        BTreeMap::from([(
            "widget".to_owned(),
            test_entry(EntryKind::Entry, "widget.mjs"),
        )]),
        BTreeMap::from([("widget.mjs".to_owned(), widget_with_sidecars)]),
    );
    let disabled = extract_published_chunks(
        &manifest_with_sidecars,
        None,
        &out_dir,
        &BTreeMap::new(),
        false,
        false,
    )
    .unwrap();
    assert_eq!(disabled.len(), 1);
    assert_eq!(disabled[0].source_map, None);
    assert_eq!(disabled[0].dts, None);

    // 3. When both flags and manifest declarations are present, the declared paths are returned.
    let enabled = extract_published_chunks(
        &manifest_with_sidecars,
        None,
        &out_dir,
        &BTreeMap::new(),
        true,
        true,
    )
    .unwrap();
    assert_eq!(enabled.len(), 1);
    assert_eq!(enabled[0].source_map, Some(out_dir.join("widget.mjs.map")));
    assert_eq!(enabled[0].dts, Some(out_dir.join("widget.d.mts")));

    // 4. End-to-end `publish_artifacts` into the same `out_dir` with `source_map = false` and
    //    `dts = false` must keep stale sidecars out of both `JsonChunkInfo` and `package.json`.
    let primary_js = b"export function main() {}\n";
    let raw_artifact = deps.join("demo-9999");
    let uplifted = dir.path().join("demo.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();
    fs::write(deps.join("widget.mjs"), chunk_bytes).unwrap();
    let e2e_manifest = test_manifest(
        BTreeMap::from([
            ("demo".to_owned(), test_entry(EntryKind::Entry, "demo-9999")),
            (
                "widget".to_owned(),
                test_entry(EntryKind::Entry, "widget.mjs"),
            ),
        ]),
        BTreeMap::from([
            (
                "demo-9999".to_owned(),
                test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha()),
            ),
            (
                "widget.mjs".to_owned(),
                test_artifact(ArtifactKind::Program, chunk_bytes.len() as u64, chunk_sha),
            ),
        ]),
    );
    fs::write(
        deps.join("demo-9999.artifacts.json"),
        serde_json::to_vec_pretty(&e2e_manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir);
    ctx.workspace_root = dir.path().to_path_buf();
    ctx.config.source_map = false;
    ctx.config.dts = false;
    ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    let published = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
    let pub_chunks = &published.manifest.as_ref().unwrap().chunks;
    assert_eq!(pub_chunks.len(), 1);
    assert_eq!(pub_chunks[0].source_map, None);
    assert_eq!(pub_chunks[0].dts, None);

    let pkg: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(published.package_json.as_ref().unwrap()).unwrap(),
    )
    .unwrap();
    assert!(
        pkg["exports"]["./widget"].get("types").is_none(),
        "stale .d.mts/.d.ts must not be revived in package.json: {pkg}"
    );
}

#[test]
fn npm_build_rejects_non_portable_and_missing_relative_imports() {
    let dir =
        crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-npm-invalid-imp")
            .unwrap();
    let crate_dir = dir.path().join("crate");
    let deps = dir.path().join("deps");
    let out_dir = dir.path().join("dist");
    fs::create_dir_all(&crate_dir).unwrap();
    fs::create_dir_all(&deps).unwrap();

    let primary_js = b"import '@/Widgets'; export function App() {}\n";
    let chunk_js = b"import '@/Card'; export function Card() {}\n";
    let raw_artifact = deps.join("demo-1111");
    let uplifted = dir.path().join("demo.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();
    fs::write(deps.join("widget.mjs"), chunk_js).unwrap();

    let mut primary_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    primary_art.imports = BTreeMap::from([
        ("@/Widgets".to_owned(), None),
        ("~/utils".to_owned(), None),
        ("virtual:something".to_owned(), None),
        ("./missing.js".to_owned(), None),
        ("../outside.js".to_owned(), None),
        ("/Users/alice/app/src/local.js".to_owned(), None),
        (r"C:\Users\alice\app\local.js".to_owned(), None),
        ("#internal".to_owned(), None),
        ("@broken-scope".to_owned(), None),
    ]);
    let mut chunk_art = test_artifact(ArtifactKind::Program, chunk_js.len() as u64, zero_sha());
    chunk_art.imports = BTreeMap::from([("@/Card".to_owned(), None)]);

    let manifest = test_manifest(
        BTreeMap::from([
            ("demo".to_owned(), test_entry(EntryKind::Entry, "demo-1111")),
            (
                "widget".to_owned(),
                test_entry(EntryKind::Entry, "widget.mjs"),
            ),
        ]),
        BTreeMap::from([
            ("demo-1111".to_owned(), primary_art),
            ("widget.mjs".to_owned(), chunk_art),
        ]),
    );
    fs::write(
        deps.join("demo-1111.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    // 1. Under `--npm`, all non-portable/unresolved imports fail closed and no `package.json` is written.
    let mut npm_ctx = sample_context(out_dir.clone());
    npm_ctx.package.manifest_dir = crate_dir.clone();
    npm_ctx.config.source_map = false;
    npm_ctx.config.dts = false;
    npm_ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());

    let err = publish_artifacts(&npm_ctx, &toolchain, &uplifted, Some(&raw_artifact))
        .expect_err("non-portable imports must fail under --npm")
        .to_string();
    for bad in [
        "@/Widgets",
        "~/utils",
        "virtual:something",
        "./missing.js",
        "../outside.js",
        "/Users/alice/app/src/local.js",
        r"C:\Users\alice\app\local.js",
        "#internal",
        "@broken-scope",
        "widget.mjs",
        "@/Card",
    ] {
        assert!(
            err.contains(bad),
            "expected `{bad}` in npm import validation error:\n{err}"
        );
    }
    assert!(
        !out_dir.join("package.json").exists(),
        "package.json must not be emitted when import validation fails"
    );

    // 2. Without `--npm` (e.g. app bundler mode), the same bundler aliases remain allowed.
    let mut app_ctx = sample_context(dir.path().join("app-dist"));
    app_ctx.package.manifest_dir = crate_dir;
    app_ctx.config.source_map = false;
    app_ctx.config.dts = false;
    app_ctx.config.npm = None;
    publish_artifacts(&app_ctx, &toolchain, &uplifted, Some(&raw_artifact))
        .expect("bundler-mode build without --npm must allow app-local aliases");
}

#[test]
fn npm_build_accepts_valid_scoped_bare_builtin_and_copied_local_imports() {
    let dir =
        crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-npm-valid-imp")
            .unwrap();
    let crate_dir = dir.path().join("crate");
    let deps = dir.path().join("deps");
    let out_dir = dir.path().join("dist");
    fs::create_dir_all(crate_dir.join("src").join("sub")).unwrap();
    fs::create_dir_all(&deps).unwrap();

    fs::write(crate_dir.join("helper.js"), "export const H = 1;\n").unwrap();
    fs::write(
        crate_dir.join("src").join("sub").join("util.mjs"),
        "export const U = 2;\n",
    )
    .unwrap();

    let primary_js = b"import '@scope/pkg'; import 'react/jsx-runtime'; import './helper.js'; export function main() {}\n";
    let shared_js = b"export const SHARED = 1;\n";
    let raw_artifact = deps.join("demo-2222");
    let uplifted = dir.path().join("demo.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();
    fs::write(deps.join("shared.mjs"), shared_js).unwrap();

    let mut primary_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    primary_art.imports = BTreeMap::from([
        ("@scope/pkg".to_owned(), None),
        ("@radix-ui/react-switch".to_owned(), None),
        ("react".to_owned(), None),
        ("react/jsx-runtime".to_owned(), None),
        ("node:crypto".to_owned(), None),
        ("./helper.js".to_owned(), None),
        ("./sub/util.mjs".to_owned(), None),
        ("./shared.mjs".to_owned(), Some("shared.mjs".to_owned())),
    ]);
    let shared_art = test_artifact(ArtifactKind::Program, shared_js.len() as u64, zero_sha());

    let manifest = test_manifest(
        BTreeMap::from([
            ("demo".to_owned(), test_entry(EntryKind::Entry, "demo-2222")),
            (
                "shared".to_owned(),
                test_entry(EntryKind::Shared, "shared.mjs"),
            ),
        ]),
        BTreeMap::from([
            ("demo-2222".to_owned(), primary_art),
            ("shared.mjs".to_owned(), shared_art),
        ]),
    );
    fs::write(
        deps.join("demo-2222.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir.clone());
    ctx.package.manifest_dir = crate_dir;
    ctx.config.source_map = false;
    ctx.config.dts = false;
    ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    let published = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact))
        .expect("valid npm packages, node builtins, chunks, and copied local assets must succeed");
    assert!(published.package_json.as_ref().unwrap().is_file());
    assert!(out_dir.join("helper.js").is_file());
    assert!(out_dir.join("sub").join("util.mjs").is_file());
    assert!(out_dir.join("shared.mjs").is_file());

    let pkg: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(published.package_json.as_ref().unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(pkg["peerDependencies"]["@scope/pkg"], "*");
    assert_eq!(pkg["peerDependencies"]["@radix-ui/react-switch"], "*");
    assert_eq!(pkg["peerDependencies"]["react"], ">=19");
    assert!(pkg["peerDependencies"].get("node:crypto").is_none());
    assert!(crate::npm::npm_package_from_specifier("~/utils").is_none());
    assert!(crate::npm::npm_package_from_specifier("@/Widgets").is_none());
}

#[test]
fn npm_build_widens_exact_local_dep_pins_when_inferring_peer_dependencies() {
    let dir =
        crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-npm-peer-widen")
            .unwrap();
    let crate_dir = dir.path().join("crate");
    let deps = dir.path().join("deps");
    let out_dir = dir.path().join("dist");
    fs::create_dir_all(&crate_dir).unwrap();
    fs::create_dir_all(&deps).unwrap();

    fs::write(
        crate_dir.join("package.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "dependencies": {
                "react": "19.3.1",
                "zod": "3.23.8"
            },
            "peerDependencies": {
                "custom-peer": "2.0.0"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let primary_js =
        b"import 'react'; import 'zod'; import 'custom-peer'; export function main() {}\n";
    let raw_artifact = deps.join("demo-3333");
    let uplifted = dir.path().join("demo.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();

    let mut primary_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    primary_art.imports = BTreeMap::from([
        ("react".to_owned(), None),
        ("zod".to_owned(), None),
        ("custom-peer".to_owned(), None),
    ]);
    let manifest = test_manifest(
        BTreeMap::from([("demo".to_owned(), test_entry(EntryKind::Entry, "demo-3333"))]),
        BTreeMap::from([("demo-3333".to_owned(), primary_art)]),
    );
    fs::write(
        deps.join("demo-3333.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir);
    ctx.package.manifest_dir = crate_dir;
    ctx.workspace_root = dir.path().to_path_buf();
    ctx.config.source_map = false;
    ctx.config.dts = false;
    ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    let published = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
    let pkg: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(published.package_json.as_ref().unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        pkg["peerDependencies"],
        serde_json::json!({
            "custom-peer": "2.0.0",
            "react": "^19.3.1",
            "zod": "^3.23.8"
        })
    );
}

#[test]
fn npm_build_walks_multi_hop_plain_esm_and_sibling_files_without_bundler() {
    let dir =
        crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-plain-esm-npm")
            .unwrap();
    let ws = dir.path();
    let crate_dir = ws.join("crates").join("ui");
    let shared_dir = ws.join("crates").join("shared");
    let deps = ws.join("deps");
    let out_dir = ws.join("dist");
    fs::create_dir_all(crate_dir.join("helpers")).unwrap();
    fs::create_dir_all(&shared_dir).unwrap();
    fs::create_dir_all(&deps).unwrap();

    fs::write(
        crate_dir.join("package.json"),
        r#"{"dependencies": {"clsx": "2.1.1", "tailwind-merge": "^3.0.0"}}"#,
    )
    .unwrap();
    fs::write(
        crate_dir.join("helpers").join("a.mjs"),
        "import { b } from \"./b.mjs\";\nimport { clsx } from \"clsx\";\nexport const a = () => clsx(b);\n",
    )
    .unwrap();
    fs::write(
        crate_dir.join("helpers").join("b.mjs"),
        "import { twMerge } from \"tailwind-merge\";\nexport const b = twMerge('p-2');\n",
    )
    .unwrap();
    fs::write(
        shared_dir.join("sib.mjs"),
        "export const SIB = 'shared-ok';\n",
    )
    .unwrap();

    let primary_js = concat!(
        "import { a } from \"./helpers/a.mjs\";\n",
        "import { SIB } from \"../shared/sib.mjs\";\n",
        "export function run() { return a() + SIB; }\n",
    );
    let raw_artifact = deps.join("ui-1111");
    let uplifted = ws.join("ui.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();

    let mut primary_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    primary_art.imports = BTreeMap::from([
        ("./helpers/a.mjs".to_owned(), None),
        ("../shared/sib.mjs".to_owned(), None),
    ]);
    let manifest = test_manifest(
        BTreeMap::from([("ui".to_owned(), test_entry(EntryKind::Entry, "ui-1111"))]),
        BTreeMap::from([("ui-1111".to_owned(), primary_art)]),
    );
    fs::write(
        deps.join("ui-1111.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir.clone());
    ctx.workspace_root = ws.to_path_buf();
    ctx.package.name = "ui".to_owned();
    ctx.package.manifest_dir = crate_dir;
    ctx.config.source_map = false;
    ctx.config.dts = false;
    ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    let published = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact))
        .expect("multi-hop plain ESM + sibling plain ESM must publish without esbuild");

    assert!(out_dir.join("helpers").join("a.mjs").is_file());
    assert!(out_dir.join("helpers").join("b.mjs").is_file());
    let rewritten_primary = fs::read_to_string(out_dir.join("ui.mjs")).unwrap();
    assert!(
        rewritten_primary.contains("./_mires_local/sibling/"),
        "sibling ../shared/sib.mjs should be rewritten into _mires_local/sibling/: {rewritten_primary}"
    );
    assert!(!rewritten_primary.contains("../shared/sib.mjs"));

    let pkg: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(published.package_json.as_ref().unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(pkg["peerDependencies"]["clsx"], "^2.1.1");
    assert_eq!(pkg["peerDependencies"]["tailwind-merge"], "^3.0.0");

    // Passes full verification including `node --check`.
    super::verify::verify_npm_package_full(&out_dir, true)
        .expect("plain ESM multi-hop package must pass full verification");
}

#[test]
fn npm_build_compiles_local_tsx_via_esbuild_preserves_use_client_sourcemap_css_and_packs() {
    let dir = crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-tsx-esbuild")
        .unwrap();
    let root = dir.path();
    let crate_dir = root.join("app");
    let src_dir = crate_dir.join("src");
    let deps = root.join("deps");
    let out_dir = root.join("dist");
    let mock_esbuild_dir = crate_dir.join("node_modules").join("esbuild");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&deps).unwrap();
    fs::create_dir_all(&mock_esbuild_dir).unwrap();

    // Vite-style tsconfig.json with `files: []` referencing `tsconfig.app.json`.
    fs::write(
        crate_dir.join("tsconfig.json"),
        r#"{"files": [], "references": [{"path": "./tsconfig.app.json"}]}"#,
    )
    .unwrap();
    fs::write(
        crate_dir.join("tsconfig.app.json"),
        r#"{"compilerOptions": {"baseUrl": ".", "paths": {"@/*": ["./src/*"]}}}"#,
    )
    .unwrap();
    fs::write(
        crate_dir.join("package.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "name": "vite-host",
            "dependencies": {
                "react": "19.3.1",
                "class-variance-authority": "^0.7.1",
                "clsx": "^2.1.1",
                "tailwind-merge": "^3.0.0",
                "radix-ui": "^1.4.0"
            },
            "devDependencies": {
                "tailwindcss": "^4.1.0"
            }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        src_dir.join("button.tsx"),
        "import { cn } from \"./cn\";\nexport function Button() { return cn('btn'); }\n",
    )
    .unwrap();
    fs::write(
        src_dir.join("cn.ts"),
        "import { clsx } from \"clsx\";\nimport { twMerge } from \"tailwind-merge\";\nexport function cn(...x: string[]) { return twMerge(clsx(x)); }\n",
    )
    .unwrap();

    // Realistic mock `esbuild` validating options passed by `local_bundle.cjs` and writing valid ESM + CSS + metafile.
    fs::write(
        mock_esbuild_dir.join("package.json"),
        r#"{"name": "esbuild", "main": "index.js"}"#,
    )
    .unwrap();
    fs::write(
        mock_esbuild_dir.join("index.js"),
        r#"
const fs = require("fs");
const path = require("path");
exports.build = async function build(opts) {
  if (!opts.bundle || !opts.splitting || opts.format !== "esm" || opts.jsx !== "automatic" || opts.packages !== "external") {
    throw new Error("unexpected esbuild options: " + JSON.stringify(opts));
  }
  if (!opts.tsconfig || !opts.tsconfig.endsWith("tsconfig.app.json")) {
    throw new Error("expected Vite tsconfig.app.json to be resolved, got: " + opts.tsconfig);
  }
  fs.mkdirSync(opts.outdir, { recursive: true });
  const entryName = Object.keys(opts.entryPoints)[0];
  const entryInput = opts.entryPoints[entryName];
  const cnInput = path.join(path.dirname(entryInput), "cn.ts");
  const entryOutAbs = path.join(opts.outdir, entryName + ".mjs");
  const chunkOutAbs = path.join(opts.outdir, "chunk-cn-abc123.mjs");
  const cssOutAbs = path.join(opts.outdir, entryName + ".css");
  fs.writeFileSync(chunkOutAbs, 'import { clsx } from "clsx";\nimport { twMerge } from "tailwind-merge";\nexport function cn(...x) { return twMerge(clsx(x)); }\n');
  fs.writeFileSync(entryOutAbs, 'import { jsx } from "react/jsx-runtime";\nimport { cva } from "class-variance-authority";\nimport { Slot } from "radix-ui";\nimport { cn } from "./chunk-cn-abc123.mjs";\nexport function Button() { return jsx(Slot, { className: cn(cva("")()) }); }\n');
  fs.writeFileSync(cssOutAbs, ".btn { display: inline-flex; }\n");
  const rel = (p) => path.relative(opts.absWorkingDir, p).replace(/\\/g, "/");
  return {
    metafile: {
      inputs: {
        [rel(entryInput)]: {
          imports: [
            { path: rel(cnInput), original: "./cn", external: false },
            { path: "class-variance-authority", original: "class-variance-authority", external: true },
            { path: "radix-ui", original: "radix-ui", external: true },
            { path: "react/jsx-runtime", original: "react/jsx-runtime", external: true }
          ]
        },
        [rel(cnInput)]: {
          imports: [
            { path: "clsx", original: "clsx", external: true },
            { path: "tailwind-merge", original: "tailwind-merge", external: true }
          ]
        }
      },
      outputs: {
        [rel(entryOutAbs)]: {
          entryPoint: rel(entryInput),
          imports: [
            { path: "react/jsx-runtime", external: true },
            { path: "class-variance-authority", external: true },
            { path: "radix-ui", external: true },
            { path: rel(chunkOutAbs), external: false }
          ]
        },
        [rel(chunkOutAbs)]: {
          imports: [
            { path: "clsx", external: true },
            { path: "tailwind-merge", external: true }
          ]
        },
        [rel(cssOutAbs)]: {
          imports: []
        }
      }
    }
  };
};
"#,
    )
    .unwrap();

    let primary_js = concat!(
        "import { jsx } from \"react/jsx-runtime\";\n",
        "import { Button } from \"./src/button.tsx\";\n",
        "const literalHint = \"./src/button.tsx\";\n",
        "export function App() { return jsx(Button, { title: literalHint }); }\n",
        "//# sourceMappingURL=vite_host-1234.map\n",
    );
    let raw_artifact = deps.join("vite_host-1234");
    let uplifted = root.join("vite_host.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();
    fs::write(
        deps.join("vite_host-1234.map"),
        r#"{"version":3,"file":"vite_host-1234","sources":["src/lib.rs"],"mappings":"AAAA;AACA;AACA;AACA"}"#,
    )
    .unwrap();
    fs::write(
        deps.join("vite_host-1234.d.ts"),
        "export declare function App(): unknown;\n",
    )
    .unwrap();

    let mut primary_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    primary_art.imports = BTreeMap::from([
        ("react/jsx-runtime".to_owned(), None),
        ("./src/button.tsx".to_owned(), None),
    ]);
    let manifest = test_manifest(
        BTreeMap::from([(
            "vite_host".to_owned(),
            test_entry(EntryKind::Entry, "vite_host-1234"),
        )]),
        BTreeMap::from([("vite_host-1234".to_owned(), primary_art)]),
    );
    fs::write(
        deps.join("vite_host-1234.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir.clone());
    ctx.workspace_root = root.to_path_buf();
    ctx.package.name = "vite-host".to_owned();
    ctx.package.manifest_dir = crate_dir;
    ctx.config.use_client = crate::cli::UseClientMode::Always;
    ctx.config.source_map = true;
    ctx.config.dts = true;
    ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    let published = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact))
        .expect("local TSX bundling with esbuild must succeed");

    // 1. Primary JS preserved `"use client";`, exact line count, sourceMappingURL, and code string literal.
    let emitted_js = fs::read_to_string(out_dir.join("vite_host.mjs")).unwrap();
    assert!(emitted_js.starts_with("\"use client\";\n"), "{emitted_js}");
    assert!(
        emitted_js.contains("import { Button } from \"./_mires_local/button.mjs\";"),
        "{emitted_js}"
    );
    assert!(
        emitted_js.contains("const literalHint = \"./src/button.tsx\";"),
        "non-import string literal must remain untouched: {emitted_js}"
    );
    assert!(emitted_js.ends_with("//# sourceMappingURL=vite_host.mjs.map\n"));
    // +1 line from prepended `"use client";\n`, zero lines added/removed by specifier rewrite.
    assert_eq!(emitted_js.lines().count(), primary_js.lines().count() + 1);

    // 2. Source map was shifted by 1 line for `"use client"` and updated to `vite_host.mjs`.
    let map_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("vite_host.mjs.map")).unwrap())
            .unwrap();
    assert_eq!(map_val["file"], "vite_host.mjs");
    assert_eq!(map_val["mappings"], ";AAAA;AACA;AACA;AACA");

    // 3. Zero raw `.ts`/`.tsx` files shipped; compiled outputs + CSS + transitive peers recorded.
    assert!(!out_dir.join("src").join("button.tsx").exists());
    assert!(out_dir.join("_mires_local").join("button.mjs").is_file());
    assert!(out_dir
        .join("_mires_local")
        .join("chunk-cn-abc123.mjs")
        .is_file());
    assert!(out_dir.join("_mires_local").join("button.css").is_file());

    let pkg: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(published.package_json.as_ref().unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(pkg["sideEffects"], serde_json::json!(["*.css"]));
    assert_eq!(pkg["exports"]["./styles.css"], "./_mires_local/button.css");
    assert_eq!(
        pkg["peerDependencies"]["class-variance-authority"],
        "^0.7.1"
    );
    assert_eq!(pkg["peerDependencies"]["clsx"], "^2.1.1");
    assert_eq!(pkg["peerDependencies"]["radix-ui"], "^1.4.0");
    assert_eq!(pkg["peerDependencies"]["react"], "^19.3.1");
    assert_eq!(pkg["peerDependencies"]["tailwind-merge"], "^3.0.0");

    // Dep files track both button.tsx and cn.ts.
    assert!(published
        .local_assets
        .iter()
        .any(|p| p.ends_with("button.tsx")));
    assert!(published.local_assets.iter().any(|p| p.ends_with("cn.ts")));

    // 4. Full verification + real `npm pack` + packed tarball verification all pass!
    super::verify::verify_npm_package_full(&out_dir, true).expect("full verification must pass");
    let tarball = super::verify::run_npm_pack(&out_dir).expect("npm pack must succeed");
    super::verify::verify_packed_tarball(&tarball, true)
        .expect("packed tarball verification must pass");
}

#[test]
fn npm_build_falls_back_to_rolldown_and_fails_closed_on_missing_bundler_or_unresolved_alias() {
    let dir =
        crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-tsx-rolldown")
            .unwrap();
    let root = dir.path();
    let crate_dir = root.join("app");
    let src_dir = crate_dir.join("src");
    let deps = root.join("deps");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&deps).unwrap();

    fs::write(
        crate_dir.join("package.json"),
        r#"{"dependencies": {"clsx": "^2.1.1", "react": "^19.0.0"}}"#,
    )
    .unwrap();
    fs::write(
        crate_dir.join("tsconfig.json"),
        r#"{"compilerOptions": {"paths": {"@ui/*": ["./src/ui/*"]}}}"#,
    )
    .unwrap();
    fs::write(
        src_dir.join("widget.tsx"),
        "import { clsx } from \"clsx\";\nexport const Widget = () => clsx('w');\n",
    )
    .unwrap();

    let primary_js = "import { Widget } from \"./src/widget.tsx\";\nexport { Widget };\n";
    let raw_artifact = deps.join("app-1111");
    let uplifted = root.join("app.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();

    let mut primary_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    primary_art.imports = BTreeMap::from([("./src/widget.tsx".to_owned(), None)]);
    let manifest = test_manifest(
        BTreeMap::from([("app".to_owned(), test_entry(EntryKind::Entry, "app-1111"))]),
        BTreeMap::from([("app-1111".to_owned(), primary_art)]),
    );
    fs::write(
        deps.join("app-1111.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    // 1. Neither `esbuild` nor `rolldown` installed -> fail closed with actionable error.
    let out_no_bundler = root.join("dist-none");
    let mut ctx_none = sample_context(out_no_bundler.clone());
    ctx_none.workspace_root = root.to_path_buf();
    ctx_none.package.name = "app".to_owned();
    ctx_none.package.manifest_dir = crate_dir.clone();
    ctx_none.config.source_map = false;
    ctx_none.config.dts = false;
    ctx_none.config.npm = Some(metadata::ResolvedNpmConfig::default());

    let missing_err = publish_artifacts(&ctx_none, &toolchain, &uplifted, Some(&raw_artifact))
        .expect_err("missing esbuild/rolldown must fail closed")
        .to_string();
    assert!(missing_err.contains("esbuild"), "{missing_err}");
    assert!(missing_err.contains(".mjs"), "{missing_err}");
    assert!(!out_no_bundler.join("package.json").exists());

    // 2. Unresolved `@ui/button` alias from Rust code fails loudly (never invented as `*` peer!).
    let bad_alias_raw = deps.join("alias-1111");
    let bad_alias_uplifted = root.join("alias.wasm");
    let bad_alias_js = "import { Button } from \"@ui/button\";\nexport { Button };\n";
    fs::write(&bad_alias_raw, bad_alias_js).unwrap();
    fs::write(&bad_alias_uplifted, bad_alias_js).unwrap();
    let mut bad_art = test_artifact(ArtifactKind::Program, bad_alias_js.len() as u64, zero_sha());
    bad_art.imports = BTreeMap::from([("@ui/button".to_owned(), None)]);
    let bad_manifest = test_manifest(
        BTreeMap::from([(
            "alias".to_owned(),
            test_entry(EntryKind::Entry, "alias-1111"),
        )]),
        BTreeMap::from([("alias-1111".to_owned(), bad_art)]),
    );
    fs::write(
        deps.join("alias-1111.artifacts.json"),
        serde_json::to_vec_pretty(&bad_manifest).unwrap(),
    )
    .unwrap();
    let alias_err = publish_artifacts(
        &ctx_none,
        &toolchain,
        &bad_alias_uplifted,
        Some(&bad_alias_raw),
    )
    .expect_err("unresolved @ui/button alias must fail closed")
    .to_string();
    assert!(alias_err.contains("@ui/button"), "{alias_err}");
    assert!(alias_err.contains("tsconfig.json"), "{alias_err}");

    // 3. Install mock `rolldown` (no `esbuild`) and verify fallback succeeds end-to-end.
    let mock_rolldown = crate_dir.join("node_modules").join("rolldown");
    fs::create_dir_all(&mock_rolldown).unwrap();
    fs::write(
        mock_rolldown.join("package.json"),
        r#"{"name": "rolldown", "main": "index.js"}"#,
    )
    .unwrap();
    fs::write(
        mock_rolldown.join("index.js"),
        r#"
const fs = require("fs");
const path = require("path");
exports.rolldown = async function rolldown(opts) {
  const entryName = Object.keys(opts.input)[0];
  const entryFile = opts.input[entryName];
  return {
    async write(outOpts) {
      fs.mkdirSync(outOpts.dir, { recursive: true });
      const fileName = entryName + ".mjs";
      fs.writeFileSync(path.join(outOpts.dir, fileName), 'import { clsx } from "clsx";\nexport const Widget = () => clsx("w");\n');
      return {
        output: [{
          type: "chunk",
          isEntry: true,
          name: entryName,
          fileName,
          facadeModuleId: entryFile,
          modules: { [entryFile]: {} },
          imports: ["clsx"],
          dynamicImports: []
        }]
      };
    },
    async close() {}
  };
};
"#,
    )
    .unwrap();

    let out_rolldown = root.join("dist-rolldown");
    let mut ctx_rolldown = sample_context(out_rolldown.clone());
    ctx_rolldown.workspace_root = root.to_path_buf();
    ctx_rolldown.package.name = "app".to_owned();
    ctx_rolldown.package.manifest_dir = crate_dir.clone();
    ctx_rolldown.config.source_map = false;
    ctx_rolldown.config.dts = false;
    ctx_rolldown.config.npm = Some(metadata::ResolvedNpmConfig::default());

    let pub_rolldown = publish_artifacts(&ctx_rolldown, &toolchain, &uplifted, Some(&raw_artifact))
        .expect("rolldown fallback must succeed");
    let pkg: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(pub_rolldown.package_json.as_ref().unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(pkg["peerDependencies"]["clsx"], "^2.1.1");
    super::verify::verify_npm_package_full(&out_rolldown, true)
        .expect("rolldown-bundled package must pass full verification");

    // 4. Mock `rolldown` emitting an unresolved `@ui/button` import inside TSX fails loudly with import chain.
    fs::write(
        mock_rolldown.join("index.js"),
        r#"
const fs = require("fs");
const path = require("path");
exports.rolldown = async function rolldown(opts) {
  const entryName = Object.keys(opts.input)[0];
  const entryFile = opts.input[entryName];
  for (const p of opts.plugins || []) {
    if (p.resolveId) p.resolveId("@ui/button", entryFile);
  }
  return {
    async write(outOpts) {
      fs.mkdirSync(outOpts.dir, { recursive: true });
      const fileName = entryName + ".mjs";
      fs.writeFileSync(path.join(outOpts.dir, fileName), 'import { Button } from "@ui/button";\nexport const Widget = Button;\n');
      return {
        output: [{
          type: "chunk",
          isEntry: true,
          name: entryName,
          fileName,
          facadeModuleId: entryFile,
          modules: { [entryFile]: {} },
          imports: ["@ui/button"],
          dynamicImports: []
        }]
      };
    },
    async close() {}
  };
};
"#,
    )
    .unwrap();

    let out_bad_tsx_alias = root.join("dist-bad-tsx-alias");
    let mut ctx_bad = sample_context(out_bad_tsx_alias.clone());
    ctx_bad.workspace_root = root.to_path_buf();
    ctx_bad.package.name = "app".to_owned();
    ctx_bad.package.manifest_dir = crate_dir;
    ctx_bad.config.source_map = false;
    ctx_bad.config.dts = false;
    ctx_bad.config.npm = Some(metadata::ResolvedNpmConfig::default());

    let tsx_alias_err = publish_artifacts(&ctx_bad, &toolchain, &uplifted, Some(&raw_artifact))
        .expect_err("unresolved @ui/button inside TSX must fail loudly")
        .to_string();
    assert!(tsx_alias_err.contains("@ui/button"), "{tsx_alias_err}");
    assert!(
        tsx_alias_err.contains("./src/widget.tsx"),
        "{tsx_alias_err}"
    );
    assert!(!out_bad_tsx_alias.join("package.json").exists());
}

#[test]
fn detects_zero_exports_and_formats_warning_and_tailwind_v4_hint() {
    let dir = crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-zero-export")
        .unwrap();
    let zero_js = dir.path().join("bin_only.mjs");
    fs::write(&zero_js, "function main() { console.log('hi'); }\n").unwrap();
    assert!(super::publish::detect_zero_exports(&zero_js, None));

    let exported_js = dir.path().join("with_export.mjs");
    fs::write(&exported_js, "export function greet() { return 'hi'; }\n").unwrap();
    assert!(!super::publish::detect_zero_exports(&exported_js, None));

    let warn = super::publish::format_zero_export_warning("hello-bin", "hello_bin.mjs");
    assert!(warn.contains("0 exports"), "{warn}");
    assert!(warn.contains("#[js_export]"), "{warn}");
    assert!(warn.contains("#[component(export)]"), "{warn}");

    // Tailwind CSS v4 hint triggers only when React is imported AND tailwind is present.
    let js_dir = dir.path().join("web");
    fs::create_dir_all(&js_dir).unwrap();
    fs::write(
        js_dir.join("package.json"),
        r#"{"dependencies": {"react": "^19.0.0"}, "devDependencies": {"tailwindcss": "^4.0.0"}}"#,
    )
    .unwrap();
    let react_imports = vec!["react/jsx-runtime".to_owned()];
    let hint =
        super::publish::format_tailwind_v4_hint("@acme/ui", &react_imports, &[js_dir.as_path()])
            .expect("Tailwind v4 hint should be produced");
    assert!(
        hint.contains("@source \"../node_modules/@acme/ui\";"),
        "{hint}"
    );

    // No React import -> no Tailwind hint.
    assert!(super::publish::format_tailwind_v4_hint(
        "@acme/ui",
        &["lodash-es".to_owned()],
        &[js_dir.as_path()],
    )
    .is_none());

    // No Tailwind in package.json -> no Tailwind hint.
    let no_tw = dir.path().join("no-tw");
    fs::create_dir_all(&no_tw).unwrap();
    fs::write(
        no_tw.join("package.json"),
        r#"{"dependencies": {"react": "^19.0.0"}}"#,
    )
    .unwrap();
    assert!(super::publish::format_tailwind_v4_hint(
        "@acme/ui",
        &react_imports,
        &[no_tw.as_path()],
    )
    .is_none());
}

#[test]
fn publish_primary_js_is_react_aware_for_pure_and_dev_esm_crates() {
    let dir = crate::util::TempDirGuard::create_unique(
        &env::temp_dir(),
        "cargo-mires-react-aware-primary",
    )
    .unwrap();
    let root = dir.path();
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    // 1. Single-entry `use_client = true` with third-party hooks (e.g. `@tanstack/react-query`,
    //    `zustand`, `swr`, or a local context module) — and NO mixed RSC split — unconditionally
    //    emits `"use client";\n` and shifts its source map (restored v0.2.2 semantics).
    {
        let deps = root.join("third_party_deps");
        let out_dir = root.join("third_party_dist");
        fs::create_dir_all(&deps).unwrap();
        let primary_js = concat!(
            "import { useQuery } from \"@tanstack/react-query\";\n",
            "export function useProfile() { return useQuery({ queryKey: ['me'] }); }\n",
            "//# sourceMappingURL=query_app-1111.map\n",
        );
        let raw_artifact = deps.join("query_app-1111");
        let uplifted = root.join("query_app.wasm");
        fs::write(&raw_artifact, primary_js).unwrap();
        fs::write(&uplifted, primary_js).unwrap();
        fs::write(
            deps.join("query_app-1111.map"),
            r#"{"version":3,"file":"query_app-1111","sources":["src/lib.rs"],"mappings":"AAAA;AACA"}"#,
        )
        .unwrap();

        let mut ctx = sample_context(out_dir.clone());
        ctx.workspace_root = root.to_path_buf();
        ctx.config.use_client = crate::cli::UseClientMode::Always;
        ctx.config.source_map = true;
        ctx.config.dts = false;

        publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
        let emitted = fs::read_to_string(out_dir.join("query_app.mjs")).unwrap();
        assert!(
            emitted.starts_with("\"use client\";\n"),
            "single-entry third-party-hook crate with use_client=true must emit use client:\n{emitted}"
        );
        let map: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out_dir.join("query_app.mjs.map")).unwrap())
                .unwrap();
        assert_eq!(map["mappings"], ";AAAA;AACA");
    }

    // 2. React client crate under `--dev-esm` (React import lives inside `.parts/globals.mjs`):
    //    `publish_primary_js` walks `.parts/` and prepends `"use client";\n`.
    {
        let deps = root.join("dev_react_deps");
        let raw_parts = deps.join("dev_ui-2222.parts");
        let out_dir = root.join("dev_react_dist");
        fs::create_dir_all(&raw_parts).unwrap();
        let primary_js = concat!(
            "import { CounterPanel } from \"./dev_ui-2222.parts/p_dev_ui_00.mjs\";\n",
            "export { CounterPanel };\n",
        );
        let raw_artifact = deps.join("dev_ui-2222");
        let uplifted = root.join("dev_ui.wasm");
        fs::write(&raw_artifact, primary_js).unwrap();
        fs::write(&uplifted, primary_js).unwrap();
        fs::write(
            raw_parts.join("p_dev_ui_00.mjs"),
            "import { $__ext_useState } from \"./globals.mjs\";\nexport function CounterPanel() { return $__ext_useState(0); }\n",
        )
        .unwrap();
        fs::write(
            raw_parts.join("globals.mjs"),
            "import { useState as $__ext_useState } from \"react\";\nexport { $__ext_useState };\n",
        )
        .unwrap();

        let mut ctx = sample_context(out_dir.clone());
        ctx.workspace_root = root.to_path_buf();
        ctx.config.use_client = crate::cli::UseClientMode::Always;
        ctx.config.source_map = false;
        ctx.config.dts = false;
        ctx.config.mode = BuildMode::Dev {
            cargo_release: false,
            dev_esm: true,
        };

        publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
        let emitted = fs::read_to_string(out_dir.join("dev_ui.mjs")).unwrap();
        assert!(
            emitted.starts_with("\"use client\";\n"),
            "dev-esm React entry must receive use client:\n{emitted}"
        );
    }

    // 3. SSR crate importing `react-dom/server` inside `.parts/` must NEVER receive `"use client";`.
    {
        let deps = root.join("dev_ssr_deps");
        let raw_parts = deps.join("dev_ssr-3333.parts");
        let out_dir = root.join("dev_ssr_dist");
        fs::create_dir_all(&raw_parts).unwrap();
        let primary_js = concat!(
            "import { renderSsr } from \"./dev_ssr-3333.parts/p_dev_ssr_00.mjs\";\n",
            "export { renderSsr };\n",
        );
        let raw_artifact = deps.join("dev_ssr-3333");
        let uplifted = root.join("dev_ssr.wasm");
        fs::write(&raw_artifact, primary_js).unwrap();
        fs::write(&uplifted, primary_js).unwrap();
        fs::write(
            raw_parts.join("p_dev_ssr_00.mjs"),
            "import { renderToString } from \"react-dom/server\";\nexport function renderSsr(el) { return renderToString(el); }\n",
        )
        .unwrap();

        let mut ctx = sample_context(out_dir.clone());
        ctx.workspace_root = root.to_path_buf();
        ctx.config.use_client = crate::cli::UseClientMode::Always;
        ctx.config.source_map = false;
        ctx.config.dts = false;
        ctx.config.mode = BuildMode::Dev {
            cargo_release: false,
            dev_esm: true,
        };

        publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
        let emitted = fs::read_to_string(out_dir.join("dev_ssr.mjs")).unwrap();
        assert!(
            !emitted.contains("use client"),
            "SSR crate importing react-dom/server must NOT receive use client:\n{emitted}"
        );
    }
}

#[test]
fn publish_mixed_rsc_barrel_preserves_client_boundary_and_npm_verification() {
    let dir =
        crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-mixed-rsc-barrel")
            .unwrap();
    let root = dir.path();
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    // Mixed RSC barrel (`mixed_demo.mjs` re-exporting `./mixed_demo.client.mjs` + stale `.parts/`
    // dir on disk + `mixed_demo.client.mjs` already starting with `"use client";\n` + `shared.mjs`
    // + `--npm` packaging & full static + `node --check` verification).
    {
        let deps = root.join("mixed_deps");
        let stale_parts = deps.join("mixed_demo-4444.parts");
        let out_dir = root.join("mixed_dist");
        fs::create_dir_all(&stale_parts).unwrap();
        fs::write(
            stale_parts.join("globals.mjs"),
            "import { useState } from \"react\";\nexport { useState };\n",
        )
        .unwrap();

        let primary_js = concat!(
            "import { helper } from \"./shared.mjs\";\n",
            "export function computeTax(x) { return helper(x); }\n",
            "export { CounterPanel } from \"./mixed_demo.client.mjs\";\n",
            "//# sourceMappingURL=mixed_demo-4444.map\n",
        );
        let client_js = concat!(
            "\"use client\";\n",
            "import { useState } from \"react\";\n",
            "import { helper } from \"./shared.mjs\";\n",
            "export function CounterPanel() { return useState(helper(1)); }\n",
            "//# sourceMappingURL=mixed_demo.client.mjs.map\n",
        );
        let shared_js = "export function helper(x) { return x + 1; }\n";
        let unified_dts = concat!(
            "export declare function computeTax(x: number): number;\n",
            "export declare function CounterPanel(): unknown;\n",
        );

        let raw_artifact = deps.join("mixed_demo-4444");
        let uplifted = root.join("mixed_demo.wasm");
        fs::write(&raw_artifact, primary_js).unwrap();
        fs::write(&uplifted, primary_js).unwrap();
        fs::write(
            deps.join("mixed_demo-4444.map"),
            r#"{"version":3,"file":"mixed_demo-4444","sources":["src/lib.rs"],"mappings":"AAAA;AACA"}"#,
        )
        .unwrap();
        fs::write(deps.join("mixed_demo-4444.d.ts"), unified_dts).unwrap();
        fs::write(deps.join("mixed_demo.client.mjs"), client_js).unwrap();
        fs::write(
            deps.join("mixed_demo.client.mjs.map"),
            r#"{"version":3,"file":"mixed_demo.client.mjs","sources":["src/lib.rs"],"mappings":";AAAA;AACA"}"#,
        )
        .unwrap();
        fs::write(deps.join("shared.mjs"), shared_js).unwrap();

        let mut primary_art =
            test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
        primary_art.source_map = Some("mixed_demo-4444.map".to_owned());
        primary_art.declarations = Some("mixed_demo-4444.d.ts".to_owned());
        primary_art.imports = BTreeMap::from([
            ("./shared.mjs".to_owned(), Some("shared.mjs".to_owned())),
            (
                "./mixed_demo.client.mjs".to_owned(),
                Some("mixed_demo.client.mjs".to_owned()),
            ),
        ]);
        primary_art.exports = BTreeSet::from(["computeTax".to_owned(), "CounterPanel".to_owned()]);

        let mut client_art = test_artifact(
            ArtifactKind::Program,
            client_js.len() as u64,
            mires_config::sha256_bytes(client_js.as_bytes()),
        );
        client_art.source_map = Some("mixed_demo.client.mjs.map".to_owned());
        client_art.imports = BTreeMap::from([
            ("react".to_owned(), None),
            ("./shared.mjs".to_owned(), Some("shared.mjs".to_owned())),
        ]);
        client_art.exports = BTreeSet::from(["CounterPanel".to_owned()]);

        let shared_art = test_artifact(
            ArtifactKind::Program,
            shared_js.len() as u64,
            mires_config::sha256_bytes(shared_js.as_bytes()),
        );

        let manifest = test_manifest(
            BTreeMap::from([
                (
                    "mixed_demo.client".to_owned(),
                    test_entry(EntryKind::Shared, "mixed_demo.client.mjs"),
                ),
                (
                    "shared".to_owned(),
                    test_entry(EntryKind::Shared, "shared.mjs"),
                ),
            ]),
            BTreeMap::from([
                ("mixed_demo-4444".to_owned(), primary_art),
                (
                    "mixed_demo-4444.map".to_owned(),
                    test_artifact(ArtifactKind::SourceMap, 64, zero_sha()),
                ),
                (
                    "mixed_demo-4444.d.ts".to_owned(),
                    test_artifact(
                        ArtifactKind::Declarations,
                        unified_dts.len() as u64,
                        zero_sha(),
                    ),
                ),
                ("mixed_demo.client.mjs".to_owned(), client_art),
                (
                    "mixed_demo.client.mjs.map".to_owned(),
                    test_artifact(ArtifactKind::SourceMap, 64, zero_sha()),
                ),
                ("shared.mjs".to_owned(), shared_art),
            ]),
        );
        fs::write(
            deps.join("mixed_demo-4444.artifacts.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let mut ctx = sample_context(out_dir.clone());
        ctx.workspace_root = root.to_path_buf();
        ctx.package.name = "mixed-demo".to_owned();
        ctx.config.use_client = crate::cli::UseClientMode::Always;
        ctx.config.source_map = true;
        ctx.config.dts = true;
        ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());

        let published = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact))
            .expect("mixed RSC npm publish must pass static verification");

        let emitted_barrel = fs::read_to_string(out_dir.join("mixed_demo.mjs")).unwrap();
        assert!(!emitted_barrel.contains("use client"));
        assert!(!out_dir.join("mixed_demo.parts").exists());

        let emitted_client = fs::read_to_string(out_dir.join("mixed_demo.client.mjs")).unwrap();
        assert!(emitted_client.starts_with("\"use client\";\n"));
        assert_eq!(emitted_client.matches("\"use client\"").count(), 1);

        let client_map: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(out_dir.join("mixed_demo.client.mjs.map")).unwrap(),
        )
        .unwrap();
        assert_eq!(client_map["mappings"], ";AAAA;AACA");

        let pkg: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(published.package_json.as_ref().unwrap()).unwrap(),
        )
        .unwrap();
        let files: Vec<&str> = pkg["files"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(serde_json::Value::as_str)
            .collect();
        assert!(files.contains(&"mixed_demo.mjs"), "{files:?}");
        assert!(files.contains(&"mixed_demo.client.mjs"), "{files:?}");
        assert!(files.contains(&"shared.mjs"), "{files:?}");
        assert!(files.contains(&"mixed_demo.d.mts"), "{files:?}");
        assert!(pkg["exports"].get("./mixed_demo.client").is_none(), "{pkg}");
        assert_eq!(pkg["peerDependencies"]["react"], ">=19");

        super::verify::verify_npm_package_full(&out_dir, true)
            .expect("mixed RSC npm package must pass full verification");
    }

    // Toggling `use_client` invalidates `link_fp` without invalidating `build_fp`.
    {
        let emit_args = vec!["js-profile=dev".to_owned()];
        let link_args = vec!["js-modules=esm".to_owned()];
        let fp_off = compute_link_fp(
            &toolchain,
            &link_args,
            &super::compile::effective_link_env_overrides(crate::cli::UseClientMode::Off),
        );
        let fp_auto = compute_link_fp(
            &toolchain,
            &link_args,
            &super::compile::effective_link_env_overrides(crate::cli::UseClientMode::Auto),
        );
        let fp_on = compute_link_fp(
            &toolchain,
            &link_args,
            &super::compile::effective_link_env_overrides(crate::cli::UseClientMode::Always),
        );
        assert_ne!(fp_off, fp_auto);
        assert_ne!(fp_off, fp_on);
        let build_fp = compute_build_fp(
            &toolchain,
            PanicMode::Unwind,
            &emit_args,
            &[],
            DEFAULT_DEV_CODEGEN_UNITS,
        );
        assert_eq!(
            build_fp,
            compute_build_fp(
                &toolchain,
                PanicMode::Unwind,
                &emit_args,
                &[],
                DEFAULT_DEV_CODEGEN_UNITS,
            )
        );
    }
}

#[test]
fn publish_use_client_never_tags_shared_or_shared_react_chunks() {
    let dir = crate::util::TempDirGuard::create_unique(
        &env::temp_dir(),
        "cargo-mires-shared-react-no-use-client",
    )
    .unwrap();
    let root = dir.path();
    let deps = root.join("deps");
    let out_dir = root.join("dist");
    fs::create_dir_all(&deps).unwrap();

    let primary_js = concat!(
        "import { shared_pure } from \"./shared.mjs\";\n",
        "export function computeTax(x) { return shared_pure(x); }\n",
        "export { Counter } from \"./app.client.mjs\";\n",
    );
    let shared_js = "export function shared_pure(x) { return x * 10; }\n";
    let shared_react_js = concat!(
        "import { useState } from \"react\";\n",
        "import { jsx } from \"react/jsx-runtime\";\n",
        "import { shared_pure } from \"./shared.mjs\";\n",
        "export function Counter(step) { return jsx(\"div\", { n: useState(shared_pure(step)) }); }\n",
        "//# sourceMappingURL=shared.react.mjs.map\n",
    );
    let client_js = concat!(
        "\"use client\";\n",
        "import { Counter } from \"./shared.react.mjs\";\n",
        "export { Counter };\n",
        "//# sourceMappingURL=app.client.mjs.map\n",
    );
    let modal_js = concat!(
        "import { jsx } from \"react/jsx-runtime\";\n",
        "export function Modal() { return jsx(\"dialog\", {}); }\n",
        "//# sourceMappingURL=modal.mjs.map\n",
    );
    let ssr_js = concat!(
        "import { renderToString } from \"react-dom/server\";\n",
        "import { Counter } from \"./shared.react.mjs\";\n",
        "export function renderSsr(step) { return renderToString(Counter(step)); }\n",
    );

    let raw_artifact = deps.join("app-5555");
    let uplifted = root.join("app.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();
    fs::write(deps.join("shared.mjs"), shared_js).unwrap();
    fs::write(deps.join("shared.react.mjs"), shared_react_js).unwrap();
    fs::write(
        deps.join("shared.react.mjs.map"),
        r#"{"version":3,"file":"shared.react.mjs","sources":["src/lib.rs"],"mappings":"AAAA;AACA"}"#,
    )
    .unwrap();
    fs::write(deps.join("app.client.mjs"), client_js).unwrap();
    fs::write(
        deps.join("app.client.mjs.map"),
        r#"{"version":3,"file":"app.client.mjs","sources":["src/lib.rs"],"mappings":";AAAA;AACA"}"#,
    )
    .unwrap();
    fs::write(deps.join("modal.mjs"), modal_js).unwrap();
    fs::write(
        deps.join("modal.mjs.map"),
        r#"{"version":3,"file":"modal.mjs","sources":["src/modal.rs"],"mappings":"AAAA"}"#,
    )
    .unwrap();
    fs::write(deps.join("ssr.mjs"), ssr_js).unwrap();

    let mut primary_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    primary_art.imports = BTreeMap::from([
        ("./shared.mjs".to_owned(), Some("shared.mjs".to_owned())),
        (
            "./app.client.mjs".to_owned(),
            Some("app.client.mjs".to_owned()),
        ),
    ]);
    let shared_art = test_artifact(ArtifactKind::Program, shared_js.len() as u64, zero_sha());
    let mut shared_react_art = test_artifact(
        ArtifactKind::Program,
        shared_react_js.len() as u64,
        zero_sha(),
    );
    shared_react_art.source_map = Some("shared.react.mjs.map".to_owned());
    shared_react_art.imports = BTreeMap::from([
        ("react".to_owned(), None),
        ("react/jsx-runtime".to_owned(), None),
        ("./shared.mjs".to_owned(), Some("shared.mjs".to_owned())),
    ]);
    let mut client_art = test_artifact(ArtifactKind::Program, client_js.len() as u64, zero_sha());
    client_art.source_map = Some("app.client.mjs.map".to_owned());
    client_art.imports = BTreeMap::from([(
        "./shared.react.mjs".to_owned(),
        Some("shared.react.mjs".to_owned()),
    )]);
    let mut modal_art = test_artifact(ArtifactKind::Program, modal_js.len() as u64, zero_sha());
    modal_art.source_map = Some("modal.mjs.map".to_owned());
    modal_art.imports = BTreeMap::from([("react/jsx-runtime".to_owned(), None)]);
    let mut ssr_art = test_artifact(ArtifactKind::Program, ssr_js.len() as u64, zero_sha());
    ssr_art.imports = BTreeMap::from([
        ("react-dom/server".to_owned(), None),
        (
            "./shared.react.mjs".to_owned(),
            Some("shared.react.mjs".to_owned()),
        ),
    ]);

    let manifest = test_manifest(
        BTreeMap::from([
            (
                "shared".to_owned(),
                test_entry(EntryKind::Shared, "shared.mjs"),
            ),
            (
                "shared.react".to_owned(),
                test_entry(EntryKind::Shared, "shared.react.mjs"),
            ),
            (
                "app.client".to_owned(),
                test_entry(EntryKind::Shared, "app.client.mjs"),
            ),
            (
                "modal".to_owned(),
                test_entry(EntryKind::Entry, "modal.mjs"),
            ),
            ("ssr".to_owned(), test_entry(EntryKind::Entry, "ssr.mjs")),
        ]),
        BTreeMap::from([
            ("app-5555".to_owned(), primary_art),
            ("shared.mjs".to_owned(), shared_art),
            ("shared.react.mjs".to_owned(), shared_react_art),
            (
                "shared.react.mjs.map".to_owned(),
                test_artifact(ArtifactKind::SourceMap, 64, zero_sha()),
            ),
            ("app.client.mjs".to_owned(), client_art),
            (
                "app.client.mjs.map".to_owned(),
                test_artifact(ArtifactKind::SourceMap, 64, zero_sha()),
            ),
            ("modal.mjs".to_owned(), modal_art),
            (
                "modal.mjs.map".to_owned(),
                test_artifact(ArtifactKind::SourceMap, 64, zero_sha()),
            ),
            ("ssr.mjs".to_owned(), ssr_art),
        ]),
    );
    fs::write(
        deps.join("app-5555.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir.clone());
    ctx.workspace_root = root.to_path_buf();
    ctx.config.use_client = crate::cli::UseClientMode::Always;
    ctx.config.source_map = true;
    ctx.config.dts = false;
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();

    // `shared.mjs` and `shared.react.mjs` MUST stay free of `"use client";` (and unshifted map).
    let emitted_shared = fs::read_to_string(out_dir.join("shared.mjs")).unwrap();
    assert!(
        !emitted_shared.contains("use client"),
        "shared.mjs must never get use client:\n{emitted_shared}"
    );
    let emitted_shared_react = fs::read_to_string(out_dir.join("shared.react.mjs")).unwrap();
    assert!(
        !emitted_shared_react.contains("use client"),
        "shared.react.mjs must never get use client (SSR imports it directly):\n{emitted_shared_react}"
    );
    let shared_react_map: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("shared.react.mjs.map")).unwrap())
            .unwrap();
    assert_eq!(shared_react_map["mappings"], "AAAA;AACA");

    // `<crate>.client.mjs` keeps its single `"use client";\n` from `mires-link` intact.
    let emitted_client = fs::read_to_string(out_dir.join("app.client.mjs")).unwrap();
    assert!(emitted_client.starts_with("\"use client\";\n"));
    assert_eq!(emitted_client.matches("\"use client\"").count(), 1);
    let client_map: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("app.client.mjs.map")).unwrap())
            .unwrap();
    assert_eq!(client_map["mappings"], ";AAAA;AACA");

    // Manual React `EntryKind::Entry` chunk gets `"use client";\n` + shifted source map.
    let emitted_modal = fs::read_to_string(out_dir.join("modal.mjs")).unwrap();
    assert!(emitted_modal.starts_with("\"use client\";\n"));
    let modal_map: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("modal.mjs.map")).unwrap()).unwrap();
    assert_eq!(modal_map["mappings"], ";AAAA");

    // `ssr.mjs` stays server-only with no `"use client";`.
    let emitted_ssr = fs::read_to_string(out_dir.join("ssr.mjs")).unwrap();
    assert!(!emitted_ssr.contains("use client"));
}

#[test]
fn npm_build_accepts_plain_react_crate_next_to_unrelated_tooling_package_json() {
    let dir = crate::util::TempDirGuard::create_unique(
        &env::temp_dir(),
        "cargo-mires-npm-unrelated-pkg-json",
    )
    .unwrap();
    let root = dir.path();
    let crate_dir = root.join("crates").join("ui");
    let deps = root.join("deps");
    let out_dir = root.join("dist");
    fs::create_dir_all(&crate_dir).unwrap();
    fs::create_dir_all(&deps).unwrap();

    // Workspace root `package.json` only lists formatter/linter tooling (NO react/lucide-react).
    fs::write(
        root.join("package.json"),
        r#"{"devDependencies": {"prettier": "^3.4.0", "eslint": "^9.0.0"}}"#,
    )
    .unwrap();

    let primary_js = concat!(
        "import { useState } from \"react\";\n",
        "import { createRoot } from \"react-dom/client\";\n",
        "import { Check } from \"lucide-react\";\n",
        "export function App() { return [useState, createRoot, Check]; }\n",
    );
    let raw_artifact = deps.join("ui-1111");
    let uplifted = root.join("ui.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();

    let mut primary_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    primary_art.imports = BTreeMap::from([
        ("react".to_owned(), None),
        ("react-dom/client".to_owned(), None),
        ("lucide-react".to_owned(), None),
    ]);
    let manifest = test_manifest(
        BTreeMap::from([("ui".to_owned(), test_entry(EntryKind::Entry, "ui-1111"))]),
        BTreeMap::from([("ui-1111".to_owned(), primary_art)]),
    );
    fs::write(
        deps.join("ui-1111.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir);
    ctx.workspace_root = root.to_path_buf();
    ctx.package.name = "ui".to_owned();
    ctx.package.manifest_dir = crate_dir;
    ctx.config.source_map = false;
    ctx.config.dts = false;
    ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());

    let toolchain = sample_toolchain("dylib-1", "mires-link-1");
    let published = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact))
        .expect("bare npm imports must succeed beside unrelated prettier/eslint package.json");
    let pkg: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(published.package_json.as_ref().unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(pkg["peerDependencies"]["react"], ">=19");
    assert_eq!(pkg["peerDependencies"]["react-dom"], ">=19");
    assert_eq!(pkg["peerDependencies"]["lucide-react"], "*");
}

#[test]
fn npm_build_with_infer_peer_dependencies_false_passes_static_and_full_verify() {
    let dir =
        crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-infer-peers-false")
            .unwrap();
    let root = dir.path();
    let deps = root.join("deps");
    let out_dir = root.join("dist");
    fs::create_dir_all(&deps).unwrap();

    let primary_js =
        "import { Check } from \"lucide-react\";\nexport function Icon() { return Check; }\n";
    let raw_artifact = deps.join("icon-1111");
    let uplifted = root.join("icon.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();

    let mut primary_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    primary_art.imports = BTreeMap::from([("lucide-react".to_owned(), None)]);
    let manifest = test_manifest(
        BTreeMap::from([("icon".to_owned(), test_entry(EntryKind::Entry, "icon-1111"))]),
        BTreeMap::from([("icon-1111".to_owned(), primary_art)]),
    );
    fs::write(
        deps.join("icon-1111.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir.clone());
    ctx.workspace_root = root.to_path_buf();
    ctx.package.name = "icon".to_owned();
    ctx.package.manifest_dir = root.to_path_buf();
    ctx.config.source_map = false;
    ctx.config.dts = false;
    ctx.config.npm = Some(metadata::ResolvedNpmConfig {
        infer_peer_dependencies: false,
        ..metadata::ResolvedNpmConfig::default()
    });

    let toolchain = sample_toolchain("dylib-1", "mires-link-1");
    let published = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact))
        .expect("infer-peer-dependencies=false must publish cleanly");
    let pkg: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(published.package_json.as_ref().unwrap()).unwrap(),
    )
    .unwrap();
    assert!(pkg.get("peerDependencies").is_none(), "{pkg}");
    super::verify::verify_npm_package_full(&out_dir, false)
        .expect("full verification with require_declared_deps=false must pass");
}

#[test]
fn npm_build_supports_relative_out_dir_and_rolldown_jsx_preserve_override() {
    // Keep the fixture on the same volume as `cwd` so a relative path from `cwd` to `root/dist`
    // exists on Windows CI (where `TEMP` is often on `C:` while the checkout is on `D:`).
    let cwd = env::current_dir().unwrap();
    let base_tmp = env::var_os("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .filter(|p| p.components().next() == cwd.components().next())
        .unwrap_or_else(|| {
            let p = cwd.join("target").join("tmp");
            fs::create_dir_all(&p).unwrap();
            p
        });
    let dir =
        crate::util::TempDirGuard::create_unique(&base_tmp, "cargo-mires-rel-out-and-rolldown-jsx")
            .unwrap();
    let root = dir.path();
    let crate_dir = root.join("app");
    let src_dir = crate_dir.join("src");
    let mock_rolldown = crate_dir.join("node_modules").join("rolldown");
    let deps = root.join("deps");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&mock_rolldown).unwrap();
    fs::create_dir_all(&deps).unwrap();

    fs::write(
        crate_dir.join("tsconfig.json"),
        r#"{"compilerOptions": {"jsx": "preserve"}}"#,
    )
    .unwrap();
    fs::write(
        src_dir.join("badge.tsx"),
        "export function Badge() { return <span>ok</span>; }\n",
    )
    .unwrap();

    // Mock rolldown that enforces BOTH:
    // 1. `cwd` and `outOpts.dir` are absolute even when `--out-dir` was relative (`dist`),
    // 2. `transform.jsx.runtime === "automatic"` and `checks.configurationFieldConflict === false`
    //    even when `tsconfig.json` specifies `"jsx": "preserve"`.
    fs::write(
        mock_rolldown.join("package.json"),
        r#"{"name": "rolldown", "main": "index.js"}"#,
    )
    .unwrap();
    fs::write(
        mock_rolldown.join("index.js"),
        r#"
const fs = require("fs");
const path = require("path");
exports.rolldown = async function rolldown(opts) {
  if (!path.isAbsolute(opts.cwd)) {
    throw new Error("expected absolute cwd, got: " + opts.cwd);
  }
  const hasAutoJsx = opts.transform && opts.transform.jsx && opts.transform.jsx.runtime === "automatic";
  const disablesConflict = opts.checks && opts.checks.configurationFieldConflict === false;
  const entryName = Object.keys(opts.input)[0];
  const entryFile = opts.input[entryName];
  return {
    async write(outOpts) {
      if (!path.isAbsolute(outOpts.dir)) {
        throw new Error("expected absolute output dir, got: " + outOpts.dir);
      }
      fs.mkdirSync(outOpts.dir, { recursive: true });
      const fileName = entryName + ".mjs";
      const code = hasAutoJsx && disablesConflict
        ? 'import { jsx } from "react/jsx-runtime";\nexport function Badge() { return jsx("span", { children: "ok" }); }\n'
        : 'export function Badge() { return <span>raw-jsx-leak</span>; }\n';
      fs.writeFileSync(path.join(outOpts.dir, fileName), code);
      return {
        output: [{
          type: "chunk",
          isEntry: true,
          name: entryName,
          fileName,
          facadeModuleId: entryFile,
          modules: { [entryFile]: {} },
          imports: hasAutoJsx && disablesConflict ? ["react/jsx-runtime"] : [],
          dynamicImports: []
        }]
      };
    },
    async close() {}
  };
};
"#,
    )
    .unwrap();

    let primary_js = "import { Badge } from \"./src/badge.tsx\";\nexport { Badge };\n";
    let raw_artifact = deps.join("app-1111");
    let uplifted = root.join("app.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();
    let mut primary_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    primary_art.imports = BTreeMap::from([("./src/badge.tsx".to_owned(), None)]);
    let manifest = test_manifest(
        BTreeMap::from([("app".to_owned(), test_entry(EntryKind::Entry, "app-1111"))]),
        BTreeMap::from([("app-1111".to_owned(), primary_art)]),
    );
    fs::write(
        deps.join("app-1111.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    // Compute a genuine relative PathBuf from current working dir to `root/dist` without mutating
    // process CWD (safe under parallel `cargo test`).
    let cwd = env::current_dir().unwrap();
    let abs_out = root.join("dist");
    let rel_out = {
        let cwd_comps: Vec<_> = cwd.components().collect();
        let out_comps: Vec<_> = abs_out.components().collect();
        let common = cwd_comps
            .iter()
            .zip(out_comps.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let mut rel = PathBuf::new();
        for _ in common..cwd_comps.len() {
            rel.push("..");
        }
        for c in &out_comps[common..] {
            rel.push(c.as_os_str());
        }
        rel
    };
    assert!(rel_out.is_relative(), "expected relative path: {rel_out:?}");

    let mut ctx = sample_context(rel_out);
    ctx.workspace_root = root.to_path_buf();
    ctx.package.name = "app".to_owned();
    ctx.package.manifest_dir = crate_dir.clone();
    ctx.config.source_map = false;
    ctx.config.dts = false;
    ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());

    let toolchain = sample_toolchain("dylib-1", "mires-link-1");
    publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact))
        .expect("relative out_dir + rolldown with tsconfig jsx=preserve must succeed");

    let bundled = fs::read_to_string(abs_out.join("_mires_local").join("badge.mjs")).unwrap();
    assert!(
        !bundled.contains("<span>") && bundled.contains("jsx("),
        "bundled output must contain valid JS with zero raw JSX:\n{bundled}"
    );
    super::verify::verify_npm_package_full(&abs_out, true)
        .expect("bundled output must pass node --check and full verification");

    // Also run `local_bundle.cjs` directly with literal relative `"outDir": "dist/_mires_local"`
    // from `crate_dir` as CWD to verify `local_bundle.cjs`'s own `path.resolve(config.outDir)` fix!
    let direct_cfg = root.join("direct-bundle.json");
    fs::write(
        &direct_cfg,
        serde_json::to_vec(&serde_json::json!({
            "entries": [{
                "name": "badge",
                "inputPath": src_dir.join("badge.tsx").to_string_lossy(),
                "specifiers": ["./src/badge.tsx"]
            }],
            "outDir": "dist/_mires_local",
            "searchDirs": [crate_dir.to_string_lossy()],
            "tsconfigDirs": [crate_dir.to_string_lossy()],
            "allowedRoots": [root.to_string_lossy()],
            "declaredPackages": []
        }))
        .unwrap(),
    )
    .unwrap();
    let script_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join("build_cmd")
        .join("local_bundle.cjs");
    let out = std::process::Command::new("node")
        .arg(&script_path)
        .arg(&direct_cfg)
        .current_dir(&crate_dir)
        .output()
        .expect("run local_bundle.cjs");
    assert!(
        out.status.success(),
        "local_bundle.cjs failed on literal relative outDir:\nstderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(crate_dir
        .join("dist")
        .join("_mires_local")
        .join("badge.mjs")
        .is_file());
}

#[test]
fn npm_build_wraps_cjs_named_exports_and_promotes_colliding_plain_helpers() {
    let dir = crate::util::TempDirGuard::create_unique(
        &env::temp_dir(),
        "cargo-mires-cjs-and-plain-collision",
    )
    .unwrap();
    let root = dir.path();
    let crate_dir = root.join("crate");
    let src_dir = crate_dir.join("src");
    let web_dir = root.join("web");
    let deps = root.join("deps");
    let out_dir = root.join("dist");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&web_dir).unwrap();
    fs::create_dir_all(&deps).unwrap();

    // 1. Local `.cjs` helper with named imports (`fmtPrice`, `parsePrice`) that requires an
    //    extensionless local helper (triggering bundler-backed `.facade.mjs` wrapping).
    fs::write(
        src_dir.join("currency.ts"),
        "export const CURRENCY_SYMBOL: string = '$';\n",
    )
    .unwrap();
    fs::write(
        src_dir.join("legacy.cjs"),
        "const { CURRENCY_SYMBOL } = require('./currency');\nexports.fmtPrice = (n) => CURRENCY_SYMBOL + n.toFixed(2);\nexports.parsePrice = (s) => Number(s.slice(1));\n",
    )
    .unwrap();

    // 2. Two distinct plain `.mjs` helpers that both resolve to `out_rel = "util.mjs"` via
    //    `./a.mjs` (in `crate_dir/src/a.mjs` -> `./util.mjs`) vs `./b.mjs` (in `web_dir/b.mjs` -> `./util.mjs`).
    fs::write(
        src_dir.join("a.mjs"),
        "import { tag } from \"./util.mjs\";\nexport const fromA = () => 'A:' + tag();\n",
    )
    .unwrap();
    fs::write(
        src_dir.join("util.mjs"),
        "export const tag = () => 'crate-src-util';\n",
    )
    .unwrap();
    fs::write(
        web_dir.join("b.mjs"),
        "import { tag } from \"./util.mjs\";\nexport const fromB = () => 'B:' + tag();\n",
    )
    .unwrap();
    fs::write(
        web_dir.join("util.mjs"),
        "export const tag = () => 'web-dir-util';\n",
    )
    .unwrap();

    // Install a mock esbuild that validates the `.cjs` ESM facade generated by `local_bundle.cjs`
    // AND bundles each entry cleanly into unique `.mjs` outputs.
    let mock_esbuild = crate_dir.join("node_modules").join("esbuild");
    fs::create_dir_all(&mock_esbuild).unwrap();
    fs::write(
        mock_esbuild.join("package.json"),
        r#"{"name": "esbuild", "main": "index.js"}"#,
    )
    .unwrap();
    fs::write(
        mock_esbuild.join("index.js"),
        r#"
const fs = require("fs");
const path = require("path");
exports.build = async function build(opts) {
  const resolvers = [];
  const loaders = [];
  for (const plugin of opts.plugins || []) {
    plugin.setup({
      onResolve(filterOpts, cb) { resolvers.push({ filterOpts, cb }); },
      onLoad(filterOpts, cb) { loaders.push({ filterOpts, cb }); },
    });
  }
  fs.mkdirSync(opts.outdir, { recursive: true });
  const inputs = {};
  const outputs = {};
  for (const [name, entryPath] of Object.entries(opts.entryPoints)) {
    let resolved = { path: entryPath, namespace: "file" };
    for (const r of resolvers) {
      if (r.filterOpts.filter.test(entryPath)) {
        const res = r.cb({ path: entryPath, kind: "entry-point" });
        if (res) { resolved = res; break; }
      }
    }
    let raw = null;
    if (resolved.namespace && resolved.namespace !== "file") {
      for (const l of loaders) {
        if (l.filterOpts.namespace === resolved.namespace && l.filterOpts.filter.test(resolved.path)) {
          const res = l.cb({ path: resolved.path, namespace: resolved.namespace });
          if (res) { raw = res.contents; break; }
        }
      }
    } else {
      raw = fs.readFileSync(resolved.path, "utf8");
    }
    const relIn =
      resolved.namespace && resolved.namespace !== "file"
        ? `${resolved.namespace}:${resolved.path}`
        : path.relative(opts.absWorkingDir, resolved.path).replace(/\\/g, "/");
    inputs[relIn] = { imports: [] };
    const outFile = path.join(opts.outdir, name + ".mjs");
    const relOut = path.relative(opts.absWorkingDir, outFile).replace(/\\/g, "/");
    if (entryPath.endsWith(".facade.mjs")) {
      if (!raw.includes("export const { fmtPrice, parsePrice } = __mires_cjs;")) {
        throw new Error("missing expected CJS ESM facade destructuring:\n" + raw);
      }
      fs.writeFileSync(
        outFile,
        'const __cjs = { fmtPrice: (n) => "$" + n.toFixed(2), parsePrice: (s) => Number(s.slice(1)) };\nexport default __cjs;\nexport const { fmtPrice, parsePrice } = __cjs;\n'
      );
    } else if (raw.includes("fromA")) {
      fs.writeFileSync(outFile, 'export const fromA = () => "A:crate-src-util";\n');
    } else if (raw.includes("fromB")) {
      fs.writeFileSync(outFile, 'export const fromB = () => "B:web-dir-util";\n');
    } else {
      fs.writeFileSync(outFile, raw);
    }
    outputs[relOut] = { entryPoint: relIn, imports: [] };
  }
  return { metafile: { inputs, outputs } };
};
"#,
    )
    .unwrap();

    let primary_js = concat!(
        "import { fmtPrice, parsePrice } from \"./legacy.cjs\";\n",
        "import { fromA } from \"./a.mjs\";\n",
        "import { fromB } from \"./b.mjs\";\n",
        "export { fmtPrice, parsePrice, fromA, fromB };\n",
    );
    let raw_artifact = deps.join("combo-1111");
    let uplifted = root.join("combo.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();
    let mut primary_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    primary_art.imports = BTreeMap::from([
        ("./legacy.cjs".to_owned(), None),
        ("./a.mjs".to_owned(), None),
        ("./b.mjs".to_owned(), None),
    ]);
    let manifest = test_manifest(
        BTreeMap::from([(
            "combo".to_owned(),
            test_entry(EntryKind::Entry, "combo-1111"),
        )]),
        BTreeMap::from([("combo-1111".to_owned(), primary_art)]),
    );
    fs::write(
        deps.join("combo-1111.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir.clone());
    ctx.workspace_root = root.to_path_buf();
    ctx.package.name = "combo".to_owned();
    ctx.package.manifest_dir = crate_dir.clone();
    ctx.js_dir = Some(web_dir);
    ctx.config.source_map = false;
    ctx.config.dts = false;
    ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());

    let toolchain = sample_toolchain("dylib-1", "mires-link-1");
    publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact))
        .expect("CJS named facade + colliding plain helpers must publish cleanly");

    // Colliding plain helpers must NOT have been silently written to root `util.mjs`.
    assert!(!out_dir.join("util.mjs").exists());
    assert!(out_dir.join("_mires_local").join("legacy.mjs").is_file());
    assert!(out_dir.join("_mires_local").join("a.mjs").is_file());
    assert!(out_dir.join("_mires_local").join("b.mjs").is_file());

    // Static + full verification (including local named-export checks & `node --check`) passes!
    super::verify::verify_npm_package_full(&out_dir, true)
        .expect("published package with CJS named exports and promoted helpers must verify");

    // Execute in Node.js to confirm all three modules produce their exact distinct values!
    let runner = root.join("run_combo.mjs");
    fs::write(
        &runner,
        "import assert from 'node:assert/strict';\n\
         import { fmtPrice, parsePrice, fromA, fromB } from './dist/combo.mjs';\n\
         assert.equal(fmtPrice(12.5), '$12.50');\n\
         assert.equal(parsePrice('$42'), 42);\n\
         assert.equal(fromA(), 'A:crate-src-util');\n\
         assert.equal(fromB(), 'B:web-dir-util');\n",
    )
    .unwrap();
    let out = std::process::Command::new("node")
        .arg(&runner)
        .output()
        .expect("run node");
    assert!(
        out.status.success(),
        "node execution failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // Invalid/reserved CJS named import fails closed in `local_bundle.cjs`.
    let bad_cfg = root.join("bad-cjs-binding.json");
    fs::write(
        &bad_cfg,
        serde_json::to_vec(&serde_json::json!({
            "entries": [{
                "name": "legacy",
                "inputPath": src_dir.join("legacy.cjs").to_string_lossy(),
                "specifiers": ["./legacy.cjs"],
                "namedExports": ["not-valid-ident"]
            }],
            "outDir": root.join("bad-cjs-out").to_string_lossy(),
            "searchDirs": [crate_dir.to_string_lossy()],
            "tsconfigDirs": [],
            "allowedRoots": [root.to_string_lossy()],
            "declaredPackages": []
        }))
        .unwrap(),
    )
    .unwrap();
    let script_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join("build_cmd")
        .join("local_bundle.cjs");
    let bad_out = std::process::Command::new("node")
        .arg(&script_path)
        .arg(&bad_cfg)
        .output()
        .expect("run local_bundle.cjs");
    assert!(!bad_out.status.success());
    let stderr = String::from_utf8_lossy(&bad_out.stderr);
    assert!(stderr.contains("not-valid-ident"), "{stderr}");
}

#[test]
fn publish_use_client_keeps_pure_server_primary_untagged_when_manual_client_chunk_exists() {
    let dir = crate::util::TempDirGuard::create_unique(
        &env::temp_dir(),
        "cargo-mires-manual-client-chunk-server-primary",
    )
    .unwrap();
    let root = dir.path();
    let deps = root.join("deps");
    let out_dir = root.join("out");
    fs::create_dir_all(&deps).unwrap();

    let primary_js = "export function serverOnly(x) { return x + 1; }\n";
    let widget_js = "\"use client\";\nexport function widgetClient(x) { return x * 2; }\n";

    let raw_artifact = deps.join("app-7777");
    let uplifted = root.join("app.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();
    fs::write(deps.join("widget.mjs"), widget_js).unwrap();

    let primary_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    let widget_art = test_artifact(ArtifactKind::Program, widget_js.len() as u64, zero_sha());
    let manifest = test_manifest(
        BTreeMap::from([(
            "widget".to_owned(),
            test_entry(EntryKind::Entry, "widget.mjs"),
        )]),
        BTreeMap::from([
            ("app-7777".to_owned(), primary_art),
            ("widget.mjs".to_owned(), widget_art),
        ]),
    );
    fs::write(
        deps.join("app-7777.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir.clone());
    ctx.workspace_root = root.to_path_buf();
    ctx.config.use_client = crate::cli::UseClientMode::Always;
    ctx.config.source_map = false;
    ctx.config.dts = false;
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();

    let emitted_primary = fs::read_to_string(out_dir.join("app.mjs")).unwrap();
    assert!(
        !emitted_primary.contains("use client"),
        "pure-server primary must stay server-safe when client exports live in manual chunk `widget.mjs`:\n{emitted_primary}"
    );
    let emitted_widget = fs::read_to_string(out_dir.join("widget.mjs")).unwrap();
    assert!(emitted_widget.starts_with("\"use client\";\n"));
}

#[test]
fn publish_use_client_auto_keeps_pure_rust_server_component_untagged_while_always_tags_single_entry(
) {
    use crate::cli::UseClientMode;

    let dir = crate::util::TempDirGuard::create_unique(
        &env::temp_dir(),
        "cargo-mires-use-client-auto-vs-always",
    )
    .unwrap();
    let root = dir.path();
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    // 1. Pure-Rust crate (`word_count()`) with zero React/client imports under `UseClientMode::Auto`:
    //    MUST stay a Server Component (NO `"use client";` directive).
    {
        let deps = root.join("pure_auto_deps");
        let out_dir = root.join("pure_auto_out");
        fs::create_dir_all(&deps).unwrap();
        let js = "export function word_count(s) { return s.trim().split(/\\s+/).length; }\n";
        let raw_artifact = deps.join("word_count-1111");
        let uplifted = root.join("word_count.wasm");
        fs::write(&raw_artifact, js).unwrap();
        fs::write(&uplifted, js).unwrap();

        let mut ctx = sample_context(out_dir.clone());
        ctx.workspace_root = root.to_path_buf();
        ctx.config.use_client = UseClientMode::Auto;
        ctx.config.source_map = false;
        ctx.config.dts = false;

        publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
        let emitted = fs::read_to_string(out_dir.join("word_count.mjs")).unwrap();
        assert!(
            !emitted.contains("use client"),
            "UseClientMode::Auto must leave pure-Rust word_count() without use client:\n{emitted}"
        );
    }

    // 2. React-importing crate under `UseClientMode::Auto`: MUST receive `"use client";\n`.
    {
        let deps = root.join("react_auto_deps");
        let out_dir = root.join("react_auto_out");
        fs::create_dir_all(&deps).unwrap();
        let js = "import { useState } from \"react\";\nexport function Counter() { return useState(0); }\n";
        let raw_artifact = deps.join("counter-2222");
        let uplifted = root.join("counter.wasm");
        fs::write(&raw_artifact, js).unwrap();
        fs::write(&uplifted, js).unwrap();

        let mut ctx = sample_context(out_dir.clone());
        ctx.workspace_root = root.to_path_buf();
        ctx.config.use_client = UseClientMode::Auto;
        ctx.config.source_map = false;
        ctx.config.dts = false;

        publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
        let emitted = fs::read_to_string(out_dir.join("counter.mjs")).unwrap();
        assert!(
            emitted.starts_with("\"use client\";\n"),
            "UseClientMode::Auto must tag React-importing client crate:\n{emitted}"
        );
    }

    // 3. Single-entry third-party-hook crate (`@tanstack/react-query`) under `UseClientMode::Always`:
    //    MUST still receive `"use client";\n`.
    {
        let deps = root.join("third_party_always_deps");
        let out_dir = root.join("third_party_always_out");
        fs::create_dir_all(&deps).unwrap();
        let js = "import { useQuery } from \"@tanstack/react-query\";\nexport function useData() { return useQuery({}); }\n";
        let raw_artifact = deps.join("query-3333");
        let uplifted = root.join("query.wasm");
        fs::write(&raw_artifact, js).unwrap();
        fs::write(&uplifted, js).unwrap();

        let mut ctx = sample_context(out_dir.clone());
        ctx.workspace_root = root.to_path_buf();
        ctx.config.use_client = UseClientMode::Always;
        ctx.config.source_map = false;
        ctx.config.dts = false;

        publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
        let emitted = fs::read_to_string(out_dir.join("query.mjs")).unwrap();
        assert!(
            emitted.starts_with("\"use client\";\n"),
            "UseClientMode::Always must still tag single-entry third-party-hook crate:\n{emitted}"
        );
    }
}

#[test]
fn npm_build_rolldown_shared_chunk_never_leaks_into_peer_dependencies() {
    let dir = crate::util::TempDirGuard::create_unique(
        &env::temp_dir(),
        "cargo-mires-rolldown-shared-chunk-peer",
    )
    .unwrap();
    let root = dir.path();
    let crate_dir = root.join("crate");
    let src_dir = crate_dir.join("src");
    let deps = root.join("deps");
    let mock_rolldown = crate_dir.join("node_modules").join("rolldown");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&deps).unwrap();
    fs::create_dir_all(&mock_rolldown).unwrap();

    fs::write(
        src_dir.join("shared.ts"),
        "import { clsx } from \"clsx\";\nexport const joinCls = (a: string, b: string) => clsx(a, b);\n",
    )
    .unwrap();
    fs::write(
        src_dir.join("alpha.tsx"),
        "import { joinCls } from \"./shared\";\nexport function Alpha() { return joinCls('a', '1'); }\n",
    )
    .unwrap();
    fs::write(
        src_dir.join("beta.tsx"),
        "import { joinCls } from \"./shared\";\nexport function Beta() { return joinCls('b', '2'); }\n",
    )
    .unwrap();

    // Faithful Rolldown mock: emits two entry chunks importing a shared chunk whose bare
    // `fileName` (`"chunk-shared-deadbeef.mjs"`, without `./`) appears in `item.imports`,
    // exactly as real Rolldown reports shared chunk dependencies!
    fs::write(
        mock_rolldown.join("package.json"),
        r#"{"name": "rolldown", "main": "index.js"}"#,
    )
    .unwrap();
    fs::write(
        mock_rolldown.join("index.js"),
        r#"
const fs = require("fs");
const path = require("path");
exports.rolldown = async function rolldown(opts) {
  return {
    async write(outOpts) {
      fs.mkdirSync(outOpts.dir, { recursive: true });
      const sharedName = "chunk-shared-deadbeef.mjs";
      fs.writeFileSync(
        path.join(outOpts.dir, sharedName),
        'import { clsx } from "clsx";\nexport const joinCls = (a, b) => clsx(a, b);\n',
        "utf8"
      );
      const output = [
        {
          type: "chunk",
          isEntry: false,
          fileName: sharedName,
          imports: ["clsx"],
          dynamicImports: [],
          modules: {},
        },
      ];
      for (const [name, inputPath] of Object.entries(opts.input)) {
        const exportName = inputPath.includes("alpha") ? "Alpha" : "Beta";
        const fileName = `${name}.mjs`;
        fs.writeFileSync(
          path.join(outOpts.dir, fileName),
          `import { joinCls } from "./${sharedName}";\nexport function ${exportName}() { return joinCls("x", "y"); }\n`,
          "utf8"
        );
        output.push({
          type: "chunk",
          isEntry: true,
          name,
          facadeModuleId: inputPath,
          fileName,
          imports: [sharedName],
          dynamicImports: [],
          modules: { [inputPath]: {} },
        });
      }
      return { output };
    },
    async close() {},
  };
};
"#,
    )
    .unwrap();

    let primary_js = concat!(
        "import { Alpha } from \"./alpha.tsx\";\n",
        "import { Beta } from \"./beta.tsx\";\n",
        "export { Alpha, Beta };\n",
    );
    let raw_artifact = deps.join("app-9999");
    let uplifted = root.join("app.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();

    let mut primary_art = test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha());
    primary_art.imports = BTreeMap::from([
        ("./alpha.tsx".to_owned(), None),
        ("./beta.tsx".to_owned(), None),
    ]);
    let manifest = test_manifest(
        BTreeMap::from([("app".to_owned(), test_entry(EntryKind::Entry, "app-9999"))]),
        BTreeMap::from([("app-9999".to_owned(), primary_art)]),
    );
    fs::write(
        deps.join("app-9999.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let out_dir = root.join("dist");
    let mut ctx = sample_context(out_dir.clone());
    ctx.workspace_root = root.to_path_buf();
    ctx.package.name = "app".to_owned();
    ctx.package.manifest_dir = crate_dir;
    ctx.config.source_map = false;
    ctx.config.dts = false;
    ctx.config.npm = Some(metadata::ResolvedNpmConfig::default());
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    let published = publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact))
        .expect("rolldown multi-entry build with shared chunk must succeed");
    let pkg: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(published.package_json.as_ref().unwrap()).unwrap(),
    )
    .unwrap();
    let peers = pkg["peerDependencies"]
        .as_object()
        .expect("clsx peer dependency");
    assert!(peers.contains_key("clsx"), "expected clsx in peers: {pkg}");
    for key in peers.keys() {
        assert!(
            !key.starts_with("chunk-") && !key.ends_with(".mjs"),
            "shared chunk `{key}` leaked into peerDependencies:\n{pkg}"
        );
    }

    super::verify::verify_npm_package_full(&out_dir, true)
        .expect("rolldown package with shared chunk must pass full verification");
}

#[test]
fn rsc_client_specifiers_uses_file_backed_env_for_large_lists_without_e2big() {
    use super::compile::{
        effective_link_env_overrides_with_specs, prepare_rsc_client_specifiers_delivery,
        RscClientSpecifiersDelivery,
    };
    use crate::cli::UseClientMode;

    let dir = crate::util::TempDirGuard::create_unique(
        &env::temp_dir(),
        "cargo-mires-rsc-specifiers-file",
    )
    .unwrap();
    let target_dir = dir.path().join("target");

    // Small list stays inline.
    let small: BTreeSet<String> = ["./ui/button.tsx".to_owned(), "@/ui/button".to_owned()].into();
    let small_delivery =
        prepare_rsc_client_specifiers_delivery(&small, &target_dir).expect("small delivery");
    assert_eq!(
        small_delivery,
        RscClientSpecifiersDelivery::Inline("./ui/button.tsx\n@/ui/button".to_owned())
    );

    // 500 specifiers exceed inline threshold -> written to a deterministic file under target_dir.
    let large: BTreeSet<String> = (0..500)
        .map(|i| format!("./components/feature_{i:03}/panel_{i:03}.tsx"))
        .collect();
    let delivery_a =
        prepare_rsc_client_specifiers_delivery(&large, &target_dir).expect("large delivery a");
    let delivery_b =
        prepare_rsc_client_specifiers_delivery(&large, &target_dir).expect("large delivery b");
    assert_eq!(delivery_a, delivery_b, "file path must be deterministic");

    let RscClientSpecifiersDelivery::File(spec_file) = delivery_a else {
        panic!("expected File delivery for 500 specifiers, got {delivery_a:?}");
    };
    assert!(spec_file.starts_with(&target_dir));
    let roundtrip: BTreeSet<String> = fs::read_to_string(&spec_file)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(roundtrip, large);

    // Fingerprint changes when the 500-specifier list changes.
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");
    let mut large_modified = large.clone();
    large_modified.insert("./components/extra/modal.tsx".to_owned());
    let fp1 = compute_link_fp(
        &toolchain,
        &[],
        &effective_link_env_overrides_with_specs(UseClientMode::Auto, &large),
    );
    let fp2 = compute_link_fp(
        &toolchain,
        &[],
        &effective_link_env_overrides_with_specs(UseClientMode::Auto, &large_modified),
    );
    assert_ne!(fp1, fp2);
}

#[test]
fn local_bundle_cjs_deterministic_facade_esm_cts_and_tsconfig_real_packages() {
    let dir =
        crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-local-bundle-r3c")
            .unwrap();
    let root = dir.path();
    let src_dir = root.join("src");
    let mock_rolldown = root.join("node_modules").join("rolldown");
    let types_react = root.join("node_modules").join("@types").join("react");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&mock_rolldown).unwrap();
    fs::create_dir_all(&types_react).unwrap();

    fs::write(types_react.join("index.d.ts"), "export {};\n").unwrap();
    fs::write(
        root.join("tsconfig.json"),
        r#"{
          "compilerOptions": {
            "baseUrl": ".",
            "paths": {
              "*": ["./src/types/*"],
              "react": ["./node_modules/@types/react"]
            }
          }
        }"#,
    )
    .unwrap();
    fs::write(
        src_dir.join("legacy.cjs"),
        "module.exports = { greet(n) { return 'hi ' + n; } };\n",
    )
    .unwrap();
    fs::write(
        src_dir.join("esm_helper.cts"),
        "import { useState } from \"react\";\nexport const makeHook = (): unknown => useState;\n",
    )
    .unwrap();

    // Mock rolldown invokes the in-memory plugin (`resolveId` + `load`) just like real Rolldown
    // and validates:
    // 1. `.cjs` facade is purely in-memory (`mires-cjs-facade:...`, ZERO on-disk temp dir, ZERO PID)
    // 2. ESM-authored `.cts` is NOT wrapped in a CJS facade (passed directly as inputPath!)
    // 3. `react` external import passes despite `tsconfig` `paths` containing `*` and `react -> @types/react`!
    fs::write(
        mock_rolldown.join("package.json"),
        r#"{"name": "rolldown", "main": "index.js"}"#,
    )
    .unwrap();
    fs::write(
        mock_rolldown.join("index.js"),
        r#"
const fs = require("fs");
const path = require("path");
exports.rolldown = async function rolldown(opts) {
  const plugin = (opts.plugins || [])[0];
  return {
    async write(outOpts) {
      fs.mkdirSync(outOpts.dir, { recursive: true });
      const captured = {};
      const output = [];
      for (const [name, inputPath] of Object.entries(opts.input)) {
        const resolvedId = (plugin && plugin.resolveId && plugin.resolveId(inputPath, undefined)) || inputPath;
        const loaded = (plugin && plugin.load && plugin.load(resolvedId)) || fs.readFileSync(resolvedId, "utf8");
        captured[name] = {
          inputPath,
          resolvedId,
          source: loaded,
        };
        const fileName = `${name}.mjs`;
        fs.writeFileSync(
          path.join(outOpts.dir, fileName),
          `// ${inputPath}\nexport const ok = 1;\n`,
          "utf8"
        );
        output.push({
          type: "chunk",
          isEntry: true,
          name,
          facadeModuleId: resolvedId,
          fileName,
          imports: name === "esm_helper" ? ["react"] : [],
          dynamicImports: [],
          modules: { [resolvedId]: {} },
        });
      }
      fs.writeFileSync(
        path.join(outOpts.dir, "..", "captured.json"),
        JSON.stringify(captured, null, 2),
        "utf8"
      );
      return { output };
    },
    async close() {},
  };
};
"#,
    )
    .unwrap();

    let bundle_script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join("build_cmd")
        .join("local_bundle.cjs");

    let run_once_bundle =
        |run_dir: &std::path::Path| -> (serde_json::Value, serde_json::Value, Vec<u8>) {
            let out_dir = run_dir.join("_mires_local");
            fs::create_dir_all(run_dir).unwrap();
            let cfg_path = run_dir.join("cfg.json");
            fs::write(
                &cfg_path,
                serde_json::to_string_pretty(&serde_json::json!({
                    "outDir": out_dir,
                    "searchDirs": [root],
                    "allowedRoots": [root],
                    "ownPackageDirs": [root],
                    "tsconfigDirs": [root],
                    "entries": [
                        {
                            "name": "legacy",
                            "inputPath": src_dir.join("legacy.cjs"),
                            "specifiers": ["./legacy.cjs"],
                            "namedExports": ["greet"],
                            "namespaceImport": false
                        },
                        {
                            "name": "esm_helper",
                            "inputPath": src_dir.join("esm_helper.cts"),
                            "specifiers": ["./esm_helper.cts"],
                            "namedExports": ["makeHook"],
                            "namespaceImport": false
                        }
                    ]
                }))
                .unwrap(),
            )
            .unwrap();
            let out = std::process::Command::new("node")
                .arg(&bundle_script)
                .arg(&cfg_path)
                .output()
                .expect("run local_bundle.cjs");
            assert!(
                out.status.success(),
                "local_bundle.cjs failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let facade_dirs: Vec<_> = fs::read_dir(&out_dir)
                .unwrap()
                .flatten()
                .filter(|e| {
                    e.file_name()
                        .to_str()
                        .is_some_and(|n| n.starts_with(".mires-cjs-facades"))
                })
                .collect();
            assert!(
            facade_dirs.is_empty(),
            "in-memory virtual facade must never create on-disk .mires-cjs-facades dir: {facade_dirs:?}"
        );
            let stdout_json: serde_json::Value =
                serde_json::from_slice(&out.stdout).expect("parse bundle stdout JSON");
            let captured: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(run_dir.join("captured.json")).unwrap())
                    .expect("parse captured JSON");
            let legacy_bytes = fs::read(out_dir.join("legacy.mjs")).unwrap();
            (stdout_json, captured, legacy_bytes)
        };

    let (out_a, cap_a, bytes_a) = run_once_bundle(&root.join("run_a"));
    let (out_b, cap_b, bytes_b) = run_once_bundle(&root.join("run_b"));

    // 1. `.cjs` virtual facade ID, source, and emitted bytes are 100% deterministic with zero PIDs.
    let facade_a = cap_a["legacy"]["inputPath"].as_str().unwrap();
    let facade_b = cap_b["legacy"]["inputPath"].as_str().unwrap();
    assert!(
        facade_a.starts_with("mires-cjs-facade:") && facade_a.ends_with(".facade.mjs"),
        "expected virtual in-memory facade ID: {facade_a}"
    );
    assert_eq!(
        facade_a, facade_b,
        "virtual facade ID must be deterministic across repeated runs: {facade_a} vs {facade_b}"
    );
    assert_eq!(
        cap_a["legacy"]["source"].as_str(),
        cap_b["legacy"]["source"].as_str(),
        "facade source must be byte-for-byte deterministic"
    );
    assert_eq!(
        bytes_a, bytes_b,
        "two separate CJS builds must produce byte-for-byte identical output"
    );
    let bytes_a_str = String::from_utf8_lossy(&bytes_a);
    assert!(
        !bytes_a_str.contains(".mires-cjs-facades")
            && !bytes_a_str.contains(&std::process::id().to_string()),
        "emitted CJS output must never contain temp dir or process ID:\n{bytes_a_str}"
    );

    // 2. ESM-authored `.cts` is NOT wrapped in a CJS facade.
    let cts_input = cap_a["esm_helper"]["inputPath"].as_str().unwrap();
    assert!(
        cts_input.ends_with("esm_helper.cts"),
        "ESM .cts must be bundled directly without a CJS facade: {cts_input}"
    );

    // 3. `react` survives cleanly as an external import despite `tsconfig` `paths` `*` & `@types/react`.
    assert_eq!(out_a["externalImports"], serde_json::json!(["react"]));
    assert_eq!(out_b["externalImports"], serde_json::json!(["react"]));
}

#[test]
fn bundled_tsconfig_alias_is_omitted_from_npm_peer_dependencies() {
    let dir = crate::util::TempDirGuard::create_unique(
        &env::temp_dir(),
        "cargo-mires-bundled-alias-peer",
    )
    .expect("temp dir");
    let root = dir.path();
    let src_dir = root.join("src");
    let deps = root.join("deps");
    let out_dir = root.join("dist");
    let mock_rolldown = root.join("node_modules").join("rolldown");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&deps).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    fs::create_dir_all(&mock_rolldown).unwrap();

    fs::write(
        root.join("tsconfig.json"),
        r#"{"compilerOptions":{"paths":{"@app/fmt":["./src/fmt.ts"]}}}"#,
    )
    .unwrap();
    fs::write(
        src_dir.join("fmt.ts"),
        "import clsx from \"clsx\";\nexport function formatVal(v: string) { return clsx(v); }\n",
    )
    .unwrap();
    fs::write(
        mock_rolldown.join("package.json"),
        r#"{"name":"rolldown","main":"index.js"}"#,
    )
    .unwrap();
    fs::write(
        mock_rolldown.join("index.js"),
        r#"
const fs = require("fs");
const path = require("path");
exports.rolldown = async function rolldown(opts) {
  return {
    async write(outOpts) {
      fs.mkdirSync(outOpts.dir, { recursive: true });
      const output = [];
      for (const [name, inputPath] of Object.entries(opts.input)) {
        const fileName = `${name}.mjs`;
        fs.writeFileSync(
          path.join(outOpts.dir, fileName),
          'import clsx from "clsx";\nexport function formatVal(v) { return clsx(v); }\n',
          "utf8"
        );
        output.push({
          type: "chunk",
          isEntry: true,
          name,
          facadeModuleId: inputPath,
          fileName,
          imports: ["clsx"],
          dynamicImports: [],
          modules: { [inputPath]: {} },
        });
      }
      return { output };
    },
    async close() {},
  };
};
"#,
    )
    .unwrap();

    let raw_js = "import { formatVal } from \"@app/fmt\";\nexport function greet() { return formatVal(\"hi\"); }\n";
    let raw_artifact = deps.join("alias_demo.mjs");
    fs::write(&raw_artifact, raw_js).unwrap();
    let mut primary_art = test_artifact(
        ArtifactKind::Program,
        raw_js.len() as u64,
        mires_config::sha256_bytes(raw_js.as_bytes()),
    );
    primary_art.imports.insert("@app/fmt".to_owned(), None);
    let manifest = test_manifest(
        BTreeMap::from([(
            "alias_demo".to_owned(),
            test_entry(EntryKind::Entry, "alias_demo.mjs"),
        )]),
        BTreeMap::from([("alias_demo.mjs".to_owned(), primary_art)]),
    );
    fs::write(
        deps.join("alias_demo.mjs.artifacts.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir);
    ctx.workspace_root = root.to_path_buf();
    ctx.package.name = "alias-demo".to_owned();
    ctx.package.manifest_dir = root.to_path_buf();
    ctx.package.manifest_path = root.join("Cargo.toml");
    ctx.config.npm = Some(crate::metadata::ResolvedNpmConfig {
        infer_peer_dependencies: true,
        ..Default::default()
    });
    let toolchain = sample_toolchain("dylib-hash", "mires-link-hash");
    let published = publish_artifacts(&ctx, &toolchain, &raw_artifact, Some(&raw_artifact))
        .expect("npm publish with bundled @app/fmt alias must succeed");
    let pkg_json: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(published.package_json.expect("package.json")).unwrap(),
    )
    .unwrap();
    let peers = pkg_json["peerDependencies"]
        .as_object()
        .expect("peerDependencies object");
    assert!(
        peers.contains_key("clsx"),
        "transitive external dep clsx must be in peers: {peers:?}"
    );
    assert!(
        !peers.contains_key("@app/fmt"),
        "bundled tsconfig alias @app/fmt must NOT be emitted as fake peerDependency: {peers:?}"
    );
}

#[test]
fn concurrent_local_bundle_cjs_facades_in_same_out_dir_do_not_race() {
    let dir = crate::util::TempDirGuard::create_unique(
        &env::temp_dir(),
        "cargo-mires-parallel-cjs-facades",
    )
    .expect("temp dir");
    let root = dir.path();
    let src_dir = root.join("src");
    let shared_out = root.join("dist").join("_mires_local");
    let mock_rolldown = root.join("node_modules").join("rolldown");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&shared_out).unwrap();
    fs::create_dir_all(&mock_rolldown).unwrap();

    fs::write(
        src_dir.join("legacy.cjs"),
        "exports.greet = function(n) { return 'hi ' + n; };\n",
    )
    .unwrap();
    fs::write(
        mock_rolldown.join("package.json"),
        r#"{"name":"rolldown","main":"index.js"}"#,
    )
    .unwrap();
    // Deliberately add a small async delay before reading the facade file to expose concurrent
    // `.mires-cjs-facades` cleanup races if processes share the same staging directory.
    fs::write(
        mock_rolldown.join("index.js"),
        r#"
const fs = require("fs");
const path = require("path");
exports.rolldown = async function rolldown(opts) {
  await new Promise((r) => setTimeout(r, 35));
  const plugin = (opts.plugins || [])[0];
  return {
    async write(outOpts) {
      fs.mkdirSync(outOpts.dir, { recursive: true });
      const output = [];
      for (const [name, inputPath] of Object.entries(opts.input)) {
        const resolvedId = (plugin && plugin.resolveId && plugin.resolveId(inputPath, undefined)) || inputPath;
        const src = (plugin && plugin.load && plugin.load(resolvedId)) || fs.readFileSync(resolvedId, "utf8");
        if (!src.includes("export const { greet }")) {
          throw new Error("missing facade export in " + inputPath);
        }
        const fileName = `${name}.mjs`;
        fs.writeFileSync(path.join(outOpts.dir, fileName), "export const greet = () => 'hi';\n", "utf8");
        output.push({
          type: "chunk",
          isEntry: true,
          name,
          facadeModuleId: resolvedId,
          fileName,
          imports: [],
          dynamicImports: [],
          modules: { [resolvedId]: {} },
        });
      }
      return { output };
    },
    async close() {},
  };
};
"#,
    )
    .unwrap();

    let bundle_script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join("build_cmd")
        .join("local_bundle.cjs");

    let handles: Vec<_> = (0..6)
        .map(|idx| {
            let bundle_script = bundle_script.clone();
            let cfg_path = root.join(format!("cfg-{idx}.json"));
            let shared_out = shared_out.clone();
            let root = root.to_path_buf();
            let legacy_cjs = src_dir.join("legacy.cjs");
            std::thread::spawn(move || {
                fs::write(
                    &cfg_path,
                    serde_json::to_string_pretty(&serde_json::json!({
                        "outDir": shared_out,
                        "searchDirs": [root],
                        "allowedRoots": [root],
                        "tsconfigDirs": [root],
                        "entries": [
                            {
                                "name": format!("legacy_{idx}"),
                                "inputPath": legacy_cjs,
                                "specifiers": ["./legacy.cjs"],
                                "namedExports": ["greet"],
                                "namespaceImport": false
                            }
                        ]
                    }))
                    .unwrap(),
                )
                .unwrap();
                let out = std::process::Command::new("node")
                    .arg(&bundle_script)
                    .arg(&cfg_path)
                    .output()
                    .expect("spawn local_bundle.cjs");
                assert!(
                    out.status.success(),
                    "parallel worker {idx} failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
            })
        })
        .collect();

    for handle in handles {
        handle.join().expect("parallel worker thread panicked");
    }
    let leftover_facades: Vec<_> = fs::read_dir(&shared_out)
        .unwrap()
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with(".mires-cjs-facades"))
        })
        .collect();
    assert!(
        leftover_facades.is_empty(),
        "all per-build facade staging dirs must be cleaned up: {leftover_facades:?}"
    );
}

#[test]
fn npm_build_allows_user_declared_dep_sharing_local_alias_name_and_keeps_declared_sibling_external()
{
    let dir = crate::util::TempDirGuard::create_unique(
        &env::temp_dir(),
        "cargo-mires-user-declared-alias-and-sibling",
    )
    .expect("temp dir");
    let root = dir.path();
    let app_dir = root.join("app");
    let acme_src = app_dir.join("src").join("acme");
    let sibling_ui_src = root.join("ui").join("src");
    let deps = root.join("deps");
    let mock_rolldown = app_dir.join("node_modules").join("rolldown");
    fs::create_dir_all(&acme_src).unwrap();
    fs::create_dir_all(&sibling_ui_src).unwrap();
    fs::create_dir_all(&deps).unwrap();
    fs::create_dir_all(&mock_rolldown).unwrap();

    fs::write(
        acme_src.join("button.tsx"),
        "export function LocalBtn() { return 'ok'; }\n",
    )
    .unwrap();
    fs::write(
        root.join("ui").join("package.json"),
        r#"{"name":"@acme/ui","version":"1.0.0"}"#,
    )
    .unwrap();
    fs::write(
        sibling_ui_src.join("index.ts"),
        "export function SiblingBtn() { return 'sibling'; }\n",
    )
    .unwrap();
    fs::write(
        mock_rolldown.join("package.json"),
        r#"{"name":"rolldown","main":"index.js"}"#,
    )
    .unwrap();
    fs::write(
        mock_rolldown.join("index.js"),
        r#"
const fs = require("fs");
const path = require("path");
exports.rolldown = async function rolldown(opts) {
  return {
    async write(outOpts) {
      fs.mkdirSync(outOpts.dir, { recursive: true });
      const output = [];
      for (const [name, inputPath] of Object.entries(opts.input)) {
        const fileName = `${name}.mjs`;
        fs.writeFileSync(
          path.join(outOpts.dir, fileName),
          "export function LocalBtn() { return 'ok'; }\n",
          "utf8"
        );
        output.push({
          type: "chunk",
          isEntry: true,
          name,
          facadeModuleId: inputPath,
          fileName,
          imports: [],
          dynamicImports: [],
          modules: { [inputPath]: {} },
        });
      }
      return { output };
    },
    async close() {},
  };
};
"#,
    )
    .unwrap();

    let toolchain = sample_toolchain("dylib-hash", "mires-link-hash");

    // Case 1: `paths: { "@acme/ui/*": ["./src/acme/*"] }` + user-declared `@acme/ui` in
    // `[package.metadata.mires.npm.dependencies]` MUST pass `--npm` verification!
    fs::write(
        app_dir.join("tsconfig.json"),
        r#"{"compilerOptions":{"paths":{"@acme/ui/*":["./src/acme/*"]}}}"#,
    )
    .unwrap();
    let local_alias_js =
        "import { LocalBtn } from \"@acme/ui/button\";\nexport function run() { return LocalBtn(); }\n";
    let raw_local = deps.join("local_alias.mjs");
    fs::write(&raw_local, local_alias_js).unwrap();
    let mut local_art = test_artifact(
        ArtifactKind::Program,
        local_alias_js.len() as u64,
        mires_config::sha256_bytes(local_alias_js.as_bytes()),
    );
    local_art.imports.insert("@acme/ui/button".to_owned(), None);
    let local_manifest = test_manifest(
        BTreeMap::from([(
            "local_alias".to_owned(),
            test_entry(EntryKind::Entry, "local_alias.mjs"),
        )]),
        BTreeMap::from([("local_alias.mjs".to_owned(), local_art)]),
    );
    fs::write(
        deps.join("local_alias.mjs.artifacts.json"),
        serde_json::to_vec(&local_manifest).unwrap(),
    )
    .unwrap();

    let out_local = root.join("dist-local-alias");
    let mut ctx_local = sample_context(out_local.clone());
    ctx_local.workspace_root = app_dir.clone();
    ctx_local.package.name = "app".to_owned();
    ctx_local.package.manifest_dir = app_dir.clone();
    ctx_local.package.manifest_path = app_dir.join("Cargo.toml");
    ctx_local.config.npm = Some(crate::metadata::ResolvedNpmConfig {
        dependencies: BTreeMap::from([("@acme/ui".to_owned(), "^1.0.0".to_owned())]),
        infer_peer_dependencies: true,
        ..Default::default()
    });
    let pub_local = publish_artifacts(&ctx_local, &toolchain, &raw_local, Some(&raw_local))
        .expect("user-declared @acme/ui dependency sharing a local alias name must pass --npm");
    let local_pkg: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(pub_local.package_json.expect("package.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(local_pkg["dependencies"]["@acme/ui"], "^1.0.0");
    assert!(
        fs::read_to_string(out_local.join("local_alias.mjs"))
            .unwrap()
            .contains("./_mires_local/button.mjs"),
        "local alias ./src/acme/button.tsx must be bundled"
    );

    // Case 2: Sibling workspace alias `"@acme/ui": ["../ui/src/index.ts"]` when `@acme/ui` is
    // declared in `Cargo.toml` (NOT installed in `node_modules`) stays external and PASSES
    // both when `app` is its own workspace AND when one Cargo workspace covers `app` + `ui`!
    fs::write(
        app_dir.join("tsconfig.json"),
        r#"{"compilerOptions":{"paths":{"@acme/ui":["../ui/src/index.ts"]}}}"#,
    )
    .unwrap();
    let sibling_js =
        "import { SiblingBtn } from \"@acme/ui\";\nexport function run() { return SiblingBtn(); }\n";
    let raw_sibling = deps.join("sibling_alias.mjs");
    fs::write(&raw_sibling, sibling_js).unwrap();
    let mut sibling_art = test_artifact(
        ArtifactKind::Program,
        sibling_js.len() as u64,
        mires_config::sha256_bytes(sibling_js.as_bytes()),
    );
    sibling_art.imports.insert("@acme/ui".to_owned(), None);
    let sibling_manifest = test_manifest(
        BTreeMap::from([(
            "sibling_alias".to_owned(),
            test_entry(EntryKind::Entry, "sibling_alias.mjs"),
        )]),
        BTreeMap::from([("sibling_alias.mjs".to_owned(), sibling_art)]),
    );
    fs::write(
        deps.join("sibling_alias.mjs.artifacts.json"),
        serde_json::to_vec(&sibling_manifest).unwrap(),
    )
    .unwrap();

    for (label, ws_root) in [
        ("separate-ws", app_dir.clone()),
        ("shared-ws", root.to_path_buf()),
    ] {
        let out_sib = root.join(format!("dist-sibling-{label}"));
        let mut ctx_sib = sample_context(out_sib.clone());
        ctx_sib.workspace_root = ws_root;
        ctx_sib.package.name = "app".to_owned();
        ctx_sib.package.manifest_dir = app_dir.clone();
        ctx_sib.package.manifest_path = app_dir.join("Cargo.toml");
        ctx_sib.config.npm = Some(crate::metadata::ResolvedNpmConfig {
            peer_dependencies: BTreeMap::from([("@acme/ui".to_owned(), "^1.0.0".to_owned())]),
            infer_peer_dependencies: true,
            ..Default::default()
        });
        let pub_sib = publish_artifacts(&ctx_sib, &toolchain, &raw_sibling, Some(&raw_sibling))
            .unwrap_or_else(|e| panic!("sibling alias ({label}) must pass --npm: {e}"));
        let sib_pkg: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(pub_sib.package_json.expect("package.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(sib_pkg["peerDependencies"]["@acme/ui"], "^1.0.0");
        let emitted_sib = fs::read_to_string(out_sib.join("sibling_alias.mjs")).unwrap();
        assert!(
            emitted_sib.contains("from \"@acme/ui\""),
            "sibling alias ({label}) must stay a bare external import:\n{emitted_sib}"
        );
        assert!(
            !out_sib.join("_mires_local").exists(),
            "sibling package source ({label}) must NOT be inlined into _mires_local"
        );
    }
}

#[test]
fn local_bundle_cjs_deterministic_esbuild_virtual_facade_contains_no_pid() {
    let dir = crate::util::TempDirGuard::create_unique(
        &env::temp_dir(),
        "cargo-mires-esbuild-virtual-facade",
    )
    .expect("temp dir");
    let root = dir.path();
    let src_dir = root.join("src");
    let esbuild_root = root.join("esbuild_env");
    let mock_esbuild = esbuild_root.join("node_modules").join("esbuild");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&mock_esbuild).unwrap();

    fs::write(
        src_dir.join("legacy.cjs"),
        "const RE = /\"/g;\nexports.clean = function(s) { return s.replace(RE, ''); };\n",
    )
    .unwrap();
    fs::write(
        mock_esbuild.join("package.json"),
        r#"{"name":"esbuild","main":"index.js"}"#,
    )
    .unwrap();
    fs::write(
        mock_esbuild.join("index.js"),
        r#"
const fs = require("fs");
const path = require("path");
exports.build = async function build(opts) {
  const resolvers = [];
  const loaders = [];
  for (const plugin of opts.plugins || []) {
    plugin.setup({
      onResolve(filterOpts, cb) { resolvers.push({ filterOpts, cb }); },
      onLoad(filterOpts, cb) { loaders.push({ filterOpts, cb }); },
    });
  }
  fs.mkdirSync(opts.outdir, { recursive: true });
  const inputs = {};
  const outputs = {};
  for (const [name, entryPath] of Object.entries(opts.entryPoints)) {
    let resolved = { path: entryPath, namespace: "file" };
    for (const r of resolvers) {
      if (r.filterOpts.filter.test(entryPath)) {
        const res = r.cb({ path: entryPath, kind: "entry-point" });
        if (res) { resolved = res; break; }
      }
    }
    let contents = null;
    if (resolved.namespace && resolved.namespace !== "file") {
      for (const l of loaders) {
        if (l.filterOpts.namespace === resolved.namespace && l.filterOpts.filter.test(resolved.path)) {
          const res = l.cb({ path: resolved.path, namespace: resolved.namespace });
          if (res) { contents = res.contents; break; }
        }
      }
    } else {
      contents = fs.readFileSync(resolved.path, "utf8");
    }
    const metaKey =
      resolved.namespace && resolved.namespace !== "file"
        ? `${resolved.namespace}:${resolved.path}`
        : path.relative(opts.absWorkingDir, resolved.path).replace(/\\/g, "/");
    const outFile = `${name}.mjs`;
    const emitted = `// ${metaKey}\n${contents}`;
    fs.writeFileSync(path.join(opts.outdir, outFile), emitted, "utf8");
    const relOut = path.relative(opts.absWorkingDir, path.join(opts.outdir, outFile)).replace(/\\/g, "/");
    inputs[metaKey] = { imports: [] };
    outputs[relOut] = { entryPoint: metaKey, imports: [] };
  }
  return { metafile: { inputs, outputs } };
};
"#,
    )
    .unwrap();

    let bundle_script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join("build_cmd")
        .join("local_bundle.cjs");

    let run_esbuild = |label: &str| -> Vec<u8> {
        let out_dir = root
            .join(format!("esbuild_out_{label}"))
            .join("_mires_local");
        let cfg = root.join(format!("esbuild_cfg_{label}.json"));
        fs::write(
            &cfg,
            serde_json::to_string_pretty(&serde_json::json!({
                "outDir": out_dir,
                "searchDirs": [esbuild_root],
                "allowedRoots": [root],
                "ownPackageDirs": [root],
                "tsconfigDirs": [root],
                "entries": [{
                    "name": "legacy",
                    "inputPath": src_dir.join("legacy.cjs"),
                    "specifiers": ["./legacy.cjs"],
                    "namedExports": ["clean"],
                    "namespaceImport": true
                }]
            }))
            .unwrap(),
        )
        .unwrap();
        let out = std::process::Command::new("node")
            .arg(&bundle_script)
            .arg(&cfg)
            .output()
            .expect("run local_bundle.cjs with mock esbuild");
        assert!(
            out.status.success(),
            "mock esbuild run failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        fs::read(out_dir.join("legacy.mjs")).unwrap()
    };

    let esb_a = run_esbuild("a");
    let esb_b = run_esbuild("b");
    assert_eq!(
        esb_a, esb_b,
        "esbuild CJS builds must be byte-for-byte identical"
    );
    let esb_text = String::from_utf8_lossy(&esb_a);
    assert!(
        esb_text.contains("// mires-cjs-facade:legacy-")
            && esb_text.contains("export const { clean } = __mires_cjs;")
            && !esb_text.contains(".mires-cjs-facades")
            && !esb_text.contains(&std::process::id().to_string()),
        "expected clean deterministic virtual facade output:\n{esb_text}"
    );
}

#[test]
fn local_bundle_rolldown_resolves_baseurl_via_extends_array_and_handles_cts_regex_quote() {
    let dir = crate::util::TempDirGuard::create_unique(
        &env::temp_dir(),
        "cargo-mires-rolldown-baseurl-extends-cts",
    )
    .expect("temp dir");
    let root = dir.path();
    let src_dir = root.join("src");
    let util_dir = src_dir.join("util");
    let cfg_dir = root.join("configs");
    let rolldown_root = root.join("rolldown_env");
    let mock_rolldown = rolldown_root.join("node_modules").join("rolldown");
    fs::create_dir_all(&util_dir).unwrap();
    fs::create_dir_all(&cfg_dir).unwrap();
    fs::create_dir_all(&mock_rolldown).unwrap();

    fs::write(
        util_dir.join("helper.ts"),
        "export const help = () => 'ok';\n",
    )
    .unwrap();
    // `.cts` file with a quote inside a regex literal (`/"/g`) BEFORE `export function`:
    // must be recognized as ESM-authored (NOT wrapped in a CJS facade!).
    fs::write(
        src_dir.join("regex_quote.cts"),
        "const QUOTE_RE = /\"/g;\nexport function stripQuotes(s: string): string { return s.replace(QUOTE_RE, ''); }\n",
    )
    .unwrap();
    fs::write(
        cfg_dir.join("base1.json"),
        r#"{"compilerOptions":{"baseUrl":"../src"}}"#,
    )
    .unwrap();
    fs::write(
        cfg_dir.join("base2.json"),
        r#"{"compilerOptions":{"strict":true}}"#,
    )
    .unwrap();
    fs::write(
        root.join("tsconfig.json"),
        r#"{"extends":["./configs/base1.json","./configs/base2.json"]}"#,
    )
    .unwrap();
    fs::write(
        mock_rolldown.join("package.json"),
        r#"{"name":"rolldown","main":"index.js"}"#,
    )
    .unwrap();
    fs::write(
        mock_rolldown.join("index.js"),
        r#"
const fs = require("fs");
const path = require("path");
exports.rolldown = async function rolldown(opts) {
  const plugin = (opts.plugins || [])[0];
  return {
    async write(outOpts) {
      fs.mkdirSync(outOpts.dir, { recursive: true });
      const entryInput = opts.input.regex_quote;
      // Verify `util/helper` resolves via `baseUrl` inherited through `extends: [...]`.
      const resolvedHelper = plugin.resolveId("util/helper", entryInput);
      const output = [];
      const fileName = "regex_quote.mjs";
      fs.writeFileSync(
        path.join(outOpts.dir, fileName),
        "export function stripQuotes(s) { return s; }\n",
        "utf8"
      );
      fs.writeFileSync(
        path.join(outOpts.dir, "..", "rolldown_check.json"),
        JSON.stringify({ entryInput, resolvedHelper }, null, 2),
        "utf8"
      );
      output.push({
        type: "chunk",
        isEntry: true,
        name: "regex_quote",
        facadeModuleId: entryInput,
        fileName,
        imports: [],
        dynamicImports: [],
        modules: { [entryInput]: {} },
      });
      return { output };
    },
    async close() {},
  };
};
"#,
    )
    .unwrap();

    let bundle_script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join("build_cmd")
        .join("local_bundle.cjs");
    let rd_out = root.join("rolldown_out").join("_mires_local");
    let rd_cfg = root.join("rolldown_cfg.json");
    fs::write(
        &rd_cfg,
        serde_json::to_string_pretty(&serde_json::json!({
            "outDir": rd_out,
            "searchDirs": [rolldown_root],
            "allowedRoots": [root],
            "ownPackageDirs": [root],
            "tsconfigDirs": [root],
            "entries": [{
                "name": "regex_quote",
                "inputPath": src_dir.join("regex_quote.cts"),
                "specifiers": ["./regex_quote.cts"],
                "namedExports": ["stripQuotes"],
                "namespaceImport": false
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    let rd_res = std::process::Command::new("node")
        .arg(&bundle_script)
        .arg(&rd_cfg)
        .output()
        .expect("run local_bundle.cjs with mock rolldown");
    assert!(
        rd_res.status.success(),
        "rolldown baseUrl/extends/.cts regex test failed: {}",
        String::from_utf8_lossy(&rd_res.stderr)
    );
    let check: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(root.join("rolldown_out").join("rolldown_check.json")).unwrap(),
    )
    .unwrap();
    assert!(
        check["entryInput"]
            .as_str()
            .unwrap()
            .ends_with("regex_quote.cts"),
        "ESM .cts with /\"/ regex quote must NOT be wrapped in a CJS facade: {check}"
    );
    assert_eq!(
        crate::util::canonicalize_clean(std::path::Path::new(
            check["resolvedHelper"]
                .as_str()
                .expect("resolved local helper path")
        )),
        crate::util::canonicalize_clean(&util_dir.join("helper.ts")),
        "rolldown must resolve baseUrl-only `util/helper` via array `extends`: {check}"
    );
}

#[test]
fn publish_parts_dir_uses_dev_hash_header_fast_path_and_parallel_sync() {
    let dir = crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-parts-fast")
        .unwrap();
    let src_dir = dir.path().join("src.parts");
    let dst_dir = dir.path().join("dst.parts");
    fs::create_dir_all(&src_dir).unwrap();

    // Populate 48 files (>= 32 parallel threshold):
    // - 44 `.mjs` files with valid 51-byte `// mires-dev-hash:<32-hex>\n` headers
    // - 2 `.mjs` files without headers (must fall back to full byte comparison)
    // - 2 non-`.mjs` `.js` files with headers (must fall back to full byte comparison)
    let mut expected_bytes = 0u64;
    for i in 0..44usize {
        let content = format!(
            "// mires-dev-hash:{:032x}\nexport const p_{i:02} = {};\n",
            i + 1,
            i
        );
        expected_bytes += content.len() as u64;
        fs::write(src_dir.join(format!("p_{i:02}.mjs")), content).unwrap();
    }
    for i in 0..2usize {
        let content = format!("export const plain_{i} = \"aaaa\";\n");
        expected_bytes += content.len() as u64;
        fs::write(src_dir.join(format!("plain_{i}.mjs")), content).unwrap();
    }
    for i in 0..2usize {
        let content = format!(
            "// mires-dev-hash:{:032x}\nexport const non_mjs_{i} = \"aaaa\";\n",
            900 + i
        );
        expected_bytes += content.len() as u64;
        fs::write(src_dir.join(format!("legacy_{i}.js")), content).unwrap();
    }

    let (bytes1, paths1) = publish_parts_dir(&src_dir, &dst_dir).unwrap();
    assert_eq!(bytes1, expected_bytes);
    assert_eq!(paths1.len(), 48);
    // Output paths must be deterministically sorted despite parallel sync.
    assert!(paths1.windows(2).all(|w| w[0] < w[1]));

    // Sleep so subsequent writes have strictly newer `src_mtime > dst_mtime` (disabling the
    // `dst_mtime > src_mtime` skip and exercising the header-hash & fallback paths!).
    let kept_dst = dst_dir.join("p_00.mjs");
    let kept_mtime_before = fs::metadata(&kept_dst).unwrap().modified().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(25));

    // 1. Rewrite `p_00.mjs` with the SAME dev-hash header and SAME length (now `src_mtime > dst_mtime`),
    //    putting a different trailing sentinel byte past offset 64: proves the header-hash fast path
    //    actually short-circuited without reading/comparing the rest of either file!
    let same_header_src = format!(
        "// mires-dev-hash:{:032x}\nexport const p_00 = 9;\n",
        1usize
    );
    fs::write(src_dir.join("p_00.mjs"), &same_header_src).unwrap();

    // 2. Rewrite `p_01.mjs` with a DIFFERENT dev-hash header (same length): must overwrite `dst`.
    let changed_header_src = format!(
        "// mires-dev-hash:{:032x}\nexport const p_01 = 9;\n",
        0xDEAD_BEEFu64
    );
    fs::write(src_dir.join("p_01.mjs"), &changed_header_src).unwrap();

    // 3. Rewrite headerless `plain_0.mjs` with same length but different body: fallback must overwrite.
    let changed_plain = "export const plain_0 = \"bbbb\";\n";
    fs::write(src_dir.join("plain_0.mjs"), changed_plain).unwrap();

    // 4. Rewrite non-`.mjs` `legacy_0.js` with SAME header comment and SAME length but different body:
    //    must NOT take `.mjs` header shortcut; fallback must overwrite!
    let changed_legacy = format!(
        "// mires-dev-hash:{:032x}\nexport const non_mjs_0 = \"bbbb\";\n",
        900usize
    );
    fs::write(src_dir.join("legacy_0.js"), &changed_legacy).unwrap();

    // 5. Remove `p_43.mjs` from `src_dir` and verify stale cleanup removes it from `dst_dir`.
    fs::remove_file(src_dir.join("p_43.mjs")).unwrap();

    let (_bytes2, paths2) = publish_parts_dir(&src_dir, &dst_dir).unwrap();
    assert_eq!(paths2.len(), 47);
    assert!(paths2.windows(2).all(|w| w[0] < w[1]));

    let kept_mtime_after = fs::metadata(&kept_dst).unwrap().modified().unwrap();
    assert_eq!(
        kept_mtime_before, kept_mtime_after,
        "identical // mires-dev-hash header must skip rewrite when src_mtime >= dst_mtime"
    );
    assert!(
        fs::read_to_string(&kept_dst)
            .unwrap()
            .contains("export const p_00 = 0;"),
        "header fast path must skip reading/rewriting the file body"
    );
    assert_eq!(
        fs::read_to_string(dst_dir.join("p_01.mjs")).unwrap(),
        changed_header_src
    );
    assert_eq!(
        fs::read_to_string(dst_dir.join("plain_0.mjs")).unwrap(),
        changed_plain
    );
    assert_eq!(
        fs::read_to_string(dst_dir.join("legacy_0.js")).unwrap(),
        changed_legacy
    );
    assert!(!dst_dir.join("p_43.mjs").exists());
}

#[test]
fn publish_artifacts_preserves_mtimes_when_mjs_dts_map_and_manifest_are_byte_identical() {
    let dir = crate::util::TempDirGuard::create_unique(&env::temp_dir(), "cargo-mires-idemp-pub")
        .unwrap();
    let deps = dir.path().join("deps");
    let out_dir = dir.path().join("dist");
    fs::create_dir_all(&deps).unwrap();

    let primary_js = b"export function hi() { return 1; }\n//# sourceMappingURL=demo-1111.map\n";
    let raw_artifact = deps.join("demo-1111");
    let uplifted = dir.path().join("demo.wasm");
    fs::write(&raw_artifact, primary_js).unwrap();
    fs::write(&uplifted, primary_js).unwrap();
    fs::write(
        deps.join("demo-1111.map"),
        r#"{"version":3,"file":"demo-1111","sources":["src/lib.rs"],"mappings":"AAAA"}"#,
    )
    .unwrap();
    fs::write(
        deps.join("demo-1111.d.ts"),
        "export function hi(): number;\n",
    )
    .unwrap();

    let manifest = test_manifest(
        BTreeMap::from([("demo".to_owned(), test_entry(EntryKind::Entry, "demo-1111"))]),
        BTreeMap::from([(
            "demo-1111".to_owned(),
            test_artifact(ArtifactKind::Program, primary_js.len() as u64, zero_sha()),
        )]),
    );
    fs::write(
        deps.join("demo-1111.artifacts.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let mut ctx = sample_context(out_dir.clone());
    ctx.workspace_root = dir.path().to_path_buf();
    let toolchain = sample_toolchain("dylib-1", "mires-link-1");

    publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();

    let out_js = out_dir.join("demo.mjs");
    let out_dts = out_dir.join("demo.d.mts");
    let out_map = out_dir.join("demo.mjs.map");
    let out_manifest = out_dir.join("demo.artifacts.json");

    let js_m1 = fs::metadata(&out_js).unwrap().modified().unwrap();
    let dts_m1 = fs::metadata(&out_dts).unwrap().modified().unwrap();
    let map_m1 = fs::metadata(&out_map).unwrap().modified().unwrap();
    let man_m1 = fs::metadata(&out_manifest).unwrap().modified().unwrap();

    std::thread::sleep(std::time::Duration::from_millis(30));

    // Re-publish identical outputs: all mtimes must remain unchanged!
    publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
    assert_eq!(fs::metadata(&out_js).unwrap().modified().unwrap(), js_m1);
    assert_eq!(fs::metadata(&out_dts).unwrap().modified().unwrap(), dts_m1);
    assert_eq!(fs::metadata(&out_map).unwrap().modified().unwrap(), map_m1);
    assert_eq!(
        fs::metadata(&out_manifest).unwrap().modified().unwrap(),
        man_m1
    );

    // Edit primary JS body only: `.mjs` updates while byte-identical `.d.mts` preserves its mtime!
    std::thread::sleep(std::time::Duration::from_millis(30));
    let updated_js = b"export function hi() { return 2; }\n//# sourceMappingURL=demo-1111.map\n";
    fs::write(&raw_artifact, updated_js).unwrap();
    fs::write(&uplifted, updated_js).unwrap();
    publish_artifacts(&ctx, &toolchain, &uplifted, Some(&raw_artifact)).unwrap();
    assert!(fs::read_to_string(&out_js).unwrap().contains("return 2;"));
    assert_ne!(fs::metadata(&out_js).unwrap().modified().unwrap(), js_m1);
    assert_eq!(fs::metadata(&out_dts).unwrap().modified().unwrap(), dts_m1);
}

#[test]
fn build_publish_lock_serializes_concurrent_holders_and_releases_on_drop() {
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    use super::plan::BuildPublishLock;

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp_dir = env::temp_dir().join(format!(
        "cargo-mires-publish-lock-test-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&tmp_dir).unwrap();
    let _tmp_guard = crate::util::TempDirGuard::new(tmp_dir.clone());
    let lock_dir = tmp_dir.join("wasm32-unknown-unknown").join("release");
    let guard = BuildPublishLock::acquire_for_build(&tmp_dir, "wasm32-unknown-unknown", true)
        .unwrap()
        .expect("valid target name acquires publish lock");
    assert!(lock_dir.join(".mires-publish-lock").exists());

    // Invalid/traversal target names fail closed to `None` without creating directories.
    assert!(
        BuildPublishLock::acquire_for_build(&tmp_dir, "../escape", true)
            .unwrap()
            .is_none()
    );

    let events = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let events_worker = Arc::clone(&events);
    let target_dir = tmp_dir;
    let worker = thread::spawn(move || {
        let _worker_guard =
            BuildPublishLock::acquire_for_build(&target_dir, "wasm32-unknown-unknown", true)
                .unwrap()
                .expect("worker acquires publish lock after main drops it");
        events_worker.lock().unwrap().push("worker_acquired");
    });

    thread::sleep(Duration::from_millis(80));
    events.lock().unwrap().push("main_releasing");
    drop(guard);
    worker.join().unwrap();

    assert_eq!(
        *events.lock().unwrap(),
        vec!["main_releasing", "worker_acquired"],
        "second build must wait until first build finishes publishing and drops BuildPublishLock"
    );
}
