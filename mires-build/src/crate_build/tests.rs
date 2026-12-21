use super::publish::{
    build_artifacts_from_json, parse_cargo_mires_json, reconcile_published_outputs, rust_str_lit,
    validate_relative_module_path, write_rust_module,
};
use super::toolchain::{
    cargo_bin_dir_from_env, cargo_mires_bin_name, locate_cargo_mires_in, mires_link_bin_name,
    resolve_toolchain_root_from, SkipEnv,
};
use super::*;
use crate::tests::TempDir;
use crate::{
    BuildError, DiscoverChunks, ModuleFormat, PanicFmt, PanicMode, Profile, RuntimeMode,
    AUTO_INSTALL_ENV,
};
use mires_config::{Edition, EntryKind};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn strings(args: &[OsString]) -> Vec<String> {
    args.iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect()
}

#[test]
fn is_target_build_detects_cargo_cfg_mires() {
    assert!(!is_target_build_from(None));
    assert!(is_target_build_from(Some(OsStr::new(""))));
    assert!(is_target_build_from(Some(OsStr::new("1"))));
}

#[test]
fn new_and_current_resolve_manifest_and_release_profile_helpers() {
    let from_dir = Crate::new("../client");
    assert_eq!(
        from_dir.manifest_path,
        PathBuf::from("../client/Cargo.toml")
    );
    assert_eq!(from_dir.crate_dir, PathBuf::from("../client"));

    let from_manifest = Crate::new("../client/Cargo.toml");
    assert_eq!(
        from_manifest.manifest_path,
        PathBuf::from("../client/Cargo.toml")
    );
    assert_eq!(from_manifest.crate_dir, PathBuf::from("../client"));

    let bare_manifest = Crate::new("Cargo.toml");
    assert_eq!(bare_manifest.manifest_path, PathBuf::from("Cargo.toml"));
    assert_eq!(bare_manifest.crate_dir, PathBuf::from("."));

    let current = Crate::current();
    assert_eq!(
        current.manifest_path.file_name(),
        Some(OsStr::new("Cargo.toml"))
    );

    let released = Crate::new("../client").release();
    assert_eq!(released.common.profile, Some(Profile::ReleaseSpeed));
    let sized = released.release_size().panic_abort();
    assert_eq!(sized.common.profile, Some(Profile::ReleaseSize));
    assert_eq!(sized.common.panic_mode, Some(PanicMode::Abort));
    assert_eq!(
        sized.panic_unwind().common.panic_mode,
        Some(PanicMode::Unwind)
    );
    let auto_profile = Crate::new("../client").release().profile_from_cargo();
    assert_eq!(auto_profile.common.profile, None);

    let sf = SingleFile::new("hello.rs").release_size().panic_abort();
    assert_eq!(sf.common.profile, Some(Profile::ReleaseSize));
    assert_eq!(sf.common.panic_mode, Some(PanicMode::Abort));
    assert_eq!(sf.panic_unwind().common.panic_mode, Some(PanicMode::Unwind));
}

#[test]
fn profile_from_env_maps_release_and_dev() {
    assert_eq!(profile_from_env(Some("release")), Profile::ReleaseSpeed);
    assert_eq!(profile_from_env(Some("debug")), Profile::Dev);
    assert_eq!(profile_from_env(Some("")), Profile::Dev);
    assert_eq!(profile_from_env(None), Profile::Dev);
}

#[test]
fn check_cfg_directives_cover_mires_and_custom_cfgs() {
    let builder = Crate::new("../client")
        .cfg("web_client")
        .cfg("mode=\"csr\"")
        .cfg("web_client");
    assert_eq!(
        builder.common.check_cfg_directives(),
        vec![
            "cargo::rustc-check-cfg=cfg(mires)".to_owned(),
            "cargo::rustc-check-cfg=cfg(web_client)".to_owned(),
            "cargo::rustc-check-cfg=cfg(mode,values(any()))".to_owned(),
        ]
    );
}

#[test]
fn default_args_use_sane_defaults_and_isolated_target_dir() {
    let builder = Crate::new("../client");
    let out_dir = Path::new("/tmp/host/target/debug/build/host-123/out");
    let target_dir = builder.resolved_target_dir(out_dir);
    assert_eq!(target_dir, PathBuf::from("/tmp/host/target/mires-target"));

    let expected_manifest = Path::new("../client")
        .join("Cargo.toml")
        .display()
        .to_string();
    let expected_target = Path::new("/tmp/host/target")
        .join("mires-target")
        .display()
        .to_string();
    let args = strings(&builder.build_args(
        out_dir,
        &target_dir,
        Profile::Dev,
        Some(Path::new("/opt/mires")),
    ));
    assert_eq!(
        args,
        [
            "build",
            "--manifest-path",
            expected_manifest.as_str(),
            "--profile",
            "dev",
            "--out-dir",
            "/tmp/host/target/debug/build/host-123/out",
            "--target-dir",
            expected_target.as_str(),
            "--mires-root",
            "/opt/mires",
            "--message-format",
            "json",
        ]
    );

    let release_args = strings(&builder.build_args(
        out_dir,
        &target_dir,
        Profile::ReleaseSpeed,
        Some(Path::new("/opt/mires")),
    ));
    assert!(release_args.contains(&"--release".to_owned()));
    assert!(!release_args.contains(&"--profile".to_owned()));

    let args_no_root = strings(&builder.build_args(out_dir, &target_dir, Profile::Dev, None));
    assert!(!args_no_root.iter().any(|arg| arg == "--mires-root"));
}

#[test]
fn resolved_target_dir_is_stable_across_cargo_out_dir_layouts_and_falls_back() {
    let builder = Crate::new("../client");

    // Relative standard and cross-target Cargo layouts.
    assert_eq!(
        builder.resolved_target_dir(Path::new("target/debug/build/foo-1234/out")),
        PathBuf::from("target/mires-target")
    );
    assert_eq!(
        builder.resolved_target_dir(Path::new(
            "target/x86_64-apple-darwin/release/build/foo-1234/out"
        )),
        PathBuf::from("target/mires-target")
    );

    // Changing OUT_DIR hashes across check/test/clippy/release all share one mires-target.
    let expected_ws_target = PathBuf::from("/ws/target/mires-target");
    for out_dir in [
        "/ws/target/debug/build/foo-aaaa1111/out",
        "/ws/target/debug/build/foo-bbbb2222/out",
        "/ws/target/release/build/foo-cccc3333/out",
        "/ws/target/x86_64-apple-darwin/release/build/foo-1234/out",
        "/ws/target/aarch64-unknown-linux-gnu/debug/build/foo-1234/out",
        "/ws/target/x86_64-pc-windows-msvc/release/build/foo-1234/out",
        "/ws/target/wasm32-unknown-unknown/debug/build/foo-1234/out",
    ] {
        assert_eq!(
            builder.resolved_target_dir(Path::new(out_dir)),
            expected_ws_target,
            "out_dir={out_dir}"
        );
    }

    // Custom CARGO_TARGET_DIR works for both host and cross-target layouts.
    assert_eq!(
        builder.resolved_target_dir(Path::new("/var/cache/my-cargo/debug/build/foo-1234/out")),
        PathBuf::from("/var/cache/my-cargo/mires-target")
    );
    assert_eq!(
        builder.resolved_target_dir(Path::new(
            "/var/cache/my-cargo/x86_64-unknown-linux-gnu/release/build/foo-1234/out"
        )),
        PathBuf::from("/var/cache/my-cargo/mires-target")
    );

    // On-disk Cargo target markers identify custom target specs and nested target dirs.
    let dir = TempDir::new("target-dir-markers");
    let outer_target = dir.path().join("target");
    fs::create_dir_all(&outer_target).unwrap();
    fs::write(outer_target.join(".cargo-lock"), "").unwrap();
    let custom_spec_out = outer_target.join("custom-board/release/build/foo-1234/out");
    assert_eq!(
        builder.resolved_target_dir(&custom_spec_out),
        outer_target.join("mires-target")
    );

    let nested_ra_target = outer_target.join("rust-analyzer");
    fs::create_dir_all(&nested_ra_target).unwrap();
    fs::write(nested_ra_target.join("CACHEDIR.TAG"), "").unwrap();
    let ra_out = nested_ra_target.join("debug/build/foo-1234/out");
    assert_eq!(
        builder.resolved_target_dir(&ra_out),
        nested_ra_target.join("mires-target")
    );

    // Non-Cargo output paths fall back cleanly to <out_dir>/mires-target.
    for custom_out in [
        "/tmp/out",
        "/tmp/custom-build/out",
        "debug/build/foo-1234/out",
        "/debug/build/foo-1234/out",
    ] {
        let path = Path::new(custom_out);
        assert_eq!(
            builder.resolved_target_dir(path),
            path.join(DEFAULT_TARGET_SUBDIR),
            "custom_out={custom_out}"
        );
    }

    // Explicit .target_dir(...) always overrides derived paths.
    let explicit = Crate::new("../client").target_dir("/explicit/mires-target");
    assert_eq!(
        explicit.resolved_target_dir(Path::new("/ws/target/debug/build/foo-1234/out")),
        PathBuf::from("/explicit/mires-target")
    );
}

#[test]
fn builder_methods_populate_all_cargo_mires_flags() {
    let builder = Crate::new("workspace/client/Cargo.toml")
        .package("client-pkg")
        .profile(Profile::ReleaseSize)
        .debug_names(true)
        .format(ModuleFormat::Esm)
        .runtime(RuntimeMode::External)
        .shim_module("host-dom")
        .dts(false)
        .source_map(false)
        .npm(true)
        .panic_mode(PanicMode::Abort)
        .cfg("web_client")
        .cfg("mode=\"hydrate\"")
        .chunk("app", "boot")
        .chunk("counter", "mount_counter")
        .shared_chunk("common")
        .discover_chunks(DiscoverChunks::On)
        .out_dir("/custom/out")
        .target_dir("/custom/target")
        .toolchain_root("/custom/mires")
        .auto_install(true)
        .feature("feat-a")
        .feature("feat-b")
        .no_default_features(true);

    let out_dir = builder.common.out_dir.clone().unwrap();
    let target_dir = builder.resolved_target_dir(&out_dir);
    assert_eq!(target_dir, PathBuf::from("/custom/target"));
    assert!(builder.common.auto_install);

    let args = strings(&builder.build_args(
        &out_dir,
        &target_dir,
        builder.common.profile.unwrap(),
        builder.common.toolchain_root.as_deref(),
    ));
    assert_eq!(
        args,
        [
            "build",
            "--manifest-path",
            "workspace/client/Cargo.toml",
            "--package",
            "client-pkg",
            "--profile",
            "release-size",
            "--debug-names",
            "--runtime",
            "external",
            "--shim-module",
            "host-dom",
            "--no-dts",
            "--no-source-map",
            "--npm",
            "--panic",
            "abort",
            "--cfg",
            "web_client",
            "--cfg",
            "mode=\"hydrate\"",
            "--chunk",
            "app:boot",
            "--chunk",
            "counter:mount_counter",
            "--shared-chunk",
            "common",
            "--discover-chunks",
            "on",
            "--out-dir",
            "/custom/out",
            "--target-dir",
            "/custom/target",
            "--mires-root",
            "/custom/mires",
            "--no-default-features",
            "--features",
            "feat-a",
            "--features",
            "feat-b",
            "--message-format",
            "json",
        ]
    );

    let all_feat_args = strings(
        &Crate::new("workspace/client")
            .all_features(true)
            .build_args(&out_dir, &target_dir, Profile::Dev, None),
    );
    assert!(all_feat_args.contains(&"--all-features".to_owned()));
    assert!(!all_feat_args.contains(&"--no-default-features".to_owned()));
}

#[test]
fn auto_install_controls_env_var_on_spawned_command() {
    let out_dir = Path::new("/tmp/out");
    let target_dir = Path::new("/tmp/out/mires-target");

    let default_cmd = Crate::new("../client").build_command(
        Path::new("cargo-mires"),
        out_dir,
        target_dir,
        Profile::Dev,
        None,
    );
    assert!(default_cmd
        .get_envs()
        .all(|(key, _)| key != OsStr::new(AUTO_INSTALL_ENV)));

    let auto_cmd = Crate::new("../client").auto_install(true).build_command(
        Path::new("cargo-mires"),
        out_dir,
        target_dir,
        Profile::Dev,
        None,
    );
    assert_eq!(
        auto_cmd
            .get_envs()
            .find(|(key, _)| *key == OsStr::new(AUTO_INSTALL_ENV)),
        Some((OsStr::new(AUTO_INSTALL_ENV), Some(OsStr::new("1"))))
    );
}

#[test]
fn resolve_toolchain_root_omits_root_outside_checkout_when_unconfigured() {
    let non_checkout = TempDir::new("non-checkout-root");
    let checkout = TempDir::new("fake-checkout-root");
    fs::create_dir_all(checkout.path().join("patches")).unwrap();
    fs::create_dir_all(checkout.path().join("mires-std")).unwrap();
    fs::write(checkout.path().join("rust-toolchain.toml"), "").unwrap();

    assert_eq!(
        resolve_toolchain_root_from(None, None, non_checkout.path()),
        None
    );
    assert_eq!(
        resolve_toolchain_root_from(None, Some(OsStr::new("")), non_checkout.path()),
        None
    );
    assert_eq!(
        resolve_toolchain_root_from(None, None, checkout.path()),
        Some(checkout.path().to_path_buf())
    );
    assert_eq!(
        resolve_toolchain_root_from(None, Some(OsStr::new("/env/mires")), checkout.path()),
        Some(PathBuf::from("/env/mires"))
    );
    assert_eq!(
        resolve_toolchain_root_from(
            Some(Path::new("/explicit/mires")),
            Some(OsStr::new("/env/mires")),
            checkout.path(),
        ),
        Some(PathBuf::from("/explicit/mires"))
    );
}

#[test]
fn cargo_bin_dir_prefers_cargo_home_then_home_dot_cargo() {
    assert_eq!(
        cargo_bin_dir_from_env(
            Some(OsStr::new("/custom/cargo")),
            Some(OsStr::new("/home/u"))
        ),
        Some(PathBuf::from("/custom/cargo/bin"))
    );
    assert_eq!(
        cargo_bin_dir_from_env(Some(OsStr::new("")), Some(OsStr::new("/home/u"))),
        Some(PathBuf::from("/home/u/.cargo/bin"))
    );
    assert_eq!(
        cargo_bin_dir_from_env(None, Some(OsStr::new("/home/u"))),
        Some(PathBuf::from("/home/u/.cargo/bin"))
    );
    assert_eq!(cargo_bin_dir_from_env(None, None), None);
}

#[test]
fn locate_cargo_mires_follows_exact_precedence_and_reports_install_hints() {
    let root = TempDir::new("locate-cargo-mires");
    let cargo_bin = TempDir::new("locate-cargo-mires-cargo-bin");
    let path_dir = TempDir::new("locate-cargo-mires-path");
    let bin = cargo_mires_bin_name();

    let err = locate_cargo_mires_in(
        Some(root.path()),
        Some(cargo_bin.path()),
        Some(path_dir.path().as_os_str()),
    )
    .unwrap_err();
    assert!(matches!(err, BuildError::CargoMiresMissing { .. }), "{err}");
    let msg = err.to_string();
    assert!(msg.contains("cargo binstall cargo-mires"), "{msg}");
    assert!(msg.contains("cargo install cargo-mires"), "{msg}");
    assert!(
        msg.contains("cargo build --release -p cargo-mires"),
        "{msg}"
    );

    let on_path = path_dir.path().join(bin);
    fs::write(&on_path, "").unwrap();
    assert_eq!(
        locate_cargo_mires_in(
            Some(root.path()),
            Some(cargo_bin.path()),
            Some(path_dir.path().as_os_str()),
        )
        .unwrap(),
        on_path
    );

    let in_cargo_bin = cargo_bin.path().join(bin);
    fs::write(&in_cargo_bin, "").unwrap();
    assert_eq!(
        locate_cargo_mires_in(
            Some(root.path()),
            Some(cargo_bin.path()),
            Some(path_dir.path().as_os_str()),
        )
        .unwrap(),
        in_cargo_bin
    );

    let bundle_bin = root.path().join("bin").join(bin);
    fs::create_dir_all(bundle_bin.parent().unwrap()).unwrap();
    fs::write(&bundle_bin, "").unwrap();
    assert_eq!(
        locate_cargo_mires_in(
            Some(root.path()),
            Some(cargo_bin.path()),
            Some(path_dir.path().as_os_str()),
        )
        .unwrap(),
        bundle_bin
    );

    let debug_bin = root.path().join("target/debug").join(bin);
    fs::create_dir_all(debug_bin.parent().unwrap()).unwrap();
    fs::write(&debug_bin, "").unwrap();
    assert_eq!(
        locate_cargo_mires_in(
            Some(root.path()),
            Some(cargo_bin.path()),
            Some(path_dir.path().as_os_str()),
        )
        .unwrap(),
        debug_bin
    );

    let release_bin = root.path().join("target/release").join(bin);
    fs::create_dir_all(release_bin.parent().unwrap()).unwrap();
    fs::write(&release_bin, "").unwrap();
    assert_eq!(
        locate_cargo_mires_in(
            Some(root.path()),
            Some(cargo_bin.path()),
            Some(path_dir.path().as_os_str()),
        )
        .unwrap(),
        release_bin
    );
}

#[test]
fn rerun_directives_watch_env_manifest_src_and_toolchain_binaries() {
    let dir = TempDir::new("crate-rerun");
    fs::create_dir_all(dir.path().join("src/nested")).unwrap();
    fs::write(
        dir.path().join("Cargo.toml"),
        "[package]\nname = \"demo\"\n",
    )
    .unwrap();
    fs::write(dir.path().join("src/lib.rs"), "").unwrap();
    fs::write(dir.path().join("src/nested/mod.rs"), "").unwrap();
    fs::write(dir.path().join("src/notes.txt"), "").unwrap();

    let directives = Crate::new(dir.path()).rerun_directives(None);
    assert!(directives.contains(&format!("cargo:rerun-if-env-changed={SKIP_BUILD_ENV}")));
    assert!(directives.contains(&"cargo:rerun-if-env-changed=MIRES_ROOT".to_owned()));
    assert!(directives.contains(&"cargo:rerun-if-env-changed=PROFILE".to_owned()));
    assert!(directives.contains(&format!(
        "cargo:rerun-if-changed={}",
        dir.path().join("Cargo.toml").display()
    )));
    assert!(directives.contains(&format!(
        "cargo:rerun-if-changed={}",
        dir.path().join("src").display()
    )));
    assert!(directives.contains(&format!(
        "cargo:rerun-if-changed={}",
        dir.path().join("src").join("lib.rs").display()
    )));
    assert!(directives.contains(&format!(
        "cargo:rerun-if-changed={}",
        dir.path()
            .join("src")
            .join("nested")
            .join("mod.rs")
            .display()
    )));
    assert!(!directives.iter().any(|line| line.contains("notes.txt")));

    let bundle = TempDir::new("crate-rerun-bundle");
    let linker = bundle.path().join("bin").join(mires_link_bin_name());
    fs::create_dir_all(linker.parent().unwrap()).unwrap();
    fs::write(&linker, "").unwrap();
    let bundle_directives = Crate::new(dir.path()).rerun_directives(Some(bundle.path()));
    assert!(bundle_directives.contains(&format!("cargo:rerun-if-changed={}", linker.display())));
}

#[test]
fn parse_cargo_mires_json_validates_schema_and_tolerates_prefixed_lines() {
    let payload = serde_json::json!({
        "schema": 2,
        "package": "demo",
        "profile": "dev",
        "format": "esm",
        "runtime": "inline",
        "out_dir": "/tmp/out",
        "program": "/tmp/out/demo.mjs",
        "chunks": [],
        "dep_files": ["/ws/shared/src/lib.rs"],
        "elapsed_secs": 0.1
    });
    let noisy = format!("Installed Mires toolchain v0.1.0\n{payload}\n");
    let parsed = parse_cargo_mires_json(&noisy).unwrap();
    assert_eq!(parsed.program, PathBuf::from("/tmp/out/demo.mjs"));
    assert!(parsed.external_imports.is_empty());
    assert_eq!(
        parsed.dep_files,
        vec![PathBuf::from("/ws/shared/src/lib.rs")]
    );

    let wrong_schema = serde_json::json!({
        "schema": 99,
        "out_dir": "/tmp/out",
        "program": "/tmp/out/demo.mjs"
    });
    assert!(matches!(
        parse_cargo_mires_json(&wrong_schema.to_string()),
        Err(BuildError::InvalidCargoMiresJson { .. })
    ));
    assert!(matches!(
        parse_cargo_mires_json("not json at all"),
        Err(BuildError::InvalidCargoMiresJson { .. })
    ));
}

#[test]
#[cfg(not(target_os = "windows"))]
fn build_parses_json_chunks_manifest_and_emits_compilable_rust_module() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new("crate-build-e2e-json");
    let client_dir = dir.path().join("client");
    fs::create_dir_all(client_dir.join("src")).unwrap();
    fs::write(
        client_dir.join("Cargo.toml"),
        "[package]\nname = \"demo-client\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    fs::write(client_dir.join("src/lib.rs"), "").unwrap();

    let toolchain_dir = dir.path().join("mires");
    let bundle_bin_dir = toolchain_dir.join("bin");
    fs::create_dir_all(&bundle_bin_dir).unwrap();
    let out_dir = dir.path().join("out");
    let recorded_args = dir.path().join("recorded-args.txt");
    let recorded_env = dir.path().join("recorded-env.txt");
    let fake_cargo_mires = bundle_bin_dir.join("cargo-mires");

    let entry_js = "export function hi() {}\n";
    let entry_sha = format!("{:x}", Sha256::digest(entry_js.as_bytes()));
    let chunk_js = "export function mount_counter() {}\n";
    let chunk_sha = format!("{:x}", Sha256::digest(chunk_js.as_bytes()));
    let manifest_text = r#"{"schema":3,"object_format":1,"jir_schema":1,"semantic_policy":"faithful","syntax_ceiling":"latest","entries":{},"artifacts":{}}"#;

    let json_payload = serde_json::json!({
        "schema": 2,
        "package": "demo-client",
        "profile": "dev",
        "format": "esm",
        "runtime": "external",
        "out_dir": out_dir,
        "program": out_dir.join("demo_client.mjs"),
        "source_map": out_dir.join("demo_client.mjs.map"),
        "dts": out_dir.join("demo_client.d.mts"),
        "runtime_file": out_dir.join("shim.mjs"),
        "package_json": null,
        "manifest_path": out_dir.join("demo_client.artifacts.json"),
        "manifest": {
            "schema": 3,
            "object_format": 1,
            "jir_schema": 1,
            "semantic_policy": "faithful",
            "syntax_ceiling": "latest",
            "entries": {},
            "artifacts": {}
        },
        "chunks": [
            {
                "name": "counter",
                "kind": "entry",
                "path": out_dir.join("counter.js"),
                "source_map": out_dir.join("counter.js.map"),
                "dts": out_dir.join("counter.d.ts"),
                "sha256": chunk_sha,
                "bytes": chunk_js.len()
            }
        ],
        "external_imports": ["react", "solid-js/web"],
        "dep_files": [
            client_dir.join("Cargo.toml"),
            dir.path().join("shared/src/lib.rs")
        ],
        "elapsed_secs": 0.02
    });

    let script = format!(
        concat!(
            "#!/usr/bin/env bash\n",
            "set -euo pipefail\n",
            "printf '%s\\n' \"$@\" >'{}'\n",
            "printf '%s' \"${{MIRES_AUTO_INSTALL:-unset}}\" >'{}'\n",
            "out='{}'\n",
            "mkdir -p \"$out\"\n",
            "printf '%s' '{}' >\"$out/demo_client.mjs\"\n",
            "printf '{{\"version\":3}}' >\"$out/demo_client.mjs.map\"\n",
            "printf 'export function hi(): void;\\n' >\"$out/demo_client.d.mts\"\n",
            "printf 'export const __rt = {{}};\\n' >\"$out/shim.mjs\"\n",
            "printf '%s' '{}' >\"$out/counter.js\"\n",
            "printf '{{\"version\":3}}' >\"$out/counter.js.map\"\n",
            "printf 'export function mount_counter(): void;\\n' >\"$out/counter.d.ts\"\n",
            "printf '%s' '{}' >\"$out/demo_client.artifacts.json\"\n",
            "printf '%s\\n' '{}'\n",
        ),
        recorded_args.display(),
        recorded_env.display(),
        out_dir.display(),
        entry_js,
        chunk_js,
        manifest_text,
        json_payload,
    );
    fs::write(&fake_cargo_mires, script).unwrap();
    fs::set_permissions(&fake_cargo_mires, fs::Permissions::from_mode(0o755)).unwrap();

    let artifacts = Crate::new(&client_dir)
        .profile(Profile::Dev)
        .runtime(RuntimeMode::External)
        .cfg("client_mode")
        .chunk("counter", "mount_counter")
        .discover_chunks(DiscoverChunks::On)
        .out_dir(&out_dir)
        .toolchain_root(&toolchain_dir)
        .auto_install(true)
        .emit_rust_module("client_assets.rs")
        .build()
        .unwrap();

    assert_eq!(artifacts.program, out_dir.join("demo_client.mjs"));
    assert_eq!(
        artifacts.source_map,
        Some(out_dir.join("demo_client.mjs.map"))
    );
    assert_eq!(artifacts.dts, Some(out_dir.join("demo_client.d.mts")));
    assert_eq!(artifacts.runtime, Some(out_dir.join("shim.mjs")));
    assert_eq!(artifacts.package_json, None);
    assert_eq!(artifacts.out_dir, out_dir);
    assert_eq!(
        artifacts.manifest_path,
        Some(out_dir.join("demo_client.artifacts.json"))
    );
    assert_eq!(artifacts.manifest_json.as_deref(), Some(manifest_text));
    assert_eq!(
        artifacts.manifest(),
        Some(ArtifactManifestFile {
            path: out_dir.join("demo_client.artifacts.json"),
            json: manifest_text.to_owned(),
        })
    );
    assert_eq!(artifacts.chunks.len(), 1);
    assert_eq!(artifacts.chunks[0].name, "counter");
    assert_eq!(artifacts.chunks[0].kind, EntryKind::Entry);
    assert_eq!(artifacts.chunks[0].sha256.as_str(), chunk_sha);
    assert_eq!(
        artifacts.external_imports,
        vec!["react".to_owned(), "solid-js/web".to_owned()]
    );

    let module_path = artifacts.rust_module.as_ref().expect("rust_module emitted");
    assert_eq!(module_path, &out_dir.join("client_assets.rs"));
    let generated = fs::read_to_string(module_path).unwrap();
    assert!(generated.contains("pub const ENTRY_NAME: &str = \"demo_client.mjs\";"));
    assert!(generated.contains(&format!("pub const ENTRY_SHA256: &str = \"{entry_sha}\";")));
    assert!(generated.contains("pub const CHUNKS: &[ChunkAsset]"));
    assert!(generated.contains("pub const FILES: &[(&str, &[u8])]"));
    assert!(generated.contains("pub const EXTERNAL_IMPORTS: &[&str]"));
    assert!(generated.contains("\"react\""));
    assert!(generated.contains("\"solid-js/web\""));
    assert!(generated.contains("pub const MANIFEST_JSON: Option<&str>"));

    // Verify the generated Rust module compiles cleanly with `rustc --deny warnings`.
    let wrapper_rs = dir.path().join("check_assets.rs");
    fs::write(
        &wrapper_rs,
        format!(
            "#![deny(warnings)]\n\
             pub mod assets {{\n\
                 include!({});\n\
             }}\n\
             pub fn check() -> (&'static str, &'static str, &'static str, usize, usize, &'static [&'static str], bool) {{\n\
                 (\n\
                     assets::ENTRY_NAME,\n\
                     assets::ENTRY_JS,\n\
                     assets::ENTRY_SHA256,\n\
                     assets::CHUNKS.len(),\n\
                     assets::FILES.len(),\n\
                     assets::EXTERNAL_IMPORTS,\n\
                     assets::SOURCE_MAP.is_some() && assets::MANIFEST_JSON.is_some(),\n\
                 )\n\
             }}\n",
            rust_str_lit(&module_path.display().to_string()),
        ),
    )
    .unwrap();
    let rmeta = dir.path().join("libcheck_assets.rmeta");
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| OsString::from("rustc"));
    let compile = Command::new(&rustc)
        .args([
            "--crate-type",
            "lib",
            "--edition",
            "2021",
            "--emit=metadata",
            "-o",
        ])
        .arg(&rmeta)
        .arg(&wrapper_rs)
        .output()
        .expect("invoke rustc to check generated module");
    assert!(
        compile.status.success(),
        "generated Rust module failed to compile:\n{}\n---\n{generated}",
        String::from_utf8_lossy(&compile.stderr),
    );

    assert_eq!(fs::read_to_string(&recorded_env).unwrap(), "1");
    let recorded: Vec<String> = fs::read_to_string(&recorded_args)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    let target_idx = recorded
        .iter()
        .position(|arg| arg == "--target-dir")
        .expect("--target-dir must always be passed");
    assert_eq!(
        PathBuf::from(&recorded[target_idx + 1]),
        out_dir.join("mires-target")
    );
    assert!(recorded
        .windows(2)
        .any(|w| w == ["--message-format", "json"]));
    assert!(recorded.windows(2).any(|w| w == ["--cfg", "client_mode"]));
    assert!(recorded
        .windows(2)
        .any(|w| w == ["--chunk", "counter:mount_counter"]));
    assert!(recorded
        .windows(2)
        .any(|w| w == ["--discover-chunks", "on"]));
}

#[test]
fn skip_build_detection_respects_env_clippy_and_rust_analyzer() {
    let default_builder = Crate::new("../client");
    for truthy in ["1", "true", "TRUE", "yes", "on", " 1 "] {
        let env = SkipEnv {
            skip_build: Some(OsString::from(truthy)),
            ..SkipEnv::default()
        };
        assert!(
            default_builder.should_skip_build(&env),
            "expected skip for {SKIP_BUILD_ENV}={truthy}"
        );
    }
    for falsy in ["0", "false", "no", "off", ""] {
        let env = SkipEnv {
            skip_build: Some(OsString::from(falsy)),
            ..SkipEnv::default()
        };
        assert!(
            !default_builder.should_skip_build(&env),
            "expected build for {SKIP_BUILD_ENV}={falsy}"
        );
    }
    assert!(!default_builder.should_skip_build(&SkipEnv::default()));

    // Default builder does not skip on clippy or rust-analyzer unless opted in.
    let clippy_env = SkipEnv {
        cargo_cfg_clippy: Some(OsString::from("")),
        ..SkipEnv::default()
    };
    assert!(!default_builder.should_skip_build(&clippy_env));

    let ra_env = SkipEnv {
        rustc_wrapper: Some(OsString::from("/usr/local/bin/rust-analyzer")),
        ..SkipEnv::default()
    };
    assert!(!default_builder.should_skip_build(&ra_env));

    // `.skip_on_clippy(true)` detects CARGO_CFG_CLIPPY and clippy-driver wrappers.
    let clippy_builder = Crate::new("../client").skip_on_clippy(true);
    assert!(clippy_builder.should_skip_build(&clippy_env));
    assert!(clippy_builder.should_skip_build(&SkipEnv {
        rustc_workspace_wrapper: Some(OsString::from("/toolchain/bin/clippy-driver")),
        ..SkipEnv::default()
    }));
    assert!(!clippy_builder.should_skip_build(&ra_env));
    assert!(clippy_builder
        .skip_env_rerun_directives()
        .contains(&"cargo:rerun-if-env-changed=CARGO_CFG_CLIPPY".to_owned()));

    // Explicit MIRES_SKIP_BUILD=0 overrides skip_on_clippy.
    assert!(!clippy_builder.should_skip_build(&SkipEnv {
        skip_build: Some(OsString::from("0")),
        cargo_cfg_clippy: Some(OsString::from("1")),
        ..SkipEnv::default()
    }));

    // `.skip_on_rust_analyzer(true)` detects RUSTC_WRAPPER ending with rust-analyzer.
    let ra_builder = Crate::new("../client").skip_on_rust_analyzer(true);
    assert!(ra_builder.should_skip_build(&ra_env));
    assert!(ra_builder.should_skip_build(&SkipEnv {
        rustc_wrapper: Some(OsString::from(r"C:\tools\rust-analyzer.exe")),
        ..SkipEnv::default()
    }));
    assert!(!ra_builder.should_skip_build(&SkipEnv {
        rustc_wrapper: Some(OsString::from("/usr/local/bin/sccache")),
        ..SkipEnv::default()
    }));
    assert!(!ra_builder.should_skip_build(&SkipEnv {
        skip_build: Some(OsString::from("false")),
        rustc_wrapper: Some(OsString::from("/usr/local/bin/rust-analyzer")),
        ..SkipEnv::default()
    }));
}

#[test]
fn skip_build_writes_stub_program_and_compilable_rust_module_without_cargo_mires() {
    let dir = TempDir::new("crate-skip-build-stub");
    let client_dir = dir.path().join("client");
    fs::create_dir_all(client_dir.join("src")).unwrap();
    fs::write(
        client_dir.join("Cargo.toml"),
        "[package]\nname = \"demo-client\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    let out_dir = dir.path().join("out");
    let empty_toolchain = dir.path().join("empty-toolchain");
    fs::create_dir_all(&empty_toolchain).unwrap();

    let skip_env = SkipEnv {
        skip_build: Some(OsString::from("1")),
        ..SkipEnv::default()
    };
    let artifacts = Crate::new(&client_dir)
        .out_dir(&out_dir)
        .toolchain_root(&empty_toolchain)
        .emit_rust_module("client_assets.rs")
        .build_with_env(&skip_env)
        .unwrap();

    assert_eq!(artifacts.program, out_dir.join("demo_client.mjs"));
    assert!(artifacts.program.is_file());
    assert_eq!(artifacts.out_dir, out_dir);
    assert_eq!(artifacts.source_map, None);
    assert_eq!(artifacts.dts, None);
    assert_eq!(artifacts.runtime, None);
    assert_eq!(artifacts.package_json, None);
    assert!(artifacts.chunks.is_empty());
    assert!(artifacts.external_imports.is_empty());
    assert_eq!(artifacts.manifest_path, None);
    assert_eq!(artifacts.manifest_json, None);

    let module_path = artifacts.rust_module.as_ref().expect("stub rust_module");
    assert_eq!(module_path, &out_dir.join("client_assets.rs"));
    let generated = fs::read_to_string(module_path).unwrap();
    for expected in [
        "pub const ENTRY_NAME: &str = \"demo_client.mjs\";",
        "pub const ENTRY_JS: &str = include_str!(",
        "pub const ENTRY_SHA256: &str = ",
        "pub const SOURCE_MAP: Option<&str> = None;",
        "pub struct ChunkAsset {",
        "pub const CHUNKS: &[ChunkAsset] = &[",
        "pub const FILES: &[(&str, &[u8])] = &[",
        "pub const EXTERNAL_IMPORTS: &[&str] = &[",
        "pub const MANIFEST_JSON: Option<&str> = None;",
    ] {
        assert!(
            generated.contains(expected),
            "missing `{expected}` in stub rust_module:\n{generated}"
        );
    }

    // Verify the stub Rust module compiles cleanly under `#![deny(warnings)]`.
    let wrapper_rs = dir.path().join("check_stub_assets.rs");
    fs::write(
        &wrapper_rs,
        format!(
            "#![deny(warnings)]\n\
             pub mod assets {{\n\
                 include!({});\n\
             }}\n\
             pub fn check() -> (\n\
                 &'static str,\n\
                 &'static str,\n\
                 &'static str,\n\
                 Option<&'static str>,\n\
                 &'static [assets::ChunkAsset],\n\
                 &'static [(&'static str, &'static [u8])],\n\
                 &'static [&'static str],\n\
                 Option<&'static str>,\n\
             ) {{\n\
                 (\n\
                     assets::ENTRY_NAME,\n\
                     assets::ENTRY_JS,\n\
                     assets::ENTRY_SHA256,\n\
                     assets::SOURCE_MAP,\n\
                     assets::CHUNKS,\n\
                     assets::FILES,\n\
                     assets::EXTERNAL_IMPORTS,\n\
                     assets::MANIFEST_JSON,\n\
                 )\n\
             }}\n",
            rust_str_lit(&module_path.display().to_string()),
        ),
    )
    .unwrap();
    let rmeta = dir.path().join("libcheck_stub_assets.rmeta");
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| OsString::from("rustc"));
    let compile = Command::new(&rustc)
        .args([
            "--crate-type",
            "lib",
            "--edition",
            "2021",
            "--emit=metadata",
            "-o",
        ])
        .arg(&rmeta)
        .arg(&wrapper_rs)
        .output()
        .expect("invoke rustc to check stub module");
    assert!(
        compile.status.success(),
        "stub Rust module failed to compile:\n{}\n---\n{generated}",
        String::from_utf8_lossy(&compile.stderr),
    );

    // Verify skip_on_clippy and skip_on_rust_analyzer also produce stubs without cargo-mires.
    let clippy_out = dir.path().join("out-clippy");
    let clippy_artifacts = Crate::new(&client_dir)
        .skip_on_clippy(true)
        .out_dir(&clippy_out)
        .toolchain_root(&empty_toolchain)
        .build_with_env(&SkipEnv {
            cargo_cfg_clippy: Some(OsString::from("")),
            ..SkipEnv::default()
        })
        .unwrap();
    assert!(clippy_artifacts.program.is_file());

    let ra_out = dir.path().join("out-ra");
    let ra_artifacts = Crate::new(&client_dir)
        .skip_on_rust_analyzer(true)
        .format(ModuleFormat::Esm)
        .out_dir(&ra_out)
        .toolchain_root(&empty_toolchain)
        .build_with_env(&SkipEnv {
            rustc_wrapper: Some(OsString::from("/opt/bin/rust-analyzer")),
            ..SkipEnv::default()
        })
        .unwrap();
    assert_eq!(ra_artifacts.program, ra_out.join("demo_client.mjs"));
    assert!(ra_artifacts.program.is_file());
}

#[test]
fn external_imports_parses_json_and_renders_into_rust_module() {
    let dir = TempDir::new("external-imports");
    let out_dir = dir.path().join("out");
    fs::create_dir_all(&out_dir).unwrap();
    let program = out_dir.join("app.mjs");
    fs::write(&program, "import 'react';\nexport function run() {}\n").unwrap();

    // Older cargo-mires JSON without `external_imports` stays backward-compatible.
    let legacy_json = serde_json::json!({
        "schema": 2,
        "out_dir": out_dir,
        "program": program,
    });
    let legacy_parsed = parse_cargo_mires_json(&legacy_json.to_string()).unwrap();
    let legacy_artifacts = build_artifacts_from_json(legacy_parsed).unwrap();
    assert!(legacy_artifacts.external_imports.is_empty());

    // JSON with `external_imports` surfaces them on CrateArtifacts and in EXTERNAL_IMPORTS.
    let modern_json = serde_json::json!({
        "schema": 2,
        "out_dir": out_dir,
        "program": program,
        "external_imports": ["react", "solid-js/web", "@scope/ui"],
    });
    let parsed = parse_cargo_mires_json(&modern_json.to_string()).unwrap();
    assert_eq!(
        parsed.external_imports,
        vec!["react", "solid-js/web", "@scope/ui"]
    );
    let artifacts = build_artifacts_from_json(parsed).unwrap();
    assert_eq!(
        artifacts.external_imports,
        vec!["react", "solid-js/web", "@scope/ui"]
    );

    let module_path = write_rust_module(&artifacts, "assets.rs").unwrap();
    let generated = fs::read_to_string(&module_path).unwrap();
    assert!(
        generated.contains(
            "pub const EXTERNAL_IMPORTS: &[&str] = &[\n    \"react\",\n    \"solid-js/web\",\n    \"@scope/ui\",\n];"
        ),
        "unexpected EXTERNAL_IMPORTS rendering:\n{generated}"
    );
}

#[test]
fn rejects_escaping_rust_module_paths() {
    assert!(validate_relative_module_path("").is_err());
    assert!(validate_relative_module_path("../escape.rs").is_err());
    assert!(validate_relative_module_path("/abs/path.rs").is_err());
    assert!(validate_relative_module_path("client_assets.rs").is_ok());
    assert!(validate_relative_module_path("gen/client_assets.rs").is_ok());
}

#[test]
fn reconcile_published_outputs_prunes_stale_chunks_and_preserves_unrelated_files() {
    let dir = TempDir::new("reconcile-stale");
    let out_dir = dir.path().join("out");
    fs::create_dir_all(out_dir.join("nested")).unwrap();

    let outside = dir.path().join("outside.mjs");
    fs::write(&outside, "// keep outside").unwrap();

    let unrelated = out_dir.join("user_custom.mjs");
    fs::write(&unrelated, "// unrelated build.rs file").unwrap();

    let stamp_path = out_dir.join(".mires-published-test.txt");

    // First build emits counter + filter (plus nested chunk file).
    for rel in [
        "counter.mjs",
        "filter.mjs",
        "filter.d.mts",
        "filter.mjs.map",
        "nested/old.mjs",
    ] {
        fs::write(out_dir.join(rel), "// build 1").unwrap();
    }
    let build1: BTreeSet<String> = [
        "counter.mjs",
        "filter.mjs",
        "filter.d.mts",
        "filter.mjs.map",
        "nested/old.mjs",
        "../outside.mjs", // tampered entry must be ignored
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    reconcile_published_outputs(&out_dir, &stamp_path, &build1).unwrap();

    // Second build renames filter -> order and drops nested/old.mjs.
    for rel in ["counter.mjs", "order.mjs", "order.d.mts"] {
        fs::write(out_dir.join(rel), "// build 2").unwrap();
    }
    let build2: BTreeSet<String> = ["counter.mjs", "order.mjs", "order.d.mts"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    reconcile_published_outputs(&out_dir, &stamp_path, &build2).unwrap();

    // Stale outputs and empty nested dir are removed.
    assert!(!out_dir.join("filter.mjs").exists());
    assert!(!out_dir.join("filter.d.mts").exists());
    assert!(!out_dir.join("filter.mjs.map").exists());
    assert!(!out_dir.join("nested/old.mjs").exists());
    assert!(!out_dir.join("nested").exists());

    // Current outputs, unrelated OUT_DIR files, and outside files remain intact.
    assert!(out_dir.join("counter.mjs").is_file());
    assert!(out_dir.join("order.mjs").is_file());
    assert!(out_dir.join("order.d.mts").is_file());
    assert!(unrelated.is_file());
    assert!(outside.is_file());
}

#[test]
fn single_file_builder_resolves_defaults_flags_and_rerun_directives() {
    let dir = TempDir::new("single-file-builder");
    let input = dir.path().join("hello.rs");
    fs::write(
        &input,
        "#[no_mangle] pub extern \"C\" fn hi() -> i32 { 1 }\n",
    )
    .unwrap();

    let default_builder = SingleFile::new(&input);
    let out_dir = Path::new("/tmp/out");
    let default_out = default_builder.resolved_output_path(out_dir);
    assert_eq!(default_out, out_dir.join("hello.mjs"));
    let default_args = strings(&default_builder.build_args(&default_out, Profile::Dev, None));
    assert_eq!(
        default_args,
        [
            "compile",
            input.to_string_lossy().as_ref(),
            "--out",
            default_out.to_string_lossy().as_ref(),
            "--profile",
            "dev",
            "--format",
            "esm",
            "--runtime",
            "inline",
            "--dts",
            "--source-map",
            "--message-format",
            "json",
        ]
    );

    let full_builder = SingleFile::new(&input)
        .out_dir("/custom/out")
        .output_name("widget.js")
        .release()
        .profile(Profile::ReleaseSize)
        .format(ModuleFormat::Esm)
        .runtime(RuntimeMode::External)
        .shim_module("./rt.js")
        .dts(false)
        .source_map(false)
        .debug_names(true)
        .panic_mode(PanicMode::Abort)
        .edition("2024")
        .cfg("client")
        .extern_crate("abi", "/deps/libabi.rlib")
        .search_dir("/deps")
        .toolchain_root("/opt/mires")
        .auto_install(true);

    let custom_out = full_builder.resolved_output_path(Path::new("/custom/out"));
    assert_eq!(custom_out, Path::new("/custom/out").join("widget.js"));
    let full_args = strings(&full_builder.build_args(
        &custom_out,
        full_builder.common.profile.unwrap(),
        full_builder.common.toolchain_root.as_deref(),
    ));
    assert_eq!(
        full_args,
        [
            "compile",
            input.to_string_lossy().as_ref(),
            "--out",
            custom_out.to_string_lossy().as_ref(),
            "--profile",
            "release-size",
            "--debug-names",
            "--format",
            "esm",
            "--runtime",
            "external",
            "--shim-module",
            "./rt.js",
            "--no-dts",
            "--no-source-map",
            "--panic",
            "abort",
            "--edition",
            "2024",
            "--cfg",
            "client",
            "--extern",
            "abi=/deps/libabi.rlib",
            "--search",
            "/deps",
            "--mires-root",
            "/opt/mires",
            "--message-format",
            "json",
        ]
    );

    let reruns = full_builder.rerun_directives(None);
    assert!(reruns.contains(&"cargo:rerun-if-env-changed=MIRES_ROOT".to_owned()));
    assert!(reruns.contains(&"cargo:rerun-if-env-changed=PROFILE".to_owned()));
    assert!(reruns.contains(&format!("cargo:rerun-if-changed={}", input.display())));
    assert!(reruns.contains(&"cargo:rerun-if-changed=/deps/libabi.rlib".to_owned()));
}

#[test]
#[cfg(not(target_os = "windows"))]
fn single_file_build_delegates_to_cargo_mires_compile_and_parses_json() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new("single-file-e2e-json");
    let input = dir.path().join("app.rs");
    fs::write(
        &input,
        "#[no_mangle] pub extern \"C\" fn answer() -> i32 { 42 }\n",
    )
    .unwrap();

    let toolchain_dir = dir.path().join("mires");
    let bundle_bin_dir = toolchain_dir.join("bin");
    fs::create_dir_all(&bundle_bin_dir).unwrap();
    let out_dir = dir.path().join("out");
    let recorded_args = dir.path().join("recorded-compile-args.txt");
    let fake_cargo_mires = bundle_bin_dir.join("cargo-mires");

    let manifest_text = r#"{"schema":3,"entries":{},"artifacts":{}}"#;
    let json_payload = serde_json::json!({
        "schema": 2,
        "input": input,
        "crate_name": "app",
        "profile": "release-speed",
        "format": "esm",
        "runtime": "external",
        "edition": "2024",
        "out_dir": out_dir,
        "program": out_dir.join("custom.mjs"),
        "source_map": out_dir.join("custom.mjs.map"),
        "dts": out_dir.join("custom.d.mts"),
        "runtime_file": out_dir.join("shim.mjs"),
        "manifest_path": out_dir.join("custom.mjs.artifacts.json"),
        "elapsed_secs": 0.05
    });

    let script = format!(
        concat!(
            "#!/usr/bin/env bash\n",
            "set -euo pipefail\n",
            "printf '%s\\n' \"$@\" >'{}'\n",
            "out='{}'\n",
            "mkdir -p \"$out\"\n",
            "printf 'export function answer() {{ return 42; }}\\n' >\"$out/custom.mjs\"\n",
            "printf '{{\"version\":3}}' >\"$out/custom.mjs.map\"\n",
            "printf 'export function answer(): number;\\n' >\"$out/custom.d.mts\"\n",
            "printf 'export const __rt = {{}};\\n' >\"$out/shim.mjs\"\n",
            "printf '%s' '{}' >\"$out/custom.mjs.artifacts.json\"\n",
            "printf '%s\\n' '{}'\n",
        ),
        recorded_args.display(),
        out_dir.display(),
        manifest_text,
        json_payload,
    );
    fs::write(&fake_cargo_mires, script).unwrap();
    fs::set_permissions(&fake_cargo_mires, fs::Permissions::from_mode(0o755)).unwrap();

    let artifacts = SingleFile::new(&input)
        .out_dir(&out_dir)
        .output_name("custom.mjs")
        .release()
        .format(ModuleFormat::Esm)
        .runtime(RuntimeMode::External)
        .dts(true)
        .source_map(true)
        .debug_names(true)
        .edition("2024")
        .toolchain_root(&toolchain_dir)
        .build()
        .unwrap();

    assert_eq!(artifacts.program, out_dir.join("custom.mjs"));
    assert_eq!(artifacts.source_map, Some(out_dir.join("custom.mjs.map")));
    assert_eq!(artifacts.dts, Some(out_dir.join("custom.d.mts")));
    assert_eq!(artifacts.runtime, Some(out_dir.join("shim.mjs")));
    assert_eq!(artifacts.out_dir, out_dir);
    assert_eq!(
        artifacts.manifest_path,
        Some(out_dir.join("custom.mjs.artifacts.json"))
    );
    assert_eq!(artifacts.manifest_json.as_deref(), Some(manifest_text));

    let recorded: Vec<String> = fs::read_to_string(&recorded_args)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(recorded[0], "compile");
    assert!(recorded.windows(2).any(|w| w == ["--edition", "2024"]));
    assert!(recorded.contains(&"--debug-names".to_owned()));
    assert!(recorded
        .windows(2)
        .any(|w| w == ["--message-format", "json"]));
}

#[test]
fn crate_and_single_file_forward_panic_fmt_flag() {
    assert_eq!(crate::PanicFmt::Minimal.as_str(), "minimal");
    assert_eq!(crate::PanicFmt::Full.as_str(), "full");
    assert_eq!(crate::PanicFmt::parse("minimal"), Some(PanicFmt::Minimal));
    assert_eq!(crate::PanicFmt::parse("full"), Some(PanicFmt::Full));
    assert_eq!(crate::PanicFmt::parse("invalid"), None);
    assert_eq!(PanicFmt::Minimal.to_string(), "minimal");
    assert_eq!(PanicFmt::Full.to_string(), "full");

    let default_crate_args: Vec<String> = Crate::new("client")
        .build_args(
            Path::new("/out"),
            Path::new("/target"),
            Profile::ReleaseSpeed,
            None,
        )
        .into_iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert!(!default_crate_args.contains(&"--panic-fmt".to_owned()));

    let full_crate_args: Vec<String> = Crate::new("client")
        .panic_fmt(PanicFmt::Full)
        .build_args(
            Path::new("/out"),
            Path::new("/target"),
            Profile::ReleaseSpeed,
            None,
        )
        .into_iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert!(full_crate_args
        .windows(2)
        .any(|w| w == ["--panic-fmt", "full"]));

    let minimal_single_args: Vec<String> = SingleFile::new("app.rs")
        .panic_fmt(PanicFmt::Minimal)
        .build_args(Path::new("/out/app.mjs"), Profile::Dev, None)
        .into_iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert!(minimal_single_args
        .windows(2)
        .any(|w| w == ["--panic-fmt", "minimal"]));
}

#[test]
fn fail_fast_validation_rejects_invalid_paths_editions_cfgs_and_conflicts_before_spawn() {
    let dir = TempDir::new("fail-fast-validation");
    let empty_root = dir.path().join("no-cargo-mires-here");
    fs::create_dir_all(&empty_root).unwrap();

    // Escaping rust_module fails before locating cargo-mires or checking manifest.
    let bad_mod = Crate::new(dir.path().join("missing-crate"))
        .out_dir(dir.path().join("out"))
        .toolchain_root(&empty_root)
        .emit_rust_module("../escape.rs")
        .build();
    assert!(matches!(
        bad_mod,
        Err(BuildError::InvalidRustModulePath { .. })
    ));

    // RuntimeMode::Inline + shim_module conflict fails fast on Crate and SingleFile.
    let inline_shim_crate = Crate::new(dir.path().join("missing-crate"))
        .out_dir(dir.path().join("out"))
        .runtime(RuntimeMode::Inline)
        .shim_module("./rt.mjs")
        .build();
    assert!(matches!(
        inline_shim_crate,
        Err(BuildError::InvalidConfig { .. })
    ));

    let inline_shim_sf = SingleFile::new(dir.path().join("missing.rs"))
        .out_dir(dir.path().join("out"))
        .runtime(RuntimeMode::Inline)
        .shim_module("./rt.mjs")
        .build();
    assert!(matches!(
        inline_shim_sf,
        Err(BuildError::InvalidConfig { .. })
    ));

    // Invalid output_name and edition on SingleFile fail fast.
    let bad_out_name = SingleFile::new(dir.path().join("missing.rs"))
        .out_dir(dir.path().join("out"))
        .output_name("../escape.mjs")
        .build();
    assert!(matches!(
        bad_out_name,
        Err(BuildError::InvalidOutputName { .. })
    ));

    let bad_edition = SingleFile::new(dir.path().join("missing.rs"))
        .out_dir(dir.path().join("out"))
        .edition("2018")
        .build();
    assert!(matches!(
        bad_edition,
        Err(BuildError::InvalidEdition { .. })
    ));

    // Invalid cfg fails fast on both builders.
    let bad_cfg = Crate::new(dir.path().join("missing-crate"))
        .out_dir(dir.path().join("out"))
        .cfg("123bad")
        .build();
    assert!(matches!(bad_cfg, Err(BuildError::InvalidCfg { .. })));

    // Typed Edition::E2024 also works with `.edition(...)`.
    let valid_sf = SingleFile::new("hello.rs").edition(Edition::E2024);
    assert_eq!(valid_sf.validate().unwrap().1, Some(Edition::E2024));
}

#[test]
fn optional_mode_emits_stub_artifacts_and_rust_module_when_toolchain_missing() {
    let dir = TempDir::new("optional-mode");
    let client_dir = dir.path().join("client");
    fs::create_dir_all(client_dir.join("src")).unwrap();
    fs::write(
        client_dir.join("Cargo.toml"),
        "[package]\nname = \"demo-client\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let src_rs = dir.path().join("widget.rs");
    fs::write(&src_rs, "pub fn main() {}\n").unwrap();

    let out_dir = dir.path().join("out");
    let missing_locator = |_root: Option<&Path>| {
        Err(BuildError::CargoMiresMissing {
            searched: vec![PathBuf::from("cargo-mires")],
        })
    };

    // Without `.optional(true)`, missing toolchain fails loudly.
    let err = Crate::new(&client_dir)
        .out_dir(&out_dir)
        .build_with_env_and_locator(&SkipEnv::default(), missing_locator)
        .unwrap_err();
    assert!(matches!(err, BuildError::CargoMiresMissing { .. }), "{err}");

    // With `.if_toolchain_available()`, missing toolchain emits compilable stub artifacts + module.
    let stub = Crate::new(&client_dir)
        .out_dir(&out_dir)
        .if_toolchain_available()
        .emit_rust_module("client_assets.rs")
        .build_with_env_and_locator(&SkipEnv::default(), missing_locator)
        .unwrap();
    assert!(stub.is_stub);
    assert_eq!(stub.program, out_dir.join("demo_client.mjs"));
    assert!(stub.program.is_file());
    let stub_mod = stub.rust_module.expect("stub rust module emitted");
    assert!(stub_mod.is_file());
    let mod_src = fs::read_to_string(&stub_mod).unwrap();
    assert!(mod_src.contains("pub const ENTRY_JS: &str"), "{mod_src}");

    // `MIRES_SKIP_BUILD=1` on `SingleFile` and missing toolchain with `.if_toolchain_available()` both emit stubs.
    let sf_out = dir.path().join("sf-out");
    let sf_stub = SingleFile::new(&src_rs)
        .out_dir(&sf_out)
        .if_toolchain_available()
        .build_with_env_and_locator(&SkipEnv::default(), missing_locator)
        .unwrap();
    assert!(sf_stub.is_stub);
    assert_eq!(sf_stub.program, sf_out.join("widget.mjs"));
    assert!(sf_stub.program.is_file());

    let skip_env = SkipEnv {
        skip_build: Some(OsString::from("1")),
        ..Default::default()
    };
    let sf_skipped = SingleFile::new(&src_rs)
        .out_dir(&sf_out)
        .build_with_env_and_locator(&skip_env, missing_locator)
        .unwrap();
    assert!(sf_skipped.is_stub);
}

#[test]
#[cfg(not(target_os = "windows"))]
fn optional_missing_setup_recovery_emits_warning_and_zero_cargo_error() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new("optional-no-cargo-error");
    let client_dir = dir.path().join("client");
    fs::create_dir_all(client_dir.join("src")).unwrap();
    fs::write(
        client_dir.join("Cargo.toml"),
        "[package]\nname = \"demo-client\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(client_dir.join("src").join("lib.rs"), "").unwrap();

    let src_rs = dir.path().join("widget.rs");
    fs::write(&src_rs, "pub fn main() {}\n").unwrap();

    let fake_setup_missing = dir.path().join("fake-cargo-mires-setup");
    fs::write(
        &fake_setup_missing,
        "#!/usr/bin/env bash\necho 'Mires compiler toolchain not found; run `cargo mires setup`' >&2\nexit 1\n",
    )
    .unwrap();
    fs::set_permissions(&fake_setup_missing, fs::Permissions::from_mode(0o755)).unwrap();

    let fake_compile_err = dir.path().join("fake-cargo-mires-fail");
    fs::write(
        &fake_compile_err,
        "#!/usr/bin/env bash\necho 'error[E0425]: cannot find value' >&2\nexit 1\n",
    )
    .unwrap();
    fs::set_permissions(&fake_compile_err, fs::Permissions::from_mode(0o755)).unwrap();

    // Optional Crate recovers from missing setup with cargo:warning and ZERO cargo::error.
    let out_dir = dir.path().join("out-crate");
    let mut crate_lines = Vec::new();
    let stub = Crate::new(&client_dir)
        .out_dir(&out_dir)
        .optional(true)
        .emit_rust_module("client_assets.rs")
        .build_with_env_locator_and_sink(
            &SkipEnv::default(),
            |_| Ok(fake_setup_missing.clone()),
            &mut |line| crate_lines.push(line),
        )
        .unwrap();
    assert!(stub.is_stub);
    assert!(
        crate_lines.iter().any(|l| l.starts_with("cargo:warning=")),
        "expected cargo:warning in {crate_lines:?}"
    );
    assert!(
        !crate_lines.iter().any(|l| l.starts_with("cargo::error=")),
        "optional recovery must emit zero cargo::error lines: {crate_lines:?}"
    );

    // Optional SingleFile also recovers cleanly with zero cargo::error lines.
    let sf_out = dir.path().join("out-sf");
    let mut sf_lines = Vec::new();
    let sf_stub = SingleFile::new(&src_rs)
        .out_dir(&sf_out)
        .optional(true)
        .emit_rust_module("widget_assets.rs")
        .build_with_env_locator_and_sink(
            &SkipEnv::default(),
            |_| Ok(fake_setup_missing.clone()),
            &mut |line| sf_lines.push(line),
        )
        .unwrap();
    assert!(sf_stub.is_stub);
    assert!(sf_stub.rust_module.as_ref().is_some_and(|p| p.is_file()));
    assert!(sf_lines.iter().any(|l| l.starts_with("cargo:warning=")));
    assert!(!sf_lines.iter().any(|l| l.starts_with("cargo::error=")));

    // Real compilation error still emits cargo::error and fails even under optional(true).
    let mut fatal_lines = Vec::new();
    let fatal = Crate::new(&client_dir)
        .out_dir(dir.path().join("out-fatal"))
        .optional(true)
        .build_with_env_locator_and_sink(
            &SkipEnv::default(),
            |_| Ok(fake_compile_err.clone()),
            &mut |line| fatal_lines.push(line),
        );
    assert!(matches!(fatal, Err(BuildError::CargoMires { .. })));
    assert!(
        fatal_lines.iter().any(|l| l.starts_with("cargo::error=")),
        "unrecovered failure must emit cargo::error: {fatal_lines:?}"
    );
}

#[test]
fn derive_cargo_target_root_walks_nested_out_dir_subdirectories() {
    let builder = Crate::new("client");
    let base_target = PathBuf::from("ws").join("target");
    let nested_debug = base_target
        .join("debug")
        .join("build")
        .join("server-abcd1234")
        .join("out")
        .join("client");
    assert_eq!(
        builder.resolved_target_dir(&nested_debug),
        base_target.join(DEFAULT_TARGET_SUBDIR)
    );

    let deeply_nested_cross = base_target
        .join("x86_64-pc-windows-msvc")
        .join("release")
        .join("build")
        .join("server-abcd1234")
        .join("out")
        .join("assets")
        .join("js");
    assert_eq!(
        builder.resolved_target_dir(&deeply_nested_cross),
        base_target.join(DEFAULT_TARGET_SUBDIR)
    );
}

#[test]
fn rust_analyzer_detection_covers_internals_proc_macro_and_wrapper_substring() {
    let ra_builder = Crate::new("client").skip_on_rust_analyzer(true);
    let sf_ra = SingleFile::new("app.rs").skip_on_rust_analyzer(true);

    let envs = [
        SkipEnv {
            rust_analyzer_internals: Some(OsString::from("1")),
            ..SkipEnv::default()
        },
        SkipEnv {
            ra_proc_macro_client: Some(OsString::from("1")),
            ..SkipEnv::default()
        },
        SkipEnv {
            rustc_wrapper: Some(OsString::from("/opt/bin/rust-analyzer-proc-macro-srv")),
            ..SkipEnv::default()
        },
        SkipEnv {
            rustc_workspace_wrapper: Some(OsString::from("my-rust-analyzer-wrapper")),
            ..SkipEnv::default()
        },
    ];
    for env in &envs {
        assert!(ra_builder.should_skip_build(env), "Crate skip for {env:?}");
        assert!(
            sf_ra.common.should_skip_build(env),
            "SingleFile skip for {env:?}"
        );
    }

    // Explicitly falsy env vars do not trigger skip.
    assert!(!ra_builder.should_skip_build(&SkipEnv {
        rust_analyzer_internals: Some(OsString::from("0")),
        ra_proc_macro_client: Some(OsString::from("false")),
        ..SkipEnv::default()
    }));

    let directives = ra_builder.skip_env_rerun_directives();
    assert!(directives.contains(&"cargo:rerun-if-env-changed=RUST_ANALYZER_INTERNALS".to_owned()));
    assert!(directives.contains(&"cargo:rerun-if-env-changed=RA_PROC_MACRO_CLIENT".to_owned()));
}

#[test]
fn crate_new_flags_use_client_boundary_checks_and_extra_arg() {
    let out_dir = PathBuf::from("out");
    let target_dir = PathBuf::from("target");
    let args = strings(
        &Crate::new("client")
            .use_client(true)
            .boundary_checks(false)
            .extra_arg("--react-report")
            .build_args(&out_dir, &target_dir, Profile::Dev, None),
    );
    assert!(args.contains(&"--use-client".to_owned()));
    assert!(args.contains(&"--no-boundary-checks".to_owned()));
    assert!(args.contains(&"--react-report".to_owned()));

    let args_off = strings(
        &Crate::new("client")
            .use_client(false)
            .boundary_checks(true)
            .build_args(&out_dir, &target_dir, Profile::Dev, None),
    );
    assert!(args_off.contains(&"--no-use-client".to_owned()));
    assert!(args_off.contains(&"--boundary-checks".to_owned()));
}

#[test]
fn rust_module_embeds_local_assets_and_dev_parts_and_omits_release_source_maps_by_default() {
    use super::publish::{
        collect_published_relative_paths, render_rust_module, write_rust_module_rel,
    };

    let dir = TempDir::new("assets-parts-and-maps");
    let out_dir = dir.path().join("out");
    let parts_dir = out_dir.join("app.parts");
    let helpers_dir = out_dir.join("helpers");
    fs::create_dir_all(&parts_dir).unwrap();
    fs::create_dir_all(&helpers_dir).unwrap();

    let program = out_dir.join("app.mjs");
    let map = out_dir.join("app.mjs.map");
    let part0 = parts_dir.join("p0.mjs");
    let local_js = helpers_dir.join("util.mjs");
    fs::write(&program, "export * from './app.parts/p0.mjs';\n").unwrap();
    fs::write(&map, r#"{"version":3}"#).unwrap();
    fs::write(&part0, "export const x = 1;\n").unwrap();
    fs::write(&local_js, "export const helper = () => 2;\n").unwrap();

    let payload = serde_json::json!({
        "schema": 2,
        "out_dir": out_dir,
        "program": program,
        "source_map": map,
        "manifest": {
            "schema": 3,
            "object_format": 1,
            "jir_schema": 1,
            "semantic_policy": "faithful",
            "syntax_ceiling": "latest",
            "entries": {},
            "artifacts": {
                "app.mjs": {
                    "kind": "program",
                    "bytes": 38,
                    "sha256": "0".repeat(64),
                    "imports": {
                        "./helpers/util.mjs": null
                    },
                    "source_map": null,
                    "declarations": null,
                    "items": [],
                    "exports": [],
                    "runtime": null
                }
            }
        },
        "extra_files": [part0, local_js]
    });
    let parsed = parse_cargo_mires_json(&payload.to_string()).unwrap();
    let artifacts = build_artifacts_from_json(parsed).unwrap();

    assert!(artifacts.extra_files.contains(&part0));
    assert!(artifacts.extra_files.contains(&local_js));

    let published = collect_published_relative_paths(&out_dir, &artifacts);
    assert!(published.contains("app.parts/p0.mjs"));
    assert!(published.contains("helpers/util.mjs"));
    assert!(published.contains("app.mjs.map"));

    // Release default: SOURCE_MAP is still present, but `.map` is omitted from FILES.
    let release_builder = Crate::new("client").release();
    assert!(!release_builder
        .common
        .resolved_embed_source_map(Profile::ReleaseSpeed));
    let rel_mod = validate_relative_module_path("rel_assets.rs").unwrap();
    let rel_path =
        write_rust_module_rel(&artifacts.as_rust_module_source(), &rel_mod, false).unwrap();
    let rel_rendered = fs::read_to_string(&rel_path).unwrap();
    assert!(rel_rendered.contains("pub const SOURCE_MAP: Option<&str> = Some(include_str!("));
    let files_section = rel_rendered
        .split("pub const FILES:")
        .nth(1)
        .unwrap()
        .split("pub const EXTERNAL_IMPORTS:")
        .next()
        .unwrap();
    assert!(files_section.contains("\"app.mjs\""));
    assert!(files_section.contains("\"app.parts/p0.mjs\""));
    assert!(files_section.contains("\"helpers/util.mjs\""));
    assert!(
        !files_section.contains("\"app.mjs.map\""),
        "release FILES must omit .map by default:\n{files_section}"
    );

    // Dev or opt-in `.embed_source_map(true)` includes `.map` in FILES.
    assert!(Crate::new("client")
        .release()
        .embed_source_map(true)
        .common
        .resolved_embed_source_map(Profile::ReleaseSpeed));
    let dev_rendered = render_rust_module(
        &artifacts.as_rust_module_source(),
        &out_dir.join("dev_assets.rs"),
        true,
    )
    .unwrap();
    let dev_files = dev_rendered
        .split("pub const FILES:")
        .nth(1)
        .unwrap()
        .split("pub const EXTERNAL_IMPORTS:")
        .next()
        .unwrap();
    assert!(dev_files.contains("\"app.mjs.map\""));
}

#[test]
fn rerun_tracking_discovers_sibling_mods_and_included_assets() {
    let dir = TempDir::new("mod-and-include-reruns");
    let client = dir.path().join("client");
    let src = client.join("src");
    let sub = src.join("sub");
    fs::create_dir_all(&sub).unwrap();
    fs::write(client.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
    fs::write(
        src.join("lib.rs"),
        "// include_str!(\"ignored.txt\")\n\
         pub const TPL: &str = include_str!(\"tpl.html\");\n\
         pub const BIN: &[u8] = include_bytes!(\"sub/icon.bin\");\n",
    )
    .unwrap();
    fs::write(src.join("tpl.html"), "<h1>hi</h1>").unwrap();
    fs::write(sub.join("icon.bin"), b"BIN").unwrap();
    fs::write(src.join("ignored.txt"), "unreferenced").unwrap();

    let crate_reruns = Crate::new(&client).rerun_directives(None);
    assert!(crate_reruns.contains(&format!(
        "cargo:rerun-if-changed={}",
        src.join("tpl.html").display()
    )));
    assert!(crate_reruns.contains(&format!(
        "cargo:rerun-if-changed={}",
        sub.join("icon.bin").display()
    )));
    assert!(!crate_reruns.iter().any(|d| d.contains("ignored.txt")));

    // SingleFile sibling `mod foo;` + nested `mod bar;` + `#[path = "..."]` + `include_str!`.
    let sf_dir = dir.path().join("standalone");
    let nested_dir = sf_dir.join("ui");
    fs::create_dir_all(&nested_dir).unwrap();
    let app_rs = sf_dir.join("app.rs");
    let helper_rs = sf_dir.join("helper.rs");
    let ui_mod_rs = nested_dir.join("mod.rs");
    let custom_rs = sf_dir.join("custom_mod.rs");
    let css_file = sf_dir.join("styles.css");

    fs::write(
        &app_rs,
        "// mod commented_out;\n\
         mod helper;\n\
         pub mod ui;\n\
         #[path = \"custom_mod.rs\"]\n\
         mod renamed;\n\
         mod inline_only {}\n",
    )
    .unwrap();
    fs::write(
        &helper_rs,
        "pub const CSS: &str = include_str!(\"styles.css\");\n",
    )
    .unwrap();
    fs::write(&ui_mod_rs, "pub fn render() {}\n").unwrap();
    fs::write(&custom_rs, "pub fn custom() {}\n").unwrap();
    fs::write(&css_file, "body { color: red; }\n").unwrap();

    let sf_reruns = SingleFile::new(&app_rs).rerun_directives(None);
    for expected in [&app_rs, &helper_rs, &ui_mod_rs, &custom_rs, &css_file] {
        assert!(
            sf_reruns.contains(&format!("cargo:rerun-if-changed={}", expected.display())),
            "missing rerun for {} in {sf_reruns:?}",
            expected.display()
        );
    }
}

#[test]
fn single_file_supports_skip_on_clippy_and_emit_rust_module() {
    let dir = TempDir::new("sf-clippy-and-module");
    let src_rs = dir.path().join("app.rs");
    fs::write(&src_rs, "pub fn main() {}\n").unwrap();
    let out_dir = dir.path().join("out");

    let stub = SingleFile::new(&src_rs)
        .out_dir(&out_dir)
        .skip_on_clippy(true)
        .emit_rust_module("app_assets.rs")
        .build_with_env_and_locator(
            &SkipEnv {
                cargo_cfg_clippy: Some(OsString::from("")),
                ..SkipEnv::default()
            },
            |_| panic!("locator must not be called when skipped on clippy"),
        )
        .unwrap();
    assert!(stub.is_stub);
    let mod_path = stub.rust_module.expect("SingleFile rust_module emitted");
    assert_eq!(mod_path, out_dir.join("app_assets.rs"));
    let generated = fs::read_to_string(&mod_path).unwrap();
    assert!(generated.contains("pub const ENTRY_NAME: &str = \"app.mjs\";"));
    assert!(generated.contains("pub const ENTRY_JS: &str = include_str!("));
}

#[test]
fn build_outcome_distinguishes_built_and_stub_variants() {
    let built = BuildOutcome::Built(42usize);
    assert!(built.is_built());
    assert!(!built.is_stub());
    assert_eq!(built.artifacts(), &42);
    assert_eq!(built.clone().map(|v| v + 1), BuildOutcome::Built(43));
    assert_eq!(built.clone().into_built(), Some(42));
    assert_eq!(built.into_artifacts(), 42);

    let stub = BuildOutcome::Stub(7usize);
    assert!(!stub.is_built());
    assert!(stub.is_stub());
    assert_eq!(stub.artifacts(), &7);
    assert_eq!(stub.clone().map(|v| v * 2), BuildOutcome::Stub(14));
    assert_eq!(stub.clone().into_built(), None);
    assert_eq!(stub.into_artifacts(), 7);

    // Crate and SingleFile return BuildOutcome::Stub when skipped or missing toolchain under optional mode.
    let dir = TempDir::new("build-outcome-stubs");
    let client_dir = dir.path().join("client");
    fs::create_dir_all(client_dir.join("src")).unwrap();
    fs::write(
        client_dir.join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    let src_rs = dir.path().join("app.rs");
    fs::write(&src_rs, "pub fn main() {}\n").unwrap();

    let skip_env = SkipEnv {
        skip_build: Some(OsString::from("1")),
        ..SkipEnv::default()
    };
    let crate_outcome = Crate::new(&client_dir)
        .out_dir(dir.path().join("out-crate"))
        .build_outcome_with_env_locator_and_sink(
            &skip_env,
            |_| panic!("locator must not run when skipped"),
            &mut |_| {},
        )
        .unwrap();
    assert!(crate_outcome.is_stub());
    assert!(crate_outcome.artifacts().is_stub);
    assert!(crate_outcome.into_built().is_none());

    let sf_outcome = SingleFile::new(&src_rs)
        .out_dir(dir.path().join("out-sf"))
        .optional(true)
        .build_outcome_with_env_locator_and_sink(
            &SkipEnv::default(),
            |_| {
                Err(BuildError::CargoMiresMissing {
                    searched: vec![PathBuf::from("cargo-mires")],
                })
            },
            &mut |_| {},
        )
        .unwrap();
    assert!(sf_outcome.is_stub());
    assert!(sf_outcome.artifacts().is_stub);
}

#[test]
#[cfg(not(target_os = "windows"))]
fn optional_recovery_matches_structured_no_toolchain_error_code() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new("structured-no-toolchain-code");
    let src_rs = dir.path().join("app.rs");
    fs::write(&src_rs, "pub fn main() {}\n").unwrap();

    let fake_bin = dir.path().join("fake-cargo-mires-code");
    fs::write(
        &fake_bin,
        "#!/usr/bin/env bash\necho 'error[MIRES_NO_TOOLCHAIN]: bundle absent' >&2\nexit 1\n",
    )
    .unwrap();
    fs::set_permissions(&fake_bin, fs::Permissions::from_mode(0o755)).unwrap();

    let mut lines = Vec::new();
    let outcome = SingleFile::new(&src_rs)
        .out_dir(dir.path().join("out"))
        .optional(true)
        .build_outcome_with_env_locator_and_sink(
            &SkipEnv::default(),
            |_| Ok(fake_bin.clone()),
            &mut |line| lines.push(line),
        )
        .unwrap();
    assert!(outcome.is_stub());
    assert!(lines.iter().any(|l| l.starts_with("cargo:warning=")));
    assert!(!lines.iter().any(|l| l.starts_with("cargo::error=")));
}
